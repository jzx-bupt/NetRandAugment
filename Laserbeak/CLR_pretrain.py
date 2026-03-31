import torch
import torch.nn as nn
import torch.optim as optim
import transformers
import json
import gc
from src.processor import DataProcessor
from torch.cuda.amp import GradScaler, autocast

from src.LBCLR import LaserbeakCLR, LaserbeakSimCLR
from augmentor import Augmentor
from src.data_utils import *
from load_utils import *

# Custom settings
NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
CONFIG_JSON = r'/NRA/Laserbeak/configs/laserbeak.json'
LR = 2e-3
BATCH_SIZE = 64
NB_EPOCH = 100

DATASET_DIR = r'/NRA_datasets/pretrain'
TRAIN_SAMPLE = 1000

# AUG_METHOD = 'NetAugment'
# AUG_METHOD = 'random'
# AUG_METHOD = ['alter_incoming_bursts', 'replace_peer_bursts', 'generate_linear_interpolation']
AUG_METHOD = 'Randaugment'
NRA_N_M = (1, 1)

# MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{TRAIN_SAMPLE}.pth'
NUM_WORKERS = 8
RESULTS_DIR = r'./results'

# enable if NaN or other odd behavior appears
# torch.autograd.set_detect_anomaly(True)
# disable any unnecessary logging / debugging
torch.autograd.set_detect_anomaly(False)
torch.autograd.profiler.profile(False)
torch.autograd.profiler.emit_nvtx(False)

# auto-optimize cudnn ops
torch.backends.cudnn.benchmark = True


def cal_accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


class Laserbeak_NetCLR(object):
    def __init__(self, **args):
        self.model = args['model']
        self.optimizer = args['optimizer']
        self.scheduler = args['scheduler']
        self.fp16_precision = args['fp16_precision']
        self.num_epoches = args['num_epoches']
        self.batch_size = args['batch_size']
        self.temperature = args['temperature']
        self.out_file = args["out_file"]
        self.n_views = 2
        self.criterion = torch.nn.CrossEntropyLoss().cuda()
        self.log_every_n_step = 100

    def info_nce_loss(self, features):
        labels = torch.cat([torch.arange(self.batch_size) for _ in range(self.n_views)], dim=0)
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        labels = labels.cuda()

        features = F.normalize(features, dim=1)

        similarity_matrix = torch.matmul(features, features.T)

        mask = torch.eye(labels.shape[0], dtype=torch.bool).cuda()
        labels = labels[~mask].view(labels.shape[0], -1)
        similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

        negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long).cuda()

        logits = logits / self.temperature
        return logits, labels

    def train(self, train_loader):
        scaler = GradScaler(enabled=self.fp16_precision)
        n_iter = 0
        print("Start SimCLR training for %d number of epoches" % self.num_epoches)

        for epoch_counter in range(self.num_epoches + 1):

            with tqdm.tqdm(train_loader, unit='batch') as tepoch:
                for data, _ in tepoch:
                    tepoch.set_description(f"Epoch {epoch_counter}")
                    self.model.train()
                    # 若为train_loader设置collate_fn=collate_for_views函数，
                    # 则会导致data由“2元列表，元素为(B,L,C)形状的张量”替换成B元列表
                    data = [d.permute(0, 2, 1) for d in data]   # n_views * (B, L, C) -> n_views* (B, C, L)
                    data = torch.cat(data, dim=0)   # n_views * (B, C, L) -> (n_views*B, C, L)
                    data = data.float().cuda()

                    with autocast(enabled=self.fp16_precision):
                        features = self.model(data)
                        logits, labels = self.info_nce_loss(features)
                        loss = self.criterion(logits, labels)

                    self.optimizer.zero_grad()

                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()

                    if n_iter % self.log_every_n_step == 0:
                        top1, top5 = cal_accuracy(logits, labels, topk=(1, 5))
                        tepoch.set_postfix(loss=loss.item(), accuracy=top1.item())
                    n_iter += 1

            if epoch_counter >= 10:
                self.scheduler.step()

            # saving the model each
            if epoch_counter % 10 == 0:
                torch.save(self.model.state_dict(), self.out_file)


def initialize():
    # # # # # #
    # finetune config
    # # # # # #
    opt_betas = (0.9, 0.999)
    opt_wd = 0.001
    label_smoothing = 0.1

    # DF model config
    with open(transform_file_location(CONFIG_JSON), 'r') as fi:
        model_config = json.load(fi)
    if INPUT_LEN is not None:
        model_config['input_size'] = INPUT_LEN

    print("==> Model configuration:")
    print(json.dumps(model_config, indent=4))

    # # # # # #
    # create data loaders
    # # # # # #
    processor = DataProcessor(model_config['feature_list'])
    input_channels = processor.input_channels

    # processing applied to samples on raw_data load
    general_transforms = [
        ToTensor(),
        ToProcessed(processor),
    ]

    augmentor = Augmentor(NRA_N_M, input_len=INPUT_LEN) if AUG_METHOD == 'Randaugment' else Augmentor(input_len=INPUT_LEN)
    train_loader, classes = load_pretrain_data(DATASET_DIR, NB_CLASSES, TRAIN_SAMPLE,
                                               aug_method=AUG_METHOD, augmentor=augmentor,
                                               batch_size=BATCH_SIZE,
                                               tr_transforms=general_transforms,
                                               workers=NUM_WORKERS,
                                               )
    gc.collect()

    print("Building and pretraining LaserbeakSimCLR model")
    lb_model = LaserbeakCLR(NB_CLASSES, input_channels, **model_config)
    model = LaserbeakSimCLR(lb_model, projection_dim=128).cuda()

    optimizer = optim.AdamW(model.parameters(), lr=LR, betas=opt_betas, weight_decay=opt_wd)
    scheduler = transformers.get_cosine_schedule_with_warmup(optimizer,
                                                             num_warmup_steps=len(train_loader) * 10,
                                                             num_training_steps=len(train_loader) * NB_EPOCH,
                                                             num_cycles=0.5,
                                                             last_epoch=-1,
                                                             )

    return model, optimizer, scheduler, train_loader


def pretrain():
    model, optimizer, scheduler, train_loader = initialize()

    lbclr = Laserbeak_NetCLR(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        # fp16_precision=True,
        fp16_precision=False,
        temperature=0.5,
        n_views=2,
        num_epoches=NB_EPOCH,
        batch_size=BATCH_SIZE,
        out_file=MODEL_PATH
    )

    lbclr.train(train_loader)


if __name__ == '__main__':
    # Avoid the `received 0 items of ancdata error` caused by the multiprocessing sharing policy
    import torch.multiprocessing as mp
    mp.set_sharing_strategy('file_system')

    import time
    start = time.time()

    if AUG_METHOD == 'Randaugment':
        print(f"Running experiment with Randaugment (N={NRA_N_M[0]}, M={NRA_N_M[1]}) "
              f"and train_sample = {TRAIN_SAMPLE}")
    else:
        print(f"Running experiment with AUG_METHOD = {AUG_METHOD} and train_sample = {TRAIN_SAMPLE}")
    pretrain()

    end = time.time()
    print(end - start, 's')
