import torch
import numpy as np
import torch.nn.functional as F
import torch.utils.data as Data
from torch.cuda.amp import GradScaler, autocast
import tqdm

from models.RFCLR import getRF, RFSimCLR
from augmentor import Augmentor
from load_utils import *
from data_utils import *

NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 200  # Batch size
LR = 5e-4  # Learning rate
NB_EPOCH = 100   # Number of training epoch

DATASET_DIR = r'/NRA_datasets/pretrain'
TRAIN_SAMPLE = 1000

# AUG_METHOD = 'NetAugment'
# AUG_METHOD = 'random'
# AUG_METHOD = ['swap_burst_pairs', 'insert_outgoing_bursts',
#               'replace_peer_bursts', 'generate_linear_interpolation']
AUG_METHOD = 'Randaugment'
NRA_N_M = (1, 5)

MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{TRAIN_SAMPLE}.pth'
NUM_WORKERS = 8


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


class RF_NetCLR(object):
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
        best_acc = 0
        scaler = GradScaler(enabled=self.fp16_precision)

        n_iter = 0
        print("Start SimCLR training for %d number of epoches" % self.num_epoches)

        first_loss = True
        for epoch_counter in range(self.num_epoches + 1):

            with tqdm.tqdm(train_loader, unit='batch') as tepoch:
                for data, _ in tepoch:
                    tepoch.set_description(f"Epoch {epoch_counter}")

                    self.model.train()
                    # Concatenate all the tensors in the list along the 0th dimension (batch)
                    # The first N samples after splicing come from the same batch of augmentations of all samples
                    data = torch.cat(data, dim=0)  # (B, C, H, W) -> (n_views*B, C, H, W)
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


def load_data(dataset_dir=DATASET_DIR):
    data_dict = load_data_dict_from_directory(dataset_dir, NB_CLASSES, TRAIN_SAMPLE)
    data_dict, _ = convert_data_format(data_dict)
    data_dict = data_dict_format_transformation(data_dict, INPUT_LEN)
    return data_dict


def pretrain():
    train_data = load_data()
    augmentor = Augmentor(NRA_N_M, input_len=INPUT_LEN) if AUG_METHOD == 'Randaugment' else Augmentor(input_len=INPUT_LEN)
    train_data = PretrainOnlineAugData(train_data, augmentor, AUG_METHOD, n_views=2)
    train_loader = Data.DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=NUM_WORKERS)

    print("Building and pretraining RFSimCLR model")
    rf_model = getRF(num_class=512)
    model = RFSimCLR(rf_model, out_dim=128).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(train_loader), eta_min=0, last_epoch=-1)

    netclr = RF_NetCLR(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        fp16_precision=True,
        temperature=0.5,
        n_views=2,
        num_epoches=NB_EPOCH,
        batch_size=BATCH_SIZE,
        out_file=MODEL_PATH
    )

    netclr.train(train_loader)


if __name__ == '__main__':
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

