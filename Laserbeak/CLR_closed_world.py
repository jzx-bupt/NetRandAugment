import torch
import torch.nn as nn
import torch.optim as optim
import transformers
import scipy
import json
import time
import argparse
import gc
import datetime
import logging
from src.transdfnet import DFNet
from src.processor import DataProcessor

from Laserbeak.src.LBCLR import LaserbeakCLR
from augmentor import Augmentor
from src.data_utils import *
from load_utils import *

# Custom settings
NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
CONFIG_JSON = r'/NRA/Laserbeak/configs/laserbeak.json'
LR = 2e-3
BATCH_SIZE = 64
EPOCHS = 30

# val_sample = 50
# test_sample = 100
# val_sample = 100
# test_sample = 200
val_sample = 25
test_sample = 50

# DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
# DATASET_DIR = r'/NRA_datasets/subpages cached'
# DATASET_DIR = [r'/NRA_datasets/subpages',
#                r'/NRA_datasets/subpages cached']
DATASET_DIR = r'/NRA_datasets/surakav/undef'

overwrite_args = None
# ==============================================================================================
# Single experiment settings
# MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
# REPEAT_TIMES = 5
# # MODE = 'train'   # train: train&val at DATASET_DIR
# # MODE = 'test'   # test: test at DATASET_DIR
# AUG_METHOD = 'no_aug'
# # AUG_METHOD = 'NetAugment'
# # AUG_METHOD = 'random'
# # AUG_METHOD = ['replace_peer_bursts']
# # AUG_METHOD = 'Randaugment'
# NRA_N_M = (1, 1)
# train_sample = 5
# # PT_MODEL_PATH = rf'./checkpoints/pretrain-{"Randaugment"}-N{1000}.pth'
# MODEL_PATH = rf'./checkpoints/CLR-{AUG_METHOD}-{os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else "custom"}-N{train_sample}-best.pth'
# augmentor = Augmentor(input_len=INPUT_LEN) if AUG_METHOD != 'Randaugment' else Augmentor(NRA_N_M, input_len=INPUT_LEN)
# ==============================================================================================
# Multiple repeat experiment settings
MODE = 'multiple repeat'   # repeat multiple experiment settings
REPEAT_TIMES = 5
# AUG_METHODS = ['NetAugment',
#                # 'random',
#                # ['replace_peer_bursts'],
#                'Randaugment'
#                ]
AUG_METHODS = ['Randaugment']
FORBID_AUG = False
# FORBID_AUG = True
NRA_N_M = (1, 1)
# train_samples = [50, 100, 200, 500]
train_samples = [1, 5]
# ==============================================================================================
# # Multiple repeat experiment settings (specified pages version)
# MODE = 'multiple repeat'   # repeat multiple experiment settings
# REPEAT_TIMES = 5
# AUG_METHODS = ['random']
# FORBID_AUG = False
# overwrite_args = {'test_num_per_domain': 200,
#               'observed_page_num': 5,
#               'train_num_per_page': 20,
#               'val_num_per_page': 20}
# ==============================================================================================
NUM_WORKERS = 20
RESULTS_DIR = r'./results'


# enable if NaN or other odd behavior appears
# torch.autograd.set_detect_anomaly(True)
# disable any unnecessary logging / debugging
torch.autograd.set_detect_anomaly(False)
torch.autograd.profiler.profile(False)
torch.autograd.profiler.emit_nvtx(False)

# auto-optimize cudnn ops
torch.backends.cudnn.benchmark = True


def initialize(augmentor, resume=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # # # # # #
    # finetune config
    # # # # # #
    opt_betas = (0.9, 0.999)
    opt_wd = 0.001
    label_smoothing = 0.1

    # all trainable network parameters
    params = []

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

    if AUG_METHOD == 'no_aug':
        trainloader, valloader, testloader, classes = load_custom_data(DATASET_DIR, NB_CLASSES,
                                                                       train_sample, val_sample, test_sample,
                                                                       aug_method=None, augmentor=None,
                                                                       batch_size=BATCH_SIZE,
                                                                       tr_transforms=general_transforms,
                                                                       te_transforms=general_transforms,
                                                                       workers=NUM_WORKERS,
                                                                       overwrite_args=overwrite_args
                                                                       )
    else:
        trainloader, valloader, testloader, classes = load_custom_data(DATASET_DIR, NB_CLASSES,
                                                                       train_sample, val_sample, test_sample,
                                                                       aug_method=AUG_METHOD, augmentor=augmentor,
                                                                       batch_size=BATCH_SIZE,
                                                                       tr_transforms=general_transforms,
                                                                       te_transforms=general_transforms,
                                                                       workers=NUM_WORKERS,
                                                                       overwrite_args=overwrite_args
                                                                       )
    gc.collect()

    # # # # # #
    # define base metaformer model
    # # # # # #
    def load_pretrained_model():
        with open(transform_file_location(CONFIG_JSON), 'r') as fi:
            model_config = json.load(fi)
        model = LaserbeakCLR(out_dim=NB_CLASSES, input_channels=6, **model_config)
        print("Loading the pretrained model in ", PT_MODEL_PATH)
        checkpoint = torch.load(PT_MODEL_PATH)
        for k in list(checkpoint.keys()):
            if k.startswith('backbone.'):
                if k.startswith('backbone') and not k.startswith('backbone.fc'):
                    new_keyword = k[len("backbone."):]
                    checkpoint[new_keyword] = checkpoint[k]
            del checkpoint[k]
        log = model.load_state_dict(checkpoint, strict=False)
        assert log.missing_keys == ['fc.weight', 'fc.bias']
        return model

    model = load_pretrained_model().cuda()
    params += model.parameters()
    optimizer = optim.AdamW(params, lr=LR, betas=opt_betas, weight_decay=opt_wd)
    last_epoch = -1
    if resume:
        resume = torch.load(MODEL_PATH)
        model.load_state_dict(resume['model'])
        optimizer.load_state_dict(resume['opt'])
        last_epoch = resume['epoch']

    # # # # # #
    # optimizer and params, reload from resume is possible
    # # # # # #
    scheduler = transformers.get_cosine_schedule_with_warmup(optimizer,
                                                             num_warmup_steps=len(trainloader) * 10,
                                                             num_training_steps=len(trainloader) * EPOCHS,
                                                             num_cycles=0.5,
                                                             last_epoch=((last_epoch + 1) * len(trainloader)) - 1,
                                                             )

    # # # # # #
    # print parameter count of metaformer model (head not included)
    param_count = sum(p.numel() for p in params if p.requires_grad)
    param_count /= 1000000
    param_count = round(param_count, 2)
    print(f'=> Model is {param_count}M parameters large.')
    # # # # # #

    # CE Loss
    criterion = nn.CrossEntropyLoss(
        reduction='mean',
        label_smoothing=label_smoothing,
    )

    return device, model, criterion, optimizer, scheduler, params, trainloader, valloader, testloader


def epoch_iter(device, model, criterion, optimizer, scheduler, params,
               dataloader, eval_only=False, desc=f""):
    """Run a train/test cycle over the dataloader"""
    epoch_loss = 0.
    epoch_acc = 0
    epoch_n = 0

    runtimes = []

    with tqdm.tqdm(dataloader, desc=desc,
                   bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}',
                   dynamic_ncols=True) as pbar:

        for batch_idx, (inputs, targets, sample_sizes) in enumerate(pbar):

            inputs, targets = inputs.to(device), targets.to(device)
            if inputs.size(0) <= 1: continue

            # # # # #
            s = time.time()
            # start batch timer

            # forward pass
            # cls_pred = net(inputs, sample_sizes=sample_sizes)
            cls_pred = model(inputs)
            soft_res = F.softmax(cls_pred, dim=1)
            y_prob, y_pred = soft_res.max(1)

            loss = criterion(cls_pred, targets)

            # update epoch metrics
            epoch_loss += loss.item()
            epoch_acc += torch.sum(y_pred == targets).item()
            epoch_n += len(targets)

            # backward pass & update model
            if not eval_only:
                loss.backward()

                # update weights, update scheduler, and reset optimizer after a full batch is completed
                if (batch_idx + 1) % 1 == 0 or batch_idx + 1 == len(dataloader):
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    # optimizer.zero_grad()
                    for param in params:  # faster than zero_grad?
                        param.grad = None

            # end batch timer
            e = time.time()
            runtimes.append(e - s)
            # # # # #

            pbar.set_postfix({
                'acc': epoch_acc / epoch_n,
                'loss': epoch_loss / (batch_idx + 1),
                'time': np.mean(runtimes),
            })

    epoch_loss /= batch_idx + 1
    epoch_acc /= epoch_n

    return epoch_loss, epoch_acc


def no_aug_train_val():
    device, model, criterion, optimizer, scheduler, params, trainloader, valloader, _ = initialize(augmentor=None)

    history = {}
    best_score = 0.
    for epoch in range(EPOCHS):
        # -- Training Stage --
        model.train()
        train_loss, train_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
               trainloader, eval_only=False, desc=f"Epoch {epoch} Train")
        metrics = {'tr_loss': train_loss, 'tr_acc': train_acc}

        # -- Validation Stage --
        model.eval()
        with torch.no_grad():
            val_loss, val_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
               valloader, eval_only=True, desc=f"Epoch {epoch} Val.")
        metrics.update({'val_loss': val_loss, 'val_acc': val_acc})

        # --- Saving models ---
        if val_acc >= best_score:
            best_score = val_acc
            print(f"Saving new best model to {MODEL_PATH}...")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": optimizer.state_dict(),
            }, MODEL_PATH)

        history[epoch] = metrics

        # update if a scheduler is used
        if scheduler is not None:
            scheduler.step()

    return history


def aug_train_val(augmentor):
    device, model, criterion, optimizer, scheduler, params, trainloader, valloader, _ = initialize(augmentor)

    history = {}
    best_score = 0.
    for epoch in range(EPOCHS):
        # -- Training Stage --
        model.train()
        train_loss, train_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
                                           trainloader, eval_only=False, desc=f"Epoch {epoch} Train")
        metrics = {'tr_loss': train_loss, 'tr_acc': train_acc}

        # -- Validation Stage --
        model.eval()
        with torch.no_grad():
            val_loss, val_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
                                           valloader, eval_only=True, desc=f"Epoch {epoch} Val.")
        metrics.update({'val_loss': val_loss, 'val_acc': val_acc})

        # --- Saving models ---
        if val_acc >= best_score:
            best_score = val_acc
            print(f"Saving new best model to {MODEL_PATH}...")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": optimizer.state_dict(),
            }, MODEL_PATH)

        history[epoch] = metrics

        # update if a scheduler is used
        if scheduler is not None:
            scheduler.step()

    return history


def test():
    device, model, criterion, optimizer, scheduler, params, _, _, testloader = initialize(augmentor=None, resume=True)
    model.eval()
    with torch.no_grad():
        test_loss, test_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
               testloader, eval_only=True, desc="Test")
    print(f"Test Loss: {test_loss:.4f}  Test Accuracy: {test_acc:.4f}")
    return test_acc * 100


def repeat_experiment(augmentor):
    timestamp = datetime.datetime.now().strftime('%y-%m-%d-%H-%M-%S')
    dataset_name = os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else MODE
    log_filename = f'{RESULTS_DIR}/CLR-{AUG_METHOD}-{dataset_name}-N{train_sample}-{timestamp}.log'
    # Create a logger object
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_filename, 'a')
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    # Retrieve all member attributes of the augmentor object, and filter out attributes that are too large or unnecessary to record (e.g., outgoing_burst_dicts)
    from augmentor_configs import para_mappings
    if MODE in ('train', 'test', 'single repeat', 'multiple repeat'):
        if AUG_METHOD == 'no_aug':
            logger.info(f"No-Augment Mode")
        elif type(AUG_METHOD) is list:
            logger.info(f"AUG_METHOD: {AUG_METHOD}")
        elif AUG_METHOD == 'Randaugment':
            logger.info(f"Randaugment settings: N={NRA_N_M[0]}, M={NRA_N_M[1]}")
        elif AUG_METHOD in para_mappings.keys():
            relevant_params = {}
            params = para_mappings[AUG_METHOD]
            for para in params:
                relevant_params[para] = vars(augmentor)[para]
            logger.info(f"{AUG_METHOD} relevant settings: {relevant_params}")  # Write the updated parameters to the log
    scores = []
    for i in range(REPEAT_TIMES):
        print(f"Running experiment iteration {i + 1}/{REPEAT_TIMES}")
        aug_train_val(augmentor) if AUG_METHOD != 'no_aug' else no_aug_train_val()
        score = test()
        scores.append(score)
        logger.info(f"NO.{i + 1} Test Score: {score}")
    avg_score = np.mean(scores)
    std_score = np.std(scores)
    summary = f"Average Score: {avg_score}, Standard Deviation: {std_score}"
    logger.info(summary)
    print(summary)


if __name__ == "__main__":
    import time
    start = time.time()
    if MODE == 'train':
        no_aug_train_val()
        test()
    elif MODE == 'test':
        test()
    else:
        if MODE == 'single repeat':
            repeat_experiment(augmentor)
        elif MODE == 'multiple repeat':
            # Iterate over all parameter combinations
            for method in AUG_METHODS:
                # Update global variables
                AUG_METHOD = method
                PT_MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{1000}.pth'
                for sample in train_samples:
                    # Update global variables
                    AUG_METHOD = method
                    train_sample = sample
                    # Update the model save path at the same time to ensure that results from different combinations do not overwrite each other
                    MODEL_PATH = rf'./checkpoints/CLR-{AUG_METHOD}-{os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else "custom"}-N{train_sample}-best.pth'
                    print(f"Running experiment with AUG_METHOD = {AUG_METHOD} and train_sample = {train_sample}")
                    # Execute training and testing
                    augmentor = Augmentor(input_len=INPUT_LEN) if method != 'Randaugment' else Augmentor(NRA_N_M, input_len=INPUT_LEN)
                    # Disable augmentation during fine-tuning
                    if FORBID_AUG:
                        AUG_METHOD = 'no_aug'
                    repeat_experiment(augmentor)

    end = time.time()
    print(end - start, 's')
