import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch import Tensor
import numpy as np
import math
import os
from os.path import join
import pickle as pkl
from tqdm import tqdm
from torchvision import transforms, utils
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
val_sample = 25
test_sample = 50

# DATASET_DIR = r'/NRA_datasets/pretrain'
# DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
DATASET_DIR = r'/NRA_datasets/surakav/undef'
# ==============================================================================================
# Single experiment settings
# train_sample = 5
# MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
# REPEAT_TIMES = 5
# # MODE = 'train'   # train: train&val at DATASET_DIR
# # MODE = 'test'   # test: test at DATASET_DIR
# MODEL_PATH = rf'./checkpoints/no_aug-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
# ==============================================================================================
# Multiple repeat experiment settings
REPEAT_TIMES = 5
MODE = 'multiple repeat'   # repeat multiple experiment settings
train_samples = [1, 5, 10]
# ==============================================================================================
# Variable Randaugment class_num experiment settings
# REPEAT_TIMES = 5
# DATASET_DIR = [r'/NRA_datasets/homepage',
#                r'/NRA_datasets/pretrain']
# MODE = 'other_class_num'   # repeat multiple experiment settings
# train_samples = [5]
# class_nums = [10, 20, 50, 200]
# ==============================================================================================
# Variable Randaugment epoch_num experiment settings
# REPEAT_TIMES = 5
# MODE = 'other_epoch_num'   # repeat multiple experiment settings
# train_samples = [5]
# epoch_nums = [30, 50, 100]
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


def initialize(resume=False):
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

    trainloader, valloader, testloader, classes = load_custom_data(DATASET_DIR, NB_CLASSES,
                                                                   train_sample, val_sample, test_sample,
                                                                   aug_method=None, augmentor=None,
                                                                   batch_size=BATCH_SIZE,
                                                                   tr_transforms=general_transforms,
                                                                   te_transforms=general_transforms,
                                                                   workers=NUM_WORKERS,
                                                                   )
    gc.collect()

    # # # # # #
    # define base metaformer model
    # # # # # #
    model = DFNet(NB_CLASSES, input_channels, **model_config)
    model = model.to(device)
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


def train_val():
    device, model, criterion, optimizer, scheduler, params, trainloader, valloader, _ = initialize()

    history = {}
    best_score = 0.
    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
               trainloader, eval_only=False, desc=f"Epoch {epoch} Train")
        metrics = {'tr_loss': train_loss, 'tr_acc': train_acc}

        model.eval()
        with torch.no_grad():
            val_loss, val_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
               valloader, eval_only=True, desc=f"Epoch {epoch} Val.")
        metrics.update({'val_loss': val_loss, 'val_acc': val_acc})

        if val_acc >= best_score:
            best_score = val_acc
            print(f"Saving new best model to {MODEL_PATH}...")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": optimizer.state_dict(),
            }, MODEL_PATH)

        history[epoch] = metrics

        if scheduler is not None:
            scheduler.step()

    return history


def test():
    device, model, criterion, optimizer, scheduler, params, _, _, testloader = initialize(resume=True)
    model.eval()
    with torch.no_grad():
        test_loss, test_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
               testloader, eval_only=True, desc="Test")
    print(f"Test Loss: {test_loss:.4f}  Test Accuracy: {test_acc:.4f}")
    return test_acc * 100


def repeat_experiment(extra_info=None):
    timestamp = datetime.datetime.now().strftime('%y-%m-%d-%H-%M-%S')
    dataset_name = os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else MODE
    log_filename = f'{RESULTS_DIR}/no_aug-{dataset_name}-N{train_sample}-{timestamp}.log'
    # Create a logger object
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_filename, 'a')
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    if MODE == 'other_class_num':
        logger.info(f"other_class_num settings: class_num: {extra_info}")
    elif MODE == 'other_epoch_num':
        logger.info(f"other_epoch_num settings: epoch_num: {extra_info}")
    scores = []
    for i in range(REPEAT_TIMES):
        print(f"Running experiment iteration {i+1}/{REPEAT_TIMES}")
        train_val()
        score = test()
        scores.append(score)
        logger.info(f"NO.{i+1} Test Score: {score}")
    avg_score = np.mean(scores)
    std_score = np.std(scores)
    summary = f"Average Score: {avg_score}, Standard Deviation: {std_score}"
    logger.info(summary)
    print(summary)


if __name__ == "__main__":
    import time
    start = time.time()
    if MODE == 'train':
        train_val()
        test()
    elif MODE == 'test':
        test()
    else:
        if MODE == 'single repeat':
            repeat_experiment()
        if MODE == 'multiple repeat':
            for sample in train_samples:
                # Update global variables
                train_sample = sample
                # Simultaneously update the model save path to ensure that the experimental results of different
                # combinations do not overwrite each other
                MODEL_PATH = rf'./checkpoints/no_aug-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                print(f"Running experiment with train_sample = {train_sample}")
                # Execute training and testing
                repeat_experiment()
        elif MODE == 'other_class_num':
            for sample in train_samples:
                for c_num in class_nums:
                    train_sample = sample
                    NB_CLASSES = c_num
                    MODEL_PATH = rf'./checkpoints/no_aug-class_num{NB_CLASSES}-N{train_sample}-best.pth'
                    print(f"Running experiment with train_sample = {train_sample} and class_num = {c_num}")
                    repeat_experiment(extra_info=c_num)
        elif MODE == 'other_epoch_num':
            for sample in train_samples:
                for epoch_num in epoch_nums:
                    train_sample = sample
                    EPOCHS = epoch_num
                    MODEL_PATH = rf'./checkpoints/no_aug-epoch_num-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                    print(f"Running experiment with train_sample = {train_sample} and epoch_num = {epoch_num}")
                    repeat_experiment(extra_info=epoch_num)

    end = time.time()
    print(end - start, 's')
