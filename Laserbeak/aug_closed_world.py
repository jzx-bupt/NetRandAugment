import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch import Tensor
import numpy as np
import math
import os
from os.path import join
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
from augmentor import Augmentor

# Custom settings
NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
CONFIG_JSON = r'/NRA/Laserbeak/configs/laserbeak.json'
LR = 2e-3
BATCH_SIZE = 64
EPOCHS = 200

val_sample = 50
test_sample = 100

# DATASET_DIR = r'/NRA_datasets/pretrain'
DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
# ==============================================================================================
# # Single experiment settings
# MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
# REPEAT_TIMES = 5
# # MODE = 'train'   # train: train&val at DATASET_DIR
# # MODE = 'test'   # test: test at DATASET_DIR
# # AUG_METHOD = 'random'
# # AUG_METHOD = 'NetAugment'
# AUG_METHOD = ['replace_peer_bursts', 'generate_linear_interpolation', 'alter_incoming_bursts']
# # AUG_METHOD = 'swap_burst_pairs'
# # AUG_METHOD = 'alter_incoming_bursts'
# # AUG_METHOD = 'insert_outgoing_bursts'
# # AUG_METHOD = 'merge_incoming_bursts'
# # AUG_METHOD = 'inject_or_remove_packets'
# # AUG_METHOD = 'add_overlapping_segment'
# # AUG_METHOD = 'replace_peer_bursts'
# # AUG_METHOD = 'generate_linear_interpolation'
# train_sample = 5
# MODEL_PATH = rf'./checkpoints/{AUG_METHOD}-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
# augmentor = Augmentor(input_len=INPUT_LEN)
# ==============================================================================================
# Multiple repeat experiment settings
# REPEAT_TIMES = 5
# MODE = 'multiple repeat'   # repeat multiple experiment settings
# AUG_METHODS = ['add_overlapping_segment']
# train_samples = [90]
# augmentor = Augmentor(input_len=INPUT_LEN)
# ==============================================================================================
# Randaugment settings
REPEAT_TIMES = 5
EPOCHS = 200
MODE = AUG_METHOD = 'Randaugment'
# train_samples = [10, 20, 90, 200]
train_samples = [5]
# N_M_groups = [(1,1), (1,2), (1,3), (1,4), (1,5)]
# ==============================================================================================
# # Randaugment transformation cumulative experiment settings
# REPEAT_TIMES = 5
# MODE = 'Randaugment_cumul'
# AUG_METHOD = 'Randaugment'
# N_M = (1, 5)
# train_samples = [5]
# avail_transformation_nums = [1, 2, 3, 4, 5, 6, 7]
# ==============================================================================================
# # # Variable Randaugment class_num experiment settings
# REPEAT_TIMES = 5
# DATASET_DIR = [r'/NRA_datasets/homepage',
#                r'/NRA_datasets/pretrain']
# MODE = 'Randaugment_class_num'   # repeat multiple experiment settings
# AUG_METHOD = 'Randaugment'
# N_M = (1, 4)
# train_samples = [5]
# class_nums = [10, 20, 50, 200]
# ==============================================================================================
# Variable Randaugment input_len experiment settings
# REPEAT_TIMES = 5
# MODE = 'Randaugment_input_len'   # repeat multiple experiment settings
# AUG_METHOD = 'Randaugment'
# N_M = (1, 4)
# train_samples = [5]
# input_lens = [3000]
# ==============================================================================================
# Variable Randaugment epoch_num experiment settings
# REPEAT_TIMES = 5
# MODE = 'Randaugment_epoch_num'   # repeat multiple experiment settings
# AUG_METHOD = 'Randaugment'
# N_M = (1, 4)
# train_samples = [5]
# epoch_nums = [30, 50, 100]
# ==============================================================================================
# Multiple repeat experiment settings
# MODE = 'Randaugment_sensitivity'   # repeat multiple experiment settings
# REPEAT_TIMES = 5
# EPOCHS = 200
# AUG_METHOD = 'Randaugment'
# train_samples = [5]
# N_M_groups = [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
#               (2, 2), (2, 3), (2, 4), (2, 5), (2, 6),]
# N_M_scales = [0.75, 1.0, 1.25]
# M_mask = False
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

    trainloader, valloader, testloader, classes = load_custom_data(DATASET_DIR, NB_CLASSES,
                                                                   train_sample, val_sample, test_sample,
                                                                   aug_method=AUG_METHOD, augmentor=augmentor,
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
            if inputs.size(0) <= 1:
                continue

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


def train_val(augmentor):
    device, model, criterion, optimizer, scheduler, params, trainloader, valloader, _ = initialize(augmentor)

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
    device, model, criterion, optimizer, scheduler, params, _, _, testloader = initialize(augmentor, resume=True)
    model.eval()
    with torch.no_grad():
        test_loss, test_acc = epoch_iter(device, model, criterion, optimizer, scheduler, params,
                                         testloader, eval_only=True, desc="Test")
    print(f"Test Loss: {test_loss:.4f}  Test Accuracy: {test_acc:.4f}")
    return test_acc * 100


def repeat_experiment(augmentor, extra_info=None):
    timestamp = datetime.datetime.now().strftime('%y-%m-%d-%H-%M-%S')
    dataset_name = os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else MODE
    log_filename = f'{RESULTS_DIR}/{AUG_METHOD}-{dataset_name}-N{train_sample}-{timestamp}.log'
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
        if type(AUG_METHOD) is list:
            logger.info(f"AUG_METHOD: {AUG_METHOD}")  # Write the updated parameters to the log
        elif AUG_METHOD in para_mappings.keys():
            relevant_params = {}
            params = para_mappings[AUG_METHOD]
            for para in params:
                relevant_params[para] = vars(augmentor)[para]
            logger.info(f"{AUG_METHOD} relevant settings: {relevant_params}")  # Write the updated parameters to the log
    elif MODE == 'Randaugment':
        logger.info(f"Randaugment settings: N={Randaugment_N}, M={Randaugment_M}")
    elif MODE == 'Randaugment_cumul':
        logger.info(f"Randaugment_cumul settings: N={N_M[0]}, M={N_M[1]}, "
                    f"available transformation number: {extra_info}")
    elif MODE == 'Randaugment_class_num':
        logger.info(f"Randaugment_class_num settings: N={N_M[0]}, M={N_M[1]}, "
                    f"class_num: {extra_info}")
    elif MODE == 'Randaugment_input_len':
        logger.info(f"Randaugment_input_len settings: N={N_M[0]}, M={N_M[1]}, "
                    f"input_len: {extra_info}")
    elif MODE == 'Randaugment_epoch_num':
        logger.info(f"Randaugment_epoch_num settings: N={N_M[0]}, M={N_M[1]}, "
                    f"epoch_num: {extra_info}")
    elif MODE == 'Randaugment_sensitivity':
        logger.info(f"Randaugment_sensitivity settings: N={Randaugment_N}, M={Randaugment_M}, "
                    f"scale: {extra_info[0]}, M_mask: {extra_info[1]}")

    scores = []
    for i in range(REPEAT_TIMES):
        print(f"Running experiment iteration {i + 1}/{REPEAT_TIMES}")
        train_val(augmentor)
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
        train_val(augmentor)
        test()
    elif MODE == 'test':
        test()
    else:
        if MODE == 'single repeat':
            repeat_experiment(augmentor)
        elif MODE == 'multiple repeat':
            # Iterate over all parameter combinations
            for method in AUG_METHODS:
                for sample in train_samples:
                    # Update global variables
                    AUG_METHOD = method
                    train_sample = sample
                    # Simultaneously update the model save path to ensure that the experimental results of different
                # combinations do not overwrite each other
                    MODEL_PATH = rf'./checkpoints/{AUG_METHOD}-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                    print(f"Running experiment with AUG_METHOD = {AUG_METHOD} and train_sample = {train_sample}")
                    # Execute training and testing
                    repeat_experiment(augmentor)
        elif MODE == 'Randaugment':
            for sample in train_samples:
                for Randaugment_N, Randaugment_M in N_M_groups:
                    train_sample = sample
                    augmentor = Augmentor((Randaugment_N, Randaugment_M))
                    MODEL_PATH = rf'./checkpoints/Randaugment-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                    print(f"Running experiment with Randaugment (N={Randaugment_N}, M={Randaugment_M}) "
                          f"and train_sample = {train_sample}")
                    repeat_experiment(augmentor)
        elif MODE == 'Randaugment_cumul':
            for sample in train_samples:
                for at_num in avail_transformation_nums:
                    train_sample = sample
                    augmentor = Augmentor(N_M)
                    augmentor.cut_off_candidate_augments(avail_num=at_num)
                    MODEL_PATH = rf'./checkpoints/Randaugment_cumul-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                    print(f"Running experiment with Randaugment_cumul (N={N_M[0]}, M={N_M[1]}) "
                          f", train_sample = {train_sample} and avail_transformation_num = {at_num}")
                    repeat_experiment(augmentor, extra_info=at_num)
        elif MODE == 'Randaugment_class_num':
            for sample in train_samples:
                for c_num in class_nums:
                    train_sample = sample
                    NB_CLASSES = c_num
                    augmentor = Augmentor(N_M)
                    MODEL_PATH = rf'./checkpoints/Randaugment_class_num{NB_CLASSES}-N{train_sample}-best.pth'
                    print(f"Running experiment with Randaugment_class_num (N={N_M[0]}, M={N_M[1]}) "
                          f", train_sample = {train_sample} and class_num = {c_num}")
                    repeat_experiment(augmentor, extra_info=c_num)
        elif MODE == 'Randaugment_input_len':
            for sample in train_samples:
                for input_len in input_lens:
                    train_sample = sample
                    INPUT_LEN = input_len
                    augmentor = Augmentor(N_M)
                    MODEL_PATH = rf'./checkpoints/Randaugment_input_len-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                    print(f"Running experiment with Randaugment_input_len (N={N_M[0]}, M={N_M[1]}) "
                          f", train_sample = {train_sample} and input_len = {input_len}")
                    repeat_experiment(augmentor, extra_info=input_len)
        elif MODE == 'Randaugment_epoch_num':
            for sample in train_samples:
                for epoch_num in epoch_nums:
                    train_sample = sample
                    EPOCHS = epoch_num
                    augmentor = Augmentor(N_M)
                    MODEL_PATH = rf'./checkpoints/Randaugment_epoch_num-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                    print(f"Running experiment with Randaugment_epoch_num (N={N_M[0]}, M={N_M[1]}) "
                          f", train_sample = {train_sample} and epoch_num = {epoch_num}")
                    repeat_experiment(augmentor, extra_info=epoch_num)
        elif MODE == 'Randaugment_sensitivity':
            for sample in train_samples:
                for scale in N_M_scales:
                    for Randaugment_N, Randaugment_M in N_M_groups:
                        train_sample = sample
                        augmentor = Augmentor((Randaugment_N, Randaugment_M, scale, M_mask))
                        MODEL_PATH = rf'./checkpoints/Randaugment-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                        print(f"Running experiment with Randaugment (N={Randaugment_N}, M={Randaugment_M}, scale={scale}, M_mask={M_mask}) "
                              f"and train_sample = {train_sample}")
                        repeat_experiment(augmentor, extra_info=(scale, M_mask))

    end = time.time()
    print(end - start, 's')
