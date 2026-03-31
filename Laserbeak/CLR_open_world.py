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
from sklearn.metrics import precision_score, recall_score, f1_score

# Custom settings
NB_CLASSES = 101  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
CONFIG_JSON = r'/NRA/Laserbeak/configs/laserbeak.json'
LR = 2e-3
BATCH_SIZE = 64
EPOCHS = 30

val_sample_fg = 50
test_sample_fg = 100
extra_sample_bg = 0

BGSET_DIR = r'/NRA_datasets/background'
DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
# ==============================================================================================
# # Single experiment settings
# # MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
# train_sample_fg = 90
# extra_sample_bg = 570000
# # REPEAT_TIMES = 5
# # MODE = 'train'   # train: train&val at DATASET_DIR
# MODE = 'test'   # test: test at DATASET_DIR
# # AUG_METHOD = 'no_aug'
# # AUG_METHOD = 'NetAugment'
# # AUG_METHOD = 'random'
# # AUG_METHOD = ['alter_incoming_bursts', 'replace_peer_bursts', 'generate_linear_interpolation']
# AUG_METHOD = 'Randaugment'
# NRA_N_M = (1, 1)
# PT_MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{1000}.pth'
# MODEL_PATH = rf'./checkpoints/CLR-open_world-{AUG_METHOD}-{os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else "custom"}-N{train_sample_fg}-best.pth'
# augmentor = Augmentor(input_len=INPUT_LEN) if AUG_METHOD != 'Randaugment' else Augmentor(NRA_N_M, input_len=INPUT_LEN)
# ==============================================================================================
# Multiple repeat experiment settings
MODE = 'multiple repeat'  # repeat multiple experiment settings
REPEAT_TIMES = 5
AUG_METHODS = ['Randaugment']
FORBID_AUG = False
NRA_N_M = (1, 1)
# train_fg_samples = [90]
# extra_bg_samples = [0, 30000, 140000, 570000]
train_fg_samples = [5, 10, 20, 90]
extra_bg_samples = [0]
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


def initialize(augmentor, extra_bg_sample=extra_sample_bg, resume=False):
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
        trainloader, valloader, testloader, classes = load_openworld_data(DATASET_DIR, NB_CLASSES,
                                                                          train_sample_fg, val_sample_fg, test_sample_fg,
                                                                          BGSET_DIR, extra_bg_sample,
                                                                          aug_method=None, augmentor=None,
                                                                          batch_size=BATCH_SIZE,
                                                                          tr_transforms=general_transforms,
                                                                          te_transforms=general_transforms,
                                                                          workers=NUM_WORKERS,
                                                                          )
    else:
        trainloader, valloader, testloader, classes = load_openworld_data(DATASET_DIR, NB_CLASSES,
                                                                          train_sample_fg, val_sample_fg, test_sample_fg,
                                                                          BGSET_DIR, extra_bg_sample,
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

    val_true_labels = []
    val_pred_labels = []

    with tqdm.tqdm(dataloader, desc=desc,
                   bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}',
                   dynamic_ncols=True) as pbar:

        for batch_idx, (inputs, labels, sample_sizes) in enumerate(pbar):

            inputs, labels = inputs.to(device), labels.to(device)
            if inputs.size(0) <= 1: continue

            # # # # #
            s = time.time()
            # start batch timer

            # forward pass
            # outputs = net(inputs, sample_sizes=sample_sizes)
            outputs = model(inputs)
            soft_res = F.softmax(outputs, dim=1)
            y_prob, y_pred = soft_res.max(1)

            loss = criterion(outputs, labels)

            # update epoch metrics
            epoch_loss += loss.item()
            epoch_acc += torch.sum(y_pred == labels).item()
            epoch_n += len(labels)

            # Collect the real labels and predicted results of each batch
            val_true_labels.extend(labels.cpu().numpy())
            val_pred_labels.extend(y_pred.cpu().numpy())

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

    # Calculate each metric of validation set
    accuracy = np.mean(np.array(val_true_labels) == np.array(val_pred_labels)) * 100
    precision = precision_score(val_true_labels, val_pred_labels, average='macro') * 100
    recall = recall_score(val_true_labels, val_pred_labels, average='macro') * 100
    f1 = f1_score(val_true_labels, val_pred_labels, average='macro') * 100

    return epoch_loss, epoch_acc, accuracy, precision, recall, f1


def no_aug_train_val():
    device, model, criterion, optimizer, scheduler, params, trainloader, valloader, _ = initialize(augmentor=None,
                                                                                                   extra_bg_sample=extra_sample_bg)

    history = {}
    best_score = 0.
    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_acc, _, _, _, _ = epoch_iter(device, model, criterion, optimizer, scheduler, params,
                                                       trainloader, eval_only=False, desc=f"Epoch {epoch} Train")
        metrics = {'tr_loss': train_loss, 'tr_acc': train_acc}

        model.eval()
        with torch.no_grad():
            val_loss, val_acc, accuracy, precision, recall, f1 = epoch_iter(device, model, criterion, optimizer,
                                                                            scheduler, params,
                                                                            valloader, eval_only=True,
                                                                            desc=f"Epoch {epoch} Val.")
        metrics.update({'val_loss': val_loss, 'val_acc': val_acc})

        print("Validation Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%".format(
            accuracy, precision, recall, f1))

        if f1 >= best_score:
            best_score = f1
            print(f"Saving new best model to {MODEL_PATH}...")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": optimizer.state_dict(),
            }, MODEL_PATH)

        history[epoch] = metrics

        # 如果使用调度器（scheduler），则更新
        if scheduler is not None:
            scheduler.step()

    return history


def aug_train_val(augmentor):
    device, model, criterion, optimizer, scheduler, params, trainloader, valloader, _ = initialize(augmentor,
                                                                                                   extra_sample_bg)

    history = {}
    best_score = 0.
    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_acc, _, _, _, _ = epoch_iter(device, model, criterion, optimizer, scheduler, params,
                                                       trainloader, eval_only=False, desc=f"Epoch {epoch} Train")
        metrics = {'tr_loss': train_loss, 'tr_acc': train_acc}

        model.eval()
        with torch.no_grad():
            val_loss, val_acc, accuracy, precision, recall, f1 = epoch_iter(device, model, criterion, optimizer,
                                                                            scheduler, params,
                                                                            valloader, eval_only=True,
                                                                            desc=f"Epoch {epoch} Val.")
        metrics.update({'val_loss': val_loss, 'val_acc': val_acc})

        print("Validation Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%".format(
            accuracy, precision, recall, f1))

        if f1 >= best_score:
            best_score = f1
            print(f"Saving new best model to {MODEL_PATH}...")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": optimizer.state_dict(),
            }, MODEL_PATH)

        history[epoch] = metrics

        # 如果使用调度器（scheduler），则更新
        if scheduler is not None:
            scheduler.step()

    return history


def test(extra_bg_sample):
    device, model, criterion, optimizer, scheduler, params, _, _, testloader = initialize(augmentor=None,
                                                                                          extra_bg_sample=extra_bg_sample,
                                                                                          resume=True)
    model.eval()
    with torch.no_grad():
        test_loss, test_acc, accuracy, precision, recall, f1 = epoch_iter(device, model, criterion, optimizer,
                                                                          scheduler, params,
                                                                          testloader, eval_only=True, desc="Test")
    print("extra_sample_bg:", extra_bg_sample)
    print("Test Accuracy: {:.2f}%".format(accuracy))
    print("Test Precision: {:.2f}%".format(precision))
    print("Test Recall: {:.2f}%".format(recall))
    print("Test F1 Score: {:.2f}%".format(f1))
    return accuracy, precision, recall, f1


def test_large_scale(extra_bg_sample: int, batch_size: int = 50000):
    """
    分批评估大规模测试集。
    当 extra_bg_sample 很大时，原 testloader 一次性加载可能 OOM，
    此函数将原始 test_data_dict 拆分成多个子字典，逐批用 VanillaDataset + DataLoader 评估，
    最后汇总所有子批次的指标。
    """
    # 1. 从原始字典里取出 test_data_dict
    fg_total = train_sample_fg + val_sample_fg + test_sample_fg
    bg_total = (NB_CLASSES - 1) * fg_total + extra_bg_sample

    full_dict = load_data_dict_open_world(
        DATASET_DIR,
        NB_CLASSES,
        fg_total,
        transform_file_location(BGSET_DIR),
        bg_total
    )
    _, _, test_data_dict = split_dataset_openworld(
        full_dict, NB_CLASSES,
        train_sample_fg, val_sample_fg, test_sample_fg
    )
    # 2. 准备 DataProcessor + 转换管道
    with open(transform_file_location(CONFIG_JSON), 'r') as f:
        model_config = json.load(f)
    if INPUT_LEN is not None:
        model_config['input_size'] = INPUT_LEN
    processor = DataProcessor(model_config['feature_list'])
    general_transforms = [
        ToTensor(),
        ToProcessed(processor),
    ]
    # 3. 拆成 N 个子批次
    total = len(test_data_dict['label'])
    all_true = []
    all_pred = []

    model = load_pretrained_model().cuda()
    resume = torch.load(MODEL_PATH)
    model.load_state_dict(resume['model'])

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        # 4. 构造子字典
        sub_dict = {
            'converted_mat': [],
            'label': []
        }
        for idx in range(start, end):
            t_seq = test_data_dict['data'][idx]['time']
            d_seq = test_data_dict['data'][idx]['direction']
            mat   = get_converted_mat(t_seq, d_seq)
            sub_dict['converted_mat'].append(mat)
            sub_dict['label'].append(test_data_dict['label'][idx])
        # 5. 构造 Dataset & DataLoader
        subset = VanillaDataset(sub_dict, transform=transforms.Compose(general_transforms))
        loader = torch.utils.data.DataLoader(
            subset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            collate_fn=collate_and_pad,
            pin_memory=False,
        )
        # 6. 对这个子 DataLoader 进行推理
        with torch.no_grad():
            for xb, yb, _ in loader:
                xb, yb = xb.cuda(), yb.cuda()
                out = model(xb)
                # LaserbeakCLR 最后一行通常用 softmax + max：
                probs = F.softmax(out, dim=1)
                preds = probs.argmax(dim=1)

                all_true.extend(yb.cpu().tolist())
                all_pred.extend(preds.cpu().tolist())

        # 清理
        del subset, loader
        torch.cuda.empty_cache()

    # 7. 汇总指标
    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    accuracy = (all_true == all_pred).mean() * 100
    precision = precision_score(all_true, all_pred, average='macro') * 100
    recall = recall_score(all_true, all_pred, average='macro') * 100
    f1 = f1_score(all_true, all_pred, average='macro') * 100

    print(f"[LargeScale Test] extra_bg={extra_bg_sample}, "
          f"Acc={accuracy:.2f}%, P={precision:.2f}%, R={recall:.2f}%, F1={f1:.2f}%")
    return accuracy, precision, recall, f1


def repeat_experiment(augmentor, extra_bg_samples):
    timestamp = datetime.datetime.now().strftime('%y-%m-%d-%H-%M-%S')
    dataset_name = os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else MODE
    log_filename = f'{RESULTS_DIR}/CLR-open_world-{AUG_METHOD}-{dataset_name}-N{train_sample_fg}' \
                   f'-extra_bg{extra_bg_samples}-{timestamp}.log'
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
    scores_dict = {f'extra_bg{ex_bg_num}':
                       {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-score': []} for ex_bg_num in
                   extra_bg_samples}
    logger.info(f"N={train_sample_fg}")
    for i in range(REPEAT_TIMES):
        print(f"Running experiment iteration {i + 1}/{REPEAT_TIMES}")
        aug_train_val(augmentor) if AUG_METHOD != 'no_aug' else no_aug_train_val()
        for ex_bg_num in extra_bg_samples:
            acc, pre, rec, f1 = test(extra_bg_sample=ex_bg_num) if ex_bg_num < 50000 else test_large_scale(ex_bg_num)
            scores_dict[f"extra_bg{ex_bg_num}"]['Accuracy'].append(acc)
            scores_dict[f"extra_bg{ex_bg_num}"]['Precision'].append(pre)
            scores_dict[f"extra_bg{ex_bg_num}"]['Recall'].append(rec)
            scores_dict[f"extra_bg{ex_bg_num}"]['F1-score'].append(f1)
            summary = f"NO.{i + 1} extra_bg{ex_bg_num} Test Score: "
            for metric, score in scores_dict[f"extra_bg{ex_bg_num}"].items():
                summary += f'{metric}: {score[i]:.2f}, '
            logger.info(summary)
    for ex_bg_num in extra_bg_samples:
        logger.info(f'extra_bg{ex_bg_num} results:')
        print(f'extra_bg{ex_bg_num} results:')
        for metric, scores in scores_dict[f"extra_bg{ex_bg_num}"].items():
            avg_score = np.mean(scores)
            std_score = np.std(scores)
            summary = f"Average {metric}: {avg_score:.2f}, Standard Deviation: {std_score:.2f}"
            logger.info(summary)
            print(summary)


if __name__ == "__main__":
    import time
    start = time.time()
    if MODE == 'train':
        aug_train_val(augmentor) if AUG_METHOD != 'no_aug' else no_aug_train_val()
        test(extra_sample_bg) if extra_sample_bg < 50000 else test_large_scale(extra_sample_bg)
    elif MODE == 'test':
        test(extra_sample_bg) if extra_sample_bg < 50000 else test_large_scale(extra_sample_bg)
    else:
        if MODE == 'single repeat':
            repeat_experiment(augmentor, [extra_sample_bg])
        elif MODE == 'multiple repeat':
            # Iterate over all parameter combinations
            for method in AUG_METHODS:
                # Update global variables
                AUG_METHOD = method
                PT_MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{1000}.pth'
                for sample in train_fg_samples:
                    # Update global variables
                    train_sample_fg = sample
                    # Simultaneously update the model save path to ensure that the experimental results of different
                # combinations do not overwrite each other
                    dataset_name = 'custom' if type(DATASET_DIR) != str else os.path.basename(DATASET_DIR)
                    MODEL_PATH = rf'./checkpoints/CLR-open_world-{AUG_METHOD}-{dataset_name}-N{train_sample_fg}-best.pth'
                    print(f"Running experiment with AUG_METHOD = {AUG_METHOD} and train_sample = {train_sample_fg}")
                    # Execute training and testing
                    augmentor = Augmentor(input_len=INPUT_LEN) if method != 'Randaugment' else Augmentor(NRA_N_M, input_len=INPUT_LEN)
                    # Disable augmentation during fine-tuning
                    if FORBID_AUG:
                        AUG_METHOD = 'no_aug'
                    repeat_experiment(augmentor, extra_bg_samples)

    end = time.time()
    print(end - start, 's')
