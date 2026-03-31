import torch
import torch.nn as nn
import torch.utils.data as Data
import datetime
import logging
from torch.autograd import Variable
from augmentor import Augmentor
from RF.models.RF import getRF
from data_utils import *
from load_utils import *
from sklearn.metrics import precision_score, recall_score, f1_score

NB_CLASSES = 101  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 200  # Batch size
LR = 5e-4  # Learning rate
NB_EPOCH = 30   # Number of training epoch

val_sample_fg = 50
test_sample_fg = 100
extra_sample_bg = 0

BGSET_DIR = r'/NRA_datasets/background'
DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
# DATASET_DIR = [r'/NRA_datasets/subpages',
#                r'/NRA_datasets/subpages cached']
# ==============================================================================================
# Single experiment settings
# MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
# train_sample_fg = 10
# extra_sample_bg = 570000
# # REPEAT_TIMES = 5
# # MODE = 'train'   # train: train&val at DATASET_DIR
# MODE = 'test'   # test: test at DATASET_DIR
# AUG_METHOD = 'no_aug'
# # AUG_METHOD = 'NetAugment'
# # AUG_METHOD = 'random'
# # AUG_METHOD = ['swap_burst_pairs', 'insert_outgoing_bursts',
# #               'replace_peer_bursts', 'generate_linear_interpolation']
# # AUG_METHOD = ['swap_burst_pairs', 'replace_peer_bursts', 'generate_linear_interpolation']
# # AUG_METHOD = 'Randaugment'
# NRA_N_M = (1, 5)
# # PT_MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{1000}.pth'
# MODEL_PATH = rf'./checkpoints/CLR-open_world-{AUG_METHOD}-{os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else "custom"}-N{train_sample_fg}-best.pth'
# augmentor = Augmentor(input_len=INPUT_LEN) if AUG_METHOD != 'Randaugment' else Augmentor(NRA_N_M, input_len=INPUT_LEN)
# ==============================================================================================
# # Multiple repeat experiment settings
MODE = 'multiple repeat'   # repeat multiple experiment settings
REPEAT_TIMES = 5
AUG_METHODS = ['Randaugment']
FORBID_AUG = True
NRA_N_M = (1, 5)
# train_fg_samples = [90]
# extra_bg_samples = [0, 30000, 140000, 570000]
train_fg_samples = [5, 10, 20, 90]
extra_bg_samples = [0]
# ==============================================================================================
NUM_WORKERS = 20
RESULTS_DIR = r'./results'


def load_data(dataset_dir=DATASET_DIR, extra_bg_sample=extra_sample_bg):
    fg_sample_per_class = train_sample_fg + val_sample_fg + test_sample_fg
    bg_num_sample = (NB_CLASSES - 1) * fg_sample_per_class + extra_bg_sample
    full_dict = load_data_dict_open_world(dataset_dir, NB_CLASSES, fg_sample_per_class,
                                          BGSET_DIR, bg_num_sample)
    train_data_dict, val_data_dict, test_data_dict = split_dataset_openworld(full_dict, NB_CLASSES,
                                                                             train_sample_fg, val_sample_fg, test_sample_fg)
    train_data_dict = data_dict_format_transformation(train_data_dict, INPUT_LEN)
    val_data_dict = data_dict_format_transformation(val_data_dict, INPUT_LEN)
    test_data_dict = data_dict_format_transformation(test_data_dict, INPUT_LEN)
    return train_data_dict, val_data_dict, test_data_dict


def load_pretrained_model():
    model = getRF(NB_CLASSES)
    print("Loading the pretrained model in ", PT_MODEL_PATH)
    checkpoint = torch.load(PT_MODEL_PATH)
    for k in list(checkpoint.keys()):
        if k.startswith('backbone.'):
            if k.split('.')[1] == 'features' and int(k.split('.')[2]) >= 19:
                continue
            new_keyword = k[len("backbone."):]
            checkpoint[new_keyword] = checkpoint[k]
        del checkpoint[k]
    log = model.load_state_dict(checkpoint, strict=False)
    assert log.missing_keys == ['features.19.weight', 'features.19.bias', 'features.20.weight', 'features.20.bias',
                                'features.20.running_mean', 'features.20.running_var']
    return model


def adjust_learning_rate(optimizer, echo):
    lr = LR * (0.2 ** (echo / NB_EPOCH))
    for para_group in optimizer.param_groups:
        para_group['lr'] = lr


def get_result(output, true_y):
    pred_y = torch.max(output, 1)[1].data.numpy().squeeze()
    accuracy = (pred_y == true_y.numpy()).sum().item() * 1.0 / float(true_y.size(0))
    return pred_y, accuracy


def no_aug_train_val():
    train_data, val_data, _ = load_data()

    x, y = process_dataset(train_data, NUM_WORKERS)
    train_x = torch.unsqueeze(torch.from_numpy(x), dim=1).type(torch.FloatTensor)
    train_x = train_x.view(train_x.size(0), 1, 2, -1)
    train_y = torch.from_numpy(y).type(torch.LongTensor)
    train_data = Data.TensorDataset(train_x, train_y)
    train_loader = Data.DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True)

    x, y = process_dataset(val_data, NUM_WORKERS)
    val_x = torch.unsqueeze(torch.from_numpy(x), dim=1).type(torch.FloatTensor)
    val_x = val_x.view(val_x.size(0), 1, 2, -1)
    val_y = torch.from_numpy(y).type(torch.LongTensor)
    val_data = Data.TensorDataset(val_x, val_y)
    val_loader = Data.DataLoader(dataset=val_data, batch_size=BATCH_SIZE, shuffle=True)

    print("Building and training RFCLR model")
    model = load_pretrained_model().cuda()
    loss_func = nn.CrossEntropyLoss()
    # optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.001)   # 原始设计——不适用于训练集N≤90的场景
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_score = 0.

    for epoch in range(NB_EPOCH):
        model.train()
        # adjust_learning_rate(optimizer, epoch)    # 原始设计——不适用于训练集N≤90的场景
        for step, (tr_x, tr_y) in enumerate(train_loader):
            batch_x = Variable(tr_x.cuda())
            batch_y = Variable(tr_y.cuda())
            output = model(batch_x)
            del batch_x
            loss = loss_func(output, batch_y)
            del batch_y
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            del output

        model.eval()
        total_samples = 0  # to keep track of the total samples processed
        val_true_labels = []
        val_pred_labels = []

        for step, (tr_x, tr_y) in enumerate(val_loader):
            inputs = Variable(tr_x.cuda())
            labels = Variable(tr_y.cuda())
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            current_batch_size = inputs.size(0)
            total_samples += current_batch_size
            # Collect the real labels and predicted results of each batch
            val_true_labels.extend(labels.cpu().numpy())
            val_pred_labels.extend(predicted.cpu().numpy())

        # Calculate each metric of validation set
        accuracy = np.mean(np.array(val_true_labels) == np.array(val_pred_labels)) * 100
        precision = precision_score(val_true_labels, val_pred_labels, average='macro') * 100
        recall = recall_score(val_true_labels, val_pred_labels, average='macro') * 100
        f1 = f1_score(val_true_labels, val_pred_labels, average='macro') * 100
        print('Epoch', epoch)
        print("Validation Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%".format(
            accuracy, precision, recall, f1))

        if f1 >= best_score:
            best_score = f1
            torch.save({'state_dict': model.state_dict()}, MODEL_PATH)
        print('Best F1 Score: ', best_score)


def aug_train_val(augmentor):
    train_data, val_data, _ = load_data()

    train_data = OnlineAugData(train_data, augmentor, AUG_METHOD)
    train_loader = Data.DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    x, y = process_dataset(val_data, NUM_WORKERS)
    val_x = torch.unsqueeze(torch.from_numpy(x), dim=1).type(torch.FloatTensor)
    val_x = val_x.view(val_x.size(0), 1, 2, -1)
    val_y = torch.from_numpy(y).type(torch.LongTensor)
    val_data = Data.TensorDataset(val_x, val_y)
    val_loader = Data.DataLoader(dataset=val_data, batch_size=BATCH_SIZE, shuffle=True)

    print("Building and training RFCLR model")
    model = load_pretrained_model().cuda()
    loss_func = nn.CrossEntropyLoss()
    # optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.001)   # 原始设计——不适用于训练集N≤90的场景
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_score = 0.

    for epoch in range(NB_EPOCH):
        model.train()
        # adjust_learning_rate(optimizer, epoch)    # 原始设计——不适用于训练集N≤90的场景
        for step, (tr_x, tr_y) in enumerate(tqdm.tqdm(train_loader, desc="Generating augmentation")):
            batch_x = Variable(tr_x.cuda())
            batch_y = Variable(tr_y.cuda())
            output = model(batch_x)
            del batch_x
            loss = loss_func(output, batch_y)
            del batch_y
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            del output

        model.eval()
        total_samples = 0  # to keep track of the total samples processed
        val_true_labels = []
        val_pred_labels = []

        for step, (tr_x, tr_y) in enumerate(val_loader):
            inputs = Variable(tr_x.cuda())
            labels = Variable(tr_y.cuda())
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            current_batch_size = inputs.size(0)
            total_samples += current_batch_size
            # Collect the real labels and predicted results of each batch
            val_true_labels.extend(labels.cpu().numpy())
            val_pred_labels.extend(predicted.cpu().numpy())

        # Calculate each metric of validation set
        accuracy = np.mean(np.array(val_true_labels) == np.array(val_pred_labels)) * 100
        precision = precision_score(val_true_labels, val_pred_labels, average='macro') * 100
        recall = recall_score(val_true_labels, val_pred_labels, average='macro') * 100
        f1 = f1_score(val_true_labels, val_pred_labels, average='macro') * 100
        print('Epoch', epoch)
        print("Validation Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%".format(
            accuracy, precision, recall, f1))

        if f1 >= best_score:
            best_score = f1
            torch.save({'state_dict': model.state_dict()}, MODEL_PATH)
        print('Best F1 Score: ', best_score)


def test(extra_bg_sample):
    _, _, test_data = load_data(dataset_dir=DATASET_DIR, extra_bg_sample=extra_bg_sample)
    x, y = process_dataset(test_data)
    test_x = torch.unsqueeze(torch.from_numpy(x), dim=1).type(torch.FloatTensor)
    test_x = test_x.view(test_x.size(0), 1, 2, -1)
    test_y = torch.from_numpy(y).type(torch.LongTensor)
    test_data = Data.TensorDataset(test_x, test_y)
    test_loader = Data.DataLoader(dataset=test_data, batch_size=BATCH_SIZE, shuffle=True)

    print("Evaluating RFCLR model")
    model = getRF(NB_CLASSES).cuda()
    state_dict = torch.load(MODEL_PATH)['state_dict']
    model.load_state_dict(state_dict)

    model.eval()
    test_true_labels, test_pred_labels = [], []
    total_samples = 0  # to keep track of the total samples processed

    for step, (tr_x, tr_y) in enumerate(test_loader):
        inputs = Variable(tr_x.cuda())
        labels = Variable(tr_y.cuda())
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)

        current_batch_size = inputs.size(0)
        total_samples += current_batch_size

        test_true_labels.extend(labels.cpu().numpy())
        test_pred_labels.extend(predicted.cpu().numpy())

    # Calculate each metric of test set
    accuracy = np.mean(np.array(test_true_labels) == np.array(test_pred_labels)) * 100
    precision = precision_score(test_true_labels, test_pred_labels, average='macro') * 100
    recall = recall_score(test_true_labels, test_pred_labels, average='macro') * 100
    f1 = f1_score(test_true_labels, test_pred_labels, average='macro') * 100

    print("extra_sample_bg:", extra_bg_sample)
    print("Test Accuracy: {:.2f}%".format(accuracy))
    print("Test Precision: {:.2f}%".format(precision))
    print("Test Recall: {:.2f}%".format(recall))
    print("Test F1 Score: {:.2f}%".format(f1))

    return accuracy, precision, recall, f1


def test_large_scale(extra_bg_sample, batch_size=50000):
    """
    将原始 test_data 按 batch_size 拆分，分批调用 process_dataset + DataLoader
    最后汇总所有批次的预测和真实标签，计算整体 Accuracy / Precision / Recall / F1。
    """
    # 1. 取出原始测试集字典
    _, _, test_data = load_data(dataset_dir=DATASET_DIR, extra_bg_sample=extra_bg_sample)
    total = len(test_data['label'])

    all_true = []
    all_pred = []

    # 2. 分批处理
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        sub_dict = {
            'time':      test_data['time'][start:end],
            'direction': test_data['direction'][start:end],
            'label':     test_data['label'][start:end],
        }

        # 3. 并行提取特征
        x_batch, y_batch = process_dataset(sub_dict, n_jobs=NUM_WORKERS)
        # 转成张量并送入模型
        test_x = torch.from_numpy(x_batch).float().unsqueeze(1).cuda()  # (N,1,2,L)
        test_x = test_x.view(test_x.size(0), 1, 2, -1)
        test_y = torch.from_numpy(y_batch).long().cuda()

        dataset = Data.TensorDataset(test_x, test_y)
        loader  = Data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

        # 4. 加载模型权重（只做一次即可，可移到循环外）
        model = getRF(NB_CLASSES).cuda()
        state = torch.load(MODEL_PATH)['state_dict']
        model.load_state_dict(state)
        model.eval()

        # 5. 批次预测
        with torch.no_grad():
            for bx, by in loader:
                outputs   = model(bx)
                _, preds = torch.max(outputs, dim=1)
                all_true.extend(by.cpu().numpy().tolist())
                all_pred.extend(preds.cpu().numpy().tolist())

        # 6. 清理
        del x_batch, y_batch, test_x, test_y, dataset, loader, model
        torch.cuda.empty_cache()

    # 7. 汇总指标
    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    accuracy  = (all_true == all_pred).mean() * 100
    precision = precision_score(all_true, all_pred, average='macro') * 100
    recall    = recall_score(all_true, all_pred, average='macro') * 100
    f1        = f1_score(all_true, all_pred, average='macro') * 100

    print(f"[LargeScale Test] extra_bg={extra_bg_sample}, Acc={accuracy:.2f}%, "
          f"P={precision:.2f}%, R={recall:.2f}%, F1={f1:.2f}%")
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


if __name__ == '__main__':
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
