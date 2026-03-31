import torch
import torch.nn as nn
import torch.utils.data as Data
import multiprocessing as mp
import datetime
import logging
from torch.autograd import Variable
from importlib import import_module
from RF.models.RF import getRF
from data_utils import *
from load_utils import *

NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 200  # Batch size
LR = 0.0005  # Learning rate
NB_EPOCH = 30   # Number of training epoch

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
# N_M = (2, 1)
# train_samples = [5]
# epoch_nums = [30, 50, 100]
# ==============================================================================================
NUM_WORKERS = 20
RESULTS_DIR = r'./results'


def load_data(dataset_dir=DATASET_DIR):
    full_dict = load_data_dict_from_directory(dataset_dir, NB_CLASSES, train_sample + val_sample + test_sample)
    train_data_dict, val_data_dict, test_data_dict = split_dataset(full_dict, NB_CLASSES, val_sample, test_sample)
    val_data_dict = data_dict_format_transformation(val_data_dict, INPUT_LEN)
    train_data_dict = data_dict_format_transformation(train_data_dict, INPUT_LEN)
    test_data_dict = data_dict_format_transformation(test_data_dict, INPUT_LEN)
    return train_data_dict, val_data_dict, test_data_dict


def adjust_learning_rate(optimizer, echo):
    lr = LR * (0.2 ** (echo / NB_EPOCH))
    for para_group in optimizer.param_groups:
        para_group['lr'] = lr


def get_result(output, true_y):
    pred_y = torch.max(output, 1)[1].data.numpy().squeeze()
    accuracy = (pred_y == true_y.numpy()).sum().item() * 1.0 / float(true_y.size(0))
    return pred_y, accuracy


def train_val():
    train_data, val_data, test_data = load_data()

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

    print("Building and training RF model")
    model = getRF(NB_CLASSES)
    model = model.cuda()
    loss_func = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_score = 0.

    for epoch in range(NB_EPOCH):
        model.train()
        for step, (tr_x, tr_y) in enumerate(train_loader):
            batch_x = Variable(tr_x.cuda())
            batch_y = Variable(tr_y.cuda())
            output = model(batch_x)
            _, accuracy = get_result(output.cpu(), tr_y.cpu())
            del batch_x
            loss = loss_func(output, batch_y)
            del batch_y
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            del output

        model.eval()
        nb_correct = 0
        total_samples = 0  # to keep track of the total samples processed

        for step, (tr_x, tr_y) in enumerate(val_loader):
            inputs = Variable(tr_x.cuda())
            labels = Variable(tr_y.cuda())
            outputs = model(inputs)
            outputs = outputs.cpu()
            pred_y = torch.max(outputs, 1)[1].data.numpy().squeeze()
            current_batch_size = inputs.size(0)
            nb_correct += (pred_y == labels.cpu().numpy()).sum().item()
            total_samples += current_batch_size

        # Calculate accuracy using total_samples to avoid issues with the last batch
        score = nb_correct / total_samples * 100
        print('Epoch', epoch)
        print("Validating accuracy:", score)

        if score >= best_score:
            best_score = score
            torch.save({'state_dict': model.state_dict()}, MODEL_PATH)
        print('best_score: ', best_score)


def test():
    _, _, test_data = load_data(dataset_dir=DATASET_DIR)
    x, y = process_dataset(test_data, NUM_WORKERS)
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
    nb_correct = 0
    total_samples = 0  # to keep track of the total samples processed

    for step, (tr_x, tr_y) in enumerate(test_loader):
        inputs = Variable(tr_x.cuda())
        labels = Variable(tr_y.cuda())
        outputs = model(inputs)
        outputs = outputs.cpu()
        pred_y = torch.max(outputs, 1)[1].data.numpy().squeeze()
        current_batch_size = inputs.size(0)
        nb_correct += (pred_y == labels.cpu().numpy()).sum().item()
        total_samples += current_batch_size

    # Calculate accuracy using total_samples to avoid issues with the last batch
    score = nb_correct / total_samples * 100
    print("Evaluating accuracy:", score)
    return score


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


if __name__ == '__main__':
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
                    NB_EPOCH = epoch_num
                    MODEL_PATH = rf'./checkpoints/no_aug-epoch_num-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                    print(f"Running experiment with train_sample = {train_sample} and epoch_num = {epoch_num}")
                    repeat_experiment(extra_info=epoch_num)

    end = time.time()
    print(end - start, 's')
