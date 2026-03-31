import torch
import torch.nn as nn
import torch.optim as optim
import math
import datetime
import logging
from DF.models.DF import DFNet
from load_utils import *
from data_utils import *

NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 128  # Batch size
LR = 0.002  # Learning rate
NB_EPOCH = 30   # Number of training epoch

VERBOSE = 2  # Output display mode
INPUT_SHAPE = (INPUT_LEN, 1)

# val_sample = 50
# test_sample = 100
val_sample = 25
test_sample = 50

# DATASET_DIR = r'/NRA_datasets/pretrain'
# DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
DATASET_DIR = r'/NRA_datasets/surakav/undef'
# ==============================================================================================
# # Single experiment settings
# train_sample = 5
# MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
# REPEAT_TIMES = 5
# # MODE = 'train'   # train: train&val at DATASET_DIR
# # MODE = 'test'   # test: test at DATASET_DIR
# MODEL_PATH = rf'./checkpoints/no_aug-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
# ==============================================================================================
# Multiple repeat experiment settings
MODE = 'multiple repeat'   # repeat multiple experiment settings
REPEAT_TIMES = 5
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


def load_data(dataset_dir=DATASET_DIR):
    full_dict = load_data_dict_from_directory(dataset_dir, NB_CLASSES, train_sample + val_sample + test_sample)
    train_data_dict, val_data_dict, test_data_dict = split_dataset(full_dict, NB_CLASSES, val_sample, test_sample)
    train_data_dict['data'] = [sample_dict['direction'] for sample_dict in train_data_dict['data']]
    val_data_dict['data'] = [sample_dict['direction'] for sample_dict in val_data_dict['data']]
    test_data_dict['data'] = [sample_dict['direction'] for sample_dict in test_data_dict['data']]
    return train_data_dict, val_data_dict, test_data_dict


def train_val():
    train_data, val_data, _ = load_data()

    train_size = len(train_data['data'])
    train_indexes = np.arange(train_size)
    np.random.shuffle(train_indexes)
    train_generator = DataGenerator().generate(train_data, train_indexes, BATCH_SIZE, INPUT_LEN)

    val_size = len(val_data['data'])
    val_indexes = np.arange(val_size)
    np.random.shuffle(val_indexes)
    val_generator = DataGenerator().generate(val_data, val_indexes, BATCH_SIZE, INPUT_LEN)

    print("Building and training DF model")
    model = DFNet(input_shape=INPUT_SHAPE, classes=NB_CLASSES).cuda()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adamax(model.parameters(), lr=LR)

    nb_train_iter = math.ceil(train_size / BATCH_SIZE)
    nb_val_iter = math.ceil(val_size / BATCH_SIZE)

    best_score = 0.

    for epoch in range(NB_EPOCH):
        model.train()
        nb_iter = 0
        for x, y in train_generator:
            inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
            labels = torch.tensor(y, dtype=torch.long).cuda()
            outputs = model(inputs)
            optimizer.zero_grad()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            nb_iter += 1
            if nb_iter == nb_train_iter:
                break

        model.eval()
        nb_iter = 0
        nb_correct = 0
        total_samples = 0  # to keep track of the total samples processed

        for x, y in val_generator:
            inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
            labels = torch.tensor(y, dtype=torch.long).cuda()
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            current_batch_size = inputs.size(0)
            nb_correct += (predicted == labels).sum().item()
            total_samples += current_batch_size

            nb_iter += 1
            if nb_iter == nb_val_iter:
                break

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

    test_size = len(test_data['data'])
    test_indexes = np.arange(test_size)
    np.random.shuffle(test_indexes)
    test_generator = DataGenerator().generate(test_data, test_indexes, BATCH_SIZE, INPUT_LEN)

    print("Evaluating DF model")
    model = DFNet(input_shape=INPUT_SHAPE, classes=NB_CLASSES).cuda()
    state_dict = torch.load(MODEL_PATH)['state_dict']
    model.load_state_dict(state_dict)

    nb_test_iter = math.ceil(test_size / BATCH_SIZE)
    model.eval()
    predicted_labels, true_labels = [], []
    nb_iter = 0
    nb_correct = 0
    total_samples = 0  # to keep track of the total samples processed

    for x, y in test_generator:
        inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
        labels = torch.tensor(y, dtype=torch.long).cuda()
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)

        current_batch_size = inputs.size(0)
        nb_correct += (predicted == labels).sum().item()
        total_samples += current_batch_size

        true_labels.extend(labels.cpu().numpy())
        predicted_labels.extend(predicted.cpu().numpy())

        nb_iter += 1
        if nb_iter == nb_test_iter:
            break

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
