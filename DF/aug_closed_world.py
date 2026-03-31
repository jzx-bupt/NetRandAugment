import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as Data
import math
import datetime
import logging
from torch.autograd import Variable

from DF.models.DF import DFNet
from augmentor import Augmentor
from load_utils import *
from data_utils import *

NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 128  # Batch size
LR = 0.002  # Learning rate
NB_EPOCH = 200   # Number of training epoch

val_sample = 50
test_sample = 100

# DATASET_DIR = r'/NRA_datasets/pretrain'
DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
# ==============================================================================================
# Single experiment settings
# MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
# REPEAT_TIMES = 5
# # MODE = 'train'   # train: train&val at DATASET_DIR
# # MODE = 'test'   # test: test at DATASET_DIR
# # AUG_METHOD = 'random'
# # AUG_METHOD = 'NetAugment'
# # AUG_METHOD = ['swap_burst_pairs', 'replace_peer_bursts', 'generate_linear_interpolation']
# # AUG_METHOD = 'swap_burst_pairs'
# # AUG_METHOD = 'alter_incoming_bursts'
# # AUG_METHOD = 'insert_outgoing_bursts'
# # AUG_METHOD = 'merge_incoming_bursts'
# # AUG_METHOD = 'inject_or_remove_packets'
# # AUG_METHOD = 'add_overlapping_segment'
# # AUG_METHOD = 'replace_peer_bursts'
# AUG_METHOD = 'generate_linear_interpolation'
# train_sample = 90
# MODEL_PATH = rf'./checkpoints/{AUG_METHOD}-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
# augmentor = Augmentor(input_len=INPUT_LEN)
# ==============================================================================================
# Multiple repeat experiment settings
# REPEAT_TIMES = 5
# MODE = 'multiple repeat'   # repeat multiple experiment settings
# AUG_METHODS = ['NetAugment',
#                'random',
#                ['swap_burst_pairs', 'replace_peer_bursts', 'generate_linear_interpolation']
#                ]
# train_samples = [5]
# augmentor = Augmentor(input_len=INPUT_LEN)
# ==============================================================================================
# Randaugment experiment settings
REPEAT_TIMES = 5
NB_EPOCH = 200
MODE = AUG_METHOD = 'Randaugment'
train_samples = [10,20,90,200]
N_M_groups = [(1,1), (2,1), (3,1),
              (1,3), (2,3), (3,3),
              (1,5), (2,5), (3,5)]
# ==============================================================================================
# Randaugment transformation cumulative experiment settings
# REPEAT_TIMES = 5
# MODE = 'Randaugment_cumul'
# AUG_METHOD = 'Randaugment'
# N_M = (1, 4)
# train_samples = [5]
# avail_transformation_nums = [1, 2, 3, 4, 5, 6, 7]
# ==============================================================================================
# Variable Randaugment class_num experiment settings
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
# input_lens = [9000]
# ==============================================================================================
# # Variable Randaugment epoch_num experiment settings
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
# NB_EPOCH = 200
# AUG_METHOD = 'Randaugment'
# train_samples = [5]
# N_M_groups = [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
#               (2, 2), (2, 3), (2, 4), (2, 5), (2, 6),]
# N_M_scales = [0.75, 1.0, 1.25]
# M_mask = False
# ==============================================================================================
VERBOSE = 2  # Output display mode
INPUT_SHAPE = (INPUT_LEN, 1)
NUM_WORKERS = 20
RESULTS_DIR = r'./results'


def load_data(dataset_dir=DATASET_DIR):
    full_dict = load_data_dict_from_directory(dataset_dir, NB_CLASSES, train_sample + val_sample + test_sample)
    train_data_dict, val_data_dict, test_data_dict = split_dataset(full_dict, NB_CLASSES, val_sample, test_sample)
    # train_data_dict['data'] = [sample_dict['direction'] for sample_dict in train_data_dict['data']]
    train_data_dict = data_dict_format_transformation(train_data_dict, INPUT_LEN)
    val_data_dict['data'] = [sample_dict['direction'] for sample_dict in val_data_dict['data']]
    test_data_dict['data'] = [sample_dict['direction'] for sample_dict in test_data_dict['data']]
    return train_data_dict, val_data_dict, test_data_dict


def train_val(augmentor):
    train_data, val_data, _ = load_data()

    train_data = OnlineAugData(train_data, augmentor, AUG_METHOD)
    train_loader = Data.DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    val_size = len(val_data['data'])
    val_indexes = np.arange(val_size)
    np.random.shuffle(val_indexes)
    val_generator = DataGenerator().generate(val_data, val_indexes, BATCH_SIZE, INPUT_LEN)

    print("Building and training DF model")
    model = DFNet(input_shape=INPUT_SHAPE, classes=NB_CLASSES).cuda()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adamax(model.parameters(), lr=LR)

    nb_val_iter = math.ceil(val_size / BATCH_SIZE)

    best_score = 0.

    for epoch in range(NB_EPOCH):
        model.train()
        for step, (tr_x, tr_y) in enumerate(tqdm.tqdm(train_loader, desc="Generating augmentation")):
            inputs = Variable(tr_x.cuda())
            labels = Variable(tr_y.cuda())
            outputs = model(inputs)
            optimizer.zero_grad()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            del inputs, labels, outputs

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


if __name__ == '__main__':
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
                    INPUT_SHAPE = (INPUT_LEN, 1)
                    augmentor = Augmentor(N_M)
                    MODEL_PATH = rf'./checkpoints/Randaugment_input_len-{os.path.basename(DATASET_DIR)}-N{train_sample}-best.pth'
                    print(f"Running experiment with Randaugment_input_len (N={N_M[0]}, M={N_M[1]}) "
                          f", train_sample = {train_sample} and input_len = {input_len}")
                    repeat_experiment(augmentor, extra_info=input_len)
        elif MODE == 'Randaugment_epoch_num':
            for sample in train_samples:
                for epoch_num in epoch_nums:
                    train_sample = sample
                    NB_EPOCH = epoch_num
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
