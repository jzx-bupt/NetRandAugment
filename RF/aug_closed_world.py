import torch
import torch.nn as nn
import torch.utils.data as Data
import multiprocessing as mp
import datetime
import logging
from torch.autograd import Variable
from importlib import import_module
from RF.models.RF import getRF
from augmentor import Augmentor
from data_utils import *
from load_utils import *

NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 200  # Batch size
LR = 0.0005  # Learning rate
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
# AUG_METHOD = 'random'
# # AUG_METHOD = 'NetAugment'
# # AUG_METHOD = ['swap_burst_pairs', 'insert_outgoing_bursts',
# #               'replace_peer_bursts', 'generate_linear_interpolation']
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
# AUG_METHODS = ['alter_incoming_bursts']
# train_samples = [1, 5, 10, 20]
# augmentor = Augmentor(input_len=INPUT_LEN)
# ==============================================================================================
# Randaugment experiment settings
REPEAT_TIMES = 5
NB_EPOCH = 200
MODE = AUG_METHOD = 'Randaugment'
train_samples = [200]
N_M_groups = [(2,1),(2,2),(2,3),(2,4),(2,5),(2,6)]
# ==============================================================================================
# # Randaugment transformation cumulative experiment settings
# REPEAT_TIMES = 5
# MODE = 'Randaugment_cumul'
# AUG_METHOD = 'Randaugment'
# N_M = (2, 1)
# train_samples = [5]
# avail_transformation_nums = [1, 2, 3, 4, 5, 6, 7]
# ==============================================================================================
# # Variable Randaugment class_num experiment settings
# REPEAT_TIMES = 5
# DATASET_DIR = [r'/NRA_datasets/homepage',
#                r'/NRA_datasets/pretrain']
# MODE = 'Randaugment_class_num'   # repeat multiple experiment settings
# AUG_METHOD = 'Randaugment'
# N_M = (2, 1)
# train_samples = [5]
# class_nums = [10, 20, 50, 200]
# ==============================================================================================
# Variable Randaugment input_len experiment settings
# REPEAT_TIMES = 5
# MODE = 'Randaugment_input_len'   # repeat multiple experiment settings
# AUG_METHOD = 'Randaugment'
# N_M = (2, 1)
# train_samples = [5]
# input_lens = [9000]
# ==============================================================================================
# # Variable Randaugment epoch_num experiment settings
# REPEAT_TIMES = 5
# MODE = 'Randaugment_epoch_num'   # repeat multiple experiment settings
# AUG_METHOD = 'Randaugment'
# N_M = (2, 1)
# train_samples = [5]
# epoch_nums = [30, 50, 100]
# ==============================================================================================
# Multiple repeat experiment settings
# MODE = 'Randaugment_sensitivity'   # repeat multiple experiment settings
# REPEAT_TIMES = 5
# NB_EPOCH = 200
# AUG_METHOD = 'Randaugment'
# train_samples = [5]
# # N_M_groups = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
# #               (2, 1), (2, 2), (2, 3), (2, 4), (2, 5),]
# # N_M_scales = [0.75, 1.0, 1.25]
# # M_mask = False
# N_M_groups = [(2, 2), (2, 3), (2, 4), (2, 5), (2, 6)]
# N_M_scales = [1.0]
# M_mask = True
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


def train_val(augmentor):
    train_data, val_data, test_data = load_data()

    train_data = OnlineAugData(train_data, augmentor, AUG_METHOD)
    train_loader = Data.DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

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
        print(f"Running experiment iteration {i+1}/{REPEAT_TIMES}")
        train_val(augmentor)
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
