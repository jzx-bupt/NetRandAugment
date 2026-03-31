import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as Data
import math
import datetime
import logging
from torch.autograd import Variable
from models.NetCLR import NetCLR
from augmentor import Augmentor
from load_utils import *
from data_utils import *

NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 256  # Batch size
LR = 3e-4  # Learning rate
NB_EPOCH = 30   # Number of training epoch

# val_sample = 50
# test_sample = 100
# val_sample = 100
# test_sample = 200
val_sample = 25
test_sample = 50

# DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
# DATASET_DIR = [r'/NRA_datasets/subpages',
#                r'/NRA_datasets/subpages cached']
DATASET_DIR = r'/NRA_datasets/surakav/undef'

overwrite_args = None
# ==============================================================================================
# # Single experiment settings
# MODE = 'single repeat'   # train: repeat train&val at DATASET_DIR for designated times
# REPEAT_TIMES = 5
# # MODE = 'train'   # train: train&val at DATASET_DIR
# # MODE = 'test'   # test: test at DATASET_DIR
# AUG_METHOD = 'no_aug'
# # AUG_METHOD = 'NetAugment'
# # AUG_METHOD = 'random'
# # AUG_METHOD = ['swap_burst_pairs', 'replace_peer_bursts', 'generate_linear_interpolation']
# # AUG_METHOD = 'Randaugment'
# NRA_N_M = (1, 4)
# train_sample = 1
# # PT_MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{1000}.pth'
# MODEL_PATH = rf'./checkpoints/CLR-{AUG_METHOD}-{os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else "custom"}-N{train_sample}-best.pth'
# augmentor = Augmentor(input_len=INPUT_LEN) if AUG_METHOD != 'Randaugment' else Augmentor(NRA_N_M, input_len=INPUT_LEN)
# ==============================================================================================
# Multiple repeat experiment settings
MODE = 'multiple repeat'   # repeat multiple experiment settings
REPEAT_TIMES = 5
AUG_METHODS = ['Randaugment']
# AUG_METHODS = ['NetAugment']
FORBID_AUG = False
# FORBID_AUG = True
NRA_N_M = (1, 4)
train_samples = [1, 5, 10, 20]
# ==============================================================================================
# # Multiple repeat experiment settings (specified pages version)
# MODE = 'multiple repeat'   # repeat multiple experiment settings
# REPEAT_TIMES = 5
# # AUG_METHODS = ['random']
# # FORBID_AUG = False
# AUG_METHODS = [['swap_burst_pairs', 'replace_peer_bursts', 'generate_linear_interpolation']]
# FORBID_AUG = True
# overwrite_args = {'test_num_per_domain': 200,
#               'observed_page_num': 5,
#               'train_num_per_page': 5,
#               'val_num_per_page': 5}
# ==============================================================================================
VERBOSE = 2  # Output display mode
INPUT_SHAPE = (INPUT_LEN, 1)
NUM_WORKERS = 20
RESULTS_DIR = r'./results'


def load_data(dataset_dir=DATASET_DIR):
    full_dict = load_data_dict_from_directory(dataset_dir, NB_CLASSES, train_sample + val_sample + test_sample,
                                              overwrite_args=overwrite_args)
    train_data_dict, val_data_dict, test_data_dict = split_dataset(full_dict, NB_CLASSES, val_sample, test_sample)
    if AUG_METHOD != 'no_aug':
        train_data_dict = data_dict_format_transformation(train_data_dict, INPUT_LEN)
    else:
        train_data_dict['data'] = [sample_dict['direction'] for sample_dict in train_data_dict['data']]
    val_data_dict['data'] = [sample_dict['direction'] for sample_dict in val_data_dict['data']]
    test_data_dict['data'] = [sample_dict['direction'] for sample_dict in test_data_dict['data']]
    return train_data_dict, val_data_dict, test_data_dict


def load_pretrained_model():
    model = NetCLR(NB_CLASSES)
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


def no_aug_train_val():
    train_data, val_data, _ = load_data()

    train_size = len(train_data['data'])
    train_indexes = np.arange(train_size)
    np.random.shuffle(train_indexes)
    train_generator = DataGenerator().generate(train_data, train_indexes, BATCH_SIZE, INPUT_LEN)

    val_size = len(val_data['data'])
    val_indexes = np.arange(val_size)
    np.random.shuffle(val_indexes)
    val_generator = DataGenerator().generate(val_data, val_indexes, BATCH_SIZE, INPUT_LEN)

    print("Building and training NetCLR model")
    model = load_pretrained_model().cuda()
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


def aug_train_val(augmentor):
    train_data, val_data, _ = load_data()

    train_data = OnlineAugData(train_data, augmentor, AUG_METHOD)
    train_loader = Data.DataLoader(dataset=train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)

    val_size = len(val_data['data'])
    val_indexes = np.arange(val_size)
    np.random.shuffle(val_indexes)
    val_generator = DataGenerator().generate(val_data, val_indexes, BATCH_SIZE, INPUT_LEN)

    print("Building and training NetCLR model")
    model = load_pretrained_model().cuda()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adamax(model.parameters(), lr=LR)

    nb_val_iter = math.ceil(val_size / BATCH_SIZE)

    best_score = 0.

    for epoch in range(NB_EPOCH):
        model.train()
        for step, (tr_x, tr_y) in enumerate(tqdm.tqdm(train_loader, desc="Generating augmentation")):
            inputs = Variable(tr_x.cuda())
            inputs = inputs.view(inputs.size(0), 1, -1)  # (C, B, L) -> (B, C, L)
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
    model = NetCLR(NB_CLASSES).cuda()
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


if __name__ == '__main__':
    import time
    start = time.time()
    if MODE == 'train':
        aug_train_val(augmentor) if AUG_METHOD != 'no_aug' else no_aug_train_val()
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
                # PT_MODEL_PATH = rf'./checkpoints/pretrain-random-N{1000}.pth'
                for sample in train_samples:
                    # Update global variables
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
