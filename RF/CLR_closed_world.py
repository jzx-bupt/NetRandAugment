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

NB_CLASSES = 100  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 200  # Batch size
LR = 5e-4  # Learning rate
NB_EPOCH = 30  # Number of training epoch

val_sample = 50
test_sample = 100
# val_sample = 100
# test_sample = 200
# val_sample = 25
# test_sample = 50

DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
# DATASET_DIR = [r'/NRA_datasets/subpages',
#                r'/NRA_datasets/subpages cached']
# DATASET_DIR = r'/NRA_datasets/surakav/surakav-0.6'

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
# # AUG_METHOD = ['swap_burst_pairs', 'insert_outgoing_bursts',
# #               'replace_peer_bursts', 'generate_linear_interpolation']
# # AUG_METHOD = ['swap_burst_pairs', 'replace_peer_bursts', 'generate_linear_interpolation']
# # AUG_METHOD = 'Randaugment'
# NRA_N_M = (1, 5)
# train_sample = 5
# # PT_MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{1000}.pth'
# MODEL_PATH = rf'./checkpoints/CLR-{AUG_METHOD}-{os.path.basename(DATASET_DIR) if type(DATASET_DIR) is str else "custom"}-N{train_sample}-best.pth'
# augmentor = Augmentor(input_len=INPUT_LEN) if AUG_METHOD != 'Randaugment' else Augmentor(NRA_N_M, input_len=INPUT_LEN)
# ==============================================================================================
# # Multiple repeat experiment settings
MODE = 'multiple repeat'   # repeat multiple experiment settings
REPEAT_TIMES = 5
# AUG_METHODS = ['NetAugment',
#                'random',
#                ['swap_burst_pairs', 'insert_outgoing_bursts', 'replace_peer_bursts', 'generate_linear_interpolation'],
#                'Randaugment']
AUG_METHODS = ['Randaugment']
# FORBID_AUG = False
FORBID_AUG = True
NRA_N_M = (1, 5)
# train_samples = [1, 5, 10, 20]
train_samples = [50, 100, 200, 500]
# ==============================================================================================
# # Multiple repeat experiment settings (specified pages version)
# MODE = 'multiple repeat'  # repeat multiple experiment settings
# REPEAT_TIMES = 5
# AUG_METHODS = ['random']
# FORBID_AUG = True
# overwrite_args = {'test_num_per_domain': 200,
#                   'observed_page_num': 20,
#                   'train_num_per_page': 20,
#                   'val_num_per_page': 20}
# ==============================================================================================
NUM_WORKERS = 20
RESULTS_DIR = r'./results'


def load_data(dataset_dir=DATASET_DIR):
    full_dict = load_data_dict_from_directory(dataset_dir, NB_CLASSES, train_sample + val_sample + test_sample,
                                              overwrite_args=overwrite_args)
    train_data_dict, val_data_dict, test_data_dict = split_dataset(full_dict, NB_CLASSES, val_sample, test_sample)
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
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_score = 0.

    for epoch in range(NB_EPOCH):
        model.train()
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
        if MODE == 'multiple repeat':
            # Iterate over all parameter combinations
            for method in AUG_METHODS:
                # Update global variables
                AUG_METHOD = method
                PT_MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{1000}.pth'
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
