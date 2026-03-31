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
from sklearn.metrics import precision_score, recall_score, f1_score

NB_CLASSES = 101  # number of outputs = number of classes
INPUT_LEN = 5000  # Packet sequence length
BATCH_SIZE = 256  # Batch size
LR = 3e-4  # Learning rate
NB_EPOCH = 30   # Number of training epoch

val_sample_fg = 50
test_sample_fg = 100
extra_sample_bg = 0

BGSET_DIR = r'/NRA_datasets/background'
# DATASET_DIR = r'/NRA_datasets/homepage'
# DATASET_DIR = r'/NRA_datasets/subpages'
DATASET_DIR = [r'/NRA_datasets/subpages',
               r'/NRA_datasets/subpages cached']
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
# AUG_METHOD = 'random'
# # AUG_METHOD = ['swap_burst_pairs', 'replace_peer_bursts', 'generate_linear_interpolation']
# # AUG_METHOD = 'Randaugment'
# NRA_N_M = (1, 4)
# PT_MODEL_PATH = rf'./checkpoints/pretrain-{AUG_METHOD}-N{1000}.pth'
# MODEL_PATH = rf'./checkpoints/CLR-open_world-{AUG_METHOD}-{os.path.basename(DATASET_DIR)}-N{train_sample_fg}-best.pth'
# augmentor = Augmentor(input_len=INPUT_LEN) if AUG_METHOD != 'Randaugment' else Augmentor(NRA_N_M, input_len=INPUT_LEN)
# ==============================================================================================
# Multiple repeat experiment settings
MODE = 'multiple repeat'   # repeat multiple experiment settings
REPEAT_TIMES = 5
AUG_METHODS = ['Randaugment']
FORBID_AUG = False
NRA_N_M = (1, 4)
# train_fg_samples = [90]
# extra_bg_samples = [0, 30000, 140000, 570000]
train_fg_samples = [5, 10, 20, 90]
extra_bg_samples = [0]
# ==============================================================================================
VERBOSE = 2  # Output display mode
INPUT_SHAPE = (INPUT_LEN, 1)
NUM_WORKERS = 20
RESULTS_DIR = r'./results'


def load_data(dataset_dir=DATASET_DIR, extra_bg_sample=extra_sample_bg):
    fg_sample_per_class = train_sample_fg + val_sample_fg + test_sample_fg
    bg_num_sample = (NB_CLASSES - 1) * fg_sample_per_class + extra_bg_sample
    full_dict = load_data_dict_open_world(dataset_dir, NB_CLASSES, fg_sample_per_class,
                                          BGSET_DIR, bg_num_sample)
    train_data_dict, val_data_dict, test_data_dict = split_dataset_openworld(full_dict, NB_CLASSES,
                                                                             train_sample_fg, val_sample_fg, test_sample_fg)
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
        total_samples = 0  # to keep track of the total samples processed
        val_true_labels = []
        val_pred_labels = []

        for x, y in val_generator:
            inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
            labels = torch.tensor(y, dtype=torch.long).cuda()
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            current_batch_size = inputs.size(0)
            total_samples += current_batch_size
            # Collect the real labels and predicted results of each batch
            val_true_labels.extend(labels.cpu().numpy())
            val_pred_labels.extend(predicted.cpu().numpy())

            nb_iter += 1
            if nb_iter == nb_val_iter:
                break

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
        total_samples = 0  # to keep track of the total samples processed
        val_true_labels = []
        val_pred_labels = []

        for x, y in val_generator:
            inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
            labels = torch.tensor(y, dtype=torch.long).cuda()
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            current_batch_size = inputs.size(0)
            total_samples += current_batch_size
            # Collect the real labels and predicted results of each batch
            val_true_labels.extend(labels.cpu().numpy())
            val_pred_labels.extend(predicted.cpu().numpy())

            nb_iter += 1
            if nb_iter == nb_val_iter:
                break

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
    test_true_labels, test_pred_labels = [], []
    nb_iter = 0
    total_samples = 0  # to keep track of the total samples processed

    for x, y in test_generator:
        inputs = torch.tensor(x, dtype=torch.float).cuda().unsqueeze(1)
        labels = torch.tensor(y, dtype=torch.long).cuda()
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)

        current_batch_size = inputs.size(0)
        total_samples += current_batch_size

        test_true_labels.extend(labels.cpu().numpy())
        test_pred_labels.extend(predicted.cpu().numpy())

        nb_iter += 1
        if nb_iter == nb_test_iter:
            break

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
            acc, pre, rec, f1 = test(extra_bg_sample=ex_bg_num)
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
        test(extra_sample_bg)
    elif MODE == 'test':
        test(extra_sample_bg)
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
                    # Update the model save path at the same time to ensure that results from different combinations do not overwrite each other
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
