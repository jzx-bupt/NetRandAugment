import os
import numpy as np
import torch
from torch.utils import data
from torch.nn import functional as F
from torchvision import transforms, utils
from tqdm import tqdm
import random

from Laserbeak.aug_closed_world import INPUT_LEN

MAX_LENGTH_DEFAULT = 12000


def filter_non_padding_seq(time_seq, dire_seq):
    for i in range(len(dire_seq) - 1, -1, -1):  # Reverse traversal, with an initial value of [sequence length -1] and a final value of 0
        if dire_seq[i] != 0:
            return time_seq[:i + 1], dire_seq[:i + 1]
    return time_seq, dire_seq


def unify_seq_len(input_seq, tgt_len=INPUT_LEN):
    if len(input_seq) >= tgt_len:
        return input_seq[:tgt_len]
    else:
        return np.pad(input_seq, (0, tgt_len - len(input_seq)), 'constant', constant_values=(0, 0))


def get_converted_mat(time_seq, dire_seq):
    time_seq, dire_seq = filter_non_padding_seq(time_seq, dire_seq)
    # Pad or truncate the time sequence and handle the case where the timestamp is 0
    # If the first value is 0, add 1e-6 to all elements (provided that there are no zeros at the end for padding).
    if time_seq[0] == 0:
        time_seq += 1e-6
    # Merge the direction and timestamp sequences.
    # After merging, the element value is the product of the timestamp and the direction
    combined_seq = dire_seq * time_seq
    combined_seq = unify_seq_len(combined_seq)
    # The cell metadata sequence is transformed into a three-column matrix
    # as the input for the multi-channel feature extraction function
    converted_mat = np.array([np.abs(combined_seq), np.ones(len(combined_seq)), np.sign(combined_seq)]).T
    return converted_mat


class VanillaDataset(data.Dataset):
    def __init__(self, data_dict, transform=None):
        self.raw_data = data_dict
        self.ids = list(range(len(data_dict['label'])))
        self.trans_data = dict()

        # pre-apply transformations
        if transform:
            for ID in tqdm(self.ids, desc="Processing...", dynamic_ncols=True):
                x = self.raw_data['converted_mat'][ID]  # get sample by ID
                # apply processing to sample
                x = transform(x)
                self.trans_data[ID] = x

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        ID = self.ids[index]
        combined_seq = self.trans_data[ID]
        label = self.raw_data['label'][index]
        if len(combined_seq) > MAX_LENGTH_DEFAULT:
            combined_seq = combined_seq[:MAX_LENGTH_DEFAULT]
        return combined_seq, label


class OnlineAugData(data.Dataset):
    def __init__(self, raw_data_dict, augmentor, aug_method, transform=None):
        raw_data_dict = self.train_data_dict_format_transformation(raw_data_dict)
        self.raw_x_time = raw_data_dict['time']
        self.raw_x_dire = raw_data_dict['direction']
        self.y = np.array(raw_data_dict['label']).astype(np.int16)  # -32768~32767
        self.augmentor = augmentor
        self.aug_method = aug_method
        self.transform = transform
        self.label_to_indices = {}
        for idx, label in enumerate(self.y):
            self.label_to_indices.setdefault(label, []).append(idx)

    def __len__(self):
        return len(self.raw_x_time)

    def __getitem__(self, index):
        aug_times, aug_directions = self.generate_aug_trace(index)
        aug_converted_mat = get_converted_mat(aug_times, aug_directions)
        aug_x = self.transform(aug_converted_mat)
        if len(aug_x) > MAX_LENGTH_DEFAULT:
            aug_x = aug_x[:MAX_LENGTH_DEFAULT]
        y = self.y[index]
        return aug_x, y

    def train_data_dict_format_transformation(self, data_dict):
        data_dict['direction'] = [sample_dict['direction'] for sample_dict in data_dict['data']]
        data_dict['time'] = [sample_dict['time'] for sample_dict in data_dict['data']]
        data_dict['label'] = data_dict['label']
        data = {'time': [], 'direction': [], 'label': []}
        for time_seq, direction_seq, label in zip(data_dict['time'], data_dict['direction'], data_dict['label']):
            # Add the processed data to the result dictionary
            if len(time_seq) >= INPUT_LEN or len(direction_seq) >= INPUT_LEN:
                data['time'].append(time_seq[:INPUT_LEN])
                data['direction'].append(direction_seq[:INPUT_LEN])
            else:
                data['time'].append(
                    np.pad(time_seq, (0, INPUT_LEN - len(time_seq)), 'constant', constant_values=(0, 0)))
                data['direction'].append(
                    np.pad(direction_seq, (0, INPUT_LEN - len(direction_seq)), 'constant', constant_values=(0, 0)))
            data['label'].append(label)
        return data

    def generate_aug_trace(self, index):
        main_trace = (self.raw_x_time[index], self.raw_x_dire[index])
        label = self.y[index]
        # sample same class trace and random trace, for specific usage in part of transformations
        if len(self.label_to_indices[label]) == 1:
            ex_trace_same = None
        else:
            candidate_indices = [i for i in self.label_to_indices[label] if i != index]
            extra_same_idx = random.choice(candidate_indices)
            ex_trace_same = (self.raw_x_time[extra_same_idx], self.raw_x_dire[extra_same_idx])
        extra_diff_idx = random.choice(list(range(len(self.y))))
        ex_trace_diff = (self.raw_x_time[extra_diff_idx], self.raw_x_dire[extra_diff_idx])
        aug_trace = self.augmentor.augment(main_trace, ex_trace_same, ex_trace_diff, self.aug_method)
        return aug_trace


class PretrainOnlineAugData(OnlineAugData):
    def __init__(self, raw_data_dict, augmentor, aug_method, n_views, transform=None):
        super().__init__(raw_data_dict, augmentor, aug_method, transform=transform)
        self.n_views = n_views

    def __getitem__(self, index):
        aug_views = []
        for _ in range(self.n_views):
            aug_times, aug_directions = self.generate_aug_trace(index)
            aug_converted_mat = get_converted_mat(aug_times, aug_directions)
            aug_x = self.transform(aug_converted_mat)
            if len(aug_x) > MAX_LENGTH_DEFAULT:
                aug_x = aug_x[:MAX_LENGTH_DEFAULT]

            # print("aug_x stats: min =", aug_x.min().item(), "max =", aug_x.max().item(), "mean =", aug_x.mean().item())

            aug_views.append(torch.as_tensor(aug_x, dtype=torch.float))
        y = self.y[index]
        return aug_views, y


# # # #
#
# Transforms / Augments
#
# # # #

class ToProcessed(object):
    """
    Apply processing function to sample metadata
    """

    def __init__(self, process_func, **kwargs):
        self.func = process_func
        self.kwargs = kwargs

    def __call__(self, sample):
        proc = self.func(sample, **self.kwargs)
        return proc


class ToTensor(object):
    """
    Transpose numpy sample and convert to pytorch tensor
    """

    def __call__(self, sample, transpose=True):
        return torch.tensor(sample).float()


def collate_and_pad(batch, return_sample_sizes=True):
    """
    convert samples to tensors and pad samples to equal length
    """
    # convert labels to tensor and get sequence lengths
    batch_x, batch_y = zip(*batch)
    batch_y = torch.tensor(batch_y)
    if return_sample_sizes:
        sample_sizes = [t.shape[0] for t in batch_x]

    # pad and fix dimension
    batch_x = torch.nn.utils.rnn.pad_sequence(batch_x, batch_first=True, padding_value=0.)  # (B, L, C)
    if len(batch_x.shape) < 3:  # add channel dimension if missing
        batch_x = batch_x.unsqueeze(-1)
    batch_x = batch_x.permute((0, 2, 1))  # B x C x S

    if return_sample_sizes:
        return batch_x.float(), batch_y.long(), sample_sizes
    else:
        return batch_x.float(), batch_y.long(),


def data_dict_format_transformation(data_dict):
    """
    Convert the dataset from its original format to the target format.
    """
    data_dict['direction'] = [sample_dict['direction'] for sample_dict in data_dict['data']]
    data_dict['time'] = [sample_dict['time'] for sample_dict in data_dict['data']]
    data_dict['label'] = data_dict['label']
    data = {'converted_mat': [], 'label': []}
    for time_seq, dire_seq, label in zip(data_dict['time'], data_dict['direction'], data_dict['label']):
        converted_mat = get_converted_mat(time_seq, dire_seq)
        # Add the processed data to the result dictionary
        data['converted_mat'].append(converted_mat)
        data['label'].append(label)
    return data


def load_custom_data(dataset_dir, num_class, train_sample, val_sample, test_sample,
                     aug_method=None, augmentor=None,
                     batch_size=32,
                     tr_transforms=(), te_transforms=(),  # apply on-load
                     workers=0,
                     overwrite_args=None
                     ):
    """
    Prepare training and testing PyTorch dataloaders
    """
    from load_utils import load_data_dict_from_directory, split_dataset, transform_file_location

    if type(dataset_dir) == str:
        dataset_dir = transform_file_location(dataset_dir)
    data_dict = load_data_dict_from_directory(dataset_dir, num_class,
                                              train_sample + val_sample + test_sample,
                                              overwrite_args=overwrite_args)
    train_data, val_data, test_data = split_dataset(data_dict, num_class, val_sample, test_sample)

    if augmentor is None:
        train_data = data_dict_format_transformation(train_data)
        train_set = VanillaDataset(train_data, transform=transforms.Compose(tr_transforms))
        # prepare dataloaders without sampler
        train_loader = torch.utils.data.DataLoader(
            train_set, num_workers=workers,
            collate_fn=collate_and_pad,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=False,
        )
    else:
        train_set = OnlineAugData(train_data, augmentor, aug_method,
                                  transform=transforms.Compose(tr_transforms))
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size,
                                                   shuffle=True,
                                                   num_workers=workers,
                                                   collate_fn=collate_and_pad,
                                                   pin_memory=False,
                                                   )

    val_data = data_dict_format_transformation(val_data)
    test_data = data_dict_format_transformation(test_data)
    valset = VanillaDataset(val_data, transform=transforms.Compose(te_transforms))
    testset = VanillaDataset(test_data, transform=transforms.Compose(te_transforms))

    # prepare dataloaders without sampler
    val_loader = torch.utils.data.DataLoader(
        valset, num_workers=workers,
        collate_fn=collate_and_pad,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=False,
    )
    test_loader = torch.utils.data.DataLoader(
        testset, num_workers=workers,
        collate_fn=collate_and_pad,
        batch_size=batch_size,
        pin_memory=False,
    )

    print(f'Train: {len(train_set)} samples across {len(train_loader)} batches')
    print(f'Val: {len(valset)} samples across {len(val_loader)} batches')
    print(f'Test: {len(testset)} samples across {len(test_loader)} batches')

    return train_loader, val_loader, test_loader, num_class


def load_pretrain_data(dataset_dir, num_class, pretrain_sample,
                       aug_method, augmentor,
                       batch_size=32,
                       tr_transforms=(),
                       workers=0,
                       ):
    """
    Prepare training and testing PyTorch dataloaders
    """
    from load_utils import load_data_dict_from_directory, transform_file_location, convert_data_format

    data_dict = load_data_dict_from_directory(transform_file_location(dataset_dir), num_class, pretrain_sample)
    train_data, _ = convert_data_format(data_dict)

    train_data = PretrainOnlineAugData(train_data, augmentor, aug_method,
                                       n_views=2,
                                       transform=transforms.Compose(tr_transforms))
    train_loader = torch.utils.data.DataLoader(train_data,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               num_workers=workers,
                                               pin_memory=False,
                                               drop_last=True,
                                               )

    print(f'Train: {len(train_data)} samples across {len(train_loader)} batches')

    return train_loader, num_class


def load_openworld_data(dataset_dir, num_class,
                        train_sample_fg, val_sample_fg, test_sample_fg,
                        bgset_dir, extra_bg_sample,
                        aug_method=None, augmentor=None,
                        batch_size=32,
                        tr_transforms=(), te_transforms=(),  # apply on-load
                        workers=0,
                        ):
    """
    Prepare training and testing PyTorch dataloaders
    """
    from load_utils import load_data_dict_open_world, split_dataset, transform_file_location, split_dataset_openworld

    fg_sample_per_class = train_sample_fg + val_sample_fg + test_sample_fg
    bg_num_sample = (num_class - 1) * fg_sample_per_class + extra_bg_sample
    full_dict = load_data_dict_open_world(dataset_dir, num_class, fg_sample_per_class,
                                          transform_file_location(bgset_dir), bg_num_sample)
    train_data_dict, val_data_dict, test_data_dict = split_dataset_openworld(full_dict, num_class,
                                                                             train_sample_fg, val_sample_fg, test_sample_fg)

    if augmentor is None:
        train_data = data_dict_format_transformation(train_data_dict)
        train_set = VanillaDataset(train_data, transform=transforms.Compose(tr_transforms))
        # prepare dataloaders without sampler
        train_loader = torch.utils.data.DataLoader(
            train_set, num_workers=workers,
            collate_fn=collate_and_pad,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=False,
        )
    else:
        train_set = OnlineAugData(train_data_dict, augmentor, aug_method,
                                  transform=transforms.Compose(tr_transforms))
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size,
                                                   shuffle=True,
                                                   num_workers=workers,
                                                   collate_fn=collate_and_pad,
                                                   pin_memory=False,
                                                   )

    val_data = data_dict_format_transformation(val_data_dict)
    test_data = data_dict_format_transformation(test_data_dict)
    valset = VanillaDataset(val_data, transform=transforms.Compose(te_transforms))
    testset = VanillaDataset(test_data, transform=transforms.Compose(te_transforms))

    # prepare dataloaders without sampler
    val_loader = torch.utils.data.DataLoader(
        valset, num_workers=workers,
        collate_fn=collate_and_pad,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=False,
    )
    test_loader = torch.utils.data.DataLoader(
        testset, num_workers=workers,
        collate_fn=collate_and_pad,
        batch_size=batch_size,
        pin_memory=False,
    )

    print(f'Train: {len(train_set)} samples across {len(train_loader)} batches')
    print(f'Val: {len(valset)} samples across {len(val_loader)} batches')
    print(f'Test: {len(testset)} samples across {len(test_loader)} batches')

    return train_loader, val_loader, test_loader, num_class
