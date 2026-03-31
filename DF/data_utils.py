import random
import torch
import numpy as np
from torch.utils.data.dataset import Dataset


class DataGenerator(object):
    def generate(self, data, index, batch_size, unified_len):
        total_size = len(index)
        nb_iterations = total_size // batch_size
        if total_size % batch_size != 0:
            nb_iterations += 1
        while True:
            for i in range(nb_iterations):
                x, y = [], []
                for j in index[i * batch_size: (i + 1) * batch_size]:
                    directions = data['data'][j]
                    length = len(directions)
                    if length >= unified_len:
                        x.append(directions.tolist()[:unified_len])
                    else:
                        x.append(directions.tolist() + [0] * (unified_len - length))
                    y.append(data['label'][j])
                yield np.array(x), np.array(y)


def data_dict_format_transformation(data_dict, unified_len):
    """
    Convert the dataset from its original format to the target format.
    """
    data_dict['direction'] = [sample_dict['direction'] for sample_dict in data_dict['data']]
    data_dict['time'] = [sample_dict['time'] for sample_dict in data_dict['data']]
    data_dict['label'] = data_dict['label']
    data = {'time': [], 'direction': [], 'label': []}
    for time_seq, direction_seq, label in zip(data_dict['time'], data_dict['direction'], data_dict['label']):
        # Add the processed data to the result dictionary
        if len(time_seq) >= unified_len or len(direction_seq) >= unified_len:
            data['time'].append(time_seq[:unified_len])
            data['direction'].append(direction_seq[:unified_len])
        else:
            data['time'].append(np.pad(time_seq, (0, unified_len - len(time_seq)), 'constant', constant_values=(0, 0)))
            data['direction'].append(np.pad(direction_seq, (0, unified_len - len(direction_seq)), 'constant', constant_values=(0, 0)))
        data['label'].append(label)
    return data


class OnlineAugData(Dataset):
    def __init__(self, raw_data_dict, augmentor, aug_method):
        self.raw_x_time = raw_data_dict['time']
        self.raw_x_dire = raw_data_dict['direction']
        self.y = np.array(raw_data_dict['label']).astype(np.int16)  # -32768~32767
        self.augmentor = augmentor
        self.aug_method = aug_method
        self.label_to_indices = {}
        for idx, label in enumerate(self.y):
            self.label_to_indices.setdefault(label, []).append(idx)

    def __getitem__(self, index):
        _, aug_directions = self.generate_aug_trace(index)
        aug_x = aug_directions.astype(np.float32)
        aug_x = torch.tensor(aug_x, dtype=torch.float)
        y = torch.tensor(self.y[index], dtype=torch.long)
        return aug_x, y

    def __len__(self):
        return len(self.raw_x_time)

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
    def __init__(self, raw_data_dict, augmentor, aug_method, n_views):
        super().__init__(raw_data_dict, augmentor, aug_method)
        self.n_views = n_views

    def __getitem__(self, index):
        aug_views = []
        for _ in range(self.n_views):
            _, aug_directions = self.generate_aug_trace(index)
            aug_x = aug_directions.astype(np.float32)
            aug_views.append(torch.tensor(aug_x, dtype=torch.float))
        y = torch.tensor(self.y[index], dtype=torch.long)
        return aug_views, y
