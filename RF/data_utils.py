import random
import torch
import tqdm
import numpy as np
import multiprocessing as mp
import gc
from torch.utils.data.dataset import Dataset

# Length of TAM
max_matrix_len = 1800
# Maximum Load Time
maximum_load_time = 80


def extract_TAM(times, directions):
    feature = np.zeros((2, max_matrix_len))
    for i in range(0, len(directions)):
        if directions[i] > 0:
            if times[i] >= maximum_load_time:
                feature[0, -1] += 1
            else:
                idx = int(times[i] * (max_matrix_len - 1) / maximum_load_time)
                if 0 <= idx < 1800:
                    feature[0, idx] += 1
        if directions[i] < 0:
            if times[i] >= maximum_load_time:
                feature[1, -1] += 1
            else:
                idx = int(times[i] * (max_matrix_len - 1) / maximum_load_time)
                if 0 <= idx < 1800:
                    feature[1, idx] += 1

    return feature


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


def parallel(para_list, n_jobs=5):
    pool = mp.Pool(n_jobs)
    data_dict = tqdm.tqdm(pool.imap(extract_feature, para_list), total=len(para_list))
    pool.close()
    return data_dict


def extract_feature(para):
    times, directions, label = para
    feature = extract_TAM(times, directions)
    return feature, label


def process_dataset(data, n_jobs=20):
    if type(data) != dict:
        return data[0], data[1]
    """Multiprocessing"""
    para_list = []
    for times, directions, label in zip(data['time'], data['direction'], data['label']):
        para_list.append((times, directions, label))
    processing_data_dict = parallel(para_list, n_jobs=n_jobs)
    features, label = zip(*processing_data_dict)
    features = np.array(features)
    if len(features.shape) < 3:
        features = features[:, np.newaxis, :]
    labels = np.array(label)
    print(f"current features shape:{features.shape}, label shape:{labels.shape}")

    para_list = [(t, d, l) for t, d, l in zip(
        data['time'], data['direction'], data['label']
    )]
    return features, labels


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
        aug_times, aug_directions = self.generate_aug_trace(index)
        aug_x = extract_TAM(aug_times, aug_directions).astype(np.float32)
        aug_x = torch.FloatTensor(np.expand_dims(aug_x, axis=0))    # (2, 1800) -> (1, 2, 1800)
        y = torch.tensor(self.y[index], dtype=torch.long)
        return aug_x, y

    def __len__(self):
        """
        Get the total number of samples in the dataset.

        Returns:
        int: Number of samples.
        """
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
            aug_times, aug_directions = self.generate_aug_trace(index)
            aug_x = extract_TAM(aug_times, aug_directions).astype(np.float32)
            aug_x = torch.FloatTensor(np.expand_dims(aug_x, axis=0))
            aug_views.append(aug_x)
        y = torch.tensor(self.y[index], dtype=torch.long)
        return aug_views, y
