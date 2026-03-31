import os
import pickle
import random
import tqdm
import platform
import re
import numpy as np
import json
import hashlib
from sklearn.model_selection import train_test_split
from multiprocessing import Pool, Manager

FIX_SEED = 2024
NUM_PROCESSORS = 20
random.seed(FIX_SEED)


def transform_file_location(file_location, print_info=True):
    is_linux = 'linux' in platform.uname().system.lower()

    def wsl_to_windows(path):
        """Convert WSL path to Windows path"""
        # Match the path starting with /mnt/
        match = re.match(r'/mnt/([a-zA-Z]):(.*)', path)
        if match:
            if print_info:
                print('Unmatched path format detected, trying to transform it...')
                print('-' * 50)
            drive, rest = match.groups()
            return f"{drive.upper()}:{rest}"
        return path

    def windows_to_wsl(path):
        """Convert Windows path to WSL path"""
        # Match the path starting with X:\
        match = re.match(r'([a-zA-Z]):(.*)', path)
        if match:
            if print_info:
                print('Unmatched path format detected, trying to transform it...')
                print('-' * 50)
            drive, rest = match.groups()
            return f"/mnt/{drive.lower()}/{rest}".replace('\\', '/')
        return path

    if is_linux:
        if print_info:
            print('-' * 50)
            print('Program is running on WSL/Linux environment...')
        return windows_to_wsl(file_location)
    else:
        if print_info:
            print('-' * 50)
            print('Program is running on Windows environment...')
        return wsl_to_windows(file_location)


def process_single_file(args):
    """A function for handling a single file, used for multiple processes"""
    random.seed(FIX_SEED)   # Fix the seed for sub process
    fpath, num_sample = args
    with open(fpath, 'rb') as f:
        part_dict = pickle.load(f)
    # Shuffle the order and select the first num_sample_total samples
    available_indices = list(range(len(part_dict['time'])))
    random.shuffle(available_indices)
    indices = available_indices[:num_sample]
    # Sort out the data
    local_dict = {
        'time': [part_dict['time'][i] for i in indices],
        'direction': [part_dict['direction'][i] for i in indices],
        'label': [part_dict['label'][i] for i in indices]
    }
    return local_dict


def process_single_file_with_specified_train_page(args):
    """A function for handling a single file (decoupling test set samples and training & validation set samples)
    for multiple processes"""
    random.seed(FIX_SEED)   # Fix the seed for sub process
    fpath, num_total_sample, num_train_sample, num_val_sample, num_test_sample = args
    with open(fpath, 'rb') as f:
        part_dict = pickle.load(f)
    # Shuffle the order and select the first num_sample_total samples
    available_indices = list(range(len(part_dict['time'])))
    random.shuffle(available_indices)
    test_indices = available_indices[:num_test_sample]
    # Sort out the data
    test_dict = {
        'time': [part_dict['time'][i] for i in test_indices],
        'direction': [part_dict['direction'][i] for i in test_indices],
        'label': [part_dict['label'][i] for i in test_indices]
    }
    # In principle, when the requested total sample count differs from the test sample count,
    # total_sample = train_sample + val_sample + test_sample.
    # The train and validation samples should either both exist or both be absent.
    if num_total_sample != num_test_sample:
        legal = (num_total_sample == num_train_sample + num_val_sample + num_test_sample)
        if not legal:
            raise Exception('num_total_sample should equals to [num_train_sample + num_val_sample + num_test_sample], '
                            'or just [num_test_sample]!')
        train_indices = available_indices[num_test_sample: num_test_sample + num_train_sample]
        train_dict = {
            'time': [part_dict['time'][i] for i in train_indices],
            'direction': [part_dict['direction'][i] for i in train_indices],
            'label': [part_dict['label'][i] for i in train_indices]
        }
        val_indices = available_indices[num_test_sample + num_train_sample: num_total_sample]
        val_dict = {
            'time': [part_dict['time'][i] for i in val_indices],
            'direction': [part_dict['direction'][i] for i in val_indices],
            'label': [part_dict['label'][i] for i in val_indices]
        }
    else:
        train_dict = {'time': [], 'direction': [], 'label': []}
        val_dict = {'time': [], 'direction': [], 'label': []}
    return train_dict, val_dict, test_dict


def load_homepages_parallel(dataset_dir, num_class, num_sample):
    dataset_dir = transform_file_location(dataset_dir)
    print(f'Loading homepage pickles from [{dataset_dir}]...')
    merged_dict = {'time': [], 'direction': [], 'label': []}
    filenames = os.listdir(dataset_dir)
    if 'others' in filenames:
        filenames.remove('others')
    filepaths = [
        os.path.join(dataset_dir, fname) for fname in filenames
        if eval(fname.split('-')[0]) < num_class
    ]
    if len(filepaths) != num_class:
        raise Exception(f'Pickle file numbers {len(filepaths)} unmatched with `num_class`!')

    # Create a process pool to process files in parallel
    with Pool(processes=NUM_PROCESSORS) as pool:
        args = [(fpath, num_sample) for fpath in filepaths]
        results = list(tqdm.tqdm(pool.imap(process_single_file, args), total=len(args)))

    # Merge the results of all sub processes
    for local_dict in results:
        merged_dict['time'] += local_dict['time']
        merged_dict['direction'] += local_dict['direction']
        merged_dict['label'] += local_dict['label']

    return merged_dict


def load_subpages_parallel(dataset_dir, num_class, num_sample_total):
    random.seed(FIX_SEED)
    dataset_dir = transform_file_location(dataset_dir, print_info=False)
    print(f'Loading subpage pickles from [{dataset_dir}]...')
    filepaths, num_samples = [], []
    merged_dict = {'time': [], 'direction': [], 'label': []}
    folder_names = os.listdir(dataset_dir)
    if 'others' in folder_names:
        folder_names.remove('others')
    if len(folder_names) != num_class:
        raise Exception(f'Folder numbers {len(folder_names)} unmatched with `num_class`!')
    for folder_name in folder_names:
        folder_path = os.path.join(dataset_dir, folder_name)
        subpage_filepaths = [
            os.path.join(folder_path, fname) for fname in os.listdir(folder_path)
            if fname != 'others' and eval(fname.split('-')[0]) < num_class
        ]
        if len(subpage_filepaths) != 100:   # Suppose each domain name contains 100 subpage pickle files
            raise Exception(f'Subpage pickle file numbers {len(subpage_filepaths)} unmatched with `num_class`!')
        # Sample num_sample traces from 100 subpages *100 traces and arrange them in ascending order of index size
        indices = list(range(num_class * 100))
        random.shuffle(indices)
        indices = sorted(indices[:num_sample_total])
        # According to the trace number, match the corresponding subpage pickle file,
        # generate the parameters used by the parallel operation function,
        # and add them to the filepaths and num_samples lists
        pickle_num_samples = [0] * num_class
        for i in indices:
            pickle_id = i // 100
            pickle_num_samples[pickle_id] += 1
        filepaths += subpage_filepaths
        num_samples += pickle_num_samples
    # Create a process pool to process files in parallel
    with Pool(processes=NUM_PROCESSORS) as pool:
        args = [(fpath, num_sample) for fpath, num_sample in zip(filepaths, num_samples)
                if num_sample > 0]
        results = list(tqdm.tqdm(pool.imap(process_single_file, args), total=len(args)))
    # Merge the results of all sub processes
    for local_dict in results:
        merged_dict['time'] += local_dict['time']
        merged_dict['direction'] += local_dict['direction']
        merged_dict['label'] += local_dict['label']

    return merged_dict


def load_subpages_with_specified_pages_parallel(dataset_dir, num_class, test_num_per_domain,
                                                observed_page_num, train_num_per_page, val_num_per_page):
    random.seed(FIX_SEED)
    dataset_dir = transform_file_location(dataset_dir, print_info=False)
    print(f'Loading subpage pickles from [{dataset_dir}]...')
    filepaths, dom_page_test_num_maps, dom_page_total_num_maps = [], [], []
    train_dict = {'time': [], 'direction': [], 'label': []}
    val_dict = {'time': [], 'direction': [], 'label': []}
    test_dict = {'time': [], 'direction': [], 'label': []}
    folder_names = os.listdir(dataset_dir)
    if 'others' in folder_names:
        folder_names.remove('others')
    if len(folder_names) != num_class:
        raise Exception(f'Folder numbers {len(folder_names)} unmatched with `num_class`!')
    for folder_name in folder_names:
        folder_path = os.path.join(dataset_dir, folder_name)
        subpage_filepaths = [
            os.path.join(folder_path, fname) for fname in os.listdir(folder_path)
            if fname != 'others' and eval(fname.split('-')[0]) < num_class
        ]
        if len(subpage_filepaths) != 100:   # Suppose each domain name contains 100 subpage pickle files
            raise Exception(f'Subpage pickle file numbers {len(subpage_filepaths)} unmatched with `num_class`!')
        filepaths += subpage_filepaths
        # Sample num_sample traces from 100 subpages *100 traces and arrange them in ascending order of index size
        test_indices = list(range(num_class * 100))
        random.shuffle(test_indices)
        test_indices = sorted(test_indices[:test_num_per_domain])
        # According to the trace number, match the corresponding subpage pickle file,
        # generate the parameters used by the parallel operation function,
        # and add them to the filepaths and num_samples lists
        page_test_num_samples = [0] * 100
        for i in test_indices:
            pickle_id = i // 100
            page_test_num_samples[pickle_id] += 1
        dom_page_test_num_maps += page_test_num_samples
        dom_page_total_num_maps += page_test_num_samples

        # Sample observed_page_num pages from the 100 subpage traces of each website
        page_indices = list(range(100))
        random.shuffle(page_indices)
        picked_pages = page_indices[:observed_page_num]
        # The double list num_per_page, with the first layer unit being websites and
        # the second layer unit being pickle(subpages)
        for page in picked_pages:
            dom_page_total_num_maps[-(page + 1)] += (train_num_per_page + val_num_per_page)

    # Create a process pool to process files in parallel
    train_sample, val_sample = train_num_per_page, val_num_per_page
    with Pool(processes=NUM_PROCESSORS) as pool:
        args = [(fpath, total_sample, train_sample, val_sample, test_sample)
                for fpath, total_sample, test_sample in
                zip(filepaths, dom_page_total_num_maps, dom_page_test_num_maps)
                if total_sample > 0]
        results = list(tqdm.tqdm(pool.imap(process_single_file_with_specified_train_page, args), total=len(args)))
    # Merge the results of all sub processes
    for local_dicts in results:
        train_dict['time'] += local_dicts[0]['time']
        train_dict['direction'] += local_dicts[0]['direction']
        train_dict['label'] += local_dicts[0]['label']
        val_dict['time'] += local_dicts[1]['time']
        val_dict['direction'] += local_dicts[1]['direction']
        val_dict['label'] += local_dicts[1]['label']
        test_dict['time'] += local_dicts[2]['time']
        test_dict['direction'] += local_dicts[2]['direction']
        test_dict['label'] += local_dicts[2]['label']
    return train_dict, val_dict, test_dict


def load_data_dict_from_directory(dataset_dir, num_class, num_sample, cache_dir=None, overwrite_args=None):
    if 'surakav' in dataset_dir:
        # switch to specified loading function if corresponding format is detected
        return load_surakav_format_data_dict_from_path(dataset_dir, num_sample)
    elif 'background' in dataset_dir:
        merged_dict = load_background(dataset_dir, num_class * num_sample)
        merged_dict['label'] = [0] * (num_class * num_sample)
        return merged_dict

    if type(dataset_dir) is str:
        dir_name = os.path.basename(transform_file_location(dataset_dir))
    else:
        dir_name = 'custom'
    if not overwrite_args:
        # Reuse the pickle format dataset cache to avoid repetitive processing time during multiple debugging
        cache_filename = f'{dir_name}-class{num_class}-N{num_sample}'
        cache_path = cache_filename if not cache_dir else f'{cache_dir}/{cache_filename}'
        cache_path = transform_file_location(cache_path, print_info=False)
        if os.path.exists(cache_path):
            print('Cached processed dataset file detected! Going to training model directly...')
            with open(cache_path, 'rb') as file:
                merged_dict = pickle.load(file)
            return merged_dict

    if num_class == 100 and type(dataset_dir) is str:
        if 'homepage' in dir_name or 'pretrain' in dir_name:
            merged_dict = load_homepages_parallel(dataset_dir, 100, num_sample)
        elif 'subpage' in dir_name and not overwrite_args:
            merged_dict = load_subpages_parallel(dataset_dir, 100, num_sample)
        # After specifying the number of available subpages for the training set,
        # limit the sources of available training samples in traces
        elif 'subpage' in dir_name and overwrite_args.get('test_num_per_domain'):
            test_num_per_domain = overwrite_args['test_num_per_domain']
            observed_page_num = overwrite_args['observed_page_num']
            train_num_per_page = overwrite_args['train_num_per_page']
            val_num_per_page = overwrite_args['val_num_per_page']
            train_dict, val_dict, test_dict = load_subpages_with_specified_pages_parallel(dataset_dir, 100,
                                                                                          test_num_per_domain,
                                                                                          observed_page_num,
                                                                                          train_num_per_page,
                                                                                          val_num_per_page)
            merged_dict = {'train': train_dict, 'val': val_dict, 'test': test_dict}

    elif num_class == 100 and type(dataset_dir) is list:
        source_dataset_dir_1, source_dataset_dir_2 = dataset_dir[0], dataset_dir[1]

        def loading_subpages_mixed_with_cached_files():
            """Sample from all traces"""
            if num_sample % 2 == 0:
                half_num_1, half_num_2 = num_sample // 2, num_sample // 2
            else:
                half_num_1, half_num_2 = num_sample // 2 + 1, num_sample // 2
            source_dict_1 = load_subpages_parallel(source_dataset_dir_1, 100, half_num_1)
            source_dict_2 = load_subpages_parallel(source_dataset_dir_2, 100, half_num_2)
            merged_dict = {'time': source_dict_1['time'] + source_dict_2['time'],
                           'direction': source_dict_1['direction'] + source_dict_2['direction'],
                           'label': source_dict_1['label'] + source_dict_2['label']}
            return merged_dict

        def loading_subpages_mixed_with_cached_files_with_specified_pages(args):
            """Sample from all traces and specify the training & validation set page"""
            test_num_per_domain = args['test_num_per_domain']
            observed_page_num = args['observed_page_num']
            train_num_per_page = args['train_num_per_page']
            val_num_per_page = args['val_num_per_page']
            if test_num_per_domain % 2 == 0:
                test_num_1, test_num_2 = test_num_per_domain // 2, test_num_per_domain // 2
            else:
                test_num_1, test_num_2 = test_num_per_domain // 2 + 1, test_num_per_domain // 2
            train_val_sample = train_num_per_page + val_num_per_page
            if train_val_sample % 2 == 0:
                half_num = train_val_sample // 2
                val_num_1 = val_num_per_page // 2
                train_num_1 = half_num - val_num_1
                val_num_2 = val_num_per_page - val_num_1
                train_num_2 = train_num_per_page - train_num_1
            else:
                half_num = train_val_sample // 2
                val_num_1 = val_num_per_page // 2
                train_num_1 = half_num - val_num_1 + 1
                val_num_2 = val_num_per_page - val_num_1
                train_num_2 = train_num_per_page - train_num_1

            train_dict_1, val_dict_1, test_dict_1 = load_subpages_with_specified_pages_parallel(source_dataset_dir_1,
                                                                                                100,
                                                                                                test_num_1,
                                                                                                observed_page_num,
                                                                                                train_num_1,
                                                                                                val_num_1)
            train_dict_2, val_dict_2, test_dict_2 = load_subpages_with_specified_pages_parallel(source_dataset_dir_2,
                                                                                                100,
                                                                                                test_num_2,
                                                                                                observed_page_num,
                                                                                                train_num_2,
                                                                                                val_num_2)
            keywords = ['time', 'direction', 'label']
            merged_dict = {'train': {key: train_dict_1[key] + train_dict_2[key] for key in keywords},
                           'val': {key: val_dict_1[key] + val_dict_2[key] for key in keywords},
                           'test': {key: test_dict_1[key] + test_dict_2[key] for key in keywords}}
            return merged_dict

        # When the number of available subpages for the training set is not specified,
        # sample the dataset from all traces
        if not overwrite_args:
            merged_dict = loading_subpages_mixed_with_cached_files()
        # After specifying the number of available subpages for the training set,
        # limit the sources of available training samples in traces
        elif overwrite_args.get('test_num_per_domain'):
            merged_dict = loading_subpages_mixed_with_cached_files_with_specified_pages(overwrite_args)

    elif num_class != 100 and type(dataset_dir) is list:
        source_dataset_dir_1, source_dataset_dir_2 = dataset_dir[0], dataset_dir[1]

        def loading_at_variable_num_class():
            random.seed(FIX_SEED)
            classes_ids = list(range(100))
            random.shuffle(classes_ids)
            # Ensuring larger sampled_classes subsets include the smaller ones
            classes_ids = [cid if i < 100 else cid+100 for i, cid in enumerate(classes_ids * 2)]
            sampled_classes = classes_ids[:num_class]
            if num_class <= 100:
                merged_dict = load_homepages_parallel(source_dataset_dir_1, 100, num_sample)
            else:
                source_dict_1 = load_homepages_parallel(source_dataset_dir_1, 100, num_sample)
                source_dict_2 = load_homepages_parallel(source_dataset_dir_2, 100, num_sample)
                source_dict_2['label'] = [lb + 100 for lb in source_dict_2['label']]
                merged_dict = {'time': source_dict_1['time'] + source_dict_2['time'],
                               'direction': source_dict_1['direction'] + source_dict_2['direction'],
                               'label': source_dict_1['label'] + source_dict_2['label']}
            sampled_dict = {'time': [], 'direction': [], 'label': []}
            new_labels_mapping = {lb: idx for idx, lb in enumerate(sampled_classes)}
            for t, d, l in zip(merged_dict['time'], merged_dict['direction'], merged_dict['label']):
                if l in sampled_classes:
                    sampled_dict['time'].append(t)
                    sampled_dict['direction'].append(d)
                    sampled_dict['label'].append(new_labels_mapping[l])
            return sampled_dict

        merged_dict = loading_at_variable_num_class()

    else:
        raise Exception('Invalid check arguments format!')

    if not overwrite_args:
        print('Saving cached processed dataset file...')
        with open(cache_filename, 'wb') as file:
            pickle.dump(merged_dict, file)

    return merged_dict


def split_dataset(full_dict, class_num, val_num, test_num, enable_stratify=True):
    # Determine whether the input dictionary is in specified_train_page_mode
    # (i.e., the source subpages for training samples are constrained).
    # Once such constraints are applied, full_dict has already been pre-split into
    # training, validation, and test sets, so we can directly return the converted dictionaries.
    specified_train_page_mode = (set(full_dict.keys()) == {'train', 'val', 'test'})
    if specified_train_page_mode:
        train_dict, _ = convert_data_format(full_dict['train'])
        val_dict, _ = convert_data_format(full_dict['val'])
        test_dict, _ = convert_data_format(full_dict['test'])
        return train_dict, val_dict, test_dict

    full_data_dict, _ = convert_data_format(full_dict)
    data = np.array(full_data_dict['data'])
    labels = np.array(full_data_dict['label'])
    rng = np.random.RandomState(FIX_SEED)  # Use a fixed random seed

    # The sample order in full_dict is fixed (new samples are always appended to the end),
    # so taking the leading portion as the test set ensures its consistency.
    # Added support for the Surakav WGAN representation-extraction branch:
    # when test_num == 0, directly return the entire dataset as the training set.
    if test_num == 0:
        train_dict = {'data': data.tolist(), 'label': labels.tolist()}
        return train_dict, None, None

    # Step 1: split the test set independently
    unique_labels = np.unique(labels)
    test_indices = []
    if enable_stratify:
        # For each class, select test samples only from the original (fixed) region
        for cls in unique_labels:
            cls_indices = np.where(labels == cls)[0]
            if len(cls_indices) < test_num:
                raise ValueError(f"Insufficient class {cls} samples, at least {test_num} is needed!")
            cls_indices = np.sort(cls_indices)  # Keep the order consistent
            selected = cls_indices[:test_num]
            test_indices.extend(selected)
    else:
        test_indices.extend(list(range(class_num * test_num)))

    # Extract the test set
    test_data = data[test_indices].tolist()
    test_labels = labels[test_indices].tolist()
    # Remaining data
    mask = np.ones(len(data), bool)
    mask[test_indices] = False
    rest_data = data[mask]
    rest_labels = labels[mask]

    # Step 2: split the remaining data into training and validation sets
    val_data, val_labels = [], []
    if val_num > 0:
        if enable_stratify:
            # Handle stratified labels for the remaining data
            str_rest_labels = np.argmax(rest_labels, axis=1) if (rest_labels.ndim == 2 and rest_labels.shape[1] > 1) else rest_labels
            train_indices, val_indices = train_test_split(
                np.arange(len(rest_data)), test_size=val_num * class_num, stratify=str_rest_labels, random_state=rng
            )
        else:
            train_indices, val_indices = train_test_split(
                np.arange(len(rest_data)), test_size=val_num * class_num, random_state=rng
            )
        # Extract the training and validation sets
        train_data = rest_data[train_indices].tolist()
        train_labels = rest_labels[train_indices].tolist()
        val_data = rest_data[val_indices].tolist()
        val_labels = rest_labels[val_indices].tolist()
    else:
        train_data = rest_data.tolist()
        train_labels = rest_labels.tolist()

    # Return the results
    train_dict = {'data': train_data, 'label': train_labels}
    val_dict = {'data': val_data, 'label': val_labels} if val_num else None
    test_dict = {'data': test_data, 'label': test_labels}
    return train_dict, val_dict, test_dict


def convert_data_format(full_dict):
    # Extract data and labels
    data = []
    for i in range(len(full_dict['time'])):
        sample_dict = {'time': full_dict['time'][i],
                       'direction': full_dict['direction'][i]
                       }
        data.append(sample_dict)
    labels = full_dict['label']

    # Ensure labels are continuous
    if isinstance(labels, list):
        converted_labels = np.array(labels)  # Convert to a NumPy array
    elif labels.ndim == 2 and labels.shape[1] > 1:
        converted_labels = np.argmax(labels, axis=1)  # If labels are one-hot encoded, convert them to class indices
    else:
        converted_labels = labels
    num_classes = len(np.unique(converted_labels))
    assert num_classes == converted_labels.max() + 1, "Labels are not continuous"

    full_data_dict = {'data': data, 'label': labels}
    return full_data_dict, converted_labels


def extract_specified_subset_from_full_dict(full_dict, num_sample):
    new_dict = {'time': [], 'direction': [], 'label': []}
    lb_count = {lb: 0 for lb in list(set(full_dict['label']))}
    for time_seq, dire_seq, label in zip(full_dict['time'], full_dict['direction'], full_dict['label']):
        if lb_count[label] >= num_sample:
            continue
        new_dict['time'].append(time_seq)
        new_dict['direction'].append(dire_seq)
        new_dict['label'].append(label)
        lb_count[label] += 1
    new_dict['label'] = np.array(new_dict['label'], dtype=np.int8)
    return new_dict


def load_surakav_format_data_dict_from_path(dir_path, num_sample):
    # Reuse the pickle format dataset cache to avoid repetitive processing time during multiple debugging
    dir_path = transform_file_location(dir_path, print_info=False)
    dataset_name = os.path.basename(dir_path)
    cache_filename = transform_file_location(f'converted-{dataset_name}', print_info=False)
    if os.path.exists(cache_filename):
        print('Cached processed dataset file detected! Going to training model directly...')
        with open(cache_filename, 'rb') as file:
            converted_dict = pickle.load(file)
            converted_dict = extract_specified_subset_from_full_dict(converted_dict, num_sample)
        return converted_dict

    def convert_product_seq_to_cell_seq(products):
        times, directions = [abs(products[0]),], [1,]
        for p in products[1:]:
            times.append(abs(p))
            directions.append(np.sign(p))
        times = np.array(times, dtype=np.float32)
        directions = np.array(directions, dtype=np.int8)
        return times, directions

    file_names = os.listdir(dir_path)
    if len(file_names) != 1:
        raise FileNotFoundError('Target directory must have only one pickle-format file!')
    file_path = os.path.join(dir_path, file_names[0])

    new_dict = {'time': [], 'direction': [], 'label': []}
    with open(transform_file_location(file_path), 'rb') as file:
        raw_dict = pickle.load(file)
    for label, product_seqs in tqdm.tqdm(raw_dict.items(), desc="Converting raw-format samples"):
        for product_seq in product_seqs:
            time_seq, dire_seq = convert_product_seq_to_cell_seq(product_seq[0])
            new_dict['time'].append(time_seq)
            new_dict['direction'].append(dire_seq)
            new_dict['label'].append(label)
    new_dict['label'] = np.array(new_dict['label'], dtype=np.int8)

    print('Saving cached processed dataset file...')
    with open(cache_filename, 'wb') as file:
        pickle.dump(new_dict, file)

    new_dict = extract_specified_subset_from_full_dict(new_dict, num_sample)

    return new_dict


def split_balanced(data_dict):
    """
    Evenly split the samples by labels and return the index arrays of the two subsets.
    """
    labels = np.array(data_dict['label'])
    idx_a, idx_b = [], []
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        np.random.shuffle(cls_idx)
        half = len(cls_idx) // 2
        idx_a.extend(cls_idx[:half])
        idx_b.extend(cls_idx[half:])
    return np.array(idx_a), np.array(idx_b)


# ============================== open-world utils ==============================
def sort_by_first_number(file_names):
    def extract_first_number(file_name):
        # Use a regular expression to find the first number in the file name
        match = re.search(r'\d+', file_name)
        if match:
            return int(match.group())
        return float('inf')  # If no number is found, return a very large value
    # Sort using the built-in sorted function and a custom key
    sorted_file_names = sorted(file_names, key=extract_first_number)
    return sorted_file_names


def load_background(bgset_dir, num_bg_sample):
    bgset_dir = transform_file_location(bgset_dir)
    print(f'Loading background pickles from [{bgset_dir}]...')
    merged_dict = {'time': [], 'direction': []}
    filenames = sort_by_first_number(os.listdir(bgset_dir))
    # Select the pickle files to read based on the target number of traces
    filepaths = []
    for fname in filenames:
        if int(fname.split('-')[-1]) <= num_bg_sample:
            filepaths.append(os.path.join(bgset_dir, fname))
        elif int(fname.split('-')[-2]) <= num_bg_sample < int(fname.split('-')[-1]):
            filepaths.append(os.path.join(bgset_dir, fname))
    for fpath in filepaths:
        with open(fpath, 'rb') as f:
            part_dict = pickle.load(f)
        merged_dict['time'] += part_dict['time']
        merged_dict['direction'] += part_dict['direction']
    merged_dict = {attr: vals[:num_bg_sample] for attr, vals in merged_dict.items()}
    return merged_dict


def load_data_dict_open_world(dataset_dir, num_class, num_sample,
                              bgset_dir, num_bg_sample):
    if type(dataset_dir) is str:
        dir_name = os.path.basename(transform_file_location(dataset_dir))
    else:
        dir_name = 'custom'

    # Reuse the pickle format dataset cache to avoid repetitive processing time during multiple debugging
    cache_filename = f'open_world-{dir_name}-mon_class{num_class-1}-N{num_sample}-bg{num_bg_sample}'
    if os.path.exists(cache_filename):
        print('Cached processed dataset file detected! Going to training model directly...')
        with open(transform_file_location(cache_filename), 'rb') as file:
            merged_dict = pickle.load(file)
        return merged_dict

    if type(dataset_dir) is str:
        if 'homepage' in dir_name or 'pretrain' in dir_name:
            merged_dict = load_homepages_parallel(dataset_dir, 100, num_sample)
        elif 'subpage' in dir_name:
            merged_dict = load_subpages_parallel(dataset_dir, 100, num_sample)
    elif type(dataset_dir) is list:
        source_dataset_dir_1, source_dataset_dir_2 = dataset_dir[0], dataset_dir[1]

        def loading_subpages_mixed_with_cached_files():
            """Sample from all traces"""
            if num_sample % 2 == 0:
                half_num_1, half_num_2 = num_sample // 2, num_sample // 2
            else:
                half_num_1, half_num_2 = num_sample // 2 + 1, num_sample // 2
            source_dict_1 = load_subpages_parallel(source_dataset_dir_1, 100, half_num_1)
            source_dict_2 = load_subpages_parallel(source_dataset_dir_2, 100, half_num_2)
            merged_dict = {'time': source_dict_1['time'] + source_dict_2['time'],
                           'direction': source_dict_1['direction'] + source_dict_2['direction'],
                           'label': source_dict_1['label'] + source_dict_2['label']}
            return merged_dict

        # When the number of available subpages for the training set is not specified, sample the dataset from all traces
        merged_dict = loading_subpages_mixed_with_cached_files()

    bg_dict = load_background(bgset_dir, num_bg_sample)
    merged_dict = {'time': merged_dict['time'] + bg_dict['time'],
                   'direction': merged_dict['direction'] + bg_dict['direction'],
                   'label': merged_dict['label'] + [num_class-1] * num_bg_sample}

    print('Saving cached processed dataset file...')
    with open(cache_filename, 'wb') as file:
        pickle.dump(merged_dict, file)

    return merged_dict


def split_dataset_openworld(full_dict, class_num, train_fg_num, val_fg_num, test_fg_num):
    full_data_dict, _ = convert_data_format(full_dict)
    data = np.array(full_data_dict['data'])
    labels = np.array(full_data_dict['label'])

    # The sample order in full_dict is fixed (new samples are always appended to the end),
    # so taking the leading portion as the test set ensures its consistency
    # Step 1: split the test set independently
    unique_labels = np.unique(labels)
    test_indices = []
    # For each class, select test samples only from the original (fixed) region
    for cls in unique_labels:
        cls_indices = np.where(labels == cls)[0]
        if len(cls_indices) < test_fg_num:
            raise ValueError(f"Insufficient class {cls} samples, at least {test_fg_num} is needed!")
        cls_indices = np.sort(cls_indices)  # Keep the order consistent
        if cls != class_num - 1:
            selected = cls_indices[:test_fg_num]
        else:
            bg_test_num = (class_num - 1) * test_fg_num
            if len(cls_indices) < bg_test_num:
                raise ValueError(f"Insufficient test samples for the unmonitored class: at least {bg_test_num} samples are required!")
            selected = cls_indices[:bg_test_num]
        test_indices.extend(selected)

    # Extract the test set
    test_data = data[test_indices].tolist()
    test_labels = labels[test_indices].tolist()
    # Remaining data
    mask = np.ones(len(data), bool)
    mask[test_indices] = False
    rest_data = data[mask]
    rest_labels = labels[mask]

    # Step 2: construct the training and validation sets from the remaining data,
    # while assigning any excess unmonitored samples to the test set
    train_indices_rest = []
    val_indices_rest = []
    additional_test_bg = []  # Indices of excess unmonitored samples to be appended to the test set

    # Process monitored and unmonitored classes separately
    for cls in range(class_num):
        # Get the indices of the current class in the remaining data
        cls_mask = (rest_labels == cls)
        cls_indices = np.where(cls_mask)[0]
        cls_indices = np.sort(cls_indices)  # Keep a fixed order

        if cls != class_num - 1:
            # For monitored classes, each class must have at least train_fg_num + val_fg_num samples
            required = train_fg_num + val_fg_num
            if len(cls_indices) < required:
                raise ValueError(f"Insufficient remaining samples for monitored class {cls}: {required} required, but only {len(cls_indices)} available!")
            # Use the first train_fg_num samples for training, and the next val_fg_num samples for validation
            train_indices_rest.extend(cls_indices[:train_fg_num])
            val_indices_rest.extend(cls_indices[train_fg_num:train_fg_num + val_fg_num])
        else:
            # Requirements for the unmonitored class:
            # The number of training samples should equal the sum over all monitored websites, i.e., (class_num - 1) * train_fg_num
            # The number of validation samples should be (class_num - 1) * val_fg_num
            required_train = (class_num - 1) * train_fg_num
            required_val = (class_num - 1) * val_fg_num
            total_required = required_train + required_val
            if len(cls_indices) < total_required:
                raise ValueError(
                    f"Insufficient remaining samples for the unmonitored class ({cls}): {total_required} required, but only {len(cls_indices)} available!")
            train_indices_rest.extend(cls_indices[:required_train])
            val_indices_rest.extend(cls_indices[required_train:required_train + required_val])
            # Assign excess unmonitored samples (beyond training and validation requirements) to the test set
            if len(cls_indices) > total_required:
                additional_test_bg.extend(cls_indices[required_train + required_val:])

    # Extract the training and validation data according to the collected indices
    train_data = rest_data[train_indices_rest].tolist()
    train_labels = rest_labels[train_indices_rest].tolist()
    val_data = rest_data[val_indices_rest].tolist()
    val_labels = rest_labels[val_indices_rest].tolist()

    # If there are extra unmonitored samples, append them to the test set
    if additional_test_bg:
        extra_test_data = rest_data[additional_test_bg].tolist()
        extra_test_labels = rest_labels[additional_test_bg].tolist()
        test_data.extend(extra_test_data)
        test_labels.extend(extra_test_labels)

    # Construct the output dictionaries
    train_dict = {'data': train_data, 'label': train_labels}
    # Return a validation dictionary if the training/validation setting is enabled; otherwise return None
    val_dict = {'data': val_data, 'label': val_labels} if (train_fg_num + val_fg_num) > 0 else None
    test_dict = {'data': test_data, 'label': test_labels}

    return train_dict, val_dict, test_dict

