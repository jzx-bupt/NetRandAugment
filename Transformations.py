import random
import numpy as np
from tqdm import trange

from trans_utils import *


# ============================== Burst-level Transformations ==============================
def swap_burst_pairs(raw_data, swap_ratio=0.05):
    """
    Swap continuous bursts' orders.
    Modified from Oscar's source code of 'intra_sample_augmentation'
    Paper: Towards Fine-Grained Webpage Fingerprinting at Scale, ACM CCS 2024
    Source Code Link: https://zenodo.org/records/13383332
    """
    aug_data = {'time': [],
                'direction': [],
                'label': raw_data['label']}
    for time_seq, dire_seq in zip(raw_data['time'], raw_data['direction']):
        burst_dicts = extract_bursts(time_seq, dire_seq)

        # randomly sample bursts for augmentation
        swap_num = int(len(burst_dicts) * swap_ratio)
        swap_positions = random.sample(range(len(burst_dicts) - 1), swap_num)  # not including the final burst
        swap_positions = sorted(swap_positions)

        # exchange the selected bursts with their subsequent bursts
        for p in swap_positions:
            burst_l, burst_r = burst_dicts[p], burst_dicts[p+1]
            new_times_l = update_time_seq(burst_r['raw_times'],
                                          old_boot_t=burst_r['boot time'],
                                          new_boot_t=burst_l['boot time'])
            new_times_r = update_time_seq(burst_l['raw_times'],
                                          old_boot_t=burst_l['boot time'],
                                          new_boot_t=new_times_l[-1])
            burst_dicts[p], burst_dicts[p+1] = burst_dicts[p+1], burst_dicts[p]
            burst_dicts[p]['times'], burst_dicts[p+1]['times'] = new_times_l, new_times_r
            burst_dicts[p]['boot time'], burst_dicts[p+1]['boot time'] = burst_l['boot time'], new_times_l[-1]

        aug_times, aug_directions = revert_bursts_into_raw_representation(burst_dicts)
        aug_data['time'].append(aug_times)
        aug_data['direction'].append(aug_directions)

    return aug_data


def alter_incoming_bursts(raw_data, upsample_rate=1, downsample_rate=0.5, conditional_exec=True):
    """
    Alter the size of incoming bursts.
    Modified from Deng's NetCLR implementation source code of Website-Fingerprinting-Library
    Paper: Realistic Website Fingerprinting By Augmenting Network Traces, ACM CCS 2023
    Source Code Link: https://github.com/Xinhao-Deng/Website-Fingerprinting-Library
    """
    aug_data = {'time': [],
                'direction': [],
                'label': raw_data['label']}

    def increase_incoming_bursts(burst_dicts):
        for b_dict in burst_dicts:
            if b_dict['direction'] == -1:
                time_seq = b_dict['times']
                inject_num = int(len(time_seq) * upsample_rate * random.random())
                inject_positions = random.sample(range(len(time_seq)), inject_num)
                inject_positions = reversed(sorted(inject_positions))
                for p in inject_positions:
                    random_time = random.uniform(time_seq[p-1], time_seq[p]) if p > 0 else time_seq[0]
                    b_dict['times'].insert(p, random_time)
                b_dict['size'] = len(b_dict['times'])
        return burst_dicts

    def decrease_incoming_bursts(burst_dicts):
        for b_dict in burst_dicts:
            if b_dict['direction'] == -1:
                time_seq = b_dict['times']
                remove_num = int(len(time_seq) * downsample_rate * random.random())
                remove_positions = random.sample(range(len(time_seq)), remove_num)
                remove_positions = reversed(sorted(remove_positions))
                for p in remove_positions:
                    b_dict['times'].pop(p)
                b_dict['size'] = len(b_dict['times'])
        return burst_dicts

    for time_seq, dire_seq in zip(raw_data['time'], raw_data['direction']):
        burst_dicts = extract_bursts(time_seq, dire_seq)

        # Use vanilla transformation applying condition
        if conditional_exec:
            times, directions = filter_non_padding_seq(time_seq, dire_seq)
            if len(times) < 1000:
                burst_dicts = increase_incoming_bursts(burst_dicts)
            elif len(times) > 4000:
                burst_dicts = decrease_incoming_bursts(burst_dicts)
            else:
                if random.random() >= 0.5:
                    burst_dicts = increase_incoming_bursts(burst_dicts)
                else:
                    burst_dicts = decrease_incoming_bursts(burst_dicts)

        # Removing the applying condition of the transformation, equivalent to flipping coins
        else:
            if random.random() >= 0.5:
                burst_dicts = increase_incoming_bursts(burst_dicts)
            else:
                burst_dicts = decrease_incoming_bursts(burst_dicts)

        aug_times, aug_directions = revert_bursts_into_raw_representation(burst_dicts)
        aug_times, aug_directions = netclr_shift(aug_times, aug_directions)
        aug_data['time'].append(aug_times)
        aug_data['direction'].append(aug_directions)

    return aug_data


def insert_outgoing_burst(raw_data, outgoing_burst_dicts, insert_rate=0.3):
    """
    Add outgoing bursts to the burst sizes.
    Modified from Deng's NetCLR implementation source code of Website-Fingerprinting-Library
    Paper: Realistic Website Fingerprinting By Augmenting Network Traces, ACM CCS 2023
    Source Code Link: https://github.com/Xinhao-Deng/Website-Fingerprinting-Library
    """
    aug_data = {'time': [],
                'direction': [],
                'label': raw_data['label']}

    for time_seq, dire_seq in zip(raw_data['time'], raw_data['direction']):
        burst_dicts = extract_bursts(time_seq, dire_seq)
        new_burst_dicts = []
        bid = 0
        packet_count = 0
        cur_boot_time = 0.0
        # Skipping front bursts which including accumulated packets less than 20
        while bid < len(burst_dicts) and packet_count < 20:
            packet_count += burst_dicts[bid]['size']
            cur_boot_time = burst_dicts[bid]['times'][-1]
            new_burst_dicts.append(burst_dicts[bid])
            bid += 1

        for b_dict in burst_dicts[bid:]:
            # Skipping outgoing bursts and size-insufficient incoming bursts
            if b_dict['direction'] == 1 or b_dict['size'] < 10:
                b_dict['times'] = update_time_seq(b_dict['times'],
                                                  old_boot_t=b_dict['boot time'],
                                                  new_boot_t=cur_boot_time)
                b_dict['boot time'] = cur_boot_time
                cur_boot_time = b_dict['times'][-1]
                new_burst_dicts.append(b_dict)
                continue
            # Execute inserting at possibility `insert_rate` on incoming burst
            if random.random() < insert_rate:
                sampled_b_dict = random.choice(outgoing_burst_dicts)
                split_pos = random.randint(3, b_dict['size'] - 3)
                split_burst_l = {'direction': -1,
                                 'size': split_pos,
                                 'times': update_time_seq(b_dict['times'][:split_pos], b_dict['boot time'], cur_boot_time),
                                 'boot time': cur_boot_time}
                cur_boot_time = split_burst_l['times'][-1]
                split_burst_m = {'direction': 1,
                                 'size': sampled_b_dict['size'],
                                 'times': update_time_seq(sampled_b_dict['times'], sampled_b_dict['boot time'], cur_boot_time),
                                 'boot time': cur_boot_time}
                cur_boot_time = split_burst_m['times'][-1]
                split_burst_r = {'direction': -1,
                                 'size': b_dict['size'] - split_pos,
                                 'times': update_time_seq(b_dict['times'][split_pos:], b_dict['times'][split_pos-1], cur_boot_time),
                                 'boot time': cur_boot_time}
                cur_boot_time = split_burst_r['times'][-1]
                new_burst_dicts += [split_burst_l, split_burst_m, split_burst_r]
            # Skipping at possibility `1 - insert_rate` on incoming burst
            else:
                b_dict['times'] = update_time_seq(b_dict['times'],
                                                  old_boot_t=b_dict['boot time'],
                                                  new_boot_t=cur_boot_time)
                b_dict['boot time'] = cur_boot_time
                cur_boot_time = b_dict['times'][-1]
                new_burst_dicts.append(b_dict)

        aug_times, aug_directions = revert_bursts_into_raw_representation(new_burst_dicts)
        aug_times, aug_directions = netclr_shift(aug_times, aug_directions)
        aug_data['time'].append(aug_times)
        aug_data['direction'].append(aug_directions)

    return aug_data


def merge_incoming_bursts(raw_data, merge_rate=0.1, merge_up_limit=5):
    """
    Merge multiple incoming bursts into larger ones.
    Modified from Deng's NetCLR implementation source code of Website-Fingerprinting-Library
    Paper: Realistic Website Fingerprinting By Augmenting Network Traces, ACM CCS 2023
    Source Code Link: https://github.com/Xinhao-Deng/Website-Fingerprinting-Library
    """
    aug_data = {'time': [],
                'direction': [],
                'label': raw_data['label']}

    for time_seq, dire_seq in zip(raw_data['time'], raw_data['direction']):
        burst_dicts = extract_bursts(time_seq, dire_seq)
        new_burst_dicts = []
        bid = 0
        packet_count = 0
        cur_boot_time = 0.0
        # Skipping front bursts which including accumulated packets less than 20
        while bid < len(burst_dicts) and packet_count < 20:
            packet_count += burst_dicts[bid]['size']
            cur_boot_time = burst_dicts[bid]['times'][-1]
            new_burst_dicts.append(burst_dicts[bid])
            bid += 1

        while bid < len(burst_dicts) - merge_up_limit:
            # Skipping outgoing bursts
            if burst_dicts[bid]['direction'] == 1:
                burst_dicts[bid]['times'] = update_time_seq(burst_dicts[bid]['times'],
                                                            old_boot_t=burst_dicts[bid]['boot time'],
                                                            new_boot_t=cur_boot_time)
                burst_dicts[bid]['boot time'] = cur_boot_time
                cur_boot_time = burst_dicts[bid]['times'][-1]
                new_burst_dicts.append(burst_dicts[bid])
                bid += 1
                continue
            # Execute merging at possibility `merge_rate` on incoming burst
            if random.random() < merge_rate:
                # Sample number of target merging incoming bursts, from 2 to `merge_up_limit`
                num_merges = random.randint(2, merge_up_limit)
                merged_burst_dict = {'direction': -1,
                                     'times': [],
                                     'boot time': cur_boot_time}
                # Merge `num_merges` continual incoming bursts and discard including outgoing bursts
                while bid < len(burst_dicts) and num_merges > 0:
                    if burst_dicts[bid]['direction'] == -1:
                        burst_dicts[bid]['times'] = update_time_seq(burst_dicts[bid]['times'],
                                                                    old_boot_t=burst_dicts[bid]['boot time'],
                                                                    new_boot_t=cur_boot_time)
                        merged_burst_dict['times'] += burst_dicts[bid]['times']
                        cur_boot_time = merged_burst_dict['times'][-1]
                        num_merges -= 1
                    bid += 1
                merged_burst_dict['size'] = len(merged_burst_dict['times'])
                new_burst_dicts.append(merged_burst_dict)
            # Skipping at possibility `1 - merge_rate` on incoming burst
            else:
                burst_dicts[bid]['times'] = update_time_seq(burst_dicts[bid]['times'],
                                                            old_boot_t=burst_dicts[bid]['boot time'],
                                                            new_boot_t=cur_boot_time)
                burst_dicts[bid]['boot time'] = cur_boot_time
                cur_boot_time = burst_dicts[bid]['times'][-1]
                new_burst_dicts.append(burst_dicts[bid])
                bid += 1

        aug_times, aug_directions = revert_bursts_into_raw_representation(new_burst_dicts)
        aug_times, aug_directions = netclr_shift(aug_times, aug_directions)
        aug_data['time'].append(aug_times)
        aug_data['direction'].append(aug_directions)

    return aug_data


# ============================== Packet-level Transformations ==============================
def inject_or_remove_packet(raw_data, inject_ratio=0.1, remove_ratio=0.1):
    """
    Custom implementation according to the CF paper's description.
    Paper: Contrastive Fingerprinting: A Novel Website Fingerprinting Attack over Few-shot Traces, WWW 2024
    """
    aug_data = {'time': [],
                'direction': [],
                'label': raw_data['label']}

    for time_seq, dire_seq in zip(raw_data['time'], raw_data['direction']):
        times, directions = filter_non_padding_seq(time_seq, dire_seq)

        if random.random() >= 0.5:
            # randomly sample injecting positions for augmentation
            inject_num = int(len(time_seq) * inject_ratio)
            inject_positions = random.sample(range(len(time_seq)), inject_num)
            inject_positions = reversed(sorted(inject_positions))
            for p in inject_positions:
                random_time = random.uniform(time_seq[p-1], time_seq[p]) if p > 0 else 0.0
                random_dire = random.choice((-1, 1))
                times.insert(p, random_time)
                directions.insert(p, random_dire)
        else:
            # randomly sample removing positions for augmentation
            remove_num = int(len(time_seq) * remove_ratio)
            remove_positions = random.sample(range(len(time_seq)), remove_num)
            remove_positions = reversed(sorted(remove_positions))
            for p in remove_positions:
                times.pop(p)
                directions.pop(p)

        aug_times = unify_seq_len(np.array(times, dtype=np.float32))
        aug_directions = unify_seq_len(np.array(directions, dtype=np.int8))
        aug_data['time'].append(aug_times)
        aug_data['direction'].append(aug_directions)

    return aug_data


