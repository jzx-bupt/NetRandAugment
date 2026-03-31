import random
import numpy as np

INPUT_LEN = 5000


def extract_bursts(time_seq, dire_seq):
    burst_dicts = []
    pid = 0
    boot_time = 0
    cur_dire = dire_seq[0]
    burst_dict = {'direction': cur_dire,
                  'size': 1,
                  'times': [time_seq[0], ],
                  'boot time': boot_time}
    for time, dire in list(zip(time_seq, dire_seq))[1:]:
        pid += 1
        if dire == cur_dire:
            burst_dict['size'] += 1
            burst_dict['times'].append(time)
        elif dire == 0:
            break
        else:
            cur_dire = dire
            boot_time = burst_dict['times'][-1]
            burst_dicts.append(burst_dict)
            burst_dict = {'direction': cur_dire,
                          'size': 1,
                          'times': [time, ],
                          'boot time': boot_time}
    burst_dicts.append(burst_dict)
    return burst_dicts


def set_input_len(input_len):
    global INPUT_LEN
    INPUT_LEN = int(input_len)


def get_input_len():
    return INPUT_LEN


def unify_seq_len(input_seq, tgt_len=None):
    if tgt_len is None:
        tgt_len = INPUT_LEN
    if len(input_seq) >= tgt_len:
        return input_seq[:tgt_len]
    else:
        return np.pad(input_seq, (0, tgt_len - len(input_seq)), 'constant', constant_values=(0, 0))


def revert_bursts_into_seq_list(burst_dicts):
    time_seq, dire_seq = [], []
    for burst in burst_dicts:
        assert len(burst['times']) == burst['size'], 'Unmatched burst info!'
        time_seq += burst['times']
        dire_seq += [burst['direction']] * burst['size']
    # def check_non_decreasing_all(seq):
    #     return all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
    # assert check_non_decreasing_all(time_seq), 'Non-decreasing time sequences detected!'
    return time_seq, dire_seq


def revert_bursts_into_raw_representation(burst_dicts, tgt_len=None):
    if tgt_len is None:
        tgt_len = INPUT_LEN
    time_seq, dire_seq = revert_bursts_into_seq_list(burst_dicts)
    time_seq = unify_seq_len(np.array(time_seq, dtype=np.float32), tgt_len=tgt_len)
    dire_seq = unify_seq_len(np.array(dire_seq, dtype=np.int8), tgt_len=tgt_len)
    return time_seq, dire_seq


def filter_non_padding_seq(time_arr, dire_arr):
    time_seq, dire_seq = time_arr.tolist(), dire_arr.tolist()
    # Reverse traversal, with an initial value of [sequence length -1] and a final value of 0
    for i in range(len(dire_seq) - 1, -1, -1):
        if dire_seq[i] != 0:
            # if time_seq[i] == 0:
            #     # print(i)
            #     # print(time_seq)
            #     # print(dire_seq)
            #     raise ValueError('Unmatched non-padding subsequences of times and directions!')
            return time_seq[:i+1], dire_seq[:i+1]
    return time_seq, dire_seq


def update_time_seq(time_seq, old_boot_t, new_boot_t):
    updated_times = [t - old_boot_t + new_boot_t for t in time_seq]
    return updated_times


def netclr_shift(time_arr, dire_arr, shift_bound=10, tgt_len=None):
    if tgt_len is None:
        tgt_len = INPUT_LEN

    shift_val = np.random.randint(-shift_bound, shift_bound + 1)
    if shift_val > 0:
        time_seq, dire_seq = time_arr.tolist(), dire_arr.tolist()
        time_seq = time_seq[shift_val:] + [0.0] * shift_val
        dire_seq = dire_seq[shift_val:] + [0] * shift_val
    elif shift_val < 0:
        time_seq, dire_seq = filter_non_padding_seq(time_arr, dire_arr)
        shift_val = abs(shift_val)
        time_bound = time_seq[shift_val] if shift_val < len(time_seq) else time_seq[-1]
        time_seq_prefix = sorted(np.random.uniform(0, time_bound, size=shift_val))
        time_seq = (time_seq_prefix + time_seq)[:tgt_len]
        dire_seq_prefix = list(np.random.choice([-1, 1], size=shift_val))
        dire_seq = (dire_seq_prefix + dire_seq)[:tgt_len]
    else:
        return time_arr, dire_arr
    # prevent generating full-padding sequence
    if all(x == 0 for x in dire_seq[:10]):
        return time_arr, dire_arr

    time_arr = unify_seq_len(np.array(time_seq, dtype=np.float32), tgt_len=tgt_len)
    dire_arr = unify_seq_len(np.array(dire_seq, dtype=np.int8), tgt_len=tgt_len)
    return time_arr, dire_arr



def merge_traces(trace_a, trace_b):
    times_a, directions_a = trace_a
    times_b, directions_b = trace_b
    idx_a, idx_b = 0, 0
    merged_times, merged_directions = [], []
    while idx_a < len(times_a) and idx_b < len(times_b):
        if times_a[idx_a] <= times_b[idx_b]:
            merged_times.append(times_a[idx_a])
            merged_directions.append(directions_a[idx_a])
            idx_a += 1
        else:
            merged_times.append(times_b[idx_b])
            merged_directions.append(directions_b[idx_b])
            idx_b += 1
    if idx_a >= len(times_a):
        merged_times += times_b[idx_b:]
        merged_directions += directions_b[idx_b:]
    else:
        merged_times += times_a[idx_a:]
        merged_directions += directions_a[idx_a:]
    return merged_times, merged_directions


def find_split_idx_by_span(time_seq, span):
    seq_len = len(time_seq)
    target_time = time_seq[-1] - span
    if target_time <= 0 or seq_len < 2:
        return 0
    low, high = 0, seq_len-2
    split_idx = 0
    while low <= high:
        mid = (low + high) // 2
        if time_seq[mid] < target_time:
            split_idx = mid + 1
            low = mid + 1
        else:
            high = mid - 1
    return split_idx


def get_sorted_burst_ids(burst_dicts, direction):
    ids = [i for i, bd in enumerate(burst_dicts) if bd['direction'] == direction]
    sizes = [burst_dicts[i]['size'] for i in ids]
    pairs = sorted(zip(ids, sizes), key=lambda p: p[1], reverse=True)
    sorted_ids = [p[0] for p in pairs]
    return sorted_ids


def find_burst_counterpart_mapping(sorted_ids, ex_sorted_ids):
    # sort same-direction burst in descending sizes
    if len(sorted_ids) == 0 or len(ex_sorted_ids) == 0:
        return {}
    scale = len(ex_sorted_ids) / len(sorted_ids)
    peer_ex_id_mapping = {}
    for raw_rank, raw_id in enumerate(sorted_ids):
        peer_ex_rank = min(int((raw_rank + 1) * scale), len(ex_sorted_ids)) - 1
        peer_ex_id_mapping[raw_id] = ex_sorted_ids[peer_ex_rank]
    return peer_ex_id_mapping


def resample_burst_seqs(burst_dicts, raw_seq_len, target_seq_len):
    # perform scaling equally
    enlarge_factor = target_seq_len / raw_seq_len
    target_burst_sizes_float = [b_dict['size'] * enlarge_factor for b_dict in burst_dicts]
    target_burst_sizes_int = [int(tf) for tf in target_burst_sizes_float]  # always no more than float-size
    fill_budget = target_seq_len - sum(target_burst_sizes_int)
    gaps = [tf - ti for tf, ti in zip(target_burst_sizes_float, target_burst_sizes_int)]
    # arrange the index in descending order by the size of the gaps to distribute the budget
    sorted_fill_ids = sorted(range(len(burst_dicts)), key=lambda idx: gaps[idx], reverse=True)
    for i in sorted_fill_ids:
        if fill_budget <= 0:
            break
        target_burst_sizes_int[i] += 1
        fill_budget -= 1
    return target_burst_sizes_int


def align_burst_dicts(raw_burst_dicts, target_sizes):
    aligned_burst_dicts = []
    for rb_dict, target_size in zip(raw_burst_dicts, target_sizes):
        if rb_dict['size'] < target_size:
            # randomly inject packets
            inject_num = target_size - rb_dict['size']
            if inject_num <= rb_dict['size']:
                inject_positions = random.sample(range(rb_dict['size']), inject_num)    # unrepeatable sampling
            else:
                inject_positions = random.choices(range(rb_dict['size']), k=inject_num)   # repeatable sampling
            inject_positions = sorted(inject_positions, reverse=True)
            for p in inject_positions:
                random_time = random.uniform(rb_dict['times'][p - 1], rb_dict['times'][p]) if p > 0 \
                    else rb_dict['times'][0]
                rb_dict['times'].insert(p, random_time)
        else:
            # randomly remove packets
            remove_num = rb_dict['size'] - target_size
            remove_positions = random.sample(range(rb_dict['size']), remove_num)
            remove_positions = sorted(remove_positions, reverse=True)
            for p in remove_positions:
                rb_dict['times'].pop(p)
        rb_dict['size'] = target_size
        aligned_burst_dicts.append(rb_dict)
    return aligned_burst_dicts
