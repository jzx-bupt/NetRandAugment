import random
import pickle
import numpy as np
import trans_utils
from tqdm import trange

from Generate_out_bursts import OUTGOING_BURSTS_PATH
from load_utils import transform_file_location
from augmentor_configs import *
from trans_utils import *


class Augmentor:
    def __init__(self, randaugment_params=None, input_len=None):
        """
        Initialize the Augmentor with various augmentation parameters.
        """
        self.input_len = int(input_len) if input_len is not None else trans_utils.get_input_len()
        trans_utils.set_input_len(self.input_len)
        # Parameters for each transformation
        for para_name, value in default_para_records.items():
            setattr(self, para_name, value)
        # special use for `insert_outgoing_bursts` transformation
        with open(transform_file_location(OUTGOING_BURSTS_PATH), 'rb') as f:
            self.outgoing_burst_dicts = pickle.load(f)

        self.available_augments = list(para_mappings.keys())

        # Parameters for Randaugment
        self.M_range_mapping = {}
        self.method_para_mapping = {}
        if randaugment_params is not None:
            self.init_Randaugment_mappings()
            self.N = randaugment_params[0]
            self.M = randaugment_params[1]
            # specialize for N_M scale experiment
            if len(randaugment_params) > 2:
                scale = randaugment_params[2]
                M_mask = False
                if len(randaugment_params) > 3:
                    v = randaugment_params[3]
                    if isinstance(v, str):
                        M_mask = v.strip().lower() in ("1", "true", "t", "yes", "y")
                    else:
                        M_mask = bool(v)
                self.redefine_M_mappings(scale=scale, M_mask=M_mask)

    def init_Randaugment_mappings(self):
        self.M_range_mapping = {
            # Parameters for swap_burst_pairs
            'swap_ratio': [(0.05, 0.1), (0.05, 0.15), (0.05, 0.2), (0.05, 0.25), (0.05, 0.3),
                           (0.05, 0.35), (0.05, 0.4)],
            # Parameters for alter_incoming_bursts
            'upsample_rate': [(0.95, 1.05), (0.9, 1.1), (0.85, 1.15), (0.8, 1.2), (0.75, 1.25),
                              (0.7, 1.3), (0.65, 1.35)],
            'downsample_rate': [(0.45, 0.55), (0.4, 0.6), (0.35, 0.65), (0.3, 0.7), (0.25, 0.75),
                                (0.2, 0.8), (0.15, 0.85)],
            'shift_bound_a': [(10, 12), (10, 14), (10, 16), (10, 18), (10, 20),
                              (10, 22), (10, 24)],
            # Parameters for merge_incoming_bursts
            'merge_rate': [(0.05, 0.15), (0.05, 0.2), (0.05, 0.25), (0.05, 0.3), (0.05, 0.35),
                           (0.05, 0.4), (0.05, 0.45)],
            'merge_up_limit': [(3, 4), (3, 5), (3, 6), (3, 7), (3, 8),
                               (3, 9), (3, 10)],
            'shift_bound_m': [(10, 12), (10, 14), (10, 16), (10, 18), (10, 20),
                              (10, 22), (10, 24)],
            # Parameters for insert_outgoing_bursts
            'insert_rate': [(0.25, 0.35), (0.2, 0.4), (0.15, 0.45), (0.10, 0.50), (0.05, 0.55),
                            (0.05, 0.6), (0.05, 0.65)],
            'shift_bound_i': [(10, 12), (10, 14), (10, 16), (10, 18), (10, 20),
                              (10, 22), (10, 24)],
            # Parameters for inject_or_remove_packets
            'inject_ratio': [(0.05, 0.2), (0.05, 0.25), (0.05, 0.3), (0.05, 0.35), (0.05, 0.4),
                             (0.05, 0.45), (0.05, 0.5)],
            'remove_ratio': [(0.05, 0.2), (0.05, 0.25), (0.05, 0.3), (0.05, 0.35), (0.05, 0.4),
                             (0.05, 0.45), (0.05, 0.5)],
            # Parameters for add_overlapping_segment
            'overlap_ratio': [(0.05, 0.2), (0.05, 0.25), (0.05, 0.3), (0.05, 0.35), (0.05, 0.4),
                              (0.05, 0.45), (0.05, 0.5)],
            # Parameters for replace_peer_bursts
            'replace_rate': [(0.05, 0.2), (0.05, 0.25), (0.05, 0.3), (0.05, 0.35), (0.05, 0.4),
                             (0.05, 0.45), (0.05, 0.5)],
            # Parameters for generate_linear_interpolation
            'interp_rate': [(0.45, 0.55), (0.4, 0.6), (0.35, 0.65), (0.3, 0.7), (0.25, 0.75),
                            (0.2, 0.8), (0.15, 0.85)],
        }
        self.method_para_mapping = {
            'swap_burst_pairs': [('swap_ratio', float)],
            'alter_incoming_bursts': [('upsample_rate', float), ('downsample_rate', float), ('shift_bound_a', int)],
            'merge_incoming_bursts': [('merge_rate', float), ('merge_up_limit', int), ('shift_bound_m', int)],
            'insert_outgoing_bursts': [('insert_rate', float), ('shift_bound_i', int)],
            'inject_or_remove_packets': [('inject_ratio', float), ('remove_ratio', float)],
            'add_overlapping_segment': [('overlap_ratio', float)],
            'replace_peer_bursts': [('replace_rate', float)],
            'generate_linear_interpolation': [('interp_rate', float)],
        }

    def redefine_M_mappings(self, scale, M_mask=False):
        para_type_map = {}
        for method, params in self.method_para_mapping.items():
            for p_name, p_type in params:
                para_type_map[p_name] = p_type

        # ---------- (A) scale-based range resizing ----------
        for para_name, para_ranges in self.M_range_mapping.items():
            dtype = para_type_map.get(para_name)
            for i, (l_value, r_value) in enumerate(para_ranges):
                m_value = (l_value + r_value) / 2
                new_span = (r_value - m_value) * scale
                new_l_value = m_value - new_span
                new_r_value = m_value + new_span
                if para_name == 'merge_up_limit':
                    new_l_value = max(2, int(round(new_l_value)))
                elif dtype == int:
                    new_l_value = max(0, int(round(new_l_value)))
                    new_r_value = max(new_l_value, int(round(new_r_value)))
                # dtype == float
                elif para_name == 'upsample_rate':
                    new_l_value = max(0.01, new_l_value)
                else:
                    new_l_value = np.clip(new_l_value, 0, 1)
                    new_r_value = np.clip(new_r_value, 0, 1)
                self.M_range_mapping[para_name][i] = (new_l_value, new_r_value)

        # ---------- (B) build "keep ends, remove middle" masked ranges ----------
        self.M_mask = bool(M_mask)
        if not self.M_mask:
            # keep original (scaled) mapping only
            if hasattr(self, 'M_range_mapping_masked'):
                delattr(self, 'M_range_mapping_masked')
            return
        self.M_range_mapping_masked = {}
        for para_name, para_ranges in self.M_range_mapping.items():
            dtype = para_type_map.get(para_name)

            masked_ranges = []
            # M=1: keep the whole interval
            l_prev, r_prev = para_ranges[0]
            masked_ranges.append([(l_prev, r_prev)])

            # M>=2: subtract previous M interval -> keep two "shell" parts
            for idx in range(1, len(para_ranges)):
                l_cur, r_cur = para_ranges[idx]
                intervals = []

                if dtype is int:
                    # keep only the newly expanded extremes (allow boundary overlap)

                    # left extension exists only when l_cur < l_prev
                    l1, r1 = int(l_cur), int(l_prev)
                    if l1 < r1:  # strict: must truly extend to the left
                        intervals.append((l1, r1))

                    # right extension exists only when r_cur > r_prev
                    l2, r2 = int(r_prev), int(r_cur)
                    if l2 < r2:  # strict: must truly extend to the right
                        intervals.append((l2, r2))
                else:
                    # float: endpoints overlap is negligible; keep two outer parts
                    if l_cur < l_prev:
                        intervals.append((l_cur, l_prev))
                    if r_cur > r_prev:
                        intervals.append((r_prev, r_cur))

                # safety fallback: if intervals is empty (degenerate), keep original
                if not intervals:
                    intervals = [(l_cur, r_cur)]

                masked_ranges.append(intervals)
                l_prev, r_prev = l_cur, r_cur

            self.M_range_mapping_masked[para_name] = masked_ranges

    # def sample_Randaugment_magnitude(self, aug_method):
    #     for (para_name, numeric_type) in self.method_para_mapping[aug_method]:
    #         # M=1 represents the least transformation magnitude
    #         lower_bound, upper_bound = self.M_range_mapping[para_name][self.M - 1]
    #         if numeric_type is int:
    #             setattr(self, para_name, random.randint(lower_bound, upper_bound))
    #         else:
    #             setattr(self, para_name, random.uniform(lower_bound, upper_bound))

    def sample_Randaugment_magnitude(self, aug_method):
        for (para_name, numeric_type) in self.method_para_mapping[aug_method]:
            # choose mapping source
            if getattr(self, "M_mask", False) and hasattr(self, "M_range_mapping_masked"):
                intervals = self.M_range_mapping_masked[para_name][self.M - 1]  # list of (lo, hi)
                # weight by interval length to approximate uniform sampling on the union
                weights = []
                valid_intervals = []
                for lo, hi in intervals:
                    if numeric_type is int:
                        w = max(0, int(hi) - int(lo) + 1)
                    else:
                        w = max(0.0, float(hi) - float(lo))
                    if w > 0:
                        valid_intervals.append((lo, hi))
                        weights.append(w)

                if not valid_intervals:
                    lower_bound, upper_bound = self.M_range_mapping[para_name][self.M - 1]
                else:
                    lower_bound, upper_bound = random.choices(valid_intervals, weights=weights, k=1)[0]
            else:
                lower_bound, upper_bound = self.M_range_mapping[para_name][self.M - 1]

            if numeric_type is int:
                setattr(self, para_name, random.randint(int(lower_bound), int(upper_bound)))
            else:
                setattr(self, para_name, random.uniform(float(lower_bound), float(upper_bound)))

    def cut_off_candidate_augments(self, avail_num):
        self.available_augments = self.available_augments[:avail_num]

    def augment(self, raw_trace, ex_trace_peer, ex_trace_rand, aug_method="random"):
        """
        Augment the trace using a random augmentation method.
        Parameters:
        raw_trace: Input trace data tuple, consists of raw_times and raw_directions.
        Returns:
        aug_trace: Augmented trace data tuple.
        """
        avail_aug_mapping = {aug_name: getattr(self, aug_name) for aug_name in self.available_augments}

        if ex_trace_peer is None:
            del avail_aug_mapping['replace_peer_bursts']
            del avail_aug_mapping['generate_linear_interpolation']

        def single_aug(aug_name):
            if aug_name in ('replace_peer_bursts', 'generate_linear_interpolation'):
                aug = avail_aug_mapping[aug_name]
                return aug(raw_trace[0], raw_trace[1], ex_trace_peer[0], ex_trace_peer[1])
            elif aug_name == 'add_overlapping_segment':
                aug = avail_aug_mapping[aug_name]
                return aug(raw_trace[0], raw_trace[1], ex_trace_rand[0], ex_trace_rand[1])
            else:
                aug = avail_aug_mapping[aug_name]
                return aug(raw_trace[0], raw_trace[1])

        if aug_method == 'random':
            aug_method = random.choice(list(avail_aug_mapping.keys()))
            return single_aug(aug_method)
        elif aug_method == 'Randaugment':
            aug_method_records = []
            for i in range(self.N):
                try:
                    aug_method = random.choice(list(avail_aug_mapping.keys()))
                    aug_method_records.append(aug_method)
                    self.sample_Randaugment_magnitude(aug_method)
                    raw_trace = single_aug(aug_method)
                except Exception as e:
                    print('aug_method_records:', aug_method_records)
                    raise e
            aug_trace = raw_trace
            return aug_trace
        elif type(aug_method) is list:
            return single_aug(random.choice(aug_method))
        elif aug_method == 'NetAugment':
            aug_method = ('alter_incoming_bursts', 'merge_incoming_bursts', 'insert_outgoing_bursts')
            return single_aug(random.choice(aug_method))
        else:
            return single_aug(aug_method)

# ============================== Burst-level Transformations ==============================

    def swap_burst_pairs(self, raw_times, raw_directions):
        """
        Swap continuous bursts' orders.
        Modified from Oscar's source code of 'intra_sample_augmentation'
        Paper: Towards Fine-Grained Webpage Fingerprinting at Scale, ACM CCS 2024
        Source Code Link: https://zenodo.org/records/13383332
        """
        burst_dicts = extract_bursts(raw_times, raw_directions)

        # randomly sample bursts for augmentation
        swap_num = int(len(burst_dicts) * self.swap_ratio)
        swap_positions = random.sample(range(len(burst_dicts) - 1), swap_num)  # not including the final burst
        swap_positions = sorted(swap_positions)

        if len(swap_positions) < 1:
            return raw_times, raw_directions

        # exchange the selected bursts with their subsequent bursts
        for p in swap_positions:
            burst_l, burst_r = burst_dicts[p], burst_dicts[p+1]
            new_times_l = update_time_seq(burst_r['times'],
                                          old_boot_t=burst_r['boot time'],
                                          new_boot_t=burst_l['boot time'])
            new_times_r = update_time_seq(burst_l['times'],
                                          old_boot_t=burst_l['boot time'],
                                          new_boot_t=new_times_l[-1])
            burst_dicts[p], burst_dicts[p+1] = burst_dicts[p+1], burst_dicts[p]
            burst_dicts[p]['times'], burst_dicts[p+1]['times'] = new_times_l, new_times_r
            burst_dicts[p]['boot time'], burst_dicts[p+1]['boot time'] = burst_l['boot time'], new_times_l[-1]

        aug_times, aug_directions = revert_bursts_into_raw_representation(burst_dicts, self.input_len)
        return aug_times, aug_directions

    def alter_incoming_bursts(self, raw_times, raw_directions):
        """
        Alter the size of incoming bursts.
        Modified from Deng's NetCLR implementation source code of Website-Fingerprinting-Library
        Paper: Realistic Website Fingerprinting By Augmenting Network Traces, ACM CCS 2023
        Source Code Link: https://github.com/Xinhao-Deng/Website-Fingerprinting-Library
        """
        def increase_incoming_bursts(burst_dicts):
            for b_dict in burst_dicts:
                if b_dict['direction'] == -1:
                    time_seq = b_dict['times']
                    inject_num = int(b_dict['size'] * self.upsample_rate * random.random())
                    if inject_num <= b_dict['size']:
                        inject_positions = random.sample(range(b_dict['size']), inject_num)  # unrepeatable sampling
                    else:
                        inject_positions = random.choices(range(b_dict['size']), k=inject_num)  # repeatable sampling
                    inject_positions = sorted(inject_positions, reverse=True)
                    for p in inject_positions:
                        random_time = random.uniform(time_seq[p-1], time_seq[p]) if p > 0 else time_seq[0]
                        b_dict['times'].insert(p, random_time)
                    b_dict['size'] = len(b_dict['times'])
            return burst_dicts

        def decrease_incoming_bursts(burst_dicts):
            for b_dict in burst_dicts:
                if b_dict['direction'] == -1:
                    time_seq = b_dict['times']
                    remove_num = int(len(time_seq) * self.downsample_rate * random.random())
                    remove_positions = random.sample(range(len(time_seq)), remove_num)
                    remove_positions = sorted(remove_positions, reverse=True)
                    for p in remove_positions:
                        b_dict['times'].pop(p)
                    b_dict['size'] = len(b_dict['times'])
            return burst_dicts

        burst_dicts = extract_bursts(raw_times, raw_directions)

        times, directions = filter_non_padding_seq(raw_times, raw_directions)
        if len(times) < 1000:
            burst_dicts = increase_incoming_bursts(burst_dicts)
        elif len(times) > 4000:
            burst_dicts = decrease_incoming_bursts(burst_dicts)
        else:
            if random.random() >= 0.5:
                burst_dicts = increase_incoming_bursts(burst_dicts)
            else:
                burst_dicts = decrease_incoming_bursts(burst_dicts)

        aug_times, aug_directions = revert_bursts_into_raw_representation(burst_dicts, self.input_len)
        aug_times, aug_directions = netclr_shift(aug_times, aug_directions, self.shift_bound_a, self.input_len)

        return aug_times, aug_directions

    def insert_outgoing_bursts(self, raw_times, raw_directions):
        """
        Add outgoing bursts to the burst sizes.
        Modified from Deng's NetCLR implementation source code of Website-Fingerprinting-Library
        Paper: Realistic Website Fingerprinting By Augmenting Network Traces, ACM CCS 2023
        Source Code Link: https://github.com/Xinhao-Deng/Website-Fingerprinting-Library
        """
        burst_dicts = extract_bursts(raw_times, raw_directions)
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
            if random.random() < self.insert_rate:
                sampled_b_dict = random.choice(self.outgoing_burst_dicts)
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
        aug_times, aug_directions = netclr_shift(aug_times, aug_directions, self.shift_bound_i, self.input_len)

        return aug_times, aug_directions

    def merge_incoming_bursts(self, raw_times, raw_directions):
        """
        Merge multiple incoming bursts into larger ones.
        Modified from Deng's NetCLR implementation source code of Website-Fingerprinting-Library
        Paper: Realistic Website Fingerprinting By Augmenting Network Traces, ACM CCS 2023
        Source Code Link: https://github.com/Xinhao-Deng/Website-Fingerprinting-Library
        """
        burst_dicts = extract_bursts(raw_times, raw_directions)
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

        while bid < len(burst_dicts) - self.merge_up_limit:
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
            if random.random() < self.merge_rate:
                # Sample number of target merging incoming bursts, from 2 to `merge_up_limit`
                num_merges = random.randint(2, self.merge_up_limit)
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
        aug_times, aug_directions = netclr_shift(aug_times, aug_directions, self.shift_bound_m, self.input_len)

        return aug_times, aug_directions

    def replace_peer_bursts(self, raw_times, raw_directions, ex_times, ex_directions):
        """
        Replace random bursts with counterparts from same-class sample.
        """
        burst_dicts = extract_bursts(raw_times, raw_directions)
        ex_burst_dicts = extract_bursts(ex_times, ex_directions)

        outgoing_ids = get_sorted_burst_ids(burst_dicts, direction=1)
        incoming_ids = get_sorted_burst_ids(burst_dicts, direction=-1)
        ex_outgoing_ids = get_sorted_burst_ids(ex_burst_dicts, direction=1)
        ex_incoming_ids = get_sorted_burst_ids(ex_burst_dicts, direction=-1)

        outgoing_peer_ex_id_mapping = find_burst_counterpart_mapping(outgoing_ids, ex_outgoing_ids)
        incoming_peer_ex_id_mapping = find_burst_counterpart_mapping(incoming_ids, ex_incoming_ids)
        new_burst_dicts = []
        cur_boot_time = 0.0

        for bid, b_dict in enumerate(burst_dicts):
            # Execute replacing at possibility `replace_rate` on each burst
            if random.random() < self.replace_rate:
                if b_dict['direction'] == 1:
                    peer_ex_bid = outgoing_peer_ex_id_mapping.get(bid)
                else:
                    peer_ex_bid = incoming_peer_ex_id_mapping.get(bid)
                peer_burst = ex_burst_dicts[peer_ex_bid] if peer_ex_bid else b_dict
                replaced_burst = {'direction': peer_burst['direction'],
                                  'size': peer_burst['size'],
                                  'times': update_time_seq(peer_burst['times'], peer_burst['boot time'], cur_boot_time),
                                  'boot time': cur_boot_time}
                cur_boot_time = replaced_burst['times'][-1]
                new_burst_dicts.append(replaced_burst)
            # Skipping at possibility `1 - replace_rate` on each burst
            else:
                b_dict['times'] = update_time_seq(b_dict['times'],
                                                  old_boot_t=b_dict['boot time'],
                                                  new_boot_t=cur_boot_time)
                b_dict['boot time'] = cur_boot_time
                cur_boot_time = b_dict['times'][-1]
                new_burst_dicts.append(b_dict)

        aug_times, aug_directions = revert_bursts_into_raw_representation(new_burst_dicts)

        return aug_times, aug_directions

# ============================== Packet-level Transformations ==============================

    def inject_or_remove_packets(self, raw_times, raw_directions):
        """
        Custom implementation according to the CF paper's description.
        Paper: Contrastive Fingerprinting: A Novel Website Fingerprinting Attack over Few-shot Traces, WWW 2024
        """
        times, directions = filter_non_padding_seq(raw_times, raw_directions)

        if random.random() >= 0.5:
            # randomly sample injecting positions for augmentation
            inject_num = int(len(times) * self.inject_ratio)
            inject_positions = random.sample(range(len(times)), inject_num)
            inject_positions = sorted(inject_positions, reverse=True)
            for p in inject_positions:
                random_time = random.uniform(times[p-1], times[p]) if p > 0 else 0.0
                random_dire = random.choice((-1, 1))
                times.insert(p, random_time)
                directions.insert(p, random_dire)
        else:
            # randomly sample removing positions for augmentation
            remove_num = int(len(times) * self.remove_ratio)
            remove_positions = random.sample(range(len(times)), remove_num)
            remove_positions = sorted(remove_positions, reverse=True)
            for p in remove_positions:
                times.pop(p)
                directions.pop(p)

        aug_times = unify_seq_len(np.array(times, dtype=np.float32), self.input_len)
        aug_directions = unify_seq_len(np.array(directions, dtype=np.int8), self.input_len)

        return aug_times, aug_directions

    def add_overlapping_segment(self, raw_times, raw_directions, ex_times, ex_directions):
        """
        Add overlapping trace segments to the head or tail parts.
        """
        times, directions = filter_non_padding_seq(raw_times, raw_directions)
        ex_times, ex_directions = filter_non_padding_seq(ex_times, ex_directions)
        overlap_len = int(len(times) * self.overlap_ratio)
        overlap_len = overlap_len if overlap_len < len(ex_times) else len(ex_times)
        if overlap_len == 0:
            return raw_times, raw_directions

        if random.random() >= 0.5:
            # add overlapping trace segments at the start
            offset_time = ex_times[-overlap_len]
            ex_times, ex_directions = ex_times[-overlap_len:], ex_directions[-overlap_len:]
            ex_times = [t - offset_time for t in ex_times]
            merged_times, merged_directions = merge_traces((times, directions),
                                                           (ex_times, ex_directions))
        else:
            # add overlapping trace segments at the end
            ex_times, ex_directions = ex_times[:overlap_len], ex_directions[:overlap_len]
            split_idx = find_split_idx_by_span(times, ex_times[-1])
            offset_time = times[split_idx]
            ex_times = [t + offset_time for t in ex_times]
            fixed_times, fixed_directions = times[:split_idx], directions[:split_idx]
            alter_times, alter_directions = times[split_idx:], directions[split_idx:]
            merged_times, merged_directions = merge_traces((alter_times, alter_directions),
                                                           (ex_times, ex_directions))
            merged_times = fixed_times + merged_times
            merged_directions = fixed_directions + merged_directions

        aug_times = unify_seq_len(np.array(merged_times, dtype=np.float32), self.input_len)
        aug_directions = unify_seq_len(np.array(merged_directions, dtype=np.int8), self.input_len)

        return aug_times, aug_directions

    def generate_linear_interpolation(self, raw_times, raw_directions, ex_times, ex_directions):
        """
        Generate linear interpolation sample by two same-class sample.
        """
        times, directions = filter_non_padding_seq(raw_times, raw_directions)
        ex_times, ex_directions = filter_non_padding_seq(ex_times, ex_directions)

        # aug_trace = α * raw_trace + (1 - α) * ex_trace
        alpha = 1.0 - random.random() * self.interp_rate
        # min(len_raw, len_ex) ≤ aug_len ≤ max(len_raw, len_ex)
        aug_len = int(alpha * len(times) + (1 - alpha) * len(ex_times))

        # scale each burst at same ratio
        burst_dicts = extract_bursts(times, directions)
        target_burst_sizes = resample_burst_seqs(burst_dicts, len(times), aug_len)
        ex_burst_dicts = extract_bursts(ex_times, ex_directions)
        ex_target_burst_sizes = resample_burst_seqs(ex_burst_dicts, len(ex_times), aug_len)

        # perform linear interpolation at aligned sequence with same valid-length
        aligned_burst_dicts = align_burst_dicts(burst_dicts, target_burst_sizes)
        times, directions = revert_bursts_into_seq_list(aligned_burst_dicts)
        aligned_ex_burst_dicts = align_burst_dicts(ex_burst_dicts, ex_target_burst_sizes)
        ex_times, ex_directions = revert_bursts_into_seq_list(aligned_ex_burst_dicts)
        # perform linear interpolation on time sequence
        new_times = [alpha * t1 + (1 - alpha) * t2 for t1, t2 in zip(times, ex_times)]
        # perform linear interpolation on direction sequence
        signs = [alpha * d1 + (1 - alpha) * d2 for d1, d2 in zip(directions, ex_directions)]
        new_directions = [1 if s >= 0 else -1 for s in signs]

        aug_times = unify_seq_len(np.array(new_times, dtype=np.float32), self.input_len)
        aug_directions = unify_seq_len(np.array(new_directions, dtype=np.int8), self.input_len)

        return aug_times, aug_directions

