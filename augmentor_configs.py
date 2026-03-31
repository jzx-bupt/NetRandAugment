default_para_records = {
    # Parameters for swap_burst_pairs
    'swap_ratio': 0.05,
    # Parameters for alter_incoming_bursts
    'upsample_rate': 1.0,
    'downsample_rate': 0.5,
    'shift_bound_a': 10,
    # Parameters for merge_incoming_bursts
    'merge_rate': 0.1,
    'merge_up_limit': 5,
    'shift_bound_m': 10,
    # Parameters for insert_outgoing_bursts
    'insert_rate': 0.3,
    'shift_bound_i': 10,
    # Parameters for inject_or_remove_packets
    'inject_ratio': 0.1,
    'remove_ratio': 0.1,
    # Parameters for add_overlapping_segment
    'overlap_ratio': 0.1,
    # Parameters for replace_peer_bursts
    'replace_rate': 0.1,
    # Parameters for generate_linear_interpolation
    'interp_rate': 0.5
}

para_mappings = {
    'swap_burst_pairs': ['swap_ratio'],
    'alter_incoming_bursts': ['upsample_rate', 'downsample_rate', 'shift_bound_a'],
    'merge_incoming_bursts': ['merge_rate', 'merge_up_limit', 'shift_bound_m'],
    'insert_outgoing_bursts': ['insert_rate', 'shift_bound_i'],
    'inject_or_remove_packets': ['inject_ratio', 'remove_ratio'],
    'add_overlapping_segment': ['overlap_ratio'],
    'replace_peer_bursts': ['replace_rate'],
    'generate_linear_interpolation': ['interp_rate']
}
