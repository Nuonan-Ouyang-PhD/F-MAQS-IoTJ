"""Matched scheduling methods shared by the coordinator and device runtime."""
import numpy as np


ACTIONS = ('TinyDL', 'FFNN', 'CNN', 'FISVDD')
METHODS = {
    'fixed_low_cost': ('fixed_low', False, None),
    'fixed_high_quality': ('fixed_high', False, None),
    'rule_shield': ('rule', True, None),
    'local_rl_no_algorithm_shield': ('critic', False, None),
    'local_rl_shield': ('critic', True, None),
    'matched_fedavg_shield': ('critic', True, 'mean'),
    'fmaqs_shield': ('critic', True, 'driftguard'),
}


def deterministic_action(kind, quality, costs, mask):
    possible = np.flatnonzero(mask)
    if not len(possible):
        return None
    actions = range(len(ACTIONS))
    if kind == 'fixed_low':
        return min(actions, key=lambda a: (costs[a], a))
    if kind == 'fixed_high':
        return min(actions, key=lambda a: (-quality[a], a))
    if kind == 'rule':
        return int(min(possible, key=lambda a: (-quality[a], costs[a], a)))
    raise ValueError('Expected a deterministic controller')


def persistence_inputs(soc_c, thermal):
    """Evaluate the live, current-temperature model within its validated domain."""
    low, high = thermal['temperature_range_c']
    if not low <= soc_c <= high:
        raise ValueError('Temperature outside validated operating range')
    return [[soc_c]*10 for _ in ACTIONS]
