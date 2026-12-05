import math
from collections import Counter

import numpy as np

from belief import belief, SET_NAMES
from PolicyRolloutandObsMod import (state_conditioned_observation_model,
                                    inventory_by_set, eligible_pool)

# Only sets that the observation model has an inventory for. Built once.
SETS = np.array([s for s in SET_NAMES if s in inventory_by_set], dtype=object)
RNG = np.random.default_rng()


def I(num_sets):
    """Initial state from a uniform prior."""
    idx = RNG.choice(len(SETS), num_sets, replace=False)
    return tuple(SETS[idx])


def reward(confidence):
    return 100 * sum(c > 0.8 for c in confidence)


def G(state, action, numSets):
    if action == "a_stop":
        return state, (), 0
    o = state_conditioned_observation_model(state, action)
    _, confidence = belief(o, numSets)
    # Looking at pieces does not change which sets you own.
    return state, o, reward(confidence)


def _background():
    """How common each piece is across the whole catalog. Built once."""
    pieces, parts = Counter(), Counter()
    for inventory in inventory_by_set.values():
        pieces.update(inventory)
    for (part, _), qty in pieces.items():
        parts[part] += qty
    return pieces, parts, sum(pieces.values())


BG_PIECES, BG_PARTS, BG_TOTAL = _background()


MIXED_EVIDENCE_ACTION = "__mixed_evidence__"


def _action_log_likelihood(o, state, action, share):
    """Evidence that the sets in state are among the sources of the observed pieces.

    Pieces they contain add evidence (rare ones add more). Other pieces are
    assumed to come from somewhere else and do not count against them.
    """
    counts, total, by_part = eligible_pool(state, action)
    result = 0.0
    for (part, color), seen in Counter(o).items():
        if color is None:
            have, common = by_part.get(part, 0), BG_PARTS.get(part, 0)
        else:
            have, common = counts.get((part, color), 0), BG_PIECES.get((part, color), 0)
        if not have or not common:
            continue
        ratio = (have / total) / (common / BG_TOTAL)
        # No extra credit for more copies than the set contains.
        result += min(seen, have) * math.log1p(share / (1 - share) * ratio)
    return result


def log_likelihood(o, state, action, share=0.5):
    """Score observations, using random-sample likelihood for unmatched pieces."""
    if action != MIXED_EVIDENCE_ACTION:
        return _action_log_likelihood(o, state, action, share)

    result = 0.0
    for crop in o:
        for part, color, weight, source_action in crop:
            score = _action_log_likelihood(
                ((part, color),), state,
                source_action or "a_random_sample", share
            )
            result += weight * score
    return result
