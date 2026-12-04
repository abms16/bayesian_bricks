# Generated from PolicyRolloutandObsMod.ipynb.

# ## Optional explore-then-commit rollout policy
#
# This policy is added separately; the original POMCP `explore`, `rollout`, and `search` methods remain unchanged. Pass the returned function as the existing `rollout_policy` argument. It uses the designated `random_collection` action as its exploration action. Otherwise it greedily selects the available non-exploration action with the highest supplied value estimate. The exploration probability is `N_sets / (N_sets + n + 1)`, so larger collections explore more initially and the probability declines as the observation count increases.

N_sets = int(input('How many sets are in the collection? '))
if N_sets < 0:
    raise ValueError('N_sets must be nonnegative.')


def make_explore_then_commit_rollout_policy(
    N_sets,
    exploration_action='random_sample',
    value_fn=lambda h, a: 0.0,
    observations_collected_fn=lambda h: len(h),
):
    # Explore with the fixed random_sample action using p = N_sets / (N_sets + n + 1).
    # Otherwise, commit to the non-exploration action with the greatest value_fn estimate.
    # As n (the observation count from observations_collected_fn) grows, exploration declines.
    """Create a POMCP-compatible rollout policy (history, actions, rng) -> action."""
    if N_sets < 0:
        raise ValueError('N_sets must be nonnegative.')

    def policy(h, actions, rng):
        actions = tuple(actions)
        if exploration_action not in actions:
            raise ValueError('The exploration action must be present in actions.')
        n = max(0, int(observations_collected_fn(h)))
        p_explore = N_sets / (N_sets + n + 1)
        if rng.random() < p_explore:
            return exploration_action
        greedy_actions = [a for a in actions if a != exploration_action]
        if not greedy_actions:
            return exploration_action
        return max(greedy_actions, key=lambda a: value_fn(h, a))

    return policy

# Create once, then pass as rollout_policy=rollout_policy to POMCP(...).
# Supply value_fn when useful action-value estimates are available.
rollout_policy = make_explore_then_commit_rollout_policy(
    N_sets=N_sets,
    exploration_action='random_sample',
)


# ## State-conditioned observation model
#
# This section only creates observations; it does not implement the POMCP transition/reward function `G` or update beliefs. First, it loads each set's latest non-spare inventory. Given a hidden collection state `s`, it pools those inventories, counting repeated set IDs more than once. The chosen action then selects the eligible pieces: all pieces for a random sample, or only a requested color or part category.
#
# The model draws a sample size `N` from a rounded normal distribution centered at 22.5 with standard deviation 3.75, truncated to integers 15 through 30. If the eligible pool has fewer than `N` pieces, it returns the whole eligible pool. It samples physical pieces without replacement, weighted by remaining quantity. The certain scanner assumption means each sampled part/color pair is observed exactly. The result is sorted into a hashable tuple for use in POMCP histories; duplicate pairs remain present.
#
# The functions at the bottom are placeholders for the separate belief-model implementation.


# Imports for reading the Rebrickable data and representing part counts.
from pathlib import Path
from collections import Counter
import random
import pandas as pd
from math import exp, lgamma, log
from statistics import NormalDist

# Locate the project data folder whether the notebook runs at the project root or one level below it.
ROOT = Path.cwd()
if not (ROOT / 'all_downloads').exists():
    ROOT = ROOT.parent
DATA_DIR = ROOT / 'all_downloads'
# Inventory versions can repeat a set; keep only its latest version to avoid double-counting.
inventory_rows = pd.read_csv(
    DATA_DIR / 'inventories.csv',
    usecols=['id', 'version', 'set_num'],
    dtype={'set_num': 'string'},
)
latest_inventories = inventory_rows.sort_values(
    ['set_num', 'version', 'id']
).drop_duplicates('set_num', keep='last')
inventory_id_to_set = dict(zip(latest_inventories['id'], latest_inventories['set_num']))
latest_inventory_ids = set(inventory_id_to_set)

# Part categories are needed when an action requests a category-filtered sample.
part_rows = pd.read_csv(
    DATA_DIR / 'parts.csv',
    usecols=['part_num', 'part_cat_id'],
    dtype={'part_num': 'string'},
)
category_by_part = dict(zip(part_rows['part_num'], part_rows['part_cat_id']))

# Build a compact set -> (part, color) -> quantity lookup. Read in chunks to limit memory use.
# Spare rows are excluded, but repeated ordinary parts stay represented by their full quantity.
inventory_by_set = {}
for chunk in pd.read_csv(
    DATA_DIR / 'inventory_parts.csv',
    usecols=['inventory_id', 'part_num', 'color_id', 'quantity', 'is_spare'],
    dtype={'part_num': 'string'},
    chunksize=500_000,
):
    # Ignore inventory records that are not the selected latest version of a set.
    chunk = chunk[chunk['inventory_id'].isin(latest_inventory_ids)]
    if chunk.empty:
        continue
    # Remove only designated extra/spare pieces.
    is_spare = chunk['is_spare'].astype(str).str.strip().str.lower().isin(
        ['true', '1', 'yes']
    )
    chunk = chunk[~is_spare].copy()
    if chunk.empty:
        continue
    chunk['set_num'] = chunk['inventory_id'].map(inventory_id_to_set)
    chunk['color_id'] = pd.to_numeric(chunk['color_id'], errors='coerce').fillna(-1).astype(int)
    chunk['quantity'] = pd.to_numeric(chunk['quantity'], errors='coerce').fillna(0).astype(int)
    # Combine duplicate rows for the same set/part/color by summing their piece quantities.
    grouped = chunk.groupby(['set_num', 'part_num', 'color_id'])['quantity'].sum()
    for (set_num, part_id, color_id), quantity in grouped.items():
        inventory_by_set.setdefault(str(set_num), Counter())[(str(part_id), int(color_id))] += int(quantity)
print(f'Loaded non-spare inventories for {len(inventory_by_set):,} sets.')

# Pool all set inventories in a hidden state; repeated set IDs represent multiple copies.
def _collection_inventory(state):
    set_ids = (state,) if isinstance(state, str) else tuple(state)
    pool = Counter()
    for set_id in set_ids:
        set_id = str(set_id)
        if set_id not in inventory_by_set:
            raise KeyError(f'No latest inventory found for set {set_id!r}.')
        pool.update(inventory_by_set[set_id])
    return pool

# Restrict the pooled inventory according to the action ID format used in A.csv.
def _eligible_inventory(state, action):
    pool = _collection_inventory(state)
    action = str(action)
    # Random sampling can draw any part/color pair present in the collection.
    if action in ('a_random_sample', 'random_sample'):
        return pool
    # Stop produces no piece observation. Terminal handling belongs to G/planning logic.
    if action == 'a_stop':
        return Counter()
    # Color actions keep only pieces whose color ID matches the suffix.
    if action.startswith('a_color_'):
        color_id = int(action.removeprefix('a_color_'))
        return Counter({key: qty for key, qty in pool.items() if key[1] == color_id})
    # Category actions keep pieces whose part metadata maps to the requested category ID.
    if action.startswith('a_category_'):
        category_id = int(action.removeprefix('a_category_'))
        return Counter({key: qty for key, qty in pool.items()
                        if int(category_by_part.get(key[0], -1)) == category_id})
    raise ValueError(f'Unsupported sample action: {action!r}')

# Convert the normal curve into discrete integer probabilities, then renormalize within bounds.
def _sample_size_probabilities(min_bricks=15, max_bricks=30,
                               mean_bricks=22.5, stddev_bricks=3.75):
    if min_bricks > max_bricks or stddev_bricks <= 0:
        raise ValueError('Invalid normal sample-size parameters.')
    normal = NormalDist(mu=mean_bricks, sigma=stddev_bricks)
    sizes = list(range(min_bricks, max_bricks + 1))
    weights = [normal.cdf(n + 0.5) - normal.cdf(n - 0.5) for n in sizes]
    total = sum(weights)
    return {n: weight / total for n, weight in zip(sizes, weights)}

# Main observation sampler: its output depends on both hidden collection state and action.
def state_conditioned_observation_model(
    state, action, rng=random, min_bricks=15, max_bricks=30,
    mean_bricks=22.5, stddev_bricks=3.75,
):
    """Sample an exact, hashable observation from the inventory in hidden collection state."""
    # Determine the actual physical pool this action is allowed to sample.
    eligible = _eligible_inventory(state, action)
    if str(action) == 'a_stop' or not eligible:
        return ()
    size_probs = _sample_size_probabilities(
        min_bricks, max_bricks, mean_bricks, stddev_bricks
    )
    # Draw N from the truncated normal; cap it if the eligible physical pool is smaller.
    requested_n = rng.choices(
        list(size_probs), weights=list(size_probs.values()), k=1
    )[0]
    n = min(requested_n, sum(eligible.values()))
    # Sequential quantity-weighted draws without replacement model grabbing physical pieces.
    remaining = eligible.copy()
    observed = []
    for _ in range(n):
        combos = list(remaining)
        combo = rng.choices(combos, weights=[remaining[c] for c in combos], k=1)[0]
        observed.append(combo)
        remaining[combo] -= 1
        if remaining[combo] == 0:
            del remaining[combo]
    # Sort for stable, hashable POMCP history keys; sorting does not remove duplicates.
    return tuple(sorted(observed))

# Belief updates are intentionally left to the other contributor.
def update_collection_belief(belief, action, observation):
    """Placeholder: the belief-model owner will implement posterior reweighting."""
    raise NotImplementedError('Belief updating is implemented separately.')

def update_pomcp_particles(planner, belief, history, action, observation):
    """Placeholder: the belief-model owner will connect posterior particles to POMCP."""
    raise NotImplementedError('POMCP belief-particle updates are implemented separately.')
