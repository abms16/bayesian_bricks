from dataclasses import dataclass, field
import math
import random
import time
from typing import Any, Callable

from PolicyRolloutandObsMod import make_explore_then_commit_rollout_policy

def uniform_random_rollout_policy(h, actions, rng):
    """Example rollout policy: choose a legal action uniformly."""
    return rng.choice(tuple(actions))

def sample_particle(particles, rng):
    if not particles:
        raise ValueError("Cannot sample from an empty particle belief.")
    return rng.choice(particles)

def ucb_score(value, parent_visits, action_visits, c):
    if action_visits <= 0:
        return math.inf
    if parent_visits <= 0:
        return value
    return value + c * math.sqrt(math.log(parent_visits) / action_visits)

@dataclass
class POMCP:
    A: Any                    # available actions
    I: Callable[[int], Any]     # initial-state sampler
    G: Callable[[Any, Any], tuple]  # (state, action) -> (next_state, obs, reward)
    num_sets: int = 1
    gamma: float = 0.9
    c: float = 1.0
    epsilon: float = 0.1       # about 22 steps deep instead of 44
    rollout_policy: Callable = make_explore_then_commit_rollout_policy
    Ninit: Any = 0
    Vinit: Any = 0.0
    rng: Any = field(default_factory=random.Random)
    T: dict = field(default_factory=dict)  # (history, action) -> N, V, child particles
    N_history: dict = field(default_factory=dict)
    B: dict = field(default_factory=dict)  # history -> particle list
    expanded_histories: set = field(default_factory=set)
    candidates: dict = field(default_factory=dict)  # real history -> distinct states kept

    def __post_init__(self):
        self.A = tuple(self.A)
        if not self.A:
            raise ValueError("A must contain at least one action.")
        if not 0.0 <= self.gamma <= 1.0 or self.epsilon <= 0:
            raise ValueError("Require 0 <= gamma <= 1 and epsilon > 0.")

    def _init_value(self, h, a):
        return self.Vinit(h, a) if callable(self.Vinit) else self.Vinit

    def _init_count(self, h, a):
        return self.Ninit(h, a) if callable(self.Ninit) else self.Ninit

    def _initialize_history(self, h):
        for a in self.A:
            self.T[(h, a)] = {'N': self._init_count(h, a),
                              'V': self._init_value(h, a), 'B': []}
        self.N_history.setdefault(h, 0)
        self.B.setdefault(h, [])
        self.expanded_histories.add(h)

    def explore(self, h):
        Nh = self.N_history.get(h, 0)
        return max(self.A, key=lambda a: ucb_score(
            self.T[(h, a)]['V'], Nh, self.T[(h, a)]['N'], self.c))

    def rollout(self, s, h=(), depth=0):
        if self.gamma ** depth < self.epsilon:
            return 0.0
        a = self.rollout_policy(h, self.num_sets)
        if a == "a_stop":
            return 0.0
        s_next, o, r = self.G(s, a, self.num_sets)
        return r + self.gamma * self.rollout(s_next, h + ((a, o),), depth + 1)

    def simulate(self, s, h=(), depth=0):
        if self.gamma ** depth < self.epsilon:
            return 0.0

        # Record before the leaf return. Skip depth 0: that particle was
        # sampled from B[h], so re-adding it would skew the belief.
        if depth > 0:
            self.B.setdefault(h, []).append(s)

        if h not in self.expanded_histories:
            self._initialize_history(h)
            return self.rollout(s, h, depth)

        a = self.explore(h)
        if a == "a_stop":          # terminal: nothing to simulate
            s_next, total_return = s, 0.0
        else:
            s_next, o, r = self.G(s, a, self.num_sets)
            child_h = h + ((a, o),)
            total_return = r + self.gamma * self.simulate(s_next, child_h, depth + 1)

        self.N_history[h] = self.N_history.get(h, 0) + 1
        child = self.T[(h, a)]
        child['N'] += 1
        child['V'] += (total_return - child['V']) / child['N']
        return total_return

    def search(self, h=(), timeout_seconds=1.0, max_simulations=None):
        h = tuple(h)
        # Start a fresh tree each step so memory does not keep growing.
        self.T, self.N_history, self.expanded_histories = {}, {}, set()
        self.B = {h: self.B[h]} if h in self.B else {}
        if timeout_seconds is None and max_simulations is None:
            raise ValueError("Set a timeout or simulation limit.")
        deadline = (time.monotonic() + timeout_seconds
                    if timeout_seconds is not None else math.inf)
        simulations = 0
        while time.monotonic() < deadline and (
            max_simulations is None or simulations < max_simulations):
            if h == ():
                s = self.I(self.num_sets)
            else:
                s = sample_particle(self.B.get(h, []), self.rng)
            self.simulate(s, h, 0)
            simulations += 1
        if simulations == 0:
            raise TimeoutError("Search ended before running a simulation.")
        tried = [a for a in self.A if self.T.get((h, a), {}).get('N', 0) > 0]
        # If time only allowed the initial expansion, fall back to the first action.
        return max(tried, key=lambda a: self.T[(h, a)]['V']) if tried else self.A[0]

    def update_belief(self, h, a, o, log_likelihood, extra=(), num_particles=500,
                      start_width=500, shrink=0.5, min_width=10,
                      underdog_share=0.3, fresh=20):
        """Keep many candidate states early, fewer with each image.

        The first list is at least half random states, none of them cut. After
        that, underdog_share of the slots go by lottery to lower-ranked states.
        """
        h = tuple(h)
        new_h = h + ((a, o),)
        k = len(new_h)                                  # images seen so far
        width = max(min_width, int(start_width * shrink ** (k - 1)))
        width = min(width, num_particles)

        def score(s):                                   # uses ALL images so far
            return sum(log_likelihood(obs, s, act) for act, obs in new_h)

        def unique(states):
            return list({tuple(sorted(s)): None for s in states})

        if not h:
            # At most half the first list comes from proposals; the rest is random.
            states = sorted(unique(extra), key=score, reverse=True)[:width // 2]
            seen = dict.fromkeys(states)
            for _ in range(20 * width):
                if len(seen) >= width:
                    break
                seen[tuple(sorted(self.I(self.num_sets)))] = None
            states = list(seen)
        else:
            newcomers = [self.I(self.num_sets) for _ in range(fresh)]
            states = unique(list(self.candidates[h]) + list(extra) + newcomers)

        ranked = sorted(((score(s), s) for s in states), key=lambda x: x[0], reverse=True)
        n_under = int(width * underdog_share)
        leaders, rest = ranked[:width - n_under], ranked[width - n_under:]
        chosen = leaders + self.rng.sample(rest, min(n_under, len(rest)))

        kept = [s for _, s in chosen]
        weights = [math.exp(x - chosen[0][0]) for x, _ in chosen]

        # Every kept candidate gets one particle; the rest go to the better ones.
        self.candidates[new_h] = kept
        self.B[new_h] = kept + self.rng.choices(kept, weights=weights,
                                                k=num_particles - len(kept))
        return new_h

    def set_confidence(self, h, log_likelihood, temper=0.06):
        """Probability of each set given ALL images in h (sums over candidates).

        temper < 1 makes confidence build more gradually; 1 uses full strength.
        """
        states = self.candidates[h]
        logs = [temper * sum(log_likelihood(o, s, a) for a, o in h) for s in states]
        best = max(logs)
        weights = [math.exp(x - best) for x in logs]
        total = sum(weights)
        conf = {}
        for state, w in zip(states, weights):
            for set_id in set(state):
                conf[set_id] = conf.get(set_id, 0.0) + w / total
        return sorted(conf.items(), key=lambda x: x[1], reverse=True)

    __call__ = search