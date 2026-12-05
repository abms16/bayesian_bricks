from dataclasses import dataclass, field
import math
import random
import time
from typing import Any, Callable
from tqdm import trange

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
    epsilon: float = 0.01
    rollout_policy: Callable = make_explore_then_commit_rollout_policy
    Ninit: Any = 0
    Vinit: Any = 0.0
    rng: Any = field(default_factory=random.Random)
    T: dict = field(default_factory=dict)  # (history, action) -> N, V, child particles
    N_history: dict = field(default_factory=dict)
    B: dict = field(default_factory=dict)  # history -> particle list
    expanded_histories: set = field(default_factory=set)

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
        return max(self.A, key=lambda a: self.T[(h, a)]['V'])

    def update_belief(self, h, a, o, num_particles=500, max_attempts=50_000):
        """Rejection-sample particles for the history reached by (a, o)."""
        h = tuple(h)
        new_h = h + ((a, o),)
        particles = list(self.B.get(new_h, []))

        for _ in trange(2):
            if len(particles) >= num_particles:
                break
            s = (sample_particle(self.B.get(h, []), self.rng) if h
                else self.I(self.num_sets))
            s_next, o_sim, _ = self.G(s, a, self.num_sets)
            if o_sim == o:
                particles.append(s_next)

        if not particles:
            raise RuntimeError(f"No simulated state produced observation {o!r} after {a!r}.")
        self.B[new_h] = particles
        return new_h

    __call__ = search