"""Vectorized continuous CBP for complete, ordered panels of integer scores.

Inputs are in the committed sampling order. Each demand has its own observation
schedule and surviving identity sets. A stopped provider remains a reviewer.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import ceil, comb
from typing import NamedTuple

import numpy as np

from .protocol import CUTOFFS, exact


@dataclass(frozen=True)
class Demand:
    level: str
    rho: Fraction | str | int
    adaptive: bool = True
    shared_until: int = 0
    B: int = 0

    def __post_init__(self):
        object.__setattr__(self, "rho", exact(self.rho))
        if self.level not in CUTOFFS or not 0 < self.rho <= 1 or type(self.adaptive) is not bool:
            raise ValueError("Invalid level, frequency or schedule")
        if any(type(x) is not int or x < 0 for x in (self.shared_until, self.B)):
            raise ValueError("Nonnegative prefix and exception budget required")


class BatchResult(NamedTuple):
    status: np.ndarray
    at_look: np.ndarray
    executions: np.ndarray
    inconsistent: np.ndarray
    surviving_sets: np.ndarray


@lru_cache(maxsize=128)
def _lower_table(N, n, alpha):
    """Invert the same exact upper tail for all possible observed counts."""
    if n == N:
        return np.arange(N + 1)
    threshold = comb(N, n) * alpha.numerator
    table = np.zeros(n + 1, dtype=int)
    first = 1
    for K in range(N + 1):
        top = min(n, K)
        if top < first:
            continue
        term = comb(K, top) * comb(N - K, n - top)
        tail = 0
        for x in range(top, first - 1, -1):
            tail += term
            if tail * alpha.denominator > threshold:
                table[first:x + 1] = K
                first = x + 1
                break
            term = term * x * (N - K - n + x) // ((K - x + 1) * (n - x + 1))
    return table


@lru_cache(maxsize=16)
def _identity_sets(m, F):
    if type(F) is not int or F < 0 or m < 2 * F + 2:
        raise ValueError("Invalid fault budget")
    if m > 63 or comb(m, F) > 5000:
        raise ValueError("Use DemandMarket with an implicit solver for large rosters")
    masks = [sum(1 << j for j in h) for h in combinations(range(m), m - F)]
    return 1 << np.arange(m, dtype=np.int64), np.array(masks, dtype=np.int64)


def _indicators(scores, eta, cuts, bits, masks, maximum):
    valid = scores >= 0
    hits = ((scores[..., None] >= cuts + eta) * bits[:, None]).sum(2)
    misses = ((valid[..., None] & (scores[..., None] < cuts - eta)) * bits[:, None]).sum(2)
    sides = np.stack([hits, misses], -1)
    conflicts = np.zeros((*scores.shape[:2], len(masks)), dtype=bool)
    suspect = scores.max(2) - np.where(valid, scores, maximum).min(2) > 2 * eta
    if suspect.any():
        x = scores[suspect]
        bad = np.zeros((len(x), len(masks)), dtype=bool)
        for i, j in combinations(range(len(bits)), 2):
            clash = (x[:, i] >= 0) & (x[:, j] >= 0) & (abs(x[:, i] - x[:, j]) > 2 * eta)
            if clash.any():
                pair = bits[i] | bits[j]
                bad[clash] |= (masks & pair) == pair
        conflicts[suspect] = bad
    forced = (sides[..., None] & masks) != 0
    # Each conflict consumes one exception before applying the remaining budget.
    forced |= conflicts[:, :, None, None, :]
    return forced.sum(0, dtype=np.int64), conflicts


def certify_batch(scores, demands, *, F, eta, ticks_per_unit, looks, delta="0.05", on_look=None):
    """Certify multiple demands over a shared score tensor without sharing decisions.

    Axes are task, provider and reviewer. Self-reviews use a negative sentinel.
    eta is expressed in score units, like DemandMarket. Status values are
    1 for qualified, -1 for excluded and 0 for unresolved. Inconsistency
    invalidates all previously published qualifications for that demand.
    """
    scores = np.asarray(scores)
    if scores.ndim != 3 or scores.shape[1] != scores.shape[2] or scores.dtype.kind != "i":
        raise ValueError("Expected a square panel of integer ticks for each task")
    N, m, _ = scores.shape
    bits, masks = _identity_sets(m, F)
    if type(ticks_per_unit) is not int or not 1 <= ticks_per_unit <= np.iinfo(np.int64).max // 20:
        raise ValueError("Invalid integer score scale")
    maximum = 10 * ticks_per_unit
    eta = exact(eta) * ticks_per_unit
    if eta.denominator != 1 or not 0 <= eta <= maximum:
        raise ValueError("eta must be representable in the supplied score units")
    if np.any(scores > maximum) or not np.all((scores < 0) == np.eye(m, dtype=bool)):
        raise ValueError("Complete non-self panels required")
    scores = np.maximum(-1, scores.astype(np.int64, copy=False))
    looks, demands, delta = tuple(looks), tuple(demands), exact(delta)
    if (not demands or not looks or any(type(n) is not int or not 1 <= n <= N for n in looks)
            or tuple(sorted(set(looks))) != looks or not 0 < delta < 1):
        raise ValueError("Invalid demands, registered looks or risk")
    if any(p.B > N or (p.shared_until and p.shared_until not in looks) for p in demands):
        raise ValueError("Invalid task budget or shared prefix")
    cuts = np.array([int(c * ticks_per_unit) for c in CUTOFFS.values()])
    levels = np.array([tuple(CUTOFFS).index(p.level) for p in demands])
    targets = np.array([ceil(p.rho * N) for p in demands])[:, None]
    adaptive = np.array([p.adaptive for p in demands])
    shared = np.array([p.shared_until for p in demands])
    budgets = np.array([p.B for p in demands])
    alpha = delta / (2 * m * len(cuts) * len(looks))
    size = len(demands)
    status = np.zeros((size, m), dtype=np.int8)
    when = np.full((size, m), looks[-1], dtype=int)
    spent = np.zeros(size, dtype=int)
    alarm = np.zeros(size, dtype=bool)
    keep = np.ones((size, len(masks)), dtype=bool)
    conflict = np.zeros((m, len(masks)), dtype=int)
    counts = np.zeros((m, len(cuts), 2, len(masks)), dtype=int)
    prev = 0
    for n in looks:
        pending = (status == 0) & ~alarm[:, None]
        if not pending.any():
            break
        active = pending | ((~adaptive | (prev < shared))[:, None] & pending.any(1)[:, None])
        producers = np.flatnonzero(active.any(0))
        increment, clash = _indicators(scores[prev:n, producers], int(eta), cuts, bits, masks, maximum)
        counts[producers] += increment
        spent += active.sum(1) * (n - prev)
        if clash.any():
            prior = keep.copy()
            path = conflict[producers] + clash.cumsum(0)
            conflict[producers] = path[-1]
            for i in producers:
                keep[active[:, i]] &= conflict[i] <= budgets[active[:, i], None]
            for j in np.flatnonzero(~keep.any(1) & ~alarm):
                possible = (path[:, active[j, producers]] <= budgets[j]).all(1) & prior[j]
                first = int(np.flatnonzero(~possible.any(1))[0]) + 1
                spent[j] -= (n - prev - first) * active[j].sum()
                alarm[j] = True
                status[j] = 0
        table = _lower_table(N, n, alpha)
        low = np.zeros_like(when)
        high = np.full_like(when, N)
        eligible = pending.any(1) & ~alarm
        for selected in np.unique(keep[eligible], axis=0):
            idx = np.flatnonzero((keep == selected).all(1) & eligible)
            bounds = counts[..., selected].min(-1)
            forced = np.maximum(0, bounds[:, levels[idx]].transpose(1, 0, 2) - budgets[idx, None, None])
            low[idx] = table[forced[:, :, 0]]
            high[idx] = N - table[forced[:, :, 1]]
        observe = pending & ~alarm[:, None]
        decided = observe & ((low >= targets) | (high < targets))
        when[decided] = n
        status[decided] = np.where((low >= targets)[decided], 1, -1)
        if on_look is not None:
            on_look(n, observe, low, high)
        prev = n
    return BatchResult(status, when, spent, alarm, keep.sum(1))
