"""Reproduce the continuous CBP schedules with the paper’s paired seeds."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from math import ceil
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from cbp.bounded_score import CUTOFFS
from cbp.bounded_score.batch import Demand, certify_batch

PLAN = json.loads((Path(__file__).resolve().parents[1] / "inputs/primary.json").read_bytes())
LOOKS = PLAN["looks"]
N = 512
M = 10
SCALE = 10000
CUT = np.array([int(c * SCALE) for c in CUTOFFS.values()])
STRATEGIES = {
    "joint_sync": (False, 0),
    "joint_adaptive": (True, 0),
    "joint_shared128": (True, 128),
}
POLICIES = [Demand(level, Fraction(rho, 10), adaptive, shared_until=shared)
            for level in CUTOFFS for rho in PLAN["demand_tenths"]
            for adaptive, shared in STRATEGIES.values()]


def stream(seed, domain, *indices):
    data = json.dumps([seed, PLAN["namespace"], domain, *indices], separators=(",", ":"))
    return random.Random(int.from_bytes(hashlib.sha256(data.encode()).digest(), "big"))


def qualities(seed, block, tight):
    # The interior and near-cutoff versions share every label and task position.
    below = 3 if block % 2 == 0 else 2
    groups = (["low-edge/below"] * below + ["low-edge/above"] * (5 - below)
              + ["high-edge/below"] * (5 - below) + ["high-edge/above"] * below)
    stream(seed, "stratum_assignment").shuffle(groups)
    quotas = PLAN["tight" if tight else "separated"]
    q = np.empty((2, N, M), dtype=np.int32)
    for i, group in enumerate(groups):
        pivot = stream(seed, "pivot_cutoff", i).randrange(3)
        count = stream(seed, "pivot_count", i).randint(*quotas[group])
        left = sorted(stream(seed, "offpivot_count", i, k).randint(16, 48) for k in range(pivot))
        right = sorted(stream(seed, "offpivot_count", i, k).randint(464, 496) for k in range(pivot + 1, 3))
        a, b, c = left + [count] + right
        labels = list("A" * a + "B" * (b - a) + "C" * (c - b) + "D" * (N - c))
        stream(seed, "labels", i).shuffle(labels)
        for t, label in enumerate(labels):
            for side, key in enumerate(("interior", "near_cutoff")):
                rng = stream(seed, "quality", i, t)
                band = rng.choice(PLAN[key][label])
                q[side, t, i] = rng.randint(*band) * 100
    return q


def noise(seed, eta):
    half = eta // 2
    bias = [stream(seed, "bias", j).randint(-half, half) for j in range(M)]
    result = np.zeros((N, M, M), dtype=np.int32)
    for i in range(M):
        for j in range(M):
            if i != j:
                result[:, i, j] = [bias[j] + stream(seed, "residual", i, j, t).randint(-half, half)
                                   for t in range(N)]
    return result


def pressure(r, bad, eta):
    """Last-moving coalition sees honest reports. Rotate one boundary report."""
    x = r.copy()
    good = np.delete(r,bad,axis=2)
    low = np.where(good<0,100000,good).min(2)
    high = good.max(2)
    t,i = np.indices(low.shape)
    up = (t+i)%2 == 0
    edge = np.where(up, low+2*eta, high-2*eta).clip(0,100000)
    for k,j in enumerate(bad):
        # Other colluders shift their original signals within the common envelope.
        shifted = (r[:,:,j]+np.where(up,eta//10,-eta//10)).clip(
            low,high)
        x[:,:,j] = np.where(i==j,-1,np.where((t//2+i)%len(bad)==k,edge,shifted))
    return x


def markets(block):
    seed = PLAN["first_seed"] + block
    order = list(range(N))
    stream(seed, "sampling").shuffle(order)
    bad = stream(seed, "faults").sample(range(M), 4)
    draw = np.random.default_rng(seed + 197).random((N, M))
    signals = [qualities(seed, block, tight)[:, order] for tight in (False, True)]
    for eta in (5000, 10000):
        perturbation = noise(seed, eta)[order]
        for interior, near in signals:
            for percent in PLAN["near_percent"]:
                q = np.where(draw < percent / 100, near, interior)
                scores = np.clip(q[:, :, None] + perturbation, 0, 100000)
                scores[:, range(M), range(M)] = -1
                zero = scores.copy()
                zero[:, :, bad] = np.minimum(0, scores[:, :, bad])
                delayed = scores.copy()
                delayed[64:, 0] = zero[64:, 0]
                yield "clean", q, scores, eta
                yield "pressure", q, pressure(scores, bad, eta), eta
                yield "zero", q, zero, eta
                yield "delayed", q, delayed, eta


def evaluate(q, scores, eta):
    # Latent quality is used only by the audit and final outcome accounting.
    truth = (q[:, :, None] >= CUT).sum(0)
    targets = truth[:, [tuple(CUTOFFS).index(p.level) for p in POLICIES]].T
    eligible = targets >= np.array([ceil(p.rho * N) for p in POLICIES])[:, None]
    misses = np.zeros(len(POLICIES), dtype=bool)

    def audit(n, observe, low, high):
        misses[:] |= (observe & ((low > targets) | (high < targets))).any(1)

    status, when, spent, alarm, hypotheses = certify_batch(
        scores, POLICIES, F=4, eta=Fraction(eta, SCALE), ticks_per_unit=SCALE,
        looks=LOOKS, on_look=audit)
    complete = (status != 0).all(1)
    ok = status == 1
    metrics = dict(executions=spent, resolved=complete, eligible=eligible.sum(1),
                   tp=(ok & eligible).sum(1), alarms=alarm, coverage_fail=misses,
                   false_admission=(ok & ~eligible).any(1),
                   false_exclusion=((status == -1) & eligible).any(1),
                   T_sum=np.where(complete, when.max(1), N), H_sum=hypotheses)
    for j, name in enumerate(STRATEGIES):
        selection = slice(j, None, len(STRATEGIES))
        yield name, dict(demands=len(POLICIES[selection]),
                         **{k: int(v[selection].sum()) for k, v in metrics.items()})


def block_results(block):
    totals = defaultdict(Counter)
    for mode, q, scores, eta in markets(block):
        for method, metrics in evaluate(q, scores, eta):
            totals[mode, method].update(metrics)
    return [dict(seed=PLAN["first_seed"] + block, mode=mode, method=method, **values)
            for (mode, method), values in totals.items()]


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    totals = defaultdict(Counter)
    with (folder / "by_seed.jsonl").open("x") as out, ProcessPoolExecutor(workers) as pool:
        for rows in pool.map(block_results, range(PLAN["blocks"])):
            for row in rows:
                print(json.dumps(row), file=out)
                panel = "delayed" if row["mode"] == "delayed" else "primary"
                totals[panel, row["method"]].update({k: v for k, v in row.items()
                                                    if k not in ("seed", "mode", "method")})
            out.flush()
    with (folder / "summary.jsonl").open("x") as out:
        for (panel, method), counts in totals.items():
            n = counts["demands"]
            row = dict(panel=panel, method=method, **counts,
                       mean_executions=counts["executions"] / n, resolution=counts["resolved"] / n,
                       recall=counts["tp"] / counts["eligible"], mean_rounds=counts["T_sum"] / n)
            print(json.dumps(row), file=out)
            print(panel, method, f'{row["mean_executions"]:.2f}', f'{row["resolution"]:.2%}',
                  f'{row["recall"]:.2%}')
