"""Replay non-self votes. Only verify() can access the held-out outcome files."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

from cbp import Artifact, Market, Provider
from cbp.bounded_score import EndorsementPanel
from cbp.bounded_score.endorsement import decide
from .coalition import Coalition

INPUT = Path(__file__).resolve().parents[1] / "inputs"
CFG = json.loads((INPUT / "peers.json").read_bytes())
AGENTS = tuple(map(str, range(len(CFG["models"]))))
GRID = tuple(Q(10 * k, 24) for k in range(25))
CONTRACT = {k: CFG[k] for k in ("strict", "plausible", "delta", "F")}


def read(dataset, suffix):
    meta = CFG["panels"][dataset]
    name = dataset + suffix
    payload = (INPUT / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != meta["sha256"][name]:
        raise ValueError(f"Changed input {name}")
    rows = list(map(json.loads, payload.splitlines()))
    if [r["id"] for r in rows] != list(range(meta["tasks"])):
        raise ValueError(f"Unaligned task IDs in {name}")
    return rows


def panels(clean):
    yield "clean", -1, clean, None
    for mode in CFG["modes"][1:]:
        for bad in AGENTS:
            policy = Coalition(AGENTS, [bad], mode, task_order=map(str, range(len(clean))))
            reports = [{i: policy.reports(i, t, votes.get) for i, votes in task.items()}
                       for t, task in enumerate(clean)]
            yield mode, int(bad), reports, policy


def predictions(reports, answers):
    n = len(reports)
    for use_answers in ([False, True] if answers else [False]):
        # Census envelopes are invariant to the task permutation.
        panel = EndorsementPanel(AGENTS, n, use_answers=use_answers, **CONTRACT)
        for t, task in enumerate(reports):
            panel.add_task(str(t), task, answers=answers[t] if use_answers else None)
        prefix = "answer_" if use_answers else ""
        yield prefix + "joint", list(panel.envelope().values())


def adaptive(dataset, clean, rho, bias, policy):
    n = len(clean)
    # The transcripts contain no prices. Quotes do not affect qualification.
    providers = [Provider(i, model, CFG["source"], 1)
                 for i, model in zip(AGENTS, CFG["models"], strict=True)]

    def execute(provider, task):
        key = f"{dataset}-{provider.agent_id}-{task}"
        return Artifact(key, None)

    def reviewer(identity):
        # Each adapter indexes only its own column of the unchanged transcript.
        def review(request):
            return clean[int(request.task_id)][request.producer.agent_id].get(identity)
        return review

    market = Market(providers, map(str, range(n)), contract="endorsement", rubric=dataset,
                    execute=execute, review={i: reviewer(i) for i in AGENTS}, collect=policy,
                    seed=CFG["seed"], rho=rho, bias=bias,
                    looks=sorted({max(1, n * p // 100) for p in CFG["look_percent"]}), **CONTRACT)
    market.run()
    return [(p["lower"], p["upper"], p["status"], p["at_look"])
            for p in market.publications().values()]


def predict(dataset, out):
    rows = read(dataset, ".jsonl")
    answers = ([dict(zip(AGENTS, r["answers"], strict=True)) for r in rows]
               if "answers" in rows[0] else None)
    clean = [{i: {j: GRID[v] for j, v in zip(AGENTS, scores, strict=True) if v >= 0}
              for i, scores in zip(AGENTS, row["scores"], strict=True)} for row in rows]
    for mode, bad, reports, policy in panels(clean):
        def emit(method, bias, decisions):
            record = dict(dataset=dataset, mode=mode, bad=bad, method=method, bias=bias,
                          decisions=decisions)
            print(json.dumps(record, default=str, separators=(",", ":")), file=out)

        for method, env in predictions(reports, answers):
            for bias in CFG["bias_grid"]:
                emit(method, bias, {rho: [(*decide(pair, rho, bias), len(rows)) for pair in env]
                                    for rho in CFG["rho"]})
        bias = CFG["bias_grid"][0]
        emit("adaptive", bias, {rho: adaptive(dataset, clean, rho, bias, policy) for rho in CFG["rho"]})


def verify(path):
    truth = {}
    for dataset in CFG["panels"]:
        rows = read(dataset, ".verification.jsonl")
        truth[dataset] = [Q(sum(column), len(rows)) for column in zip(*(r["passed"] for r in rows), strict=True)]
    totals = defaultdict(Counter)
    with path.open() as f:
        for row in map(json.loads, f):
            dataset, method, bias = row["dataset"], row["method"], row["bias"]
            n = CFG["panels"][dataset]["tasks"]
            stats = totals[dataset, method, bias]
            for k, (rho, decisions) in enumerate(row["decisions"].items()):
                for (lo, hi, status, at), rate in zip(decisions, truth[dataset], strict=True):
                    stats["decisions"] += 1
                    stats["issued"] += status != "pending"
                    stats["false_yes"] += status == "qualified" and rate < Q(rho)
                    stats["false_no"] += status == "excluded" and rate >= Q(rho)
                    if method == "adaptive":
                        stats["early"] += at < n
                        stats["executions"] += at
                        stats["full_executions"] += n
                    elif k == 0:
                        # A census envelope is shared across all four demands.
                        stats["intervals"] += 1
                        stats["misses"] += not Q(lo) <= rate <= Q(hi)
    for (dataset, method, bias), stats in totals.items():
        yield dict(dataset=dataset, method=method, bias=bias, **stats)


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "predictions.jsonl"
    with path.open("x") as out:
        for dataset in CFG["panels"]:
            predict(dataset, out)
    with (folder / "summary.jsonl").open("x") as out:
        for row in verify(path):
            print(json.dumps(row), file=out)
            print(row["dataset"], row["method"], row["bias"], f'{row["issued"]}/{row["decisions"]}',
                  f'false qualifications {row["false_yes"]}, false exclusions {row["false_no"]}')
