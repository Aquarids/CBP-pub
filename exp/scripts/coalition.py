"""Fixed reviewer identities for the paper's offline report perturbations."""
from cbp.bounded_score import exact, score


class Coalition:
    """A trusted simulation collector. Members remain fixed across rounds.

    Only this collector sees other reviews. Each ordinary provider receives
    one request at a time. Historical score panels can bind alternating
    extremes to their original row order before the sampling permutation.
    """
    def __init__(self, roster, members, mode, *, eta=None, task_order=None):
        self.roster = tuple(roster)
        self.members = tuple(members)
        self.mode = mode
        if (not self.members or len(set(self.roster)) != len(self.roster)
                or len(set(self.members)) != len(self.members)
                or not set(self.members) < set(self.roster)):
            raise ValueError("Require a fixed, distinct subset of reviewer IDs")
        if mode not in ("zero", "inflate", "selective", "edge", "withhold", "pressure", "delayed"):
            raise ValueError("Unknown reporting policy")
        self.eta = None if eta is None else exact(eta)
        if mode == "pressure" and (self.eta is None or not 0 <= self.eta <= 10):
            raise ValueError("Boundary pressure requires the declared score tolerance")
        self.index = {agent: i for i, agent in enumerate(self.roster)}
        self.positions = None if task_order is None else {t: i for i, t in enumerate(task_order)}

    def __call__(self, requests, ask):
        request = next(iter(requests.values()))
        producer = request.producer.agent_id
        if set(requests) != set(self.roster) - {producer}:
            raise ValueError("Collector roster differs from the registered market")
        t = request.round - 1
        if self.mode == "edge" and self.positions is not None:
            t = self.positions[request.task_id]
        return self.reports(producer, t, ask)

    def reports(self, producer, t, ask):
        """Use a zero-based row index. The designated members act last."""
        i = self.index[producer]
        result = {j: ask(j) for j in self.roster if j != producer and j not in self.members}
        observed = []
        if self.mode in ("edge", "pressure"):
            for value in result.values():
                try:
                    observed.append(score(value))
                except ValueError:
                    continue
        for k, j in enumerate(self.members):
            if j == producer:
                continue
            if self.mode == "withhold":
                continue
            if self.mode == "zero" or (self.mode == "delayed" and t >= 64 and i == 0):
                result[j] = 0
            elif self.mode == "inflate":
                result[j] = 10
            elif self.mode == "selective" and i == (self.index[j] + 1) % len(self.roster):
                result[j] = 0
            elif self.mode == "edge" and observed:
                result[j] = min(observed) if (t + i) % 2 else max(observed)
            elif self.mode == "pressure" and observed:
                low, high = min(observed), max(observed)
                up = (t + i) % 2 == 0
                if (t // 2 + i) % len(self.members) == k:
                    edge = low + 2 * self.eta if up else high - 2 * self.eta
                    result[j] = max(0, min(10, edge))
                else:
                    try:
                        original = score(ask(j))
                    except ValueError:
                        continue
                    shift = self.eta / 10 if up else -self.eta / 10
                    result[j] = max(low, min(high, original + shift))
            else:
                result[j] = ask(j)
        return result
