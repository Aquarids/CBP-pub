"""Demand interface for binary endorsements and optional frozen answer agreement."""
from random import Random

from .endorsement import EndorsementPanel
from .protocol import ScoreRow, exact


class EndorsementMarket:
    def __init__(self, quotes, task_ids, *, F, rho, strict, plausible, seed,
                 looks=None, delta='0.05', bias=None, adaptive=True, shared_until=0,
                 response_ids=None):
        self.quotes = {a:exact(p) for a,p in quotes.items()}
        self.order = list(task_ids)
        self.rho = exact(rho)
        self.bias = None if bias is None else exact(bias)
        if (any(p<=0 for p in self.quotes.values()) or not 0<self.rho<=1
                or (self.bias is not None and not 0<=self.bias<=1)):
            raise ValueError('Invalid quote, demand or bias')
        if (any(not isinstance(t,str) or not t for t in self.order)
                or len(set(self.order))!=len(self.order)):
            raise ValueError('Require distinct nonempty task IDs')
        self._answers = None
        if response_ids is not None:
            if set(response_ids) != set(self.order):
                raise ValueError("Require frozen response IDs for the entire task pool")
            self._answers = {t: dict(response_ids[t]) for t in self.order}
            for row in self._answers.values():
                if (set(row) != set(self.quotes) or any(
                        v is not None and (not isinstance(v, str) or not v) for v in row.values())):
                    raise ValueError("Each provider needs a response ID or None on each task")
        self.panel = EndorsementPanel(self.quotes,len(self.order),F=F,strict=strict,
                                      plausible=plausible,looks=looks,delta=delta,
                                      use_answers=self._answers is not None)
        if (type(adaptive) is not bool or type(shared_until) is not int
                or (shared_until and shared_until not in self.panel.looks)):
            raise ValueError('Invalid sampling schedule')
        Random(seed).shuffle(self.order)
        self.adaptive, self.shared_until = adaptive,shared_until
        self._decisions = {}
        self._artifacts = set()
        self._last = {}
        self.round = 0
        self.executions = 0

    @property
    def stopped(self):
        return self.round>=self.panel.looks[-1] or len(self._decisions)==len(self.quotes)

    def next_round(self):
        if self.stopped:
            return {}
        return {a:self.order[self.round] for a in self.quotes
                if not self.adaptive or self.round<self.shared_until or a not in self._decisions}

    def record_round(self, rows):
        expected = self.next_round()
        rows = list(rows)
        if (not expected or len(rows)!=len(expected) or
                any(not isinstance(r,ScoreRow) or r.deadline_passed is not True
                    or not isinstance(r.artifact_id,str) or not r.artifact_id for r in rows)
                or {r.producer:r.task_id for r in rows}!=expected):
            raise ValueError('Require the scheduled finalized outputs')
        artifacts = {r.artifact_id for r in rows}
        if len(artifacts)!=len(rows) or self._artifacts & artifacts:
            raise ValueError('Duplicate artifact')
        # Empty placeholders for retired producers never enter a published update.
        reports = {a:{} for a in self.quotes}
        reports.update({r.producer:r.reports for r in rows})
        task = self.order[self.round]
        keys = self._answers[task] if self._answers is not None else None
        self.panel.add_task(task, reports, answers=keys)
        self._artifacts.update(artifacts)
        self.executions += len(rows)
        self.round += 1
        if self.round in self.panel.looks:
            for a,record in self.panel.outcomes(self.rho,bias=self.bias).items():
                if a not in self._decisions:
                    self._last[a] = record
                    if record['status']!='pending':
                        self._decisions[a] = record['status']

    def publications(self):
        default = dict(status='pending',at_look=None,lower=0,upper=1,
                       endorsement=(0,1),bias=self.bias)
        return {a:dict(agent_id=a,quote=p,rho=self.rho,**self._last.get(a,default))
                for a,p in self.quotes.items()}

    def candidates(self):
        return [r for r in self.publications().values() if r['status']=='qualified']

    @property
    def costs(self):
        return dict(rounds=self.round,probe_executions=self.executions,
                    review_requests=self.executions*(len(self.quotes)-1))
