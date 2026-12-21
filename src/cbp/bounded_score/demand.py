"""Demand-specific certification with a per-producer budget of exceptional tasks.

Each producer's task order must be a uniform permutation of its frozen pool.
Stopping affects production only, never reviewer membership. The buyer selects
from all qualified quotes. No ranking or payment is performed here.
"""
from fractions import Fraction
from random import Random
from math import comb

from .exact_width import ExactWidthBounds, ExactWidthRefusal

from .robust_solver import AutoBounds, RobustBounds, ReducedBounds
from .protocol import CUTOFFS, IdentitySetBounds, exact
from .intervals import exact_count_interval


class DemandMarket:
    def __init__(self, quotes, task_ids, *, level, rho, F, eta, looks, seed,
                 B=0, delta='0.05', adaptive=True, backend='auto',
                 max_hypotheses=5000, max_states=2_000_000, shared_until=0, solver_seconds=15):
        self.quotes = {a: exact(v) for a, v in quotes.items()}
        self.roster = tuple(self.quotes)
        if backend not in ('auto','enumerate','width','milp','capacity') or type(max_hypotheses) is not int or max_hypotheses < 1:
            raise ValueError('Invalid backend or enumeration limit')
        if type(F) is not int or F < 0 or len(self.roster) < 2*F+2:
            raise ValueError('Invalid fault budget')
        large = comb(len(self.roster), F)>max_hypotheses
        self.width = backend in ('width','milp','capacity') or (large and backend=='auto')
        if large and not self.width:
            raise ValueError('Enumeration exceeds configured hypothesis limit')
        if backend=='width':
            if B:
                raise ValueError('Width backend requires B=0')
            self.model = ExactWidthBounds(self.roster,F,eta,max_states=max_states)
        elif self.width:
            cls = {'milp':RobustBounds,'capacity':ReducedBounds,'auto':AutoBounds}[backend]
            options = {'conservative':True} if backend=='capacity' else {}
            self.model = cls(self.roster,F,eta,B,seconds=solver_seconds,max_states=max_states,**options)
        else:
            self.model = IdentitySetBounds(self.roster,F,eta)
        self.refused = False
        self.order = list(task_ids)
        self.N = len(self.order)
        self.looks = tuple(looks)
        if (not self.N or len(set(self.order)) != self.N or
                any(not isinstance(t, str) or not t for t in self.order)):
            raise ValueError('Distinct nonempty task IDs required')
        if (not self.looks or any(type(n) is not int or not 1 <= n <= self.N for n in self.looks)
                or tuple(sorted(set(self.looks))) != self.looks):
            raise ValueError('Require strictly increasing registered looks')
        if type(B) is not int or not 0 <= B <= self.N or type(adaptive) is not bool:
            raise ValueError('Invalid task budget or stopping policy')
        if type(shared_until) is not int or (shared_until != 0 and shared_until not in self.looks):
            raise ValueError('Shared prefix must end at a registered look')
        self.shared_until = shared_until
        self.rho, delta = exact(rho), exact(delta)
        if (level not in CUTOFFS or not 0 < self.rho <= 1 or not 0 < delta < 1
                or any(p <= 0 for p in self.quotes.values())):
            raise ValueError('Invalid demand, confidence or quote')
        Random(seed).shuffle(self.order)
        self.level, self.B, self.adaptive = level, B, adaptive
        # Allocate both tails across the roster, grade thresholds and looks.
        self.alpha = delta / (2 * len(CUTOFFS) * len(self.roster) * len(self.looks))
        self.round = self.executions = 0
        self.decisions = {}
        self.last = {}
        self.artifacts = set()
        # Per H and producer: conflicts, bitsets of forced hits and forced misses.
        self.states = None if self.width else {
            h: {a: [0, 0, 0] for a in self.roster} for h in self.model.candidates}

    @property
    def model_inconsistent(self):
        return (self.round > 0 and self.model.model_inconsistent) if self.width else not self.states

    @property
    def stopped(self):
        return self.refused or self.model_inconsistent or len(self.decisions) == len(self.roster) or self.round >= self.looks[-1]

    def next_round(self):
        if self.stopped:
            return {}
        return {a: self.order[self.round] for a in self.roster
                if not self.adaptive or self.round < self.shared_until or a not in self.decisions}

    def _bounds(self, a):
        if self.width:
            return self.model.count_bounds(a, CUTOFFS[self.level])
        states = [s[a] for s in self.states.values()]
        def forced(side):
            return max(0, min(s[side].bit_count() - (self.B-s[0]) for s in states))
        return forced(1), self.round - forced(2)

    def record_round(self, rows):
        expected = self.next_round()
        if not expected:
            raise ValueError('Market already stopped')
        rows = [self.model.normalize(row) for row in rows]
        arts = {r.artifact_id for r in rows}
        if (len(rows) != len(expected) or {r.producer:r.task_id for r in rows} != expected
                or len(arts) != len(rows) or arts & self.artifacts
                or not all(r.deadline_passed for r in rows)):
            raise ValueError('Require exactly the scheduled finalized outputs')
        self.artifacts.update(arts)
        bit, c = 1 << self.round, CUTOFFS[self.level]
        self.round += 1
        self.executions += len(rows)
        try:
            if self.width:
                self.model.add_rows(rows)
            else:
                self._accumulate(rows, bit, c)
            self._publish()
        except ExactWidthRefusal:
            self.refused = True
            self.decisions.clear()
            self.last.clear()
            raise

    def _accumulate(self, rows, bit, c):
        for h, states in list(self.states.items()):
            for row in rows:
                s = states[row.producer]
                interval = self.model.interval(h, row)
                if interval is None:
                    s[0] += 1
                    if s[0] > self.B:
                        del self.states[h]
                        break
                elif interval[0] >= c:
                    s[1] |= bit
                elif interval[1] < c:
                    s[2] |= bit

    def _publish(self):
        if self.model_inconsistent:
            self.decisions.clear()
            self.last.clear()
        elif self.round in self.looks:
            for a in self.roster:
                if a in self.decisions:
                    continue
                low, high = self._bounds(a)
                L = Fraction(exact_count_interval(self.N,self.round,low,self.alpha)[0], self.N)
                U = Fraction(exact_count_interval(self.N,self.round,high,self.alpha)[1], self.N)
                status = 'qualified' if L >= self.rho else 'excluded' if U < self.rho else 'pending'
                self.last[a] = dict(lower=L, upper=U, at_look=self.round, status=status)
                if status != 'pending':
                    self.decisions[a] = status

    def publications(self):
        default = ('resource_refused' if self.refused else
                   'model_inconsistent' if self.model_inconsistent else 'pending')
        return {a: dict(agent_id=a, quote=self.quotes[a], level=self.level, rho=self.rho,
                        **self.last.get(a, dict(status=default, at_look=None, lower=0, upper=1)))
                for a in self.roster}

    def candidates(self):
        return [p for p in self.publications().values() if p['status'] == 'qualified']

    @property
    def costs(self):
        return dict(rounds=self.round, probe_executions=self.executions,
                    review_requests=self.executions*(len(self.roster)-1))


def demand_profiles(quotes, task_ids, *, profiles, delta='0.05', **common):
    """Predeclare a family of (F, eta, B) contracts with equal error allocation.

    Each returned market schedules its own evidence; only compare certificates
    under contracts whose assumptions hold. Do not sum their costs as a shared run.
    """
    if not profiles or not 0 < exact(delta) < 1:
        raise ValueError('Require a nonempty family and total delta in (0,1)')
    tasks = tuple(task_ids)
    return {name: DemandMarket(quotes,tasks,F=f,eta=eta,B=b,delta=exact(delta)/len(profiles),
                               **common) for name,(f,eta,b) in profiles.items()}
