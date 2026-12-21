"""Bounded honest-score reference protocol. No latent truths enter this API.

Authentication, frozen potential outputs, and a common honest-report deadline
are caller trust boundaries. Scores are exact decimal strings or integers;
floats are rejected rather than silently rounding a threshold comparison.
"""
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from functools import lru_cache
from types import MappingProxyType
from collections.abc import Mapping

from random import Random

from .intervals import exact_count_interval

CUTOFFS = {'A': Fraction(9), 'B': Fraction(7), 'C': Fraction(5)}


def exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise ValueError('Exact integer, decimal/rational string, or Fraction required')
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError('Invalid exact number') from e


def score(value):
    value = exact(value)
    if not 0 <= value <= 10:
        raise ValueError('Score outside [0,10]')
    return value


@lru_cache(maxsize=100000)
def _endpoints(r, eta):
    return max(Fraction(0),r-eta), min(Fraction(10),r+eta)


@dataclass(frozen=True)
class ScoreRow:
    producer: str
    task_id: str
    artifact_id: str
    reports: object
    deadline_passed: bool = True


class IdentitySetBounds:
    """One fixed candidate honest set across every producer and sampled task.

    Missing or malformed scores contribute no constraint. The sampled row
    always remains in the denominator. Deadline flags document finalization;
    they never convert nonresponse into a quality label. Inputs are authenticated maps,
    so duplicates, unknown identities and self-reports are schema failures.
    """
    def __init__(self, roster, F, eta):
        self.roster = tuple(roster)
        if len(set(self.roster)) != len(self.roster) or any(not isinstance(x,str) or not x for x in self.roster):
            raise ValueError('Unique nonempty identity strings required')
        if type(F) is not int or F < 0 or len(self.roster) < 2*F+2:
            raise ValueError('Require m >= 2F+2 and integer F >= 0')
        self.F, self.eta = F, exact(eta)
        if not 0 <= self.eta <= 10:
            raise ValueError('eta must be in [0,10]')
        self.candidates = tuple(combinations(self.roster, len(self.roster)-F))
        self.rows = []
        self.intervals = {H: [] for H in self.candidates}
        self._keys, self._artifacts = set(), set()
        self._standard_counts = {H: {a: {c:[0,0] for c in CUTOFFS.values()} for a in self.roster} for H in self.candidates}
        self._count_cache = {}

    def normalize(self, row):
        if not isinstance(row, ScoreRow) or row.producer not in self.roster:
            raise ValueError('Known producer and ScoreRow required')
        if type(row.deadline_passed) is not bool or any(not isinstance(x,str) or not x for x in (row.task_id,row.artifact_id)):
            raise ValueError('Nonempty task/artifact and explicit deadline flag required')
        if not isinstance(row.reports, Mapping):
            raise ValueError('Authenticated report Mapping required; pair lists are ambiguous')
        reports = dict(row.reports)
        if any(j not in self.roster or j == row.producer for j in reports):
            raise ValueError('Unknown or self reviewer')
        clean = {}
        for j, value in reports.items():
            try: clean[j] = score(value)
            except ValueError: clean[j] = None
        return ScoreRow(row.producer,row.task_id,row.artifact_id,MappingProxyType(clean),row.deadline_passed)

    def interval(self, H, row):
        lo, hi = Fraction(0), Fraction(10)
        for j in H:
            if j == row.producer: continue
            r = row.reports.get(j)
            if r is None:
                continue
            lower,upper = _endpoints(r,self.eta)
            lo, hi = max(lo,lower), min(hi,upper)
        return (lo,hi) if lo <= hi else None

    def add_rows(self, rows):
        """Atomic addition, including fixed-set infeasibility as an explicit alarm."""
        rows = [self.normalize(r) for r in rows]
        keys = [(r.producer,r.task_id) for r in rows]
        arts = [r.artifact_id for r in rows]
        if len(set(keys)) != len(keys) or self._keys.intersection(keys) or len(set(arts)) != len(arts) or self._artifacts.intersection(arts):
            raise ValueError('Duplicate sampled task or artifact')
        updated = {}
        updated_counts = {}
        for H, old in self.intervals.items():
            new = [self.interval(H,r) for r in rows]
            if all(i is not None for i in new):
                updated[H] = old + new
                counts=self._standard_counts[H]
                for row,(lo,hi) in zip(rows,new):
                    for c,pair in counts[row.producer].items():
                        pair[0] += lo>=c
                        pair[1] += hi>=c
                updated_counts[H]=counts
        self.rows.extend(rows)
        self._keys.update(keys); self._artifacts.update(arts)
        self.intervals = updated
        self._standard_counts=updated_counts
        self._count_cache.clear()

    @property
    def model_inconsistent(self): return not self.intervals

    def count_bounds(self, producer, cutoff):
        if producer not in self.roster: raise ValueError('Unknown producer')
        cutoff = score(cutoff)
        if self.model_inconsistent: return None
        if cutoff in CUTOFFS.values():
            return min(v[producer][cutoff][0] for v in self._standard_counts.values()),max(v[producer][cutoff][1] for v in self._standard_counts.values())
        key=(producer,cutoff)
        if key in self._count_cache: return self._count_cache[key]
        ix = [i for i,r in enumerate(self.rows) if r.producer == producer]
        result = (min(sum(v[i][0] >= cutoff for i in ix) for v in self.intervals.values()),
                max(sum(v[i][1] >= cutoff for i in ix) for v in self.intervals.values()))
        self._count_cache[key]=result
        return result


class BoundedScoreMarket:
    """Synchronous tolerance grading under one fixed honest reviewer set.

    The letter is an extension of the continuous contract. A strict buyer
    demand uses DemandMarket, which applies the requested floor directly.
    """
    def __init__(self, *, candidates, task_ids, task_category, F, looks, seed=0,
                 eta="0.5", epsilon="0.1", rho="0.5", delta="0.05", rubric="nested-abcd-v1"):
        self.candidates = tuple(dict(item) for item in candidates)
        if any(set(item) != {"agent_id", "quote"} for item in self.candidates):
            raise ValueError("Each registration requires an agent_id and quote")
        if any(exact(str(item["quote"])) <= 0 for item in self.candidates):
            raise ValueError("Positive posted quotes required")
        self.roster = tuple(item["agent_id"] for item in self.candidates)
        self.bounds = IdentitySetBounds(self.roster, F, eta)
        self.F = F
        self.tasks = tuple(task_ids)
        self.N = len(self.tasks)
        if not self.N or len(set(self.tasks)) != self.N or any(
                not isinstance(t, str) or not t for t in self.tasks):
            raise ValueError("Distinct nonempty task IDs required")
        if any(not isinstance(s, str) or not s for s in (task_category, rubric)):
            raise ValueError("Fixed category and rubric required")
        self.task_category, self.rubric = task_category, rubric
        self.rho, self.delta, self.epsilon = exact(str(rho)), exact(str(delta)), exact(epsilon)
        if not (0 < self.rho <= 1 and 0 < self.delta < 1 and 0 < self.epsilon < Fraction(1, 2)):
            raise ValueError("Invalid frequency, risk or grade tolerance")
        self.looks = tuple(looks)
        if (not self.looks or tuple(sorted(set(self.looks))) != self.looks
                or any(type(n) is not int or not 1 <= n <= self.N for n in self.looks)):
            raise ValueError("Increasing registered looks within the task pool required")
        self.alpha = self.delta / (2 * len(self.roster) * len(CUTOFFS) * len(self.looks))
        self._orders = {}
        for i, agent in enumerate(self.roster):
            order = list(self.tasks)
            Random(seed + 1000003 * i).shuffle(order)
            self._orders[agent] = order
        self.round = 0
        self.summaries = {a: {level: dict(lower=0, upper=1, status="unresolved", at_look=None)
                              for level in CUTOFFS} for a in self.roster}

    @property
    def model_inconsistent(self):
        return self.bounds.model_inconsistent

    def next_round(self):
        if self.stopped:
            return None
        return {a: self._orders[a][self.round] for a in self.roster}

    @property
    def stopped(self):
        if self.model_inconsistent: return True
        return self.round >= self.looks[-1] or (self.round in self.looks and all(self.certified_grade(a) is not None for a in self.roster))

    def record_round(self, outputs):
        tasks=self.next_round()
        if tasks is None or set(outputs) != set(self.roster):
            raise ValueError('Live complete round required')
        rows=[]
        for a in self.roster:
            o=outputs[a]
            if set(o) != {'task_id','artifact_id','reports','deadline_passed'} or o['task_id'] != tasks[a] or o['deadline_passed'] is not True:
                raise ValueError('Context-bound finalized report rows required')
            rows.append(ScoreRow(a,o['task_id'],o['artifact_id'],o['reports'],True))
        self.bounds.add_rows(rows)
        self.round+=1
        if self.model_inconsistent:
            self.summaries={a:{l:{'lower':Fraction(0),'upper':Fraction(1),'status':'model_inconsistent','at_look':None} for l in CUTOFFS} for a in self.roster}
            return
        if self.round not in self.looks: return
        for a in self.roster:
            for l,c in CUTOFFS.items():
                low,high=self.sample_count_bounds(a,c)
                L=exact_count_interval(self.N,self.round,low,self.alpha)[0]
                U=exact_count_interval(self.N,self.round,high,self.alpha)[1]
                lo,hi=Fraction(L,self.N),Fraction(U,self.N)
                self.summaries[a][l]={'lower':lo,'upper':hi,'status':'certified' if lo>=self.rho else 'excluded' if hi<self.rho else 'unresolved','certain':low,'possible':high,'n':self.round,'at_look':self.round}

    def sample_count_bounds(self, a, c):
        return self.bounds.count_bounds(a, c)

    def certified_grade(self, a):
        """Highest admissible tolerant letter; not strict market qualification."""
        levels=self.summaries[a]
        if levels['A'].get('at_look') is None: return None
        low,high=self.rho-self.epsilon,self.rho+self.epsilon
        if levels['A']['lower']>=low: return 'A'
        if levels['B']['lower']>=low and levels['A']['upper']<high: return 'B'
        if levels['C']['lower']>=low and levels['B']['upper']<high: return 'C'
        if levels['C']['upper']<high: return 'D'
        return None

    def tolerance_candidate_list(self):
        return [{**c,'tolerance_qualified_levels':[l for l,s in self.summaries[c['agent_id']].items() if s.get('at_look') is not None and s['lower']>=self.rho-self.epsilon], 'proportion_floor':self.rho-self.epsilon} for c in self.candidates if any(s.get('at_look') is not None and s['lower']>=self.rho-self.epsilon for s in self.summaries[c['agent_id']].values())]

    def publications(self):
        result = {}
        for a in self.roster:
            grade = self.certified_grade(a)
            if self.model_inconsistent:
                status = "model_inconsistent"
            elif grade:
                status = "certified"
            else:
                status = "budget_ambiguity" if self.round >= self.looks[-1] else "pending"
            result[a] = dict(certified_grade=grade, status=status, rho=self.rho,
                             epsilon=self.epsilon, cumulative_bounds=deepcopy(self.summaries[a]),
                             certificate_contract="epsilon_tolerant_cumulative_grade")
        return result

    @property
    def costs(self):
        m=len(self.roster)
        return {'rounds':self.round,'probe_executions':m*self.round,'review_requests':m*(m-1)*self.round}
