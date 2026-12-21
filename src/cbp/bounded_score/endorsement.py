"""Binary capability bounds using stable non-self reviewer identities.

The protocol only sees precommitted outputs and peer reports. It requires an
explicit, exogenous bound on directional pool-level bias to say anything about
objective correctness. Without one, only the endorsement envelope is returned.
"""
from fractions import Fraction

from .protocol import exact, score
from .intervals import exact_count_interval


def _trim_lower(values, h):
    return sum(sorted(values)[:h])


class EndorsementPanel:
    """One frozen pool, one binary rubric, and a common task order.

    Scores are on [0,10]. Optional keys must denote comparable single answers
    committed independently before review. The caller supplies a uniform
    permutation for prefix inference. The census alone needs no random order.
    """

    def __init__(self, roster, N, *, F, strict, plausible, looks=None,
                 delta='0.05', use_answers=False):
        self.roster = tuple(roster)
        self.m = len(self.roster)
        if (any(not isinstance(a, str) or not a for a in self.roster)
                or len(set(self.roster)) != self.m or type(F) is not int
                or F < 0 or self.m < 2*F+2):
            raise ValueError('Invalid roster or fault budget')
        self.F, self.h = F, self.m-F-1
        if type(N) is not int or N < 1:
            raise ValueError('Positive pool size required')
        self.N = N
        self.looks = (N,) if looks is None else tuple(looks)
        if (not self.looks or any(type(x) is not int or not 1<=x<=N for x in self.looks)
                or tuple(sorted(set(self.looks))) != self.looks):
            raise ValueError('Ordered registered looks required')
        self.strict, self.plausible = score(strict), score(plausible)
        if self.strict < self.plausible or not 0 < exact(delta) < 1:
            raise ValueError('Invalid cutoffs or risk')
        self.alpha = exact(delta)/(2*self.m*(self.m-1)*len(self.looks))
        self.use_answers = use_answers
        self.tasks = set()
        self.counts = {i:{j:[0,0] for j in self.roster if i!=j} for i in self.roster}

    def add_task(self, task, reports, *, answers=None):
        """Missing/invalid reports supply neither a strict vote nor a rejection."""
        if (not isinstance(task,str) or not task or task in self.tasks
                or len(self.tasks)>=self.N or set(reports)!=set(self.roster)):
            raise ValueError('Require one new whole task')
        if self.use_answers:
            if (answers is None or set(answers)!=set(self.roster)
                    or any(v is not None and (not isinstance(v,str) or not v) for v in answers.values())):
                raise ValueError('Require frozen nonempty answer keys or None')
        elif answers is not None:
            raise ValueError('Answer mode must be declared before sampling')
        votes = []
        for i,peers in self.counts.items():
            if not hasattr(reports[i],'items') or not set(reports[i])<=set(peers):
                raise ValueError('Unknown or self reviewer')
            for j,v in reports[i].items():
                try:
                    r = score(v)
                except ValueError:
                    continue
                agree = self.use_answers and answers[i] is not None and answers[i]==answers[j]
                yes = r>=self.strict or (agree and r>=self.plausible)
                no = r<self.plausible and not agree
                votes.append((i,j,int(yes),int(no)))
        for i, j, yes, no in votes:
            self.counts[i][j][0] += yes
            self.counts[i][j][1] += no
        self.tasks.add(task)

    def envelope(self):
        """Return the joint endorsement envelope at a registered look."""
        n = len(self.tasks)
        if n not in self.looks:
            raise ValueError("Unregistered observation")
        result = {}
        for i, peers in self.counts.items():
            sides = []
            for k in (0, 1):
                counts = [v[k] for v in peers.values()]
                if n != self.N:
                    counts = [exact_count_interval(self.N, n, x, self.alpha)[0] for x in counts]
                count = _trim_lower(counts, self.h)
                sides.append(Fraction(count,self.h*self.N))
            result[i] = (sides[0],1-sides[1])
        return result

    def outcomes(self, rho, *, bias=None):
        """Eligibility is conditional on the declared full-pool bias bound."""
        result = {}
        for i,env in self.envelope().items():
            lower,upper,status = decide(env,rho,bias)
            result[i] = dict(endorsement=env,lower=lower,upper=upper,status=status,
                             bias=None if bias is None else exact(bias),at_look=len(self.tasks))
        return result


def decide(envelope, rho, bias=None):
    a,b = map(exact,envelope)
    rho = exact(rho)
    bias = None if bias is None else exact(bias)
    if not 0<=a<=b<=1 or not 0<rho<=1 or (bias is not None and not 0<=bias<=1):
        raise ValueError('Invalid envelope, demand or bias bound')
    if bias is None:
        return Fraction(0),Fraction(1),'pending'
    lower = max(Fraction(0),a-bias)
    upper = min(Fraction(1),b+bias)
    status = 'qualified' if lower>=rho else 'excluded' if upper<rho else 'pending'
    return lower,upper,status
