"""Implicit joint count optimization with one exception indicator per conflicting row."""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb, isfinite

from .protocol import IdentitySetBounds, exact, score
from .exact_width import ExactWidthBounds, ExactWidthRefusal


class RobustBounds:
    def __init__(self, roster, F, eta, B, *, seconds=15, max_states=2_000_000):
        self.roster = tuple(roster)
        self.F, self.eta, self.B = F, exact(eta), B
        if (not all(isinstance(a,str) and a for a in self.roster)
                or len(set(self.roster))!=len(self.roster) or type(F) is not int
                or F<0 or len(self.roster)<2*F+2 or not 0<=self.eta<=10
                or type(B) is not int or B<0 or not isfinite(seconds) or seconds<=0
                or type(max_states) is not int or max_states<1):
            raise ValueError('Invalid robust solver parameters')
        self.seconds, self.limit = seconds, max_states
        self.index = {a:i for i,a in enumerate(self.roster)}
        self.keys, self.artifacts = set(), set()
        self.rows = {a:[] for a in self.roster}
        self.cache = {}
        self.infeasible = None
        self.solves = 0

    normalize = IdentitySetBounds.normalize

    def add_rows(self, rows):
        batch = [self.normalize(r) for r in rows]
        keys = {(r.producer,r.task_id) for r in batch}
        arts = {r.artifact_id for r in batch}
        if (len(keys)!=len(batch) or len(arts)!=len(batch) or self.keys & keys
                or self.artifacts & arts or not all(r.deadline_passed for r in batch)):
            raise ValueError('Expected distinct finalized rows')
        additions = []
        for r in batch:
            vals = tuple(sorted((v,self.index[j]) for j,v in r.reports.items() if v is not None))
            pairs = ()
            if vals and vals[-1][0]-vals[0][0]>2*self.eta:
                pairs = tuple((i,j) for (a,i),(b,j) in combinations(vals,2) if b-a>2*self.eta)
            additions.append((r.producer,vals,pairs))
        self.keys.update(keys)
        self.artifacts.update(arts)
        for a,vals,pairs in additions:
            self.rows[a].append((vals,pairs))
        self.cache.clear()
        self.infeasible = None

    @property
    def model_inconsistent(self):
        if self.infeasible is None:
            self.infeasible = (any(edges for rows in self.rows.values() for _,edges in rows)
                               and self._solve(None,None,False) is None)
        return self.infeasible

    def count_bounds(self, producer, cutoff):
        c = score(cutoff)
        if producer not in self.rows:
            raise ValueError('Unknown producer')
        if self.model_inconsistent:
            return None
        n = len(self.rows[producer])
        if c==0:
            return n,n
        if n<=self.B:
            return 0,n
        if (producer,c) not in self.cache:
            lo,miss = [self._solve(producer,c,side) for side in (False,True)]
            if lo is None or miss is None:
                raise ExactWidthRefusal('Feasibility changed between solves',None)
            self.cache[producer,c] = (max(0,lo-self.B), n-max(0,miss-self.B))
        return self.cache[producer,c]

    def _solve(self, target, cutoff, miss):
        # x_j is 1 for excluded reviewer identities. A row contributes one unit
        # if it conflicts OR forces the relevant threshold side. Subtract B once.
        m = len(self.roster)
        costs = [0]*m
        ii,jj,vv,lb,ub = [],[],[],[],[]
        def variable(cost=0):
            costs.append(cost)
            return len(costs)-1
        def constraint(terms, low, high=float('inf')):
            for col,value in terms:
                ii.append(len(lb)); jj.append(col); vv.append(value)
            lb.append(low); ub.append(high)
            if len(vv)>self.limit:
                raise ExactWidthRefusal('Robust constraint matrix exceeds nonzero limit',None)
        constraint(enumerate([1]*m),self.F,self.F)
        objectives = Counter()
        conflicts = {}
        constant = 0
        for provider,rows in self.rows.items():
            budget = Counter()
            for vals,edges in rows:
                y = None
                if edges:
                    if edges not in conflicts:
                        y = variable() if self.B else None
                        conflicts[edges] = y
                        for u,v in edges:
                            constraint([(u,1),(v,1)]+([] if y is None else [(y,1)]),1)
                    y = conflicts[edges]
                    if y is not None:
                        budget[y] += 1
                if provider!=target:
                    continue
                scope = tuple(sorted(i for r,i in vals if
                              (r+self.eta<cutoff if miss else r-self.eta>=cutoff)))
                if len(scope)>self.F:
                    constant += 1
                elif scope or y is not None:
                    objectives[scope,y] += 1
            if budget:
                constraint(budget.items(),0,self.B)
        if not conflicts and not objectives:
            return constant
        by_size = defaultdict(dict)
        for (scope,y),weight in objectives.items():
            z = variable(weight)
            for j in scope:
                constraint([(z,1),(j,1)],1)
            if y is not None:
                constraint([(z,1),(y,-1)],0)
            if scope:
                by_size[len(scope)].setdefault(scope,z)
        # At most C(F,k) distinct k-subsets can be entirely excluded.
        for k,columns in by_size.items():
            required = len(columns)-comb(self.F,k)
            if required>0:
                constraint(((z,1) for z in columns.values()),required)
        try:
            import numpy as np
            from scipy.optimize import milp, Bounds, LinearConstraint
            from scipy.sparse import coo_matrix
        except ImportError as exc:
            raise ExactWidthRefusal('Install the solver extra for implicit optimization',None) from exc
        matrix = coo_matrix((vv,(ii,jj)),shape=(len(lb),len(costs))).tocsc()
        self.solves += 1
        res = milp(costs,integrality=[1]*m+[0]*(len(costs)-m),bounds=Bounds(0,1),
                   constraints=LinearConstraint(matrix,lb,ub),
                   options={'time_limit':self.seconds,'mip_rel_gap':0.0})
        if res.status==2:
            return None
        if res.status!=0 or res.x is None:
            raise ExactWidthRefusal(f'No proven MILP optimum: {res.message}',None)
        x = np.rint(res.x[:m]).astype(int)
        if x.sum()!=self.F or np.max(abs(res.x[:m]-x))>1e-6 or not np.isin(x,[0,1]).all():
            raise ExactWidthRefusal('Invalid identity witness',None)
        bad = {pairs:any(not x[i] and not x[j] for i,j in pairs) for pairs in conflicts}
        if any(sum(bad.get(edges,False) for _,edges in rows)>self.B for rows in self.rows.values()):
            raise ExactWidthRefusal('Witness exceeds task budget',None)
        forced = 0
        if target is not None:
            for vals,edges in self.rows[target]:
                forced += bad.get(edges,False) or any(not x[i] and
                    (r+self.eta<cutoff if miss else r-self.eta>=cutoff) for r,i in vals)
        dual = getattr(res,'mip_dual_bound',None)
        if (abs(forced-constant-res.fun)>1e-5 or dual is None or not isfinite(dual)
                or dual<=forced-constant-1+1e-5):
            raise ExactWidthRefusal('Uncertified integer endpoint',None)
        return forced


class AutoBounds:
    """Prefer low-width elimination when B=0. Reuse the transcript on refusal."""
    def __init__(self, roster, F, eta, B, *, seconds, max_states):
        self.params = (roster,F,eta,B)
        self.options = dict(seconds=seconds,max_states=max_states)
        self.engine = (ReducedBounds(*self.params,**self.options) if B else
                       ExactWidthBounds(roster,F,eta,max_states=max_states))

    def normalize(self, row):
        return self.engine.normalize(row)

    def add_rows(self, rows):
        self.engine.add_rows(rows)

    def _query(self, fn):
        try:
            return fn(self.engine)
        except ExactWidthRefusal:
            if not isinstance(self.engine,ExactWidthBounds):
                raise
            alternative = ReducedBounds(*self.params,**self.options)
            alternative.add_rows(self.engine.rows)
            self.engine = alternative
            return fn(self.engine)

    @property
    def model_inconsistent(self):
        return self._query(lambda e:e.model_inconsistent)

    def count_bounds(self, producer, cutoff):
        return self._query(lambda e:e.count_bounds(producer,cutoff))


class CapacityBounds(RobustBounds):
    """Conservative counts without optimizing either endpoint. Feasibility remains exact."""
    def _guaranteed(self, rows, cutoff, miss):
        total = 0
        scopes = defaultdict(Counter)
        for vals,_ in rows:
            witnesses = tuple(sorted(i for r,i in vals if
                              (r+self.eta<cutoff if miss else r-self.eta>=cutoff)))
            if witnesses:
                total += 1
                if len(witnesses)<=self.F:
                    scopes[len(witnesses)][witnesses] += 1
        possible_loss = 0
        for k,weights in scopes.items():
            # F excluded identities can erase only C(F,k) distinct supports.
            capacity = sum(sorted(weights.values(),reverse=True)[:comb(self.F,k)])
            degree = Counter()
            for support,w in weights.items():
                for j in support:
                    degree[j] += w
            incidence = sum(sorted(degree.values(),reverse=True)[:self.F])//k
            possible_loss += min(capacity,incidence)
        return max(0,total-possible_loss-self.B)

    def count_bounds(self, producer, cutoff):
        c = score(cutoff)
        if producer not in self.rows:
            raise ValueError('Unknown producer')
        if self.model_inconsistent:
            return None
        rows = self.rows[producer]
        if c==0:
            return len(rows),len(rows)
        return self._guaranteed(rows,c,False),len(rows)-self._guaranteed(rows,c,True)


class ReducedBounds(RobustBounds):
    def __init__(self,*args,conservative=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.conservative = conservative
        self.reduced = None
        self.forced = set()

    def add_rows(self,rows):
        super().add_rows(rows)
        self.reduced = None
        self.forced.clear()

    def _reduce(self):
        if self.reduced is not None or len(self.forced)>self.F:
            return
        # A pair conflicting on > B tasks of the SAME provider cannot both be honest.
        adj = defaultdict(set)
        for rows in self.rows.values():
            counts = Counter(tuple(sorted(edge)) for _,edges in rows for edge in edges)
            for (i,j),count in counts.items():
                if count>self.B:
                    adj[i].add(j)
                    adj[j].add(i)
        while True:
            must = {i for i,neighbors in adj.items() if i not in self.forced
                    and len(neighbors-self.forced)>self.F-len(self.forced)}
            if not must:
                break
            self.forced.update(must)
            if len(self.forced)>self.F:
                return
        cls = CapacityBounds if self.conservative else RobustBounds
        # Remove only votes. Producers whose reviewer identity was removed still
        # constrain the remaining H. Empty reviewer columns can be retained:
        # spending spare exclusions on real columns cannot worsen either endpoint.
        self.reduced = cls(self.roster,self.F-len(self.forced),self.eta,self.B,
                           seconds=self.seconds,max_states=self.limit)
        if not self.forced:
            self.reduced.rows = self.rows
            return
        for a,rows in self.rows.items():
            for vals,pairs in rows:
                self.reduced.rows[a].append((tuple((v,i) for v,i in vals if i not in self.forced),
                                            tuple((i,j) for i,j in pairs if i not in self.forced
                                                  and j not in self.forced)))

    @property
    def model_inconsistent(self):
        self._reduce()
        return self.reduced is None or self.reduced.model_inconsistent

    def count_bounds(self,producer,cutoff):
        if self.model_inconsistent:
            return None
        return self.reduced.count_bounds(producer,cutoff)
