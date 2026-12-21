"""Market coordination for registered services and participant peer review."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from .bounded_score import DemandMarket, EndorsementMarket, ScoreRow, exact


@dataclass(frozen=True)
class Provider:
    """Immutable references to a service and its execution configuration."""
    agent_id: str
    interface: str
    config_id: str
    quote: str | int | Fraction

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in
                   (self.agent_id, self.interface, self.config_id)):
            raise ValueError("Provider identity, interface and configuration are required")
        price = exact(self.quote)
        if price <= 0:
            raise ValueError("A positive posted quote is required")
        object.__setattr__(self, "quote", price)


@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    content: object

    def __post_init__(self):
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("An output identifier is required")


@dataclass(frozen=True)
class ReviewRequest:
    """One non-self review bound to a registered identity and a single output."""
    reviewer: Provider
    producer: Provider
    task_id: str
    artifact: Artifact
    round: int
    rubric: str


def _bind(adapter, roster, name):
    if callable(adapter):
        return adapter
    if not isinstance(adapter, Mapping):
        raise TypeError(f"{name} must be callable or a mapping of provider IDs to callables")
    handlers = dict(adapter)
    if handlers.keys() != roster.keys() or not all(map(callable, handlers.values())):
        raise ValueError(f"{name} requires one handler for each registered identity")
    return MappingProxyType(handlers)


def _engine(registration):
    engines = {"continuous": DemandMarket, "endorsement": EndorsementMarket}
    contract = registration["contract"]
    if contract not in engines:
        raise ValueError("Unknown evidence contract")
    providers = registration["providers"]
    quotes = {p.agent_id: p.quote for p in providers}
    if len(quotes) != len(providers):
        raise ValueError("Duplicate provider identity")
    return engines[contract](quotes, registration["tasks"], **registration["parameters"])


class Market:
    """Coordinate immutable registrations, non-self assessment and buyer selection.

    The caller authenticates identities, resolves configuration references and
    enforces deadlines. An optional registry callback persists the transcript.
    Individual reviewers receive only their own request. A custom collector, if
    supplied, is part of the trusted coordinator and can see the entire row.
    """
    def __init__(self, providers, task_ids, *, contract, rubric, execute, review,
                 commit=None, collect=None, **parameters):
        providers = tuple(providers)
        if not all(isinstance(p, Provider) for p in providers):
            raise TypeError("Every service requires a Provider registration")
        if not isinstance(rubric, str) or not rubric.strip():
            raise ValueError("A fixed rubric is required")
        if any(h is not None and not callable(h) for h in (commit, collect)):
            raise TypeError("Registry and collection adapters must be callable")
        if parameters.get("seed") is None:
            raise ValueError("A committed sampling seed is required")
        if parameters.get("looks") is not None:
            parameters["looks"] = tuple(parameters["looks"])
        registration = dict(event="registration", providers=providers, tasks=tuple(task_ids),
                            contract=contract, rubric=rubric, parameters=deepcopy(parameters))
        self._engine = _engine(registration)
        self._roster = MappingProxyType({p.agent_id: p for p in providers})
        self._rubric = rubric
        self._execute = _bind(execute, self._roster, "execute")
        self._review = _bind(review, self._roster, "review")
        self._commit, self._collect = commit, collect
        self._uncommitted = False
        if commit is not None:
            commit(deepcopy(registration))

    @property
    def providers(self):
        return self._roster

    @property
    def stopped(self):
        return self._engine.stopped

    def _invoke(self, provider, task):
        if callable(self._execute):
            output = self._execute(provider, task)
        else:
            output = self._execute[provider.agent_id](task)
        if not isinstance(output, Artifact):
            raise TypeError("A provider must return an Artifact")
        return output

    def _row(self, agent, task):
        producer = self.providers[agent]
        output = self._invoke(producer, task)
        # Each reviewer gets an isolated payload, even for mutable local artifacts.
        requests = {j: ReviewRequest(p, producer, task, deepcopy(output),
                                     self._engine.round + 1, self._rubric)
                    for j, p in self.providers.items() if j != agent}
        received = {}

        def ask(identity):
            request = requests[identity]
            if identity not in received:
                try:
                    if callable(self._review):
                        value = self._review(request.reviewer, producer, task,
                                             request.artifact, self._rubric)
                    else:
                        value = self._review[identity](request)
                except TimeoutError:
                    value = None
                received[identity] = value
            return received[identity]

        if self._collect is None:
            reports = {j: ask(j) for j in requests}
        else:
            reports = self._collect(MappingProxyType(requests), ask)
            if not isinstance(reports, Mapping) or not set(reports) <= requests.keys():
                raise ValueError("Only registered non-self reviewers may submit reports")
        return ScoreRow(agent, task, output.artifact_id,
                        {j: value for j, value in reports.items() if value is not None})

    def step(self):
        """Finalize one scheduled round and publish any newly decided offers."""
        self._check_registry()
        if self.stopped:
            raise ValueError("Market already stopped")
        rows = [self._row(agent, task) for agent, task in self._engine.next_round().items()]
        self._engine.record_round(rows)
        if self._commit is not None:
            self._uncommitted = True
            self._commit(dict(event="round", round=self._engine.round,
                              rows=deepcopy(rows), publications=self._engine.publications()))
            self._uncommitted = False
        return self.candidates()

    def run(self):
        """Request all non-self reviews, including from retired producers."""
        self._check_registry()
        while not self.stopped:
            self.step()
        return self.candidates()

    def _check_registry(self):
        if self._uncommitted:
            raise RuntimeError("Registry write failed. No offers can be released.")

    def publications(self):
        self._check_registry()
        return self._engine.publications()

    def candidates(self):
        self._check_registry()
        return self._engine.candidates()

    @property
    def costs(self):
        return self._engine.costs

    def execute_selected(self, agent_id, task):
        """Invoke only a buyer-selected service with a current qualification."""
        if not any(c["agent_id"] == agent_id for c in self.candidates()):
            raise ValueError("Selection requires a qualified provider")
        return self._invoke(self.providers[agent_id], task)


def verify_transcript(events):
    """Recompute a completed market from authenticated, ordered registry events.

    Registration and round events are the Python values supplied to commit.
    Authenticity and finality of the registry itself are external assumptions.
    """
    events = iter(events)
    first = next(events, None)
    if not isinstance(first, Mapping) or first.get("event") != "registration":
        raise ValueError("Missing market registration")
    engine = _engine(first)
    for event in events:
        if (engine.stopped or event.get("event") != "round"
                or event.get("round") != engine.round + 1):
            raise ValueError("Unexpected round or event order")
        engine.record_round(event["rows"])
        if event["publications"] != engine.publications():
            raise ValueError(f"Publication mismatch at round {engine.round}")
    if not engine.stopped:
        raise ValueError("Incomplete market transcript")
    return engine.candidates()
