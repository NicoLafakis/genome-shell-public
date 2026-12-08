"""Immutable, local shadow-decision bindings; none carries authority."""
from dataclasses import dataclass
import math
import time
from threading import Lock


def _probability(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


@dataclass(frozen=True)
class Source:
    id: str
    revision: int
    as_of: str
    origin: str

    def __post_init__(self):
        if not all(type(x) is str and x for x in (self.id, self.as_of, self.origin)) or type(self.revision) is not int or self.revision < 0:
            raise ValueError('invalid source')


@dataclass(frozen=True)
class Envelope:
    decision_id: str
    project_id: str
    session_id: str
    turn_id: str
    task_revision: int
    constraint_revision: int
    packet_digest: str
    policy_version: str
    policy_hash: str
    candidates: tuple
    catalog_revision: int
    sources: tuple
    model: str
    deadline: float
    mode: str
    data_scope: str
    kind: str = 'catalog'

    def __post_init__(self):
        if (type(self.candidates) is not tuple or type(self.sources) is not tuple or
            not all(type(x) is str and x for x in self.candidates) or
            not all(type(x) is Source for x in self.sources) or
            not 1 <= len(self.candidates) <= 8 or len(set(self.candidates)) != len(self.candidates) or
            self.mode != 'shadow' or self.data_scope != 'fictional-v1' or self.model != 'jev-1.14.0' or
            self.kind not in ('catalog', 'relevance')):
            raise ValueError('invalid local decision envelope')
        if not all(type(x) is str and x for x in (self.decision_id, self.project_id, self.session_id, self.turn_id, self.policy_version)):
            raise ValueError('invalid binding')
        if not all(type(x) is int and x >= 0 for x in (self.task_revision, self.constraint_revision, self.catalog_revision)):
            raise ValueError('invalid revision')
        if not all(type(x) is str and len(x) == 64 and all(c in '0123456789abcdef' for c in x) for x in (self.packet_digest, self.policy_hash)):
            raise ValueError('invalid digest')
        if type(self.deadline) not in (int, float) or not 0 < self.deadline <= 1:
            raise ValueError('invalid deadline')


@dataclass(frozen=True)
class Decision:
    status: str
    distribution: tuple = ()
    confidence: float = 0.0
    applicability: float = 0.0
    recommendation: object = None
    selected_index: object = None
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):
        if self.status not in ('uncertain', 'invalid', 'stale', 'unavailable', 'cancelled', 'budget_blocked') or self.recommendation is not None:
            raise ValueError('invalid decision')
        if type(self.distribution) is not tuple or not all(type(item) is tuple and len(item) == 2 and type(item[0]) is str and _probability(item[1]) for item in self.distribution):
            raise ValueError('invalid distribution')
        if not _probability(self.confidence) or not _probability(self.applicability):
            raise ValueError('invalid values')
        if self.selected_index is not None and (type(self.selected_index) is not int or not 0 <= self.selected_index < len(self.distribution)):
            raise ValueError('invalid selection')
        if any(type(x) is not int or not 0 <= x <= 2**63-1 for x in (self.input_tokens, self.output_tokens)):
            raise ValueError('invalid usage')


@dataclass(frozen=True)
class RelevanceDecision:
    status: str
    relevance: tuple = ()
    recommendation: object = None
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):
        if self.status not in ('uncertain', 'invalid', 'stale', 'unavailable', 'cancelled', 'budget_blocked') or self.recommendation is not None:
            raise ValueError('invalid decision')
        if type(self.relevance) is not tuple or not all(type(x) is tuple and len(x) == 2 and type(x[0]) is str and _probability(x[1]) for x in self.relevance):
            raise ValueError('invalid relevance')
        if any(type(x) is not int or not 0 <= x <= 2**63-1 for x in (self.input_tokens, self.output_tokens)):
            raise ValueError('invalid usage')


class ResultGate:
    """One-use local equality gate. Cancellation and consumption are serialized."""
    def __init__(self, envelope):
        self._envelope, self._done, self._lock = envelope, False, Lock()

    def cancel(self, signal=None):
        with self._lock:
            self._done = True
            if signal is not None:
                signal.set()

    def consume(self, current):
        with self._lock:
            if self._done or current != self._envelope:
                return False
            self._done = True
            return True

    def finish(self, current, deadline, action):
        """Serialize cancellation and evidence commit; whichever takes the lock first wins."""
        with self._lock:
            if self._done or current != self._envelope:
                return 'cancelled'
            if time.monotonic() >= deadline:
                self._done = True
                return 'unavailable'
            self._done = True
            action()
            return 'committed'
