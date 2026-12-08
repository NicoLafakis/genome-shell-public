"""RM01 packets are internal handles, never pre-admitted plaintext recall."""
from dataclasses import dataclass


class Invalid(ValueError):
    """Malformed or out-of-bounds fixture input."""


class Stale(RuntimeError):
    """Ownership, revisions or permitted lineage no longer match."""


class Busy(RuntimeError):
    """Another engine holds the operating-system ownership lock."""


class Unavailable(RuntimeError):
    """Deliberately absent capability in this synthetic prototype."""


@dataclass(frozen=True)
class InputStamp:
    task_id: str
    task_revision: int
    chain_id: str
    chain_revision: int
    cancel_generation: int
    fence: int
    sources: tuple
    owner: str
    scope: str


@dataclass(frozen=True)
class Proposal:
    task_id: str
    operation_id: str
    stamp: InputStamp
    outputs: dict
    success: bool = True


@dataclass(frozen=True)
class Artifact:
    task_id: str
    operation_id: str
    stamp: InputStamp


@dataclass(frozen=True)
class Reflection:
    event_id: str
    stamp: InputStamp
    candidates: tuple


@dataclass(frozen=True)
class Recall:
    owner: str
    scope: str
    context: tuple
    fence: int
    entries: tuple


@dataclass(frozen=True, init=False)
class QuerySpec:
    text: str
    policy: str = 'lexical-v1'

    def __init__(self, text, policy='lexical-v1', **unknown):
        if unknown:
            raise Invalid('Unknown query field')
        object.__setattr__(self, 'text', text)
        object.__setattr__(self, 'policy', policy)


@dataclass(frozen=True)
class RelevantRecall:
    owner: str
    scope: str
    context: tuple
    fence: int
    policy: str
    query_text: str
    query_digest: str
    limit: int
    entries: tuple
    format: str = 'relevant-v1'


def bounded_text(value, name='text', maximum=4096):
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise Invalid(f'{name} must contain 1..{maximum} characters')
    return value


def bounded_count(value, maximum, name):
    if type(value) is not int or not 1 <= value <= maximum:
        raise Invalid(f'{name} must be 1..{maximum}')
    return value

def _related_fields(record, values):
    if set(values) != set(record.__dataclass_fields__):
        raise Invalid('Missing or unknown related recall field')
    for name, value in values.items():
        object.__setattr__(record, name, value)


@dataclass(frozen=True, init=False)
class RelatedPath:
    seed_claim: tuple
    seed_score: int
    seed_supports: tuple
    edge_type: str
    source_endpoint: tuple
    target_endpoint: tuple
    neighbor_claim: tuple

    def __init__(self, **values):
        _related_fields(self, values)


@dataclass(frozen=True, init=False)
class RelatedRecall:
    format: str
    owner: str
    scope: str
    context: tuple
    fence: int
    policy: str
    query_text: str
    query_digest: str
    limit: int
    entries: tuple
    paths: tuple
    incomplete: bool

    def __init__(self, **values):
        _related_fields(self, values)
