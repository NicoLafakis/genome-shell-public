"""Immutable synthetic evidence/freshness policy. No factual-truth authority."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math

from .contracts import Invalid, Stale, bounded_text
from ._json_serialization import _encode_strict
from ._review_bindings import freeze, class_resolution, global_reads, global_values, seal_readers, seal_definition

WINDOWS = {'stable': 2592000, 'changing': 86400, 'volatile': 900}
DEFAULT = object()
DIMENSIONS = {'grounding': ('unassessed', 'source-supported'),
              'checklist': ('unassessed', 'complete'),
              'owner_acceptance': ('unrecorded', 'accepted')}


def canonical(value):
    return _encode_strict(value)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def timestamp(value, name, *, now=None):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise Invalid(f'{name} must be finite nonnegative UTC Unix seconds')
    if now is not None and value > now:
        raise Invalid(f'{name} cannot be in the future')
    return float(value)


@dataclass(frozen=True)
class Assertions:
    grounding: str = 'unassessed'
    checklist: str = 'unassessed'
    owner_acceptance: str = 'unrecorded'

    @classmethod
    def parse(cls, value):
        if value is None:
            value = {}
        if not isinstance(value, dict) or set(value) - set(DIMENSIONS):
            raise Invalid('Unknown caller evidence fields; callers cannot mint check receipts')
        result = cls(**value)
        for key, options in DIMENSIONS.items():
            if getattr(result, key) not in options:
                raise Invalid(f'Unknown {key} value')
        return result


@dataclass(frozen=True)
class Freshness:
    semantics: str
    volatility: str
    observed_at: float
    deadline: float | None

    @classmethod
    def create(cls, *, semantics, volatility, observed_at, parents, now):
        semantics = semantics if semantics is not None else (parents[0].semantics if parents else 'current')
        if semantics not in ('current', 'historical') or volatility not in WINDOWS:
            raise Invalid('Unknown freshness semantics or volatility policy')
        if parents and any(p.semantics != semantics for p in parents):
            raise Invalid('Derivation cannot convert current/historical semantics')
        if observed_at is DEFAULT:
            observed_at = min(p.observed_at for p in parents) if parents else now
        observed_at = timestamp(observed_at, 'observed_at', now=now)
        if parents and observed_at != min(p.observed_at for p in parents):
            raise Invalid('Derivation must preserve supporting observation time')
        deadline = observed_at + WINDOWS[volatility] if semantics == 'current' else None
        if parents and deadline is not None:
            deadline = min(deadline, *(p.deadline for p in parents))
        return cls(semantics, volatility, observed_at, deadline)

    @classmethod
    def parse(cls, data, now):
        if not isinstance(data, dict) or set(data) != {'semantics','volatility','observed_at','deadline'}:
            raise Invalid('Malformed freshness metadata')
        if data['semantics'] not in ('current','historical') or data['volatility'] not in WINDOWS:
            raise Invalid('Unknown persisted freshness policy')
        observed = timestamp(data['observed_at'], 'observed_at', now=now)
        deadline = data['deadline']
        if data['semantics'] == 'historical':
            if deadline is not None:
                raise Invalid('Historical assertions have no present-validity deadline')
        else:
            deadline = timestamp(deadline, 'deadline')
            if not observed < deadline <= observed + WINDOWS[data['volatility']]:
                raise Invalid('Invalid policy freshness window')
        return cls(data['semantics'], data['volatility'], observed, deadline)

    def require_current_use(self, now):
        if now < self.observed_at or self.deadline is not None and now >= self.deadline:
            raise Stale('Current observation unavailable at freshness boundary')


def new_evidence(assertions=None, *, source=None, revision=None, content=None):
    return {'assertions': asdict(Assertions.parse(assertions)), 'checks': [],
            'binding': {'source': source, 'revision': revision, 'digest': digest(content)}}


def check_receipt(*, criterion, content, refs, source=None, revision=None, items=()):
    data = {'criterion': criterion, 'digest': digest(content),
            'refs': json.loads(canonical(refs)), 'source': source, 'revision': revision,
            'items': list(items), 'independent_correctness': 'not-established'}
    return {'id': digest(data), **data}


def validate_evidence(data, *, content, refs, source, revision):
    if not isinstance(data, dict) or set(data) != {'assertions','checks','binding'}:
        raise Invalid('Malformed persisted evidence')
    Assertions.parse(data['assertions'])
    if data['binding'] != {'source':source, 'revision':revision, 'digest':digest(content)}:
        raise Invalid('Source assertions are bound to a different content revision')
    checks = data['checks']
    if not isinstance(checks, list) or len(checks) > 1:
        raise Invalid('At most one current scoped literal check')
    for check in checks:
        if not isinstance(check, dict) or set(check) != {
                'id','criterion','digest','refs','source','revision','items','independent_correctness'}:
            raise Invalid('Malformed scoped check receipt')
        items = check['items']
        if not isinstance(items, list) or len(items) > 16:
            raise Invalid('Malformed checked items')
        for item in items:
            bounded_text(item, 'checked literal item', 256)
        expected = check_receipt(criterion='literal-extraction', content=content, refs=refs,
                                 source=source, revision=revision, items=items)
        if check != expected or any(item not in content for item in items):
            raise Invalid('Forged/stale literal check receipt')
    return data


def literal_receipt(value, expected_value, items, refs, source, revision):
    bounded_text(expected_value, 'expected literal')
    if not isinstance(items, (tuple,list)) or len(items) > 16:
        raise Invalid('At most 16 declared literal items')
    for item in items:
        bounded_text(item, 'literal checklist item', 256)
    if value != expected_value or any(item not in value for item in items):
        raise Invalid('Bounded literal-extraction check failed')
    return check_receipt(criterion='literal-extraction', content=value, refs=refs,
                         source=source, revision=revision, items=items)


def _items():
    return (WINDOWS, DIMENSIONS, Assertions, Assertions.__init__, Assertions.parse,
                    Freshness, Freshness.__init__, Freshness.parse, Freshness.require_current_use,
                    timestamp, canonical, digest, new_evidence, validate_evidence,
                    check_receipt, literal_receipt, bounded_text, _encode_strict,
                    json, hashlib, hashlib.sha256, math, math.isfinite)


_GLOBAL_READS = seal_readers(_items)


def definition():
    if _GLOBAL_READS is None:
        return None
    return freeze(_items()), class_resolution(Assertions), class_resolution(Freshness), global_values(_GLOBAL_READS)


_DEFINITION = seal_definition(definition)
