"""Bounded, synthetic, in-memory trace evidence; not a runtime or executor.

Input events are caller-supplied claims, not proof of execution, authorization,
correctness, or complete observation. No events are loaded or persisted here.
Fragments are reduced to a byte count and digest; IDs/tool names and digests can
still disclose information, so use fictional inputs only. No effect record is
not evidence that no effect occurred. No retention/forgetting facility exists.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math

MAX_EVENTS = 256
MAX_LABEL = 128
MAX_FRAGMENT_BYTES = 4096
MAX_ARGUMENT_DEPTH = 64


@dataclass(frozen=True)
class AttemptEvidence:
    call_id: str
    tool: str | None
    fragment_size: int
    fragment_sha256: str
    complete: bool


@dataclass(frozen=True)
class ToolResultEvidence:
    call_id: str
    outcome: str


@dataclass(frozen=True)
class EffectEvidence:
    effect_id: str
    call_id: str
    observation: str


@dataclass(frozen=True)
class TraceAssessment:
    valid: bool
    complete: bool
    successful: bool
    terminal: str | None
    attempts: tuple
    tool_results: tuple
    effects: tuple
    errors: tuple


def _label(value):
    if type(value) is not str or not 0 < len(value) <= MAX_LABEL:
        return False
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        return False
    return True



def _complete_arguments(text):
    """Validate complete JSON-object syntax without retaining parsed arguments."""
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate key')
            result[key] = value
        return result

    def reject_constant(_value):
        raise ValueError('non-finite constant')

    try:
        value = json.loads(text, object_pairs_hook=unique_object,
                           parse_constant=reject_constant)
        if type(value) is not dict:
            return False
        pending = [(value, 0)]
        while pending:
            item, depth = pending.pop()
            if depth > MAX_ARGUMENT_DEPTH:
                return False
            if type(item) is dict:
                pending.extend((key, depth + 1) for key in item.keys())
                pending.extend((part, depth + 1) for part in item.values())
            elif type(item) is list:
                pending.extend((part, depth + 1) for part in item)
            elif type(item) is str:
                item.encode('utf-8')  # Reject unpaired escaped surrogates.
            elif type(item) is float and not math.isfinite(item):
                return False
        return True
    except (ValueError, UnicodeError, RecursionError):
        return False


def assess_trace(events):
    """Assess ordered fictional event claims; never dispatch, replay, or store.

    Events have exactly these keys:
      attempt: kind, call_id, tool (string or None), fragment (text), complete (bool)
        A complete attempt must contain one strict JSON object as its fragment;
        incomplete fragments are not parsed.
      tool_result: kind, call_id, outcome (succeeded/failed)
      effect: kind, effect_id, call_id, observation (occurred/not_occurred/unknown)
      terminal: kind, outcome (succeeded/failed/interrupted)

    ``successful`` means solely valid, structurally complete, with one declared
    succeeded terminal. A failed tool can precede a successful recovery claim.
    It never asserts task correctness or authentic execution. Empty/missing
    effects are not interpreted. Incomplete/interrupted traces cannot succeed.
    """
    attempts, tool_results, effects, errors = [], [], [], []
    calls, results, effect_ids, terminals = set(), set(), set(), []
    saw_terminal = False
    if type(events) not in (list, tuple) or len(events) > MAX_EVENTS:
        return TraceAssessment(False, False, False, None, (), (), (), ('invalid event collection',))

    for index, event in enumerate(events):
        def error(reason):
            errors.append(f'event {index}: {reason}')

        if type(event) is not dict or len(event) > 5:
            error('invalid event')
            continue
        kind = event.get('kind')
        if saw_terminal:
            error('event after terminal')
        if kind == 'attempt':
            if (set(event) != {'kind', 'call_id', 'tool', 'fragment', 'complete'} or
                    not _label(event.get('call_id')) or
                    not (event.get('tool') is None or _label(event.get('tool'))) or
                    type(event.get('fragment')) is not str or
                    type(event.get('complete')) is not bool or
                    (event.get('complete') and event.get('tool') is None)):
                error('invalid attempt')
                continue
            if len(event['fragment']) > MAX_FRAGMENT_BYTES:
                error('fragment too large')
                continue
            try:
                fragment = event['fragment'].encode('utf-8')
            except UnicodeEncodeError:
                error('invalid fragment encoding')
                continue
            if len(fragment) > MAX_FRAGMENT_BYTES:
                error('fragment too large')
                continue
            call_id = event['call_id']
            attempts.append(AttemptEvidence(call_id, event['tool'], len(fragment),
                                            sha256(fragment).hexdigest(), event['complete']))
            if event['complete'] and not _complete_arguments(event['fragment']):
                error('invalid complete argument object')
            if call_id in calls:
                error('duplicate call id')
            calls.add(call_id)
        elif kind == 'tool_result':
            if (set(event) != {'kind', 'call_id', 'outcome'} or
                    not _label(event.get('call_id')) or
                    event.get('outcome') not in ('succeeded', 'failed')):
                error('invalid tool result')
                continue
            call_id = event['call_id']
            tool_results.append(ToolResultEvidence(call_id, event['outcome']))
            if call_id not in calls:
                error('result without prior attempt')
            if call_id in results:
                error('duplicate tool result')
            results.add(call_id)
        elif kind == 'effect':
            if (set(event) != {'kind', 'effect_id', 'call_id', 'observation'} or
                    not _label(event.get('effect_id')) or not _label(event.get('call_id')) or
                    event.get('observation') not in ('occurred', 'not_occurred', 'unknown')):
                error('invalid effect')
                continue
            effect_id, call_id = event['effect_id'], event['call_id']
            effects.append(EffectEvidence(effect_id, call_id, event['observation']))
            if call_id not in calls:
                error('effect without prior attempt')
            if effect_id in effect_ids:
                error('duplicate effect id')
            effect_ids.add(effect_id)
        elif kind == 'terminal':
            if (set(event) != {'kind', 'outcome'} or
                    event.get('outcome') not in ('succeeded', 'failed', 'interrupted')):
                error('invalid terminal')
                continue
            terminals.append(event['outcome'])
            if saw_terminal:
                error('duplicate terminal')
            saw_terminal = True
        else:
            error('unknown event kind')

    valid = not errors
    terminal = terminals[0] if valid and len(terminals) == 1 else None
    complete = bool(valid and terminal in ('succeeded', 'failed') and
                    all(a.complete and a.call_id in results for a in attempts) and
                    all(e.observation != 'unknown' for e in effects))
    return TraceAssessment(valid, complete, complete and terminal == 'succeeded', terminal,
                           tuple(attempts), tuple(tool_results), tuple(effects), tuple(errors))
