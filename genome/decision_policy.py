"""Pure fake-contract packet and response validation. No calibrated threshold exists."""
import json
import math
from .decision_contracts import Decision, RelevanceDecision

MAX_RESPONSE = 128 * 1024
MAX_REQUEST = 64 * 1024


def packet(envelope, task, candidates):
    if type(task) is not str or type(candidates) is not tuple:
        raise ValueError('bad fictional packet')
    if not all(type(x) is tuple and len(x) == 2 and all(type(v) is str for v in x) for x in candidates):
        raise ValueError('bad candidate')
    if envelope.kind != 'catalog' or len(candidates) < 2 or tuple(x[0] for x in candidates) != envelope.candidates:
        raise ValueError('candidate mismatch')
    data = {'model': envelope.model, 'state': {'task': task, 'candidates': [{'id': k, 'description': v} for k, v in candidates]},
            'questions': {'choice': {'type': 'choice', 'instructions': 'Select the best matching candidate.', 'criteria': dict(candidates)}, 'applicable': {'type': 'noul', 'instructions': 'Does any candidate fit the task?'}}}
    if len(json.dumps(data, ensure_ascii=False).encode('utf-8')) > MAX_REQUEST:
        raise ValueError('packet too large')
    return data


def relevance_packet(envelope, task, snippets):
    """One Noul per already-selected source; source text remains quoted data."""
    if type(task) is not str or type(snippets) is not tuple or not all(
        type(x) is tuple and len(x) == 2 and all(type(v) is str for v in x) for x in snippets
    ):
        raise ValueError('bad fictional packet')
    if envelope.kind != 'relevance' or tuple(x[0] for x in snippets) != envelope.candidates or tuple(s.id for s in envelope.sources) != envelope.candidates:
        raise ValueError('source mismatch')
    data = {'model': envelope.model, 'state': {'task': task, 'snippets': [
        {'id': source.id, 'text': text, 'revision': source.revision, 'as_of': source.as_of, 'origin': source.origin}
        for (_, text), source in zip(snippets, envelope.sources)]},
        'questions': {'relevance_%d' % i: {'type': 'noul', 'instructions':
            'Does snippet at index %d contain evidence relevant to the task?' % i} for i in range(len(snippets))}}
    if len(json.dumps(data, ensure_ascii=False).encode('utf-8')) > MAX_REQUEST:
        raise ValueError('packet too large')
    return data


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError('duplicate key')
        out[k] = v
    return out


def _number(v):
    return type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1


def validate_relevance(envelope, raw):
    try:
        if envelope.kind != 'relevance' or tuple(s.id for s in envelope.sources) != envelope.candidates:
            raise ValueError()
        if type(raw) is not bytes or len(raw) > MAX_RESPONSE:
            raise ValueError()
        x = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if type(x) is not dict or set(x) != {'model', 'answers', 'usage'} or x['model'] != envelope.model:
            raise ValueError()
        answers, usage = x['answers'], x['usage']
        if type(answers) is not dict or set(answers) != {'relevance_%d' % i for i in range(len(envelope.candidates))}:
            raise ValueError()
        if type(usage) is not dict or set(usage) != {'input_tokens', 'output_tokens'} or any(type(v) is not int or not 0 <= v <= 2**63-1 for v in usage.values()):
            raise ValueError()
        values = []
        for i, ident in enumerate(envelope.candidates):
            item = answers['relevance_%d' % i]
            if type(item) is not dict or set(item) != {'type', 'noul'} or item['type'] != 'noul' or not _number(item['noul']):
                raise ValueError()
            values.append((ident, item['noul']))
        return RelevanceDecision('uncertain', tuple(values), input_tokens=usage['input_tokens'], output_tokens=usage['output_tokens'])
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeError, RecursionError):
        return RelevanceDecision('invalid')


def validate(envelope, raw):
    try:
        if envelope.kind != 'catalog' or len(envelope.candidates) < 2:
            raise ValueError()
        if type(raw) is not bytes or len(raw) > MAX_RESPONSE:
            raise ValueError()
        x = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if type(x) is not dict or set(x) != {'model', 'answers', 'usage'} or x['model'] != envelope.model:
            raise ValueError()
        answers, usage = x['answers'], x['usage']
        if type(answers) is not dict or set(answers) != {'choice', 'applicable'} or type(usage) is not dict or set(usage) != {'input_tokens', 'output_tokens'}:
            raise ValueError()
        if any(type(v) is not int or not 0 <= v <= 2**63-1 for v in usage.values()):
            raise ValueError()
        choice, applicability = answers['choice'], answers['applicable']
        if type(choice) is not dict or set(choice) != {'type', 'choice', 'probabilities', 'confidence'} or type(applicability) is not dict or set(applicability) != {'type', 'noul'} or choice['type'] != 'choice' or applicability['type'] != 'noul':
            raise ValueError()
        d = choice['probabilities']
        if type(d) is not dict or set(d) != set(envelope.candidates) or any(not _number(v) for v in d.values()) or abs(sum(d.values()) - 1) > 1e-6:
            raise ValueError()
        if not _number(choice['confidence']) or not _number(applicability['noul']):
            raise ValueError()
        top = max(d.values())
        if list(d.values()).count(top) != 1 or choice['choice'] not in d or d[choice['choice']] != top or abs(choice['confidence'] - (top - 1 / len(d)) / (1 - 1 / len(d))) > 1e-6:
            raise ValueError()
        return Decision('uncertain', tuple((key, d[key]) for key in envelope.candidates), choice['confidence'], applicability['noul'],
                        selected_index=envelope.candidates.index(choice['choice']), input_tokens=usage['input_tokens'], output_tokens=usage['output_tokens'])
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeError, RecursionError):
        return Decision('invalid')
