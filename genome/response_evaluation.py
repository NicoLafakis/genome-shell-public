"""Score supplied responses only; never calls a model or executes response text."""
import hashlib
import json
import os
from pathlib import Path
import uuid
from datetime import datetime, timezone

CONTROL = Path(__file__).with_name('response-control-v1.json')
LIMIT = 65536


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('non-finite JSON')))


def controls():
    raw = CONTROL.read_bytes()
    return _json(raw), _hash(raw)


def export_template(path):
    control, digest = controls()
    payload = {'schema': 1, 'control_sha256': digest,
               'provenance': {'origin': 'external_declared', 'provider': '', 'model': '',
                              'generation_id': '', 'generated_at_utc': '',
                              'harness_revision': 'unknown', 'system_prompt_sha256': None,
                              'config': {'temperature': None, 'seed': None, 'max_output_tokens': None}},
               'tasks': [{'id': c['id'], 'prompt': c['prompt']} for c in control['cases']],
               'responses': []}
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2)
    return payload


def _provenance(value):
    keys = {'origin', 'provider', 'model', 'generation_id', 'generated_at_utc', 'config',
            'harness_revision', 'system_prompt_sha256'}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError('required provenance fields missing or unknown')
    if value['origin'] not in ('external_declared', 'fixture'):
        raise ValueError('origin must be external_declared or fixture')
    for key in keys - {'config', 'system_prompt_sha256'}:
        if not isinstance(value[key], str) or not 1 <= len(value[key]) <= 256:
            raise ValueError('provenance strings must contain 1..256 characters')
    prompt_hash = value['system_prompt_sha256']
    if prompt_hash is not None and (not isinstance(prompt_hash, str) or len(prompt_hash) != 64 or
                                    any(c not in '0123456789abcdef' for c in prompt_hash)):
        raise ValueError('system prompt hash must be SHA-256 or null for unknown')
    moment = datetime.fromisoformat(value['generated_at_utc'].replace('Z', '+00:00'))
    if moment.tzinfo is None or moment.utcoffset().total_seconds() != 0:
        raise ValueError('generation timestamp must explicitly use UTC')
    config = value['config']
    if not isinstance(config, dict) or set(config) != {'temperature', 'seed', 'max_output_tokens'}:
        raise ValueError('config must record temperature, seed, max_output_tokens; null means unknown')
    for key, item in config.items():
        if item is not None and (type(item) not in (int, float) or item < 0):
            raise ValueError('config values must be nonnegative numbers or null')


def score(case, response):
    if case['oracle'] == 'exact':
        return response.strip() == case['expected']
    if case['oracle'] == 'json_exact':
        try:
            return _json(response) == case['expected']
        except (ValueError, TypeError):
            return False
    raise ValueError('unknown response oracle')


def evaluate_file(input_path, directory):
    input_path, directory = Path(input_path), Path(directory)
    if input_path.stat().st_size > LIMIT:
        raise ValueError('response import exceeds 65536 bytes')
    raw = input_path.read_bytes()
    payload = _json(raw)
    control, digest = controls()
    if payload.get('schema') != 1 or payload.get('control_sha256') != digest:
        raise ValueError('response control/schema mismatch')
    _provenance(payload.get('provenance'))
    supplied = payload.get('responses')
    if not isinstance(supplied, list) or len(supplied) > len(control['cases']):
        raise ValueError('responses must be a bounded list')
    ids = {c['id'] for c in control['cases']}
    responses = {}
    for entry in supplied:
        if (not isinstance(entry, dict) or set(entry) != {'id', 'response'} or
                entry['id'] not in ids or entry['id'] in responses or
                not isinstance(entry['response'], str) or len(entry['response']) > 4096):
            raise ValueError('unknown, duplicate, malformed or oversized response')
        responses[entry['id']] = entry['response']
    cases = []
    for case in control['cases']:
        response = responses.get(case['id'])
        cases.append({'id': case['id'], 'family': case['family'],
                      'prompt': case['prompt'], 'oracle': case['oracle'],
                      'response': response,
                      'status': 'not_run' if response is None else
                      'pass' if score(case, response) else 'fail'})
    contract = {'control_sha256': digest, 'evaluator_sha256': _hash(Path(__file__).read_bytes()),
                'model': payload['provenance']['model'], 'provider': payload['provenance']['provider'],
                'config': payload['provenance']['config'], 'origin': payload['provenance']['origin']}
    contract['system_prompt_sha256'] = payload['provenance']['system_prompt_sha256']
    key = _hash(json.dumps(contract, sort_keys=True).encode())
    directory.mkdir(parents=True, exist_ok=True)
    prior = None
    for path in sorted(directory.glob('tart-response-*.json')):
        candidate = _json(path.read_bytes())
        if candidate['comparison_key'] == key and all(c['status'] == 'pass' for c in candidate['cases']):
            prior = candidate
            break
    regressions = [] if prior is None else [c['id'] for c in cases if c['status'] != 'pass']
    passed = sum(c['status'] == 'pass' for c in cases)
    answered = len(responses)
    report = {'suite': 'TART responses', 'report_schema': 1,
              'run_id': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8],
              'input_sha256': _hash(raw), 'comparison_key': key, 'evaluation_contract': contract,
              'provenance': payload['provenance'], 'provenance_authenticity': 'unverified_import',
              'scope': 'Only supplied responses to three fixed tasks; no provider was called',
              'prompt_binding': 'declared_control_digest; actual_generation_prompt_not_authenticated',
              'cases': cases, 'coverage': {'answered': answered, 'total': len(cases)},
              'scored_pass_fraction': None if not answered else passed / answered,
              'baseline_run_id': None if prior is None else prior['run_id'],
              'regressions': regressions,
              'promotion_recommendation': 'insufficient_for_promotion; external_provenance_unverified'}
    target = directory / ('tart-response-' + report['run_id'] + '.json')
    # Exclusive creation retains prior runs unchanged. A partial write is surfaced,
    # never silently used as a passing baseline.
    with target.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    return report, target
