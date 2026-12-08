"""Live model check: ask the signed-in model TART's three fixed questions and let Genome's own scorer judge the answers.

The scorer (genome.response_evaluation) is unchanged and still calls no model itself. This module generates the answers,
writes them in the scorer's import format and keeps both the input and the report as evidence.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

from . import response_evaluation

from . import REVISION


def run(provider, directory, *, on_progress=None):
    control, digest = response_evaluation.controls()
    responses = []
    for case in control['cases']:
        if on_progress:
            on_progress(case['id'])
        reply = provider.respond(None, [{'role': 'user', 'text': case['prompt']}], (), None)
        responses.append({'id': case['id'], 'response': reply['text'][:4096]})
    payload = {'schema': 1, 'control_sha256': digest,
               'provenance': {'origin': 'external_declared', 'provider': provider.name, 'model': provider.model,
                              'generation_id': uuid.uuid4().hex,
                              'generated_at_utc': datetime.now(timezone.utc).isoformat(),
                              'harness_revision': REVISION, 'system_prompt_sha256': hashlib.sha256(b'').hexdigest(),
                              'config': {'temperature': None, 'seed': None, 'max_output_tokens': None}},
               'tasks': [{'id': c['id'], 'prompt': c['prompt']} for c in control['cases']],
               'responses': responses}
    directory = Path(directory)
    (directory / 'inputs').mkdir(parents=True, exist_ok=True)
    source = directory / 'inputs' / ('live-%s.json' % payload['provenance']['generation_id'])
    with source.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2)
    return response_evaluation.evaluate_file(source, directory)
