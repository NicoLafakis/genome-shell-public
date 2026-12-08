"""Fixed fictional report oracle builder; contains no J implementation calls."""
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import tempfile
import uuid
from unittest.mock import patch
from genome.engine import Engine
from genome.contracts import QuerySpec

NOW = 1800000000.0


def learn(engine, value, episode, evidence=None):
    source = engine.add_subject_source(value=value, owner='Ada', scope='work', episode=episode,
                subject='Ada', speaker='Ada', origin='direct', quote_speaker=None, evidence=evidence)
    task = engine.request(request='fictional context', owner='Ada', scope='work', sources=[source])
    engine.publish(engine.dispatch(task)); engine.pump()
    return source


def records():
    result = {}
    counter = itertools.count(1)
    with tempfile.TemporaryDirectory() as tmp, patch('genome.engine.time.time', return_value=NOW), \
            patch('genome.engine.uuid.uuid4', side_effect=lambda: uuid.UUID(int=next(counter))):
        with Engine(Path(tmp) / 'fictional.sqlite', mode='subject-aware') as engine:
            for mask in range(8):
                evidence = dict(grounding='source-supported' if mask & 1 else 'unassessed',
                    checklist='complete' if mask & 2 else 'unassessed',
                    owner_acceptance='accepted' if mask & 4 else 'unrecorded')
                source = learn(engine, 'tea assertion ' + str(mask), str(mask), evidence)
                result['assertion-' + str(mask)] = engine.source_evidence(source)
            checked = learn(engine, 'tea checked', 'checked')
            engine.check_literal(checked, expected_value='tea checked', items=('tea', 'checked'))
            result['literal'] = engine.source_evidence(checked)
            packet = engine.select_relevant_recall(owner='Ada', scope='work', context={}, query=QuerySpec('tea'))
            result['packet'] = asdict(packet)
            result['delivery'] = engine.deliver_relevant_recall(packet)
            result['raw_reports'] = [support[4] for _, supports, _ in packet.entries for support in supports]
    return json.loads(json.dumps(result))
