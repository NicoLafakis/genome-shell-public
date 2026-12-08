"""Fixed fictional legacy API oracle, independent of optional relevance APIs."""
from dataclasses import asdict
import itertools
from pathlib import Path
import tempfile
import uuid
from unittest.mock import patch
from genome.engine import Engine


def legacy_outputs(*, selected_failure=False):
    output = {}
    for mode in ('fixture', 'offline', 'subject-aware'):
        ids = itertools.count(1)
        with tempfile.TemporaryDirectory() as tmp, patch('genome.engine.time.time', return_value=1700000000.0), patch('genome.engine.uuid.uuid4', side_effect=lambda: uuid.UUID(int=next(ids))):
            with Engine(Path(tmp) / 'fictional.sqlite', mode=mode) as engine:
                sources = []
                for i in range(7):
                    args = dict(value='fictional legacy ' + str(i), owner='Ada', scope='work', episode='episode' + str(i))
                    if mode == 'subject-aware':
                        args.update(subject='Ada', speaker='Ada', origin='direct', quote_speaker=None)
                        sources.append(engine.add_subject_source(**args))
                    else:
                        sources.append(engine.add_source(**args))
                task = engine.request(request='fictional', sources=sources, owner='Ada', scope='work')
                engine.publish(engine.dispatch(task)); engine.pump()
                packet = engine.select_recall(owner='Ada', scope='work', context={})
                result = dict(packet=asdict(packet), delivered=engine.deliver_recall(packet))
                engine.forget(packet.entries[0][1][0][0] if selected_failure else sources[0])
                try:
                    engine.deliver_recall(packet)
                except Exception as error:
                    result['after_forget'] = [type(error).__name__, str(error)]
                else:
                    result['after_forget'] = 'unchanged'
                result['foreign_scope'] = engine.deliver_recall(engine.select_recall(owner='Ada', scope='private', context={}))
                output[mode] = result
    return output


def negative_admission_outputs():
    """Legacy caller-label weakness is characterized rather than repaired."""
    output = {}
    for mode in ('fixture', 'offline', 'subject-aware'):
        with tempfile.TemporaryDirectory() as tmp:
            with Engine(Path(tmp) / 'fictional.sqlite', mode=mode) as engine:
                sources = []
                for value, overrides in (
                    ('raw caller says Bea prefers tea', {}),
                    ('model tea', {'origin': 'model'}),
                    ('quoted tea', {'origin': 'quote'}),
                    ('other speaker tea', {'speaker': 'Bea'}),
                    ('denied tea', {'uses': ('result', 'reflect')}),
                ):
                    sources.append(engine.add_source(value=value, owner='Ada', scope='work', episode=value, **overrides))
                if mode == 'subject-aware':
                    sources.append(engine.add_subject_source(value='direct owner tea', owner='Ada', scope='work', episode='direct', subject='Ada', speaker='Ada', origin='direct', quote_speaker=None))
                task = engine.request(request='fictional', sources=sources, owner='Ada', scope='work')
                engine.publish(engine.dispatch(task)); engine.pump()
                output[mode] = [x['value'] for x in engine.deliver_recall(engine.select_recall(owner='Ada', scope='work', context={}))]
    return output
