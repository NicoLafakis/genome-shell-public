"""Isolated process recursion oracle; optional package root supports baseline capture."""
from contextlib import contextmanager
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import sys
import tempfile
import uuid
from unittest.mock import patch


def main(package_root):
    sys.path.insert(0, str(package_root))
    from genome.contracts import QuerySpec
    from genome.engine import Engine, encode
    from genome.policy import Freshness
    now = 1800000000.0
    counter = itertools.count(1)
    result = []
    with tempfile.TemporaryDirectory() as tmp, patch('genome.engine.time.time', return_value=now), \
            patch('genome.engine.uuid.uuid4', side_effect=lambda: uuid.UUID(int=next(counter))):
        with Engine(Path(tmp) / 'fictional.sqlite', mode='subject-aware') as engine:
            source = engine.add_subject_source(value='fictional tea', owner='Ada', scope='work', episode='one',
                subject='Ada', speaker='Ada', origin='direct', quote_speaker=None)
            task = engine.request(request='fictional', owner='Ada', scope='work', sources=[source])
            engine.publish(engine.dispatch(task)); engine.pump()
            with engine._transaction() as db:
                freshness = json.loads(db.execute('SELECT freshness FROM sources WHERE id=?', (source,)).fetchone()[0])
                refs = encode([(source, 1, ['recall', 'reflect', 'result'])])
                targets = (
                    ('refs', lambda: engine._decode_refs(refs)),
                    ('json', lambda: json.loads(refs)),
                    ('freshness', lambda: Freshness.parse(freshness, now)),
                    ('expand', lambda: engine._expand(db, [source], 'Ada', 'work', 'recall')),
                    ('report', lambda: engine._source_report(db, source)),
                )
                original = sys.getrecursionlimit()
                def descend(depth, function):
                    if depth:
                        return descend(depth - 1, function)
                    return function()
                def capture(name, depth, function):
                    try:
                        descend(depth, function)
                        return {'name': name, 'depth': depth, 'status': 'returned'}
                    except Exception as error:
                        causes = []
                        while error is not None:
                            causes.append([type(error).__name__, str(error)])
                            error = error.__cause__
                        return {'name': name, 'depth': depth, 'status': 'raised', 'causes': causes}
                try:
                    sys.setrecursionlimit(180)
                    for name, function in targets:
                        for depth in (0, 130, 140, 145, 150, 155, 160, 165, 170, 175, 180):
                            result.append(capture(name, depth, function))
                finally:
                    sys.setrecursionlimit(original)
            try:
                sys.setrecursionlimit(180)
                for depth in (0, 130, 140, 145, 150, 155, 160, 165, 170, 175, 180):
                    result.append(capture('operation', depth, lambda: engine.select_relevant_recall(
                        owner='Ada', scope='work', context={}, query=QuerySpec('tea'))))
            finally:
                sys.setrecursionlimit(original)
    return {'limit': 180, 'cases': result}


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]), sort_keys=True))
