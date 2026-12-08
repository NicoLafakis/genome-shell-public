"""Reproducible fictional mini-day; temporary state, no live capability."""
import json
import hashlib
from pathlib import Path
import tempfile

from .engine import Engine, Stale


def mini_day():
    trace = []
    with tempfile.TemporaryDirectory(prefix='genome-fictional-') as directory:
        path = Path(directory) / 'mini-day.sqlite'
        engine = Engine(path)
        try:
            source = engine.add_source(value='Call my briefing a star note', owner='Ada',
                                       scope='work', episode='Ada-direct-episode-1',
                                       conditions={'day': 'morning'}, kind='terminology')
            task = engine.request(request='the fictional orbital garden', sources=[source],
                                  owner='Ada', scope='work', deliverables=('brief', 'term'))
            trace.append('requested')
            artifact = engine.publish(engine.dispatch(task))
            result = engine.read_artifact(artifact)
            assert result['term'] == 'Call my briefing a star note'
            result_digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
            result = None
            trace.append('verified-result-available')
            assert engine.counts()['memory'] == 0 and engine.counts()['outbox'] == 1
            trace.append('reflection-pending')
            reflection = engine.prepare_reflection()
            assert engine.commit_reflection(reflection) == 'completed'
            trace.append('reflection-completed')
            assert engine.commit_reflection(reflection) == 'completed'
            assert engine.counts()['supports'] == 1
            trace.append('duplicate-completed')
            recalled = engine.deliver_recall(engine.select_recall(
                owner='Ada', scope='work', context={'day': 'morning'}))
            assert len(recalled) == 1 and recalled[0]['provenance'][0]['source'] == source
            provenance = recalled[0]['provenance']
            recalled = None
            trace.append('scoped-recall')
            assert engine.deliver_recall(engine.select_recall(
                owner='Ada', scope='work', context={'day': 'evening'})) == []
            trace.append('context-mismatch')
            engine.correct(source, 'Use comet note instead')
            trace.append('correction-acknowledged')
            corrected_task = engine.request(request='a second fictional garden', sources=[source],
                                            owner='Ada', scope='work', deliverables=('brief', 'term'))
            engine.publish(engine.dispatch(corrected_task))
            paused = engine.prepare_reflection()
            assert paused is not None
            trace.append('reflection-paused')
            engine.forget(source)
            trace.append('forget-acknowledged')
            try:
                engine.commit_reflection(paused)
            except Stale:
                trace.append('late-reflection-refused')
            else:
                raise AssertionError('Forgotten reflection was admitted')
            cancel_task = engine.request(request='a fictional task to cancel', owner='Ada', scope='work')
            late_worker = engine.dispatch(cancel_task)
            engine.cancel(cancel_task)
            try:
                engine.publish(late_worker)
            except Stale:
                pass
            else:
                raise AssertionError('Cancelled completion was admitted')
            trace.append('cancelled')
            engine.close()
            engine = Engine(path)
            engine.pump()
            assert engine.counts()['memory'] == 0
            assert engine.deliver_recall(engine.select_recall(
                owner='Ada', scope='work', context={'day': 'morning'})) == []
            trace.append('restart-clean')
            return {'label': 'FICTIONAL SYNTHETIC PROTOTYPE', 'trace': trace,
                    'initial_result': {'digest': result_digest, 'verified_before_invalidation': True,
                                       'currently_available': False},
                    'recall_provenance': provenance,
                    'after_restart': engine.counts(), 'capabilities': engine.capabilities()}
        finally:
            engine.close()


def main():
    print(json.dumps(mini_day(), indent=2))


if __name__ == '__main__':
    main()
