"""Structured subject attribution uses fictional caller assertions, not text inference."""
from contextlib import closing
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from genome.engine import Engine, Invalid, Stale


class SubjectMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'synthetic.sqlite'
        self.e = Engine(self.path, mode='subject-aware')

    def tearDown(self):
        self.e.close()
        self.tmp.cleanup()

    def source(self, value, **kwargs):
        args = dict(owner='Ada', scope='work', episode=value, subject='Ada',
                    speaker='Ada', origin='direct', quote_speaker=None)
        args.update(kwargs)
        return self.e.add_subject_source(value=value, **args)

    def learn(self, sources):
        task = self.e.request(request='fictional', owner='Ada', scope='work', sources=sources)
        self.e.publish(self.e.dispatch(task))
        self.e.pump()

    def recall(self):
        return self.e.deliver_recall(self.e.select_recall(owner='Ada', scope='work', context={}))

    def reload(self):
        self.e.close()
        self.e = Engine(self.path, mode='subject-aware')

    def test_unstructured_and_non_owner_and_quotes_are_not_owner_claims(self):
        raw = self.e.add_source(value='My colleague Bea prefers coffee', owner='Ada', scope='work', episode='raw')
        colleague = self.source('Bea prefers coffee', subject='Bea')
        quoted = self.source('I prefer coffee', subject='Bea', origin='quote', quote_speaker='Bea')
        speaker = self.source('I prefer coffee', speaker='Bea')
        reported = self.source('Ada prefers coffee', origin='reported')
        owner = self.source('I prefer tea')
        self.learn([raw, colleague, quoted, speaker, reported, owner])
        items = self.recall()
        self.assertEqual([x['value'] for x in items], ['I prefer tea'])
        self.assertEqual(items[0]['subject'], 'Ada')
        self.assertEqual(items[0]['provenance'][0]['attribution'],
                         {'subject': 'Ada', 'speaker': 'Ada', 'origin': 'direct', 'quote_speaker': None})
        self.reload()
        self.assertEqual([x['value'] for x in self.recall()], ['I prefer tea'])

    def test_missing_and_inconsistent_attribution_rejected(self):
        for args in (dict(subject=''), dict(speaker=None), dict(origin='quote', quote_speaker=None),
                     dict(origin='direct', quote_speaker='Bea'), dict(origin='unknown')):
            with self.subTest(args=args), self.assertRaises(Invalid):
                self.source('bad', **args)
        with self.assertRaises(TypeError):
            self.e.add_subject_source(value='bad', owner='Ada', scope='work', episode='bad')

    def test_corrections_quarantine_without_explicit_reattribution(self):
        source = self.source('tea')
        self.learn([source])
        selected = self.e.select_recall(owner='Ada', scope='work', context={})
        self.e.correct(source, 'coffee')
        with self.assertRaises(Stale):
            self.e.deliver_recall(selected)
        self.learn([source])
        self.assertEqual(self.recall(), [])
        self.e.correct_subject_source(source, 'water', subject='Ada', speaker='Ada',
                                      origin='direct', quote_speaker=None)
        self.learn([source])
        self.reload()
        self.assertEqual([x['value'] for x in self.recall()], ['water'])
        self.e.correct_subject_source(source, 'Bea prefers juice', subject='Bea', speaker='Ada',
                                      origin='direct', quote_speaker=None)
        self.learn([source])
        self.reload()
        self.assertEqual(self.recall(), [])

    def test_alternate_supports_remain_subject_bound_after_correction(self):
        a = self.source('tea', episode='a')
        b = self.source('tea', episode='b')
        colleague = self.source('tea', episode='c', subject='Bea')
        self.learn([a, b, colleague])
        item = self.recall()[0]
        self.assertEqual(item['support_count'], 2)
        selected = self.e.select_recall(owner='Ada', scope='work', context={})
        self.e.correct_subject_source(a, 'tea', subject='Bea', speaker='Ada',
                                      origin='direct', quote_speaker=None)
        with self.assertRaises(Stale):
            self.e.deliver_recall(selected)
        self.learn([a])
        self.reload()
        self.assertEqual(self.recall()[0]['support_count'], 1)
        self.e.correct(b, 'tea')
        self.learn([b])
        self.reload()
        self.assertEqual(self.recall(), [])

    def test_inconsistent_persisted_revision_refuses_reload(self):
        source = self.source('tea')
        self.learn([source])
        self.e.close()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('UPDATE subject_attribution SET source_revision=99 WHERE source_id=?', (source,))
            db.commit()
        with self.assertRaises(Invalid):
            Engine(self.path, mode='subject-aware')
        # Restore this fictional fixture solely to permit normal cleanup.
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('UPDATE subject_attribution SET source_revision=1 WHERE source_id=?', (source,))
            db.commit()
        self.e = Engine(self.path, mode='subject-aware')

    def test_restriction_and_forgetting_invalidate_selected_handles_after_restart(self):
        for operation in ('restrict', 'forget'):
            with self.subTest(operation=operation):
                source = self.source('fictional-' + operation)
                self.learn([source])
                selected = self.e.select_recall(owner='Ada', scope='work', context={})
                if operation == 'restrict':
                    self.e.restrict(source, ('result',))
                else:
                    self.e.forget(source)
                with self.assertRaises(Stale):
                    self.e.deliver_recall(selected)
                self.reload()
                with self.assertRaises(Stale):
                    self.e.deliver_recall(selected)
                self.assertEqual(self.recall(), [])

    def test_expiry_invalidates_selected_handle_across_restart(self):
        expiry = time.time() + 1000
        source = self.source('fictional-expiry', expiry=expiry)
        self.learn([source])
        selected = self.e.select_recall(owner='Ada', scope='work', context={})
        with patch('genome.engine.time.time', return_value=expiry + 1):
            with self.assertRaises(Stale):
                self.e.deliver_recall(selected)
            self.reload()
            with self.assertRaises(Stale):
                self.e.deliver_recall(selected)
            self.assertEqual(self.recall(), [])

    def test_corrupted_origin_quote_and_speaker_refused_on_reopen(self):
        source = self.source('fictional-corruption')
        self.learn([source])
        self.e.close()
        changes = (('origin', 'unrecognized'), ('origin', 'quote'),
                   ('quote_speaker', 'Bea'), ('speaker', 'Bea'))
        for field, value in changes:
            with self.subTest(field=field, value=value):
                with closing(sqlite3.connect(self.path)) as db:
                    # field comes only from this fixed test tuple.
                    db.execute(f'UPDATE subject_attribution SET {field}=? WHERE source_id=?', (value, source))
                    db.commit()
                with self.assertRaises(Invalid):
                    Engine(self.path, mode='subject-aware')
                with closing(sqlite3.connect(self.path)) as db:
                    db.execute("UPDATE subject_attribution SET speaker='Ada',origin='direct',quote_speaker=NULL WHERE source_id=?", (source,))
                    db.commit()
        self.e = Engine(self.path, mode='subject-aware')
        self.assertEqual([item['value'] for item in self.recall()], ['fictional-corruption'])

    def test_incorrect_but_valid_caller_attribution_is_not_semantically_verified(self):
        # The caller falsely labels a quote as the owner's direct preference. The
        # structured gate cannot infer the truth of a value or authenticate labels.
        source = self.source('Bea said, "I prefer coffee"')
        self.learn([source])
        self.reload()
        item = self.recall()[0]
        self.assertEqual(item['value'], 'Bea said, "I prefer coffee"')
        self.assertEqual(item['provenance'][0]['attribution']['subject'], 'Ada')
        self.assertEqual(item['evidence']['independent_correctness'], 'not-established')

    def test_stale_reflection_and_schema_isolation(self):
        source = self.source('tea')
        task = self.e.request(request='fictional', owner='Ada', scope='work', sources=[source])
        self.e.publish(self.e.dispatch(task))
        packet = self.e.prepare_reflection()
        self.e.correct_subject_source(source, 'water', subject='Ada', speaker='Ada',
                                      origin='direct', quote_speaker=None)
        with self.assertRaises(Stale):
            self.e.commit_reflection(packet)
        self.e.close()
        with self.assertRaises(Invalid):
            Engine(self.path)
        self.e = Engine(self.path, mode='subject-aware')


if __name__ == '__main__':
    unittest.main()
