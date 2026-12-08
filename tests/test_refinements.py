"""Synthetic v2 behavior: no provider, companion, device or phone-queue integration."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from genome.engine import Engine, Invalid, Stale, APPLICATION_ID


class Refinements(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'v2.sqlite'
        self.clock = patch('genome.engine.time.time', return_value=10000000.)
        self.now = self.clock.start()
        self.e = Engine(self.path)

    def tearDown(self):
        self.e.close()
        self.clock.stop()
        self.tmp.cleanup()

    def source(self, **kw):
        args = dict(value='star note', owner='Ada', scope='work', episode='one')
        args.update(kw)
        return self.e.add_source(**args)

    def task(self, sources):
        return self.e.request(request='garden', owner='Ada', scope='work',
                              sources=sources, deliverables=('brief', 'term'))

    def learn(self, sources):
        task = self.task(sources)
        proposal = self.e.dispatch(task)
        handle = self.e.publish(proposal)
        self.e.pump()
        return task, proposal, handle

    def select(self):
        return self.e.select_recall(owner='Ada', scope='work', context={})

    def recall(self):
        return self.e.deliver_recall(self.select())

    def restart(self):
        self.e.close()
        self.e = Engine(self.path)

    def test_unrelated_input_loss_does_not_withdraw_committed_claim(self):
        claim = self.source()
        context = self.source(value='context only', origin='quote', episode='context')
        task, _, artifact = self.learn([claim, context])
        selected = self.select()
        self.e.forget(context)
        with self.assertRaises(Stale): self.e.read_artifact(artifact)
        with self.assertRaises(Stale): self.e.result_handle(task)
        self.assertEqual(self.e.deliver_recall(selected)[0]['value'], 'star note')
        self.restart()
        self.assertEqual(self.recall()[0]['value'], 'star note')

    def test_alternative_support_survives_then_last_support_withdraws(self):
        first = self.source()
        second = self.source(episode='independent')
        self.learn([first])
        self.learn([second])
        selected = self.select()
        self.e.forget(first)
        with self.assertRaises(Stale): self.e.deliver_recall(selected)
        recalled = self.recall()
        self.assertEqual(recalled[0]['support_count'], 1)
        self.assertEqual(recalled[0]['provenance'][0]['source'], second)
        self.restart()
        self.assertEqual(self.recall()[0]['value'], 'star note')
        self.e.forget(second)
        self.assertEqual(self.recall(), [])

    def test_owner_acceptance_is_separate_assertion_and_cannot_satisfy(self):
        source = self.source(evidence={'owner_acceptance': 'accepted'})
        task = self.task([source])
        proposal = self.e.dispatch(task)
        with self.assertRaises(Invalid):
            self.e.publish(replace(proposal, outputs={'brief': 'wrong'}))
        handle = self.e.publish(proposal)
        report = self.e.read_artifact(handle, include_evidence=True)
        self.assertEqual(report['evidence']['criterion'], 'fixture-contract')
        self.assertEqual(report['evidence']['independent_correctness'], 'not-established')
        self.e.pump()
        evidence = self.recall()[0]['evidence']
        self.assertEqual(evidence['owner_acceptance'], 'unrecorded')
        self.assertEqual(evidence['grounding'], 'unassessed')
        self.assertEqual(evidence['checklist'], 'unassessed')
        provenance = self.recall()[0]['provenance'][0]['evidence']
        self.assertEqual(provenance['assertions']['owner_acceptance'], 'accepted')
        self.assertEqual(provenance['checks'], [])
        self.restart()
        self.assertEqual(self.recall()[0]['evidence'], evidence)

    def test_literal_receipt_scoped_exact_and_correction_clears_it(self):
        source = self.source()
        with self.assertRaises(Invalid):
            self.e.check_literal(source, expected_value='wrong', items=('star',))
        check = self.e.check_literal(source, expected_value='star note', items=('star', 'note'))
        self.assertEqual(check['criterion'], 'literal-extraction')
        self.learn([source])
        evidence = self.recall()[0]['evidence']
        self.assertEqual(evidence['grounding'], 'source-supported')
        self.assertEqual(evidence['checklist'], 'complete')
        self.assertEqual(evidence['independent_correctness'], 'not-established')
        selected = self.select()
        self.e.correct(source, 'comet note')
        with self.assertRaises(Stale): self.e.deliver_recall(selected)
        self.learn([source])
        evidence = self.recall()[0]['evidence']
        self.assertEqual(evidence['grounding'], 'unassessed')
        self.assertEqual(evidence['checklist'], 'unassessed')

    def test_joint_derivation_cannot_upgrade_and_no_implicit_owner_acceptance(self):
        first = self.source(evidence={'grounding': 'source-supported',
                                     'checklist': 'complete', 'owner_acceptance': 'accepted'})
        weak = self.source(value='weak', episode='weak')
        copy = self.source(origin='copy', parents=[first, weak], episode='copy',
                           evidence={'grounding': 'source-supported', 'checklist': 'complete'})
        info = self.e.source_evidence(copy)
        self.assertEqual(info['grounding'], 'unassessed')
        self.assertEqual(info['checklist'], 'unassessed')
        self.assertEqual(info['owner_acceptance'], 'unrecorded')
        self.e.check_literal(copy, expected_value='star note', items=('star',))
        info = self.e.source_evidence(copy)
        self.assertEqual(info['grounding'], 'source-supported')
        self.assertEqual(info['checklist'], 'complete')
        self.learn([copy])
        # Ancestor direct assertions can be learned; the derived copy cannot mint a claim.
        self.assertEqual({x['value'] for x in self.recall()}, {'star note', 'weak'})
        self.assertEqual(sum(x['support_count'] for x in self.recall()), 2)

    def test_positive_assertion_and_scoped_check_are_distinct_on_restart(self):
        source = self.source(evidence={'grounding': 'source-supported'})
        self.learn([source])
        evidence = self.recall()[0]['evidence']
        self.assertEqual(evidence['grounding'], 'source-supported')
        self.assertEqual(evidence['basis']['grounding'][0]['type'], 'caller-assertion')
        selected = self.select()
        self.e.check_literal(source, expected_value='star note', items=('note',))
        with self.assertRaises(Stale): self.e.deliver_recall(selected)
        self.restart()
        evidence = self.recall()[0]['evidence']
        self.assertEqual(evidence['basis']['checklist'][0]['type'], 'bounded-check')

    def test_freshness_boundaries_and_historical_expiry(self):
        for policy, duration in [('stable',2592000), ('changing',86400), ('volatile',900)]:
            with self.subTest(policy=policy):
                self.now.return_value = 10000000.
                source = self.source(episode=policy, value=policy, volatility=policy)
                self.learn([source])
                self.now.return_value = 10000000. + duration - .001
                self.assertIn(policy, [x['value'] for x in self.recall()])
                self.now.return_value = 10000000. + duration
                self.assertNotIn(policy, [x['value'] for x in self.recall()])
        self.now.return_value = 10000000.
        historical = self.source(value='as of then', episode='past', semantics='historical',
                                 observed_at=1., expiry=10000050.)
        self.learn([historical])
        item = next(x for x in self.recall() if x['value']=='as of then')
        self.assertEqual(item['freshness']['semantics'], 'historical')
        self.now.return_value = 10000050.
        self.assertNotIn('as of then', [x['value'] for x in self.recall()])

    def test_copy_does_not_refresh_or_convert_current_to_historical(self):
        source = self.source(volatility='volatile')
        self.now.return_value = 10000899.
        copy = self.source(origin='copy', parents=[source], episode='copy')
        with self.assertRaises(Invalid):
            self.source(origin='copy', parents=[source], semantics='historical', episode='bad')
        self.learn([copy])
        self.restart()
        self.now.return_value = 10000900.
        with self.assertRaises(Stale): self.task([copy])
        self.assertEqual(self.recall(), [])
        db = sqlite3.connect(self.path)
        self.assertEqual(db.execute('SELECT valid FROM sources WHERE id=?',(source,)).fetchone()[0], 1)
        db.close()

    def test_metadata_invalid_inputs_do_not_mutate_state(self):
        invalid = [
            {'evidence': {'verified': True}},
            {'evidence': {'grounding': 'true'}},
            {'evidence': {'checks': [{'id': 'forged'}]}},
            {'semantics': 'evergreen'}, {'volatility': 'unknown'},
            {'observed_at': 10000001.}, {'observed_at': -1},
            {'observed_at': float('nan')}, {'observed_at': float('inf')},
            {'observed_at': None}, {'expiry': float('nan')}, {'expiry': -1},
        ]
        before = self.path.read_bytes()
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(Invalid):
                self.source(**options)
            self.assertEqual(self.path.read_bytes(), before)

    def test_tampered_persisted_metadata_refused_before_fence_mutation(self):
        source = self.source()
        self.e.check_literal(source, expected_value='star note', items=('star',))
        self.e.close()
        db = sqlite3.connect(self.path)
        evidence = json.loads(db.execute('SELECT evidence FROM sources WHERE id=?',(source,)).fetchone()[0])
        evidence['checks'][0]['id'] = 'forged'
        db.execute('UPDATE sources SET evidence=? WHERE id=?',(json.dumps(evidence),source))
        db.commit(); db.close()
        before = self.path.read_bytes()
        with self.assertRaises(Invalid): Engine(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_schema_v1_future_foreign_unchanged_on_refusal(self):
        for name, app, version in [('v1',APPLICATION_ID,1), ('future',APPLICATION_ID,999),
                                  ('foreign',123,2)]:
            path = Path(self.tmp.name) / (name+'.sqlite')
            db = sqlite3.connect(path)
            db.execute('CREATE TABLE sentinel(payload TEXT)')
            db.execute("INSERT INTO sentinel VALUES('fictional preserved')")
            db.execute(f'PRAGMA application_id={app}')
            db.execute(f'PRAGMA user_version={version}')
            db.commit();db.close()
            before = path.read_bytes()
            with self.assertRaises(Invalid): Engine(path)
            self.assertEqual(path.read_bytes(), before)

    def test_every_payload_admission_after_invalidation_and_restart(self):
        for mode in ('correct', 'restrict', 'forget', 'expiry'):
            with self.subTest(mode=mode):
                source = self.source(episode=mode, value=mode, expiry=10000010.)
                pending = self.task([source])
                pending_proposal = self.e.dispatch(pending)
                task = self.task([source])
                proposal = self.e.dispatch(task)
                artifact = self.e.publish(proposal)
                reflection = self.e.prepare_reflection()
                self.e.commit_reflection(reflection)
                selected = self.select()
                # A separately prepared event is a queued internal plaintext handle.
                queued_task = self.task([source])
                self.e.publish(self.e.dispatch(queued_task))
                queued = self.e.prepare_reflection()
                if mode == 'correct': self.e.correct(source, 'changed')
                elif mode == 'restrict': self.e.restrict(source, ())
                elif mode == 'forget': self.e.forget(source)
                else: self.now.return_value = 10000010.
                for api in [
                    lambda:self.e.dispatch(pending),
                    lambda:self.e.publish(pending_proposal),
                    lambda:self.e.publish(proposal),
                    lambda:self.e.read_artifact(artifact),
                    lambda:self.e.result_handle(task),
                    lambda:self.e.commit_reflection(queued),
                    lambda:self.e.deliver_recall(selected),
                ]:
                    with self.assertRaises(Stale): api()
                self.assertIsNone(self.e.prepare_reflection())
                self.assertNotIn(mode,[x['value'] for x in self.recall()])
                self.restart()
                with self.assertRaises(Stale): self.e.result_handle(task)
                self.assertNotIn(mode,[x['value'] for x in self.recall()])
                self.now.return_value = 10000000.

    def test_publish_revalidates_after_verifier_before_final_commit(self):
        import genome.verifier as verifier
        source = self.source()
        proposal = self.e.dispatch(self.task([source]))
        def invalidate_after_check(*args):
            verifier.verify(*args)
            self.e.forget(source)
        with patch('genome.engine.verify', side_effect=invalidate_after_check):
            with self.assertRaises(Stale): self.e.publish(proposal)
        self.assertEqual(self.e.counts()['results'], 0)

    def test_transitive_ancestry_blocks_all_later_use(self):
        root = self.source()
        child = self.source(origin='copy',parents=[root],episode='child')
        grandchild = self.source(origin='summary',parents=[child],episode='grandchild')
        task, proposal, artifact = self.learn([grandchild])
        selected = self.select()
        self.e.forget(root)
        with self.assertRaises(Stale): self.e.publish(proposal)
        with self.assertRaises(Stale): self.e.read_artifact(artifact)
        with self.assertRaises(Stale): self.e.deliver_recall(selected)
        self.assertEqual(self.recall(), [])
        self.restart()
        with self.assertRaises(Stale): self.e.result_handle(task)

    def test_alternative_evidence_labels_recompute_after_strong_support_loss(self):
        strong = self.source()
        weak = self.source(episode='weak-alternative')
        self.e.check_literal(strong, expected_value='star note', items=('star',))
        self.learn([strong])
        self.learn([weak])
        before = self.select()
        self.assertEqual(self.recall()[0]['evidence']['checklist'], 'complete')
        self.e.forget(strong)
        with self.assertRaises(Stale): self.e.deliver_recall(before)
        item = self.recall()[0]
        self.assertEqual(item['support_count'], 1)
        self.assertEqual(item['evidence']['grounding'], 'unassessed')
        self.assertEqual(item['evidence']['checklist'], 'unassessed')
        self.assertEqual(item['provenance'][0]['source'], weak)

    def test_freshness_checked_at_each_final_admission_without_destructive_expiry(self):
        source = self.source(volatility='volatile')
        task = self.task([source])
        proposal = self.e.dispatch(task)
        artifact = self.e.publish(proposal)
        reflection = self.e.prepare_reflection()
        self.e.commit_reflection(reflection)
        recall = self.select()
        pending = self.task([source])
        pending_proposal = self.e.dispatch(pending)
        queued = self.e.publish(self.e.dispatch(self.task([source])))
        packet = self.e.prepare_reflection()
        self.now.return_value = 10000900.
        for api in (
            lambda:self.e.dispatch(pending),
            lambda:self.e.publish(pending_proposal),
            lambda:self.e.publish(proposal),
            lambda:self.e.read_artifact(artifact),
            lambda:self.e.read_artifact(queued, include_evidence=True),
            lambda:self.e.result_handle(task),
            lambda:self.e.commit_reflection(packet),
            lambda:self.e.deliver_recall(recall),
            lambda:self.e.source_evidence(source),
            lambda:self.e.check_literal(source, expected_value='star note'),
        ):
            with self.assertRaises(Stale): api()
        self.assertIsNone(self.e.prepare_reflection())
        self.assertEqual(self.recall(), [])
        self.restart()
        self.assertEqual(self.recall(), [])
        db = sqlite3.connect(self.path)
        self.assertEqual(db.execute('SELECT valid,value FROM sources WHERE id=?',(source,)).fetchone(),
                         (1, 'star note'))
        db.close()

    def test_historical_restriction_forget_and_no_conversion_to_current(self):
        source = self.source(semantics='historical', observed_at=1.)
        self.learn([source])
        self.now.return_value = 10000000. + 99999999.
        self.assertEqual(self.recall()[0]['value'], 'star note')
        with self.assertRaises(Invalid):
            self.source(origin='copy', parents=[source], semantics='current', episode='bad-current')
        copy = self.source(origin='copy', parents=[source], episode='historical-copy')
        self.assertEqual(self.e.source_evidence(copy)['freshness']['observed_at'], 1.)
        selected = self.select()
        self.e.restrict(source, ('result',))
        with self.assertRaises(Stale): self.e.deliver_recall(selected)
        self.assertEqual(self.recall(), [])
        self.e.forget(source)
        self.restart()
        self.assertEqual(self.recall(), [])

    def test_current_observation_never_redated_by_correction_restart_or_recall(self):
        source = self.source(volatility='changing', observed_at=9999990.)
        self.learn([source])
        expected = self.e.source_evidence(source)['freshness']
        self.now.return_value += 10.
        self.e.correct(source, 'comet note')
        self.learn([source])
        self.restart()
        self.assertEqual(self.e.source_evidence(source)['freshness'], expected)
        self.assertEqual(self.recall()[0]['freshness']['alternatives'], [expected])

    def test_persisted_unknown_policy_evidence_and_changed_content_fail_before_writes(self):
        source = self.source(evidence={'grounding':'source-supported'})
        self.e.close()
        original = self.path.read_bytes()
        for column, mutate in [
            ('freshness', lambda d: {**d,'volatility':'future-policy'}),
            ('freshness', lambda d: {**d,'observed_at':10000001.}),
            ('evidence', lambda d: {**d,'unknown':True}),
            ('evidence', lambda d: {**d,'assertions':{'grounding':'true'}}),
        ]:
            self.path.write_bytes(original)
            db = sqlite3.connect(self.path)
            data = json.loads(db.execute(f'SELECT {column} FROM sources WHERE id=?',(source,)).fetchone()[0])
            db.execute(f'UPDATE sources SET {column}=? WHERE id=?',(json.dumps(mutate(data)),source))
            db.commit();db.close()
            before = self.path.read_bytes()
            with self.assertRaises(Invalid): Engine(self.path)
            self.assertEqual(self.path.read_bytes(), before)
        self.path.write_bytes(original)
        db = sqlite3.connect(self.path)
        db.execute("UPDATE sources SET value='changed without revision' WHERE id=?",(source,))
        db.commit();db.close()
        before = self.path.read_bytes()
        with self.assertRaises(Invalid): Engine(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_literal_check_requires_actual_items_and_cannot_authenticate_acceptance(self):
        source = self.source()
        with self.assertRaises(Invalid):
            self.e.check_literal(source, expected_value='star note', items=('not present',))
        check = self.e.check_literal(source, expected_value='star note')
        self.assertEqual(check['items'], [])
        self.learn([source])
        report = self.recall()[0]['evidence']
        self.assertEqual(report['grounding'], 'source-supported')
        self.assertEqual(report['checklist'], 'unassessed')
        self.assertEqual(report['owner_acceptance'], 'unrecorded')
        self.restart()
        self.assertEqual(self.recall()[0]['evidence'], report)

    def test_support_limit_applies_after_freshness_filter_and_restart(self):
        for n in range(16):
            source = self.source(episode=f'a-stale-{n:02}', volatility='volatile')
            self.learn([source])
        self.now.return_value = 10000899.
        surviving = self.source(episode='z-fresh', volatility='volatile')
        self.learn([surviving])
        self.now.return_value = 10000900.
        recalled = self.recall()
        self.assertEqual(recalled[0]['value'], 'star note')
        self.assertEqual(recalled[0]['support_count'], 1)
        self.assertEqual(recalled[0]['provenance'][0]['source'], surviving)
        self.restart()
        self.assertEqual(self.recall()[0]['provenance'][0]['source'], surviving)

    def test_incomplete_schema_v2_is_refused_without_repair_writes(self):
        self.source()
        self.e.close()
        db = sqlite3.connect(self.path)
        db.execute('DROP TABLE audit')
        db.commit();db.close()
        before = self.path.read_bytes()
        with self.assertRaises(Invalid): Engine(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_all_valid_alternatives_contribute_evidence_and_selection_snapshot(self):
        for n in range(16):
            self.learn([self.source(episode=f'a-weak-{n:02}')])
        checked = self.source(episode='z-checked')
        self.learn([checked])
        selected = self.select()
        self.e.check_literal(checked, expected_value='star note', items=('note',))
        with self.assertRaises(Stale): self.e.deliver_recall(selected)
        item = self.recall()[0]
        self.assertEqual(item['support_count'], 17)
        self.assertEqual(item['evidence']['checklist'], 'complete')
        self.assertEqual(item['evidence']['basis']['checklist'][0]['source'], checked)
        selected = self.select()
        self.e.forget(checked)
        with self.assertRaises(Stale): self.e.deliver_recall(selected)
        item = self.recall()[0]
        self.assertEqual(item['support_count'], 16)
        self.assertEqual(item['evidence']['checklist'], 'unassessed')
        self.restart()
        self.assertEqual(self.recall()[0]['evidence']['checklist'], 'unassessed')


if __name__ == '__main__':
    unittest.main()
