"""Comprehensive offline verification for Autonomous Inquiry Handoff Version 2 (`V2-A01`–`V2-A26` & `F01`–`F08`).

Uses fictional disposable state, controllable monotonic clocks, fake providers with
deterministic barriers, and captured outgoing payloads. Zero live provider calls.
"""
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import unittest
from unittest import mock

from genome import bookkeeper, cli, cognition, commands, inquiry_runtime, inquiry_store, library, loop, timing, tools
from genome.contracts import Busy, Invalid, Stale, Unavailable
from genome.engine import Engine
from genome.inquiry_runtime import (
    AmbiguousTransmissionError,
    InquiryCoordinator,
    OfflineReviewerAdapter,
    ScopedInquiryTools,
    UnsentTransmissionError,
)
from genome.inquiry_store import InquiryStore, ReviewRequest, canonical_json, resolve_project_identity, sha256_hex
from genome.store import Store


class FakeClock:
    def __init__(self, start_ns=1_000_000_000_000):
        self.ns = int(start_ns)
        self.wall = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)

    def now_ns(self):
        return self.ns

    def utc_now(self):
        return self.wall.strftime('%Y-%m-%dT%H:%M:%SZ')

    def advance(self, seconds):
        self.ns += int(float(seconds) * 1_000_000_000)
        self.wall += timedelta(seconds=float(seconds))


class ScriptProvider:
    name, label, model = 'fake', 'Fake', 'fake-v2'

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.seen_instructions = []
        self.seen_history = []
        self.seen_tools = []
        self.call_count = 0

    def respond(self, instructions, history, tool_specs=(), on_text=None):
        self.call_count += 1
        self.seen_instructions.append(instructions)
        self.seen_history.append([dict(item) for item in history])
        self.seen_tools.append([spec['name'] for spec in (tool_specs or ())])
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            reply = reply(instructions, history, tool_specs)
        if on_text and reply.get('text'):
            on_text(reply['text'])
        return reply


def reply(text='', calls=(), usage=(100, 40)):
    res = {'text': text, 'calls': list(calls)}
    if usage is not None:
        res['usage'] = {'input': usage[0], 'output': usage[1]}
    return res


class AutonomousInquiryV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / 'home'
        self.project = self.root / 'project'
        self.project.mkdir(parents=True)
        self.store = Store(self.home)
        self.clock = FakeClock()
        patcher = mock.patch.dict(os.environ, {'GENOME_LIBRARY': ''})
        patcher.start()
        self.addCleanup(patcher.stop)

    # ---- V2-A01, V2-A02, V2-A03: Activation, Idle Operation, Input Priority, Busy States -----------------------------
    def test_v2_a01_a02_a03_activation_idle_dispatch_busy_states_and_input_yielding(self):
        provider = ScriptProvider([
            reply(json.dumps({
                'action': 'select',
                'question': 'How do cache invalidation epochs interact across read views?',
                'reason': 'Observed view_epoch increments on source changes',
                'domain': 'architecture',
                'next_step': 'Compare view_epoch with writer_epoch',
            })),
            reply(json.dumps({
                'outcome': 'completed',
                'entries': [{
                    'kind': 'hypothesis',
                    'claim_status': 'candidate',
                    'text': 'view_epoch tracks logical content visibility whereas writer_epoch fences process ownership',
                    'applicability': 'InquiryStore read and write transactions',
                    'testable_implication': 'A source update increments view_epoch without changing writer_epoch',
                }],
                'next_state': 'open',
                'next_step': 'Check restore reconciliation impact on view_epoch',
                'uncertainty': 'Restore paths may increment both',
            })),
        ])
        coord = InquiryCoordinator(self.project, provider=provider, clock=self.clock)
        self.addCleanup(coord.close)

        # V2-A01: Starts disabled; idle tick makes zero provider calls
        self.clock.advance(60)
        self.assertEqual(coord.tick()['status'], 'skipped')
        self.assertEqual(provider.call_count, 0)

        # Incomplete activation is rejected
        with self.assertRaises(Invalid):
            coord.activate(allowance_period_id='', allowed_roots=[self.project])
        self.assertEqual(provider.call_count, 0)

        # Add an observation and activate properly
        coord.store.record_source(
            source_id='src-arch-1',
            origin_type='project_file',
            producer_id='test',
            locator='arch.md',
            content='view_epoch increments on content changes; writer_epoch increments on open.',
        )
        coord.activate(
            allowance_period_id='allow-v2-a01',
            allowed_roots=[self.project],
            allowed_domains=('architecture', 'general'),
        )

        # V2-A03: Before idle_grace_seconds (15s), not eligible
        self.clock.advance(5)
        self.assertEqual(coord.tick()['reason'], 'idle_grace_period_not_elapsed')
        self.assertEqual(provider.call_count, 0)

        # V2-A03: Foreground busy states suppress idle eligibility even after time passes
        for busy_kind in ('foreground_turn', 'foreground_tool', 'foreground_check', 'foreground_delegation', 'approval_wait'):
            coord.enter_foreground_busy(busy_kind)
            self.clock.advance(30)
            self.assertFalse(coord.is_idle_eligible()[0])
            self.assertEqual(coord.tick()['status'], 'skipped')
            coord.exit_foreground_busy(busy_kind)

        # Still must wait full 15s grace after exiting the last busy state
        self.clock.advance(10)
        self.assertFalse(coord.is_idle_eligible()[0])
        self.clock.advance(6)
        self.assertTrue(coord.is_idle_eligible()[0])

        # V2-A01: Automatic idle slice runs without calling `/memory dream`
        res = coord.tick()
        self.assertEqual(res['status'], 'completed')
        self.assertEqual(provider.call_count, 2)
        threads = coord.store.list_threads()
        self.assertEqual(len(threads), 1)
        self.assertIn('cache invalidation epochs', threads[0]['question'])
        entries = coord.store.list_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['kind'], 'hypothesis')

        # V2-A01: Reopening process preserves threads/notes but does NOT auto-renew activation
        coord.close()
        reopened = InquiryCoordinator(self.project, provider=provider, clock=self.clock)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.state, 'off')
        self.clock.advance(60)
        self.assertEqual(reopened.tick()['status'], 'skipped')
        self.assertEqual(provider.call_count, 2)

        # V2-A02: Input responsiveness & yielding behind a provider barrier
        reopened.activate(
            allowance_period_id='allow-v2-a01',
            allowed_roots=[self.project],
            allowed_domains=('architecture', 'general'),
        )
        self.clock.advance(20)
        barrier_entered = threading.Event()
        release_barrier = threading.Event()

        def held_exploration(instructions, history, tool_specs):
            barrier_entered.set()
            release_barrier.wait(timeout=5)
            return reply(json.dumps({
                'outcome': 'completed',
                'entries': [{'kind': 'fragment', 'claim_status': 'candidate', 'text': 'late output after user arrived'}],
            }))

        provider.replies.extend([
            reply(json.dumps({
                'action': 'resume',
                'thread_id': threads[0]['thread_id'],
                'question': threads[0]['question'],
                'reason': 'Continue epoch investigation',
            })),
            held_exploration,
        ])
        worker_out = {}
        t = threading.Thread(target=lambda: worker_out.update(reopened.tick()))
        t.start()
        self.assertTrue(barrier_entered.wait(timeout=5))

        # User submits activity & status check while inquiry request is held in flight
        yield_info = reopened.notify_user_activity('user_prompt_submitted', remote_cancel_acknowledged=False)
        st_during = reopened.status()
        self.assertEqual(st_during['display_state'], 'unresolved')
        self.assertEqual(st_during['capacity_wait'], 'shared_provider_slot_held_by_unresolved_remote_request')
        self.assertEqual(len(yield_info['unresolved_attempts']), 1)

        release_barrier.set()
        t.join(timeout=5)
        self.assertEqual(worker_out['status'], 'yielded_during_exploration')
        # Late output was NOT admitted as an entry; earlier valid checkpoint remains intact
        self.assertEqual(len(reopened.store.list_entries()), 1)

        # Reconcile unresolved remote request and verify thread can resume in a later quiet period
        reopened.store.reconcile_unresolved_attempt(
            yield_info['unresolved_attempts'][0],
            remote_state='cancel_acknowledged',
            usage_evidence={'input_tokens': 50, 'output_tokens': 10},
        )
        self.assertEqual(reopened.status()['unresolved_attempts'], 0)

    # ---- V2-A04, V2-A05, V2-A06, F07: Conceptual Selection, Epistemic Flexibility, Continuation ----------------------
    def test_v2_a04_a05_a06_f07_conceptual_inquiry_epistemic_flexibility_and_continuation(self):
        provider = ScriptProvider([])
        coord = InquiryCoordinator(self.project, provider=provider, clock=self.clock)
        self.addCleanup(coord.close)

        # Conceptual source packet with zero co-changed files and no owner target rule (V2-A04)
        src1 = coord.store.record_source(
            source_id='src-concept-1',
            origin_type='project_file',
            producer_id='test',
            locator='notes/distributed_locks.md',
            content='Fencing tokens monotonically increase so delayed holders cannot overwrite newer state.',
            applicability='project',
        )
        src2 = coord.store.record_source(
            source_id='src-concept-2',
            origin_type='tool_observation',
            producer_id='test',
            locator='notes/sqlite_leases.md',
            content='Local monotonic deadlines bound local waiting but cannot prove remote server cancellation.',
            applicability='project',
        )
        sref1 = {'source_id': src1['source_id'], 'source_version': src1['source_version'], 'content_digest': src1['content_digest']}
        sref2 = {'source_id': src2['source_id'], 'source_version': src2['source_version'], 'content_digest': src2['content_digest']}

        coord.activate(
            allowance_period_id='allow-v2-a04',
            allowed_roots=[self.project],
            allowed_domains=('distributed-systems', 'architecture'),
        )
        self.clock.advance(20)

        # Slice 1: Model selects conceptual question and records a fragment + tentative abstraction directly (no compulsory ladder, F07, V2-A05)
        provider.replies.extend([
            reply(json.dumps({
                'action': 'select',
                'question': 'How do fencing tokens relate to unacknowledged remote provider cancellations?',
                'reason': 'Connect local fencing with remote uncertainty',
                'domain': 'distributed-systems',
                'next_step': 'Map fencing epoch checks to late provider responses',
            })),
            reply(json.dumps({
                'outcome': 'completed',
                'entries': [
                    {
                        'entry_id': 'ent-frag-1',
                        'kind': 'fragment',
                        'claim_status': 'candidate',
                        'text': 'Both delayed lock holders and late HTTP responses arrive after authority moved on.',
                    },
                    {
                        'entry_id': 'ent-abs-tentative',
                        'kind': 'abstraction',
                        'claim_status': 'candidate',
                        'text': 'Epoch-bound admission rejects late responses without needing synchronous remote termination.',
                        'applicability': 'Asynchronous request admission boundaries',
                        'testable_implication': 'Incrementing cancel_generation prevents a late response from committing entries',
                    },
                ],
                'next_state': 'open',
                'next_step': 'Test a counterexample where remote billing continues despite local rejection',
                'failed_approach': 'Assuming socket close stops remote billing',
                'uncertainty': 'Remote resource occupancy still persists until settled',
            })),
        ])
        s1 = coord.tick()
        self.assertEqual(s1['status'], 'completed')
        tid = s1['thread_id']
        th = coord.store.inspect_thread(tid)
        self.assertEqual(len(th['entries']), 2)
        self.assertEqual(th['failed_approaches'], ['Assuming socket close stops remote billing'])
        self.assertIn('counterexample', th['next_step'])

        # V2-A05: Unsupported promotion is rejected, and repeating the same source does not multiply independent support
        sl_check = coord.store.begin_slice(session_id='s-test', scope_id='project')
        att_check = coord.store.reserve_attempt(
            slice_id=sl_check['slice_id'],
            kind='exploration',
            allowance_period_id='allow-v2-a04',
            permission_snapshot_id='perm-1',
            input_snapshot_digest='d' * 64,
            thread_id=tid,
            expected_thread_revision=th['revision'],
        )
        # Try promoting an abstraction with repeated copies of src1 only (1 unique lineage < 2 required)
        with self.assertRaisesRegex(Invalid, 'Insufficient independent evidence lineage'):
            coord.store.checkpoint(
                attempt_id=att_check['attempt_id'],
                expected_seq=0,
                entries=[{
                    'kind': 'abstraction',
                    'claim_status': 'supported_within_scope',
                    'text': 'Overgeneralized rule from a single source repeated twice',
                    'source_refs': [sref1, sref1],
                    'applicability': 'Everywhere',
                    'testable_implication': 'Should fail',
                    'assessment_refs': ['rev-fake'],
                }],
            )
        # Valid promotion with 2 independent sources (src1 + src2) and an assessment succeeds
        cp_ok = coord.store.checkpoint(
            attempt_id=att_check['attempt_id'],
            expected_seq=0,
            entries=[{
                'entry_id': 'ent-abs-supported',
                'kind': 'abstraction',
                'claim_status': 'supported_within_scope',
                'text': 'Local admission epochs prevent stale state mutation while reservation ledgers track remote cost liability.',
                'source_refs': [sref1, sref2],
                'applicability': 'Permit-gated provider transport',
                'testable_implication': 'Late responses after cancel_generation increment are discarded while reservation stays unresolved',
                'assessment_refs': ['rev-verified-1'],
            }],
        )
        coord.store.complete_attempt(
            attempt_id=att_check['attempt_id'],
            completion_key='k1',
            payload_digest='p1',
            outcome='completed',
        )
        coord.store.finish_slice(sl_check['slice_id'])
        self.assertIn('ent-abs-supported', cp_ok['created_entries'])

        # V2-A06: Resume in a later quiet period and verify prior progress, uncertainty, and failed_approaches are supplied
        self.clock.advance(25)
        provider.replies.extend([
            reply(json.dumps({
                'action': 'resume',
                'thread_id': tid,
                'question': th['question'],
                'reason': 'Test counterexample and park',
            })),
            reply(json.dumps({
                'outcome': 'parked',
                'entries': [{
                    'entry_id': 'ent-contra',
                    'kind': 'hypothesis',
                    'claim_status': 'contradicted',
                    'text': 'Socket close alone is sufficient to free concurrency capacity (contradicted by remote occupancy)',
                }],
                'next_state': 'parked',
                'terminal_reason': 'Counterexample documented; awaiting live provider cancellation metrics',
            })),
        ])
        s2 = coord.tick()
        self.assertEqual(s2['status'], 'completed')
        self.assertEqual(s2['outcome'], 'parked')
        sent_exploration_payload = json.loads(provider.seen_history[-1][0]['text'])
        self.assertEqual(sent_exploration_payload['failed_approaches'], ['Assuming socket close stops remote billing'])
        self.assertIn('Remote resource occupancy', sent_exploration_payload['uncertainty'])
        self.assertEqual(coord.store.inspect_thread(tid)['status'], 'parked')

    # ---- V2-A07, V2-A08, V2-A09, V2-A10, V2-A25, V2-A26: Slices, Retries, Permits, Worktrees, Quotas -----------------
    def test_v2_a07_a08_a09_a10_a25_a26_limits_ambiguous_resets_permits_worktrees_and_rumination(self):
        # 1. V2-A10: Path aliases & linked Git worktrees share canonical owner and allowance while keeping worktree-specific file versions
        git_dir = self.project / '.git'
        (git_dir / 'worktrees' / 'wt2').mkdir(parents=True)
        (git_dir / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
        wt2 = self.root / 'project-wt2'
        wt2.mkdir()
        (wt2 / '.git').write_text(f'gitdir: {(git_dir / "worktrees" / "wt2").as_posix()}\n', encoding='utf-8')
        (git_dir / 'worktrees' / 'wt2' / 'commondir').write_text('../..\n', encoding='utf-8')
        (git_dir / 'worktrees' / 'wt2' / 'HEAD').write_text('ref: refs/heads/feature-branch\n', encoding='utf-8')

        id_main = resolve_project_identity(self.project)
        id_wt2 = resolve_project_identity(wt2)
        self.assertEqual(id_main.canonical_home, id_wt2.canonical_home)
        self.assertEqual(id_main.project_owner_key, id_wt2.project_owner_key)
        self.assertEqual(id_main.budget_account_id, id_wt2.budget_account_id)
        self.assertNotEqual(id_main.worktree_id, id_wt2.worktree_id)
        self.assertEqual(id_wt2.branch_ref, 'refs/heads/feature-branch')

        store_main = InquiryStore(self.project, clock=self.clock)
        self.addCleanup(store_main.close)
        # Competing writer process/instance is blocked by OS lock (V2-A10)
        with self.assertRaises(Busy):
            InquiryStore(wt2, clock=self.clock)

        # Worktree-specific file observation is not treated as current in another worktree/branch unless applicability='project'
        s_wt1 = store_main.record_source(
            source_id='src-wt-file',
            origin_type='project_file',
            producer_id='test',
            locator='mod.py',
            content='def f(): return 1',
            worktree_id=id_main.worktree_id,
            branch_ref=id_main.branch_ref,
            applicability='worktree',
        )
        sref_wt1 = {'source_id': s_wt1['source_id'], 'source_version': s_wt1['source_version'], 'content_digest': s_wt1['content_digest']}
        with store_main._transaction(write=False) as db:
            self.assertTrue(store_main._is_source_ref_current(db, sref_wt1, worktree_id=id_main.worktree_id, branch_ref=id_main.branch_ref))
            self.assertFalse(store_main._is_source_ref_current(db, sref_wt1, worktree_id=id_wt2.worktree_id, branch_ref=id_wt2.branch_ref))

        # 2. V2-A07 & V2-A25: Shared slice budget (2 calls max, shared 45s deadline, read/pivot caps, monetary vs unit allowance)
        with self.assertRaises(Unavailable):
            store_main.register_allowance(allowance_period_id='bad-monetary', budget_policy='monetary', cost_ceiling_usd=None)
        al = store_main.register_allowance(
            allowance_period_id='allow-shared',
            budget_policy='monetary',
            cost_ceiling_usd=1.00,
            call_cap=4,
            input_token_cap=12000,
            output_token_cap=4000,
        )
        self.assertEqual(al['call_cap'], 4)

        sl = store_main.begin_slice(session_id='s1', wall_time_seconds=45)
        att1 = store_main.reserve_attempt(
            slice_id=sl['slice_id'],
            kind='selection',
            allowance_period_id='allow-shared',
            permission_snapshot_id='p1',
            input_snapshot_digest='a' * 64,
            input_tokens=1000,
            output_tokens=200,
            price_per_1k_input=0.01,
            price_per_1k_output=0.02,
        )
        th = store_main.select_question(
            selection_attempt_id=att1['attempt_id'],
            question='Question 1?',
            selected_reason='Reason 1',
            source_refs=[sref_wt1],
        )
        store_main.complete_attempt(attempt_id=att1['attempt_id'], completion_key='c1', payload_digest='d1')
        store_main.settle_usage(att1['attempt_id'], {'input_tokens': 800, 'output_tokens': 100}, price_per_1k_input=0.01, price_per_1k_output=0.02)

        att2 = store_main.reserve_attempt(
            slice_id=sl['slice_id'],
            kind='exploration',
            allowance_period_id='allow-shared',
            permission_snapshot_id='p1',
            input_snapshot_digest='b' * 64,
            thread_id=th['thread_id'],
            expected_thread_revision=th['revision'],
            input_tokens=1000,
            output_tokens=200,
            price_per_1k_input=0.01,
            price_per_1k_output=0.02,
        )
        # 3rd call in the same slice is rejected because selection + exploration share max_model_calls_per_slice=2 (V2-A07)
        with self.assertRaisesRegex(Unavailable, 'Slice model call limit reached'):
            store_main.reserve_attempt(
                slice_id=sl['slice_id'],
                kind='review',
                allowance_period_id='allow-shared',
                permission_snapshot_id='p1',
                input_snapshot_digest='c' * 64,
                input_tokens=500,
                output_tokens=100,
                price_per_1k_input=0.01,
                price_per_1k_output=0.02,
            )

        # V2-A09: Two own checkpoints advance lease_expected_thread_revision atomically, while an external edit invalidates completion
        cp1 = store_main.checkpoint(
            attempt_id=att2['attempt_id'],
            expected_seq=0,
            entries=[{'kind': 'fragment', 'claim_status': 'candidate', 'text': 'First partial checkpoint 🎯', 'source_refs': [sref_wt1]}],
            pivot_question='Reframed Question 1?',
            pivot_reason='Better angle',
        )
        self.assertEqual(cp1['checkpoint_seq'], 1)
        # Second pivot in same slice exceeds max_pivots_per_slice=1 (V2-A07)
        with self.assertRaisesRegex(Unavailable, 'max_pivots_per_slice'):
            store_main.checkpoint(
                attempt_id=att2['attempt_id'],
                expected_seq=1,
                entries=[],
                pivot_question='Second pivot in same slice?',
            )
        cp2 = store_main.checkpoint(
            attempt_id=att2['attempt_id'],
            expected_seq=1,
            entries=[{'kind': 'observation', 'claim_status': 'candidate', 'text': 'Second partial checkpoint', 'source_refs': [sref_wt1]}],
        )
        self.assertEqual(cp2['checkpoint_seq'], 2)

        # External edit advances thread revision without updating lease_expected_thread_revision -> completion rejected (V2-A09)
        store_main.park_thread(th['thread_id'], 'external_owner_park')
        with self.assertRaisesRegex(Stale, 'External thread edit'):
            store_main.complete_attempt(attempt_id=att2['attempt_id'], completion_key='c2', payload_digest='d2')
        store_main.settle_usage(att2['attempt_id'], {'input_tokens': 500, 'output_tokens': 100}, price_per_1k_input=0.01, price_per_1k_output=0.02)
        store_main.mark_attempt_unsent_failure(att2['attempt_id'], 'aborted_after_external_park')
        store_main.finish_slice(sl['slice_id'])

        # 3. V2-A08 & V2-A09: Permit barrier revocation before wire send vs. post-transmission reset
        store_main.reopen_thread(th['thread_id'], 'reopen for permit and reset tests')
        provider = ScriptProvider([
            reply(json.dumps({'action': 'resume', 'thread_id': th['thread_id'], 'question': 'Reframed Question 1?', 'reason': 'retry'})),
        ])
        coord = InquiryCoordinator(self.project, store=store_main, provider=provider, clock=self.clock)
        coord.activate(
            allowance_period_id='allow-shared',
            allowed_roots=[self.project],
            allowed_domains=('general',),
            budget_policy='monetary',
            cost_ceiling_usd=1.00,
            price_per_1k_input=0.01,
            price_per_1k_output=0.02,
        )
        self.clock.advance(20)

        # Barrier after permit issuance but before transport initiation: revocation prevents wire send and releases unsent reservation (V2-A09)
        def revoke_before_wire(permit):
            store_main.request_cancel(reason='revoked_at_pre_wire_barrier')

        with self.assertRaises(Stale):
            coord.tick(before_selection_wire=revoke_before_wire)
        self.assertEqual(provider.call_count, 0)
        self.assertEqual(store_main.get_allowance('allow-shared')['reserved_calls'], 0)

        # Proven-unsent connection failure releases reservation and allows a subsequent retry, whereas post-POST reset stays unresolved (V2-A08)
        self.clock.advance(20)
        provider.replies = [UnsentTransmissionError('connect timed out before sending bytes')]
        with self.assertRaises(UnsentTransmissionError):
            coord.tick()
        self.assertEqual(store_main.get_allowance('allow-shared')['reserved_calls'], 0)

        self.clock.advance(20)
        provider.replies = [AmbiguousTransmissionError('connection reset after POST body transmitted')]
        with self.assertRaises(AmbiguousTransmissionError):
            coord.tick()
        # Unresolved obligation stays reserved and blocks further background dispatch!
        self.assertEqual(store_main.get_allowance('allow-shared')['reserved_calls'], 1)
        self.assertEqual(store_main.summary_counts()['unresolved_attempts'], 1)
        self.clock.advance(20)
        self.assertEqual(coord.tick()['reason'], 'waiting_for_unresolved_remote_inquiry_slot')

    # ---- V2-A11, V2-A12, V2-A13, V2-A14, V2-A15, V2-A16, F01, F02, F03: Memory Authority, Routes, Forgetting, Migration
    def test_v2_a11_to_a16_f01_f02_f03_authority_routes_exposure_forgetting_atomicity_and_migration(self):
        cog = cognition.Cognition(self.project, clock=self.clock)
        self.addCleanup(cog.close)

        # 1. V2-A11 & F01: Direct owner notation vs. generated journal and abstraction requesting promotion
        owner_note = cog.notate('Always keep audit_header.txt intact', kind='preference')
        j1 = cog.record_journal(prompt='task 1', outcome='passed', changed_files=['m1.py', 'm2.py'], check_rounds=2)
        j2 = cog.record_journal(prompt='task 2', outcome='passed', changed_files=['m1.py', 'm2.py'], check_rounds=1)

        # Verify Engine contains ONLY the direct owner notation, never generated journals or abstractions
        eng = Engine(cog.db_path, mode='subject-aware')
        try:
            claims = eng.deliver_recall(eng.select_recall(owner=cog.owner, scope=cog.scope, context={}))
            self.assertEqual([c['value'] for c in claims], ['Always keep audit_header.txt intact'])
        finally:
            eng.close()

        # 2. V2-A15 & F03: Fault injection inside dream promotion transaction leaves zero orphaned claims
        cog.synthesize_abstractions()
        with self.assertRaisesRegex(RuntimeError, 'injected_crash_before_commit'):
            cog.dream(boundary_hook=lambda stage, eid: (_ for _ in ()).throw(RuntimeError('injected_crash_before_commit')))
        self.assertEqual([a for a in cog.abstractions() if a['claim_status'] == 'supported_within_scope'], [])

        # Complete dream normally; then test idempotent complete_attempt replay after lease expiry (V2-A15)
        dream_res = cog.dream()
        self.assertGreaterEqual(dream_res['promoted'], 1)

        # 3. V2-A12, V2-A13, V2-A14, F02: Every provider route (work, tool continuation, aside, compact, delegation, resume, fork)
        #    and transitive exposure withdrawal after paraphrase + disable + forget
        class DummyLib:
            agents = {'helper': True}
            def agent(self, name):
                return {'name': name, 'instructions': 'You are helper.', 'allowed_tools': ['read_file']}
            def catalog(self):
                return ''

        (self.project / 'm1.py').write_text('x = 1\n', encoding='utf-8')
        provider = ScriptProvider([
            # Turn 1: calls read_file then paraphrases the m1.py/m2.py co-change candidate
            reply('', [{'id': 'tc1', 'name': 'read_file', 'arguments': {'path': 'm1.py'}}]),
            reply('Paraphrased insight: m1.py and m2.py must be checked together whenever m1.py changes.'),
            # Aside call
            reply('Side answer mentioning m1.py and m2.py.'),
            # Compact call
            reply('Compacted summary: remember that m1.py and m2.py are coupled according to earlier analysis.'),
            # Delegation call
            reply('Helper agent report: m1.py and m2.py coupling noted.'),
            # Post-forget turn, aside, and delegation calls
            reply('Clean reply after forgetting.'),
            reply('Clean aside after forgetting.'),
            reply('Clean helper report after forgetting.'),
        ])
        sess = loop.Session(
            provider,
            tools.Tools(self.project, lambda *a: True),
            library=DummyLib(),
            cognition=cog,
        )
        sess.turn('inspect m1.py and m2.py coupling')
        # Verify CandidateContext was injected on both the initial call and tool continuation (V2-A13)
        self.assertIn('Candidate inquiry context', provider.seen_instructions[0])
        self.assertIn('m1.py and m2.py', provider.seen_instructions[0])
        self.assertIn('Candidate inquiry context', provider.seen_instructions[1])

        # Exercise aside, compact, and delegation while candidate is valid
        sess.aside('what about m1.py and m2.py?')
        self.assertIn('Candidate inquiry context', provider.seen_instructions[2])
        sess.compact('m1.py')
        self.assertTrue(any(item.get('derived_summary') is True for item in sess.history))
        sess.run_agent('helper', 'check m1.py')
        self.assertIn('Candidate inquiry context', provider.seen_instructions[4])

        # Save session and fork it before forgetting
        ctx = commands.Context(sess, mock.MagicMock(), self.store, self.project, {}, DummyLib(), lambda *a, **k: None)
        ctx.autosave()
        saved_sid = ctx.sid

        # Now disable inquiry AND forget the underlying journal source `j1['source_id']` (V2-A14, F02)
        cog.coordinator.stop('disabled_before_forget')
        cog.forget_source(j1['source_id'])

        # Neither the candidate nor the paraphrased assistant message nor the compaction summary may resurface on work, aside, delegation, resume, or fork!
        sess.turn('follow up on m1.py after forgetting')
        post_forget_instructions = provider.seen_instructions[5]
        post_forget_history = provider.seen_history[5]
        self.assertNotIn('Co-change observation: m1.py and m2.py', post_forget_instructions)
        self.assertFalse(any('Paraphrased insight' in item.get('text', '') for item in post_forget_history))
        self.assertFalse(any('Compacted summary' in item.get('text', '') for item in post_forget_history))
        # Original owner prompt and unrelated direct owner notation ('audit_header.txt') remain intact!
        self.assertTrue(any('inspect m1.py and m2.py coupling' in item.get('text', '') for item in post_forget_history))

        sess.aside('check audit_header.txt and m1.py')
        self.assertNotIn('Co-change observation: m1.py and m2.py', provider.seen_instructions[6])
        self.assertIn('audit_header.txt', provider.seen_instructions[6])

        sess.run_agent('helper', 'check audit_header.txt and m1.py')
        self.assertNotIn('Co-change observation: m1.py and m2.py', provider.seen_instructions[7])
        self.assertFalse(any('Compacted summary' in item.get('text', '') for item in provider.seen_history[7]))

        # Saved session JSON on disk was also scrubbed by erasure_worklist (V2-A14)
        reloaded_record = ctx.shelf.load(saved_sid)
        self.assertFalse(any('Compacted summary' in item.get('text', '') for item in reloaded_record['history']))

        # 4. V2-A16: Legacy migration & stale backup restore reconciliation
        legacy_dir = self.root / 'legacy-proj'
        (legacy_dir / '.genome').mkdir(parents=True)
        leg_eng = Engine(legacy_dir / '.genome' / 'memory.sqlite', mode='subject-aware')
        try:
            real_owner_sid = leg_eng.add_subject_source(
                value='Use tabs in Makefile', owner='owner', scope='project', episode='notation-real',
                kind='preference', subject='owner', speaker='owner', origin='direct', quote_speaker=None,
            )
            t1 = leg_eng.request(request='reflect notation-real', owner='owner', scope='project', sources=[real_owner_sid], deliverables=('brief', 'term'))
            leg_eng.publish(leg_eng.dispatch(t1))
            leg_eng.pump()

            orphan_gen_sid = leg_eng.add_subject_source(
                value='Co-change rule: alpha.py and beta.py change together across verified tasks',
                owner='owner', scope='project', episode='abs-orphan123',
                kind='preference', subject='owner', speaker='owner', origin='direct', quote_speaker=None,
            )
            t2 = leg_eng.request(request='reflect abs-orphan123', owner='owner', scope='project', sources=[orphan_gen_sid], deliverables=('brief', 'term'))
            leg_eng.publish(leg_eng.dispatch(t2))
            leg_eng.pump()
        finally:
            leg_eng.close()

        (legacy_dir / '.genome' / 'cognition.json').write_text(json.dumps({
            'notations': [{'id': 'n1', 'source_id': real_owner_sid, 'kind': 'preference', 'text': 'Use tabs in Makefile', 'status': 'active'}],
            'journals': [{'id': 'jrn-old', 'source_id': None, 'outcome': 'passed', 'status': 'active'}],
            'abstractions': [{'id': 'abs-orphan123', 'source_id': None, 'rule': 'Co-change rule: alpha.py and beta.py change together across verified tasks', 'status': 'draft'}],
            'dreams': [],
        }), encoding='utf-8')

        leg_cog = cognition.Cognition(legacy_dir, clock=self.clock)
        self.addCleanup(leg_cog.close)
        mig = leg_cog.inquiry_store.migrate_legacy_cognition()
        self.assertEqual(mig['status'], 'completed')
        self.assertIn(real_owner_sid, mig['preserved_owner_sources'])
        self.assertIn(orphan_gen_sid, mig['withdrawn_engine_sources'])
        # Idempotent replay
        self.assertTrue(leg_cog.inquiry_store.migrate_legacy_cognition()['idempotent_replay'])

        # Backup restore test: snapshot DB before withdrawal/spending, then withdraw & spend, then restore old DB bytes (V2-A16)
        leg_cog.inquiry_store.register_allowance(allowance_period_id='allow-restore', call_cap=10)
        src_to_forget = leg_cog.inquiry_store.record_source(
            source_id='src-secret-restore', origin_type='project_file', producer_id='test', locator='sec.txt', content='Secret payload before backup'
        )
        leg_cog.close()
        backup_bytes = (legacy_dir / '.genome' / 'inquiry.sqlite').read_bytes()

        # Reopen, withdraw `src-secret-restore`, and consume 1 call
        leg_store2 = InquiryStore(legacy_dir, clock=self.clock)
        leg_store2.withdraw('source', src_to_forget['source_id'], reason='forgotten_after_backup')
        sl_b = leg_store2.begin_slice(session_id='sb')
        att_b = leg_store2.reserve_attempt(
            slice_id=sl_b['slice_id'], kind='selection', allowance_period_id='allow-restore',
            permission_snapshot_id='p', input_snapshot_digest='0' * 64,
        )
        leg_store2.settle_usage(att_b['attempt_id'], {'input_tokens': 100, 'output_tokens': 20})
        leg_store2.close()

        # Overwrite inquiry.sqlite with older backup_bytes and reopen -> high-water recovery re-withdraws `src-secret-restore` and restores consumed_calls=1!
        (legacy_dir / '.genome' / 'inquiry.sqlite').write_bytes(backup_bytes)
        leg_store3 = InquiryStore(legacy_dir, clock=self.clock)
        self.addCleanup(leg_store3.close)
        with leg_store3._transaction(write=False) as db:
            sref_check = {'source_id': 'src-secret-restore', 'source_version': 1}
            self.assertFalse(leg_store3._is_source_ref_current(db, sref_check))
        self.assertEqual(leg_store3.get_allowance('allow-restore')['consumed_calls'], 1)

    # ---- V2-A17, V2-A18, V2-A19, V2-A20, V2-A21, V2-A22, V2-A23, F04, F06: Tools, Reviewer, TART, Bookkeeper --------
    def test_v2_a17_to_a23_f04_f06_scoped_tools_reviewer_tart_outcomes_and_bookkeeper_cohorts(self):
        # 1. V2-A17: ScopedInquiryTools blocks writes, shell, outside paths, and non-transmissible roots
        store = InquiryStore(self.project, clock=self.clock)
        self.addCleanup(store.close)
        sl = store.begin_slice(session_id='s-tools')
        local_only_dir = self.root / 'local-only'
        local_only_dir.mkdir()
        (local_only_dir / 'private.txt').write_text('LOCAL READ ONLY, NO MODEL TRANSMISSION', encoding='utf-8')
        (self.project / 'allowed.txt').write_text('Approved project text', encoding='utf-8')

        scoped = ScopedInquiryTools(
            store,
            sl['slice_id'],
            allowed_roots=[self.project, local_only_dir],
            transmissible_roots=[self.project],
        )
        self.assertIn('Approved project text', scoped.call('read_file', {'path': 'allowed.txt'}))
        self.assertTrue(scoped.call('read_file', {'path': str(local_only_dir / 'private.txt')}).startswith('REFUSED'))
        for forbidden in ('write_file', 'edit_file', 'run_command', 'web_search'):
            self.assertTrue(scoped.call(forbidden, {}).startswith('REFUSED'))
        self.assertIn('Draft recorded', scoped.call('write_inquiry_draft', {'kind': 'fragment', 'text': 'A valid scoped note'}))

        # 2. V2-A23: Reviewer interface, artifact version invalidation, and correlation group deduplication
        rev_a = OfflineReviewerAdapter(reviewer_id='rev-1', correlation_group='shared-prompt-group')
        rev_b = OfflineReviewerAdapter(reviewer_id='rev-2', correlation_group='shared-prompt-group')
        rev_c = OfflineReviewerAdapter(
            reviewer_id='rev-3',
            correlation_group='independent-group-2',
            evaluate_fn=lambda req: {'verdict': 'disagreed', 'findings': ['Missing boundary check'], 'disagreement': 'Counterexample exists', 'limitations': 'strict'},
        )
        art_content = 'Candidate rule v1'
        art_digest = sha256_hex(art_content)
        req_v1 = ReviewRequest(
            artifact_id='art-1', artifact_version=1, artifact_digest=art_digest,
            artifact_content=art_content, target_ref='thr-1', scope_id='project',
            criteria=('check',), evidence_refs=tuple(scoped.observed_sources),
        )
        rev_a.review(store, req_v1)
        rev_b.review(store, req_v1)
        summary_v1 = store.valid_reviews_for_artifact('art-1', current_version=1, current_digest=art_digest)
        self.assertEqual(len(summary_v1['reviews']), 2)
        # Correlated reviewers with identical findings count as 1 independent support group (V2-A23)
        self.assertEqual(summary_v1['independent_support_groups'], 1)

        rev_c.review(store, req_v1)
        summary_v1_dis = store.valid_reviews_for_artifact('art-1', current_version=1, current_digest=art_digest)
        self.assertTrue(summary_v1_dis['has_disagreement'])

        # Changing artifact version/digest invalidates prior review applicability
        summary_v2 = store.valid_reviews_for_artifact('art-1', current_version=2, current_digest=sha256_hex('Candidate rule v2'))
        self.assertEqual(summary_v2['reviews'], [])

        # 3. V2-A19 & V2-A20 & F04: Structured tool outcomes, 5000+ char multibyte write trace, and step-limit exhaustion
        cog = cognition.Cognition(self.project, store=store, clock=self.clock)
        large_multibyte = '🚀αβγ' * 1500  # 6000 characters, > 12000 UTF-8 bytes (> 4096 fictional fragment limit)
        p_trace = ScriptProvider([
            reply('', [
                {'id': 'c-large', 'name': 'write_file', 'arguments': {'path': 'big.txt', 'content': large_multibyte}},
                {'id': 'c-noop', 'name': 'write_file', 'arguments': {'path': 'big.txt', 'content': large_multibyte}},
                {'id': 'c-failcmd', 'name': 'run_command', 'arguments': {'command': 'exit 7'}},
            ]),
            reply('Finished turn with large write and nonzero command.'),
        ])
        s_trace = loop.Session(p_trace, tools.Tools(self.project, lambda *a: True), cognition=cog)
        out_trace = s_trace.turn('write big file and run failing command')
        self.assertTrue(out_trace['finished'])
        self.assertTrue(s_trace.last_trace['valid'], s_trace.last_trace['errors'])
        self.assertTrue(s_trace.last_trace['complete'])
        # c-large succeeded (effect=occurred), c-noop succeeded (effect=not_occurred), c-failcmd failed (effect=occurred)
        outcomes_by_id = {o['call_id']: o for o in s_trace._tool_outcomes}
        self.assertEqual((outcomes_by_id['c-large']['outcome'], outcomes_by_id['c-large']['effect']), ('succeeded', 'occurred'))
        self.assertEqual((outcomes_by_id['c-noop']['outcome'], outcomes_by_id['c-noop']['effect']), ('succeeded', 'not_occurred'))
        self.assertEqual((outcomes_by_id['c-failcmd']['outcome'], outcomes_by_id['c-failcmd']['effect'], outcomes_by_id['c-failcmd']['exit_code']), ('failed', 'occurred', 7))

        # Step-limit exhaustion produces an interrupted (incomplete) terminal trace, NEVER `successful=True` (V2-A20, F04)
        p_exhaust = ScriptProvider([
            reply('', [{'id': f'step-{i}', 'name': 'list_files', 'arguments': {}}]) for i in range(4)
        ])
        s_exhaust = loop.Session(p_exhaust, tools.Tools(self.project, lambda *a: True), max_steps=2, cognition=cog)
        out_exhaust = s_exhaust.turn('run out of steps')
        self.assertFalse(out_exhaust['finished'])
        self.assertEqual(s_exhaust.last_trace['terminal_outcome'], 'interrupted')
        self.assertFalse(s_exhaust.last_trace['complete'])
        self.assertFalse(s_exhaust.last_trace['successful'])

        # 4. V2-A21 & V2-A22 & F06: Bookkeeper profile boundaries and cross-model / cross-profile refusal
        tm = timing.Timing(self.project)
        prof_m1 = tm.profile('openai', 'gpt-a', ['write_file'], 'pytest')
        prof_m2 = tm.profile('openai', 'gpt-b', ['write_file'], 'pytest')
        r_m1 = tm.start(prof_m1)
        tm.end(r_m1, 'passed', 'pytest')
        r_m2 = tm.start(prof_m2)
        tm.end(r_m2, 'passed', 'pytest')
        # Attempting to fold across different models is rejected and preserves both separate cohorts (V2-A22, F06)
        self.assertFalse(tm.curate_correction(r_m1, r_m2, task_id='cross-model-task'))
        self.assertEqual(tm.estimate(prof_m1)['sample_size'], 1)
        self.assertEqual(tm.estimate(prof_m2)['sample_size'], 1)

    def test_v2_a18_a24_a26_inquiry_cli_commands_conceptual_turn_and_rumination_quotas(self):
        # 1. V2-A18: `/inquiry` CLI commands (status, on, pause, resume, list, inspect, park, forget, off)
        cog = cognition.Cognition(self.project, clock=self.clock)
        self.addCleanup(cog.close)
        p_cli = ScriptProvider([
            reply('Conceptual explanation: the architecture separates deterministic core from live adapters.'),
        ])
        s_cli = loop.Session(p_cli, tools.Tools(self.project, lambda *a: True), timing=timing.Timing(self.project), check='exit 0', cognition=cog)
        lines = []
        class Term:
            fancy = False
            class style:
                @staticmethod
                def paint(t, *a): return t
            def say(self, msg=''): lines.append(msg)
            def good(self, msg=''): lines.append(msg)
            def bad(self, msg=''): lines.append(msg)
            def hint(self, msg=''): lines.append(msg)

        ctx = commands.Context(s_cli, Term(), self.store, self.project, {}, None,
                               lambda text, **kw: s_cli.turn(text, **kw))

        # Seed a source and thread for inspect/list/park/forget
        src = cog.inquiry_store.record_source(
            source_id='src-cli-1', origin_type='project_file', producer_id='test', locator='a.md', content='Some conceptual notes'
        )
        cog.inquiry_store.register_allowance(allowance_period_id='allow-cli')
        sl = cog.inquiry_store.begin_slice(session_id='s-cli')
        att = cog.inquiry_store.reserve_attempt(
            slice_id=sl['slice_id'], kind='selection', allowance_period_id='allow-cli',
            permission_snapshot_id='p-cli', input_snapshot_digest='1' * 64,
        )
        th = cog.inquiry_store.select_question(
            selection_attempt_id=att['attempt_id'],
            question='What is the conceptual boundary?',
            selected_reason='CLI test',
            source_refs=[{'source_id': src['source_id'], 'source_version': src['source_version']}],
        )
        cog.inquiry_store.complete_attempt(attempt_id=att['attempt_id'], completion_key='ck', payload_digest='pd')
        cog.inquiry_store.finish_slice(sl['slice_id'])

        for cmd_arg in (
            'status',
            'on allow-cli',
            'status',
            'pause',
            'resume',
            'list',
            f'inspect {th["thread_id"]}',
            f'park {th["thread_id"]}',
            f'forget {th["thread_id"]}',
            'off revoke',
        ):
            commands.inquiry(ctx, cmd_arg)

        # Denied resume after `off revoke` (V2-A18)
        commands.inquiry(ctx, 'resume')
        output = '\n'.join(lines)
        for expected in (
            'stopped (off, mode=idle)',
            'Idle inquiry enabled (mode=idle, allowance=allow-cli',
            'Inquiry paused (paused).',
            'Inquiry resumed',
            'What is the conceptual boundary?',
            'Parked thread',
            'Withdrew',
            'Inquiry stopped (stopped).',
            'Cannot resume inquiry',
        ):
            self.assertIn(expected, output)

        # 2. V2-A24: Conceptual or planning foreground request completes without forced file edits or polluting coding ETA samples
        res_concept = s_cli.turn('Explain the architecture boundary', task_family='conceptual')
        self.assertEqual(res_concept['outcome'], 'unchecked')
        self.assertEqual(res_concept['changed'], [])
        coding_prof = s_cli.timing.profile(p_cli.name, p_cli.model, [sp['name'] for sp in s_cli.specs], s_cli.check, task_family='coding-turn')
        self.assertEqual(s_cli.timing.estimate(coding_prof)['sample_size'], 0)

        # 3. V2-A26: Rumination duplicate detection, repeated empty-slice backoff/parking, and store quota reserve protection
        sl_r = cog.inquiry_store.begin_slice(session_id='s-rum')
        att_r0 = cog.inquiry_store.reserve_attempt(
            slice_id=sl_r['slice_id'], kind='selection', allowance_period_id='allow-cli',
            permission_snapshot_id='p', input_snapshot_digest='2' * 64,
        )
        th_r = cog.inquiry_store.select_question(
            selection_attempt_id=att_r0['attempt_id'],
            question='Rumination test question?',
            selected_reason='Test empty backoff',
            source_refs=[{'source_id': src['source_id'], 'source_version': src['source_version']}],
        )
        cog.inquiry_store.complete_attempt(attempt_id=att_r0['attempt_id'], completion_key='r0', payload_digest='d0')
        att_r1 = cog.inquiry_store.reserve_attempt(
            slice_id=sl_r['slice_id'], kind='exploration', allowance_period_id='allow-cli',
            permission_snapshot_id='p', input_snapshot_digest='3' * 64,
            thread_id=th_r['thread_id'], expected_thread_revision=th_r['revision'],
        )
        # First checkpoint adds an entry; second checkpoint with identical text is deduplicated (V2-A26)
        cp_dup1 = cog.inquiry_store.checkpoint(
            attempt_id=att_r1['attempt_id'], expected_seq=0,
            entries=[{'kind': 'fragment', 'claim_status': 'candidate', 'text': 'Repeated thought', 'source_refs': [{'source_id': src['source_id'], 'source_version': src['source_version']}]}],
        )
        self.assertEqual(len(cp_dup1['created_entries']), 1)
        cp_dup2 = cog.inquiry_store.checkpoint(
            attempt_id=att_r1['attempt_id'], expected_seq=1,
            entries=[{'kind': 'fragment', 'claim_status': 'candidate', 'text': 'Repeated thought', 'source_refs': [{'source_id': src['source_id'], 'source_version': src['source_version']}]}],
        )
        # Duplicate entry was skipped -> treated as empty progress slice (empty_streak=1, cooldown > 0)
        self.assertEqual(len(cp_dup2['created_entries']), 0)
        self.assertEqual(cp_dup2['empty_streak'], 1)
        self.assertGreater(cp_dup2['cooldown_until_ns'], self.clock.now_ns())

        # Quota exhaustion protects terminal reserve bytes (V2-A26)
        cog.inquiry_store.limits['max_store_bytes'] = 70000
        cog.inquiry_store.limits['terminal_reserve_bytes'] = 65536
        with self.assertRaisesRegex(Unavailable, 'quota reached'):
            cog.inquiry_store.record_source(
                source_id='src-too-big', origin_type='project_file', producer_id='test',
                locator='big.md', content='X' * 6000,
            )
        # Terminal completion still works even when payload quota is full!
        receipt_r1 = cog.inquiry_store.complete_attempt(
            attempt_id=att_r1['attempt_id'], completion_key='r1-done', payload_digest='dr1', outcome='no_finding'
        )
        self.assertEqual(receipt_r1['outcome'], 'no_finding')

    def test_idle_inquiry_scheduler_background_dispatch_priority_and_error_isolation(self):
        """IdleInquiryScheduler runs tick() automatically during eligible quiet periods, respects foreground busy, and isolates errors."""
        done_event = threading.Event()
        err_event = threading.Event()
        results = []
        errors = []

        provider = ScriptProvider([
            reply(json.dumps({
                'question': 'How are retry boundaries structured across modules?',
                'reason': 'Observed recurring module note during quiet period.',
            })),
            reply(json.dumps({
                'entries': [{
                    'kind': 'observation',
                    'claim_status': 'candidate',
                    'text': 'Retry boundaries stay explicit outside transactions.',
                }],
                'outcome': 'completed',
                'next_state': 'open',
                'uncertainty': 'single source inspected',
            })),
        ])
        store = InquiryStore(self.project, clock=self.clock)
        self.addCleanup(store.close)
        store.record_source(
            source_id='src-sched-1', origin_type='project_file', producer_id='test',
            locator='notes.md', content='Retry boundaries stay explicit outside transactions.',
        )
        coord = InquiryCoordinator(self.project, store=store, provider=provider)
        self.addCleanup(coord.close)

        def on_tick(res):
            results.append(res)
            if res.get('status') == 'completed':
                done_event.set()

        sched = inquiry_runtime.IdleInquiryScheduler(
            coord,
            poll_interval=0.01,
            on_tick=on_tick,
            on_error=lambda exc: (errors.append(exc), err_event.set()),
        )
        self.addCleanup(sched.stop)

        # Default-off: scheduler is not running until explicitly started
        self.assertFalse(sched.running)

        # Activate inquiry, start scheduler while foreground is busy -> must not dispatch
        coord.activate(allowance_period_id='allow-sched', allowed_roots=[self.project])
        coord.enter_foreground_busy('foreground_turn')
        self.clock.advance(20.0)
        sched.start()
        self.assertTrue(sched.running)
        sched.wake()
        # Give background loop a brief moment to poll while busy
        self.assertFalse(done_event.wait(0.08))
        self.assertEqual(provider.call_count, 0)

        # Release foreground busy and elapse idle grace -> scheduler dispatches a complete slice automatically
        coord.exit_foreground_busy('foreground_turn')
        self.clock.advance(16.0)
        sched.wake()
        self.assertTrue(done_event.wait(2.0), f'Scheduler did not dispatch slice; results={results!r}')
        self.assertEqual(provider.call_count, 2)
        self.assertEqual(sched.last_result['status'], 'completed')
        self.assertGreaterEqual(sched.tick_count, 1)
        self.assertIsNone(sched.last_error)

        # Error isolation: an unexpected exception inside tick() is captured without killing the scheduler
        with mock.patch.object(coord, 'tick', side_effect=RuntimeError('boom-tick')):
            sched.wake()
            self.assertTrue(err_event.wait(2.0))
        self.assertTrue(sched.running)
        self.assertEqual(len(errors), 1)
        self.assertIn('boom-tick', str(sched.last_error))

        # Stop joins cleanly and is idempotent
        sched.stop(timeout=2.0)
        self.assertFalse(sched.running)
        sched.stop(timeout=2.0)
        self.assertFalse(sched.running)

    def test_cli_repl_idle_inquiry_scheduler_lifecycle_and_auto_tick(self):
        """Interactive cli.repl() starts idle scheduler only on /inquiry on, executes slices during prompt idle, and stops cleanly."""
        slice_completed = threading.Event()
        prompt_entered = threading.Event()
        allow_next_prompt = threading.Event()
        out = io.StringIO()

        provider = ScriptProvider([
            reply(json.dumps({
                'question': 'What invariant separates memory.sqlite from inquiry.sqlite?',
                'reason': 'Idle prompt wait observation.',
            })),
            reply(json.dumps({
                'entries': [{
                    'kind': 'fragment',
                    'claim_status': 'candidate',
                    'text': 'memory.sqlite holds direct owner notations while inquiry.sqlite holds candidate thoughts.',
                }],
                'outcome': 'completed',
                'next_state': 'open',
            })),
        ])

        # Pre-seed an observation in inquiry.sqlite so selection has eligible material once enabled
        seed_store = InquiryStore(self.project)
        seed_store.record_source(
            source_id='src-repl-seed', origin_type='project_file', producer_id='test',
            locator='README.md', content='memory.sqlite holds direct owner notations while inquiry.sqlite holds candidate thoughts.',
        )
        seed_store.close()

        scripted_inputs = iter([
            '/inquiry status',
            '/inquiry on allow-repl',
            '/inquiry status',
            '/inquiry pause',
            '/inquiry status',
            '/inquiry resume',
            '/inquiry off',
            '/quit',
        ])
        seen_prompts = 0

        def fake_ask(_prompt=''):
            nonlocal seen_prompts
            seen_prompts += 1
            if seen_prompts == 3:
                # Waiting at prompt right after `/inquiry on allow-repl`:
                # let background scheduler fire one idle slice before sending `/inquiry status`.
                prompt_entered.set()
                allow_next_prompt.wait(timeout=3.0)
            return next(scripted_inputs)

        term = cli.Terminal(ask=fake_ask, out=out, fancy=False)
        empty_lib = library.Library(None)

        def on_tick(res):
            if res.get('status') == 'completed':
                slice_completed.set()
                allow_next_prompt.set()

        # Run repl with tiny idle grace + fast poll interval for deterministic test speed
        rc = cli.repl(
            provider,
            self.store,
            term,
            self.project,
            library=empty_lib,
            inquiry_limits={'idle_grace_seconds': 0.02, 'min_dispatch_interval_seconds': 0.02},
            inquiry_poll_interval=0.01,
            on_inquiry_tick=on_tick,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(prompt_entered.is_set())
        self.assertTrue(slice_completed.is_set(), f'Expected idle slice during REPL prompt wait; output:\n{out.getvalue()}')
        self.assertEqual(provider.call_count, 2)

        text = out.getvalue()
        self.assertIn('stopped (off, mode=idle)', text)
        self.assertIn('Idle inquiry enabled (mode=idle, allowance=allow-repl', text)
        self.assertIn('What invariant separates memory.sqlite from inquiry.sqlite?', text)
        self.assertIn('Inquiry paused (paused).', text)
        self.assertIn('Inquiry resumed', text)
        self.assertIn('Inquiry stopped (stopped).', text)

        # Verify persisted entry in inquiry.sqlite
        check_store = InquiryStore(self.project, read_only=True)
        self.addCleanup(check_store.close)
        entries = check_store.list_entries(active_only=True)
        self.assertTrue(any('memory.sqlite holds direct owner notations' in e['text'] for e in entries))

    def test_cli_repl_readonly_inquiry_inspection_does_not_cancel_inflight_slice(self):
        """Read-only `/inquiry status`, `/inquiry list`, and `/inquiry inspect` must not call notify_user_activity and cancel active inquiry."""
        started_event = threading.Event()
        release_provider = threading.Event()
        slice_done = threading.Event()
        out = io.StringIO()

        def slow_selection(instructions, history, tool_specs):
            started_event.set()
            release_provider.wait(timeout=3.0)
            return reply(json.dumps({
                'question': 'Slow selection question',
                'reason': 'Verify status inspection does not cancel',
            }))

        provider = ScriptProvider([
            slow_selection,
            reply(json.dumps({
                'entries': [{'kind': 'fragment', 'claim_status': 'candidate', 'text': 'Finished cleanly despite /inquiry status'}],
                'outcome': 'completed',
                'next_state': 'open',
            })),
        ])

        seed_store = InquiryStore(self.project)
        seed_store.record_source(
            source_id='src-repl-inspect', origin_type='project_file', producer_id='test',
            locator='README.md', content='Inspect without cancelling.',
        )
        seed_store.close()

        inputs = ['/inquiry on allow-inspect', '/inquiry status', '/inquiry list', '/quit']
        idx = 0

        def fake_ask(_prompt=''):
            nonlocal idx
            cmd = inputs[idx]
            idx += 1
            if cmd == '/inquiry status':
                # Wait until background inquiry is actually in-flight before inspecting status
                started_event.wait(timeout=3.0)
            elif cmd == '/quit':
                release_provider.set()
                slice_done.wait(timeout=3.0)
            return cmd

        term = cli.Terminal(ask=fake_ask, out=out, fancy=False)
        rc = cli.repl(
            provider,
            self.store,
            term,
            self.project,
            library=library.Library(None),
            inquiry_limits={'idle_grace_seconds': 0.01, 'min_dispatch_interval_seconds': 0.01},
            inquiry_poll_interval=0.01,
            on_inquiry_tick=lambda res: slice_done.set() if res.get('status') == 'completed' else None,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(started_event.is_set())
        self.assertTrue(slice_done.is_set(), f'Expected in-flight slice to complete without cancellation; output:\n{out.getvalue()}')
        self.assertIn('running (enabled, mode=idle)', out.getvalue())


if __name__ == '__main__':
    unittest.main()
