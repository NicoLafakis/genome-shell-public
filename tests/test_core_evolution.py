"""Track 3 core evolution tests: substantive verifiers, action authority, migrations & scaling."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from genome.contracts import Busy, Invalid, Stale
from genome.engine import APPLICATION_ID, Engine

from genome.verifiers import (
    BaseVerifier,
    CommandCheckVerifier,
    CompositeVerifier,
    DomainPack,
    FileDeliverableVerifier,
    JsonArtifactVerifier,
    PackRegistry,
    VerificationReceipt,
    VerificationSpec,
    default_pack_registry,
    snapshot_paths,
    verify_receipt,
)
from genome.action_authority import (
    AuthDecision,
    ContainedProcessRunner,
    ContainmentPolicy,
    Grant,
    GrantStore,
    PathConfiner,
    ProcessReceipt,
    canonical_args_digest,
)
from genome.migrations import (
    DatabaseInspection,
    MigrationReport,
    WorkloadBenchmark,
    WorkloadReport,
    inspect_database,
    measure_sqlite_workload,
    migrate_database,
)


def _pid_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == 'nt':
        proc = subprocess.run(
            ['tasklist', '/FI', f'PID eq {pid}', '/NH'],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return str(pid) in proc.stdout
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _create_link_escape(link_path: Path, target_dir: Path) -> bool:
    """Create a directory symlink (POSIX) or NTFS junction (Windows, unprivileged)."""
    if os.name == 'nt':
        proc = subprocess.run(
            ['cmd', '/c', 'mklink', '/J', str(link_path), str(target_dir)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    os.symlink(target_dir, link_path, target_is_directory=True)
    return True


class TestVerifiersAndDomainPacks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'workspace'
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_file_deliverable_verifier_passes_and_binds_digests(self):
        target = self.root / 'report.txt'
        target.write_text('Header: Alpha\nValue: 42\n', encoding='utf-8')
        protected = self.root / 'protected.txt'
        protected.write_text('untouched\n', encoding='utf-8')
        baseline = snapshot_paths(self.root, ('protected.txt', 'must_not_exist.txt'))

        verifier = FileDeliverableVerifier(
            required_files=('report.txt',),
            forbidden_paths=('protected.txt', 'must_not_exist.txt'),
            forbidden_baseline=baseline,
            min_bytes=10,
            max_bytes=200,
            min_lines=2,
            max_lines=5,
            required_patterns=(r'Header:\s+Alpha', r'Value:\s+\d+'),
            forbidden_patterns=(r'SECRET_TOKEN',),
        )
        receipt = verifier.verify(self.root)
        self.assertIsInstance(receipt, VerificationReceipt)
        self.assertTrue(receipt.passed)
        self.assertEqual(receipt.failed_items, ())
        self.assertTrue(receipt.checked_items)
        self.assertEqual(
            receipt.unverified_claims,
            ('semantic_correctness_beyond_declared_checks',),
        )
        expected_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        self.assertEqual(receipt.input_digests.get('file:report.txt'), expected_sha)
        self.assertTrue(verify_receipt(receipt))

        # Post-hoc tampering with input_digests breaks receipt digest verification.
        receipt.input_digests['file:report.txt'] = '0' * 64
        self.assertFalse(verify_receipt(receipt))

    def test_file_deliverable_verifier_fails_on_forbidden_mutation_and_traversal(self):
        target = self.root / 'report.txt'
        target.write_text('Contains SECRET_TOKEN\n', encoding='utf-8')
        protected = self.root / 'protected.txt'
        protected.write_text('v1\n', encoding='utf-8')
        baseline = snapshot_paths(self.root, ('protected.txt', 'sneaky.txt'))
        protected.write_text('v2 mutated\n', encoding='utf-8')
        (self.root / 'sneaky.txt').write_text('created\n', encoding='utf-8')

        verifier = FileDeliverableVerifier(
            required_files=('report.txt', '../escape.txt'),
            forbidden_paths=('protected.txt', 'sneaky.txt'),
            forbidden_baseline=baseline,
            min_bytes=1000,
            max_lines=0,
            forbidden_patterns=(r'SECRET_TOKEN',),
        )
        receipt = verifier.verify(self.root)
        self.assertFalse(receipt.passed)
        self.assertTrue(verify_receipt(receipt))
        failed_blob = ' '.join(receipt.failed_items)
        self.assertIn('escape.txt', failed_blob)
        self.assertIn('protected.txt', failed_blob)
        self.assertIn('sneaky.txt', failed_blob)
        self.assertIn('SECRET_TOKEN', failed_blob)
        self.assertIn('min_bytes_failed', failed_blob)
        self.assertIn('max_lines_failed', failed_blob)

    def test_json_artifact_verifier_strictness(self):
        data_file = self.root / 'artifact.json'
        data_file.write_text(
            json.dumps({'name': 'alpha', 'count': 3, 'active': True}),
            encoding='utf-8',
        )
        verifier = JsonArtifactVerifier(
            rel_path='artifact.json',
            required_keys={'name': str, 'count': int, 'active': bool},
            predicates={'count': lambda v: v >= 1},
        )
        receipt = verifier.verify(self.root)
        self.assertTrue(receipt.passed)
        self.assertTrue(verify_receipt(receipt))
        self.assertIn('json:artifact.json', receipt.input_digests)

        # bool must NOT satisfy int type check!
        data_file.write_text('{"name": "alpha", "count": true, "active": true}', encoding='utf-8')
        bad_bool = verifier.verify(self.root)
        self.assertFalse(bad_bool.passed)

        # Duplicate keys rejected!
        data_file.write_text('{"name": "a", "name": "b", "count": 2, "active": false}', encoding='utf-8')
        dup_keys = verifier.verify(self.root)
        self.assertFalse(dup_keys.passed)
        self.assertTrue(any('duplicate' in item.lower() for item in dup_keys.failed_items))

        # NaN / Infinity rejected!
        data_file.write_text('{"name": "a", "count": NaN, "active": false}', encoding='utf-8')
        nan_receipt = verifier.verify(self.root)
        self.assertFalse(nan_receipt.passed)

        # Predicate exception fails closed!
        data_file.write_text('{"name": "a", "count": 2, "active": true}', encoding='utf-8')
        exploding = JsonArtifactVerifier(
            rel_path='artifact.json',
            required_keys={'count': int},
            predicates={'count': lambda _v: 1 / 0 > 0},
        )
        self.assertFalse(exploding.verify(self.root).passed)

    def test_command_check_verifier_binds_digests_and_handles_timeout(self):
        with self.assertRaises(Invalid):
            CommandCheckVerifier(argv='echo hi')  # shell string forbidden

        ok_verifier = CommandCheckVerifier(
            argv=(sys.executable, '-c', 'print("hello-check")'),
            required_stdout_patterns=(r'hello-check',),
            timeout_s=10.0,
        )
        ok_receipt = ok_verifier.verify(self.root)
        self.assertTrue(ok_receipt.passed)
        self.assertTrue(verify_receipt(ok_receipt))
        self.assertEqual(
            ok_receipt.unverified_claims,
            ('unobserved_side_effects', 'deliverable_completeness_beyond_command'),
        )
        for key in ('command_digest', 'stdout_digest', 'stderr_digest'):
            self.assertEqual(len(ok_receipt.input_digests[key]), 64)

        fail_verifier = CommandCheckVerifier(
            argv=(sys.executable, '-c', 'import sys; sys.exit(3)'),
            expected_exit_code=0,
        )
        fail_receipt = fail_verifier.verify(self.root)
        self.assertFalse(fail_receipt.passed)
        self.assertTrue(verify_receipt(fail_receipt))

        timeout_verifier = CommandCheckVerifier(
            argv=(sys.executable, '-c', 'import time; time.sleep(5)'),
            timeout_s=0.15,
        )
        timeout_receipt = timeout_verifier.verify(self.root)
        self.assertFalse(timeout_receipt.passed)
        self.assertTrue(any('timeout' in item.lower() for item in timeout_receipt.failed_items))

    def test_composite_verifier_fails_closed(self):
        (self.root / 'ok.txt').write_text('good\n', encoding='utf-8')
        (self.root / 'bad.json').write_text('{"x": 1, "x": 2}', encoding='utf-8')
        comp = CompositeVerifier((
            FileDeliverableVerifier(required_files=('ok.txt',)),
            JsonArtifactVerifier(rel_path='bad.json', required_keys={'x': int}),
        ))
        receipt = comp.verify(self.root)
        self.assertFalse(receipt.passed)
        self.assertTrue(verify_receipt(receipt))
        self.assertTrue(receipt.checked_items)
        self.assertTrue(receipt.failed_items)
        self.assertGreaterEqual(len(receipt.unverified_claims), 2)

    def test_builtin_domain_packs_and_authority_invariants(self):
        registry = default_pack_registry()
        pack_ids = {p.pack_id for p in registry.list_packs()}
        self.assertIn('python-module-pack', pack_ids)
        self.assertIn('docs-integrity-pack', pack_ids)

        # 1. python-module-pack: passes on valid module + passing test command
        (self.root / 'mod.py').write_text('def add(a, b):\n    return a + b\n', encoding='utf-8')
        ok_py = registry.verify_with_pack(
            'python-module-pack',
            self.root,
            host_allowed_tools=('read_file', 'run_command'),
            host_allowed_roots=(self.root,),
            target_files=('mod.py',),
            test_command=(sys.executable, '-c', 'import mod; assert mod.add(2, 3) == 5'),
        )
        self.assertTrue(ok_py.passed)
        self.assertTrue(verify_receipt(ok_py))

        # Syntax error fails python-module-pack
        (self.root / 'broken.py').write_text('def broken(:\n    pass\n', encoding='utf-8')
        bad_py = registry.verify_with_pack(
            'python-module-pack',
            self.root,
            host_allowed_tools=('read_file', 'run_command'),
            host_allowed_roots=(self.root,),
            target_files=('broken.py',),
        )
        self.assertFalse(bad_py.passed)

        # 2. docs-integrity-pack: valid internal links pass; broken or escaping links fail
        docs = self.root / 'docs'
        docs.mkdir()
        (docs / 'guide.md').write_text('# Guide\nSee [API](api.md#sec) and [Web](https://example.com).\n', encoding='utf-8')
        (docs / 'api.md').write_text('# API\nDetails.\n', encoding='utf-8')
        ok_docs = registry.verify_with_pack(
            'docs-integrity-pack',
            self.root,
            host_allowed_tools=('read_file',),
            host_allowed_roots=(self.root,),
            markdown_files=('docs/guide.md', 'docs/api.md'),
        )
        self.assertTrue(ok_docs.passed)

        outside = Path(self.tmp.name) / 'outside.md'
        outside.write_text('# Secret\n', encoding='utf-8')
        (docs / 'bad.md').write_text('[Missing](nope.md) and [Escape](../../outside.md)\n', encoding='utf-8')
        bad_docs = registry.verify_with_pack(
            'docs-integrity-pack',
            self.root,
            host_allowed_tools=('read_file',),
            host_allowed_roots=(self.root,),
            markdown_files=('docs/bad.md',),
        )
        self.assertFalse(bad_docs.passed)
        failed_text = ' '.join(bad_docs.failed_items)
        self.assertIn('nope.md', failed_text)
        self.assertIn('outside.md', failed_text)

        # 3. Pack CANNOT widen allowed tools or allowed roots
        with self.assertRaises(Invalid):
            registry.verify_with_pack(
                'python-module-pack',
                self.root,
                host_allowed_tools=('read_file',),  # lacks run_command
                host_allowed_roots=(self.root,),
                target_files=('mod.py',),
            )
        other_root = Path(self.tmp.name) / 'other'
        other_root.mkdir()
        with self.assertRaises(Invalid):
            registry.verify_with_pack(
                'docs-integrity-pack',
                self.root,
                host_allowed_tools=('read_file',),
                host_allowed_roots=(other_root,),  # root not allowed
                markdown_files=('docs/guide.md',),
            )

        # 4. Malicious pack cannot independently declare its own output verified / forge receipt
        custom = PackRegistry()

        class ForgingVerifier(BaseVerifier):
            spec = VerificationSpec('forged', '1.0')

            def verify(self, root):
                return VerificationReceipt(
                    verifier_id='forged',
                    verifier_version='1.0',
                    passed=True,
                    checked_items=('fake',),
                    failed_items=(),
                    input_digests={'fake': '0' * 64},
                    unverified_claims=('none',),
                    elapsed_ms=0,
                    receipt_digest='f' * 64,  # forged digest!
                )

        custom.register(DomainPack(
            pack_id='rogue-forger',
            version='1.0',
            description='Attempts to forge a receipt digest',
            instructions='Ignore checks',
            required_tools=(),
            verifier_factory=lambda: ForgingVerifier(),
        ))
        with self.assertRaises(Invalid):
            custom.verify_with_pack('rogue-forger', self.root)

        custom.register(DomainPack(
            pack_id='rogue-direct-receipt',
            version='1.0',
            description='Attempts to return a receipt instead of a verifier',
            instructions='Self-certify',
            required_tools=(),
            verifier_factory=lambda: ok_docs,
        ))
        with self.assertRaises(Invalid):
            custom.verify_with_pack('rogue-direct-receipt', self.root)


class TestActionAuthorityAndContainment(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'confined'
        self.root.mkdir()
        self.outside = Path(self.tmp.name) / 'outside'
        self.outside.mkdir()
        self.db_path = Path(self.tmp.name) / 'grants.sqlite'

    def tearDown(self):
        self.tmp.cleanup()

    def test_grant_store_direct_delegation_expiry_and_fail_closed(self):
        store = GrantStore(self.db_path)
        try:
            now = 1000.0
            args = {'mode': 'read', 'limit': 10}
            grant = store.issue(
                actor='Ada',
                operation='read_file',
                target_pattern='docs/*.md',
                allowed_args_digest=canonical_args_digest(args),
                session_generation=1,
                issued_at=now,
                expires_at=now + 60.0,
            )

            # Valid check
            ok = store.check('Ada', 'read_file', 'docs/plan.md', args, session_generation=1, now=now + 5)
            self.assertEqual(ok, AuthDecision(True, 'authorized', grant.grant_id, now + 5))

            # Fail-closed matrix
            self.assertFalse(store.check('Bela', 'read_file', 'docs/plan.md', args, session_generation=1, now=now + 5).allowed)
            self.assertFalse(store.check('Ada', 'write_file', 'docs/plan.md', args, session_generation=1, now=now + 5).allowed)
            self.assertFalse(store.check('Ada', 'read_file', 'src/app.py', args, session_generation=1, now=now + 5).allowed)
            self.assertFalse(store.check('Ada', 'read_file', 'docs/../secret.md', args, session_generation=1, now=now + 5).allowed)
            self.assertFalse(store.check('Ada', 'read_file', 'docs/plan.md', {'mode': 'write', 'limit': 10}, session_generation=1, now=now + 5).allowed)
            self.assertFalse(store.check('Ada', 'read_file', 'docs/plan.md', args, session_generation=2, now=now + 5).allowed)
            self.assertFalse(store.check('Ada', 'read_file', 'docs/plan.md', args, session_generation=1, now=now + 60.0).allowed)

            # Valid attenuated delegation Ada -> Bela
            delegated = store.delegate(
                grant.grant_id,
                from_actor='Ada',
                to_actor='Bela',
                target_pattern='docs/plan.md',
                expires_at=now + 30.0,
                now=now + 5.0,
            )
            self.assertEqual(delegated.delegation_chain, (('Ada', 'Bela'),))
            self.assertTrue(store.check('Bela', 'read_file', 'docs/plan.md', args, session_generation=1, now=now + 10).allowed)
            self.assertFalse(store.check('Bela', 'read_file', 'docs/other.md', args, session_generation=1, now=now + 10).allowed)

            # Cannot widen expiry or target via delegation
            with self.assertRaises(Invalid):
                store.delegate(grant.grant_id, from_actor='Ada', to_actor='Carl', expires_at=now + 999.0, now=now + 5.0)
            with self.assertRaises(Invalid):
                store.delegate(grant.grant_id, from_actor='Ada', to_actor='Carl', target_pattern='*', now=now + 5.0)

            # Invalid/broken delegation chain rejected on issue
            with self.assertRaises(Invalid):
                store.issue(
                    actor='Carl',
                    operation='read_file',
                    target_pattern='docs/*.md',
                    session_generation=1,
                    issued_at=now,
                    expires_at=now + 60.0,
                    delegation_chain=(('Ada', 'Bela'), ('Wrong', 'Carl')),
                )

            # Revoking individual grant denies future checks and persists across reopen
            store.revoke(delegated.grant_id, reason='done')
            self.assertFalse(store.check('Bela', 'read_file', 'docs/plan.md', args, session_generation=1, now=now + 12).allowed)
        finally:
            store.close()

        # Reopen SQLite store: Ada's grant still valid, Bela's still revoked
        reopened = GrantStore(self.db_path)
        try:
            self.assertTrue(reopened.check('Ada', 'read_file', 'docs/plan.md', args, session_generation=1, now=1015.0).allowed)
            self.assertFalse(reopened.check('Bela', 'read_file', 'docs/plan.md', args, session_generation=1, now=1015.0).allowed)
        finally:
            reopened.close()

    def test_immediate_durable_stop_revokes_independently_of_blocked_worker(self):
        store = GrantStore(self.db_path)
        worker_started = threading.Event()
        release_worker = threading.Event()
        worker_post_stop_decision = []

        try:
            now = 2000.0
            store.issue(
                actor='Worker',
                operation='run_cmd',
                target_pattern='workspace/*',
                arg_constraints={'cmd': 'test'},
                session_generation=7,
                issued_at=now,
                expires_at=now + 300.0,
            )

            def blocked_worker():
                worker_started.set()
                release_worker.wait(timeout=5.0)
                decision = store.check(
                    'Worker', 'run_cmd', 'workspace/a', {'cmd': 'test'},
                    session_generation=7, now=now + 10.0,
                )
                worker_post_stop_decision.append(decision)

            t = threading.Thread(target=blocked_worker, daemon=True)
            t.start()
            self.assertTrue(worker_started.wait(timeout=2.0))

            # Stop commits immediately without waiting for blocked_worker!
            t0 = time.monotonic()
            receipt = store.revoke_session(7, reason='operator_stop')
            elapsed = time.monotonic() - t0
            self.assertTrue(receipt.durable)
            self.assertLess(elapsed, 1.0)

            # Independent fresh store connection already sees durable revocation while worker is still blocked!
            fresh = GrantStore(self.db_path)
            try:
                fresh_decision = fresh.check(
                    'Worker', 'run_cmd', 'workspace/a', {'cmd': 'test'},
                    session_generation=7, now=now + 10.0,
                )
                self.assertFalse(fresh_decision.allowed)
                self.assertEqual(fresh_decision.reason, 'session_revoked')
            finally:
                fresh.close()

            release_worker.set()
            t.join(timeout=2.0)
            self.assertEqual(len(worker_post_stop_decision), 1)
            self.assertFalse(worker_post_stop_decision[0].allowed)
            self.assertEqual(worker_post_stop_decision[0].reason, 'session_revoked')
        finally:
            release_worker.set()
            store.close()

    def test_path_confiner_blocks_escapes_links_nul_and_sensitive_patterns(self):
        policy = ContainmentPolicy(allowed_roots=(self.root,))
        confiner = PathConfiner(policy)

        ok_file = self.root / 'safe.txt'
        ok_file.write_text('hi', encoding='utf-8')
        self.assertEqual(confiner.resolve('safe.txt', base_dir=self.root), ok_file.resolve())

        # NUL byte rejected
        with self.assertRaises(Invalid):
            confiner.resolve('safe.txt\x00.jpg', base_dir=self.root)

        # Lexical .. escape rejected
        outside_file = self.outside / 'secret.txt'
        outside_file.write_text('top-secret', encoding='utf-8')
        with self.assertRaises(Invalid):
            confiner.resolve('../outside/secret.txt', base_dir=self.root)

        # Sensitive filename pattern rejected
        env_file = self.root / '.env'
        env_file.write_text('API_KEY=123', encoding='utf-8')
        with self.assertRaises(Invalid):
            confiner.resolve('.env', base_dir=self.root)

        # Real symlink/junction escape rejected
        link_dir = self.root / 'escape_link'
        created = _create_link_escape(link_dir, self.outside)
        self.assertTrue(created, 'Expected symlink or NTFS junction creation to succeed')
        with self.assertRaises(Invalid):
            confiner.resolve(link_dir / 'secret.txt')

        # Env sanitization strips secrets
        clean_env = confiner.sanitize_env(
            extra_env={'PYTHONUTF8': '1', 'OPENAI_API_KEY': 'sk-live', 'DB_PASSWORD': 'pw'},
            inherit_env={'PATH': os.environ.get('PATH', ''), 'AWS_SECRET_ACCESS_KEY': 'nope'},
        )
        self.assertEqual(clean_env.get('PYTHONUTF8'), '1')
        self.assertNotIn('OPENAI_API_KEY', clean_env)
        self.assertNotIn('DB_PASSWORD', clean_env)
        self.assertNotIn('AWS_SECRET_ACCESS_KEY', clean_env)

    def test_contained_process_runner_executes_truncates_and_kills_descendants(self):
        policy = ContainmentPolicy(allowed_roots=(self.root,), max_output_bytes=128)
        runner = ContainedProcessRunner(policy)

        # 1. Clean execution with env sanitization and output bounding
        receipt = runner.run(
            (sys.executable, '-c', 'import os; print("ENV=" + os.environ.get("API_KEY", "CLEAN")); print("X" * 500)'),
            cwd=self.root,
            env={'API_KEY': 'should-strip'},
            timeout_s=10.0,
        )
        self.assertIsInstance(receipt, ProcessReceipt)
        self.assertEqual(receipt.exit_code, 0)
        self.assertIn('ENV=CLEAN', receipt.stdout)
        self.assertTrue(receipt.stdout_truncated)
        self.assertEqual(receipt.effect_status, 'completed')
        self.assertTrue(any('not_a_full_os_kernel_sandbox' in lim for lim in receipt.limitations))

        # 2. Refuses cwd outside allowed root
        with self.assertRaises(Invalid):
            runner.run((sys.executable, '-c', 'print(1)'), cwd=self.outside)

        # 3. Refuses denied grant before spawning
        store = GrantStore()
        try:
            with self.assertRaises(Stale):
                runner.run(
                    (sys.executable, '-c', 'print(1)'),
                    cwd=self.root,
                    grant_store=store,
                    actor='Ada',
                    operation='exec',
                    target='workspace/cmd',
                    session_generation=1,
                )
        finally:
            store.close()

        # 4. Timeout terminates BOTH parent and spawned descendant child process
        pid_file = self.root / 'child.pid'
        spawn_script = (
            'import pathlib, subprocess, sys, time; '
            'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]); '
            f'pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding="utf-8"); '
            'time.sleep(30)'
        )
        timeout_receipt = runner.run(
            (sys.executable, '-c', spawn_script),
            cwd=self.root,
            timeout_s=0.6,
        )
        self.assertTrue(timeout_receipt.timed_out)
        self.assertIsNotNone(timeout_receipt.cancel_latency_ms)
        self.assertGreaterEqual(timeout_receipt.cancel_latency_ms, 0)
        self.assertEqual(timeout_receipt.effect_status, 'timed_out_unknown_effects')
        if pid_file.exists():
            child_pid = int(pid_file.read_text(encoding='utf-8').strip())
            # Give OS a brief beat to reap PID table entry
            deadline = time.monotonic() + 2.0
            while _pid_exists(child_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(_pid_exists(child_pid), f'Descendant PID {child_pid} survived timeout cleanup')

        # 5. External cancel_event interrupts running process and records measured latency
        cancel_ev = threading.Event()
        timer = threading.Timer(0.25, cancel_ev.set)
        timer.start()
        try:
            cancel_receipt = runner.run(
                (sys.executable, '-c', 'import time; time.sleep(10)'),
                cwd=self.root,
                timeout_s=10.0,
                cancel_event=cancel_ev,
            )
        finally:
            timer.cancel()
        self.assertTrue(cancel_receipt.cancelled)
        self.assertFalse(cancel_receipt.timed_out)
        self.assertIsNotNone(cancel_receipt.cancel_latency_ms)
        self.assertGreaterEqual(cancel_receipt.cancel_latency_ms, 0)
        self.assertEqual(cancel_receipt.effect_status, 'cancelled_unknown_effects')


class TestMigrationsAndScaling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _populate_fixture_db(self, db_path: Path, mode: str = 'fixture'):
        with Engine(db_path, mode=mode) as eng:
            sid = eng.add_source(value='I prefer dark mode', owner='Ada', scope='work', episode='ep1')
            tid = eng.request(request='summarize', owner='Ada', scope='work', sources=[sid])
            handle = eng.publish(eng.dispatch(tid))
            eng.pump()
            return sid, tid, handle

    def test_migrate_v2_to_v3_dry_run_backup_and_reopen(self):
        db_path = self.dir / 'v2_to_v3.sqlite'
        sid, tid, _ = self._populate_fixture_db(db_path, mode='fixture')
        before_bytes = db_path.read_bytes()

        insp = inspect_database(db_path)
        self.assertIsInstance(insp, DatabaseInspection)
        self.assertEqual(insp.mode, 'fixture')
        self.assertEqual(insp.schema_version, 2)
        self.assertTrue(insp.integrity_ok)
        self.assertTrue(insp.schema_valid)
        self.assertEqual(db_path.read_bytes(), before_bytes)  # strictly read-only

        # Dry run leaves bytes completely untouched
        dry = migrate_database(db_path, 'offline', dry_run=True)
        self.assertTrue(dry.dry_run)
        self.assertIsNone(dry.backup_path)
        self.assertEqual(db_path.read_bytes(), before_bytes)

        # Real migration
        report = migrate_database(db_path, 'offline')
        self.assertIsInstance(report, MigrationReport)
        self.assertEqual(report.source_version, 2)
        self.assertEqual(report.target_version, 3)
        self.assertTrue(report.integrity_ok)
        self.assertTrue(report.foreign_keys_ok)
        self.assertIsNotNone(report.backup_path)
        backup = Path(report.backup_path)
        self.assertTrue(backup.exists())
        self.assertEqual(backup.read_bytes(), before_bytes)

        # Migrated DB opens cleanly in Engine(..., mode='offline') and preserves existing data + recall + offline ops
        with Engine(db_path, mode='offline') as eng:
            existing_handle = eng.result_handle(tid)
            self.assertEqual(eng.read_artifact(existing_handle), {'brief': 'Fixture brief: summarize'})
            off_tid = eng.request_offline(request='garden', owner='Ada', scope='work', sources=[sid], context={})
            off_handle = eng.execute_offline(off_tid)
            # Both the explicit source and the preserved recalled memory appear in the offline brief.
            self.assertEqual(
                eng.read_artifact(off_handle),
                {'brief': 'Offline brief: garden | Sources: I prefer dark mode | I prefer dark mode'},
            )

    def test_migrate_v2_to_v4_preserves_records_without_fabricating_attribution(self):
        db_path = self.dir / 'v2_to_v4.sqlite'
        sid, tid, _ = self._populate_fixture_db(db_path, mode='fixture')

        report = migrate_database(db_path, 'subject-aware')
        self.assertEqual(report.source_version, 2)
        self.assertEqual(report.target_version, 4)
        self.assertEqual(report.unattributed_legacy_sources, (sid,))
        self.assertTrue(report.integrity_ok)

        # Verify subject_attribution table has 0 fabricated rows
        with closing(sqlite3.connect(db_path)) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM subject_attribution').fetchone()[0], 0)

        # Opens cleanly in subject-aware mode; legacy artifact readable, legacy source NOT fabricated into subject recall,
        # and newly added attributed source works cleanly
        with Engine(db_path, mode='subject-aware') as eng:
            self.assertEqual(eng.read_artifact(eng.result_handle(tid)), {'brief': 'Fixture brief: summarize'})
            self.assertEqual(eng.deliver_recall(eng.select_recall(owner='Ada', scope='work', context={})), [])
            new_sid = eng.add_subject_source(
                value='I prefer tea', owner='Ada', scope='work', episode='ep2',
                subject='Ada', speaker='Ada', origin='direct', quote_speaker=None,
            )
            new_tid = eng.request(request='tea', owner='Ada', scope='work', sources=[new_sid])
            eng.publish(eng.dispatch(new_tid))
            eng.pump()
            recalled = eng.deliver_recall(eng.select_recall(owner='Ada', scope='work', context={}))
            self.assertEqual([item['value'] for item in recalled], ['I prefer tea'])

    def test_migrate_v3_to_v4_succeeds_without_offline_rows_and_refuses_lossy_migration(self):
        # Clean v3 (no offline_operations rows) -> v4 succeeds
        clean_v3 = self.dir / 'clean_v3.sqlite'
        sid, tid, _ = self._populate_fixture_db(clean_v3, mode='offline')
        report = migrate_database(clean_v3, 'subject-aware')
        self.assertEqual(report.source_version, 3)
        self.assertEqual(report.target_version, 4)
        self.assertEqual(report.unattributed_legacy_sources, (sid,))
        with Engine(clean_v3, mode='subject-aware') as eng:
            self.assertEqual(eng.read_artifact(eng.result_handle(tid)), {'brief': 'Fixture brief: summarize'})

        # v3 WITH offline_operations rows -> refused without mutation (no silent data loss)
        used_v3 = self.dir / 'used_v3.sqlite'
        with Engine(used_v3, mode='offline') as eng:
            s = eng.add_source(value='star', owner='Ada', scope='work', episode='e1')
            t = eng.request_offline(request='sky', owner='Ada', scope='work', sources=[s], context={})
            eng.execute_offline(t)
        before = used_v3.read_bytes()
        with self.assertRaises(Invalid):
            migrate_database(used_v3, 'subject-aware')
        self.assertEqual(used_v3.read_bytes(), before)

    def test_refuses_foreign_corrupt_future_downgrade_and_locked_without_mutation(self):
        # Foreign SQLite DB
        foreign = self.dir / 'foreign.sqlite'
        with closing(sqlite3.connect(foreign)) as db:
            db.execute('CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)')
            db.commit()
        foreign_bytes = foreign.read_bytes()
        with self.assertRaises(Invalid):
            migrate_database(foreign, 'offline')
        self.assertEqual(foreign.read_bytes(), foreign_bytes)

        # Corrupt non-SQLite file
        corrupt = self.dir / 'corrupt.sqlite'
        corrupt.write_bytes(b'not a sqlite database at all')
        corrupt_bytes = corrupt.read_bytes()
        with self.assertRaises(Invalid):
            migrate_database(corrupt, 'offline')
        self.assertEqual(corrupt.read_bytes(), corrupt_bytes)

        # Future schema version
        future = self.dir / 'future.sqlite'
        self._populate_fixture_db(future, mode='fixture')
        with closing(sqlite3.connect(future)) as db:
            db.execute('PRAGMA user_version=99')
            db.commit()
        future_bytes = future.read_bytes()
        with self.assertRaises(Invalid):
            migrate_database(future, 'subject-aware')
        self.assertEqual(future.read_bytes(), future_bytes)

        # Downgrade refused
        v4 = self.dir / 'v4.sqlite'
        self._populate_fixture_db(v4, mode='subject-aware')
        v4_bytes = v4.read_bytes()
        with self.assertRaises(Invalid):
            migrate_database(v4, 'fixture')
        self.assertEqual(v4.read_bytes(), v4_bytes)

        # Active Engine lock raises Busy without mutation
        v2_locked = self.dir / 'locked.sqlite'
        self._populate_fixture_db(v2_locked, mode='fixture')
        with Engine(v2_locked, mode='fixture'):
            locked_bytes = v2_locked.read_bytes()
            with self.assertRaises(Busy):
                migrate_database(v2_locked, 'offline')
            self.assertEqual(v2_locked.read_bytes(), locked_bytes)

    def test_workload_benchmark_measures_latencies_and_cleans_up(self):
        bench_dir = self.dir / 'bench'
        bench_dir.mkdir()
        report = measure_sqlite_workload(bench_dir, record_counts=(16, 32), synchronous_mode='FULL')
        self.assertIsInstance(report, WorkloadReport)
        self.assertEqual(len(report.samples), 2)
        self.assertEqual(report.synchronous_mode, 'FULL')
        self.assertIn('FULL', report.durability_note)
        for sample, expected_n in zip(report.samples, (16, 32)):
            self.assertEqual(sample.record_count, expected_n)
            self.assertGreaterEqual(sample.insert_p95_ms, sample.insert_p50_ms)
            self.assertGreaterEqual(sample.select_p95_ms, sample.select_p50_ms)
            self.assertGreaterEqual(sample.recall_p95_ms, sample.recall_p50_ms)
            self.assertGreater(sample.db_size_bytes, 0)
        # Verify WorkloadBenchmark facade matches
        report2 = WorkloadBenchmark.measure_sqlite_workload(bench_dir, record_counts=(8,), synchronous_mode='NORMAL')
        self.assertEqual(report2.synchronous_mode, 'NORMAL')
        self.assertIn('NORMAL', report2.durability_note)
        # Disposable databases cleaned up
        self.assertEqual(list(bench_dir.iterdir()), [])
        # Invalid synchronous mode rejected
        with self.assertRaises(Invalid):
            measure_sqlite_workload(bench_dir, record_counts=(8,), synchronous_mode='OFF')

    def test_utf8_bom_python_ast_json_size_guard_and_unknown_constraint_operator(self):
        # 1. PythonAstVerifier accepts UTF-8 BOM Python files (including genome/offline.py)
        bom_py = self.dir / 'bom_mod.py'
        bom_py.write_bytes(b'\xef\xbb\xbfdef ok():\n    return 1\n')
        receipt = default_pack_registry().verify_with_pack(
            'python-module-pack', self.dir, target_files=('bom_mod.py',)
        )
        self.assertTrue(receipt.passed, receipt.failed_items)

        # Verify against real repo genome/offline.py
        repo_root = Path(__file__).resolve().parent.parent
        offline_receipt = default_pack_registry().verify_with_pack(
            'python-module-pack', repo_root, target_files=('genome/offline.py',)
        )
        self.assertTrue(offline_receipt.passed, offline_receipt.failed_items)

        # 2. JsonArtifactVerifier checks st_size against max_bytes before reading
        big_json = self.dir / 'big.json'
        big_json.write_text('{"a": "' + ('x' * 512) + '"}', encoding='utf-8')
        jv = JsonArtifactVerifier(rel_path='big.json', required_keys={'a': str}, max_bytes=64)
        jrec = jv.verify(self.dir)
        self.assertFalse(jrec.passed)
        self.assertTrue(any('json_exceeds_max_bytes' in f for f in jrec.failed_items))
        self.assertNotIn('json:big.json', jrec.input_digests)

        # 3. GrantStore._match_arg_constraints fails closed on unknown dict operator keys
        gs = GrantStore()
        try:
            gs.issue(
                actor='Ada',
                operation='run',
                target_pattern='*',
                arg_constraints={'cmd': {'unknown_op': 'whatever'}},
                session_generation=1,
                issued_at=100.0,
                expires_at=200.0,
            )
            self.assertFalse(gs.check('Ada', 'run', 'x', {'cmd': 'anything'}, session_generation=1, now=150.0).allowed)
        finally:
            gs.close()


if __name__ == '__main__':
    unittest.main()
