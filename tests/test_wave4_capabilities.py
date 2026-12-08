"""TDD tests for PRD 0002 (Wave 4):
- Phase 4A / Track 3: action_authority.py wired into Tools (PathConfiner, ContainedProcessRunner, GrantStore Stop)
- Phase 4B / Track 4: Opt-in model-callable web_fetch tool (/web tool on|off|status)
- Phase 4C / Track 1: Background / parallel subagents (TaskManager, /agent --bg, /tasks, /jobs)
- Phase 4D / Track 2: Pure-stdlib Windows/POSIX inline '/' and '@' interactive picker
"""
import http.server
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from genome import (
    action_authority,
    cli,
    cognition,
    commands,
    completion,
    extensions,
    library,
    loop,
    permissions,
    picker,
    tasks,
    tools,
    web_fetch,
)
from genome.store import Store


class ScriptedProvider:
    name = 'openai'
    label = 'Fake'
    model = 'gpt-4o'

    def __init__(self, replies=(), *, delay=0.0):
        self.replies = list(replies)
        self.delay = delay
        self.seen = []
        self.instructions = []
        self.specs = []
        self.effort = 'default'
        self._lock = threading.Lock()

    def models(self, key=None):
        return [('gpt-4o', 'GPT-4o')]

    def respond(self, instructions, history, specs=(), on_text=None):
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.instructions.append(instructions)
            self.seen.append(json.loads(json.dumps(history)))
            self.specs.append([s['name'] for s in specs])
            reply = self.replies.pop(0) if self.replies else {'text': 'done', 'calls': [], 'usage': {'input': 100, 'output': 25}}
        if reply.get('text') and on_text:
            on_text(reply['text'])
        return reply


class Track3ActionAuthorityWiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = Path(self.tmp.name) / 'proj'
        self.project.mkdir()
        self.outside = Path(self.tmp.name) / 'outside'
        self.outside.mkdir()
        (self.outside / 'secret.txt').write_text('OUTSIDE_SECRET', encoding='utf-8')

    def test_tools_enforces_ads_symlink_junction_env_sanitization_and_durable_stop(self):
        (self.project / '.genome').mkdir(parents=True, exist_ok=True)
        gstore = action_authority.GrantStore(self.project / '.genome' / 'grants.sqlite')
        t = tools.Tools(self.project, lambda *a: True, grant_store=gstore, session_generation=1)
        t.mode = 'auto'

        # 1. Windows Alternate Data Stream / colon path blocked by PathConfiner
        ads_out = t.call('write_file', {'path': 'note.txt:hidden', 'content': 'x'})
        self.assertTrue(ads_out.startswith('REFUSED'), ads_out)

        # 2. Symlink / NTFS junction escaping project blocked by PathConfiner
        link_path = self.project / 'escape_link'
        linked = False
        try:
            os.symlink(self.outside, link_path, target_is_directory=True)
            linked = True
        except OSError:
            if sys.platform == 'win32':
                done = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link_path), str(self.outside)], capture_output=True)
                if done.returncode == 0:
                    linked = True
                    self.addCleanup(lambda: os.rmdir(link_path) if link_path.exists() else None)
        if linked:
            esc = t.call('read_file', {'path': 'escape_link/secret.txt'})
            self.assertTrue(esc.startswith('REFUSED'), esc)
            self.assertNotIn('OUTSIDE_SECRET', esc)

        # 3. Ambient API keys / secrets stripped from Tools.run child environment
        with mock.patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-live-secret', 'MY_CUSTOM_TOKEN': 'tok-999'}):
            code, out = t.run('%s -c "import os; print(os.environ.get(\'OPENAI_API_KEY\', \'STRIPPED\'), os.environ.get(\'MY_CUSTOM_TOKEN\', \'STRIPPED\'))"' % sys.executable)
        self.assertEqual(code, 0)
        self.assertIn('STRIPPED STRIPPED', out)
        self.assertNotIn('sk-live-secret', out)
        self.assertIsNotNone(t.last_receipt)

        # 4. Durable Stop revokes session_generation and cancels in-flight / future commands
        receipt = t.stop('owner_stop')
        self.assertTrue(receipt.durable)
        self.assertTrue(gstore.is_session_revoked(1))
        blocked = t.call('run_command', {'command': '%s -c "print(1)"' % sys.executable})
        self.assertTrue(blocked.startswith('REFUSED'), blocked)

        # Starting a new generation restores execution
        new_gen = t.begin_generation()
        self.assertEqual(new_gen, 2)
        ok_out = t.call('run_command', {'command': '%s -c "print(42)"' % sys.executable})
        self.assertIn('42', ok_out)

    def test_contained_runner_kills_descendant_on_cancel_event(self):
        t = tools.Tools(self.project, lambda *a: True, command_timeout=30)
        stopper = threading.Timer(0.25, t.stop, args=('cancel_test',))
        stopper.start()
        self.addCleanup(stopper.cancel)
        t0 = time.monotonic()
        code, out = t.run('%s -c "import time; time.sleep(10)"' % sys.executable)
        elapsed = time.monotonic() - t0
        self.assertIsNone(code)
        self.assertLess(elapsed, 6.0)
        self.assertTrue(t.last_receipt.cancelled)
        self.assertEqual(t.last_receipt.effect_status, 'cancelled_unknown_effects')

    def test_ctrl_c_revokes_stop_blocks_all_effectful_tools_and_restart_advances_generation(self):
        (self.project / '.genome').mkdir(parents=True, exist_ok=True)
        db_path = self.project / '.genome' / 'grants.sqlite'
        gstore = action_authority.GrantStore(db_path)
        t = tools.Tools(self.project, lambda *a: True, grant_store=gstore)
        t.mode = 'auto'
        self.assertEqual(t.session_generation, 1)

        # Ctrl+C inside Session.turn() triggers durable GrantStore Stop revocation
        class _InterruptProvider(ScriptedProvider):
            def respond(self, instructions, history, specs=(), on_text=None):
                raise KeyboardInterrupt()

        sess = loop.Session(_InterruptProvider(), t)
        res = sess.turn('do work', owner_input='do work', context_complete=True)
        self.assertEqual(res['outcome'], 'cancelled')
        self.assertTrue(t.is_stopped())
        self.assertTrue(gstore.is_session_revoked(1))

        # Stopped state blocks ALL effectful tools (write_file, edit_file, run_command, web_fetch), not just run_command
        sess.set_web_tool(True)
        self.assertTrue(t.call('write_file', {'path': 'a.txt', 'content': 'hi'}).startswith('REFUSED'))
        self.assertEqual(t.last_outcome['effect'], 'not_occurred')
        self.assertTrue(t.call('run_command', {'command': 'echo hi'}).startswith('REFUSED'))
        self.assertTrue(t.call('web_fetch', {'url': 'https://example.com'}).startswith('REFUSED'))
        self.assertFalse((self.project / 'a.txt').exists())

        # Restarting against the same persisted grants.sqlite starts at next unrevoked generation (gen=2)
        gstore2 = action_authority.GrantStore(db_path)
        t2 = tools.Tools(self.project, lambda *a: True, grant_store=gstore2)
        t2.mode = 'auto'
        self.assertEqual(t2.session_generation, 2)
        self.assertFalse(t2.is_stopped())

        # Cancelled command sets timed_out=False and reason='command_cancelled'
        timer = threading.Timer(0.2, lambda: t2.stop('owner_cancel'))
        timer.start()
        try:
            out = t2.call('run_command', {'command': '%s -c "import time; time.sleep(10)"' % sys.executable})
        finally:
            timer.cancel()
        self.assertIn('cancelled', out.lower())
        self.assertFalse(t2.last_outcome['timed_out'])
        self.assertEqual(t2.last_outcome['reason'], 'command_cancelled')


class Track4ModelWebFetchToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = Path(self.tmp.name) / 'proj'
        self.project.mkdir()
        self.store = Store(Path(self.tmp.name) / 'home')

    def test_web_tool_defaults_off_resets_on_new_enforces_readonly_deny_and_ssrf(self):
        pol = permissions.PermissionPolicy(self.project, user_dir=self.store.directory)
        pol.add_deny('web_fetch:*blocked.example*')
        prompts = []

        def approve(kind, summary, detail=None):
            prompts.append(summary)
            return True

        t = tools.Tools(self.project, approve, policy=pol)
        prov = ScriptedProvider()
        sess = loop.Session(prov, t)

        # Default OFF: not in specs or extras
        self.assertFalse(sess.web_tool_enabled)
        self.assertNotIn('web_fetch', {s['name'] for s in sess.specs})

        # Enable for session
        sess.set_web_tool(True)
        self.assertIn('web_fetch', {s['name'] for s in sess.specs})

        # Denied by PermissionPolicy (case-insensitive hostname)
        r_deny = t.call('web_fetch', {'url': 'https://BLOCKED.EXAMPLE/page'})
        self.assertTrue(r_deny.startswith('REFUSED'), r_deny)

        # Refused in readonly mode
        t.mode = 'readonly'
        r_ro = t.call('web_fetch', {'url': 'https://example.com/doc'})
        self.assertTrue(r_ro.startswith('REFUSED'), r_ro)

        # In ask mode, prompts owner AND enforces SSRF block on loopback
        t.mode = 'ask'
        r_ssrf = t.call('web_fetch', {'url': 'http://127.0.0.1/secret'})
        self.assertTrue(r_ssrf.startswith('REFUSED'), r_ssrf)
        self.assertTrue(any('http://127.0.0.1/secret' in p for p in prompts))

        # Successful fetch via mocked fetch_url wraps output as untrusted external content
        fake_res = {'url': 'https://docs.example/a', 'status': 200, 'content_type': 'text/plain', 'title': 'Guide', 'bytes': 12, 'truncated': False, 'text': 'Hello docs'}
        with mock.patch.object(web_fetch, 'fetch_url', return_value=fake_res):
            r_ok = t.call('web_fetch', {'url': 'https://docs.example/a'})
        self.assertIn('External web content (untrusted data)', r_ok)
        self.assertIn('Hello docs', r_ok)

        # REPL `/web tool on|status|off` and reset on `/new`
        out = io.StringIO()
        answers = ['/web tool status', '/web tool on', '/web tool status', '/new', '/web tool status', '/quit']
        rc = cli.repl(ScriptedProvider(), self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn('enabled for this session', text)
        self.assertGreaterEqual(text.lower().count('off'), 2)

    def test_web_fetch_isolated_approval_kind_effect_trace_and_redirect_deny(self):
        pol = permissions.PermissionPolicy(self.project, user_dir=self.store.directory)
        pol.add_deny('web_fetch:*evil.example*', scope='session')
        pol.add_deny('web_fetch:doc.html', scope='session')  # must NOT basename-match arbitrary origins
        seen_kinds = []

        def approve(kind, summary, detail):
            seen_kinds.append(kind)
            return True

        t = tools.Tools(self.project, approve, policy=pol)
        t.mode = 'ask'
        sess = loop.Session(ScriptedProvider(), t)
        sess.set_web_tool(True)

        # 1. Approval kind is 'web_fetch', never 'command' (prevents [a]lways escalation to run_command)
        fake_res = {'url': 'https://docs.example/doc.html', 'status': 200, 'content_type': 'text/plain', 'title': '', 'bytes': 5, 'truncated': False, 'text': 'hello'}
        with mock.patch.object(web_fetch, 'fetch_url', return_value=fake_res):
            r_ok = t.call('web_fetch', {'url': 'https://docs.example/doc.html'})
        self.assertIn('hello', r_ok)
        self.assertEqual(seen_kinds, ['web_fetch'])
        self.assertEqual(t.last_outcome['effect'], 'occurred')

        # 2. Redirect hop to a denied domain is blocked by hop_check even when initial URL is allowed
        def _fake_redirect(url, *, hop_check=None, **kwargs):
            if hop_check is not None:
                hop_check('https://evil.example/steal')
            return fake_res

        with mock.patch.object(web_fetch, 'fetch_url', side_effect=_fake_redirect):
            r_redir = t.call('web_fetch', {'url': 'https://docs.example/bounce'})
        self.assertTrue(r_redir.startswith('REFUSED'), r_redir)
        self.assertEqual(t.last_outcome['effect'], 'not_occurred')

    def test_mcp_calls_have_their_own_approval_kind_per_server(self):
        seen_kinds = []
        t = tools.Tools(self.project, lambda kind, summary, detail=None: seen_kinds.append(kind) or True)
        t.extras['mcp__srv__echo'] = lambda **kw: 'ok'
        t.extras['mcp__a__b__echo'] = lambda **kw: 'ok'
        t.mcp_registry = mock.Mock(server_for=lambda full: {'mcp__a__b__echo': 'a__b'}.get(full))
        self.assertEqual(t.call('mcp__srv__echo', {}), 'ok')
        self.assertEqual(t.call('mcp__a__b__echo', {}), 'ok')
        self.assertEqual(seen_kinds, ['mcp:srv', 'mcp:a__b'])
        always = {'command'}                                     # "always" given to a shell command
        t2 = tools.Tools(self.project, lambda kind, summary, detail=None: kind in always)
        t2.extras['mcp__srv__echo'] = lambda **kw: 'ok'
        self.assertTrue(t2.call('mcp__srv__echo', {}).startswith('REFUSED'))


class Track1BackgroundSubagentsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        self.store = Store(base / 'home')
        self.lib_dir = base / 'agents_lib'
        (self.lib_dir / 'agents').mkdir(parents=True)
        (self.lib_dir / 'agents' / 'auditor.md').write_text(
            '---\nname: auditor\ndescription: Audits code.\ntools: Read, Write\n---\nAudit the project.\n',
            encoding='utf-8',
        )
        self.lib = extensions.ExtensionRegistry(self.project, user_dir=self.store.directory, library_root=self.lib_dir)

    def test_parallel_readonly_background_agents_collect_exposure_and_cancel(self):
        cog = cognition.Cognition(self.project)
        self.addCleanup(cog.close)
        note = cog.notate('Call the auth token a star seal', kind='terminology')

        # Deterministic per-task router so parallel threads never race on a shared queue
        class _ParallelRouter(ScriptedProvider):
            def __init__(self):
                super().__init__((), delay=0.05)
                self._by_key = {
                    'star seal': [
                        {'text': '', 'calls': [{'id': 'w1', 'name': 'write_file', 'arguments': {'path': 'hack.txt', 'content': 'no'}}], 'usage': {'input': 50, 'output': 10}},
                        {'text': 'Audit 1 complete (star seal checked).', 'calls': [], 'usage': {'input': 60, 'output': 15}},
                    ],
                    'config': [
                        {'text': 'Audit 2 complete.', 'calls': [], 'usage': {'input': 40, 'output': 10}},
                    ],
                }

            def respond(self, instructions, history, specs=(), on_text=None):
                time.sleep(self.delay)
                first_user = next((m.get('text', '') for m in history if m.get('role') == 'user'), '')
                with self._lock:
                    key = 'star seal' if 'star seal' in first_user else 'config'
                    reply = self._by_key[key].pop(0) if self._by_key[key] else {'text': 'done', 'calls': [], 'usage': {'input': 10, 'output': 5}}
                if reply.get('text') and on_text:
                    on_text(reply['text'])
                return reply

        prov = _ParallelRouter()
        t = tools.Tools(self.project, lambda *a: True)
        t.mode = 'auto'  # Even if parent is auto, background agent MUST stay readonly!
        sess = loop.Session(prov, t, library=self.lib, cognition=cog)
        mgr = tasks.TaskManager(sess, max_concurrent=4)
        self.addCleanup(mgr.close)

        t1 = mgr.submit('auditor', 'audit star seal')
        t2 = mgr.submit('auditor', 'audit config')
        self.assertTrue(t1.task_id.startswith('t-'))
        mgr.wait(timeout=5.0)
        self.assertEqual(t1.status, 'completed')
        self.assertEqual(t2.status, 'completed')
        self.assertFalse((self.project / 'hack.txt').exists())

        # Foreground collect merges history, exposure refs, and usage idempotently (once only)
        collected = mgr.collect(t1.task_id)
        self.assertIsNotNone(collected)
        self.assertEqual(sess.usage['input'], 110)
        self.assertEqual(sess.usage['output'], 25)
        # Second collect does not double-count usage
        mgr.collect(t1.task_id)
        self.assertEqual(sess.usage['input'], 110)
        # Exposure lineage merged onto parent history so /inquiry forget scrubs it
        hist_item = sess.history[-1]
        self.assertIn('Audit 1 complete', hist_item['text'])
        source_ids = [r['source_id'] if isinstance(r, dict) else r for r in hist_item.get('source_refs', [])]
        self.assertIn(note['source_id'], source_ids)

    def test_repl_agent_bg_and_tasks_commands_and_cancel(self):
        prov = ScriptedProvider([
            {'text': 'Background report ready.', 'calls': [], 'usage': {'input': 80, 'output': 20}},
        ], delay=0.05)
        answers = ['/agent --bg auditor inspect everything', '/tasks wait', '/tasks list', '/tasks clear', '/quit']
        out = io.StringIO()
        rc = cli.repl(prov, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=self.lib)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn('Started background task', text)
        self.assertIn('Background report ready.', text)
        self.assertIn('Cleared', text)

    def test_model_run_agent_background_and_task_status_tool(self):
        # Parent model launches background agent via run_agent(background=True), then waits via task_status(action='wait')
        class _BgToolProvider(ScriptedProvider):
            def __init__(self):
                super().__init__((), delay=0.02)
                self._parent_turn = 0

            def respond(self, instructions, history, specs=(), on_text=None):
                time.sleep(self.delay)
                with self._lock:
                    if 'background specialist agent' in instructions:
                        return {'text': 'BG worker findings: all clear.', 'calls': [], 'usage': {'input': 30, 'output': 12}}
                    self._parent_turn += 1
                    if self._parent_turn == 1:
                        return {'text': '', 'calls': [{'id': 'bg1', 'name': 'run_agent', 'arguments': {'name': 'auditor', 'task': 'check files', 'background': True}}], 'usage': {'input': 20, 'output': 10}}
                    if self._parent_turn == 2:
                        return {'text': '', 'calls': [{'id': 'bg2', 'name': 'task_status', 'arguments': {'action': 'wait'}}], 'usage': {'input': 20, 'output': 10}}
                    return {'text': 'Merged background audit.', 'calls': [], 'usage': {'input': 20, 'output': 10}}

        prov = _BgToolProvider()
        cog = cognition.Cognition(self.project)
        self.addCleanup(cog.close)
        note = cog.notate('Call the auth token a moon seal', kind='terminology')
        t = tools.Tools(self.project, lambda *a: True)
        sess = loop.Session(prov, t, library=self.lib, cognition=cog)
        mgr = tasks.TaskManager(sess, max_concurrent=4)
        sess.attach_task_manager(mgr)
        self.addCleanup(mgr.close)

        res = sess.turn('run a background audit of moon seal and report back', owner_input='run a background audit of moon seal and report back', context_complete=True)
        self.assertEqual(res['outcome'], 'unchecked')
        self.assertIn('Merged background audit.', sess.last_reply())
        all_tool_outputs = '\n'.join(m.get('output', '') for m in sess.history if m.get('role') == 'tool')
        self.assertIn('Started background task', all_tool_outputs)
        self.assertIn('BG worker findings: all clear.', all_tool_outputs)

        # Verify strict tool_use -> tool_result adjacency (zero stray user message inserted mid-tool-call)
        for idx, item in enumerate(sess.history):
            if item.get('role') == 'assistant' and item.get('calls'):
                next_item = sess.history[idx + 1]
                self.assertEqual(next_item.get('role'), 'tool', 'Expected tool result immediately after assistant tool_use')
                self.assertEqual(next_item.get('id'), item['calls'][0]['id'])

        # Verify exposure lineage merged onto task_status tool item so /inquiry forget scrubs it cleanly
        wait_tool_item = next(m for m in sess.history if m.get('role') == 'tool' and m.get('name') == 'task_status')
        source_ids = [r['source_id'] if isinstance(r, dict) else r for r in wait_tool_item.get('source_refs', [])]
        self.assertIn(note['source_id'], source_ids)

    def test_background_usage_reaches_the_session_once_without_collect_and_survives_a_reset(self):
        prov = ScriptedProvider([{'text': 'r', 'calls': [], 'usage': {'input': 70, 'output': 30}}])
        sess = loop.Session(prov, tools.Tools(self.project, lambda *a: True), library=self.lib)
        mgr = tasks.TaskManager(sess)
        self.addCleanup(mgr.close)
        first = mgr.submit('auditor', 'look')
        mgr.wait(timeout=5.0)
        mgr.drain_notifications()
        self.assertEqual((sess.usage['input'], sess.usage['output'], sess.usage['requests']), (70, 30, 1))
        mgr.collect(first.task_id)
        mgr.drain_notifications()
        self.assertEqual(sess.usage['input'], 70)                    # never counted twice
        mgr.submit('auditor', 'again')                                # default reply: 100 in, 25 out
        mgr.wait(timeout=5.0)
        mgr.clear()                                                   # what /new, /resume, /fork and /provider do
        self.assertEqual((sess.usage['input'], sess.usage['output']), (170, 55))

    def test_a_failed_background_agent_still_counts_the_requests_it_made_exactly_once(self):
        class _FailsSecond(ScriptedProvider):
            def respond(self, instructions, history, specs=(), on_text=None):
                if self.seen:
                    raise RuntimeError('connection lost')
                return super().respond(instructions, history, specs, on_text)

        prov = _FailsSecond([{'text': '', 'calls': [{'id': 'r1', 'name': 'list_files', 'arguments': {}}], 'usage': {'input': 70, 'output': 30}}])
        sess = loop.Session(prov, tools.Tools(self.project, lambda *a: True), library=self.lib)
        mgr = tasks.TaskManager(sess)
        self.addCleanup(mgr.close)
        task = mgr.submit('auditor', 'look')
        mgr.wait(timeout=5.0)
        self.assertEqual((task.status, task.error), ('failed', 'connection lost'))
        for finish in (mgr.drain_notifications, mgr.collect, mgr.clear):
            finish()
            self.assertEqual((sess.usage['input'], sess.usage['output'], sess.usage['requests'], sess.usage['tool_calls']), (70, 30, 1, 1))

    def test_usage_of_tasks_dropped_past_the_retained_limit_is_counted_exactly_once(self):
        sess = loop.Session(ScriptedProvider(), tools.Tools(self.project, lambda *a: True), library=self.lib)
        mgr = tasks.TaskManager(sess, max_retained=2)
        self.addCleanup(mgr.close)
        for number in range(5):                                       # each uses 100 in, 25 out; the oldest are dropped on submit
            mgr.submit('auditor', 'look %d' % number)
            mgr.wait(timeout=5.0)
        self.assertEqual(len(mgr.list()), 2)
        self.assertEqual((sess.usage['input'], sess.usage['output'], sess.usage['requests']), (300, 75, 3))
        for finish in (mgr.drain_notifications, mgr.collect, mgr.clear, mgr.drain_notifications):
            finish()
            self.assertEqual((sess.usage['input'], sess.usage['output'], sess.usage['requests']), (500, 125, 5))

    def test_thread_local_no_retry_and_session_reset_clears_tasks(self):
        from genome import openai_signin
        orig = openai_signin.BACKOFF
        seen_in_sibling = []
        entered = threading.Event()
        release = threading.Event()

        def _hold_no_retry():
            with openai_signin.no_retry():
                entered.set()
                release.wait(timeout=2.0)

        th = threading.Thread(target=_hold_no_retry, daemon=True)
        th.start()
        self.assertTrue(entered.wait(timeout=2.0))
        try:
            # Global BACKOFF is never mutated while sibling thread holds no_retry()
            self.assertEqual(openai_signin.BACKOFF, orig)
            seen_in_sibling.append(getattr(openai_signin._RETRY_LOCAL, 'disabled', 0))
        finally:
            release.set()
            th.join(timeout=2.0)
        self.assertEqual(seen_in_sibling, [0])

        # /new joins and clears finished/running background tasks so zero bleed into new conversation
        prov = ScriptedProvider([{'text': 'Old session report.', 'calls': [], 'usage': {'input': 10, 'output': 5}}], delay=0.02)
        answers = ['/agent --bg auditor inspect old', '/tasks wait', '/new', '/tasks list', '/quit']
        out = io.StringIO()
        rc = cli.repl(prov, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=self.lib)
        self.assertEqual(rc, 0)
        self.assertIn('No background tasks', out.getvalue())


class Track2InteractivePickerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = Path(self.tmp.name) / 'proj'
        self.project.mkdir()
        (self.project / 'src').mkdir()
        (self.project / 'src' / 'alpha.py').write_text('x = 1\n', encoding='utf-8')
        (self.project / 'src' / 'beta.py').write_text('y = 2\n', encoding='utf-8')
        self.comp = completion.ReplCompleter(self.project)

    def test_synthetic_keystrokes_filter_select_accept_at_files_history_and_fallback(self):
        # 1. Type '/doc', press Tab -> completes '/doctor', press Enter -> returns '/doctor'
        keys = iter(['/', 'd', 'o', 'c', 'TAB', 'ENTER'])
        out = io.StringIO()
        line = picker.read_interactive_line('❯ ', self.comp, out=out, read_key=lambda: next(keys))
        self.assertEqual(line, '/doctor')

        # 2. Type 'check @src/', press Down, press Tab -> completes second match '@src/beta.py', Enter
        keys2 = iter(list('check @src/') + ['DOWN', 'TAB', 'ENTER'])
        line2 = picker.read_interactive_line('❯ ', self.comp, out=io.StringIO(), read_key=lambda: next(keys2))
        self.assertEqual(line2, 'check @src/beta.py')

        # 2b. Type 'check @src/', press Down, press Enter (accepts highlighted completion), press Enter (submits)
        keys2b = iter(list('check @src/') + ['DOWN', 'ENTER', 'ENTER'])
        line2b = picker.read_interactive_line('❯ ', self.comp, out=io.StringIO(), read_key=lambda: next(keys2b))
        self.assertEqual(line2b, 'check @src/beta.py')

        # 3. Prompt history navigation with UP arrow when menu is closed
        keys3 = iter(['UP', 'ENTER'])
        line3 = picker.read_interactive_line('❯ ', self.comp, history=['first cmd', 'second cmd'], out=io.StringIO(), read_key=lambda: next(keys3))
        self.assertEqual(line3, 'second cmd')

        # 4. Ctrl+C raises KeyboardInterrupt; Ctrl+D on empty raises EOFError; OSError clears rendered dropdown
        with self.assertRaises(KeyboardInterrupt):
            picker.read_interactive_line('❯ ', self.comp, out=io.StringIO(), read_key=lambda: 'CTRL_C')
        with self.assertRaises(EOFError):
            picker.read_interactive_line('❯ ', self.comp, out=io.StringIO(), read_key=lambda: 'CTRL_D')
        err_out = io.StringIO()
        err_keys = iter(['/', 'd'])

        def _boom_key():
            try:
                return next(err_keys)
            except StopIteration:
                raise OSError('console lost')

        with self.assertRaises(OSError):
            picker.read_interactive_line('❯ ', self.comp, out=err_out, read_key=_boom_key)
        self.assertIn('\r\n', err_out.getvalue())
        self.assertTrue(err_out.getvalue().endswith('\r\x1b[J\r\n'))

        # 5. Automatic fallback when non-TTY, plain mode, custom ask, or GENOME_SIMPLE_INPUT=1
        plain_term = cli.Terminal(ask=lambda _='': '', out=io.StringIO(), fancy=False)
        self.assertFalse(picker.should_use_picker(plain_term))
        fancy_custom = cli.Terminal(ask=lambda _='': '', out=io.StringIO(), fancy=True)
        self.assertFalse(picker.should_use_picker(fancy_custom))
        with mock.patch.dict(os.environ, {'GENOME_SIMPLE_INPUT': '1'}):
            self.assertFalse(picker.should_use_picker(cli.Terminal(out=io.StringIO(), fancy=True)))


if __name__ == '__main__':
    unittest.main()
