"""End-to-end integration tests wiring Tracks 1, 2, and 3 into Session, Tools, commands, and cli.repl."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from genome import cli, cognition, commands, hooks, jev_sidecar, library, loop, mcp, migrations, scheduler, store, tools
from genome.engine import Engine


class _FakeProvider:
    name, label, model = 'fake', 'Fake', 'fake-v1'

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.seen_instructions = []
        self.seen_history = []
        self.seen_specs = []

    def respond(self, instructions, history, specs=(), on_text=None):
        self.seen_instructions.append(instructions)
        self.seen_history.append([dict(item) for item in history])
        self.seen_specs.append([s['name'] for s in (specs or ())])
        reply = self.replies.pop(0) if self.replies else {'text': 'ok', 'calls': [], 'usage': {'input': 10, 'output': 5}}
        if on_text and reply.get('text'):
            on_text(reply['text'])
        return reply


class _FakeJevTransport:
    def __init__(self, winner='skill:alpha', top=0.92, applicable=0.9):
        self.winner = winner
        self.top = top
        self.applicable = applicable
        self.calls = 0

    def request(self, payload, timeout, cancelled):
        self.calls += 1
        cands = [c['id'] for c in payload['state']['candidates']]
        other = (1.0 - self.top) / (len(cands) - 1)
        probs = {c: (self.top if c == self.winner else other) for c in cands}
        conf = (self.top - 1.0 / len(cands)) / (1.0 - 1.0 / len(cands))
        return json.dumps({
            'model': payload['model'],
            'answers': {
                'choice': {'type': 'choice', 'choice': self.winner, 'probabilities': probs, 'confidence': conf},
                'applicable': {'type': 'noul', 'noul': self.applicable},
            },
            'usage': {'input_tokens': 42, 'output_tokens': 0},
        }).encode('utf-8')


_FAKE_MCP_SERVER = """
import json, sys
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get('id')
    method = msg.get('method')
    if method == 'initialize':
        res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}, 'serverInfo': {'name': 'fake', 'version': '1'}}
    elif method == 'tools/list':
        res = {'tools': [{'name': 'echo', 'description': 'Echo text', 'inputSchema': {'type': 'object', 'properties': {'msg': {'type': 'string'}}}}]}
    elif method == 'tools/call':
        args = (msg.get('params') or {}).get('arguments') or {}
        res = {'content': [{'type': 'text', 'text': 'ECHO:' + str(args.get('msg', ''))}]}
    elif method == 'notifications/initialized':
        continue
    else:
        res = {}
    if mid is not None:
        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n')
        sys.stdout.flush()
"""


class HarnessTracksIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.project = self.root / 'project'
        self.project.mkdir()
        self.store = store.Store(self.root / 'home')
        self.lib_dir = self.root / 'lib'
        for name, desc in (('alpha', 'Run alpha workflow'), ('beta', 'Run beta workflow')):
            d = self.lib_dir / 'skills' / name
            d.mkdir(parents=True)
            (d / 'SKILL.md').write_text(f'---\nname: {name}\ndescription: {desc}\n---\nBody of {name}\n', encoding='utf-8')
        self.lib = library.Library(self.lib_dir)

    def test_track1_jev_sidecar_wired_into_session_and_commands(self):
        transport = _FakeJevTransport(winner='skill:alpha')
        sidecar = jev_sidecar.JevSidecar(mode='off', transport=transport, project_id='proj')
        provider = _FakeProvider([
            {'text': 'off reply', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'shadow reply', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'advisory reply', 'calls': [], 'usage': {'input': 10, 'output': 5}},
        ])
        sess = loop.Session(provider, tools.Tools(self.project, lambda *a: True), library=self.lib, sidecar=sidecar)

        # Off mode: zero sidecar calls, clean briefing
        sess.turn('Run alpha task')
        self.assertEqual(transport.calls, 0)
        self.assertNotIn('Advisory sidecar', provider.seen_instructions[-1])

        # Shadow mode: calls transport, records only, zero prompt change
        sidecar.set_mode('shadow')
        sess.turn('Run alpha task')
        self.assertEqual(transport.calls, 1)
        self.assertNotIn('Advisory sidecar', provider.seen_instructions[-1])

        # Advisory mode: injects labeled non-authoritative recommendation
        sidecar.set_mode('advisory')
        sess.turn('Run alpha task')
        self.assertEqual(transport.calls, 2)
        self.assertIn('skill:alpha', provider.seen_instructions[-1])

        # Lifecycle invalidation & kill switch via /jev command
        out = io.StringIO()
        term = cli.Terminal(ask=lambda *_: '', out=out, fancy=False)
        ctx = commands.Context(sess, term, self.store, self.project, {}, self.lib, lambda t, **kw: sess.turn(t, **kw), sidecar=sidecar)
        commands.jev_cmd(ctx, 'status')
        commands.jev_cmd(ctx, 'key ts-test-key-123')
        self.assertEqual(self.store.load()['typesafe']['api_key'], 'ts-test-key-123')
        self.assertNotIn('openai', self.store.load())
        commands.jev_cmd(ctx, 'kill')
        self.assertEqual(sidecar.mode, 'off')
        self.assertTrue(sidecar.killed)
        commands.jev_cmd(ctx, 'mode advisory')
        self.assertEqual(sidecar.mode, 'off')
        self.assertIn('kill switch', out.getvalue().lower())

    def test_track2_hooks_block_tool_and_turn_without_weakening_permissions(self):
        gdir = self.project / '.genome'
        gdir.mkdir()
        blocker = self.project / 'block_hook.py'
        blocker.write_text('import sys; sys.stderr.write("blocked by policy"); sys.exit(2)\n', encoding='utf-8')
        (gdir / 'hooks.json').write_text(json.dumps({
            'hooks': {
                'pre_tool': [{'id': 'deny-write', 'command': [sys.executable, '-B', '-S', str(blocker)], 'matcher': 'write_file', 'enabled': True}],
                'pre_turn': [{'id': 'deny-turn', 'command': [sys.executable, '-B', '-S', str(blocker)], 'enabled': False}],
            }
        }), encoding='utf-8')

        reg = hooks.HookRegistry(self.project)
        t = tools.Tools(self.project, lambda *a: True, hooks=reg)
        t.mode = 'auto'
        res = t.call('write_file', {'path': 'a.txt', 'content': 'nope'})
        self.assertTrue(res.startswith('REFUSED: blocked by hook'))
        self.assertFalse((self.project / 'a.txt').exists())

        # Enable pre_turn hook -> blocks Session.turn cleanly
        self.assertTrue(reg.enable('deny-turn'))
        provider = _FakeProvider()
        sess = loop.Session(provider, t, hooks=reg)
        turn_res = sess.turn('do something')
        self.assertEqual(turn_res['outcome'], 'cancelled')
        self.assertEqual(len(provider.seen_instructions), 0)

    def test_track2_mcp_connect_tool_permission_gate_and_disconnect(self):
        gdir = self.project / '.genome'
        gdir.mkdir()
        srv = self.project / 'fake_mcp.py'
        srv.write_text(_FAKE_MCP_SERVER, encoding='utf-8')
        (gdir / 'mcp.json').write_text(json.dumps({
            'servers': {
                'demo': {'command': [sys.executable, '-B', '-S', str(srv)], 'enabled': True, 'timeout': 10}
            }
        }), encoding='utf-8')

        reg = mcp.McpRegistry(self.project, user_home=self.store.directory)
        self.addCleanup(reg.close_all)
        approvals = []
        t = tools.Tools(self.project, lambda k, s, d: (approvals.append(s), True)[1], mcp_registry=reg)
        sess = loop.Session(_FakeProvider(), t, mcp_registry=reg)
        out = io.StringIO()
        term = cli.Terminal(ask=lambda *_: '', out=out, fancy=False)
        ctx = commands.Context(sess, term, self.store, self.project, {}, self.lib, lambda x, **kw: sess.turn(x, **kw), mcp_registry=reg)

        commands.mcp_cmd(ctx, 'connect demo')
        self.assertIn('mcp__demo__echo', [s['name'] for s in sess.specs])

        # Readonly mode refuses MCP tool call
        t.mode = 'readonly'
        refused = t.call('mcp__demo__echo', {'msg': 'hi'})
        self.assertTrue(refused.startswith('REFUSED:'))

        # Ask mode prompts for approval and succeeds when approved
        t.mode = 'ask'
        ok = t.call('mcp__demo__echo', {'msg': 'hello'})
        self.assertIn('ECHO:hello', ok)
        self.assertTrue(any('mcp__demo__echo' in s for s in approvals))

        commands.mcp_cmd(ctx, 'disconnect demo')
        self.assertNotIn('mcp__demo__echo', [s['name'] for s in sess.specs])

    def test_track2_repl_multiline_and_schedule_commands(self):
        provider = _FakeProvider([
            {'text': 'multiline ok', 'calls': [], 'usage': {'input': 12, 'output': 4}},
            {'text': 'scheduled ok', 'calls': [], 'usage': {'input': 10, 'output': 4}},
        ])
        out = io.StringIO()
        lines = iter([
            'first line\\',
            'second line',
            '/schedule once 0.01 Run check summary',
            '/schedule list',
            '/schedule run',
            '/quit',
        ])
        term = cli.Terminal(ask=lambda _p='': next(lines), out=out, fancy=False)
        rc = cli.repl(provider, self.store, term, self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        # First prompt combined across two lines
        self.assertEqual(provider.seen_history[0][0]['text'], 'first line\nsecond line')
        self.assertIn('Scheduled one-shot task', out.getvalue())

    def test_track3_verify_command_and_migrate_cli(self):
        # Write a clean Python module and markdown file inside project
        (self.project / 'sample.py').write_text('def add(a, b):\n    return a + b\n', encoding='utf-8')
        (self.project / 'README.md').write_text('# Demo\nSee [sample](sample.py).\n', encoding='utf-8')
        sess = loop.Session(_FakeProvider(), tools.Tools(self.project, lambda *a: True))
        out = io.StringIO()
        term = cli.Terminal(ask=lambda *_: '', out=out, fancy=False)
        ctx = commands.Context(sess, term, self.store, self.project, {}, self.lib, lambda x, **kw: sess.turn(x, **kw))

        commands.verify_cmd(ctx, 'packs')
        commands.verify_cmd(ctx, 'pack python-module-pack sample.py')
        commands.verify_cmd(ctx, 'pack docs-integrity-pack README.md')
        rendered = out.getvalue()
        self.assertIn('python-module-pack', rendered)
        self.assertIn('Pack python-module-pack PASSED', rendered)
        self.assertIn('Pack docs-integrity-pack PASSED', rendered)
        self.assertIn('Unverified:', rendered)

        # CLI `python -B -S -m genome migrate inspect` on a real v2 Engine DB
        db_path = self.project / 'core.sqlite'
        eng = Engine(db_path, mode='fixture')
        eng.close()
        proc = subprocess.run(
            [sys.executable, '-B', '-S', '-m', 'genome', 'migrate', 'inspect', str(db_path)],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        info = json.loads(proc.stdout)
        self.assertEqual(info['schema_version'], 2)
        self.assertTrue(info['integrity_ok'])

    def test_pre_push_regressions_logout_mcp_user_dir_and_jev_once_per_turn(self):
        """Verify supervisor regressions: typesafe logout/status/clear, user ~/.genome/mcp.json, and JEV once-per-turn + /plan bypass."""
        # 1. `genome status` shows typesafe key, `/jev key clear` clears it, and `genome logout` removes it
        self.store.update(typesafe={'api_key': 'ts-secret-1'})
        out_status = io.StringIO()
        self.assertEqual(cli.main(['status'], term=cli.Terminal(out=out_status, fancy=False), store=self.store, project=self.project), 0)
        self.assertIn('TypeSafe (JEV): API key saved', out_status.getvalue())

        out_logout = io.StringIO()
        self.assertEqual(cli.main(['logout'], term=cli.Terminal(out=out_logout, fancy=False), store=self.store, project=self.project), 0)
        self.assertNotIn('typesafe', self.store.load())

        # `/jev key clear` inside session also removes typesafe key
        self.store.update(typesafe={'api_key': 'ts-secret-2'})
        sidecar_cmd = jev_sidecar.JevSidecar(mode='off')
        sess_cmd = loop.Session(_FakeProvider(), tools.Tools(self.project, lambda *a: True), sidecar=sidecar_cmd)
        out_cmd = io.StringIO()
        ctx = commands.Context(sess_cmd, cli.Terminal(out=out_cmd, fancy=False), self.store, self.project, {}, self.lib, lambda *a, **k: None, sidecar=sidecar_cmd)
        commands.jev_cmd(ctx, 'key clear')
        self.assertNotIn('typesafe', self.store.load())
        self.assertIn('Removed saved TypeSafe API key.', out_cmd.getvalue())

        # 2. User-level MCP config at store.directory / 'mcp.json' (i.e. ~/.genome/mcp.json) loads in cli.repl()
        srv = self.project / 'user_mcp.py'
        srv.write_text(_FAKE_MCP_SERVER, encoding='utf-8')
        self.store.directory.mkdir(parents=True, exist_ok=True)
        (self.store.directory / 'mcp.json').write_text(json.dumps({
            'servers': {'user_demo': {'command': [sys.executable, '-B', '-S', str(srv)], 'enabled': True}}
        }), encoding='utf-8')
        out_repl = io.StringIO()
        cmds = iter(['/mcp status', '/quit'])
        rc = cli.repl(_FakeProvider(), self.store, cli.Terminal(ask=lambda _='': next(cmds), out=out_repl, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        self.assertIn('user_demo', out_repl.getvalue())

        # 3. JEV sidecar fires at most ONCE across a multi-step tool turn, and bypasses readonly (/plan) and custom commands
        transport = _FakeJevTransport(winner='skill:alpha')
        sidecar = jev_sidecar.JevSidecar(mode='advisory', transport=transport, project_id='proj')
        multi_provider = _FakeProvider([
            {'text': '', 'calls': [{'id': 'c1', 'name': 'list_files', 'arguments': {'path': '.'}}], 'usage': {'input': 10, 'output': 5}},
            {'text': 'done after tool', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'plan reply', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'custom cmd reply', 'calls': [], 'usage': {'input': 10, 'output': 5}},
        ])
        t = tools.Tools(self.project, lambda *a: True)
        sess = loop.Session(multi_provider, t, library=self.lib, sidecar=sidecar)
        sess.turn('Inspect project for alpha')
        self.assertEqual(transport.calls, 1)  # two provider steps, only ONE sidecar call

        # Readonly (/plan) bypasses sidecar
        t.mode = 'readonly'
        sess.turn('Plan alpha refactor')
        self.assertEqual(transport.calls, 1)

        # Custom command (context_complete=False) bypasses sidecar
        t.mode = 'ask'
        sess.turn('Custom command body', owner_input='arg', context_complete=False)
        self.assertEqual(transport.calls, 1)

    def test_jev_dotenv_import_live_toggle_and_systemone_endpoint(self):
        """Verify /v1/systemone endpoint, .env.local key import (zero secret echo), and /jev live on|off fail-closed gating."""
        self.assertEqual(jev_sidecar.DEFAULT_BASE_URL, 'https://api.typesafe.ai/v1/systemone')

        # Parse .env.local with quotes and comments
        env_file = self.project / '.env.local'
        env_file.write_text('# local secrets\nTYPESAFE_API_KEY="ts-fake-dotenv-secret-999"\n', encoding='utf-8')
        self.assertEqual(jev_sidecar.read_dotenv_key(env_file), 'ts-fake-dotenv-secret-999')

        transport = jev_sidecar.JevHTTPTransport(store=self.store)
        self.assertFalse(transport.allow_live)
        sidecar = jev_sidecar.JevSidecar(mode='off', transport=transport, project_id='proj')
        sess = loop.Session(_FakeProvider(), tools.Tools(self.project, lambda *a: True), sidecar=sidecar)
        out = io.StringIO()
        ctx = commands.Context(sess, cli.Terminal(out=out, fancy=False), self.store, self.project, {}, self.lib, lambda *a, **k: None, sidecar=sidecar)

        # Live toggle fails closed before key is saved
        commands.jev_cmd(ctx, 'live on')
        self.assertFalse(transport.allow_live)
        self.assertIn('No TypeSafe API key saved', out.getvalue())

        # Import key from .env.local without printing the secret value
        commands.jev_cmd(ctx, 'key import')
        self.assertEqual(self.store.load()['typesafe']['api_key'], 'ts-fake-dotenv-secret-999')
        self.assertNotIn('ts-fake-dotenv-secret-999', out.getvalue())

        # Enable live dispatch, check status, then reset_permissions disables live again
        commands.jev_cmd(ctx, 'live on')
        self.assertTrue(transport.allow_live)
        commands.jev_cmd(ctx, 'status')
        self.assertIn('enabled', out.getvalue())
        ctx.reset_permissions()
        self.assertFalse(transport.allow_live)

        # Re-enable then kill switch disables both mode and live
        commands.jev_cmd(ctx, 'live on')
        commands.jev_cmd(ctx, 'mode shadow')
        commands.jev_cmd(ctx, 'kill')
        self.assertFalse(transport.allow_live)
        self.assertEqual(sidecar.mode, 'off')

    def test_track1_jev_bounded_context_ranking_in_session(self):
        """Wire JEV rank_context into live Session/Cognition turns: off/shadow/advisory parity, bounded reordering, protected preservation, live revalidation, and fault fallback."""
        cog = cognition.Cognition(self.project)
        self.addCleanup(cog.close)
        # Direct owner notation (protected; lives in memory.sqlite, never reordered or dropped)
        cog.notate('Always preserve schema migration rollback invariants for alpha.')

        # Seed 4 eligible inquiry entries sharing the query keyword "alpha" so all 4 match lexically,
        # while default max_context_candidates=3 would omit #4 without JEV bounded reranking.
        for idx, fname in enumerate(('alpha_a.py', 'alpha_b.py', 'alpha_c.py', 'alpha_d.py'), start=1):
            cog.record_journal(
                prompt=f'Fix alpha module {fname}',
                outcome='passed',
                changed_files=[fname],
                check_rounds=2,
                run_id=f'run-rel-{idx}',
                task_id=f'task-rel-{idx}',
            )
        created = cog.synthesize_abstractions()
        self.assertEqual(len(created), 4)

        query = 'alpha check repair'
        baseline_ctx = cog.inquiry_store.select_context(query, scope_id=cog.scope)
        self.assertEqual(len(baseline_ctx.candidates), 3)
        baseline_ids = [c['entry_id'] for c in baseline_ctx.candidates]
        all_ids = [c['entry_id'] for c in created]
        omitted_id = next(eid for eid in all_ids if eid not in baseline_ids)

        class _DualTransport:
            def __init__(self, boosted_id):
                self.boosted_id = boosted_id
                self.catalog_calls = 0
                self.relevance_calls = 0
                self.fail_relevance = False

            def request(self, payload, timeout, cancelled):
                if 'snippets' in payload['state']:
                    self.relevance_calls += 1
                    if self.fail_relevance:
                        raise TimeoutError('simulated timeout')
                    snips = payload['state']['snippets']
                    answers = {
                        f'relevance_{i}': {
                            'type': 'noul',
                            'noul': 0.96 if s['id'] == self.boosted_id else (0.72 if i == 0 else 0.35),
                        }
                        for i, s in enumerate(snips)
                    }
                    return json.dumps({
                        'model': payload['model'],
                        'answers': answers,
                        'usage': {'input_tokens': 55, 'output_tokens': 0},
                    }).encode('utf-8')
                self.catalog_calls += 1
                cands = [c['id'] for c in payload['state']['candidates']]
                other = (1.0 - 0.92) / (len(cands) - 1)
                probs = {c: (0.92 if c == cands[0] else other) for c in cands}
                conf = (0.92 - 1.0 / len(cands)) / (1.0 - 1.0 / len(cands))
                return json.dumps({
                    'model': payload['model'],
                    'answers': {
                        'choice': {'type': 'choice', 'choice': cands[0], 'probabilities': probs, 'confidence': conf},
                        'applicable': {'type': 'noul', 'noul': 0.90},
                    },
                    'usage': {'input_tokens': 40, 'output_tokens': 0},
                }).encode('utf-8')

        transport = _DualTransport(boosted_id=omitted_id)
        sidecar = jev_sidecar.JevSidecar(mode='off', transport=transport, project_id='proj')
        t = tools.Tools(self.project, lambda *a: True)

        # 1. Off / shadow / advisory all keep exact deterministic baseline ordering
        provider = _FakeProvider([
            {'text': 'off ok', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'shadow ok', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'advisory ok', 'calls': [], 'usage': {'input': 10, 'output': 5}},
        ])
        sess = loop.Session(provider, t, library=self.lib, cognition=cog, sidecar=sidecar)
        sess.notes['agents'] = 'Standing owner note: never drop rollback checks.'

        sess.turn(query)
        off_instr = provider.seen_instructions[-1]
        self.assertEqual(transport.relevance_calls, 0)
        self.assertIn(baseline_ids[0], off_instr)
        self.assertNotIn(omitted_id, off_instr)

        sidecar.set_mode('shadow')
        sess.turn(query)
        shadow_instr = provider.seen_instructions[-1]
        self.assertEqual(transport.relevance_calls, 1)
        self.assertEqual(shadow_instr, off_instr)

        sidecar.set_mode('advisory')
        sess.turn(query)
        adv_instr = provider.seen_instructions[-1]
        self.assertEqual(transport.relevance_calls, 1)  # advisory does not invoke relevance ranking
        self.assertNotIn(omitted_id, adv_instr)

        # 2. Bounded mode: reorders optional inquiry candidates (promoting omitted_id to #1),
        #    preserves protected direct owner notation + standing notes, fires ONCE across a 2-step turn,
        #    records accurate RequestExposure, and honors live mid-turn withdrawal on step 2.
        sidecar.set_mode('bounded')
        withdrew = {'done': False}

        def _withdraw_hook(name):
            if not withdrew['done']:
                withdrew['done'] = True
                cog.forget_source(omitted_id, target_kind='entry')
            return 'withdrew'

        t.extras['trigger_forget'] = _withdraw_hook
        bounded_specs = list(sess.specs) + [{'name': 'trigger_forget', 'description': 'test helper', 'parameters': {'type': 'object', 'properties': {'name': {'type': 'string'}}}}]
        bounded_provider = _FakeProvider([
            {'text': '', 'calls': [{'id': 'c-forget', 'name': 'trigger_forget', 'arguments': {'name': 'x'}}], 'usage': {'input': 10, 'output': 5}},
            {'text': 'bounded done', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'readonly plan', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'custom cmd', 'calls': [], 'usage': {'input': 10, 'output': 5}},
            {'text': 'fault fallback', 'calls': [], 'usage': {'input': 10, 'output': 5}},
        ])
        sess2 = loop.Session(bounded_provider, t, library=self.lib, cognition=cog, sidecar=sidecar, specs=bounded_specs)
        sess2.notes['agents'] = 'Standing owner note: never drop rollback checks.'

        sess2.turn(query)
        self.assertEqual(transport.relevance_calls, 2)  # ONCE across the 2-step turn!
        step1_instr = bounded_provider.seen_instructions[0]
        step2_instr = bounded_provider.seen_instructions[1]
        # Protected notes & direct owner notations stay intact and BEFORE candidate context
        self.assertIn('Standing owner note: never drop rollback checks.', step1_instr)
        self.assertIn('Direct owner notations (verified owner statements):', step1_instr)
        self.assertIn('Always preserve schema migration rollback invariants for alpha.', step1_instr)
        self.assertLess(
            step1_instr.index('Direct owner notations (verified owner statements):'),
            step1_instr.index('Candidate inquiry context'),
        )
        # JEV promoted omitted_id into slot #1 (before baseline_ids[0]) while keeping <= 3 candidates
        self.assertIn(omitted_id, step1_instr)
        self.assertLess(step1_instr.index(omitted_id), step1_instr.index(baseline_ids[0]))
        cand_section = step1_instr.split('Candidate inquiry context', 1)[1]
        self.assertEqual(cand_section.count('\n- ['), 3)
        # RequestExposure recorded for step 1 includes omitted_id
        first_ast = next(item for item in sess2.history if item.get('role') == 'assistant')
        self.assertIn(omitted_id, first_ast.get('candidate_refs', ()))
        # Live mid-turn withdrawal excluded omitted_id on step 2 without calling JEV again
        self.assertNotIn(omitted_id, step2_instr)
        self.assertEqual(transport.relevance_calls, 2)

        # 3. Bypass readonly (/plan) and custom commands (context_complete=False)
        t.mode = 'readonly'
        sess2.turn(query)
        self.assertEqual(transport.relevance_calls, 2)
        t.mode = 'ask'
        sess2.turn(query, owner_input='arg', context_complete=False)
        self.assertEqual(transport.relevance_calls, 2)

        # 4. Transport failure fails open cleanly to deterministic lexical order
        transport.fail_relevance = True
        sess2.turn(query)
        self.assertEqual(transport.relevance_calls, 3)
        fallback_instr = bounded_provider.seen_instructions[-1]
        self.assertIn(baseline_ids[0], fallback_instr)
        self.assertLess(fallback_instr.index(baseline_ids[0]), fallback_instr.index(baseline_ids[1]))


if __name__ == '__main__':
    unittest.main()
