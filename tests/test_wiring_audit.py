"""End-to-end wiring regression tests covering every seam surfaced by the full-codebase wiring audit."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from genome import cli, cognition, commands, extensions, library, loop, mcp, permissions, sessions, timing, tools
from genome.store import Store


class FakeProvider:
    name = 'openai'
    label = 'Fake'
    model = 'gpt-4o'

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.seen = []
        self.instructions = []
        self.effort = 'default'

    def models(self, key=None):
        return [('gpt-4o', 'GPT-4o')]

    def respond(self, instructions, history, specs=(), on_text=None):
        self.instructions.append(instructions)
        self.seen.append(json.loads(json.dumps(history)))
        reply = self.replies.pop(0) if self.replies else {'text': 'ok', 'calls': []}
        if reply.get('text') and on_text:
            on_text(reply['text'])
        return reply


class WiringAuditRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        self.store = Store(base / 'home')
        self.store.update(provider='openai', openai={'api_key': 'sk-fake'}, models={'openai': 'gpt-4o'})

    def test_empty_truthiness_skills_disabled_commands_only_plugin_and_refresh_catalog(self):
        # Single skill disabled + commands-only plugin (no skills/agents -> bool(reg) is False!)
        sdir = self.project / '.genome' / 'skills' / 'solo'
        sdir.mkdir(parents=True)
        (sdir / 'SKILL.md').write_text('---\nname: solo\ndescription: Solo skill.\n---\nBody.\n', encoding='utf-8')
        pdir = Path(self.tmp.name) / 'cmdplug'
        (pdir / 'commands').mkdir(parents=True)
        (pdir / 'commands' / 'hello.md').write_text('---\ndescription: Say hi\n---\nHi $ARGUMENTS', encoding='utf-8')
        (pdir / 'plugin.json').write_text(json.dumps({'name': 'cmdplug', 'version': '1.0.0'}), encoding='utf-8')

        reg = extensions.ExtensionRegistry(self.project, user_dir=self.store.directory, library_root=None)
        reg.install_plugin(str(pdir), scope='user', confirm_fn=lambda _: True)
        reg.set_skill_enabled('solo', False, scope='project')
        self.assertFalse(bool(reg))  # truthiness is False because 0 active skills and 0 agents

        prov = FakeProvider()
        answers = ['/skills --disabled', '/skills --all', '/plugins list', '/plugins inspect cmdplug', '/skill solo', '/quit']
        out = io.StringIO()
        rc = cli.repl(prov, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=reg)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn('solo', text)
        self.assertIn('cmdplug v1.0.0', text)
        self.assertIn('currently disabled', text)

        # refresh_catalog strips use_skill/read_library when all skills/agents are disabled
        reg.set_skill_enabled('solo', True, scope='project')
        sess = loop.Session(FakeProvider(), tools.Tools(self.project, lambda *a: True), library=reg)
        self.assertIn('use_skill', {s['name'] for s in sess.specs})
        reg.set_skill_enabled('solo', False, scope='project')
        sess.refresh_catalog()
        self.assertNotIn('use_skill', {s['name'] for s in sess.specs})

    def test_at_file_refused_by_deny_rule_does_not_crash_repl_and_tool_name_deny_works(self):
        (self.project / '.env').write_text('SECRET=1\n', encoding='utf-8')
        prov = FakeProvider([{'text': 'Answered safely.', 'calls': []}])
        answers = ['/permissions deny read_file:.env* --project', 'check @.env please', '/quit']
        out = io.StringIO()
        rc = cli.repl(prov, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        self.assertIn('skipped: denied by rule', out.getvalue())
        self.assertNotIn('SECRET=1', prov.seen[0][0]['text'])

        # Scoped deny on `run_agent:reviewer` & absolute-path deny on `write_file`
        pol = permissions.PermissionPolicy(self.project, user_dir=self.store.directory)
        pol.add_deny('run_agent:reviewer')
        abs_target = (self.project / 'locked.txt').resolve().as_posix()
        pol.add_deny('write_file:' + abs_target)
        t = tools.Tools(self.project, lambda *a: True, extras={'run_agent': lambda name, task: 'RAN'}, policy=pol)
        t.mode = 'auto'
        self.assertTrue(t.call('run_agent', {'name': 'reviewer', 'task': 'check'}).startswith('REFUSED'))
        self.assertTrue(t.call('write_file', {'path': 'locked.txt', 'content': 'nope'}).startswith('REFUSED'))
        self.assertFalse((self.project / 'locked.txt').exists())

    def test_qualified_plugin_agent_and_model_run_agent_exposure_propagation(self):
        pdir = Path(self.tmp.name) / 'agplug'
        (pdir / 'agents').mkdir(parents=True)
        (pdir / 'agents' / 'scout.md').write_text('---\nname: scout\ndescription: Scout.\ntools: Read\n---\nScout instructions.\n', encoding='utf-8')
        (pdir / 'plugin.json').write_text(json.dumps({'name': 'agplug', 'version': '1.0.0'}), encoding='utf-8')
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.store.directory, library_root=None)
        reg.install_plugin(str(pdir), scope='user', confirm_fn=lambda _: True)

        # 1. CLI `/agent agplug:scout` works
        prov = FakeProvider([{'text': 'Scout report.', 'calls': []}])
        out = io.StringIO()
        answers = ['/agent agplug:scout inspect repo', '/quit']
        rc = cli.repl(prov, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=reg)
        self.assertEqual(rc, 0)
        self.assertIn('Agent agplug:scout finished', out.getvalue())

        # 2. Model-initiated `run_agent` tool call attaches child exposure to parent tool_item
        cog = cognition.Cognition(self.project)
        self.addCleanup(cog.close)
        note = cog.notate('Always call the release bundle a comet archive', kind='terminology')
        prov2 = FakeProvider([
            {'text': '', 'calls': [{'id': 'c1', 'name': 'run_agent', 'arguments': {'name': 'agplug:scout', 'task': 'check comet archive'}}]},
            {'text': 'Child saw comet archive.', 'calls': []},
            {'text': 'Parent done.', 'calls': []},
        ])
        sess = loop.Session(prov2, tools.Tools(self.project, lambda *a: True), library=reg, cognition=cog)
        sess.turn('delegate comet archive check')
        tool_items = [m for m in sess.history if m.get('role') == 'tool' and m.get('name') == 'run_agent']
        self.assertEqual(len(tool_items), 1)
        self.assertIn('exposure_id', tool_items[0])
        source_ids = [r['source_id'] if isinstance(r, dict) else r for r in tool_items[0].get('source_refs', [])]
        self.assertIn(note['source_id'], source_ids)
        # Also verify `/context` sees non-zero recalled tokens on `sess._recalled`
        self.assertGreater(len(sess._recalled), 0)

    def test_cli_subcommands_headless_resume_flag_validation_effort_and_mcp_reload(self):
        # 1. `genome demo` works through cli.main (entrypoint parity)
        out_demo = io.StringIO()
        with mock.patch('sys.stdout', out_demo):
            rc_demo = cli.main(['demo'], term=cli.Terminal(out=out_demo, fancy=False), store=self.store, project=self.project)
        self.assertEqual(rc_demo, 0)

        # 2. Headless `-c -p` restores prior session history; interactive `--json` and `--permissions auto` return 2
        shelf = sessions.Shelf(self.project)
        shelf.save('s-prev', {'name': 'prev', 'provider': 'openai', 'model': 'gpt-4o',
                              'history': [{'role': 'user', 'text': 'earlier fact', 'origin': 'owner', 'owner_text': 'earlier fact'}],
                              'goal': None, 'todos': []})
        prov = FakeProvider([{'text': 'Continued headlessly.', 'calls': []}])
        out = io.StringIO()
        with mock.patch.object(cli, 'connect', return_value=prov):
            rc = cli.main(['-c', '-p', 'now summarize'], term=cli.Terminal(out=out, fancy=False), store=self.store, project=self.project, stdin_text='')
        self.assertEqual(rc, 0)
        self.assertEqual(prov.seen[0][0]['text'], 'earlier fact')

        out2 = io.StringIO()
        self.assertEqual(cli.main(['--json'], term=cli.Terminal(out=out2, fancy=False), store=self.store, project=self.project), 2)
        self.assertEqual(cli.main(['--permissions', 'auto'], term=cli.Terminal(out=out2, fancy=False), store=self.store, project=self.project), 2)

        # 3. Effort persists in settings and survives /provider switch
        p1 = FakeProvider()
        p2 = FakeProvider()
        out3 = io.StringIO()
        answers = ['/effort high', '/status', '/config', '/provider', '1', '/quit']
        rc3 = cli.repl(p1, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out3, fancy=False),
                       self.project, connect_provider=lambda *a, **k: p2, library=library.Library(None))
        self.assertEqual(rc3, 0)
        self.assertEqual(p2.effort, 'high')
        self.assertIn('effort       high', out3.getvalue())

        # 4. Bookkeeper timing handles >32 tools cleanly without error
        tm = timing.Timing(self.project)
        big_tools = ['mcp__srv__t%02d' % i for i in range(45)]
        prof = tm.profile('openai', 'gpt-4o', big_tools, 'pytest')
        self.assertLessEqual(len(prof['tools']), 32)
        run_id = tm.start(prof)
        self.assertIsNotNone(run_id)
        tm.end(run_id, 'passed')
        self.assertEqual(tm.errors, 0)

        # 5. McpRegistry.reload() disconnects removed servers
        cfg_path = self.project / '.genome' / 'mcp.json'
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps({'servers': {'s1': {'command': [sys.executable, '-c', 'pass']}}}), encoding='utf-8')
        closed = []

        class _FakeClient:
            def initialize(self): return {}
            def list_tools(self): return [{'name': 'ping', 'description': 'p', 'inputSchema': {'type': 'object', 'properties': {}}}]
            def close(self): closed.append(True)

        mreg = mcp.McpRegistry(self.project, user_config_dir=self.store.directory, client_factory=lambda cfg: _FakeClient())
        mreg.connect('s1')
        self.assertTrue(mreg.tool_specs())
        cfg_path.write_text(json.dumps({'servers': {}}), encoding='utf-8')
        mreg.reload()
        self.assertEqual(mreg.tool_specs(), [])
        self.assertEqual(closed, [True])


if __name__ == '__main__':
    unittest.main()
