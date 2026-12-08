"""TDD tests for PRD 0001 Wave 3: Headless CLI (-p/run/--json), Resume Flags, Subcommand Parity & REPL Completion."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from genome import cli, completion, extensions, library, mcp, sessions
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
        return [('gpt-4o', 'GPT-4o'), ('o3-mini', 'o3 Mini')]

    def respond(self, instructions, history, specs=(), on_text=None):
        self.instructions.append(instructions)
        self.seen.append(json.loads(json.dumps(history)))
        reply = self.replies.pop(0) if self.replies else {'text': 'headless answer', 'calls': [], 'usage': {'input': 500, 'output': 100}}
        if reply.get('text') and on_text:
            on_text(reply['text'])
        return reply


class HeadlessCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        self.store = Store(base / 'home')
        self.store.update(provider='openai', openai={'api_key': 'sk-fake'}, models={'openai': 'gpt-4o'})

    def _run_main(self, argv, provider=None, stdin_text=None, answers=()):
        out = io.StringIO()
        ans = list(answers)
        term = cli.Terminal(ask=lambda _='': ans.pop(0) if ans else '/quit', out=out, fancy=False)
        prov = provider or FakeProvider()
        with mock.patch.object(cli, 'connect', return_value=prov):
            rc = cli.main(argv, term=term, store=self.store, project=self.project, stdin_text=stdin_text)
        return rc, out.getvalue(), prov

    def test_project_hooks_run_headless_only_with_the_hooks_flag(self):
        gdir = self.project / '.genome'
        gdir.mkdir(exist_ok=True)
        (gdir / 'hooks.json').write_text(json.dumps({'hooks': {'pre_tool': [
            {'id': 'no-writes', 'matcher': 'write_file', 'command': [sys.executable, '-c', 'import sys; sys.exit(2)']}]}}), encoding='utf-8')
        write = lambda name: FakeProvider([{'text': '', 'calls': [{'id': 'c1', 'name': 'write_file', 'arguments': {'path': name, 'content': 'x'}}]},
                                           {'text': 'done', 'calls': []}])
        self._run_main(['-p', 'write', '--permissions', 'auto'], provider=write('paused.txt'))
        self.assertTrue((self.project / 'paused.txt').exists())          # default stays paused
        rc, _, _ = self._run_main(['-p', 'write', '--permissions', 'auto', '--hooks'], provider=write('hooked.txt'))
        self.assertEqual(rc, 0)
        self.assertFalse((self.project / 'hooked.txt').exists())
        _, text, _ = self._run_main(['help'])
        self.assertIn('--hooks', text)

    def test_headless_print_mode_defaults_readonly_and_supports_stdin_and_json(self):
        # 1. Default headless mode is readonly: attempted write is refused cleanly
        prov = FakeProvider([
            {'text': '', 'calls': [{'id': 'c1', 'name': 'write_file', 'arguments': {'path': 'blocked.txt', 'content': 'no'}}]},
            {'text': 'Refused as readonly.', 'calls': [], 'usage': {'input': 400, 'output': 50}},
        ])
        rc, output, _ = self._run_main(['-p', 'review this', '--json', '--effort', 'high'], provider=prov, stdin_text='diff line 1')
        self.assertEqual(rc, 0)
        self.assertFalse((self.project / 'blocked.txt').exists())
        payload = json.loads(output)
        self.assertEqual(payload['text'], 'Refused as readonly.')
        self.assertEqual(payload['exit_code'], 0)
        self.assertIn('usage', payload)
        self.assertIn('cost_estimate', payload)
        self.assertIn('diff line 1', prov.seen[0][0]['text'])
        self.assertEqual(prov.effort, 'high')

        # 2. Explicit --permissions edits allows writes in headless `genome run`
        prov2 = FakeProvider([
            {'text': '', 'calls': [{'id': 'c2', 'name': 'write_file', 'arguments': {'path': 'ok.txt', 'content': 'yes'}}]},
            {'text': 'Written.', 'calls': [], 'usage': {'input': 200, 'output': 20}},
        ])
        rc2, out2, _ = self._run_main(['run', 'write ok.txt', '--permissions', 'edits', '--model', 'o3-mini'], provider=prov2)
        self.assertEqual(rc2, 0)
        self.assertEqual((self.project / 'ok.txt').read_text(encoding='utf-8'), 'yes')
        self.assertEqual(prov2.model, 'o3-mini')
        self.assertIn('Written.', out2)

    def test_continue_and_resume_flags_restore_session_and_reset_permissions(self):
        shelf = sessions.Shelf(self.project)
        shelf.save('sess-1', {'name': 'old-work', 'provider': 'openai', 'model': 'gpt-4o',
                              'history': [{'role': 'user', 'text': 'prior context', 'origin': 'owner', 'owner_text': 'prior context'}],
                              'goal': None, 'todos': []})

        prov = FakeProvider([{'text': 'Continued!', 'calls': []}])
        rc, output, _ = self._run_main(['-c'], provider=prov, answers=['/status', 'next step', '/quit'])
        self.assertEqual(rc, 0)
        self.assertIn('Resumed old-work', output)
        self.assertIn('permissions  ask:', output)
        self.assertEqual(prov.seen[0][0]['text'], 'prior context')

        prov2 = FakeProvider([{'text': 'Resumed by id!', 'calls': []}])
        rc2, output2, _ = self._run_main(['--resume', 'sess-1'], provider=prov2, answers=['continue', '/quit'])
        self.assertEqual(rc2, 0)
        self.assertIn('Resumed old-work', output2)

    def test_outer_cli_parity_doctor_skill_plugin_and_mcp_subcommands(self):
        # 1. genome doctor --json
        rc, out, _ = self._run_main(['doctor', '--json'])
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertTrue(any(c['name'] == 'Python' and c['status'] == 'OK' for c in doc['checks']))

        # 2. genome skill install/list/disable/uninstall
        skill_src = Path(self.tmp.name) / 'my-skill'
        skill_src.mkdir()
        (skill_src / 'SKILL.md').write_text('---\nname: cli-skill\ndescription: From CLI.\n---\nBody.\n', encoding='utf-8')
        rc, out, _ = self._run_main(['skill', 'install', str(skill_src), '--project'])
        self.assertEqual(rc, 0)
        self.assertIn('Installed skill cli-skill', out)
        rc, out, _ = self._run_main(['skill', 'list'])
        self.assertIn('cli-skill', out)
        rc, out, _ = self._run_main(['skill', 'disable', 'cli-skill'])
        self.assertIn('Disabled skill cli-skill', out)
        rc, out, _ = self._run_main(['skill', 'uninstall', 'cli-skill'])
        self.assertIn('Uninstalled skill cli-skill', out)

        # 3. genome plugin install/list/uninstall
        plug_src = Path(self.tmp.name) / 'my-plug'
        plug_src.mkdir()
        (plug_src / 'plugin.json').write_text(json.dumps({'name': 'cliplug', 'version': '1.0.0', 'description': 'CLI plugin'}), encoding='utf-8')
        rc, out, _ = self._run_main(['plugin', 'install', str(plug_src), '--user', '--yes'])
        self.assertEqual(rc, 0)
        self.assertIn('Installed plugin cliplug', out)
        rc, out, _ = self._run_main(['plugin', 'list'])
        self.assertIn('cliplug', out)
        rc, out, _ = self._run_main(['plugin', 'uninstall', 'cliplug'])
        self.assertIn('Uninstalled plugin cliplug', out)

        # 4. genome mcp add/list/disable/enable/remove (strict argv list)
        rc, out, _ = self._run_main(['mcp', 'add', 'demo', '--project', '--', sys.executable, '-c', 'print(1)'])
        self.assertEqual(rc, 0)
        self.assertIn('Added MCP server demo', out)
        reg = mcp.McpRegistry(self.project, user_config_dir=self.store.directory)
        self.assertIn('demo', reg.configs)
        rc, out, _ = self._run_main(['mcp', 'disable', 'demo', '--project'])
        self.assertEqual(rc, 0)
        rc, out, _ = self._run_main(['mcp', 'remove', 'demo', '--project'])
        self.assertEqual(rc, 0)
        reg.reload()
        self.assertNotIn('demo', reg.configs)

        # 5. CLI error exit codes: bad --add-dir returns 2; failed skill subcommand returns 1; cancelled headless turn returns 130
        rc_bad_dir, out_bad_dir, _ = self._run_main(['-p', 'hi', '--add-dir', str(self.project / 'missing_dir')], stdin_text='')
        self.assertEqual(rc_bad_dir, 2)
        self.assertIn('Could not add directory', out_bad_dir)
        rc_bad_skill, _, _ = self._run_main(['skill', 'inspect', 'does-not-exist'])
        self.assertEqual(rc_bad_skill, 1)

        class _InterruptProvider(FakeProvider):
            def respond(self, instructions, history, specs=(), on_text=None):
                raise KeyboardInterrupt

        rc_int, _, _ = self._run_main(['-p', 'interrupt me'], provider=_InterruptProvider(), stdin_text='')
        self.assertEqual(rc_int, 130)


class CompletionAndHelpFilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        (self.project / 'src').mkdir()
        (self.project / 'src' / 'alpha.py').write_text('x = 1\n', encoding='utf-8')
        self.store = Store(base / 'home')

    def test_completer_suggests_commands_skills_and_at_files(self):
        lib = extensions.ExtensionRegistry(self.project, user_dir=self.store.directory, library_root=None)
        (self.project / '.genome' / 'skills' / 'deploy-now').mkdir(parents=True)
        (self.project / '.genome' / 'skills' / 'deploy-now' / 'SKILL.md').write_text('---\nname: deploy-now\ndescription: Deploy.\n---\n', encoding='utf-8')
        lib.reload()

        comp = completion.ReplCompleter(self.project, library=lib)
        self.assertIn('/doctor', comp.candidates('/doc'))
        self.assertIn('/deploy-now', comp.candidates('/dep'))
        self.assertIn('@src/alpha.py', comp.candidates('@src/al'))
        self.assertEqual(comp.complete('/doc', 0), '/doctor')
        # Safe attach/detach when readline is absent
        with mock.patch.dict(sys.modules, {'readline': None}):
            self.assertFalse(completion.install_readline_completer(comp))

    def test_help_query_filter_and_bare_slash_palette(self):
        prov = FakeProvider()
        answers = ['/help doctor', '/', '/quit']
        out = io.StringIO()
        rc = cli.repl(prov, self.store, cli.Terminal(ask=lambda _='': answers.pop(0), out=out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn('/doctor', text)
        self.assertIn('Slash commands', text)
        before_palette = text.split('Slash commands')[0]
        self.assertIn('/doctor', before_palette)
        self.assertNotIn('/worktree', before_palette)


if __name__ == '__main__':
    unittest.main()
