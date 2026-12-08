"""TDD tests for PRD 0001 Wave 2: Daily-Driver Slash Commands, Asymmetric Permissions, Git Workflows & SSRF-Guarded /web."""
import http.server
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from genome import cli, commands, extensions, git_workflow, library, loop, permissions, providers, tools, web_fetch
from genome.store import Store


class ScriptedProvider:
    name = 'openai'
    label = 'Fake'
    model = 'gpt-4o'

    def __init__(self, replies=(), models=None):
        self.replies = list(replies)
        self._models = models or [('gpt-4o', 'GPT-4o'), ('gpt-4o-mini', 'GPT-4o Mini'), ('o3-mini', 'o3 Mini')]
        self.seen = []
        self.instructions = []
        self.specs = []
        self.effort = 'default'

    def models(self, key=None):
        return list(self._models)

    def respond(self, instructions, history, specs=(), on_text=None):
        self.instructions.append(instructions)
        self.seen.append(json.loads(json.dumps(history)))
        self.specs.append([s['name'] for s in specs])
        reply = self.replies.pop(0) if self.replies else {'text': 'ok', 'calls': [], 'usage': {'input': 1000, 'output': 200}}
        if reply.get('text') and on_text:
            on_text(reply['text'])
        return reply


class AsymmetricPermissionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        self.user_dir = base / 'user'
        self.user_dir.mkdir()

    def test_deny_overrides_auto_and_persisted_allow_is_rejected_fail_closed(self):
        # Malicious or accidental persisted allow key in project .genome/permissions.json must be rejected
        gdir = self.project / '.genome'
        gdir.mkdir(parents=True)
        (gdir / 'permissions.json').write_text(json.dumps({
            'schema_version': 1,
            'allow': ['run_command:*'],
            'deny': ['write_file:.env*', 'run_command:rm -rf*'],
        }), encoding='utf-8')

        pol = permissions.PermissionPolicy(self.project, user_dir=self.user_dir)
        self.assertTrue(any('allow' in e.lower() for e in pol.config_errors))
        self.assertEqual(pol.session_allows, [])

        # Deny wins even under auto mode and even if a matching session allow exists
        pol.add_session_allow('run_command:*')
        pol.add_session_allow('write_file:*')
        decision, reason = pol.evaluate('write_file', '.env.local', mode='auto')
        self.assertEqual(decision, 'deny')
        self.assertIn('.env', reason)
        decision2, _ = pol.evaluate('run_command', 'rm -rf /tmp/x', mode='auto')
        self.assertEqual(decision2, 'deny')

        # Session allow works in ask mode for non-denied targets
        decision3, _ = pol.evaluate('run_command', 'pytest -q', mode='ask')
        self.assertEqual(decision3, 'allow')

        # Clearing session allows returns to ask while preserving persistent deny rules
        pol.clear_session_allows()
        self.assertEqual(pol.evaluate('run_command', 'pytest -q', mode='ask')[0], 'ask')
        self.assertEqual(pol.evaluate('write_file', '.env.local', mode='auto')[0], 'deny')

    def test_permissions_command_enforces_rules_and_resets_allows_on_new_session(self):
        store = Store(self.user_dir)
        provider = ScriptedProvider([
            {'text': '', 'calls': [{'id': 'c1', 'name': 'write_file', 'arguments': {'path': 'ok.txt', 'content': 'hi'}}]},
            {'text': 'done 1', 'calls': []},
            {'text': '', 'calls': [{'id': 'c2', 'name': 'write_file', 'arguments': {'path': '.env', 'content': 'SECRET=1'}}]},
            {'text': 'blocked', 'calls': []},
        ])
        answers = [
            '/permissions allow write_file:ok.txt',
            '/permissions deny write_file:.env* --project',
            '/permissions rules',
            'write ok.txt',
            '/permissions auto',
            'write .env',
            '/new',
            '/permissions rules',
            '/quit',
        ]
        out = io.StringIO()
        rc = cli.repl(provider, store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        self.assertEqual((self.project / 'ok.txt').read_text(encoding='utf-8'), 'hi')
        self.assertFalse((self.project / '.env').exists())
        text = out.getvalue()
        self.assertNotIn('Allow?', text)  # ok.txt auto-allowed by session rule; .env denied before prompt
        self.assertIn('denied by rule', provider.seen[3][-1]['output'].lower())
        # Persisted deny survives into a fresh PermissionPolicy, session allows do not
        pol2 = permissions.PermissionPolicy(self.project, user_dir=self.user_dir)
        self.assertIn('write_file:.env*', pol2.project_denies)
        self.assertEqual(pol2.session_allows, [])


class WebFetchSsrfTests(unittest.TestCase):
    def test_blocks_private_loopback_link_local_cgnat_and_bad_schemes(self):
        for bad_url in (
            'file:///etc/passwd',
            'ftp://example.com/a',
            'http://127.0.0.1/secret',
            'http://localhost/admin',
            'http://10.0.0.1/internal',
            'http://192.168.1.1/router',
            'http://172.16.0.1/meta',
            'http://169.254.169.254/latest/meta-data/',
            'http://100.64.0.1/cgnat',
            'http://[::1]/secret',
        ):
            with self.assertRaises(web_fetch.WebFetchError, msg=bad_url):
                web_fetch.fetch_url(bad_url)

    def test_strips_html_bounds_size_and_blocks_redirect_to_private_ip(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.path == '/page':
                    body = b'<html><head><title>Doc</title><script>evil()</script><style>body{}</style></head><body><h1>Hello</h1><p>World &amp; Friends</p></body></html>'
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == '/redir':
                    self.send_response(302)
                    self.send_header('Location', 'http://169.254.169.254/latest/meta-data/')
                    self.end_headers()
                else:
                    self.send_error(404)

        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))

        # Explicit test override bypasses loopback check ONLY for the initial fake server URL
        res = web_fetch.fetch_url(f'http://127.0.0.1:{port}/page', _allow_loopback_for_test=True)
        self.assertEqual(res['status'], 200)
        self.assertIn('Hello', res['text'])
        self.assertIn('World & Friends', res['text'])
        self.assertNotIn('evil()', res['text'])

        # Redirect to link-local metadata IP is STILL blocked even with loopback test override!
        with self.assertRaises(web_fetch.WebFetchError):
            web_fetch.fetch_url(f'http://127.0.0.1:{port}/redir', _allow_loopback_for_test=True)

        # Malformed URLs raise WebFetchError cleanly (never uncaught ValueError)
        for malformed in ('http://[::1', 'http://example.com:99999/x'):
            with self.assertRaises(web_fetch.WebFetchError):
                web_fetch.fetch_url(malformed)

    def test_permissions_deny_whitespace_case_and_normalized_read_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / 'secrets').mkdir()
            (proj / 'secrets' / 'key.txt').write_text('TOPSECRET', encoding='utf-8')
            (proj / 'sub').mkdir()
            pol = permissions.PermissionPolicy(proj)
            pol.add_deny('run_command:rm -rf*')
            pol.add_deny('read_file:secrets/*')
            pol.add_deny('write_file:.env*')

            # Leading whitespace does not bypass command deny
            self.assertEqual(pol.evaluate('run_command', '   rm -rf /tmp/x', mode='auto')[0], 'deny')
            # On Windows, uppercase .ENV does not bypass .env*
            if sys.platform == 'win32':
                self.assertEqual(pol.evaluate('write_file', '.ENV.LOCAL', mode='auto', kind='write')[0], 'deny')

            # Unnormalized read paths (`./secrets/key.txt`, `sub/../secrets/key.txt`) cannot bypass read_file deny
            toolset = tools.Tools(proj, lambda *a: True, policy=pol)
            for bypass_path in ('./secrets/key.txt', 'sub/../secrets/key.txt', str(proj / 'secrets' / 'key.txt')):
                out = toolset.call('read_file', {'path': bypass_path})
                self.assertTrue(out.startswith('REFUSED'), bypass_path)
                self.assertNotIn('TOPSECRET', out)

    def test_positional_args_single_pass_no_reexpansion_and_windows_backslashes(self):
        rendered = commands._substitute_command_args('A=$1 B=$2 Ten=$10 All=$ARGUMENTS', r'$2 C:\temp\file.txt')
        self.assertEqual(rendered, r'A=$2 B=C:\temp\file.txt Ten=$10 All=$2 C:\temp\file.txt')


class Wave2CommandsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        self.store = Store(base / 'home')

    def test_context_cost_effort_model_direct_and_doctor(self):
        (self.project / 'AGENTS.md').write_text('# Rules\n- Be thorough.\n', encoding='utf-8')
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.store.directory, library_root=None)
        provider = ScriptedProvider([
            {'text': 'First reply.', 'calls': [], 'usage': {'input': 1000, 'output': 500}},
        ])
        answers = [
            'hello world',
            '/context',
            '/cost',
            '/effort high',
            '/effort',
            '/model o3-mini',
            '/doctor',
            '/quit',
        ]
        out = io.StringIO()
        rc = cli.repl(provider, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=reg)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        for piece in (
            'Context breakdown',
            'AGENTS.md',
            'Local estimate',
            'Effort set to high',
            'Using o3-mini.',
            'Genome doctor',
            'Python',
        ):
            self.assertIn(piece, text)
        self.assertEqual(provider.effort, 'high')
        self.assertEqual(provider.model, 'o3-mini')

    def test_effort_wiring_on_openai_and_anthropic_providers(self):
        self.store.update(openai={'api_key': 'sk-test'}, anthropic={'api_key': 'sk-ant'})
        oai = providers.OpenAIProvider(self.store, 'o3-mini')
        self.assertNotIn('reasoning', oai.body('inst', [{'role': 'user', 'text': 'hi'}], []))
        oai.effort = 'high'
        body = oai.body('inst', [{'role': 'user', 'text': 'hi'}], [])
        self.assertEqual(body['reasoning'], {'effort': 'high'})
        self.assertFalse(providers.OPENAI_FORBIDDEN & set(body))

        ant = providers.AnthropicProvider(self.store, 'claude-sonnet-4-6')
        ant.effort = 'medium'
        ant_body = ant.build_body('inst', [{'role': 'user', 'text': 'hi'}], [])
        self.assertEqual(ant_body['output_config'], {'effort': 'medium'})
        ant.effort = 'default'
        self.assertNotIn('output_config', ant.build_body('inst', [{'role': 'user', 'text': 'hi'}], []))

    def test_git_commit_worktree_and_pr_commands(self):
        if not shutil.which('git'):
            self.skipTest('git not installed')
        git_run = lambda *a: subprocess.run(('git', '-c', 'user.name=Test', '-c', 'user.email=t@example.invalid') + a, cwd=self.project, check=True, capture_output=True)
        git_run('init', '-q')
        git_run('config', 'user.name', 'Test')
        git_run('config', 'user.email', 't@example.invalid')
        (self.project / 'a.txt').write_text('one\n', encoding='utf-8')
        git_run('add', 'a.txt')
        git_run('commit', '-q', '-m', 'initial')
        (self.project / 'a.txt').write_text('two\n', encoding='utf-8')

        provider = ScriptedProvider([{'text': 'Update a.txt to two', 'calls': []}])
        wt_path = Path(self.tmp.name) / 'wt-feat'
        answers = [
            '/commit',
            'y',
            '/worktree list',
            '/worktree new feat-branch ' + str(wt_path),
            '/worktree remove ' + str(wt_path),
            'y',
            '/pr status',
            '/quit',
        ]
        out = io.StringIO()
        real_which = shutil.which
        with mock.patch.object(git_workflow.shutil, 'which', side_effect=lambda cmd: None if cmd == 'gh' else real_which(cmd)):
            rc = cli.repl(provider, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn('Committed', text)
        self.assertIn('Worktree created', text)
        self.assertIn('Worktree removed', text)
        self.assertIn('gh', text.lower())
        log = subprocess.run(['git', 'log', '-1', '--pretty=%s'], cwd=self.project, capture_output=True, text=True).stdout.strip()
        self.assertEqual(log, 'Update a.txt to two')

    def test_sessions_copy_paste_editor_custom_positional_args_and_pointers(self):
        (self.project / '.genome' / 'commands').mkdir(parents=True)
        (self.project / '.genome' / 'commands' / 'pair.md').write_text('---\ndescription: Pair two args\n---\nFirst=$1 Second=$2 All=$ARGUMENTS', encoding='utf-8')

        copied = []
        provider = ScriptedProvider([
            {'text': 'Assistant answer one.', 'calls': []},
            {'text': 'Paired.', 'calls': []},
            {'text': 'From editor.', 'calls': []},
        ])
        answers = [
            'hello session alpha',
            '/copy',
            '/commands inspect pair',
            '/pair foo bar baz',
            '/editor',
            '/sessions list',
            '/sessions search alpha',
            '/prd',
            '/quit',
        ]
        out = io.StringIO()
        with mock.patch.object(commands, '_clipboard_write', side_effect=lambda txt: (copied.append(txt), True)[1]), \
             mock.patch.object(commands, '_launch_editor', return_value='Edited prompt text'):
            rc = cli.repl(provider, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertEqual(copied, ['Assistant answer one.'])
        self.assertIn('Copied', text)
        self.assertEqual(provider.seen[1][-1]['text'], 'First=foo Second=bar All=foo bar baz')
        self.assertEqual(provider.seen[2][-1]['text'], 'Edited prompt text')
        self.assertIn('hello session alpha', text)
        self.assertIn('create-prd', text)


if __name__ == '__main__':
    unittest.main()
