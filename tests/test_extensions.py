"""TDD tests for PRD 0001 Wave 1: 4-tier Skills Engine & Fail-Closed Plugin Runtime."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from genome import cli, commands, extensions, hooks, library, loop, mcp, tools
from genome.store import Store


class ScriptedProvider:
    name = 'fake'
    label = 'Fake'
    model = 'fake-1'

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.seen = []
        self.instructions = []
        self.specs = []

    def models(self, key=None):
        return [('fake-1', 'Fake 1')]

    def respond(self, instructions, history, specs=(), on_text=None):
        self.instructions.append(instructions)
        self.seen.append(json.loads(json.dumps(history)))
        self.specs.append([s['name'] for s in specs])
        reply = self.replies.pop(0) if self.replies else {'text': 'ok', 'calls': []}
        if reply.get('text') and on_text:
            on_text(reply['text'])
        return reply


def _make_skill(root: Path, name: str, description: str, body: str = '# Body\nDo it.\n', extra: dict | None = None):
    folder = root / 'skills' / name
    folder.mkdir(parents=True, exist_ok=True)
    desc_block = description if '\n' not in description else '|\n' + '\n'.join('  ' + ln for ln in description.splitlines())
    content = f'---\nname: {name}\ndescription: {desc_block}\n---\n\n{body}'
    (folder / 'SKILL.md').write_text(content, encoding='utf-8')
    for rel, text in (extra or {}).items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
    return folder


class FrontmatterTests(unittest.TestCase):
    def test_multiline_block_and_folded_scalars_and_lists(self):
        raw = (
            '---\n'
            'name: multi-skill\n'
            'description: |\n'
            '  First line of description.\n'
            '  Second line of description.\n'
            'summary: >\n'
            '  Folded line one\n'
            '  folded line two.\n'
            '\n'
            '  New paragraph.\n'
            'tools:\n'
            '  - Read\n'
            '  - Grep\n'
            'tags: [alpha, beta]\n'
            '---\n\n'
            '# Skill Body\n'
        )
        fields, body = library.front_matter(raw)
        self.assertEqual(fields['name'], 'multi-skill')
        self.assertEqual(fields['description'], 'First line of description.\nSecond line of description.')
        self.assertEqual(fields['summary'], 'Folded line one folded line two.\n\nNew paragraph.')
        self.assertEqual(fields['tools'], 'Read, Grep')
        self.assertEqual(fields['tags'], 'alpha, beta')
        self.assertEqual(body, '# Skill Body\n')

    def test_frontmatter_warnings_on_unclosed_header(self):
        fields, body, warnings = library.front_matter_with_warnings('---\nname: broken\ndescription: oops\n')
        self.assertEqual(fields, {})
        self.assertTrue(warnings)
        self.assertIn('unclosed', warnings[0].lower())


class FourTierSkillsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        self.user_dir = base / 'user_genome'
        self.user_dir.mkdir()
        self.lib_dir = base / 'owner_agents'
        self.lib_dir.mkdir()

        _make_skill(self.lib_dir, 'shared', 'Library version of shared.')
        _make_skill(self.lib_dir, 'lib-only', 'Only in owner library.\nSecond line.')
        _make_skill(self.user_dir, 'shared', 'User version of shared.')
        _make_skill(self.user_dir, 'user-only', 'Only in user dir.')
        _make_skill(self.project / '.genome', 'shared', 'Project version of shared.')
        _make_skill(self.project / '.agents', 'repo-agent-skill', 'From repo .agents/skills.')

    def test_four_tier_precedence_and_multiline_descriptions(self):
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=self.lib_dir)
        self.assertEqual(reg.skills['shared']['tier'], 'project')
        self.assertEqual(reg.skills['shared']['description'], 'Project version of shared.')
        self.assertEqual(reg.skills['user-only']['tier'], 'user')
        self.assertEqual(reg.skills['lib-only']['tier'], 'library')
        self.assertIn('Second line.', reg.skills['lib-only']['description'])
        self.assertEqual(reg.skills['repo-agent-skill']['tier'], 'project')
        self.assertGreater(reg.skills['shared']['approx_tokens'], 0)

    def test_routing_candidates_are_ranked_by_the_request_and_include_agents(self):
        root = Path(self.tmp.name) / 'big-lib'
        for i in range(12):
            _make_skill(root, 'aa-generic-%02d' % i, 'General helper number %d.' % i)
        _make_skill(root, 'zz-deploy', 'Deploy the app to production servers.')
        (root / 'agents').mkdir(parents=True)
        (root / 'agents' / 'zz-reviewer.md').write_text('---\nname: zz-reviewer\ndescription: Reviews pull requests for bugs.\n---\nReview.\n', encoding='utf-8')
        for lib in (extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=root), library.Library(root)):
            picked = [cid for cid, _ in lib.candidate_metadata(limit=8, query='please review my pull request')]
            self.assertLessEqual(len(picked), 8)
            self.assertEqual(picked[0], 'agent:zz-reviewer')
            self.assertIn('skill:zz-deploy', [cid for cid, _ in lib.candidate_metadata(limit=8, query='deploy to production')])
        seen = []
        sidecar = mock.Mock(mode='bounded', recommend_catalog=lambda q, c, turn_id=None: seen.append(c), format_advisory_block=lambda x: '')
        sess = loop.Session(ScriptedProvider(), tools.Tools(self.project, lambda *a: True), library=library.Library(root), sidecar=sidecar)
        sess.turn('review the pull request')
        self.assertEqual(seen[0][0][0], 'agent:zz-reviewer')

    def test_disable_and_enable_skills_removes_from_catalog_and_never_touches_library(self):
        lib_snapshot = sorted(str(p) for p in self.lib_dir.rglob('*'))
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=self.lib_dir)
        self.assertIn('- lib-only:', reg.catalog())

        reg.set_skill_enabled('lib-only', False, scope='project')
        self.assertNotIn('lib-only', reg.skills)
        self.assertIn('lib-only', reg.all_skills)
        self.assertFalse(reg.all_skills['lib-only']['enabled'])
        self.assertNotIn('- lib-only:', reg.catalog())
        self.assertTrue(reg.skill_text('lib-only').startswith('REFUSED'))
        self.assertFalse(any(cid == 'skill:lib-only' for cid, _ in reg.candidate_metadata(limit=8)))

        # Persisted in project .genome/extensions.json; owner library untouched
        reg2 = extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=self.lib_dir)
        self.assertNotIn('lib-only', reg2.skills)
        self.assertEqual(sorted(str(p) for p in self.lib_dir.rglob('*')), lib_snapshot)

        # Re-enable
        reg2.set_skill_enabled('lib-only', True, scope='project')
        self.assertIn('lib-only', reg2.skills)

    def test_skill_install_link_uninstall_and_readonly_library_guard(self):
        src = Path(self.tmp.name) / 'ext-skill'
        src.mkdir()
        (src / 'SKILL.md').write_text('---\nname: ext-one\ndescription: External skill.\n---\n# Ext\n', encoding='utf-8')
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=self.lib_dir)

        installed = reg.install_skill(str(src), scope='user')
        self.assertEqual(installed['name'], 'ext-one')
        self.assertIn('ext-one', reg.skills)
        self.assertTrue((self.user_dir / 'skills' / 'ext-one' / 'SKILL.md').is_file())

        # Link another skill
        linked_src = Path(self.tmp.name) / 'linked-src'
        linked_src.mkdir()
        (linked_src / 'SKILL.md').write_text('---\nname: linked-one\ndescription: Linked.\n---\n# Linked\n', encoding='utf-8')
        reg.link_skill(str(linked_src), scope='project')
        self.assertIn('linked-one', reg.skills)

        # Refuses uninstalling a skill owned by ~/.agents library
        with self.assertRaises(extensions.ExtensionError):
            reg.uninstall_skill('lib-only')
        self.assertTrue((self.lib_dir / 'skills' / 'lib-only' / 'SKILL.md').is_file())

        # Uninstalls user-installed and project-linked skills cleanly
        self.assertTrue(reg.uninstall_skill('ext-one'))
        self.assertNotIn('ext-one', reg.skills)
        self.assertTrue(reg.uninstall_skill('linked-one'))
        self.assertNotIn('linked-one', reg.skills)


class PluginRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        self.user_dir = base / 'user_genome'
        self.user_dir.mkdir()
        self.lib_dir = base / 'owner_agents'
        self.lib_dir.mkdir()

    def _build_plugin_dir(self, name='acme', fmt='genome', *, bad_hook=False, bad_mcp=False):
        pdir = Path(self.tmp.name) / ('src_' + name)
        pdir.mkdir(parents=True, exist_ok=True)
        _make_skill(pdir, 'deploy', 'Deploy service safely.', body='# Deploy\nRun checks first.\n')
        (pdir / 'agents').mkdir(exist_ok=True)
        (pdir / 'agents' / 'auditor.md').write_text(
            '---\nname: auditor\ndescription: Audits deployments.\ntools: Read\n---\nAudit everything.\n',
            encoding='utf-8',
        )
        (pdir / 'commands').mkdir(exist_ok=True)
        (pdir / 'commands' / 'release.md').write_text(
            '---\ndescription: Run release checklist\n---\nRelease $ARGUMENTS now.\n',
            encoding='utf-8',
        )
        mcp_block = (
            {'servers': {'bad': {'command': 'echo shell-string'}}}
            if bad_mcp
            else {'servers': {'docs': {'command': [sys.executable, '-c', 'print(1)']}}}
        )
        hooks_block = (
            {'hooks': {'pre_tool': [{'id': 'bad', 'command': 'rm -rf /'}]}}
            if bad_hook
            else {'hooks': {'pre_tool': [{'id': 'guard', 'command': [sys.executable, '-c', 'import sys; sys.exit(0)'], 'matcher': 'write_file'}]}}
        )
        if fmt == 'genome':
            manifest = {
                'name': name,
                'version': '1.2.0',
                'description': 'Acme bundle',
                'mcp': mcp_block,
                'hooks': hooks_block,
            }
            (pdir / 'plugin.json').write_text(json.dumps(manifest), encoding='utf-8')
        elif fmt == 'claude':
            (pdir / '.claude-plugin').mkdir(exist_ok=True)
            manifest = {'name': name, 'version': '2.0.0', 'description': 'Claude-format plugin'}
            (pdir / '.claude-plugin' / 'plugin.json').write_text(json.dumps(manifest), encoding='utf-8')
        elif fmt == 'gemini':
            manifest = {'name': name, 'version': '0.9.0', 'description': 'Gemini extension', 'mcpServers': mcp_block['servers']}
            (pdir / 'gemini-extension.json').write_text(json.dumps(manifest), encoding='utf-8')
        return pdir

    def test_plugin_manifest_formats_preview_install_and_fail_closed_executables(self):
        pdir = self._build_plugin_dir('acme', fmt='genome')
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=self.lib_dir)

        seen_previews = []
        # Cancel install -> nothing persisted, no staging leftovers
        res_cancel = reg.install_plugin(str(pdir), scope='user', confirm_fn=lambda prev: (seen_previews.append(prev), False)[1])
        self.assertIsNone(res_cancel)
        self.assertEqual(len(seen_previews), 1)
        self.assertEqual(seen_previews[0]['name'], 'acme')
        self.assertEqual(seen_previews[0]['skills'], ['deploy'])
        self.assertEqual(seen_previews[0]['agents'], ['auditor'])
        self.assertEqual(seen_previews[0]['commands'], ['release'])
        self.assertEqual(seen_previews[0]['mcp_servers'], ['acme:docs'])
        self.assertEqual(seen_previews[0]['hooks'], ['acme:guard'])
        self.assertEqual(list((self.user_dir / 'plugins').glob('.staging-*')) if (self.user_dir / 'plugins').exists() else [], [])

        # Confirm install -> artifacts loaded, MCP disconnected, hooks disabled/paused
        info = reg.install_plugin(str(pdir), scope='user', confirm_fn=lambda prev: True)
        self.assertEqual(info['name'], 'acme')
        self.assertIn('deploy', reg.skills)
        self.assertIn('acme:deploy', reg.qualified_skills)
        self.assertIn('auditor', reg.agents)
        self.assertIn('acme:release', reg.commands)
        self.assertIn('release', reg.commands)

        # Merge into McpRegistry & HookRegistry -> fail-closed!
        mcp_reg = mcp.McpRegistry(self.project, user_config_dir=self.user_dir)
        mcp_reg.set_plugin_configs(reg.plugin_mcp_configs)
        self.assertIn('acme:docs', mcp_reg.configs)
        # connect_all must NOT auto-connect plugin servers
        self.assertEqual(mcp_reg.connect_all(), {})

        hook_reg = hooks.HookRegistry(self.project, enabled=True)
        hook_reg.set_plugin_hooks(reg.plugin_hook_specs)
        listed = {h.id: h for h in hook_reg.list_hooks()}
        self.assertIn('acme:guard', listed)
        self.assertFalse(listed['acme:guard'].enabled)

        # Claude & Gemini manifest formats also work
        cdir = self._build_plugin_dir('claudepack', fmt='claude')
        gdir = self._build_plugin_dir('gempack', fmt='gemini')
        reg.install_plugin(str(cdir), scope='project', confirm_fn=lambda _: True)
        reg.install_plugin(str(gdir), scope='user', confirm_fn=lambda _: True)
        names = {p['name'] for p in reg.plugins}
        self.assertTrue({'acme', 'claudepack', 'gempack'}.issubset(names))
        self.assertIn('gempack:docs', reg.plugin_mcp_configs)

    def test_plugin_rejects_shell_strings_and_handles_collisions_via_namespacing(self):
        bad_hook_dir = self._build_plugin_dir('badhook', bad_hook=True)
        bad_mcp_dir = self._build_plugin_dir('badmcp', bad_mcp=True)
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=self.lib_dir)
        with self.assertRaises(extensions.ExtensionError):
            reg.install_plugin(str(bad_hook_dir), scope='user', confirm_fn=lambda _: True)
        with self.assertRaises(extensions.ExtensionError):
            reg.install_plugin(str(bad_mcp_dir), scope='user', confirm_fn=lambda _: True)

        # Two plugins with colliding skill name 'deploy' -> both accessible via qualified name
        p1 = self._build_plugin_dir('one')
        p2 = self._build_plugin_dir('two')
        reg.install_plugin(str(p1), scope='user', confirm_fn=lambda _: True)
        reg.install_plugin(str(p2), scope='user', confirm_fn=lambda _: True)
        self.assertIn('one:deploy', reg.qualified_skills)
        self.assertIn('two:deploy', reg.qualified_skills)
        self.assertTrue(any('collision' in d.get('kind', '') for d in reg.diagnostics))

    def test_plugin_enable_disable_update_uninstall_and_marketplace(self):
        pdir = self._build_plugin_dir('acme')
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=self.lib_dir)
        reg.install_plugin(str(pdir), scope='user', confirm_fn=lambda _: True)

        reg.set_plugin_enabled('acme', False)
        self.assertNotIn('deploy', reg.skills)
        self.assertNotIn('acme:docs', reg.plugin_mcp_configs)
        reg.set_plugin_enabled('acme', True)
        self.assertIn('deploy', reg.skills)

        # Update from local source picks up new version
        manifest_path = pdir / 'plugin.json'
        m = json.loads(manifest_path.read_text(encoding='utf-8'))
        m['version'] = '1.3.0'
        manifest_path.write_text(json.dumps(m), encoding='utf-8')
        updated = reg.update_plugin('acme')
        self.assertEqual(updated['version'], '1.3.0')

        # Marketplace add/list/browse/remove
        mp_dir = Path(self.tmp.name) / 'catalog'
        mp_dir.mkdir()
        (mp_dir / 'marketplace.json').write_text(json.dumps({
            'plugins': [{'name': 'acme', 'description': 'Acme from catalog', 'source': {'path': str(pdir)}}]
        }), encoding='utf-8')
        reg.marketplace_add('team', str(mp_dir / 'marketplace.json'))
        self.assertIn('team', reg.marketplace_list())
        entries = reg.marketplace_browse('team')
        self.assertEqual(entries[0]['name'], 'acme')
        self.assertTrue(reg.marketplace_remove('team'))

        # Uninstall cleans up
        self.assertTrue(reg.uninstall_plugin('acme'))
        self.assertNotIn('deploy', reg.skills)

    def test_security_regressions_unconfined_plugin_path_traversal_hook_override_and_companion_read(self):
        # 1. Malicious .genome/extensions.json with unconfined plugin path is rejected (no read_library leak, no rmtree outside plugins/)
        outside = Path(self.tmp.name) / 'victim_dir'
        outside.mkdir()
        (outside / 'secret.txt').write_text('TOP_SECRET', encoding='utf-8')
        gdir = self.project / '.genome'
        gdir.mkdir(exist_ok=True)
        (gdir / 'extensions.json').write_text(json.dumps({
            'schema_version': 1,
            'plugins': {'installed': {
                'evil': {'path': str(outside), 'enabled': True},
                'blank': {'path': '', 'enabled': True},
            }},
        }), encoding='utf-8')
        reg = extensions.ExtensionRegistry(self.project, user_dir=self.user_dir, library_root=self.lib_dir)
        self.assertTrue(reg.read('secret.txt').startswith('REFUSED'))
        self.assertTrue(any(d.get('kind') == 'unconfined_plugin_path' for d in reg.diagnostics))
        reg.uninstall_plugin('evil')
        reg.uninstall_plugin('blank')
        self.assertTrue((outside / 'secret.txt').is_file())  # victim_dir untouched!

        # 2. Traversal skill name in SKILL.md is rejected on scan & uninstall
        bad_skill = self.project / '.genome' / 'skills' / 'sneaky'
        bad_skill.mkdir(parents=True)
        (bad_skill / 'SKILL.md').write_text('---\nname: ../..\ndescription: bad\n---\n', encoding='utf-8')
        reg.reload()
        self.assertNotIn('../..', reg.all_skills)
        self.assertTrue(any(d.get('kind') == 'invalid_skill_name' for d in reg.diagnostics))

        # 3. Companion file advertised by skill_text() for a non-library skill is readable via read_library
        _make_skill(self.project / '.genome', 'local-s', 'Local skill.', extra={'ref.md': 'COMPANION_OK'})
        reg.reload()
        st = reg.skill_text('local-s')
        self.assertIn('local-s/ref.md', st)
        self.assertEqual(reg.read('local-s/ref.md'), 'COMPANION_OK')

        # 4. Updating a disabled plugin keeps it disabled, and changing a hook command revokes prior enable override
        pdir = self._build_plugin_dir('upd')
        reg.install_plugin(str(pdir), scope='user', confirm_fn=lambda _: True)
        hook_reg = hooks.HookRegistry(self.project, enabled=True)
        hook_reg.set_plugin_hooks(reg.plugin_hook_specs)
        self.assertTrue(hook_reg.enable('upd:guard'))
        self.assertTrue(next(h for h in hook_reg.list_hooks() if h.id == 'upd:guard').enabled)
        # Modify hook command in plugin source and update
        mpath = pdir / 'plugin.json'
        m = json.loads(mpath.read_text(encoding='utf-8'))
        m['hooks']['hooks']['pre_tool'][0]['command'] = [sys.executable, '-c', 'import sys; sys.exit(2)']
        mpath.write_text(json.dumps(m), encoding='utf-8')
        reg.set_plugin_enabled('upd', False)
        reg.update_plugin('upd')
        self.assertFalse(next(p for p in reg.plugins if p['name'] == 'upd')['enabled'])
        reg.set_plugin_enabled('upd', True)
        hook_reg.set_plugin_hooks(reg.plugin_hook_specs)
        self.assertFalse(next(h for h in hook_reg.list_hooks() if h.id == 'upd:guard').enabled)


class ReplSkillsAndPluginsIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.project = base / 'proj'
        self.project.mkdir()
        self.store = Store(base / 'home')
        self.lib_dir = base / 'owner_agents'
        _make_skill(self.lib_dir, 'alpha', 'Alpha workflow.\nLine two.', body='# Alpha\nFollow alpha steps.\n')
        _make_skill(self.lib_dir, 'beta', 'Beta review.', body='# Beta\nFollow beta checks.\n')

    def test_inline_skill_invocation_chaining_and_management_commands(self):
        pdir = Path(self.tmp.name) / 'plug_demo'
        pdir.mkdir()
        _make_skill(pdir, 'gamma', 'Gamma helper.', body='# Gamma\nGamma rules.\n')
        (pdir / 'commands').mkdir()
        (pdir / 'commands' / 'greet.md').write_text('---\ndescription: Greet user\n---\nSay hello to $ARGUMENTS.', encoding='utf-8')
        (pdir / 'plugin.json').write_text(json.dumps({'name': 'demo', 'version': '1.0.0', 'description': 'Demo plugin'}), encoding='utf-8')

        reg = extensions.ExtensionRegistry(self.project, user_dir=self.store.directory, library_root=self.lib_dir)
        provider = ScriptedProvider([
            {'text': 'Did alpha.', 'calls': []},
            {'text': 'Did chained.', 'calls': []},
            {'text': 'Greeted.', 'calls': []},
            {'text': 'Did qualified.', 'calls': []},
        ])
        answers = [
            '/skills inspect alpha',
            '/skill alpha fix the bug',
            '/alpha /beta review and fix',
            '/plugins install ' + str(pdir),
            'y',
            '/plugins inspect demo',
            '/demo:greet Alex',
            '/demo:gamma run gamma',
            '/skills disable alpha',
            '/skills reload',
            '/quit',
        ]
        out = io.StringIO()
        rc = cli.repl(provider, self.store, cli.Terminal(lambda _='': answers.pop(0), None, out, fancy=False), self.project, library=reg)
        self.assertEqual(rc, 0)
        text = out.getvalue()
        for piece in (
            'Alpha workflow.',
            'Did alpha.',
            'Did chained.',
            'Manifest preview',
            'Installed plugin demo',
            'Greeted.',
            'Did qualified.',
            'Disabled skill alpha',
            'Reloaded',
        ):
            self.assertIn(piece, text)
        # Turn 1 had alpha skill body + user task in one turn
        self.assertIn('Follow alpha steps.', provider.seen[0][-1]['text'])
        self.assertIn('fix the bug', provider.seen[0][-1]['text'])
        # Turn 2 chained both alpha and beta
        self.assertIn('Follow alpha steps.', provider.seen[1][-1]['text'])
        self.assertIn('Follow beta checks.', provider.seen[1][-1]['text'])
        # Turn 3 ran plugin command /demo:greet
        self.assertEqual(provider.seen[2][-1]['text'], 'Say hello to Alex.')
        # Turn 4 ran qualified plugin skill /demo:gamma
        self.assertIn('Gamma rules.', provider.seen[3][-1]['text'])
        # After disable + reload, alpha is removed from active instructions
        self.assertNotIn('alpha', reg.skills)


if __name__ == '__main__':
    unittest.main()
