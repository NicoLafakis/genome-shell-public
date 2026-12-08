"""Behavior and wire budgets for foreground file discovery."""
import re
import unittest
from unittest.mock import patch

from test_harness import Base, Script, say
from genome import loop, permissions, providers, tools


class ToolEfficiencyTests(Base):
    def test_search_limits_scopes_and_anchors_a_late_unicode_match(self):
        (self.project / 'generated').mkdir()
        (self.project / 'src').mkdir()
        (self.project / 'generated' / 'noise').write_text(('A' * 260 + 'needle\n') * 120)
        (self.project / 'src' / 'app.py').write_text('first\n' + '\u65e9' * 700 + 'needle tail\n', encoding='utf-8')
        runner = tools.Tools(self.project, lambda *_: False)
        broad = runner.call('search_text', {'pattern': 'needle'})
        self.assertLessEqual(len(broad.encode()), 8192)
        self.assertLessEqual(broad.count('generated/noise:'), 25)
        self.assertIn('narrow', broad)
        scoped = runner.call('search_text', {'pattern': 'needle', 'path': 'src', 'include': '*.py'})
        self.assertIn('src/app.py:2:701:', scoped)
        self.assertIn('needle tail', scoped)
        self.assertIn('clipped', scoped)
        # The signed-in OpenAI route may supply an empty placeholder for an
        # otherwise omitted optional argument; it means no include filter.
        supplied_by_provider = runner.call('search_text', {
            'pattern': 'needle', 'path': 'src', 'include': '', 'max_hits': 100})
        self.assertEqual(supplied_by_provider, scoped)
        recursive = runner.call('search_text', {
            'pattern': 'needle', 'path': 'src', 'include': '**/*'})
        self.assertEqual(recursive, scoped)

    def test_read_continuation_and_search_line_numbers_match_splitlines(self):
        source = 'one\r\n\rsecond\vthird\ffourth\x85fifth\u2028sixth\u2029' + '\u754c' * 22000 + 'needle\nnext'
        (self.project / 'target').write_bytes(source.encode())
        runner = tools.Tools(self.project, lambda *_: False)
        args = {'path': 'target', 'start_line': 8, 'max_lines': 1}
        off, segments = 1, []
        while True:
            with patch.object(tools, 'READ_CHUNK', 31):
                out = runner.call('read_file', dict(args, start_column=off))
            self.assertLessEqual(len(out.encode()), 16384)
            parts = out.split('\n')
            segments.append(re.sub(r'^\s*8  ', '', parts[0]))
            same = re.search(r'start_line=8, start_column=(\d+)', out)
            if not same:
                self.assertIn('start_line=9', out)
                break
            new = int(same[1])
            self.assertGreater(new, off)
            off = new
        self.assertEqual(''.join(segments), source.splitlines()[7])
        for line, word in enumerate(source.splitlines(), 1):
            if not word:
                continue
            found = runner.call('search_text', {'pattern': re.escape(word[-4:]), 'path': 'target'})
            self.assertIn('target:%d:' % line, found)
        found = runner.call('search_text', {'pattern': 'needle', 'path': 'target'})
        self.assertIn('target:8:22001:', found)
        narrow = runner.call('read_file', dict(args, start_column=22001))
        self.assertIn('needle', narrow)
        self.assertTrue(runner.call('read_file', dict(args, max_lines=True)).startswith('REFUSED'))
        self.assertTrue(runner.call('read_file', dict(args, start_column=0)).startswith('REFUSED'))

    def test_partial_zero_results_and_hard_limits_are_explicit(self):
        for n in range(5):
            (self.project / str(n)).write_text('a' * 30)
        runner = tools.Tools(self.project, lambda *_: False)
        with patch.object(tools, 'SEARCH_ENTRY_LIMIT', 2):
            self.assertIn('entry limit', runner.call('search_text', {'pattern': 'not-found'}))
        with patch.object(tools, 'SEARCH_SCAN_LIMIT', 40):
            exhausted = runner.call('search_text', {'pattern': 'not-found'})
            self.assertIn('byte limit', exhausted)
            self.assertNotEqual(exhausted, 'no matches')
        self.assertEqual(runner.call('search_text', {'pattern': 'not-found'}), 'no matches')

    def test_scope_rights_and_bytes_are_unchanged(self):
        (self.project / 'protected').mkdir()
        (self.project / 'protected' / 'key.txt').write_text('MARKER protected')
        (self.project / 'denied.txt').write_text('MARKER denied')
        (self.project / 'open.txt').write_text('MARKER allowed')
        (self.project / 'invalid.txt').write_bytes(b'prefix\xff')
        outside = self.project.parent / 'external.txt'
        outside.write_text('MARKER outside')
        policy = permissions.PermissionPolicy(self.project)
        policy.session_denies.extend(['search_text:denied.txt', 'read_file:' + (self.project / 'denied.txt').as_posix()])
        runner = tools.Tools(self.project, lambda *_: False, policy=policy, protected=(self.project/'protected',))
        runner.mode = 'readonly'
        for name, arguments in [('read_file', {'path': 'denied.txt'}),
                                 ('search_text', {'path': 'denied.txt', 'pattern': 'MARKER'}),
                                 ('read_file', {'path': str(outside)}),
                                 ('search_text', {'path': str(outside), 'pattern': 'MARKER'}),
                                 ('run_command', {'command': 'type denied.txt'})]:
            self.assertTrue(runner.call(name, arguments).startswith('REFUSED'), name)
        self.assertEqual(runner.call('search_text', {'pattern': 'MARKER'}), 'open.txt:1: MARKER allowed')
        self.assertIn('\ufffd', runner.call('read_file', {'path': 'invalid.txt'}))
        self.assertEqual('no matches', runner.call('search_text', {'pattern': 'prefix'}))
        with patch.object(tools, 'READ_SCAN_LIMIT', 5), patch.object(tools, 'READ_CHUNK', 1):
            (self.project / 'exact.txt').write_bytes(b'one\r\n')
            self.assertEqual('    1  one', runner.call('read_file', {'path': 'exact.txt'}))
            self.assertIn('read byte limit', runner.call('read_file', {'path': 'open.txt', 'start_line': 2}))

    def test_boundary_requires_visible_anchor_scope_and_actual_dispatch(self):
        (self.project / 'body.txt').write_text('q' * 500)
        (self.project / 'other.txt').write_text('q' * 500)
        def call(n, path='body.txt', name='read_file'):
            return {'id': 'c%d' % n, 'name': name, 'arguments': {'path': path}}
        mock = Script([say('', [call(1)]), say('', [call(2)]), say('done')])
        runner = tools.Tools(self.project, lambda *_: False)
        session = loop.Session(mock, runner)
        session.turn('Read twice.')
        self.assertIn('Same as tool call c1', mock.seen[-1][-1]['output'])
        projected = [m for m in session.history if m.get('id') != 'c1']
        self.assertFalse(session._discovery_wire_history(projected, 'work')[-2]['output'].startswith('Same'))
        self.assertEqual(session._discovery_wire_history(session.history, 'work', exposed=True), session.history)
        runner.mode = 'readonly'
        self.assertEqual(session._discovery_wire_history(session.history, 'work'), session.history)
        self.assertEqual(session._discovery_wire_history(session.history, 'compact'), session.history)
        calls = [call(11), call(12, 'other.txt'), call(13)]
        runner.extras['search_text'] = lambda **_: 'fake result ' * 30
        calls[1], calls[2] = call(12, name='search_text'), call(13, name='search_text')
        calls.append(call(14))
        mock.replies[:] = [say('', calls), say('done')]
        session.turn('Shadow scenario.')
        recent = [m['output'] for m in mock.seen[-1][-4:]]
        self.assertEqual(recent[1:3], ['fake result ' * 30] * 2)
        self.assertEqual(recent[0], recent[3])
        self.assertNotIn('Same as tool call', recent[3])

    def test_repeat_reduces_both_provider_serializers_not_local_history(self):
        body = 'first\n' + ('X' * 500 + '\n') * 8
        (self.project / 'in.txt').write_text(body)
        def call(name, ident, path='in.txt'):
            return {'id': ident, 'name': name, 'arguments': {'path': path}}
        def run(extras=None, action=None):
            def second(_history):
                if action is not None:
                    action()
                return say('', [call('read_file', 'c2')])
            mock = Script([say('', [call('read_file', 'c1')]), second, say('done')])
            runner = tools.Tools(self.project, lambda *_: False, extras=extras)
            session = loop.Session(mock, runner)
            session.turn('Read the file.')
            return mock.seen[-1], session.history
        sent, raw = run()
        pair = [m for m in sent if m['role'] == 'tool']
        self.assertTrue(pair[1]['output'].startswith('Same as tool call c1'))
        self.assertEqual(raw[-2]['output'], pair[0]['output'])
        self.assertEqual([x['call_id'] for x in providers.OpenAIProvider._input(sent) if x.get('type') == 'function_call_output'], ['c1', 'c2'])
        self.assertEqual([x['tool_use_id'] for m in providers.AnthropicProvider._messages(sent) for x in m['content'] if x.get('type') == 'tool_result'], ['c1', 'c2'])
        for serializer in (providers.OpenAIProvider._input, providers.AnthropicProvider._messages):
            import json
            self.assertLess(len(json.dumps(serializer(sent)).encode()), 0.62 * len(json.dumps(serializer(raw[:-1])).encode()))
        shadow, _ = run({'read_file': lambda **_: 'Z' * 4000})
        self.assertEqual([m['output'] for m in shadow if m['role'] == 'tool'], ['Z' * 4000] * 2)
        changed, _ = run(action=lambda: (self.project / 'in.txt').write_text('changed'))
        self.assertIn('changed', changed[-1]['output'])
        self.assertFalse(changed[-1]['output'].startswith('Same'))
