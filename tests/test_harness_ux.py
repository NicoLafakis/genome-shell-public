"""TDD tests for Track 2 Harness Coding UX Upgrades:
1. Anthropic SSE token-by-token streaming (genome/providers.py)
2. MCP stdio JSON-RPC 2.0 client & registry (genome/mcp.py)
3. Lifecycle hook engine (genome/hooks.py)
4. In-session recurring cron & one-shot task scheduler (genome/scheduler.py)
5. Multi-line terminal input reader (genome/multiline.py)
"""
from datetime import datetime, timezone
import http.server
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from genome import hooks, mcp, multiline, providers, scheduler, tools
from genome.store import Store


class FakeAnthropicSSE:
    """Local loopback HTTP server serving Anthropic SSE streams or plain JSON."""

    def __init__(self, responses):
        fake = self
        self.responses = list(responses)
        self.posts = []
        self.headers = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.headers.get('x-api-key') != 'sk-good':
                    raw = json.dumps({'error': {'type': 'authentication_error', 'message': 'bad'}}).encode()
                    self.send_response(401)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                raw = json.dumps({'data': [{'id': 'claude-test', 'display_name': 'Claude Test'}]}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get('Content-Length') or 0)
                fake.headers.append(dict(self.headers))
                fake.posts.append(json.loads(self.rfile.read(length)))
                spec = fake.responses.pop(0)
                kind = spec['kind']
                if kind == 'sse':
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    for event in spec['events']:
                        name = event.get('type', 'message')
                        frame = ('event: %s\ndata: %s\n\n' % (name, json.dumps(event))).encode('utf-8')
                        self.wfile.write(frame)
                        self.wfile.flush()
                elif kind == 'json':
                    raw = json.dumps(spec['body']).encode('utf-8')
                    self.send_response(200)
                    if spec.get('content_type', True):
                        self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.base = 'http://127.0.0.1:%d/v1' % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class AnthropicStreamingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / 'home')
        self.store.update(anthropic={'api_key': 'sk-good'})

    def _provider(self, responses):
        fake = FakeAnthropicSSE(responses)
        self.addCleanup(fake.close)
        return providers.AnthropicProvider(self.store, 'claude-test', base=fake.base), fake

    def test_streams_text_deltas_live_and_tracks_usage(self):
        events = [
            {'type': 'message_start', 'message': {'id': 'msg_1', 'usage': {'input_tokens': 42, 'output_tokens': 1}}},
            {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Hel'}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'lo '}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'world!'}},
            {'type': 'content_block_stop', 'index': 0},
            {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 17}},
            {'type': 'message_stop'},
        ]
        provider, fake = self._provider([{'kind': 'sse', 'events': events}])
        chunks = []
        reply = provider.respond('Be brief.', [{'role': 'user', 'text': 'hi'}], tools.SPECS, on_text=chunks.append)
        self.assertEqual(chunks, ['Hel', 'lo ', 'world!'])
        self.assertEqual(reply['text'], 'Hello world!')
        self.assertEqual(reply['calls'], [])
        self.assertEqual(reply['usage'], {'input': 42, 'output': 17})
        self.assertIs(fake.posts[0]['stream'], True)
        accept = next((v for k, v in fake.headers[0].items() if k.lower() == 'accept'), '')
        self.assertIn('text/event-stream', accept)
        # models() remains JSON and unaffected
        self.assertEqual(provider.models(), [('claude-test', 'Claude Test')])

    def test_assembles_tool_use_input_json_deltas_and_handles_malformed_json(self):
        events = [
            {'type': 'message_start', 'message': {'usage': {'input_tokens': 10, 'output_tokens': 0}}},
            {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'Checking...'}},
            {'type': 'content_block_stop', 'index': 0},
            {'type': 'content_block_start', 'index': 1, 'content_block': {'type': 'tool_use', 'id': 'tu_1', 'name': 'read_file', 'input': {}}},
            {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'input_json_delta', 'partial_json': '{"pa'}},
            {'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'input_json_delta', 'partial_json': 'th": "a.py"}'}},
            {'type': 'content_block_stop', 'index': 1},
            {'type': 'content_block_start', 'index': 2, 'content_block': {'type': 'tool_use', 'id': 'tu_2', 'name': 'write_file', 'input': {}}},
            {'type': 'content_block_delta', 'index': 2, 'delta': {'type': 'input_json_delta', 'partial_json': '{broken json'}},
            {'type': 'content_block_stop', 'index': 2},
            {'type': 'message_delta', 'delta': {'stop_reason': 'tool_use'}, 'usage': {'output_tokens': 25}},
            {'type': 'message_stop'},
        ]
        provider, _ = self._provider([{'kind': 'sse', 'events': events}])
        reply = provider.respond(None, [{'role': 'user', 'text': 'read'}], tools.SPECS)
        self.assertEqual(reply['text'], 'Checking...')
        self.assertEqual(len(reply['calls']), 2)
        self.assertEqual(reply['calls'][0], {'id': 'tu_1', 'name': 'read_file', 'arguments': {'path': 'a.py'}})
        self.assertEqual(reply['calls'][1]['id'], 'tu_2')
        self.assertEqual(reply['calls'][1]['name'], 'write_file')
        self.assertEqual(reply['calls'][1]['arguments'], {'_unreadable_arguments': '{broken json'})

    def test_cut_off_error_and_max_tokens_sse_conditions(self):
        # Premature close without message_stop -> cut_off
        cut_events = [
            {'type': 'message_start', 'message': {'usage': {'input_tokens': 5}}},
            {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'half'}},
        ]
        # Explicit SSE error event
        err_events = [
            {'type': 'message_start', 'message': {}},
            {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'busy right now'}},
        ]
        # max_tokens with no tool calls -> max_tokens error
        max_events = [
            {'type': 'message_start', 'message': {}},
            {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'too long'}},
            {'type': 'content_block_stop', 'index': 0},
            {'type': 'message_delta', 'delta': {'stop_reason': 'max_tokens'}, 'usage': {'output_tokens': 8192}},
            {'type': 'message_stop'},
        ]
        provider, _ = self._provider([
            {'kind': 'sse', 'events': cut_events},
            {'kind': 'sse', 'events': err_events},
            {'kind': 'sse', 'events': max_events},
        ])
        with self.assertRaises(providers.ProviderError) as cut:
            provider.respond(None, [{'role': 'user', 'text': 'x'}])
        self.assertEqual(cut.exception.code, 'cut_off')

        with self.assertRaises(providers.ProviderError) as err:
            provider.respond(None, [{'role': 'user', 'text': 'x'}])
        self.assertEqual(err.exception.code, 'overloaded_error')
        self.assertIn('busy right now', str(err.exception))

        with self.assertRaises(providers.ProviderError) as maxed:
            provider.respond(None, [{'role': 'user', 'text': 'x'}])
        self.assertEqual(maxed.exception.code, 'max_tokens')

    def test_plain_json_response_remains_backward_compatible(self):
        body = {
            'content': [{'type': 'text', 'text': 'Legacy JSON.'}],
            'stop_reason': 'end_turn',
            'usage': {'input_tokens': 7, 'output_tokens': 3},
        }
        provider, _ = self._provider([
            {'kind': 'json', 'body': body, 'content_type': True},
            {'kind': 'json', 'body': body, 'content_type': False},
        ])
        for _ in range(2):
            seen = []
            reply = provider.respond(None, [{'role': 'user', 'text': 'hi'}], on_text=seen.append)
            self.assertEqual(reply['text'], 'Legacy JSON.')
            self.assertEqual(seen, ['Legacy JSON.'])
            self.assertEqual(reply['usage'], {'input': 7, 'output': 3})


FAKE_MCP_SERVER = r'''
import json, sys, time

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if req_id is None:
        continue  # notification
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake-mcp", "version": "1.0"}
        }}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [
            {
                "name": "echo.text",
                "description": "Echo back input text.",
                "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
            },
            {
                "name": "big_output",
                "description": "Return a huge payload.",
                "inputSchema": {"type": "object", "properties": {}}
            },
            {
                "name": "fail_rpc",
                "description": "Return a JSON-RPC error.",
                "inputSchema": {"type": "object", "properties": {}}
            },
            {
                "name": "fail_tool",
                "description": "Return MCP isError result.",
                "inputSchema": {"type": "object", "properties": {}}
            },
            {
                "name": "hang",
                "description": "Sleep forever.",
                "inputSchema": {"type": "object", "properties": {}}
            }
        ]}}
    elif method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo.text":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {
                "content": [{"type": "text", "text": "ECHO:" + str(args.get("text", ""))}]
            }}
        elif name == "big_output":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {
                "content": [{"type": "text", "text": "A" * 40000}]
            }}
        elif name == "fail_rpc":
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "boom rpc"}}
        elif name == "fail_tool":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {
                "isError": True,
                "content": [{"type": "text", "text": "bad input"}]
            }}
        elif name == "hang":
            time.sleep(30)
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": []}}
        else:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "unknown tool"}}
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "unknown method"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
'''


class McpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'project'
        self.home = Path(self.tmp.name) / 'home'
        self.root.mkdir()
        self.home.mkdir()
        self.server_script = Path(self.tmp.name) / 'fake_mcp.py'
        self.server_script.write_text(FAKE_MCP_SERVER, encoding='utf-8')

    def _write_cfg(self, base, data):
        cfg = base / '.genome' / 'mcp.json'
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps(data), encoding='utf-8')

    def test_stdio_client_lifecycle_tools_errors_timeout_and_teardown(self):
        client = mcp.McpStdioClient([sys.executable, '-u', str(self.server_script)], timeout=2.0)
        self.addCleanup(client.close)
        info = client.initialize()
        self.assertEqual(info['serverInfo']['name'], 'fake-mcp')
        listed = client.list_tools()
        self.assertIn('echo.text', [t['name'] for t in listed])
        self.assertEqual(client.call_tool('echo.text', {'text': 'hello'}), 'ECHO:hello')

        big = client.call_tool('big_output', {})
        self.assertLessEqual(len(big), mcp.OUTPUT_LIMIT + 128)
        self.assertIn('cut off', big.lower())

        err_text = client.call_tool('fail_tool', {})
        self.assertTrue(err_text.startswith('ERROR:'))
        self.assertIn('bad input', err_text)

        with self.assertRaises(mcp.McpProtocolError):
            client.call_tool('fail_rpc', {})

        with self.assertRaises(mcp.McpTimeoutError):
            client.call_tool('hang', {}, timeout=0.3)

        proc = client._proc
        client.close()
        self.assertIsNotNone(proc.poll())

    def test_registry_discovers_sanitizes_calls_and_reports_status(self):
        self._write_cfg(self.home, {'servers': {
            'user-only': {'command': [sys.executable, '-u', str(self.server_script)], 'enabled': False},
            'demo.srv': {'command': [sys.executable, '-c', 'pass'], 'enabled': True},
        }})
        self._write_cfg(self.root, {'servers': {
            'demo.srv': {'command': [sys.executable, '-u', str(self.server_script)], 'enabled': True, 'timeout': 2},
        }})
        reg = mcp.McpRegistry(self.root, user_home=self.home)
        self.addCleanup(reg.close_all)
        self.assertEqual(reg.config_errors, [])
        specs = reg.connect('demo.srv')
        names = [s['name'] for s in specs]
        self.assertIn('mcp__demo_srv__echo_text', names)
        echo_spec = next(s for s in specs if s['name'] == 'mcp__demo_srv__echo_text')
        self.assertEqual(echo_spec['parameters']['required'], ['text'])

        self.assertEqual(reg.call_tool('mcp__demo_srv__echo_text', {'text': 'world'}), 'ECHO:world')
        self.assertTrue(reg.call_tool('mcp__demo_srv__fail_rpc', {}).startswith('ERROR:'))
        self.assertTrue(reg.call_tool('mcp__demo_srv__nope', {}).startswith('ERROR:'))

        summary = {row['name']: row for row in reg.status()}
        self.assertTrue(summary['demo.srv']['connected'])
        self.assertFalse(summary['user-only']['enabled'])
        self.assertIn('demo.srv', reg.format_status())

        reg.disconnect('demo.srv')
        self.assertFalse({row['name']: row for row in reg.status()}['demo.srv']['connected'])

    def test_malformed_mcp_config_fails_closed(self):
        # String command instead of argv list must be rejected fail-closed
        self._write_cfg(self.root, {'servers': {
            'good': {'command': [sys.executable, '-u', str(self.server_script)]},
            'bad': {'command': 'echo shell_not_allowed'},
        }})
        reg = mcp.McpRegistry(self.root, user_home=self.home)
        self.assertEqual(reg.server_names(), [])
        self.assertTrue(reg.config_errors)

        # Invalid JSON also fails closed
        (self.root / '.genome' / 'mcp.json').write_text('{not valid json', encoding='utf-8')
        reg2 = mcp.McpRegistry(self.root, user_home=self.home)
        self.assertEqual(reg2.server_names(), [])
        self.assertTrue(reg2.config_errors)


class HooksTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'project'
        self.root.mkdir()

    def _write_hooks(self, data):
        path = self.root / '.genome' / 'hooks.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding='utf-8')

    def test_absent_config_is_safe_noop(self):
        reg = hooks.HookRegistry(self.root)
        outcome = reg.run('pre_tool', {'tool': 'write_file', 'arguments': {'path': 'a.txt'}})
        self.assertTrue(outcome.allowed)
        self.assertEqual(outcome.results, ())
        self.assertEqual(outcome.messages, ())

    def test_allow_exit2_block_json_block_and_matcher_filtering(self):
        allow_script = 'import json, sys; d = json.load(sys.stdin); print("saw:" + d.get("tool", ""))'
        block_exit2 = 'import sys; sys.stderr.write("blocked by exit 2"); sys.exit(2)'
        block_json = 'import json; print(json.dumps({"allow": False, "reason": "json policy stop"}))'
        self._write_hooks({'hooks': {
            'pre_tool': [
                {'id': 'audit-all', 'command': [sys.executable, '-c', allow_script], 'enabled': True},
                {'id': 'block-run', 'command': [sys.executable, '-c', block_exit2], 'matcher': r'^run_command$', 'enabled': True},
                {'id': 'block-write', 'command': [sys.executable, '-c', block_json], 'matcher': 'write_file', 'enabled': True},
            ]
        }})
        reg = hooks.HookRegistry(self.root)
        self.assertEqual(reg.config_errors, [])

        # read_file only matches audit-all -> allowed with message
        ok = reg.run('pre_tool', {'tool': 'read_file', 'arguments': {'path': 'x.py'}})
        self.assertTrue(ok.allowed)
        self.assertIn('saw:read_file', ok.messages)
        self.assertEqual(len(ok.results), 1)

        # run_command blocked by exit 2
        blocked_cmd = reg.run('pre_tool', {'tool': 'run_command', 'arguments': {'command': 'rm -rf .'}})
        self.assertFalse(blocked_cmd.allowed)
        self.assertEqual(blocked_cmd.blocked_by, 'block-run')
        self.assertIn('blocked by exit 2', blocked_cmd.reason)

        # write_file blocked by JSON {"allow": false}
        blocked_write = reg.run('pre_tool', {'tool': 'write_file', 'arguments': {'path': 'a.py'}})
        self.assertFalse(blocked_write.allowed)
        self.assertEqual(blocked_write.blocked_by, 'block-write')
        self.assertIn('json policy stop', blocked_write.reason)

        # disable individual hook and pause/resume registry
        self.assertTrue(reg.disable('block-write'))
        after_disable = reg.run('pre_tool', {'tool': 'write_file', 'arguments': {'path': 'a.py'}})
        self.assertTrue(after_disable.allowed)

        reg.pause()
        paused = reg.run('pre_tool', {'tool': 'run_command', 'arguments': {'command': 'echo hi'}})
        self.assertTrue(paused.allowed)
        self.assertEqual(paused.results, ())

        reg.resume()
        resumed = reg.run('pre_tool', {'tool': 'run_command', 'arguments': {'command': 'echo hi'}})
        self.assertFalse(resumed.allowed)

    def test_nonzero_error_and_timeout_recorded_without_crashing(self):
        crash_script = 'import sys; sys.stderr.write("oops"); sys.exit(1)'
        hang_script = 'import time; time.sleep(10)'
        self._write_hooks({'hooks': {
            'post_tool': [
                {'id': 'crash', 'command': [sys.executable, '-c', crash_script], 'timeout': 5},
                {'id': 'slow', 'command': [sys.executable, '-c', hang_script], 'timeout': 0.25},
            ]
        }})
        reg = hooks.HookRegistry(self.root)
        outcome = reg.run('post_tool', {'tool': 'read_file'})
        self.assertTrue(outcome.allowed)
        self.assertEqual(len(outcome.results), 2)
        self.assertEqual(outcome.results[0].exit_code, 1)
        self.assertTrue(outcome.results[1].timed_out)

    def test_malformed_hooks_config_fails_closed(self):
        # Bad regex in matcher
        self._write_hooks({'hooks': {
            'pre_tool': [{'id': 'bad-re', 'command': [sys.executable, '-c', 'pass'], 'matcher': '['}]
        }})
        reg = hooks.HookRegistry(self.root)
        self.assertEqual(reg.list_hooks(), [])
        self.assertTrue(reg.config_errors)

        # Unknown lifecycle event
        self._write_hooks({'hooks': {'on_magic': [{'id': 'x', 'command': ['echo', 'hi']}]}})
        reg2 = hooks.HookRegistry(self.root)
        self.assertEqual(reg2.list_hooks(), [])
        self.assertTrue(reg2.config_errors)

        # Shell string command forbidden fail-closed (argv list only, shell=False)
        self._write_hooks({'hooks': {'pre_tool': [{'id': 'shell-str', 'command': 'echo bad'}]}})
        reg3 = hooks.HookRegistry(self.root)
        self.assertEqual(reg3.list_hooks(), [])
        self.assertTrue(reg3.config_errors)

        # Oversized multibyte payload stays valid UTF-8 JSON within PAYLOAD_LIMIT
        huge = {f'k{i}': 'é' * 3000 for i in range(40)}
        bounded = hooks._bound_payload(huge)
        self.assertLessEqual(len(bounded), hooks.PAYLOAD_LIMIT)
        parsed = json.loads(bounded.decode('utf-8'))
        self.assertTrue(parsed.get('_truncated'))


class SchedulerTests(unittest.TestCase):
    def test_parse_cron_validation_and_matching(self):
        cron = scheduler.parse_cron('*/15 9-17 * * 1-5')
        # Monday 2026-11-23 09:30 UTC -> matches
        self.assertTrue(cron.matches(datetime(2026, 11, 23, 9, 30, tzinfo=timezone.utc)))
        # Monday 2026-11-23 09:31 UTC -> no
        self.assertFalse(cron.matches(datetime(2026, 11, 23, 9, 31, tzinfo=timezone.utc)))
        # Sunday 2026-11-22 09:30 UTC -> no (dow=0)
        self.assertFalse(cron.matches(datetime(2026, 11, 22, 9, 30, tzinfo=timezone.utc)))

        # Sunday as 7 alias
        sunday = scheduler.parse_cron('0 12 * * 7')
        self.assertTrue(sunday.matches(datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc)))
        self.assertFalse(sunday.matches(datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)))

        # Comma list and stepped range
        custom = scheduler.parse_cron('5,10-20/5 0 1,15 * *')
        self.assertEqual(custom.minutes, frozenset({5, 10, 15, 20}))
        self.assertEqual(custom.days_of_month, frozenset({1, 15}))

        for bad in ('* * *', '60 * * * *', '* 24 * * *', '* * 0 * *', '* * * 13 *', '* * * * 8', '*/0 * * * *', '10-5 * * * *', 'abc * * * *'):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    scheduler.parse_cron(bad)

    def test_one_shot_recurring_max_runs_pause_resume_cancel_and_thread_lifecycle(self):
        now = [datetime(2026, 11, 23, 10, 0, 0, tzinfo=timezone.utc).timestamp()]
        fired_cb = []
        sched = scheduler.TaskScheduler(clock=lambda: now[0], on_fire=fired_cb.append)
        self.addCleanup(sched.close)

        # Zero background threads when empty
        self.assertFalse(sched.has_active_thread())

        once = sched.add_once('run tests', 30)
        self.assertTrue(sched.has_active_thread())
        self.assertEqual(sched.drain_ready(), [])

        now[0] += 30
        ready = sched.drain_ready()
        self.assertEqual(len(ready), 1)
        self.assertEqual((ready[0].task_id, ready[0].prompt, ready[0].run_number), (once.id, 'run tests', 1))
        self.assertEqual(len(fired_cb), 1)
        # Never fires twice
        now[0] += 60
        self.assertEqual(sched.drain_ready(), [])

        # Recurring cron with max_runs=2
        rec = sched.add_cron('check build', '*/5 * * * *', max_runs=2)
        # Currently 10:01:30 -> next match is 10:05:00
        now[0] = datetime(2026, 11, 23, 10, 5, 0, tzinfo=timezone.utc).timestamp()
        r1 = sched.drain_ready()
        self.assertEqual([f.run_number for f in r1], [1])

        # Pause skips 10:10:00
        self.assertTrue(sched.pause(rec.id))
        now[0] = datetime(2026, 11, 23, 10, 10, 0, tzinfo=timezone.utc).timestamp()
        self.assertEqual(sched.drain_ready(), [])

        # Resume at 10:11:00 -> next match is 10:15:00 (no stale burst)
        self.assertTrue(sched.resume(rec.id))
        self.assertEqual(sched.drain_ready(), [])
        now[0] = datetime(2026, 11, 23, 10, 15, 0, tzinfo=timezone.utc).timestamp()
        r2 = sched.drain_ready()
        self.assertEqual([f.run_number for f in r2], [2])

        # max_runs=2 reached -> no 3rd run
        now[0] = datetime(2026, 11, 23, 10, 20, 0, tzinfo=timezone.utc).timestamp()
        self.assertEqual(sched.drain_ready(), [])

        # Cancel stops active task
        c = sched.add_once('later', 100)
        self.assertTrue(sched.cancel(c.id))
        now[0] += 200
        self.assertEqual(sched.drain_ready(), [])

        sched.close()
        self.assertFalse(sched.has_active_thread())


class MultilineTests(unittest.TestCase):
    def _feed(self, lines):
        queue = list(lines)
        prompts = []
        def ask(prompt=''):
            prompts.append(prompt)
            if not queue:
                raise EOFError
            return queue.pop(0)
        return ask, prompts

    def test_single_line_passthrough_unchanged(self):
        ask, prompts = self._feed(['hello world'])
        self.assertEqual(multiline.read_multiline(ask, '> '), 'hello world')
        self.assertEqual(prompts, ['> '])

        ask2, _ = self._feed(['/help'])
        self.assertEqual(multiline.read_multiline(ask2, '> '), '/help')

    def test_backslash_continuation(self):
        ask, prompts = self._feed(['line one\\', 'line two\\', 'line three'])
        self.assertEqual(multiline.read_multiline(ask, '> ', '... '), 'line one\nline two\nline three')
        self.assertEqual(prompts, ['> ', '... ', '... '])

    def test_triple_quote_block_and_inline(self):
        ask, _ = self._feed(['"""', 'first line', 'second line', '"""'])
        self.assertEqual(multiline.read_multiline(ask, '> '), 'first line\nsecond line')

        ask_inline, _ = self._feed(['"""single line"""'])
        self.assertEqual(multiline.read_multiline(ask_inline, '> '), 'single line')

    def test_code_fence_preserves_fences(self):
        ask, _ = self._feed(['```python', 'def f():', '    return 1', '```'])
        self.assertEqual(multiline.read_multiline(ask, '> '), '```python\ndef f():\n    return 1\n```')

    def test_explicit_heredoc_and_multi_delimiters(self):
        ask, _ = self._feed(['<<<', 'alpha', 'beta', '>>>'])
        self.assertEqual(multiline.read_multiline(ask, '> '), 'alpha\nbeta')

        ask2, _ = self._feed(['/multi', 'one', 'two', 'END'])
        self.assertEqual(multiline.read_multiline(ask2, '> '), 'one\ntwo')

    def test_eof_handling(self):
        # Empty first line propagates EOFError
        ask_empty, _ = self._feed([])
        with self.assertRaises(EOFError):
            multiline.read_multiline(ask_empty, '> ')

        # Mid-block EOF returns accumulated text cleanly
        ask_mid, _ = self._feed(['"""', 'partial line'])
        self.assertEqual(multiline.read_multiline(ask_mid, '> '), 'partial line')


if __name__ == '__main__':
    unittest.main()
