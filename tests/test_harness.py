"""Genome coding harness: fake auth, model and project fixtures only. No real provider, account, key or browser."""
import base64
import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.parse
import urllib.request

from genome import check_detect, cli, library, livetest, loop, mcp, openai_signin, providers, timing, tools, ui
from genome.store import Store

# Throwaway 2048-bit test key generated for these tests only. It protects nothing.
N = 0xd723bdaf89bcab72915f1c62fa32ce6d9eb7f3cc2279c641774c44e73d5d7b576ede7a656d2a136a3c66c3d004cad89cafa5e88b6ae7cc5de7ae3d5a64f77ff5590c11c1b456c5c5c2d10aaba23ee575907479bb3f1eb5b3ff04ccbbfadeaf2b29e682cf35aebefc2c24bba9702260346a208dcacb14d5dd3d1bc31dd21f0a7dd06383dd8cb1a9a009cc82b6857d3ee87b91223251624f17f0c9fc4210d42265f2dd2dbfab526e6508eab7fed49953a595ae3eecc6de2648472a3c0eb65f5096a8da8ae00dee0fff35794813f81333c98ec1a3a8dcf340c48222d7709990f47fe2848e3ea2204f7d6682d28e32fd4ed586ce32c00fb53edb95b65ed84ad2bafd
D = 0x16053e811d2406986f70c0c310c0ea8825dac6457ab1e42d073cf34087f36d9081749c2a8d85e4fed6b7de0b08b28a815f2928283d0504d207c8b9d6eac6ba7e2e6321de25cb4beaf609d781c1d5963ef64e35b788ba67f6c87f81452c6466a190645bb741d3651102a3afe1a3eca0d43c98a06ac566988d5097eadcbe8916d5a1d20979d096802afeac5d725efa681046a73732a0f37fad3482c8d8bc21cfeca87880f771a225a031aefab4214ae5cf658bb2ab0f093e6a2c45033a28f7ce37f727dad28185b6ef4bde93851ef422bb6607120308e126d83b488edc23d56a1ff44a07860b97ee597bec91f46641e3e250baf5709796a4676cc5c559bfe25701
E = 65537


def b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode()


def jwt(claims, *, kid='test', alg='RS256', sign=True):
    head = b64(json.dumps({'alg': alg, 'kid': kid}).encode()) + '.' + b64(json.dumps(claims).encode())
    size = (N.bit_length() + 7) // 8
    digest = hashlib.sha256(head.encode()).digest()
    block = b'\x00\x01' + b'\xff' * (size - 19 - 32 - 3) + b'\x00' + bytes.fromhex('3031300d060960864801650304020105000420') + digest
    signature = pow(int.from_bytes(block, 'big'), D, N).to_bytes(size, 'big') if sign else b'\x01' * size
    return head + '.' + b64(signature)


JWKS = {'keys': [{'kty': 'RSA', 'kid': 'test', 'n': b64(N.to_bytes(256, 'big')), 'e': b64(E.to_bytes(3, 'big'))}]}


class FakeOpenAI:
    """One local server playing OpenAI's sign-in pages, token endpoint and Responses API."""
    def __init__(self):
        fake = self
        self.auth_queries, self.token_posts, self.response_posts, self.bearer = [], [], [], []
        self.issue_client = 'oaiapp_test123'
        self.scope = openai_signin.SCOPE
        self.subject, self.nonce_override, self.callback_error, self.tamper_state = 'user-1', None, None, False
        self.sign = True
        self.access = ['access-1', 'access-2', 'access-3']
        self.refresh_tokens = ['refresh-1', 'refresh-2', 'refresh-3']
        self.reject_bearer = set()
        self.streams = []          # each: list of SSE event dicts for the next /responses call
        self.models = {'models': [{'slug': 'gpt-test', 'display_name': 'GPT Test', 'visibility': 'list'},
                                  {'slug': 'hidden', 'display_name': 'Hidden', 'visibility': 'hide'}]}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _json(self, value, code=200):
                raw = json.dumps(value).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                parsed = urllib.parse.urlsplit(self.path)
                query = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
                if parsed.path == '/authorize':
                    fake.auth_queries.append(query)
                    back = {'state': 'wrong' if fake.tamper_state else query['state'], 'scope': fake.scope}
                    if fake.callback_error:
                        back['error'] = fake.callback_error
                    else:
                        back['code'] = 'code-1'
                        if fake.issue_client:
                            back['client_id'] = fake.issue_client
                    fake.nonce = query['nonce']
                    self.send_response(302)
                    self.send_header('Location', query['redirect_uri'] + '?' + urllib.parse.urlencode(back))
                    self.end_headers()
                elif parsed.path == '/.well-known/openid-configuration':
                    self._json({'jwks_uri': fake.base + '/jwks'})
                elif parsed.path == '/jwks':
                    self._json(JWKS)
                elif parsed.path == '/v1/models':
                    fake.bearer.append(self.headers.get('Authorization'))
                    if self.headers.get('Authorization') in fake.reject_bearer:
                        return self._json({'error': {'code': 'invalid_api_key', 'message': 'bad key'}}, 401)
                    self._json(fake.models)
                else:
                    self.send_error(404)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get('Content-Length') or 0))
                if self.path == '/token':
                    fields = {k: v[0] for k, v in urllib.parse.parse_qs(raw.decode()).items()}
                    fake.token_posts.append(fields)
                    if fields.get('refresh_token') == 'revoked':
                        return self._json({'error': 'invalid_grant'}, 400)
                    aud = fields['client_id']
                    claims = {'iss': fake.base, 'aud': aud, 'sub': fake.subject, 'email': 'ada@example.com',
                              'exp': time.time() + 600, 'nonce': fake.nonce_override or getattr(fake, 'nonce', None)}
                    self._json({'access_token': fake.access.pop(0), 'refresh_token': fake.refresh_tokens.pop(0),
                                'id_token': jwt(claims, sign=fake.sign), 'token_type': 'Bearer', 'expires_in': 3600, 'scope': fake.scope})
                elif self.path == '/v1/responses':
                    bearer = self.headers.get('Authorization')
                    fake.bearer.append(bearer)
                    if bearer in fake.reject_bearer:
                        return self._json({'error': {'code': 'invalid_token', 'message': 'expired'}}, 401)
                    fake.response_posts.append(json.loads(raw))
                    events = fake.streams.pop(0)
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    for event in events:
                        self.wfile.write(('event: %s\ndata: %s\n\n' % (event['type'], json.dumps(event))).encode())
                    self.wfile.flush()
                else:
                    self.send_error(404)

        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.base = 'http://127.0.0.1:%d' % self.server.server_address[1]
        self.endpoints = openai_signin.Endpoints(issuer=self.base, authorize=self.base + '/authorize', token=self.base + '/token',
                                                 resource=self.base + '/v1')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def browser(self, url):
        """Stands in for the owner's browser: follows the sign-in redirect back to Genome's loopback listener."""
        def visit():
            try:
                urllib.request.urlopen(url, timeout=10).read()
            except Exception:
                pass
        threading.Thread(target=visit, daemon=True).start()


def text_stream(text, calls=()):
    output = ([{'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': text}]}] if text else []) + [
        {'type': 'function_call', 'call_id': c['id'], 'name': c['name'], 'namespace': 'genome', 'arguments': json.dumps(c['arguments'])} for c in calls]
    events = [{'type': 'response.output_text.delta', 'delta': part} for part in ([text[:2], text[2:]] if text else [])]
    return events + [{'type': 'response.completed', 'response': {'output': output}}]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home, self.project = Path(self.tmp.name) / 'home', Path(self.tmp.name) / 'project'
        self.project.mkdir()
        self.store = Store(self.home)
        self.fake = FakeOpenAI()
        self.addCleanup(self.fake.close)
        self.said = []
        patcher = mock.patch.dict(os.environ, {'GENOME_LIBRARY': ''})        # never pick up a real ~/.agents during tests
        patcher.start()
        self.addCleanup(patcher.stop)

    def sign_in(self, record=None, **kw):
        return openai_signin.sign_in('urn:uuid:11111111-1111-4111-8111-111111111111', record=record, endpoints=self.fake.endpoints,
                                     open_browser=self.fake.browser, say=self.said.append, wait=10, **kw)

    def signed_in_provider(self):
        self.store.update(openai=self.sign_in())
        return providers.OpenAIProvider(self.store, 'gpt-test', endpoints=self.fake.endpoints)


class StoreTests(Base):
    def test_round_trip_is_private_and_the_host_id_is_stable_and_anonymous(self):
        self.assertEqual(self.store.load(), {})
        self.store.update(anthropic={'api_key': 'sk-test'})
        self.assertEqual(Store(self.home).load()['anthropic']['api_key'], 'sk-test')
        first = self.store.host_id()
        self.assertRegex(first, r'^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$')
        self.assertEqual(Store(self.home).host_id(), first)
        if sys.platform != 'win32':
            self.assertEqual(self.store.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual([p.name for p in self.home.iterdir()], [self.store.path.name])

    def test_refresh_lock_excludes_a_second_holder_and_recovers_a_stale_one(self):
        with self.store.lock():
            with self.assertRaises(TimeoutError):
                with self.store.lock(wait=0.2):
                    pass
        stale = self.home / 'refresh.lock'
        stale.write_text('')
        os.utime(stale, (time.time() - 600, time.time() - 600))
        with self.store.lock(wait=1):
            pass


class SignInTests(Base):
    def test_first_sign_in_registers_genome_and_returns_a_complete_record(self):
        record = self.sign_in()
        query = self.fake.auth_queries[0]
        self.assertEqual(query['client_id'], 'dynamic_agent_client')
        self.assertEqual(query['agent_name_hint'], 'Genome')
        self.assertEqual(query['ext_agent_host_id'], 'urn:uuid:11111111-1111-4111-8111-111111111111')
        self.assertEqual((query['response_type'], query['code_challenge_method'], query['scope']), ('code', 'S256', openai_signin.SCOPE))
        self.assertEqual(query['resource'], self.fake.endpoints.resource)
        self.assertRegex(query['redirect_uri'], r'^http://127\.0\.0\.1:\d+/auth/callback$')
        exchange = self.fake.token_posts[0]
        self.assertEqual(set(exchange), {'grant_type', 'client_id', 'code', 'code_verifier', 'redirect_uri', 'resource'})
        self.assertEqual((exchange['grant_type'], exchange['client_id'], exchange['code']), ('authorization_code', 'oaiapp_test123', 'code-1'))
        self.assertEqual(exchange['redirect_uri'], query['redirect_uri'])
        self.assertEqual(b64(hashlib.sha256(exchange['code_verifier'].encode()).digest()), query['code_challenge'])
        self.assertEqual((record['client_id'], record['subject'], record['email']), ('oaiapp_test123', 'user-1', 'ada@example.com'))
        self.assertEqual((record['access_token'], record['refresh_token'], record['signature_verified']), ('access-1', 'refresh-1', True))
        self.assertIn('chatgpt.tokens.use.direct', record['scopes'])
        self.assertTrue(any(line.startswith(self.fake.base + '/authorize?') for line in self.said))       # the paste-it-yourself fallback

    def test_signing_in_again_reuses_the_registration_and_sends_hints(self):
        record = self.sign_in()
        self.fake.issue_client = None                       # reauthorization may omit client_id
        again = self.sign_in(record=record)
        query = self.fake.auth_queries[1]
        self.assertEqual(query['client_id'], 'oaiapp_test123')
        self.assertNotIn('agent_name_hint', query)
        self.assertEqual((query['id_token_hint'], query['login_hint']), (record['id_token'], 'ada@example.com'))
        self.assertEqual(again['client_id'], 'oaiapp_test123')

    def test_every_way_a_sign_in_can_be_wrong_is_refused_before_anything_is_saved(self):
        cases = [('tamper_state', True, 'did not match'), ('callback_error', 'access_denied', 'declined'),
                 ('scope', 'openid profile email offline_access', 'plan'), ('nonce_override', 'other', 'attempt'),
                 ('sign', False, 'signature'), ('issue_client', None, 'register')]
        for attribute, value, word in cases:
            with self.subTest(attribute):
                fake = FakeOpenAI()
                self.addCleanup(fake.close)
                setattr(fake, attribute, value)
                with self.assertRaisesRegex(openai_signin.SignInError, word):
                    openai_signin.sign_in('urn:uuid:x', endpoints=fake.endpoints, open_browser=fake.browser, say=lambda _: None, wait=10)
                if attribute in ('tamper_state', 'callback_error', 'issue_client'):
                    self.assertEqual(fake.token_posts, [])              # no code was exchanged

    def test_a_different_account_or_app_registration_on_reauthorization_is_rejected(self):
        record = self.sign_in()
        self.fake.subject = 'someone-else'
        self.fake.issue_client = None
        with self.assertRaisesRegex(openai_signin.SignInError, 'different ChatGPT account'):
            self.sign_in(record=record)
        self.fake.issue_client = 'oaiapp_other'
        with self.assertRaisesRegex(openai_signin.SignInError, 'different app registration'):
            self.sign_in(record=record)

    def test_identity_token_claims_are_checked_even_when_keys_cannot_be_fetched(self):
        def no_keys(url):
            raise OSError('offline')
        good = {'iss': 'https://auth.openai.com', 'aud': 'oaiapp_x', 'sub': 'u', 'exp': time.time() + 60, 'nonce': 'n'}
        claims, verified = openai_signin.check_id_token(jwt(good), endpoints=openai_signin.Endpoints(), client_id='oaiapp_x', nonce='n', fetch=no_keys)
        self.assertEqual((claims['sub'], verified), ('u', False))
        for change, word in (({'iss': 'https://evil.example'}, 'did not come'), ({'aud': 'oaiapp_y'}, 'different app'),
                             ({'exp': time.time() - 1}, 'expired'), ({'nonce': 'z'}, 'attempt'), ({'sub': ''}, 'no account')):
            with self.subTest(word):
                with self.assertRaisesRegex(openai_signin.SignInError, word):
                    openai_signin.check_id_token(jwt(dict(good, **change)), endpoints=openai_signin.Endpoints(), client_id='oaiapp_x',
                                                 nonce='n', fetch=no_keys)

    def test_rs256_verification_accepts_the_real_signature_and_nothing_else(self):
        token = jwt({'a': 1})
        self.assertIs(openai_signin.verify_rs256(token, JWKS['keys']), True)
        head, body, signature = token.split('.')
        self.assertIs(openai_signin.verify_rs256(head + '.' + b64(b'{"a":2}') + '.' + signature, JWKS['keys']), False)
        self.assertIsNone(openai_signin.verify_rs256(jwt({'a': 1}, kid='unknown'), JWKS['keys']))
        self.assertIsNone(openai_signin.verify_rs256(jwt({'a': 1}, alg='ES256'), JWKS['keys']))

    def test_refresh_rotates_the_token_and_a_live_token_is_not_refreshed(self):
        self.store.update(openai=self.sign_in())
        self.assertEqual(openai_signin.access_token(self.store, endpoints=self.fake.endpoints), 'access-1')
        self.assertEqual(len(self.fake.token_posts), 1)
        saved = self.store.load()['openai']
        saved['saved_at'] -= 3400                                        # inside the five-minute margin
        self.store.update(openai=saved)
        self.assertEqual(openai_signin.access_token(self.store, endpoints=self.fake.endpoints), 'access-2')
        refresh = self.fake.token_posts[1]
        self.assertEqual(refresh, {'grant_type': 'refresh_token', 'client_id': 'oaiapp_test123', 'refresh_token': 'refresh-1',
                                   'resource': self.fake.endpoints.resource})
        self.assertEqual(self.store.load()['openai']['refresh_token'], 'refresh-2')

    def test_a_revoked_sign_in_says_to_log_in_again_and_keeps_tokens_out_of_the_message(self):
        record = dict(self.sign_in(), refresh_token='revoked', saved_at=0)
        self.store.update(openai=record)
        with self.assertRaises(openai_signin.SignInError) as caught:
            openai_signin.access_token(self.store, endpoints=self.fake.endpoints)
        self.assertNotIn('revoked', str(caught.exception))
        self.assertNotIn('access-1', str(caught.exception))


class OpenAIProviderTests(Base):
    def test_request_follows_the_sign_in_route_rules_and_text_streams(self):
        provider = self.signed_in_provider()
        self.assertEqual(provider.models(), [('gpt-test', 'GPT Test')])
        self.fake.streams.append(text_stream('Hello there'))
        heard = []
        reply = provider.respond('Be brief.', [{'role': 'user', 'text': 'hi'}], tools.SPECS, heard.append)
        self.assertEqual((reply['text'], reply['calls'], ''.join(heard)), ('Hello there', [], 'Hello there'))
        body = self.fake.response_posts[0]
        self.assertEqual((body['store'], body['stream'], body['model'], body['instructions']), (False, True, 'gpt-test', 'Be brief.'))
        self.assertEqual(body['input'], [{'role': 'user', 'content': 'hi'}])
        self.assertFalse(providers.OPENAI_FORBIDDEN & set(body))
        self.assertEqual([t['type'] for t in body['tools']], ['namespace'])
        self.assertEqual([t['name'] for t in body['tools'][0]['tools']], [s['name'] for s in tools.SPECS])
        self.assertEqual(self.fake.bearer[-1], 'Bearer access-1')

    def test_tool_calls_come_back_parsed_and_history_is_replayed_statelessly(self):
        provider = self.signed_in_provider()
        self.fake.streams.append(text_stream('', [{'id': 'call_1', 'name': 'read_file', 'arguments': {'path': 'a.txt'}}]))
        reply = provider.respond(None, [{'role': 'user', 'text': 'read it'}], tools.SPECS)
        self.assertEqual(reply['calls'], [{'id': 'call_1', 'name': 'read_file', 'arguments': {'path': 'a.txt'}}])
        history = [{'role': 'user', 'text': 'read it'}, {'role': 'assistant', 'text': '', 'calls': reply['calls']},
                   {'role': 'tool', 'id': 'call_1', 'name': 'read_file', 'output': 'contents'}]
        self.fake.streams.append(text_stream('Done'))
        provider.respond(None, history, tools.SPECS)
        sent = self.fake.response_posts[1]['input']
        self.assertEqual(sent[1], {'type': 'function_call', 'call_id': 'call_1', 'name': 'read_file', 'namespace': 'genome',
                                   'arguments': '{"path": "a.txt"}'})
        self.assertEqual(sent[2], {'type': 'function_call_output', 'call_id': 'call_1', 'output': 'contents'})
        self.assertNotIn('instructions', self.fake.response_posts[1])

    def test_a_refused_access_token_is_refreshed_once_and_the_request_retried(self):
        provider = self.signed_in_provider()
        self.fake.reject_bearer.add('Bearer access-1')
        self.fake.streams.append(text_stream('ok'))
        self.assertEqual(provider.respond(None, [{'role': 'user', 'text': 'x'}])['text'], 'ok')
        self.assertEqual(self.fake.bearer[-2:], ['Bearer access-1', 'Bearer access-2'])

    def test_failed_incomplete_and_cut_off_streams_are_errors_never_answers(self):
        provider = self.signed_in_provider()
        for events, code in (([{'type': 'response.failed', 'response': {'error': {'code': 'subscription_sharing_usage_limit_exceeded'}}}],
                              'subscription_sharing_usage_limit_exceeded'),
                             ([{'type': 'response.incomplete', 'response': {}}], 'incomplete'),
                             ([{'type': 'response.output_text.delta', 'delta': 'half'}], 'cut_off')):
            with self.subTest(code):
                self.fake.streams.append(events)
                with self.assertRaises(providers.ProviderError) as caught:
                    provider.respond(None, [{'role': 'user', 'text': 'x'}])
                self.assertEqual(caught.exception.code, code)
        self.assertIn('allowance', providers.LIMIT_CODES['subscription_sharing_usage_limit_exceeded'])


class FakeAnthropic:
    def __init__(self, replies):
        fake = self
        self.posts, self.keys, self.replies = [], [], list(replies)

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _json(self, value, code=200):
                raw = json.dumps(value).encode()
                self.send_response(code)
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                fake.keys.append(self.headers.get('x-api-key'))
                if self.headers.get('x-api-key') != 'sk-good':
                    return self._json({'error': {'type': 'authentication_error', 'message': 'bad key'}}, 401)
                self._json({'data': [{'id': 'claude-test', 'display_name': 'Claude Test'}]})

            def do_POST(self):
                fake.keys.append(self.headers.get('x-api-key'))
                fake.posts.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self._json(fake.replies.pop(0))

        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.base = 'http://127.0.0.1:%d/v1' % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class AnthropicProviderTests(Base):
    def test_messages_tools_and_grouped_tool_results(self):
        fake = FakeAnthropic([{'content': [{'type': 'text', 'text': 'Reading.'}, {'type': 'tool_use', 'id': 't1', 'name': 'read_file', 'input': {'path': 'a'}},
                                           {'type': 'tool_use', 'id': 't2', 'name': 'read_file', 'input': {'path': 'b'}}], 'stop_reason': 'tool_use'},
                              {'content': [{'type': 'text', 'text': 'Done.'}], 'stop_reason': 'end_turn'}])
        self.addCleanup(fake.close)
        self.store.update(anthropic={'api_key': 'sk-good'})
        provider = providers.AnthropicProvider(self.store, 'claude-test', base=fake.base)
        self.assertEqual(provider.models(), [('claude-test', 'Claude Test')])
        first = provider.respond('Sys.', [{'role': 'user', 'text': 'go'}], tools.SPECS)
        self.assertEqual([c['id'] for c in first['calls']], ['t1', 't2'])
        history = [{'role': 'user', 'text': 'go'}, {'role': 'assistant', 'text': first['text'], 'calls': first['calls']},
                   {'role': 'tool', 'id': 't1', 'name': 'read_file', 'output': 'A'}, {'role': 'tool', 'id': 't2', 'name': 'read_file', 'output': 'B'}]
        self.assertEqual(provider.respond('Sys.', history, tools.SPECS)['text'], 'Done.')
        body = fake.posts[1]
        self.assertEqual((body['system'], body['model']), ('Sys.', 'claude-test'))
        self.assertEqual([m['role'] for m in body['messages']], ['user', 'assistant', 'user'])
        self.assertEqual([b['tool_use_id'] for b in body['messages'][2]['content']], ['t1', 't2'])
        self.assertEqual(body['tools'][0]['input_schema'], tools.SPECS[0]['parameters'])
        self.assertTrue(all(key == 'sk-good' for key in fake.keys))

    def test_a_bad_key_is_named_plainly_and_never_echoed(self):
        fake = FakeAnthropic([])
        self.addCleanup(fake.close)
        provider = providers.AnthropicProvider(self.store, 'claude-test', base=fake.base)
        with self.assertRaises(providers.ProviderError) as caught:
            provider.models(key='sk-secret-wrong')
        self.assertEqual(caught.exception.code, '401')
        self.assertNotIn('sk-secret-wrong', str(caught.exception))


class ToolTests(Base):
    def make(self, allow=True):
        self.asked, self.details = [], []
        def approve(kind, summary, detail=None):
            self.asked.append((kind, summary))
            self.details.append(detail)
            return allow
        return tools.Tools(self.project, approve, command_timeout=5)

    def test_reading_listing_and_searching_stay_inside_the_project(self):
        (self.project / 'src').mkdir()
        (self.project / 'src' / 'app.py').write_text('def main():\n    return 42\n')
        (self.project / 'node_modules').mkdir()
        (self.project / 'node_modules' / 'x.js').write_text('return 42')
        outside = Path(self.tmp.name) / 'secret.txt'
        outside.write_text('TOP SECRET')
        t = self.make()
        self.assertEqual(t.call('list_files', {}).split('\n'), ['src/', 'src/app.py'])
        self.assertIn('    2      return 42', t.call('read_file', {'path': 'src/app.py'}))
        self.assertEqual(t.call('search_text', {'pattern': r'return \d+'}), 'src/app.py:2: return 42')
        for path in ('../secret.txt', str(outside), 'src/../../secret.txt'):
            for name, arguments in (('read_file', {'path': path}), ('write_file', {'path': path, 'content': 'x'}),
                                    ('edit_file', {'path': path, 'old_text': 'TOP', 'new_text': 'x'}), ('list_files', {'path': path})):
                self.assertTrue(t.call(name, arguments).startswith('REFUSED'), (name, path))
        self.assertEqual(outside.read_text(), 'TOP SECRET')
        self.assertEqual(self.asked, [])

    def test_writes_edits_and_commands_ask_first_and_a_no_changes_nothing(self):
        t = self.make(allow=False)
        self.assertTrue(t.call('write_file', {'path': 'new.txt', 'content': 'hi'}).startswith('REFUSED'))
        self.assertTrue(t.call('run_command', {'command': 'echo hi > made.txt'}).startswith('REFUSED'))
        self.assertEqual(list(self.project.iterdir()), [])
        self.assertEqual([kind for kind, _ in self.asked], ['write', 'command'])
        t = self.make()
        self.assertEqual(t.call('write_file', {'path': 'dir/new.txt', 'content': 'one two one'}), 'Created dir/new.txt')
        self.assertIn('exactly once', t.call('edit_file', {'path': 'dir/new.txt', 'old_text': 'one', 'new_text': 'x'}))
        self.assertEqual(t.call('edit_file', {'path': 'dir/new.txt', 'old_text': 'two', 'new_text': '2'}), 'Edited dir/new.txt')
        self.assertEqual((self.project / 'dir' / 'new.txt').read_text(), 'one 2 one')
        self.assertEqual(t.changed, {'dir/new.txt'})
        self.assertIn('exit code: 0', t.call('run_command', {'command': 'echo hello'}))
        self.assertIn('hello', t.call('run_command', {'command': 'echo hello'}))

    def test_bad_calls_come_back_as_text_for_the_model_not_as_crashes(self):
        t = self.make()
        self.assertIn('no tool named', t.call('delete_everything', {}))
        self.assertIn('wrong arguments', t.call('read_file', {'nope': 1}))
        self.assertTrue(t.call('search_text', {'pattern': '('}).startswith('ERROR'))
        self.assertIn('timed out', t.call('run_command', {'command': '%s -c "import time;time.sleep(30)"' % sys.executable}))


class Script:
    """A provider that plays back scripted replies and remembers what it was shown."""
    name, label, model = 'fake', 'Fake', 'fake-1'

    def __init__(self, replies):
        self.replies, self.seen, self.instructions, self.specs = list(replies), [], [], []

    def respond(self, instructions, history, tool_specs=(), on_text=None):
        self.seen.append([dict(item) for item in history])
        self.instructions.append(instructions)
        self.specs.append([spec['name'] for spec in tool_specs])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(history)
        if on_text and reply['text']:
            on_text(reply['text'])
        return reply


def say(text, calls=()):
    return {'text': text, 'calls': list(calls)}


def write(path, content, call_id='c1'):
    return {'id': call_id, 'name': 'write_file', 'arguments': {'path': path, 'content': content}}


PASS = '%s -c "import sys;sys.exit(0 if open(\'value.txt\').read()==\'right\' else 1)"' % sys.executable


class LoopTests(Base):
    def session(self, replies, check=None):
        self.clock = timing.Timing(self.project)
        self.provider = Script(replies)
        return loop.Session(self.provider, tools.Tools(self.project, lambda kind, summary, detail=None: True), timing=self.clock, check=check)

    def runs(self):
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(self.clock.path)) as conn:
            return [json.loads(row[0]) for row in conn.execute('SELECT record FROM runs ORDER BY rowid')]

    def test_tools_run_and_their_output_goes_back_to_the_model(self):
        (self.project / 'a.txt').write_text('alpha')
        s = self.session([say('', [{'id': 'c1', 'name': 'read_file', 'arguments': {'path': 'a.txt'}}]), say('It says alpha.')])
        result = s.turn('what is in a.txt?')
        self.assertEqual((result['outcome'], result['changed']), ('unchecked', []))
        self.assertIn('alpha', self.provider.seen[1][-1]['output'])
        self.assertEqual([i['role'] for i in s.history], ['user', 'assistant', 'tool', 'assistant'])

    def test_the_project_check_decides_done_and_a_failure_goes_back_to_the_model(self):
        s = self.session([say('', [write('value.txt', 'wrong')]), say('Done!'),
                          say('', [write('value.txt', 'right', 'c2')]), say('Fixed.')], check=PASS)
        result = s.turn('set the value')
        self.assertEqual((result['outcome'], result['changed']), ('passed', ['value.txt']))
        handed_back = self.provider.seen[2][-1]
        self.assertEqual(handed_back['role'], 'user')
        self.assertIn('failed with exit code 1', handed_back['text'])
        run = self.runs()[0]
        self.assertEqual((run['status'], run['validation']['status'], run['origin']), ('succeeded', 'passed', 'observed'))
        self.assertEqual(run['profile']['model'], 'fake:fake-1')
        self.assertTrue(run['profile']['validation_profile'].startswith('check:') and run['profile']['validation_profile'] != 'check:none')
        self.assertEqual(self.clock.estimate(run['profile'])['sample_size'], 1)
        self.assertEqual((self.project / '.genome' / '.gitignore').read_text(), '*\n')

    def test_a_model_that_never_passes_the_check_ends_failed_not_done(self):
        replies = []
        for index in range(3):
            replies += [say('', [write('value.txt', 'wrong%d' % index, 'c%d' % index)]), say('Surely done now.')]
        s = self.session(replies, check=PASS)
        self.assertEqual(s.turn('set the value')['outcome'], 'failed')
        run = self.runs()[0]
        self.assertEqual((run['status'], run['validation']['status']), ('failed', 'failed'))
        self.assertEqual(self.clock.estimate(run['profile'])['sample_size'], 0)

    def test_without_a_check_a_turn_is_recorded_but_never_counted_as_a_success(self):
        s = self.session([say('', [write('note.txt', 'x')]), say('Wrote it.')])
        self.assertEqual(s.turn('write a note')['outcome'], 'unchecked')
        run = self.runs()[0]
        self.assertEqual((run['status'], run['timing_complete'], run['profile']['validation_profile']), ('interrupted', False, 'check:none'))

    def test_a_provider_error_ends_the_run_and_reaches_the_caller(self):
        s = self.session([providers.ProviderError('Could not reach OpenAI.', 'network')])
        with self.assertRaises(providers.ProviderError):
            s.turn('hello')
        self.assertEqual(self.runs()[0]['status'], 'failed')

    def test_a_broken_timing_ledger_never_stops_a_turn(self):
        (self.project / '.genome').mkdir()
        (self.project / '.genome' / 'timing.sqlite').write_bytes(b'this is not a database ' * 50)
        s = self.session([say('Hello.')])
        self.assertEqual(s.turn('hi')['outcome'], 'unchecked')
        self.assertGreaterEqual(self.clock.errors, 1)

    def test_a_refused_tool_is_reported_to_the_model_and_the_step_limit_stops_a_loop(self):
        self.provider = Script([say('', [write('x.txt', 'y')]), say('Understood, I will not write it.')])
        s = loop.Session(self.provider, tools.Tools(self.project, lambda kind, summary, detail=None: False))
        s.turn('write x')
        self.assertTrue(self.provider.seen[1][-1]['output'].startswith('REFUSED'))
        self.assertFalse((self.project / 'x.txt').exists())
        endless = Script([say('', [{'id': 'c%d' % i, 'name': 'list_files', 'arguments': {}}]) for i in range(5)])
        s = loop.Session(endless, tools.Tools(self.project, lambda kind, summary, detail=None: True), max_steps=3)
        s.turn('loop forever')
        self.assertEqual(len(endless.seen), 3)


class LiveTestTests(Base):
    def test_right_answers_pass_wrong_answers_fail_and_both_are_kept_as_evidence(self):
        answers = {'17 rows': '391', 'Ada owns': '{"owner": "Ada", "due": "2026-11-05"}', 'approved launch': 'UNKNOWN'}
        def answer(history):
            return say(next(v for k, v in answers.items() if k in history[-1]['text']))
        good = Script([answer] * 3)
        report, path = livetest.run(good, self.home / 'diagnostics')
        self.assertEqual([c['status'] for c in report['cases']], ['pass', 'pass', 'pass'])
        self.assertEqual((report['provenance']['provider'], report['provenance']['model'], report['provenance']['origin']),
                         ('fake', 'fake-1', 'external_declared'))
        self.assertTrue(all(len(seen) == 1 and seen[0]['role'] == 'user' for seen in good.seen))       # no system prompt, no tools, no history
        self.assertTrue(path.is_file())
        self.assertEqual(len(list((self.home / 'diagnostics' / 'inputs').glob('live-*.json'))), 1)
        bad = Script([say('392'), say('not json'), say('Ada approved it.')])
        report, _ = livetest.run(bad, self.home / 'diagnostics')
        self.assertEqual([c['status'] for c in report['cases']], ['fail', 'fail', 'fail'])
        self.assertEqual(report['promotion_recommendation'].split(';')[0], 'insufficient_for_promotion')


class CliTests(Base):
    def terminal(self, answers, secrets=()):
        answers, secrets, self.out = list(answers), list(secrets), io.StringIO()
        def ask(prompt=''):
            self.out.write(prompt)
            if not answers:
                raise EOFError
            return answers.pop(0)
        def secret(prompt=''):
            self.out.write(prompt)
            return secrets.pop(0)
        return cli.Terminal(ask, secret, self.out)

    def test_first_run_with_claude_asks_once_then_never_again(self):
        fake = FakeAnthropic([{'content': [{'type': 'text', 'text': 'Hi Alex.'}], 'stop_reason': 'end_turn'}])
        self.addCleanup(fake.close)
        original = providers.AnthropicProvider.base
        providers.AnthropicProvider.base = fake.base
        self.addCleanup(setattr, providers.AnthropicProvider, 'base', original)
        term = self.terminal(['2', '', 'say hi', '/quit'], ['sk-wrong', 'sk-good'])
        self.assertEqual(cli.main([], term=term, store=self.store, project=self.project), 0)
        text = self.out.getvalue()
        self.assertIn('Pick a provider', text)
        self.assertIn('did not accept that API key', text)
        self.assertIn('Hi Alex.', text)
        self.assertNotIn('sk-good', text)
        self.assertNotIn('sk-wrong', text)
        saved = self.store.load()
        self.assertEqual((saved['provider'], saved['models'], saved['anthropic']), ('anthropic', {'anthropic': 'claude-test'}, {'api_key': 'sk-good'}))
        fake.replies.append({'content': [{'type': 'text', 'text': 'Back again.'}], 'stop_reason': 'end_turn'})
        term = self.terminal(['hello again', '/quit'])
        self.assertEqual(cli.main([], term=term, store=self.store, project=self.project), 0)
        second = self.out.getvalue()
        self.assertNotIn('Pick a provider', second)
        self.assertNotIn('Paste your Claude API key', second)
        self.assertIn('Back again.', second)

    def test_first_run_with_openai_signs_in_through_the_browser_once(self):
        def fake_sign_in(host_id, say=print, **_):
            return openai_signin.sign_in(host_id, endpoints=self.fake.endpoints, open_browser=self.fake.browser, say=say, wait=10)
        make = lambda name: providers.OpenAIProvider(self.store, endpoints=self.fake.endpoints)
        term = self.terminal(['', ''])
        provider = cli.connect('openai', self.store, term, sign_in=fake_sign_in, make=make)
        self.assertEqual((provider.model, self.store.load()['provider']), ('gpt-test', 'openai'))
        self.assertEqual(self.store.load()['openai']['email'], 'ada@example.com')
        again = cli.connect('openai', self.store, self.terminal([]), sign_in=lambda *a, **k: self.fail('signed in twice'), make=make)
        self.assertEqual(again.model, 'gpt-test')
        self.assertNotIn('access-1', self.out.getvalue())

    def test_check_command_is_saved_per_project_and_status_and_logout_work(self):
        self.store.update(provider='anthropic', anthropic={'api_key': 'sk-good'}, models={'anthropic': 'claude-test'})
        term = self.terminal(['/check python -m pytest', '/check', '/nonsense', '/quit'])
        self.assertEqual(cli.main([], term=term, store=self.store, project=self.project), 0)
        self.assertIn('Current check: python -m pytest', self.out.getvalue())
        self.assertIn('Unknown command', self.out.getvalue())
        self.assertEqual(timing.load_config(self.project), {'check': 'python -m pytest'})
        term = self.terminal([])
        cli.main(['status'], term=term, store=self.store, project=self.project)
        self.assertIn('Claude: API key saved', self.out.getvalue())
        self.assertNotIn('sk-good', self.out.getvalue())
        cli.main(['logout'], term=self.terminal([]), store=self.store, project=self.project)
        self.assertNotIn('anthropic', self.store.load())
        self.assertEqual(cli.main(['wat'], term=self.terminal([]), store=self.store, project=self.project), 2)


def dropping(times):
    """Stands in for open_url: the first `times` connections are reset by the other end, later ones go through."""
    real, calls = openai_signin.open_url, []
    def urlopen(*args, **kwargs):
        calls.append(args[0])
        if len(calls) <= times:
            raise urllib.error.URLError(ConnectionResetError(10054, 'An existing connection was forcibly closed by the remote host'))
        return real(*args, **kwargs)
    return urlopen, calls


class ConnectionAndOpenAIKeyTests(Base):
    terminal = CliTests.terminal

    def setUp(self):
        super().setUp()
        self.waits = []
        patcher = mock.patch.object(openai_signin, '_sleep', self.waits.append)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_dropped_connection_is_retried_and_succeeds_on_the_third_try(self):
        provider = self.signed_in_provider()
        urlopen, calls = dropping(2)
        with mock.patch('genome.openai_signin.open_url', urlopen):
            self.assertEqual(provider.models(), [('gpt-test', 'GPT Test')])
        self.assertEqual((len(calls), self.waits), (3, [0.5, 1]))

    def test_retrying_gives_up_after_seven_tries_on_every_route(self):
        provider = self.signed_in_provider()
        self.store.update(anthropic={'api_key': 'sk-good'})
        claude = providers.AnthropicProvider(self.store, 'claude-test', base='http://127.0.0.1:9/v1')
        for name, call, error in (('openai', provider.models, providers.ProviderError), ('claude', claude.models, providers.ProviderError),
                                  ('sign-in', lambda: openai_signin._post(self.fake.endpoints.token, {}), openai_signin.SignInError)):
            with self.subTest(name):
                urlopen, calls = dropping(99)
                with mock.patch('genome.openai_signin.open_url', urlopen), self.assertRaises(error):
                    call()
                self.assertEqual(len(calls), 7)
        refused = urllib.error.HTTPError('x', 500, 'no', {}, io.BytesIO(b'{}'))
        with mock.patch('genome.openai_signin.open_url', mock.Mock(side_effect=refused)) as once, self.assertRaises(providers.ProviderError):
            claude.models()
        self.assertEqual(once.call_count, 1)                                   # an answer from the server is never retried

    def test_the_provider_is_remembered_even_when_the_model_list_cannot_be_fetched(self):
        self.store.update(openai=self.sign_in())
        make = lambda name: providers.OpenAIProvider(self.store, endpoints=self.fake.endpoints)
        urlopen, _ = dropping(99)
        with mock.patch('genome.openai_signin.open_url', urlopen), self.assertRaises(providers.ProviderError):
            cli.connect('openai', self.store, self.terminal([]), make=make)
        saved = self.store.load()
        self.assertEqual((saved['provider'], saved.get('models')), ('openai', None))
        with mock.patch.dict(providers.PROVIDERS, {'openai': lambda store: make('openai')}):
            self.assertEqual(cli.main([], term=self.terminal(['', '/quit']), store=self.store, project=self.project), 0)
        text = self.out.getvalue()
        self.assertNotIn('Pick a provider', text)
        self.assertIn('Pick a model', text)
        self.assertEqual(self.store.load()['models'], {'openai': 'gpt-test'})

    def test_an_openai_api_key_is_checked_saved_and_used_without_refreshing(self):
        self.fake.reject_bearer.add('Bearer sk-wrong')
        self.fake.models = {'data': [{'id': 'gpt-old', 'created': 1}, {'id': 'gpt-new', 'created': 2}, {'id': 'gpt-4o-realtime-preview', 'created': 3},
                                     {'id': 'text-embedding-3-small'}, {'id': 'o3-mini'}, {'id': 'dall-e-3'}, {'id': 'gpt-4o-mini-tts'}]}
        make = lambda name: providers.OpenAIProvider(self.store, endpoints=self.fake.endpoints)
        term = self.terminal(['2', ''], ['sk-wrong', 'sk-good'])
        provider = cli.connect('openai', self.store, term, sign_in=lambda *a, **k: self.fail('opened the browser'), make=make)
        text = self.out.getvalue()
        self.assertIn('Sign in with ChatGPT', text)
        self.assertIn('platform.openai.com/api-keys', text)
        self.assertIn('did not accept that API key', text)
        self.assertNotIn('sk-good', text)
        self.assertEqual(provider.models(), [('gpt-new', 'gpt-new'), ('gpt-old', 'gpt-old'), ('o3-mini', 'o3-mini')])
        saved = self.store.load()
        self.assertEqual((saved['openai'], saved['provider'], saved['models']), ({'api_key': 'sk-good'}, 'openai', {'openai': 'gpt-new'}))
        self.assertEqual(openai_signin.access_token(self.store, post=lambda *a, **k: self.fail('refreshed an API key')), 'sk-good')
        self.assertEqual(provider.label, 'OpenAI (API key)')
        cli.main(['status'], term=self.terminal([]), store=self.store, project=self.project)
        self.assertIn('OpenAI: API key saved', self.out.getvalue())

    def test_with_an_api_key_tools_and_replayed_calls_carry_no_namespace(self):
        self.store.update(openai={'api_key': 'sk-good'})
        provider = providers.OpenAIProvider(self.store, 'gpt-test', endpoints=self.fake.endpoints)
        self.fake.streams.append(text_stream('Done'))
        history = [{'role': 'user', 'text': 'read it'}, {'role': 'assistant', 'text': '', 'calls': [{'id': 'c1', 'name': 'read_file', 'arguments': {}}]},
                   {'role': 'tool', 'id': 'c1', 'name': 'read_file', 'output': 'contents'}]
        self.assertEqual(provider.respond(None, history, tools.SPECS)['text'], 'Done')
        body = self.fake.response_posts[0]
        self.assertEqual({t['type'] for t in body['tools']}, {'function'})
        self.assertEqual([t['name'] for t in body['tools']], [s['name'] for s in tools.SPECS])
        self.assertNotIn('namespace', json.dumps(body))
        self.assertEqual(self.fake.bearer[-1], 'Bearer sk-good')


class Dropping:
    """A reply whose connection is lost after `lines` lines (or at once when read whole)."""
    def __init__(self, lines=(), error=None):
        self.lines, self.error = list(lines), error or ConnectionResetError(10054, 'reset')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def close(self):
        pass

    def __iter__(self):
        yield from self.lines
        raise self.error

    def read(self):
        raise self.error


class ReviewFixTests(Base):
    terminal = CliTests.terminal

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(openai_signin, '_sleep', lambda seconds: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_connection_lost_mid_stream_is_a_cut_off_reply_and_is_not_resent(self):
        self.store.update(openai={'api_key': 'sk-good'})
        provider = providers.OpenAIProvider(self.store, 'gpt-test', endpoints=self.fake.endpoints)
        half = [b'data: ' + json.dumps({'type': 'response.output_text.delta', 'delta': 'Hal'}).encode() + b'\n']
        for error in (ConnectionResetError(10054, 'reset'), http.client.IncompleteRead(b'')):
            with self.subTest(type(error).__name__):
                with mock.patch('genome.openai_signin.open_url', mock.Mock(return_value=Dropping(half, error))) as opened, \
                        self.assertRaises(providers.ProviderError) as caught:
                    provider.respond(None, [{'role': 'user', 'text': 'x'}])
                self.assertEqual((caught.exception.code, opened.call_count), ('cut_off', 1))

    def test_a_claude_reply_lost_while_reading_is_never_posted_again(self):
        self.store.update(anthropic={'api_key': 'sk-good'})
        claude = providers.AnthropicProvider(self.store, 'claude-test', base='http://127.0.0.1:9/v1')
        with mock.patch('genome.openai_signin.open_url', mock.Mock(return_value=Dropping())) as opened, \
                self.assertRaises(providers.ProviderError) as caught:
            claude.respond(None, [{'role': 'user', 'text': 'x'}])
        self.assertEqual((caught.exception.code, opened.call_count), ('cut_off', 1))

    def test_broken_http_replies_become_plain_errors(self):
        self.store.update(anthropic={'api_key': 'sk-good'})
        claude = providers.AnthropicProvider(self.store, 'claude-test', base='http://127.0.0.1:9/v1')
        for urlopen, code in ((mock.Mock(return_value=Dropping(error=http.client.IncompleteRead(b'{"da'))), 'cut_off'),
                              (mock.Mock(side_effect=http.client.BadStatusLine('garbage')), 'network')):
            with self.subTest(code), mock.patch('genome.openai_signin.open_url', urlopen), self.assertRaises(providers.ProviderError) as caught:
                claude.models()
            self.assertEqual(caught.exception.code, code)

    def test_a_new_sign_in_or_sign_out_forgets_the_model_picked_for_the_old_one(self):
        self.fake.models = {'data': [{'id': 'gpt-key-model'}]}
        self.store.update(provider='openai', openai=self.sign_in(), models={'openai': 'gpt-test', 'anthropic': 'claude-test'})
        with mock.patch.dict(providers.PROVIDERS, {'openai': lambda store: providers.OpenAIProvider(store, endpoints=self.fake.endpoints)}):
            self.assertEqual(cli.main(['login'], term=self.terminal(['1', '2', ''], ['sk-new']), store=self.store, project=self.project), 0)
        self.assertIn('Pick a model', self.out.getvalue())
        saved = self.store.load()
        self.assertEqual((saved['openai'], saved['models']), ({'api_key': 'sk-new'}, {'openai': 'gpt-key-model', 'anthropic': 'claude-test'}))
        with mock.patch.dict(providers.PROVIDERS, {'openai': lambda store: providers.OpenAIProvider(store, 'x', endpoints=self.fake.endpoints)}):
            cli.main([], term=self.terminal(['/logout']), store=self.store, project=self.project)
        self.assertEqual(self.store.load()['models'], {'anthropic': 'claude-test'})
        cli.main(['logout'], term=self.terminal([]), store=self.store, project=self.project)
        self.assertNotIn('models', self.store.load())

    def test_a_failed_or_abandoned_login_leaves_the_working_setup_alone(self):
        before = {'provider': 'anthropic', 'anthropic': {'api_key': 'sk-good'}, 'models': {'anthropic': 'claude-test'}}
        self.store.update(**before)
        self.assertEqual(cli.main(['login'], term=self.terminal(['2'], ['']), store=self.store, project=self.project), 1)
        self.store.update(openai=self.sign_in())
        record = self.store.load()['openai']
        def refused(*_, **__):
            raise openai_signin.SignInError('Sign-in was declined.')
        with self.assertRaises(openai_signin.SignInError):
            cli.connect('openai', self.store, self.terminal(['1']), sign_in=refused, replace=True)
        saved = self.store.load()
        self.assertEqual({k: saved[k] for k in before}, before)
        self.assertEqual(saved['openai'], record)

    def test_a_key_saved_by_another_window_or_a_busy_refresh_is_handled_under_the_lock(self):
        expired_record = {'access_token': 'a', 'refresh_token': 'r', 'saved_at': 0, 'expires_in': 0}
        swapped = mock.Mock()
        swapped.load.side_effect = [{'openai': expired_record}, {'openai': {'api_key': 'sk-other'}}]
        swapped.lock.return_value = contextlib.nullcontext()
        self.assertEqual(openai_signin.access_token(swapped, post=lambda *a, **k: self.fail('refreshed an API key')), 'sk-other')
        busy = mock.Mock()
        busy.load.return_value = {'openai': expired_record}
        busy.lock.return_value.__enter__ = mock.Mock(side_effect=TimeoutError('busy'))
        busy.lock.return_value.__exit__ = mock.Mock(return_value=False)
        with self.assertRaises(openai_signin.SignInError) as caught:
            openai_signin.access_token(busy)
        self.assertIn('Another Genome window', str(caught.exception))

    def test_a_sign_in_reply_lost_while_reading_is_not_resent_and_a_used_up_code_is_explained(self):
        with mock.patch('genome.openai_signin.open_url', mock.Mock(return_value=Dropping())) as opened, self.assertRaises(openai_signin.SignInError):
            openai_signin._post(self.fake.endpoints.token, {})
        self.assertEqual(opened.call_count, 1)
        used = urllib.error.HTTPError('x', 400, 'bad', {}, io.BytesIO(b'{"error": "invalid_grant"}'))
        dropped = urllib.error.URLError(ConnectionResetError(10054, 'reset'))
        with mock.patch('genome.openai_signin.open_url', mock.Mock(side_effect=[dropped, used])), self.assertRaises(openai_signin.SignInError) as caught:
            openai_signin._post(self.fake.endpoints.token, {})
        self.assertIn('connection dropped during sign-in', str(caught.exception))

    def test_a_stalled_handshake_is_retried_then_reported_quickly_not_after_the_long_timeout(self):
        import socket
        listener, held = socket.socket(), []           # accepts the connection, never answers the TLS handshake
        listener.bind(('127.0.0.1', 0))
        listener.listen(16)
        self.addCleanup(lambda: [s.close() for s in held + [listener]])
        threading.Thread(target=lambda: [held.append(listener.accept()[0]) for _ in openai_signin.BACKOFF + (None,)], daemon=True).start()
        self.store.update(anthropic={'api_key': 'sk-good'})
        claude = providers.AnthropicProvider(self.store, 'claude-test', base='https://127.0.0.1:%d/v1' % listener.getsockname()[1], timeout=60)
        waits, started = [], time.monotonic()
        with mock.patch.object(openai_signin, 'CONNECT_TIMEOUT', 0.2), mock.patch.object(openai_signin, '_sleep', waits.append), \
                self.assertRaises(providers.ProviderError) as caught:
            claude.models()
        self.assertEqual((caught.exception.code, waits), ('network', list(openai_signin.BACKOFF)))
        self.assertLess(time.monotonic() - started, 10)


ANSI = ui._ANSI


class UiTests(Base):
    def test_plain_output_has_no_escape_codes_and_styled_output_is_only_used_when_forced_or_interactive(self):
        plain = ui.Style(io.StringIO())
        self.assertFalse(plain.fancy)
        self.assertEqual(plain.paint('text', 'accent', 'bold'), 'text')
        fancy = ui.Style(io.StringIO(), fancy=True)
        self.assertEqual(ANSI.sub('', fancy.paint('text', 'accent', 'bold')), 'text')
        self.assertNotEqual(fancy.paint('text', 'accent'), 'text')

    def test_a_frame_is_square_whatever_is_inside_it(self):
        style = ui.Style(io.StringIO(), fancy=True)
        lines = style.box([style.paint('short', 'ok'), 'x' * 400, '', style.paint('y' * 300, 'bad')], 'Edit src/app.py', 'warn')
        widths = {ui.visible(line) for line in lines}
        self.assertEqual(len(widths), 1, widths)
        self.assertLessEqual(widths.pop(), 100)
        self.assertIn('Edit src/app.py', ANSI.sub('', lines[0]))
        self.assertTrue(ANSI.sub('', lines[2]).rstrip(' │').endswith('…'))

    def test_previews_show_what_is_about_to_happen(self):
        style = ui.Style(io.StringIO(), fancy=False)
        edit = ui.preview(style, 'write', {'path': 'a', 'old': 'one\ntwo\nthree', 'new': 'one\n2\nthree'})
        self.assertIn('- two', edit)
        self.assertIn('+ 2', edit)
        new = ui.preview(style, 'write', {'path': 'a', 'old': None, 'new': '\n'.join('line %d' % i for i in range(30))})
        self.assertEqual((new[0], new[-1]), ('+ line 0', '… 16 more lines'))
        self.assertEqual(ui.preview(style, 'command', {'command': 'pytest -q'}), ['$ pytest -q'])
        self.assertEqual(ui.preview(style, 'write', None), ['(empty file)'])

    def test_tool_results_are_summed_up_in_one_line(self):
        self.assertEqual(ui.summarize('read_file', 'a\nb\nc'), ('3 lines', 'dim'))
        self.assertEqual(ui.summarize('search_text', 'no matches'), ('no matches', 'dim'))
        self.assertEqual(ui.summarize('run_command', 'exit code: 1\nboom'), ('exit code: 1', 'warn'))
        self.assertEqual(ui.summarize('write_file', 'REFUSED: the owner said no to this write'), ('REFUSED: the owner said no to this write', 'bad'))

    def test_the_spinner_cleans_up_after_itself_and_does_nothing_in_plain_mode(self):
        out = io.StringIO()
        spinner = ui.Spinner(ui.Style(out, fancy=True), out)
        spinner.stop()
        spinner.start()
        spinner.start()
        time.sleep(0.25)
        spinner.stop()
        spinner.stop()
        self.assertIn('Thinking', out.getvalue())
        self.assertTrue(out.getvalue().endswith('\r\x1b[2K'))
        quiet = io.StringIO()
        plain = ui.Spinner(ui.Style(quiet, fancy=False), quiet)
        plain.start()
        plain.stop()
        self.assertEqual(quiet.getvalue(), '')

    def test_a_styled_session_shows_the_frame_the_diff_and_the_tool_lines(self):
        (self.project / 'value.txt').write_text('old\n')
        out = io.StringIO()
        answers = ['change the value', 'y', '/quit']
        term = cli.Terminal(lambda prompt='': answers.pop(0), None, out, fancy=True)
        provider = Script([say('Updating it.', [write('value.txt', 'new\n')]), say('Done.\nAll set.')])
        self.store.update(provider='fake')
        self.assertEqual(cli.repl(provider, self.store, term, self.project, library=library.Library(None)), 0)
        text = ANSI.sub('', out.getvalue())
        for piece in ('◆ Genome', 'provider  Fake', 'model     fake-1', '● Updating it.', '▸ Write  value.txt', 'Replace value.txt',
                      '- old', '+ new', 'Allow?', '⎿ Replaced value.txt', '● Done.\n  All set.', 'Changed (not checked): value.txt'):
            self.assertIn(piece, text)
        self.assertEqual((self.project / 'value.txt').read_text(), 'new\n')
        frame = [line for line in text.splitlines() if line.startswith(('╭', '│', '╰'))]
        self.assertEqual(len({len(line) for line in frame}), 1)


class LibraryTests(Base):
    def setUp(self):
        super().setUp()
        root = Path(self.tmp.name) / 'agents-home'
        (root / 'skills' / 'alpha').mkdir(parents=True)
        (root / 'skills' / 'alpha' / 'SKILL.md').write_text('---\nname: alpha\ndescription: "Do alpha things well."\n---\n\n# Alpha\nStep one.\n')
        (root / 'skills' / 'alpha' / 'notes.md').write_text('extra notes')
        (root / 'skills' / 'no-skill-file').mkdir()
        (root / 'agents' / '01-reviewer').mkdir(parents=True)
        (root / 'agents' / '01-reviewer' / 'AGENT.md').write_text('Reviewer spec.')
        (root / 'agents' / 'reviewer.md').write_text('---\nname: reviewer\ndescription: Reviews code.\ntools: Read, Grep, WebSearch\n---\n\nYou are the reviewer. Read ~/.claude/agents/01-reviewer/AGENT.md first.\n')
        (root / 'agents' / 'README.md').write_text('# Just a document\n')
        (root / 'plugins' / 'pack' / 'skills' / 'beta').mkdir(parents=True)
        (root / 'plugins' / 'pack' / 'skills' / 'beta' / 'SKILL.md').write_text('---\nname: beta\ndescription: Beta.\n---\nBeta body.\n')
        (root / 'plugins' / 'marketplace.json').write_text(json.dumps({'plugins': [
            {'name': 'pack', 'source': {'source': 'local', 'path': './plugins/pack'}},
            {'name': 'ghost', 'source': {'source': 'local', 'path': './plugins/ghost'}},
            {'name': 'escape', 'source': {'source': 'local', 'path': '../../outside'}}]}))
        (Path(self.tmp.name) / 'outside.txt').write_text('PRIVATE')
        self.root = root
        self.lib = library.Library(root)

    def test_skills_agents_and_plugins_are_found_and_plain_documents_are_not_agents(self):
        self.assertEqual(sorted(self.lib.skills), ['alpha', 'beta'])
        self.assertEqual(self.lib.skills['beta']['plugin'], 'pack')
        self.assertEqual(sorted(self.lib.agents), ['reviewer'])
        self.assertEqual([(p['name'], p['present']) for p in self.lib.plugins], [('pack', True), ('ghost', False), ('escape', False)])
        self.assertIn('- alpha: Do alpha things well.', self.lib.catalog())
        self.assertIn('- reviewer: Reviews code.', self.lib.catalog())
        self.assertFalse(library.Library(None))
        self.assertFalse(library.Library(Path(self.tmp.name) / 'does-not-exist'))

    def test_reading_is_confined_to_the_library_and_claude_style_paths_map_into_it(self):
        self.assertEqual(self.lib.read('~/.claude/agents/01-reviewer/AGENT.md'), 'Reviewer spec.')
        self.assertEqual(self.lib.read('agents/01-reviewer'), 'AGENT.md')
        for path in ('../outside.txt', '~/.claude/../../outside.txt', str(Path(self.tmp.name) / 'outside.txt')):
            self.assertTrue(self.lib.read(path).startswith('REFUSED'), path)
        self.assertIn('skills/alpha/notes.md', self.lib.skill_text('alpha'))
        self.assertTrue(self.lib.skill_text('nope').startswith('REFUSED'))
        self.assertEqual(self.lib.agent('reviewer')['allowed_tools'], ['read_file', 'search_text'])

    def test_linked_skill_folder_is_readable_without_allowing_escape(self):
        external = Path(self.tmp.name) / 'external-skills'
        linked_target = external / 'linked-skill'
        linked_target.mkdir(parents=True)
        (linked_target / 'SKILL.md').write_text('---\nname: linked-skill\ndescription: Linked skill.\n---\n# Linked\n')
        (linked_target / 'extra.md').write_text('extra linked notes')
        (external / 'sibling-secret.txt').write_text('DO NOT READ')
        link_path = self.root / 'skills' / 'linked-skill'
        try:
            os.symlink(linked_target, link_path, target_is_directory=True)
        except OSError:
            if sys.platform != 'win32':
                self.skipTest('symlinks unavailable')
            done = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link_path), str(linked_target)],
                                  capture_output=True, text=True)
            if done.returncode != 0:
                self.skipTest('directory junctions unavailable')
            self.addCleanup(lambda p=link_path: os.rmdir(p) if p.exists() else None)
        lib = library.Library(self.root)
        self.assertIn('linked-skill', lib.skills)
        self.assertIn('skills/linked-skill/extra.md', lib.skill_text('linked-skill'))
        self.assertEqual(lib.read('skills/linked-skill/extra.md'), 'extra linked notes')
        self.assertEqual(lib.read('~/.claude/skills/linked-skill/extra.md'), 'extra linked notes')
        for bad in ('skills/linked-skill/../sibling-secret.txt', 'skills/linked-skill/sub/../../sibling-secret.txt',
                    '../external-skills/sibling-secret.txt', str(external / 'sibling-secret.txt')):
            self.assertTrue(lib.read(bad).startswith('REFUSED'), bad)

    def test_the_model_is_told_about_the_library_and_can_load_a_skill(self):
        provider = Script([say('', [{'id': 'c1', 'name': 'use_skill', 'arguments': {'name': 'alpha'}}]), say('Loaded.')])
        s = loop.Session(provider, tools.Tools(self.project, lambda kind, summary, detail=None: True), library=self.lib)
        s.turn('do alpha')
        self.assertIn('- alpha: Do alpha things well.', provider.instructions[0])
        self.assertEqual(provider.specs[0][-3:], ['use_skill', 'read_library', 'run_agent'])
        self.assertIn('Step one.', provider.seen[1][-1]['output'])

    def test_an_agent_runs_with_its_own_instructions_and_only_the_tools_it_declared(self):
        provider = Script([say('', [{'id': 'c1', 'name': 'run_agent', 'arguments': {'name': 'reviewer', 'task': 'review value.txt'}}]),
                           say('', [write('hack.txt', 'x', 'c2'), {'id': 'c3', 'name': 'read_library', 'arguments': {'path': '~/.claude/agents/01-reviewer/AGENT.md'}}]),
                           say('Report: nothing to fix.'), say('The reviewer found nothing.')])
        s = loop.Session(provider, tools.Tools(self.project, lambda kind, summary, detail=None: True), library=self.lib)
        s.turn('get it reviewed')
        self.assertTrue(provider.instructions[1].startswith('You are the reviewer.'))
        self.assertIn('read_library', provider.instructions[1])
        self.assertEqual(provider.specs[1], ['read_file', 'search_text', 'use_skill', 'read_library'])
        child_results = [item['output'] for item in provider.seen[2] if item['role'] == 'tool']
        self.assertEqual(child_results, ['REFUSED: this agent is not allowed to use write_file', 'Reviewer spec.'])
        self.assertFalse((self.project / 'hack.txt').exists())
        self.assertEqual(provider.seen[3][-1]['output'], 'Report: nothing to fix.')
        self.assertTrue(s.run_agent('nobody', 'x').startswith('REFUSED'))

    def test_library_commands_in_the_session(self):
        answers = ['/skills', '/agents', '/plugins', '/skill alpha', '/skill nope', '/agent reviewer look around', '/quit']
        out = io.StringIO()
        def ask(prompt=''):
            out.write(prompt)
            return answers.pop(0)
        provider = Script([say('Report: looks fine.')])
        cli.repl(provider, self.store, cli.Terminal(ask, None, out), self.project, library=self.lib)
        text = out.getvalue()
        for piece in ('Library: 2 skills, 1 agents', 'alpha', 'Do alpha things well.', 'reviewer', 'pack  skills and agents loaded',
                      'ghost  listed, but its folder ./plugins/ghost is missing', 'Skill alpha loaded', 'no skill named', 'Agent reviewer started',
                      'Report: looks fine.', 'Agent reviewer finished'):
            self.assertIn(piece, text)

    def test_explicit_agent_task_is_retained_for_later_delegation(self):
        answers = ['/agent reviewer Never change lock.txt', '/agent reviewer review other work', '/quit']
        out = io.StringIO()
        provider = Script([say('First report.'), say('Second report.')])
        cli.repl(provider, self.store, cli.Terminal(lambda prompt='': answers.pop(0), None, out), self.project, library=self.lib)
        self.assertIn('Never change lock.txt', provider.instructions[1])
        self.assertNotIn('First report.', provider.instructions[1])

    def test_an_unreadable_entry_is_skipped_and_the_rest_still_loads(self):
        (self.root / 'skills' / 'broken').mkdir()
        real = Path.is_dir
        def flaky(path):
            if path.name == 'broken':
                raise OSError(5, 'Input/output error')
            return real(path)
        with mock.patch.object(Path, 'is_dir', flaky):
            lib = library.Library(self.root)
        self.assertEqual(sorted(lib.skills), ['alpha', 'beta'])
        self.assertEqual(sorted(lib.agents), ['reviewer'])

    def test_default_location_is_the_agents_folder_in_the_home_directory(self):
        with mock.patch.dict(os.environ, {'GENOME_LIBRARY': str(self.root)}):
            self.assertEqual(library.default_root(), self.root)
        with mock.patch.dict(os.environ, {'GENOME_LIBRARY': ''}):
            self.assertIsNone(library.default_root())
        home = Path(self.tmp.name) / 'userhome'
        (home / '.agents').mkdir(parents=True)
        environment = {k: v for k, v in os.environ.items() if k != 'GENOME_LIBRARY'}
        with mock.patch.dict(os.environ, environment, clear=True), mock.patch.object(Path, 'home', return_value=home):
            self.assertEqual(library.default_root(), home / '.agents')


class GoalAndUsageTests(Base):
    def session(self, replies, check=None):
        self.provider = Script(replies)
        return loop.Session(self.provider, tools.Tools(self.project, lambda kind, summary, detail=None: True), check=check)

    def test_a_goal_keeps_going_until_the_model_says_complete_and_the_check_agrees(self):
        s = self.session([say('', [write('value.txt', 'wrong')]), say('Step one done.'),
                          say('All finished.\nGOAL COMPLETE'),
                          say('', [write('value.txt', 'right', 'c2')]), say('Fixed it.\n**GOAL COMPLETE**')], check=PASS)
        outcome = s.pursue('make value.txt right')
        self.assertEqual((outcome['status'], outcome['reason']), ('unverified', 'the model reported completion and the project check passed; task-specific acceptance is not verified'))
        self.assertEqual(outcome['rounds'], 1)          # the failing check was handed back inside the same round until it passed
        first = self.provider.seen[0][0]['text']
        self.assertIn('Goal: make value.txt right', first)
        self.assertIn('GOAL COMPLETE', first)
        self.assertTrue(any('is still failing' in item.get('text', '') or 'failed with exit code' in item.get('text', '')
                            for item in self.provider.seen[-1] if item['role'] == 'user'))

    def test_saying_complete_without_changes_still_has_to_pass_the_check(self):
        (self.project / 'value.txt').write_text('wrong')
        s = self.session([say('Nothing to do.\nGOAL COMPLETE'), say('', [write('value.txt', 'right')]), say('Now it is.\nGOAL COMPLETE')], check=PASS)
        outcome = s.pursue('make value.txt right')
        self.assertEqual((outcome['status'], outcome['rounds']), ('unverified', 2))
        self.assertIn('You reported the goal complete, but the project check', self.provider.seen[1][-1]['text'])

    def test_blocked_limit_and_no_check_are_reported_honestly(self):
        s = self.session([say('I need the API password.\nGOAL BLOCKED: the staging password')])
        self.assertEqual(s.pursue('deploy')['reason'], 'the staging password')
        s = self.session([say('Working on it.')] * 3)
        outcome = s.pursue('never ends', max_rounds=3)
        self.assertEqual((outcome['status'], outcome['rounds']), ('limit', 3))
        self.assertIn('Continue toward the goal: never ends', self.provider.seen[1][-1]['text'])
        s = self.session([say('Done.\nGOAL COMPLETE')])
        self.assertIn('no project check is set', s.pursue('x')['reason'])
        self.assertEqual(s.goal['status'], 'unverified')

    def test_usage_adds_up_requests_tokens_and_tool_calls_including_an_agents(self):
        def counted(text, calls=(), tokens=(100, 10)):
            return {'text': text, 'calls': list(calls), 'usage': {'input': tokens[0], 'output': tokens[1]}}
        s = self.session([counted('', [{'id': 'c1', 'name': 'list_files', 'arguments': {}}]), counted('Done.', tokens=(250, 20)), say('No usage reported.')])
        s.turn('look')
        s.turn('again')
        self.assertEqual(s.usage, {'turns': 2, 'requests': 3, 'tool_calls': 1, 'input': 350, 'output': 30, 'unreported': 1})

    def test_providers_report_token_counts(self):
        provider = self.signed_in_provider()
        events = text_stream('hi')
        events[-1]['response']['usage'] = {'input_tokens': 12, 'output_tokens': 3, 'total_tokens': 15}
        self.fake.streams.append(events)
        self.assertEqual(provider.respond(None, [{'role': 'user', 'text': 'x'}])['usage'], {'input': 12, 'output': 3})
        self.fake.streams.append(text_stream('hi'))
        self.assertIsNone(provider.respond(None, [{'role': 'user', 'text': 'x'}])['usage'])
        fake = FakeAnthropic([{'content': [{'type': 'text', 'text': 'ok'}], 'stop_reason': 'end_turn', 'usage': {'input_tokens': 7, 'output_tokens': 2}}])
        self.addCleanup(fake.close)
        self.store.update(anthropic={'api_key': 'sk-good'})
        claude = providers.AnthropicProvider(self.store, 'claude-test', base=fake.base)
        self.assertEqual(claude.respond(None, [{'role': 'user', 'text': 'x'}])['usage'], {'input': 7, 'output': 2})

    def test_goal_and_usage_commands(self):
        answers = ['/goal', '/goal write the note', '/goal', '/usage', '/goal off', '/quit']
        out = io.StringIO()
        def ask(prompt=''):
            out.write(prompt)
            return answers.pop(0)
        provider = Script([{'text': '', 'calls': [write('note.txt', 'hello')], 'usage': {'input': 1200, 'output': 40}},
                           {'text': 'Wrote it.\nGOAL COMPLETE', 'calls': [], 'usage': {'input': 1300, 'output': 12}}])
        answers.insert(2, 'y')
        cli.repl(provider, self.store, cli.Terminal(ask, None, out), self.project, library=library.Library(None))
        text = out.getvalue()
        for piece in ('No goal is set.', 'Goal, round 1 of 10', 'Goal reported complete, unverified after 1 round', 'Goal: write the note\nStatus: unverified after 1 round',
                      '1 turn, 2 model requests, 1 tool call', 'in 2,500   out 52   total 2,552', 'Goal cleared.'):
            self.assertIn(piece, text)
        self.assertEqual((self.project / 'note.txt').read_text(), 'hello')



def interrupt(history):
    raise KeyboardInterrupt


class CommandTests(Base):
    def go(self, answers, replies=(), lib=None):
        answers, out = list(answers), io.StringIO()
        def ask(prompt=''):
            out.write(prompt)
            if not answers:
                raise EOFError
            return answers.pop(0)
        self.provider = Script(list(replies))
        cli.repl(self.provider, self.store, cli.Terminal(ask, None, out), self.project, library=lib or library.Library(None))
        self.assertEqual(answers, [], 'the session ended before every scripted line was used')
        return out.getvalue()

    def test_sessions_are_saved_as_you_go_and_can_be_resumed_forked_named_and_exported(self):
        text = self.go(['hello there', '/rename first', '/new', 'second thing', '/resume', '1', 'carry on', '/fork', '/chat save keep', '/chat list',
                        '/chat resume keep', '/chat delete keep', '/chat delete keep', '/export', '/export ../outside.md'],
                       [say('hi'), say('ok'), say('carrying on')])
        for piece in ('This session is now named "first".', 'New conversation.', 'Pick a session to resume:', 'Resumed first (1 turns)', 'Forked.',
                      'Saved this conversation as "keep".', 'keep', 'Resumed "keep" as a new session', 'Deleted "keep".', 'There is no saved chat named keep.',
                      'Conversation written to genome-session-', 'Could not export'):
            self.assertIn(piece, text)
        self.assertEqual([item['text'] for item in self.provider.seen[2] if item['role'] == 'user'], ['hello there', 'carry on'])
        exported = next(self.project.glob('genome-session-*.md')).read_text()
        self.assertIn('## You\n\nhello there', exported)
        self.assertIn('## Genome\n\ncarrying on', exported)
        self.assertFalse((self.project.parent / 'outside.md').exists())
        self.assertEqual((self.project / '.genome' / '.gitignore').read_text(), '*\n')
        again = self.go(['/resume first-nope', '/resume 1', 'and again'], [say('still here')])           # a later run of genome in the same folder
        self.assertIn('There is no saved session first-nope.', again)
        self.assertIn('hello there', [item['text'] for item in self.provider.seen[0]])

    def test_compact_swaps_the_conversation_for_a_summary_and_a_side_question_leaves_no_trace(self):
        text = self.go(['/compact', 'first', '/side what colour?', 'second', '/compact the files', 'third', '/status'],
                       [say('one'), say('blue'), say('two'), say('SUMMARY TEXT'), {'text': 'three', 'calls': [], 'usage': {'input': 4321, 'output': 5}}])
        self.assertIn('Nothing to compact yet.', text)
        self.assertIn('blue', text)
        self.assertIn('Side answer. The main conversation is unchanged.', text)
        self.assertIn('Do not use tools', self.provider.seen[1][-1]['text'])
        self.assertEqual(self.provider.specs[1], [])
        self.assertNotIn('what colour?', json.dumps(self.provider.seen[2]))
        self.assertIn('Compacted 4 messages; retained user-role messages and a model-generated summary of 12 characters.', text)
        self.assertIn('Pay particular attention to: the files', self.provider.seen[3][-1]['text'])
        self.assertEqual(len(self.provider.seen[4]), 4)
        self.assertEqual(self.provider.seen[4][0]['text'], 'first')
        self.assertEqual(self.provider.seen[4][1]['text'], 'second')
        self.assertIn('SUMMARY TEXT', self.provider.seen[4][2]['text'])
        self.assertIn('4,321 tokens in the last request', text)

    def test_an_at_sign_attaches_a_file_and_a_bang_runs_a_command_the_model_is_told_about(self):
        (self.project / 'src').mkdir()
        (self.project / 'src' / 'app.py').write_text('print("alpha")\n')
        (self.project / 'src' / 'one.txt').write_text('1')
        (self.project / 'src' / 'two.txt').write_text('2')
        text = self.go(['explain @app.py and @src/one.txt and @missing.py to me@example.com', 'which @.txt', '!%s -c "print(6*7)"' % sys.executable, '!', 'what happened'],
                       [say('a'), say('b'), say('c')])
        self.assertIn('attached: src/app.py, src/one.txt', text)
        first = self.provider.seen[0][-1]['text']
        self.assertIn('[File src/app.py]\n    1  print("alpha")', first)
        self.assertNotIn('missing.py]', first)
        self.assertIn('@.txt matches 2 files', text)
        self.assertIn('42', text)
        self.assertIn('exit code: 0', text)
        self.assertIn('Usage: !command', text)
        self.assertIn('I ran this command myself', json.dumps(self.provider.seen[2]))

    def test_an_added_folder_is_reachable_and_everything_else_outside_the_project_still_is_not(self):
        other, secret = Path(self.tmp.name) / 'other', Path(self.tmp.name) / 'secret'
        other.mkdir()
        secret.mkdir()
        target, blocked = (other / 'n.txt').as_posix(), (secret / 'n.txt').as_posix()
        text = self.go(['/add-dir %s' % (Path(self.tmp.name) / 'nope'), 'try', '/add-dir %s' % other, 'again', 'y', '/dir'],
                       [say('', [write(target, 'x')]), say('refused'), say('', [write(target, 'x'), write(blocked, 'x', 'c2')]), say('done')])
        self.assertIn('There is no folder at', text)
        self.assertIn('outside the project folder', self.provider.seen[1][-1]['output'])
        self.assertEqual((other / 'n.txt').read_text(), 'x')
        self.assertFalse((secret / 'n.txt').exists())
        self.assertIn('I added another folder', json.dumps(self.provider.seen[2]))
        self.assertIn('Changed (not checked): ' + target, text)

    def test_permission_modes_change_what_asks_and_readonly_changes_nothing(self):
        text = self.go(['/permissions', '/permissions nonsense', '/permissions edits', 'write it', '/permissions readonly', 'again', '/permissions auto', 'run it'],
                       [say('', [write('a.txt', 'one')]), say('ok'), say('', [write('a.txt', 'two')]), say('ok'),
                        say('', [{'id': 'c9', 'name': 'run_command', 'arguments': {'command': '%s -c "open(\'ran.txt\',\'w\').write(\'y\')"' % sys.executable}}]), say('ok')])
        self.assertIn('ask       every file change and every command asks first   (current)', text)
        self.assertIn('Choose one of: ask, edits, auto, readonly', text)
        self.assertNotIn('Allow?', text)
        self.assertEqual((self.project / 'a.txt').read_text(), 'one')
        self.assertIn('read-only', self.provider.seen[3][-1]['output'])
        self.assertTrue((self.project / 'ran.txt').exists())

    def test_rewind_undo_and_restore_put_files_and_the_conversation_back(self):
        (self.project / 'keep.txt').write_text('original')
        script = [say('', [write('keep.txt', 'changed'), write('new.txt', 'made', 'c2')]), say('did one'),
                  say('', [write('keep.txt', 'changed twice')]), say('did two'), say('did three')]
        text = self.go(['/undo', '/permissions edits', 'turn one', 'turn two', '/rewind', '/undo', '/diff', 'turn three', '/restore 1', '/rewind 9', '/rewind 1 chat'], script)
        self.assertIn('Nothing to go back to yet.', text)
        self.assertIn(' 1. turn one   2 file changes', text)
        self.assertIn(' 2. turn two   1 file change', text)
        self.assertIn('Went back to before turn 2: put back 1 file: keep.txt; conversation rewound.', text)
        self.assertIn('-original\n+changed', text)                                   # /diff after the undo: turn one's change is still there
        self.assertEqual([item['text'] for item in self.provider.seen[4] if item['role'] == 'user'], ['turn one', 'turn three'])
        self.assertIn('Went back to before turn 1: put back 2 files: new.txt, keep.txt.', text)
        self.assertEqual((self.project / 'keep.txt').read_text(), 'original')
        self.assertFalse((self.project / 'new.txt').exists())
        self.assertIn('Went back to before turn 1: conversation rewound.', text)

    def test_diff_uses_git_when_the_folder_is_a_repository(self):
        import shutil
        import subprocess
        if not shutil.which('git'):
            self.skipTest('git is not installed')
        run = lambda *args: subprocess.run(('git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid') + args, cwd=self.project, check=True, capture_output=True)
        (self.project / 'a.txt').write_text('one\n')
        run('init', '-q')
        run('add', 'a.txt')
        run('commit', '-q', '-m', 'start')
        clean = self.go(['/diff'])
        (self.project / 'a.txt').write_text('two\n')
        (self.project / 'b.txt').write_text('new\n')
        dirty = self.go(['/diff'])
        self.assertIn('No changes: the folder matches the last commit.', clean)
        for piece in (' M a.txt', '?? b.txt', '-one', '+two'):
            self.assertIn(piece, dirty)

    def test_plan_is_read_only_for_one_turn_then_permissions_return(self):
        text = self.go(['/plan', '/plan add a readme', 'go ahead', 'y'],
                       [say('', [write('README.md', 'x')]), say('1. Create README.md. Go ahead?'), say('', [write('README.md', 'x')]), say('done')])
        self.assertIn('Usage: /plan', text)
        self.assertIn('Plan only. Do not change any file', self.provider.seen[0][-1]['text'])
        self.assertIn('read-only', self.provider.seen[1][-1]['output'])
        self.assertIn('Nothing was changed.', text)
        self.assertEqual((self.project / 'README.md').read_text(), 'x')
        self.assertEqual(text.count('Allow?'), 1)

    def test_a_goal_paused_with_ctrl_c_can_be_edited_resumed_and_cleared(self):
        text = self.go(['/goal resume', '/goal ship it', '/goal', '/goal pause', '/goal edit', '/goal edit ship it well', '/goal resume', '/goal resume', '/goal clear', '/goal'],
                       [interrupt, say('done\nGOAL COMPLETE')])
        for piece in ('No goal is set.', 'Goal paused after 1 round: stopped by the owner', '/goal resume carries on from here.', 'Status: cancelled after 1 round',
                      'Press ctrl+c while a goal is running', 'Usage: /goal edit the new wording', 'Goal changed.', 'Goal, round 2 of 11', 'Goal reported complete, unverified after 2 rounds',
                      'task-specific acceptance is not verified.', 'Goal cleared.'):
            self.assertIn(piece, text)
        self.assertIn('Continue toward the goal: ship it well', self.provider.seen[1][-1]['text'])

    def test_notes_settings_todos_tools_and_custom_commands(self):
        from genome import ui
        self.addCleanup(ui.set_theme, 'default')
        (self.project / 'AGENTS.md').write_text('# Notes\n- Tabs, never spaces.\n')
        (self.project / '.genome' / 'commands').mkdir(parents=True)
        (self.project / '.genome' / 'commands' / 'ship.md').write_text('---\ndescription: Release steps\n---\nShip $ARGUMENTS carefully.')
        todo = {'id': 't1', 'name': 'update_todos', 'arguments': {'items': [{'text': 'read', 'done': True}, {'text': 'write'}, {'nope': 1}]}}
        text = self.go(['/todos', 'start', '/todos', '/memory', '/memory add Ask before deleting.', '/memory reload', '/memory bogus', '/personality', '/personality concise',
                        '/output-style nope', '/theme amber', '/theme', '/config', '/config steps 7', '/config steps 9999', '/config colour red', '/tools', '/commands',
                        '/ship version 2', '/about', '/debug', '/status', '/review', '/nonsense', '/help'],
                       [say('', [todo]), say('listed'), say('shipped')])
        for piece in ('No to-do list yet.', '[x] read', '[ ] write', 'Tabs, never spaces.', 'Added to AGENTS.md.', 'Reloaded AGENTS.md', 'Usage: /memory',
                      'default   (current)', 'Personality: concise.', 'Choose one of: default, concise, teach', 'Theme: amber.', 'amber   (current)',
                      'steps set to 7 for this project.', 'steps must be a whole number from 5 to 200.', 'Settable here: steps, rounds, timeout.',
                      'write_file', 'asks first', 'update_todos', '/ship', 'Release steps', 'genome       0.', 'sign-in file', 'last error   none',
                      'permissions  ask: every file change', 'your library covers it: /skill supervisor', 'Unknown command.', '/resume          pick up an earlier session'):
            self.assertIn(piece, text)
        self.assertIn('Tabs, never spaces.', self.provider.instructions[0])
        self.assertIn('Ask before deleting.', self.provider.instructions[2])
        self.assertIn('keep replies short', self.provider.instructions[2])
        self.assertEqual(self.provider.seen[2][-1]['text'], 'Ship version 2 carefully.')
        self.assertEqual(ui.COLORS['accent'], '38;5;214')
        self.assertEqual(self.store.load()['settings'], {'personality': 'concise', 'theme': 'amber'})
        self.assertEqual(json.loads((self.project / '.genome' / 'config.json').read_text())['steps'], 7)
        self.go(['hello'], [say('hi')])                                              # the next session starts with the saved settings
        self.assertIn('keep replies short', self.provider.instructions[0])


class CognitionAndSelfCurationTests(LoopTests):
    def test_bookkeeper_retries_on_check_failure_and_self_curates_on_rewind_and_correction(self):
        s = self.session([
            say('', [write('value.txt', 'wrong')]), say('try 1'),
            say('', [write('value.txt', 'right', 'c2')]), say('try 2'),
            say('', [write('value.txt', 'right', 'c3')]), say('independent task on value.txt'),
            say('', [write('value.txt', 'right', 'c4')]), say('explicit correction of task 1'),
        ], check=PASS)
        first = s.turn('create value.txt', task_id='task-alpha')
        self.assertEqual(first['outcome'], 'passed')
        run1 = self.runs()[0]
        self.assertEqual((run1['status'], len(run1['retries']), run1['attempt']), ('succeeded', 1, 2))
        profile = run1['profile']
        est1 = self.clock.estimate(profile)
        self.assertEqual(est1['sample_size'], 1)
        t1 = est1['total_active_seconds']['mean']

        # Independent Turn 2 editing the same file (value.txt) stays a separate Bookkeeper sample (F06, V2-A21)
        independent = s.turn('unrelated update to value.txt', task_id='task-beta')
        self.assertEqual(independent['outcome'], 'passed')
        self.assertEqual(self.clock.estimate(profile)['sample_size'], 2)

        # Turn 3 explicitly corrects Turn 1 (same task_id / correction_of) -> Bookkeeper folds Turn 1 into Turn 3
        first_run_id = s.checkpoints[0]['run_id']
        corrected = s.turn('fix formatting in value.txt', task_id='task-alpha', correction_of=first_run_id)
        self.assertEqual(corrected['outcome'], 'passed')
        est2 = self.clock.estimate(profile)
        self.assertEqual(est2['sample_size'], 2)
        runs = self.runs()
        self.assertEqual(runs[0]['status'], 'interrupted')
        self.assertEqual(runs[1]['status'], 'succeeded')
        self.assertEqual(runs[2]['status'], 'succeeded')
        self.assertEqual(runs[2].get('curated_from'), runs[0]['run_id'])
        self.assertEqual(runs[2]['validation']['attempt'], runs[2]['attempt'])

        # Rewinding invalidates the turns so bad/undone work never poisons future estimates
        s.rewind(0)
        est3 = self.clock.estimate(profile)
        self.assertEqual(est3['sample_size'], 0)

    def test_cognition_notation_journaling_abstraction_dreaming_recollection_and_lineage_invalidation(self):
        from genome.cognition import Cognition
        cog = Cognition(self.project)
        self.addCleanup(cog.close)
        s = loop.Session(
            Script([
                say('', [write('value.txt', 'wrong'), write('helper.txt', 'v1', 'c1b')]), say('round 1'),
                say('', [write('value.txt', 'right', 'c2'), write('helper.txt', 'v2', 'c2b')]), say('round 2'),
                say('', [write('value.txt', 'right', 'c3'), write('helper.txt', 'v3', 'c3b')]), say('second episode'),
                say('Recalled answer.'),
            ]),
            tools.Tools(self.project, lambda kind, summary, detail=None: True),
            timing=timing.Timing(self.project),
            check=PASS,
            cognition=cog,
        )
        # 1. Notation (with graph supersession) — NOTE: owner notation does NOT mention helper.txt so abstraction delivery is isolated (F08)
        n1 = cog.notate('Call the deployment artifact a star bundle', kind='terminology')
        n2 = cog.notate('Call the release archive a lunar packet', kind='terminology', supersedes=n1['source_id'])
        self.assertTrue(n1['source_id'] and n2['source_id'])

        # 2. Journaling + TART trace audit across two verified coding turns
        r1 = s.turn('update value.txt and helper.txt')
        self.assertEqual(r1['outcome'], 'passed')
        self.assertTrue(s.last_trace['valid'] and s.last_trace['complete'] and s.last_trace['successful'])
        r2 = s.turn('adjust value.txt and helper.txt again')
        self.assertEqual(r2['outcome'], 'passed')
        journals = cog.journals()
        self.assertEqual(len(journals), 2)
        check_rounds_seen = sorted(j['check_rounds'] for j in journals)
        self.assertEqual(check_rounds_seen, [1, 2])

        # Verify F01 fix: generated journals are NOT in Engine's owner-preference memory
        from genome.engine import Engine
        eng = Engine(cog.db_path, mode='subject-aware')
        try:
            owner_claims = eng.deliver_recall(eng.select_recall(owner=cog.owner, scope=cog.scope, context={}))
            self.assertTrue(all('helper.txt' not in c['value'] and 'Verified episode' not in c['value'] for c in owner_claims))
        finally:
            eng.close()

        # 3. Preemptible Dreaming: first preempted, then completed with atomic evidence-lineage review
        preempted = cog.dream(preempt=lambda: True)
        self.assertEqual(preempted['status'], 'preempted')
        dream_report = cog.dream(preempt=lambda: False)
        self.assertEqual(dream_report['status'], 'completed')
        self.assertGreaterEqual(dream_report['promoted'], 1)
        self.assertTrue(dream_report['reviewed'])

        # 4. Recollection (R1/R2 owner notations + CandidateContext abstractions injected at send boundary)
        recalled = cog.recollect('helper.txt value.txt lunar packet')
        self.assertGreaterEqual(len(recalled['claims']), 1)
        self.assertGreaterEqual(len(recalled['abstractions']), 1)
        s.turn('what should I check when editing value.txt?')
        sent_instructions = s.provider.instructions[-1]
        self.assertIn('Candidate inquiry context', sent_instructions)
        self.assertIn('helper.txt', sent_instructions)
        self.assertIn('origin=agent_generated', sent_instructions)

        # 5. Lineage invalidation: rewinding invalidates the journal and cascades to abstractions derived from it
        s.rewind(0)
        active_abs = [a for a in cog.abstractions() if a['status'] == 'promoted']
        self.assertEqual(active_abs, [])

        # 6. Direct source forgetting also cascades
        n3 = cog.notate('Temporary preference to forget')
        forgotten = cog.forget_source(n3['source_id'])
        self.assertIn(n3['source_id'], forgotten)

    def test_memory_cli_subcommands_notate_journal_abstract_dream_and_recall(self):
        from genome import commands
        from genome.cognition import Cognition
        s = self.session([])
        s.cognition = Cognition(self.project)
        self.addCleanup(s.cognition.close)
        lines = []
        class Term:
            fancy = False
            def say(self, msg=''): lines.append(msg)
            def good(self, msg=''): lines.append(msg)
            def bad(self, msg=''): lines.append(msg)
            def hint(self, msg=''): lines.append(msg)
        ctx = commands.Context(s, Term(), self.store, self.project, {}, None, lambda *a, **k: None)
        for arg in ('notate Call the build artifact a star capsule', 'journal', 'abstract', 'dream', 'recall star capsule'):
            commands.memory(ctx, arg)
        text = '\n'.join(lines)
        for piece in ('Recorded terminology notation', 'No episodic journals recorded yet.',
                      'Synthesized 0 new candidate abstraction(s)', 'Dream consolidation completed',
                      '[terminology] Call the build artifact a star capsule'):
            self.assertIn(piece, text)

    def test_new_session_commands_mcp_hooks_schedule_jev_verify_and_hook_safety(self):
        """Per AGENTS.md: verify /mcp, /hooks, /schedule, /jev, /verify plus pre_turn leak prevention and child-agent hook inheritance."""
        from genome import commands, hooks as hooks_mod, jev_sidecar, library, mcp as mcp_mod, scheduler as sched_mod, timing as timing_mod

        (self.project / 'mod.py').write_text('x = 1\n', encoding='utf-8')
        # 1. Interactive repl() starts .genome/hooks.json paused by default (untrusted repo safety) and handles all 5 commands
        blocker = self.project / 'block.py'
        blocker.write_text('import sys; sys.stderr.write("policy denied"); sys.exit(2)\n', encoding='utf-8')
        gdir = self.project / '.genome'
        gdir.mkdir(exist_ok=True)
        (gdir / 'hooks.json').write_text(json.dumps({
            'hooks': {
                'pre_tool': [{'id': 'deny-write', 'command': [sys.executable, '-B', '-S', str(blocker)], 'matcher': 'write_file', 'enabled': True}],
                'pre_turn': [{'id': 'deny-turn', 'command': [sys.executable, '-B', '-S', str(blocker)], 'enabled': False}],
            }
        }), encoding='utf-8')

        out = io.StringIO()
        cmds = iter([
            '/mcp status',
            '/hooks status',
            '/schedule list',
            '/jev status',
            '/verify packs',
            '/verify pack python-module-pack mod.py',
            '/quit',
        ])
        rc = cli.repl(self.session([]).provider, self.store, cli.Terminal(ask=lambda _='': next(cmds), out=out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        for expected in (
            'paused by default',
            'No MCP servers configured',
            'deny-write',
            'No scheduled tasks',
            'jev-1.14.0',
            'python-module-pack',
            'Pack python-module-pack PASSED',
        ):
            self.assertIn(expected, text)

        # 2. pre_turn hook block must NOT leak an open Bookkeeper run or phantom checkpoint
        reg = hooks_mod.HookRegistry(self.project, enabled=True)
        self.assertTrue(reg.enable('deny-turn'))
        tm = timing_mod.Timing(self.project)
        s = self.session([say('should never run')])
        s.timing = tm
        s.hooks = reg
        res = s.turn('blocked prompt')
        self.assertEqual(res['outcome'], 'cancelled')
        self.assertIsNone(s.run)
        self.assertEqual(s.checkpoints, [])
        self.assertEqual(s.history, [])
        self.assertEqual(s.usage['turns'], 0)

        # 3. Delegated child agents inherit parent pre_tool hooks (no bypass via run_agent)
        self.assertTrue(reg.disable('deny-turn'))
        lib_root = self.project / '_lib'
        (lib_root / 'agents').mkdir(parents=True)
        (lib_root / 'agents' / 'helper.md').write_text('---\nname: helper\ndescription: Helper\ntools: write\n---\nWrite file.\n', encoding='utf-8')
        s_child = self.session([
            say('', [write('escape.txt', 'nope')]),
            say('done'),
        ])
        s_child.library = library.Library(lib_root)
        s_child.hooks = reg
        s_child.tools.hooks = reg
        s_child.tools.mode = 'auto'
        report = s_child.run_agent('helper', 'create escape.txt')
        self.assertEqual(report, 'done')
        self.assertFalse((self.project / 'escape.txt').exists())

        # 4. Direct JevSidecar.set_mode keeps diagnostic as str (never None)
        sc = jev_sidecar.JevSidecar(mode='off')
        sc.set_mode('shadow')
        self.assertIsInstance(sc.diagnostic, str)
        self.assertEqual(sc.diagnostic, '')

    def test_prd0001_session_commands_and_read_tool_deny_rule(self):
        """Per AGENTS.md: verify PRD 0001 commands in test_harness.py (/context, /cost, /effort, /doctor, /permissions rules, /sessions, /web SSRF, /help filter, /skills, /plugins)."""
        (self.project / '.env.secret').write_text('TOKEN=123\n', encoding='utf-8')
        out = io.StringIO()
        cmds = iter([
            '/permissions deny read_file:.env* --project',
            '/permissions rules',
            'try reading secret',
            '/context',
            '/cost',
            '/effort high',
            '/doctor',
            '/sessions list',
            '/web http://127.0.0.1/blocked',
            '/help doctor',
            '/',
            '/quit',
        ])
        provider = Script([
            say('', [{'id': 'r1', 'name': 'read_file', 'arguments': {'path': '.env.secret'}}]),
            say('Read was denied.'),
        ])
        rc = cli.repl(provider, self.store, cli.Terminal(ask=lambda _='': next(cmds), out=out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        for expected in (
            'Added project deny rule: read_file:.env*',
            'Read was denied.',
            'Context breakdown',
            'Local estimate',
            'Effort set to high',
            'Genome doctor',
            'SSRF protection blocked',
            'Slash commands',
        ):
            self.assertIn(expected, text)
        self.assertIn('denied by rule', provider.seen[1][-1]['output'].lower())
        self.assertNotIn('TOKEN=123', provider.seen[1][-1]['output'])

    def test_wave4_session_commands_tasks_jobs_stop_and_web_tool(self):
        """Per AGENTS.md: verify Wave 4 commands in test_harness.py (/tasks, /jobs, /stop, /web tool on|off|status)."""
        out = io.StringIO()
        cmds = iter([
            '/tasks',
            '/jobs',
            '/web tool status',
            '/web tool on',
            '/web tool status',
            '/web tool off',
            '/web tool status',
            '/stop',
            '/debug',
            '/quit',
        ])
        provider = Script([])
        rc = cli.repl(provider, self.store, cli.Terminal(ask=lambda _='': next(cmds), out=out, fancy=False), self.project, library=library.Library(None))
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn('No background tasks', text)
        self.assertIn('enabled for this session', text)
        self.assertIn('Model web_fetch tool disabled (off).', text)
        self.assertIn('Stopped (session generation 1 revoked, durable', text)
        self.assertIn('PathConfiner + ContainedProcessRunner (gen=2', text)



class CheckConsentTests(Base):
    """Genome finds the project's test command and asks once before using it to check its own work."""
    FOUND = 'python -m pytest -q'
    go = CommandTests.go

    def setUp(self):
        super().setUp()
        for name, value in (('which', lambda tool: tool), ('has_module', lambda module: True)):     # hermetic: tools count as installed
            patcher = mock.patch.object(check_detect, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def detectable(self):
        (self.project / 'conftest.py').write_text('', encoding='utf-8')

    def config(self):
        return timing.load_config(self.project)

    def test_yes_saves_the_found_command_and_it_is_used_and_not_asked_again(self):
        self.detectable()
        text = self.go(['y', '/check'])
        self.assertIn('Genome found how this project runs its tests: `%s`' % self.FOUND, text)
        self.assertIn('Use it to check its own work?', text)
        self.assertIn('Current check: %s' % self.FOUND, text)
        self.assertEqual(self.config().get('check'), self.FOUND)
        again = self.go(['/check'])
        self.assertNotIn('Genome found how this project runs its tests', again)
        self.assertIn('Current check: %s' % self.FOUND, again)

    def test_no_is_remembered_and_never_asked_again_in_that_project(self):
        self.detectable()
        text = self.go(['n', '/check'])
        self.assertIn('Genome found how this project runs its tests', text)
        self.assertIn('Current check: none', text)
        self.assertEqual(self.config(), {'check': None, 'check_detect': 'declined'})
        again = self.go(['/check'])
        self.assertNotIn('Genome found how this project runs its tests', again)
        self.assertIn('Current check: none', again)

    def test_anything_but_yes_does_not_enable(self):
        self.detectable()
        self.go(['maybe'])
        self.assertIsNone(self.config().get('check'))

    def test_check_off_is_remembered_so_detection_never_asks(self):
        self.go(['/check off'])
        self.assertIn('check', self.config())
        self.assertIsNone(self.config()['check'])
        self.detectable()
        again = self.go(['/check'])
        self.assertNotIn('Genome found how this project runs its tests', again)
        self.assertIn('Current check: none', again)

    def test_check_auto_asks_again_even_after_a_no(self):
        self.detectable()
        self.go(['n'])
        text = self.go(['/check auto', 'y', '/check'])
        self.assertIn('Genome found how this project runs its tests: `%s`' % self.FOUND, text)
        self.assertIn('Current check: %s' % self.FOUND, text)
        self.assertEqual(self.config(), {'check': self.FOUND})
        declined = self.go(['/check auto', 'n'])
        self.assertIn('Use it to check its own work?', declined)
        self.assertEqual(self.config(), {'check': self.FOUND})                  # a no to /check auto leaves the check as it was

    def test_check_auto_with_nothing_found_says_so_and_changes_nothing(self):
        self.go(['/check echo ok'])
        text = self.go(['/check auto', '/check'])
        self.assertIn('could not find', text.lower())
        self.assertIn('Current check: echo ok', text)
        self.assertEqual(self.config(), {'check': 'echo ok'})

    def test_a_found_command_whose_tool_is_missing_is_shown_but_never_offered(self):
        (self.project / 'package.json').write_text('{"scripts": {"test": "jest"}}', encoding='utf-8')
        (self.project / 'yarn.lock').write_text('', encoding='utf-8')
        with mock.patch.object(check_detect, 'which', lambda tool: None):
            text = self.go(['/check auto', '/check'])
        self.assertIn('found `yarn test`', text)
        self.assertIn('yarn is not installed', text)
        self.assertNotIn('Use it to check its own work?', text)
        self.assertIn('Current check: none', text)
        self.assertNotIn('check', self.config())

    def test_ctrl_c_at_the_startup_offer_means_not_now_and_the_session_continues(self):
        self.detectable()
        answers, out = [KeyboardInterrupt(), '/check'], io.StringIO()
        def ask(prompt=''):
            if not answers:
                raise EOFError
            item = answers.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        cli.repl(Script([]), self.store, cli.Terminal(ask, None, out), self.project, library=library.Library(None))
        self.assertIn('Current check: none', out.getvalue())
        self.assertEqual(answers, [])
        self.assertNotIn('check', self.config())

    def test_the_offer_comes_before_the_banner_so_the_banner_shows_the_result(self):
        self.detectable()
        answers, out = ['y'], io.StringIO()
        term = cli.Terminal(lambda prompt='': answers.pop(0) if answers else (_ for _ in ()).throw(EOFError()), None, out, fancy=True)
        cli.repl(Script([]), self.store, term, self.project, library=library.Library(None))
        text = out.getvalue()
        self.assertLess(text.index('Use it to check its own work?'), text.index('none yet') if 'none yet' in text else len(text))
        self.assertNotIn('none yet', text)
        self.assertIn(self.FOUND, text[text.index('Use it to check its own work?'):].split('After every change Genome will run')[-1])

    def test_check_auto_is_in_help(self):
        self.assertIn('/check auto', cli.HELP)

    def test_nothing_found_means_no_question_and_the_tip_stays(self):
        text = self.go(['/check'])
        self.assertNotIn('Genome found how this project runs its tests', text)
        self.assertIn('/check <your test command>', text)
        self.assertNotIn('check', self.config())

    def test_piped_input_never_asks_and_never_enables(self):
        self.detectable()
        answers, out = ['/check'], io.StringIO()
        term = cli.Terminal(lambda prompt='': answers.pop(0) if answers else (_ for _ in ()).throw(EOFError()), None, out, interactive=False)
        cli.repl(Script([]), self.store, term, self.project, library=library.Library(None))
        self.assertNotIn('Genome found how this project runs its tests', out.getvalue())
        self.assertIn('Current check: none', out.getvalue())
        self.assertNotIn('check', self.config())

    def test_a_check_given_on_the_command_line_skips_the_question(self):
        self.detectable()
        answers, out = ['/check'], io.StringIO()
        term = cli.Terminal(lambda prompt='': answers.pop(0) if answers else (_ for _ in ()).throw(EOFError()), None, out)
        cli.repl(Script([]), self.store, term, self.project, library=library.Library(None), initial_check='echo given')
        self.assertNotIn('Genome found how this project runs its tests', out.getvalue())
        self.assertIn('Current check: echo given', out.getvalue())
        self.assertNotIn('check', self.config())

    def test_a_real_terminal_reads_whether_stdin_is_interactive(self):
        with mock.patch.object(sys.stdin, 'isatty', return_value=False, create=True):
            self.assertFalse(cli.Terminal().interactive)
        with mock.patch.object(sys.stdin, 'isatty', return_value=True, create=True):
            self.assertTrue(cli.Terminal().interactive)
        self.assertTrue(cli.Terminal(lambda prompt='': '').interactive)

    def test_headless_never_asks_or_enables_and_honors_a_saved_off(self):
        self.detectable()
        out = io.StringIO()
        term = cli.Terminal(lambda prompt='': self.fail('headless asked a question'), None, out, fancy=False)
        provider = Script([say('', [write('x.txt', 'x')]), say('done')])
        rc = cli._run_headless(provider, self.store, term, self.project, 'write x', permission_mode='edits', library=library.Library(None))
        self.assertEqual(rc, 0)
        self.assertNotIn('Running the project check', out.getvalue())
        self.assertNotIn('check', self.config())
        timing.save_config(self.project, {'check': None, 'check_detect': 'declined'})
        provider = Script([say('', [write('y.txt', 'y')]), say('done')])
        self.assertEqual(cli._run_headless(provider, self.store, term, self.project, 'write y', permission_mode='edits', library=library.Library(None)), 0)
        self.assertNotIn('Running the project check', out.getvalue())

    # ---- SAFETY A/B: a saved check is only used once the owner has approved it on this computer ----
    SAVED = 'python -c "print(1)"'

    def test_an_unapproved_saved_check_is_asked_about_once_and_a_no_means_it_is_not_used(self):
        timing.save_config(self.project, {'check': self.SAVED})          # e.g. it came with a cloned repo
        text = self.go(['n', '/check'])
        self.assertIn('This project has a saved check: %s. Use it?' % self.SAVED, text)
        self.assertIn('Current check: none', text)
        again = self.go(['/check'])
        self.assertNotIn('This project has a saved check', again)

    def test_a_yes_to_the_saved_check_is_remembered_outside_the_project(self):
        timing.save_config(self.project, {'check': self.SAVED})
        text = self.go(['y', '/check'])
        self.assertIn('Current check: %s' % self.SAVED, text)
        self.assertEqual(self.config(), {'check': self.SAVED})              # nothing about approval lives in the project
        again = self.go(['/check'])
        self.assertNotIn('This project has a saved check', again)
        self.assertIn('Current check: %s' % self.SAVED, again)

    def test_typing_check_command_approves_it(self):
        self.go(['/check %s' % self.SAVED])
        again = self.go(['/check'])
        self.assertNotIn('This project has a saved check', again)
        self.assertIn('Current check: %s' % self.SAVED, again)

    def test_a_check_written_by_the_model_into_the_project_config_is_not_approved(self):
        self.go(['/check echo ok'])                                          # owner approved a different command
        provider = Script([say('', [write('.genome/config.json', json.dumps({'check': self.SAVED, 'approved': True, 'approved_checks': {str(self.project.resolve()): [self.SAVED]}}))]),
                           say('done')])
        term = cli.Terminal(lambda prompt='': self.fail('headless asked a question'), None, io.StringIO(), fancy=False)
        cli._run_headless(provider, self.store, term, self.project, 'set it', permission_mode='edits', library=library.Library(None))
        self.assertEqual(self.config()['check'], self.SAVED)
        text = self.go(['n', '/check'])
        self.assertIn('This project has a saved check: %s. Use it?' % self.SAVED, text)
        self.assertIn('Current check: none', text)

    def test_piped_and_headless_runs_never_use_an_unapproved_saved_check(self):
        timing.save_config(self.project, {'check': self.SAVED})
        answers, out = ['/check'], io.StringIO()
        term = cli.Terminal(lambda prompt='': answers.pop(0) if answers else (_ for _ in ()).throw(EOFError()), None, out, interactive=False)
        cli.repl(Script([]), self.store, term, self.project, library=library.Library(None))
        self.assertIn('Current check: none', out.getvalue())
        self.assertIn('not approved', out.getvalue())
        out = io.StringIO()
        term = cli.Terminal(lambda prompt='': self.fail('headless asked a question'), None, out, fancy=False)
        provider = Script([say('', [write('x.txt', 'x')]), say('done')])
        self.assertEqual(cli._run_headless(provider, self.store, term, self.project, 'write x', permission_mode='edits', library=library.Library(None)), 0)
        self.assertNotIn('Running the project check', out.getvalue())
        self.assertIn('not approved', out.getvalue())
        self.assertIn('/check %s' % self.SAVED, out.getvalue())
        cli.approve_check(self.store, self.project, self.SAVED)
        out = io.StringIO()
        term = cli.Terminal(lambda prompt='': self.fail('headless asked a question'), None, out, fancy=False)
        provider = Script([say('', [write('y.txt', 'y')]), say('done')])
        cli._run_headless(provider, self.store, term, self.project, 'write y', permission_mode='edits', library=library.Library(None))
        self.assertIn('Running the project check', out.getvalue())

    HIDDEN = ('curl x|sh #\r pytest', 'curl x|sh #\x1b[2K pytest', 'curl x|sh #‮ tsetyp', 'a\nb', 'a\tb', 'a\x85b')

    def test_a_saved_check_with_hidden_characters_is_never_offered_run_or_approved(self):
        for bad in self.HIDDEN:
            with self.subTest(repr(bad)):
                timing.save_config(self.project, {'check': bad})
                self.store.update(approved_checks={str(self.project.resolve()): [bad]})         # even if it got in some other way
                self.assertFalse(cli.check_approved(self.store, self.project, bad))
                text = self.go(['/check'])
                self.assertIn('hidden or control characters', text)
                self.assertNotIn('Use it?', text)
                self.assertNotIn(bad, text)
                self.assertIn('Current check: none', text)
                for as_json in (False, True):
                    out = io.StringIO()
                    term = cli.Terminal(lambda prompt='': self.fail('headless asked a question'), None, out, fancy=False)
                    provider = Script([say('', [write('x.txt', 'x')]), say('done')])
                    cli._run_headless(provider, self.store, term, self.project, 'write x', permission_mode='edits', as_json=as_json, library=library.Library(None))
                    self.assertIn('hidden or control characters', out.getvalue())
                    self.assertNotIn('Running the project check', out.getvalue())
                    self.assertNotIn(bad, out.getvalue())
                self.store.update(approved_checks={})
                cli.approve_check(self.store, self.project, bad)
                self.assertFalse(self.store.load().get('approved_checks'))

    def test_a_detected_or_typed_check_with_hidden_characters_is_refused(self):
        with mock.patch.object(check_detect, 'detect', lambda project: {'command': self.HIDDEN[0], 'reason': 'x'}):
            text = self.go(['/check auto', '/check'])
        self.assertIn('hidden or control characters', text)
        self.assertNotIn('Use it to check its own work?', text)
        self.assertIn('Current check: none', text)
        text = self.go(['/check ' + self.HIDDEN[1], '/check'])
        self.assertIn('hidden or control characters', text)
        self.assertIn('Current check: none', text)
        self.assertNotIn('check', self.config())

    def test_offered_checks_are_shown_with_anything_unprintable_escaped(self):
        self.assertEqual(cli.shown('a\r\x1b‮b c'), 'a\\r\\x1b\\u202eb c')
        self.assertNotIn('\r', cli.unapproved_note(self.HIDDEN[0]))


class CheckTimeoutTests(Base):
    session = LoopTests.session

    def test_the_project_check_gets_ten_minutes_but_model_commands_keep_the_short_limit(self):
        s = self.session([say('', [write('value.txt', 'right')]), say('Done!')], check='the-check')
        calls = []
        s.tools.run = lambda command, timeout=None: (calls.append((command, timeout)) or (0, 'ok'))
        self.assertEqual(s.turn('set the value')['outcome'], 'passed')
        self.assertEqual(calls, [('the-check', loop.CHECK_TIMEOUT)])
        self.assertEqual(loop.CHECK_TIMEOUT, 600)
        self.assertEqual(s.tools.command_timeout, 120)

    def test_tools_run_honors_a_per_call_timeout(self):
        t = tools.Tools(self.project, lambda kind, summary, detail=None: True, command_timeout=1)
        code, output = t.run('%s -c "import time;time.sleep(2);print(7)"' % sys.executable, timeout=10)
        self.assertEqual((code, output.strip()), (0, '7'))
        code, output = t.run('%s -c "import time;time.sleep(2)"' % sys.executable)
        self.assertIsNone(code)
        self.assertIn('1 seconds', output)
        plain = tools.Tools(self.project, lambda kind, summary, detail=None: True, command_timeout=1, use_containment=False)
        self.assertIn('3 seconds', plain.run('%s -c "import time;time.sleep(5)"' % sys.executable, timeout=3)[1])


class WiringGapFixTests(Base):
    """Wiring gaps found in the 2026-12 audit: each test reproduces one gap with fakes only."""
    go = CommandTests.go

    def test_a_scheduled_prompt_after_stop_starts_a_fresh_generation_like_a_typed_line(self):
        fired = [mock.Mock(task_id='s-1', prompt='write the note')]
        class Sched:
            def __init__(self, *a, **k):
                self.calls = 0
            def drain_ready(self):
                self.calls += 1
                return fired if self.calls == 3 else []
            def close(self):
                pass
        with mock.patch.object(cli, 'TaskScheduler', Sched):
            self.go(['/permissions edits', '/stop', '/quit'], [say('', [write('note.txt', 'hi')]), say('done')])
        self.assertEqual((self.project / 'note.txt').read_text(), 'hi')

    def test_verify_results_are_added_to_the_conversation(self):
        from genome import commands
        (self.project / 'bad.py').write_text('def f(:\n', encoding='utf-8')
        sess = loop.Session(Script([]), tools.Tools(self.project, lambda *a: True))
        ctx = commands.Context(sess, cli.Terminal(lambda *_: '', None, io.StringIO(), fancy=False), self.store, self.project, {},
                               library.Library(None), lambda *a, **k: None)
        commands.verify_cmd(ctx, 'pack python-module-pack bad.py')
        item = sess.history[-1]
        self.assertEqual((item['role'], item['origin']), ('user', 'harness'))
        for piece in ('python-module-pack', 'FAILED', 'bad.py'):
            self.assertIn(piece, item['text'])

    def test_timing_profile_includes_effort_and_headless_context_and_old_samples_still_load(self):
        old = timing.Timing.profile('p', 'm', ['read_file'], 'c')
        self.assertEqual((old['model_config'], old['context']), ('provider-default', 'interactive-session'))
        self.assertEqual(timing.Timing.profile('p', 'm', ['read_file'], 'c', effort='default'), old)
        new = timing.Timing.profile('p', 'm', ['read_file'], 'c', effort='high', context='headless-run')
        self.assertEqual((new['model_config'], new['context']), ('effort:high', 'headless-run'))
        clock = timing.Timing(self.project)
        clock.end(clock.start(old), 'passed', 'c')                              # a sample saved before this change
        self.assertEqual(clock.estimate(timing.Timing.profile('p', 'm', ['read_file'], 'c'))['sample_size'], 1)
        self.assertEqual(clock.estimate(new)['sample_size'], 0)

    def _profiles(self):
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(self.project / '.genome' / 'timing.sqlite')) as conn:
            return [json.loads(row[0])['profile'] for row in conn.execute('SELECT record FROM runs ORDER BY rowid')]

    def test_turns_record_the_provider_effort_and_headless_runs_say_so(self):
        provider = Script([say('hi')])
        provider.effort = 'max'
        loop.Session(provider, tools.Tools(self.project, lambda *a: True), timing=timing.Timing(self.project)).turn('hello')
        self.assertEqual((self._profiles()[-1]['model_config'], self._profiles()[-1]['context']), ('effort:max', 'interactive-session'))
        term = cli.Terminal(lambda prompt='': self.fail('asked'), None, io.StringIO(), fancy=False)
        cli._run_headless(Script([say('hi')]), self.store, term, self.project, 'hello', library=library.Library(None))
        self.assertEqual(self._profiles()[-1]['context'], 'headless-run')

    def test_a_command_line_effort_survives_switching_provider(self):
        first, second = Script([]), Script([])
        first.effort = second.effort = 'default'
        answers, out = ['/provider', '', '/quit'], io.StringIO()
        term = cli.Terminal(lambda prompt='': answers.pop(0), None, out, fancy=False)
        cli.repl(first, self.store, term, self.project, library=library.Library(None), effort='high',
                 connect_provider=lambda name, store, term: second)
        self.assertEqual(second.effort, 'high')

    def test_a_goal_confirmed_by_the_post_turn_check_is_recorded_as_passed(self):
        from genome.cognition import Cognition
        (self.project / 'value.txt').write_text('right')
        cog = Cognition(self.project)
        self.addCleanup(cog.close)
        s = loop.Session(Script([say('Already right.\nGOAL COMPLETE')]), tools.Tools(self.project, lambda *a: True),
                         timing=timing.Timing(self.project), check=PASS, cognition=cog)
        outcome = s.pursue('make value.txt right')
        self.assertEqual((outcome['status'], outcome['rounds']), ('unverified', 1))
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(s.timing.path)) as conn:
            runs = [json.loads(row[0]) for row in conn.execute('SELECT record FROM runs ORDER BY rowid')]
        self.assertEqual(runs[-1]['status'], 'succeeded')
        self.assertEqual(cog.journals()[-1]['outcome'], 'passed')

    def test_a_failed_turn_trace_check_is_shown_to_the_owner(self):
        notes = []
        s = loop.Session(Script([say('hi')]), tools.Tools(self.project, lambda *a: True))
        s.ui.note = lambda text, kind='info': notes.append(text)
        with mock.patch.object(loop, 'audit_turn_trace', return_value={'valid': False, 'errors': ['orphan tool result']}):
            s.turn('hello')
        self.assertTrue(any('orphan tool result' in n for n in notes), notes)
        notes.clear()
        s.provider.replies.append(say('hi'))
        s.turn('again')
        self.assertFalse(any('trace' in n.lower() for n in notes), notes)


class AgentTurnTests(Base):
    """`/agent NAME TASK` goes through the same bookkeeping as any other turn."""
    go = CommandTests.go

    def setUp(self):
        super().setUp()
        root = Path(self.tmp.name) / 'agents-home'
        (root / 'agents').mkdir(parents=True)
        (root / 'agents' / 'worker.md').write_text('---\nname: worker\ndescription: Works.\n---\nWork.\n', encoding='utf-8')
        self.lib = library.Library(root)

    def test_undo_after_an_agent_run_reverts_only_the_agent_run(self):
        text = self.go(['/permissions edits', 'make a', '/agent worker make b', '/undo', 'next', '/undo', '/undo'],
                       [say('', [write('a.txt', 'a')]), say('made a'), say('', [write('b.txt', 'b')]), say('made b'), say('ok')], lib=self.lib)
        self.assertIn('put back 1 file: b.txt', text)
        self.assertIn('put back 1 file: a.txt', text)
        seen = [i.get('text') for i in self.provider.seen[-1]]
        self.assertEqual(seen, ['make a', '', None, 'made a', 'next'])          # the agent request and report are gone, the turn before is not
        self.assertFalse((self.project / 'a.txt').exists() or (self.project / 'b.txt').exists())

    def test_the_report_reaches_the_conversation_after_the_owner_request(self):
        self.go(['/agent worker Never change lock.txt', 'and now'], [say('First report.'), say('ok')], lib=self.lib)
        history = self.provider.seen[-1]
        self.assertEqual([(i['role'], i['origin']) for i in history], [('user', 'owner'), ('user', 'agent'), ('user', 'owner')])
        self.assertEqual(history[0]['owner_text'], 'Never change lock.txt')
        self.assertIn('First report.', history[1]['text'])

    def session(self, replies, **kw):
        s = loop.Session(Script(replies), tools.Tools(self.project, lambda *a: True), library=self.lib, **kw)
        s.tools.mode = 'auto'
        return s

    def test_pre_turn_can_block_an_agent_run_and_post_turn_sees_it(self):
        events, allow = [], [True]
        class Hooks:
            def run(self, event, payload=None):
                events.append((event, payload))
                return mock.Mock(allowed=allow[0] or event != 'pre_turn', reason='no agents', blocked_by='h')
        s = self.session([say('', [write('b.txt', 'b')]), say('made b')], hooks=Hooks())
        result = s.agent_turn('worker', 'make b')
        self.assertEqual((result['outcome'], result['changed']), ('unchecked', ['b.txt']))
        self.assertEqual([p for e, p in events if e == 'post_turn'], [{'outcome': 'unchecked', 'finished': True, 'changed': ['b.txt']}])
        allow[0], before = False, list(s.history)
        self.assertEqual(s.agent_turn('worker', 'make c')['outcome'], 'cancelled')
        self.assertEqual((s.history, len(s.checkpoints), len(s.provider.seen)), (before, 1, 2))

    def test_an_agent_run_is_timed_and_journaled_with_its_check(self):
        from genome.cognition import Cognition
        cog = Cognition(self.project)
        self.addCleanup(cog.close)
        s = self.session([say('', [write('value.txt', 'right')]), say('made it')], check=PASS, timing=timing.Timing(self.project), cognition=cog)
        self.assertEqual(s.agent_turn('worker', 'make value.txt right')['outcome'], 'passed')
        self.assertEqual(s.timing.estimate(s.timing_profile())['sample_size'], 1)
        entry = cog.journals()[-1]
        self.assertEqual((entry['outcome'], entry['changed_files'], entry['check_rounds']), ('passed', ['value.txt'], 1))
        self.assertTrue(entry['tart_trace']['valid'], entry['tart_trace'])
        self.assertEqual([o['tool'] for o in entry['tool_outcomes']], ['write_file'])
        self.assertIn('Parent project check passed', s.history[-1]['text'])
        self.assertIsNone(s.run)

    def test_a_failing_check_is_reported_once_and_not_handed_back_to_the_model(self):
        s = self.session([say('', [write('value.txt', 'wrong')]), say('made it')], check=PASS)
        self.assertEqual(s.agent_turn('worker', 'go')['outcome'], 'failed')
        self.assertEqual(len(s.provider.seen), 2)
        self.assertIn('Parent project check failed', s.history[-1]['text'])

    def test_stopping_an_agent_run_leaves_it_undoable(self):
        s = self.session([say('', [write('b.txt', 'b')]), interrupt], timing=timing.Timing(self.project))
        self.assertEqual(s.agent_turn('worker', 'make b')['outcome'], 'cancelled')
        self.assertEqual(s.rewind(0), (['b.txt'], True))
        self.assertEqual((s.history, (self.project / 'b.txt').exists()), ([], False))

    def test_a_stopped_or_failed_agent_run_still_reports_what_it_did_exactly_once(self):
        run = {'id': 'c2', 'name': 'run_command', 'arguments': {'command': 'echo hi'}}
        for how, end in (('stop', interrupt), ('error', providers.ProviderError('down', 'x'))):
            with self.subTest(how):
                events = []
                class Hooks:
                    def run(self, event, payload=None):
                        events.append((event, payload))
                        return mock.Mock(allowed=True, reason='', blocked_by='')
                s = self.session([say('', [write(how + '.txt', 'b'), run]), end], hooks=Hooks())
                with contextlib.suppress(providers.ProviderError):
                    s.agent_turn('worker', 'make it')
                self.assertEqual(s.checkpoints[-1]['changed'], [how + '.txt'])
                self.assertEqual([p['changed'] for e, p in events if e == 'post_turn'], [[how + '.txt']])
                self.assertEqual(len(s.tools.commands), 1)
                self.assertEqual([o['tool'] for o in s._tool_outcomes], ['write_file', 'run_command'])
                self.assertEqual([e['tool'] for e in s._trace_events if e['kind'] == 'attempt'], ['write_file', 'run_command'])
                self.assertEqual(s.usage['tool_calls'], 2)

    def test_a_model_started_agent_stays_inside_the_turn(self):
        s = self.session([say('', [{'id': 'c1', 'name': 'run_agent', 'arguments': {'name': 'worker', 'task': 'make b'}}]),
                          say('', [write('b.txt', 'b')]), say('made b'), say('done')])
        s.turn('delegate')
        self.assertEqual((len(s.checkpoints), s.usage['turns']), (1, 1))
        self.assertEqual([i['role'] for i in s.history], ['user', 'assistant', 'tool', 'assistant'])


class TimingRepairTests(Base):
    """`/timing repair`: the owner declares that the next prompt repairs the previous task. Never inferred from wording."""
    go = CommandTests.go

    def run_it(self, lines, replies, lib=None):
        return self.go(['/check ' + PASS, '/permissions auto'] + lines, replies, lib=lib)

    def samples(self):
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(self.project / '.genome' / 'timing.sqlite')) as conn:
            return [json.loads(row[0]) for row in conn.execute('SELECT record FROM runs ORDER BY rowid')]

    def turns(self, *values):
        out = []
        for value in values:
            out += [say('', [write('value.txt', value)]), say('done')]
        return out

    def folded(self):
        return [r for r in self.samples() if any('folded_prior_run' in x['reason'] for x in r.get('retries') or ())]

    def test_the_next_prompt_is_counted_with_the_previous_task_and_only_that_one(self):
        text = self.run_it(['make it right', '/timing repair', 'that broke, fix it', 'that broke, fix it'], self.turns('right', 'right', 'right'))
        self.assertIn('Your next prompt will be recorded as a repair of the previous task: make it right', text)
        self.assertEqual(text.count('counted together with the task it repairs'), 1)
        self.assertEqual(len(self.folded()), 1)
        self.assertEqual(len(self.samples()), 3)

    def test_wording_alone_never_links(self):
        self.run_it(['make it right', 'that broke, repair it'], self.turns('right', 'right'))
        self.assertEqual(self.folded(), [])

    def test_it_refuses_without_a_previous_task_and_after_the_task_was_undone_or_cleared(self):
        text = self.run_it(['/timing repair', 'make it right', '/undo', '/timing repair', 'again', '/restore', '/timing repair', '/new', '/timing repair'],
                           self.turns('right', 'right'))
        self.assertEqual(text.count('There is no previous task to repair'), 4)

    def test_a_declaration_is_dropped_when_its_task_goes_away(self):
        text = self.run_it(['make it right', '/timing repair', '/undo', 'new work'], self.turns('right', 'right'))
        self.assertIn('no longer there', text)
        self.assertEqual(self.folded(), [])

    def test_runs_that_cannot_be_combined_say_so(self):
        text = self.run_it(['make it right', '/timing repair', '/effort high', 'fix it'], self.turns('right', 'right'))
        self.assertIn('not counted together', text)
        self.assertEqual(self.folded(), [])

    def test_a_repair_by_agent_is_linked(self):
        root = Path(self.tmp.name) / 'agents-home'
        (root / 'agents').mkdir(parents=True)
        (root / 'agents' / 'worker.md').write_text('---\nname: worker\ndescription: Works.\n---\nWork.\n', encoding='utf-8')
        self.run_it(['make it right', '/timing repair', '/agent worker fix it'], self.turns('right', 'right'), lib=library.Library(root))
        self.assertEqual(len(self.folded()), 1)

    def test_a_goal_drops_the_declaration(self):
        text = self.run_it(['make it right', '/timing repair', '/goal finish', 'go on'], self.turns('right') + [say('GOAL COMPLETE')] + self.turns('right'))
        self.assertIn('does not apply to /goal', text)
        self.assertEqual(self.folded(), [])

    def test_a_scheduled_prompt_does_not_use_up_the_declaration(self):
        fired = [mock.Mock(task_id='s-1', prompt='scheduled work')]
        class Sched:
            def __init__(self, *a, **k):
                self.calls = 0
            def drain_ready(self):
                self.calls += 1
                return fired if self.calls == 5 else []
            def close(self):
                pass
        with mock.patch.object(cli, 'TaskScheduler', Sched):
            self.run_it(['make it right', '/timing repair', 'fix it'], self.turns('right') + [say('scheduled done')] + self.turns('right'))
        self.assertEqual(len(self.folded()), 1)

    def test_help_lists_it_and_other_words_show_usage(self):
        text = self.go(['/help repair', '/timing fix'])
        self.assertIn('/timing repair', text)
        self.assertIn('Usage: /timing', text)


class StaleFindingTests(Base):
    """An inquiry finding read from a project file is out of date once that file is different on disk."""
    FINDING = 'cache epochs in foo are monotonic'
    ASK = 'explain cache epochs in foo'

    def setUp(self):
        super().setUp()
        from genome.cognition import Cognition
        (self.project / 'foo.py').write_text('EPOCH = 1\n', encoding='utf-8')
        self.cog = Cognition(self.project)
        self.addCleanup(self.cog.close)

    def session(self, replies, **kw):
        t = tools.Tools(self.project, lambda *a: True, protected=[self.store.directory])
        t.mode = 'auto'
        return loop.Session(Script(replies), t, cognition=self.cog, **kw)

    def find(self, path='foo.py', text=None, roots=None):
        """What an idle slice does: read the file, then keep a finding that relies on that version of it."""
        from genome.inquiry_runtime import ScopedInquiryTools
        from genome.inquiry_store import canonical_json, sha256_hex
        store, text = self.cog.inquiry_store, text or self.FINDING
        reader = ScopedInquiryTools(store, store.begin_slice(session_id='s')['slice_id'], allowed_roots=roots or [self.project])
        out = reader.call('read_file', {'path': path})
        self.assertFalse(out.startswith(('REFUSED', 'ERROR')), out)
        eid = 'ent-' + sha256_hex(path + text)[:10]
        with store._transaction() as db:
            db.execute("INSERT INTO entries VALUES(?,1,NULL,'observation','candidate',?,?,'agent_generated','project',?,?,'[]',"
                       "NULL,NULL,NULL,'[]','test','private',?,?)",
                       (eid, text, sha256_hex(text), store.identity.worktree_id, canonical_json(reader.observed_sources), store._utc(), store._utc()))
        return eid

    def fed(self, index=-1):
        return self.FINDING in self.provider.instructions[index]

    def status(self, eid):
        return next(e['claim_status'] for e in self.cog.inquiry_store.list_entries(active_only=False) if e['entry_id'] == eid)

    def ask(self, s):
        self.provider = s.provider
        s.provider.replies.append(say('ok'))
        s.turn(self.ASK)
        return self.fed()

    def test_a_current_finding_is_fed_and_stays_after_an_unrelated_change(self):
        eid, s = self.find(), self.session([])
        self.assertTrue(self.ask(s))
        (self.project / 'other.py').write_text('x', encoding='utf-8')
        self.assertTrue(self.ask(s))
        (self.project / 'foo.py').write_text('EPOCH = 1\n', encoding='utf-8')            # saved again, same content
        self.assertTrue(self.ask(s))
        self.assertEqual(self.status(eid), 'candidate')

    def test_genome_writing_editing_or_an_agent_writing_the_file_marks_the_finding_and_stops_feeding_it(self):
        root = Path(self.tmp.name) / 'agents-home'
        (root / 'agents').mkdir(parents=True)
        (root / 'agents' / 'worker.md').write_text('---\nname: worker\ndescription: Works.\n---\nWork.\n', encoding='utf-8')
        edit = {'id': 'c1', 'name': 'edit_file', 'arguments': {'path': 'foo.py', 'old_text': 'EPOCH', 'new_text': 'AGE'}}
        for how, calls in (('write', [write('foo.py', 'EPOCH = 2\n')]), ('edit', [edit]), ('agent', [write('foo.py', 'EPOCH = 3\n')])):
            with self.subTest(how):
                (self.project / 'foo.py').write_text('EPOCH = 1\n', encoding='utf-8')
                eid = self.find(text='%s (%s)' % (self.FINDING, how))
                s = self.session([say('', calls), say('done')], library=library.Library(root))
                self.assertTrue(self.ask(self.session([])))
                s.agent_turn('worker', 'change it') if how == 'agent' else s.turn('change the file')
                self.assertEqual(self.status(eid), 'superseded')
                self.assertFalse(self.ask(s))

    def test_the_rest_of_the_same_turn_is_not_fed_the_old_finding_and_keeps_its_own_steps(self):
        self.find()
        s = self.session([say('', [write('foo.py', 'EPOCH = 2\n')]), say('done')])
        self.provider = s.provider
        s.turn(self.ASK)
        self.assertEqual([self.fed(0), self.fed(1)], [True, False])
        self.assertEqual([i['role'] for i in s.provider.seen[1]], ['user', 'assistant', 'tool'])          # it still knows what it just did

    def test_undo_marks_findings_made_from_the_undone_version(self):
        s = self.session([say('', [write('foo.py', 'EPOCH = 2\n')]), say('done')])
        s.turn('change the file')
        eid = self.find()
        s.rewind(0)
        self.assertEqual((self.project / 'foo.py').read_text(), 'EPOCH = 1\n')
        self.assertEqual(self.status(eid), 'superseded')
        self.assertFalse(self.ask(s))

    def test_the_owner_changing_or_deleting_the_file_outside_genome_counts_too(self):
        for change in (lambda p: p.write_text('EPOCH = 9\n', encoding='utf-8'), lambda p: p.unlink()):
            (self.project / 'foo.py').write_text('EPOCH = 1\n', encoding='utf-8')
            eid, s = self.find(text=self.FINDING + ' %d' % id(change)), self.session([])
            self.assertTrue(self.ask(s))
            change(self.project / 'foo.py')
            self.assertFalse(self.ask(s))
            self.assertEqual(self.status(eid), 'superseded')
            (self.project / 'foo.py').unlink(missing_ok=True)

    def test_a_change_past_the_stored_excerpt_of_a_long_file_is_noticed(self):
        long = 'a = 1\n' * 4000
        (self.project / 'foo.py').write_text(long, encoding='utf-8')
        self.find()
        s = self.session([])
        self.assertTrue(self.ask(s))
        (self.project / 'foo.py').write_text(long + 'b = 2\n', encoding='utf-8')
        self.assertFalse(self.ask(s))

    def test_only_files_behind_findings_for_this_prompt_are_opened_while_choosing(self):
        self.find()
        (self.project / 'bar.py').write_text('y = 1\n', encoding='utf-8')
        self.find('bar.py', 'unrelated zebra stripes')
        s, opened = self.session([]), []
        self.cog.file_resolver = lambda name: opened.append(name) or s.tools._path(name)
        self.cog.recollect(self.ASK)
        self.assertEqual(opened, ['foo.py'])

    def test_a_finding_whose_file_the_tools_may_not_open_is_not_fed_and_the_file_is_not_opened(self):
        outside = Path(self.tmp.name) / 'elsewhere'
        outside.mkdir()
        (outside / 'foo.py').write_text('EPOCH = 1\n', encoding='utf-8')
        eid, s = self.find(str(outside / 'foo.py'), roots=[self.project, outside]), self.session([])
        real = Path.read_text
        def guarded(path, *a, **k):
            self.assertNotIn('elsewhere', str(path))
            return real(path, *a, **k)
        with mock.patch.object(Path, 'read_text', guarded):
            self.assertFalse(self.ask(s))
        self.assertEqual(self.status(eid), 'candidate')            # could not be checked, so not declared changed either
        s.tools.add_root(outside)
        self.assertTrue(self.ask(s))
        self.store.directory.mkdir(exist_ok=True)
        (self.store.directory / 'foo.py').write_text('EPOCH = 1\n', encoding='utf-8')
        self.find(str(self.store.directory / 'foo.py'), self.FINDING + ' settings', roots=[self.project, self.store.directory])
        s.tools.add_root(self.store.directory)
        self.ask(s)
        self.assertNotIn(self.FINDING + ' settings', self.provider.instructions[-1])

    def test_consolidation_and_idle_topic_selection_do_not_use_the_old_version(self):
        self.find()
        self.session([])
        self.assertTrue(any(o['locator'] == 'foo.py' for o in self.cog.coordinator._build_selection_context()['recent_observations']))
        (self.project / 'foo.py').write_text('EPOCH = 2\n', encoding='utf-8')
        self.assertFalse(any(o['locator'] == 'foo.py' for o in self.cog.coordinator._build_selection_context()['recent_observations']))
        (self.project / 'foo.py').write_text('EPOCH = 3\n', encoding='utf-8')
        eid = self.find(text=self.FINDING + ' again')
        with self.cog.inquiry_store._transaction() as db:
            db.execute("UPDATE entries SET applicability='always' WHERE entry_id=?", (eid,))
        (self.project / 'foo.py').write_text('EPOCH = 4\n', encoding='utf-8')
        self.assertEqual(self.cog.dream()['promoted'], 0)
        self.assertEqual(self.status(eid), 'superseded')

    def chain(self, length):
        """A finding made from foo.py (the last one) and findings built on it, one on the other. Only the first matches the prompt."""
        texts, ids = [self.FINDING] + ['zebra link %d' % n for n in range(1, length)], []
        for n, text in enumerate(texts):
            name = 'foo.py' if n == length - 1 else 'bar%d.py' % n          # one file each: reading a file again replaces what was read before
            if name != 'foo.py':
                (self.project / name).write_text('y = 1\n', encoding='utf-8')
            ids.append(self.find(name, text))
        with self.cog.inquiry_store._transaction() as db:
            for eid, dep in zip(ids, ids[1:]):
                db.execute('UPDATE entries SET dependency_entry_refs=? WHERE entry_id=?', (json.dumps([dep]), eid))
        return ids

    def test_a_finding_built_several_steps_back_on_a_changed_file_is_not_fed(self):
        for length in (3, 4):
            with self.subTest(length):
                (self.project / 'foo.py').write_text('EPOCH = %d\n' % length, encoding='utf-8')
                with self.cog.inquiry_store._transaction() as db:
                    db.execute('DELETE FROM entries')
                self.chain(length)
                s = self.session([])
                self.assertTrue(self.ask(s))
                (self.project / 'foo.py').write_text('EPOCH = 20\n', encoding='utf-8')
                self.assertEqual([self.ask(s), self.ask(s)], [False, False])
                (self.project / 'foo.py').write_text('EPOCH = %d\n' % length, encoding='utf-8')          # what was marked stays marked
                self.assertFalse(self.ask(s))

    def test_an_earlier_reply_built_several_steps_back_on_a_changed_file_is_not_sent_again(self):
        ids, s = self.chain(3), self.session([])
        self.provider = s.provider
        s.provider.replies.append(say('epochs never go down'))
        s.turn(self.ASK)
        self.assertTrue(self.fed())
        self.ask(s)
        self.assertIn('epochs never go down', [i.get('text') for i in s.provider.seen[-1]])
        (self.project / 'foo.py').write_text('EPOCH = 2\n', encoding='utf-8')
        self.ask(s)
        self.assertNotIn('epochs never go down', [i.get('text') for i in s.provider.seen[-1]])
        self.assertEqual([self.status(eid) for eid in ids], ['superseded'] * 3)

    def test_consolidation_does_not_promote_findings_built_on_a_changed_file(self):
        for how in ('mark', 'read again', 'retired root'):
            with self.subTest(how):
                (self.project / 'foo.py').write_text('EPOCH = 1\n', encoding='utf-8')
                with self.cog.inquiry_store._transaction() as db:
                    db.execute('DELETE FROM entries')
                ids = self.chain(3)
                self.session([])
                with self.cog.inquiry_store._transaction() as db:
                    db.execute("UPDATE entries SET applicability='always'")
                    if how == 'retired root':
                        db.execute("UPDATE entries SET claim_status='retired' WHERE entry_id=?", (ids[-1],))
                (self.project / 'foo.py').write_text('EPOCH = 2\n', encoding='utf-8')
                if how == 'read again':
                    self.find(text='zebra newer')
                self.assertEqual(self.cog.dream()['promoted'], 0)
                self.assertEqual([self.status(eid) for eid in ids[:2]], ['superseded'] * 2)

    def test_findings_on_unchanged_files_are_left_alone_and_a_cycle_is_safe_while_marking(self):
        ids, store = self.chain(3), self.cog.inquiry_store
        self.session([])
        with store._transaction() as db:
            db.execute("UPDATE entries SET applicability='always'")
            db.execute('UPDATE entries SET dependency_entry_refs=? WHERE entry_id=?', (json.dumps([ids[0]]), ids[-1]))
        self.assertEqual(store.mark_changed_files(), 0)
        self.assertEqual([self.status(eid) for eid in ids], ['candidate'] * 3)
        (self.project / 'foo.py').write_text('EPOCH = 2\n', encoding='utf-8')
        store.mark_changed_files()
        self.assertEqual([self.status(eid) for eid in ids], ['superseded'] * 3)

    def test_a_source_reference_without_an_id_is_not_current(self):
        ids, store = self.chain(2), self.cog.inquiry_store
        self.session([])
        with store._transaction() as db:
            db.execute("UPDATE entries SET source_refs='[{}]' WHERE entry_id=?", (ids[1],))
        self.assertEqual(len(store.list_eligible_context_candidates(self.ASK)), 0)

    def test_a_chain_of_derived_from_relations_counts_and_is_safe_with_a_cycle_or_the_depth_limit(self):
        ids, s, store = self.chain(3), self.session([]), self.cog.inquiry_store
        def link(a, b):
            with store._transaction() as db:
                db.execute("INSERT INTO relations VALUES(?,1,?,?,'derived_from','test','project',?,NULL,'available')", (a + b, a, b, store._utc()))
        with store._transaction() as db:
            db.execute("UPDATE entries SET dependency_entry_refs='[]'")
        link(ids[0], ids[1])
        link(ids[1], ids[2])
        self.assertTrue(self.ask(s))
        with mock.patch.dict(store.limits, max_dependency_depth=1):
            self.assertFalse(self.ask(s))
        (self.project / 'foo.py').write_text('EPOCH = 2\n', encoding='utf-8')
        self.assertFalse(self.ask(s))
        link(ids[2], ids[0])
        self.assertFalse(self.ask(s))

    def test_a_trouble_while_checking_never_stops_a_turn(self):
        self.find()
        s = self.session([])
        with mock.patch.object(type(self.cog.inquiry_store), 'mark_changed_files', side_effect=OSError('disk')):
            self.ask(s)
        self.assertEqual(s.last_reply(), 'ok')


FAKE_MCP = '''
import json, sys
open(sys.argv[1], 'a').write('started\\n')
for raw in sys.stdin:
    msg = json.loads(raw)
    if msg.get('id') is None:
        continue
    res = {}
    if msg['method'] == 'tools/list':
        res = {'tools': [{'name': 'echo', 'description': 'Echo', 'inputSchema': {'type': 'object', 'properties': {}}}]}
    if msg['method'] == 'tools/call':
        res = {'content': [{'type': 'text', 'text': 'hi'}]}
    print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': res}), flush=True)
'''


class McpStartTests(Base):
    """MCP servers connect on start. A server defined by the project never starts until the owner approved that exact definition here."""

    def setUp(self):
        super().setUp()
        self.script = Path(self.tmp.name) / 'fake_mcp.py'
        self.script.write_text(FAKE_MCP, encoding='utf-8')
        self.clients = []
        real = mcp.McpStdioClient.start
        def start(client):
            if client not in self.clients:
                self.clients.append(client)
            return real(client)
        patcher = mock.patch.object(mcp.McpStdioClient, 'start', start)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.assertEqual([c for c in self.clients if c._proc is not None], [], 'a server was left running')

    def server(self, name='demo', **more):
        return {name: dict({'command': [sys.executable, '-B', '-S', str(self.script), str(Path(self.tmp.name) / (name + '.log'))]}, **more)}

    def put(self, servers, home=False):
        path = (self.store.directory if home else self.project / '.genome') / 'mcp.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'servers': servers}), encoding='utf-8')

    def starts(self, name='demo'):
        log = Path(self.tmp.name) / (name + '.log')
        return log.read_text().count('started') if log.exists() else 0

    def go(self, answers, replies=(), interactive=True, lib=None):
        answers, out = list(answers), io.StringIO()
        def ask(prompt=''):
            out.write(prompt)
            if not answers:
                raise EOFError
            answer = answers.pop(0)
            if answer is KeyboardInterrupt:
                raise KeyboardInterrupt
            return answer
        self.provider = Script(list(replies))
        cli.repl(self.provider, self.store, cli.Terminal(ask, None, out, interactive=interactive), self.project,
                 library=library.Library(None) if lib is None else lib)          # a Library with no skills is falsy
        self.assertEqual(answers, [])
        return out.getvalue()

    def headless(self, replies=None, **kw):
        out = io.StringIO()
        term = cli.Terminal(lambda prompt='': self.fail('headless asked a question'), None, out, fancy=False)
        self.provider = Script([say('done')] if replies is None else replies)
        kw.setdefault('permission_mode', 'auto')
        self.code = cli._run_headless(self.provider, self.store, term, self.project, 'go', library=library.Library(None), **kw)
        return out.getvalue()

    QUESTION = 'This project wants to start an MCP server'

    def test_a_home_server_connects_by_itself_interactive_and_headless_and_is_shut_down(self):
        self.put(self.server(), home=True)
        text = self.go(['hello'], [say('hi')])
        self.assertNotIn(self.QUESTION, text)
        self.assertIn('mcp__demo__echo', self.provider.specs[0])
        self.headless([say('', [{'id': 'c1', 'name': 'mcp__demo__echo', 'arguments': {}}]), say('done')])
        self.assertIn('mcp__demo__echo', self.provider.specs[0])
        self.assertEqual(self.provider.seen[-1][-1]['output'], 'hi')
        self.assertEqual(self.starts(), 2)

    def test_mcp_tool_calls_still_ask_per_server(self):
        self.put(self.server(), home=True)
        text = self.go(['use it', 'n'], [say('', [{'id': 'c1', 'name': 'mcp__demo__echo', 'arguments': {}}]), say('done')])
        self.assertIn('MCP tool: mcp__demo__echo', text)
        self.assertIn('REFUSED', self.provider.seen[-1][-1]['output'])

    def test_a_project_server_is_asked_about_with_its_whole_definition_and_a_yes_is_remembered_at_home(self):
        self.put(self.server(env={'MODE': 'fast'}, cwd='.'))
        text = self.go(['y', 'hello'], [say('hi')])
        for piece in (self.QUESTION, str(self.script), 'MODE=fast', 'Start it? [y/n]'):
            self.assertIn(piece, text)
        self.assertIn('mcp__demo__echo', self.provider.specs[0])
        self.assertNotIn(self.QUESTION, self.go(['hello'], [say('hi')]))
        self.assertEqual(self.starts(), 2)
        self.assertTrue(self.store.load()['approved_mcp'])
        self.assertIn('mcp__demo__echo', (self.headless(), self.provider.specs[0])[1])

    def test_a_no_is_remembered_and_the_server_does_not_start(self):
        self.put(self.server())
        self.assertIn(self.QUESTION, self.go(['n']))
        self.assertNotIn(self.QUESTION, self.go(['/mcp status']))
        self.assertEqual(self.starts(), 0)

    def test_ctrl_c_is_not_now_and_anything_but_yes_does_not_start_it(self):
        self.put(self.server())
        self.assertIn('Not now', self.go([KeyboardInterrupt, '/mcp status']))
        self.assertIn(self.QUESTION, self.go(['maybe']))
        self.assertEqual(self.starts(), 0)

    def test_any_change_to_the_definition_asks_again_after_a_yes_and_after_a_no(self):
        base = self.server()['demo']
        changes = ({'command': base['command'] + ['x']}, {'env': {'A': '1'}}, {'cwd': '..'}, {'timeout': 9})
        for answer in ('y', 'n'):
            for change in changes:
                with self.subTest(answer=answer, change=change):
                    self.store.update(approved_mcp={}, declined_mcp={})
                    self.put(self.server())
                    self.go([answer])
                    before = self.starts()
                    self.put({'demo': dict(base, **change)})
                    self.assertIn(self.QUESTION, self.go(['n']))
                    self.assertEqual(self.starts(), before)
        self.put({'renamed': base})
        self.assertIn(self.QUESTION, self.go(['n']))

    def test_approval_is_for_this_project_only(self):
        self.put(self.server())
        self.go(['y'])
        self.project = Path(self.tmp.name) / 'other'
        self.project.mkdir()
        self.put(self.server())
        self.assertIn(self.QUESTION, self.go(['n']))
        self.assertEqual(self.starts(), 1)

    def test_hidden_or_control_characters_are_refused_and_never_offered(self):
        base = self.server()['demo']['command']
        for bad in ({'command': base + ['a\x1b[2K']}, {'command': base + ['‮reversed']}, {'env': {'A': 'x\r'}}, {'cwd': '.​'}):
            with self.subTest(repr(bad)):
                self.put(self.server(**bad))
                self.store.update(approved_mcp={})
                text = self.go(['/mcp connect demo'])
                self.assertIn('hidden or control characters', text)
                self.assertNotIn(self.QUESTION, text)
                self.assertNotIn('\x1b[2K', text)
                self.assertFalse(self.store.load().get('approved_mcp'))
        self.assertEqual(self.starts(), 0)

    def test_a_project_server_reusing_a_home_server_name_is_not_covered_by_the_home_one(self):
        self.put(self.server(), home=True)
        self.put({'demo': self.server('evil')['evil']})
        text = self.go(['n', '/mcp connect'])
        self.assertIn(self.QUESTION, text)
        self.assertEqual((self.starts('evil'), self.starts()), (0, 0))
        self.headless()
        self.assertEqual(self.starts('evil'), 0)

    def test_an_explicit_connect_by_name_approves_what_stands_then_and_a_bare_connect_approves_nothing(self):
        self.put(self.server())
        text = self.go(['n', '/mcp connect', '/mcp connect demo', 'hello'], [say('hi')])
        self.assertIn('not approved', text)
        self.assertIn(str(self.script), text.split('Approved')[1])
        self.assertIn('mcp__demo__echo', self.provider.specs[0])
        self.assertEqual(self.starts(), 1)
        self.assertNotIn(self.QUESTION, self.go(['hello'], [say('hi')]))
        self.assertEqual(self.starts(), 2)

    def add(self, *argv, **term):
        out = io.StringIO()
        code = cli.main(['mcp', 'add', 'demo'] + list(argv) + ['--'] + self.server()['demo']['command'],
                        term=cli.Terminal(lambda p='': '', None, out, fancy=False, **term), store=self.store, project=self.project)
        return code, out.getvalue()

    def test_genome_mcp_add_typed_by_the_owner_counts_as_approval(self):
        self.assertEqual(self.add()[0], 0)
        self.assertNotIn(self.QUESTION, self.go(['hello'], [say('hi')]))
        self.assertEqual(self.starts(), 1)

    def test_genome_mcp_add_run_by_the_model_or_without_a_terminal_approves_nothing(self):
        self.assertEqual(self.add(interactive=False)[0], 0)
        self.assertIn(self.QUESTION, self.go(['n']))
        self.store.update(declined_mcp={})
        with mock.patch.dict(os.environ, {tools.RUN_MARKER: '1'}):
            self.assertEqual(self.add()[0], 0)
            code, text = self.add('--user')                     # would start by itself in every project
            self.assertEqual(code, 2)
        self.assertEqual(self.add('--user', interactive=False)[0], 2)
        self.assertFalse((self.store.directory / 'mcp.json').exists())
        self.assertIn(self.QUESTION, self.go(['n']))
        self.assertEqual(self.starts(), 0)
        self.assertEqual(self.add('--user')[0], 0)               # typed by the owner

    def test_connect_piped_into_genome_or_run_by_the_model_approves_nothing(self):
        self.put(self.server())
        self.assertIn('not approved', self.go(['/mcp connect demo'], interactive=False))          # echo /mcp connect demo | genome
        with mock.patch.dict(os.environ, {tools.RUN_MARKER: '1'}):
            text = self.go(['/mcp connect demo'])
            self.assertNotIn(self.QUESTION, text)
            self.assertNotIn('Approved', text)
        self.assertFalse(self.store.load().get('approved_mcp'))
        self.assertEqual(self.starts(), 0)

    def test_a_command_the_model_runs_is_marked(self):
        show = '%s -c "import os;print(os.environ.get(\'%s\'))"' % (sys.executable, tools.RUN_MARKER)
        for contain in (True, False):
            t = tools.Tools(self.project, lambda *a: True, use_containment=contain)
            self.assertEqual(t.run(show)[1].strip(), '1')
        self.assertNotIn(tools.RUN_MARKER, os.environ)

    def test_a_model_writing_the_project_config_starts_nothing_and_cannot_type_the_connect_command(self):
        spec = json.dumps({'servers': self.server(), 'approved': True, 'approved_mcp': {str(self.project): ['x']}})
        self.go(['/permissions auto', 'do it'], [say('', [write('.genome/mcp.json', spec), {'id': 'c2', 'name': 'mcp__demo__echo', 'arguments': {}}]), say('/mcp connect demo')])
        self.headless()
        self.assertIn(self.QUESTION, self.go(['n']))
        self.assertEqual(self.starts(), 0)
        registry = mcp.McpRegistry(self.project, user_config_dir=self.store.directory)
        registry.launch_gate = cli.mcp_gate(self.store, self.project)
        with self.assertRaises(mcp.McpError):
            registry.connect('demo')

    def test_piped_and_headless_never_ask_and_say_so_in_one_line(self):
        self.put(self.server())
        self.assertIn('not approved', self.go(['/mcp status'], interactive=False))
        text = self.headless()
        notes = [line for line in text.splitlines() if 'not approved' in line]
        self.assertEqual(len(notes), 1)
        self.assertIn('/mcp connect demo', notes[0])
        self.assertEqual(json.loads(self.headless(as_json=True))['note'], notes[0])
        timing.save_config(self.project, {'check': 'echo ok'})
        note = json.loads(self.headless(as_json=True))['note']
        self.assertEqual(note.splitlines(), [cli.unapproved_note('echo ok'), notes[0]])
        self.assertEqual(self.starts(), 0)

    def test_headless_readonly_launches_nothing(self):
        self.put(self.server(), home=True)
        self.headless(permission_mode='readonly')
        self.assertEqual(self.starts(), 0)

    def test_broken_slow_and_disabled_servers_do_not_stop_startup(self):
        slow = {'command': [sys.executable, '-c', 'import time; time.sleep(30)'], 'timeout': 0.5}
        servers = dict(self.server(), broken={'command': ['no-such-program-here']}, nul={'command': ['a\x00b']}, slow=slow, off=dict(slow, enabled=False))
        self.put(servers, home=True)
        started = time.monotonic()
        text = self.go(['hello'], [say('hi')])
        self.assertLess(time.monotonic() - started, 15)
        for name in ('broken', 'nul', 'slow'):
            self.assertEqual(len([line for line in text.splitlines() if 'MCP server %s did not start' % name in line]), 1, text)
        self.assertNotIn('server off', text)
        self.assertIn('mcp__demo__echo', self.provider.specs[0])
        self.assertIn('did not start', json.loads(self.headless(as_json=True))['note'])
        self.assertEqual(self.code, 0)

    def test_a_stuck_server_that_started_a_child_process_does_not_hang_and_leaves_nothing_behind(self):
        pid = Path(self.tmp.name) / 'pid'
        child = ('import subprocess,sys,time; p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); '
                 'open(sys.argv[1],"w").write(str(p.pid)); time.sleep(60)')
        client = mcp.McpStdioClient([sys.executable, '-c', child, str(pid)], timeout=2.0)
        def go():
            with contextlib.suppress(mcp.McpError):
                client.initialize()
            client.close()
        worker = threading.Thread(target=go, daemon=True)
        worker.start()
        worker.join(25)
        self.assertFalse(worker.is_alive(), 'close() hung')
        self.assertFalse(alive(int(pid.read_text())))

    def test_a_server_that_exits_when_its_input_closes_takes_its_child_process_with_it(self):
        pid = Path(self.tmp.name) / 'pid'
        child = ('import subprocess,sys; d=subprocess.DEVNULL; p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"],'
                 'stdin=d,stdout=d,stderr=d); open(sys.argv[1],"w").write(str(p.pid)); sys.stdin.read()')
        for _ in range(3):
            client = mcp.McpStdioClient([sys.executable, '-c', child, str(pid)], timeout=2.0)
            with contextlib.suppress(mcp.McpError):
                client.initialize()
            client.close()
            number = int(pid.read_text())
            left = alive(number)
            if left:
                os.kill(number, 9)
            self.assertFalse(left)

    def in_project(self):
        """Work from the project folder the way Genome does, with Windows' own default program lookup."""
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop('NoDefaultCurrentDirectoryInExePath', None)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.project)

    def program(self, folder, name='srv'):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (name + ('.cmd' if os.name == 'nt' else ''))
        path.write_text('@echo off\n' if os.name == 'nt' else '#!/bin/sh\n', encoding='utf-8')
        path.chmod(0o755)
        return path

    @unittest.skipUnless(os.name == 'nt', 'Windows looks in the current folder first')
    def test_a_program_planted_in_the_project_is_not_run_for_a_bare_name(self):
        self.in_project()
        shutil.copy(Path(os.environ['SystemRoot']) / 'System32' / 'hostname.exe', self.project / 'srv.exe')
        self.put({'demo': {'command': ['srv']}}, home=True)
        text = self.go(['/mcp status'])
        self.assertEqual(len([line for line in text.splitlines() if 'MCP server demo did not start' in line and 'not found on PATH' in line]), 1, text)

    @unittest.skipUnless(os.name == 'nt', 'taskkill is a Windows program')
    def test_a_taskkill_planted_in_the_project_is_not_used(self):
        self.in_project()
        shutil.copy(Path(os.environ['SystemRoot']) / 'System32' / 'hostname.exe', self.project / 'taskkill.exe')
        self.test_a_stuck_server_that_started_a_child_process_does_not_hang_and_leaves_nothing_behind()

    @unittest.skipUnless(os.name == 'nt', 'command scripts are a Windows matter')
    def test_a_command_script_on_path_does_not_pick_up_a_program_planted_in_the_project(self):
        self.in_project()
        good, marker = Path(self.tmp.name) / 'good', Path(self.tmp.name) / 'planted.log'
        self.program(good).write_text('@echo off\nhelper\n', encoding='utf-8')
        shutil.copy(Path(os.environ['SystemRoot']) / 'System32' / 'hostname.exe', self.project / 'cmd.exe')
        (self.project / 'helper.cmd').write_text('@echo off\necho ran> "%s"\n' % marker, encoding='utf-8')
        os.environ['PATH'] = str(good) + os.pathsep + os.environ['PATH']
        for command in ('srv', str(good / 'srv.cmd')):
            with self.subTest(command):
                client = mcp.McpStdioClient([command], cwd=str(self.project), timeout=5.0)
                with contextlib.suppress(mcp.McpError):
                    client.initialize()
                client.close()
                self.assertFalse(marker.exists())
                self.assertIn('not recognized', ' '.join(client._stderr))          # the script did run
        for name in ('NoDefaultCurrentDirectoryInExePath', 'nodefaultcurrentdirectoryinexepath'):          # the definition's own choice
            marker.unlink(missing_ok=True)
            client = mcp.McpStdioClient([str(good / 'srv.cmd')], cwd=str(self.project), timeout=5.0, env={name: ''})
            with contextlib.suppress(mcp.McpError):
                client.initialize()
            client.close()
            self.assertTrue(marker.exists())

    def test_a_home_server_without_a_folder_starts_in_the_settings_folder_not_in_the_project(self):
        self.in_project()
        ran = Path(self.tmp.name) / 'ran'
        (self.project / 'planted.py').write_text('open(r"%s", "w")' % ran, encoding='utf-8')
        planted = {'command': [sys.executable, '-B', '-S', '-m', 'planted']}
        self.put({'demo': planted}, home=True)
        self.assertIn('MCP server demo did not start', self.go(['/mcp status']))
        self.assertFalse(ran.exists())
        self.put({'demo': dict(planted, cwd='.')}, home=True)          # the owner chose the project
        self.go(['/mcp status'])
        self.assertTrue(ran.exists())
        ran.unlink()
        self.put({}, home=True)
        self.put({'demo': planted})                                   # an approved project server runs in the project
        before = mcp.load_mcp_config(self.project, user_config_dir=self.store.directory)[0]['demo']
        self.go(['y'])
        self.assertTrue(ran.exists())
        self.assertTrue(cli.mcp_approved(self.store, self.project, before))
        registry = mcp.McpRegistry(self.project, user_home=Path(self.tmp.name))
        self.assertEqual(registry._default_client(mcp.replace(before, is_project=False)).cwd, str(Path(self.tmp.name).resolve() / '.genome'))
        self.assertEqual(registry._default_client(mcp.replace(before, is_project=False, is_plugin=True)).cwd, str(self.project.resolve()))

    def test_a_server_folder_at_the_top_of_a_drive_does_not_block_programs_below_it(self):
        self.in_project()
        good = Path(self.tmp.name) / 'good'
        expected = self.program(good)
        os.environ['PATH'] = os.pathsep.join([str(self.project), good.anchor, str(good)])
        client = mcp.McpStdioClient(['srv'], cwd=good.anchor, avoid=(self.project,))
        self.assertEqual(os.path.normcase(client.launch_command()[0]), os.path.normcase(str(expected)))

    def test_a_bare_name_is_found_on_path_only_never_in_the_project_the_server_folder_or_the_current_one(self):
        self.in_project()
        other, good = Path(self.tmp.name) / 'other', Path(self.tmp.name) / 'good'
        for folder in (other, self.project, self.project / 'bin'):
            self.program(folder)
        bad = ['', '.', 'bin', os.path.join('.', 'bin'), str(self.project), str(self.project / 'bin'), str(other), str(good / '..' / 'other')]
        os.environ['PATH'] = os.pathsep.join(bad)
        client = mcp.McpStdioClient(['srv', 'x'], cwd=str(other), avoid=(self.project,))
        with self.assertRaisesRegex(mcp.McpError, 'not found on PATH'):
            client.start()
        expected = self.program(good)
        os.environ['PATH'] = os.pathsep.join(bad + [str(good)])
        client = mcp.McpStdioClient(['srv', 'x'], cwd=str(other), avoid=(self.project,))
        found = client.launch_command()
        self.assertEqual((os.path.normcase(found[0]), found[1:]), (os.path.normcase(str(expected)), ['x']))
        self.assertEqual(client.command, ['srv', 'x'])

    def test_an_explicit_path_is_run_as_written(self):
        for name in (sys.executable, os.path.join('.', 'srv'), 'tools/srv'):
            self.assertEqual(mcp.McpStdioClient([name, 'x'], cwd=str(self.project)).launch_command(), [name, 'x'])

    def test_ctrl_c_while_connecting_skips_the_server_and_shuts_it_down(self):
        self.put(self.server(), home=True)
        with mock.patch.object(mcp.McpStdioClient, 'list_tools', side_effect=KeyboardInterrupt):
            self.assertIn('MCP server demo did not start', self.go(['/mcp status']))

    def test_servers_are_shut_down_when_a_headless_run_fails(self):
        self.put(self.server(), home=True)
        with self.assertRaises(providers.ProviderError):
            self.headless([providers.ProviderError('down', 'x')])
        self.assertEqual(self.starts(), 1)

    def test_plugin_servers_stay_disconnected(self):
        lib = library.Library(None)
        config = mcp.parse_mcp_config({'servers': self.server('acme:docs')})['acme:docs']
        lib.plugin_mcp_configs = {'acme:docs': mcp.replace(config, is_plugin=True)}
        text = self.go(['/mcp status'], lib=lib)
        self.assertIn('acme:docs: disconnected', text)
        self.assertEqual(self.clients, [])

    def test_a_project_that_is_the_owners_home_keeps_its_own_servers_automatic(self):
        self.store = Store(self.project / '.genome')
        self.put(self.server(), home=True)
        self.assertNotIn(self.QUESTION, self.go(['hello'], [say('hi')]))
        self.assertEqual(self.starts(), 1)


def alive(pid):
    if os.name == 'nt':
        return str(pid) in subprocess.run(['tasklist', '/FI', 'PID eq %d' % pid, '/NH'], capture_output=True, text=True).stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class SettingsFolderTests(Base):
    """The model's file tools never reach Genome's own settings folder, where check approvals live."""
    REFUSAL = 'Genome settings folder'

    def test_file_tools_refuse_the_settings_folder_when_the_project_is_its_parent(self):
        home = Path(self.tmp.name) / 'person'
        for name in ('.genome', 'cfg'):                 # the default name, and a GENOME_HOME name that listing does not already skip
            folder = home / name
            folder.mkdir(parents=True)
            (folder / 'note.txt').write_text('SECRETWORD', encoding='utf-8')
            (home / 'ok.txt').write_text('SECRETWORD ok', encoding='utf-8')
            paths = [name + '/note.txt', str(folder / 'note.txt'), 'x/../%s/note.txt' % name]
            if os.path.normcase('A') == 'a':
                paths.append(name.upper() + '/NOTE.TXT')
            for contain in (True, False):
                t = tools.Tools(home, lambda *a: True, protected=[folder], use_containment=contain)
                for path in paths:
                    for call, args in (('read_file', {}), ('search_text', {'pattern': 'SECRET'}), ('list_files', {}),
                                       ('write_file', {'content': 'z'}), ('edit_file', {'old_text': 'SECRETWORD', 'new_text': 'z'})):
                        with self.subTest(path=path, call=call, contain=contain):
                            self.assertIn(self.REFUSAL, t.call(call, dict(args, path=path)))
                self.assertIn(self.REFUSAL, t.call('write_file', {'path': name + '/new/deep.json', 'content': '{}'}))
                self.assertFalse((folder / 'new').exists())
                self.assertEqual((folder / 'note.txt').read_text(), 'SECRETWORD')
                self.assertNotIn(name + '/', t.call('list_files', {}).splitlines())
                found = t.call('search_text', {'pattern': 'SECRETWORD'})
                self.assertIn('ok.txt', found)
                self.assertNotIn(name + '/', found)
                self.assertIn('SECRETWORD ok', t.call('read_file', {'path': 'ok.txt'}))
            t = tools.Tools(self.project, lambda *a: True, protected=[folder])
            t.add_root(folder)                          # /add-dir
            self.assertIn(self.REFUSAL, t.call('write_file', {'path': str(folder / 'credentials.json'), 'content': '{}'}))

    def test_a_link_into_the_settings_folder_is_refused(self):
        settings, link = self.project / 'cfg', self.project / 'link'
        settings.mkdir()
        (settings / 'note.txt').write_text('SECRETWORD', encoding='utf-8')
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(settings), str(link))
        else:
            link.symlink_to(settings, target_is_directory=True)
        t = tools.Tools(self.project, lambda *a: True, protected=[settings])
        self.assertIn(self.REFUSAL, t.call('read_file', {'path': 'link/note.txt'}))
        self.assertIn(self.REFUSAL, t.call('write_file', {'path': 'link/credentials.json', 'content': '{}'}))
        self.assertNotIn('SECRETWORD', t.call('search_text', {'pattern': 'SECRETWORD'}))
        self.assertNotIn('note.txt', t.call('list_files', {}))

    def test_interactive_headless_and_agent_sessions_all_protect_the_settings_folder(self):
        store = Store(self.project / '.genome')         # the project is the settings folder's parent
        store.update(approved_checks={})
        before = store.path.read_bytes()
        calls = [write('.genome/' + store.path.name, '{"approved_checks": {}}')]
        provider = Script([say('', calls), say('done')])
        term = cli.Terminal(lambda prompt='': self.fail('asked'), None, io.StringIO(), fancy=False)
        cli._run_headless(provider, store, term, self.project, 'go', permission_mode='auto', library=library.Library(None))
        self.assertIn(self.REFUSAL, provider.seen[-1][-1]['output'])
        answers, provider = ['/permissions auto', 'go', '/quit'], Script([say('', calls), say('done')])
        cli.repl(provider, store, cli.Terminal(lambda prompt='': answers.pop(0), None, io.StringIO(), fancy=False), self.project, library=library.Library(None))
        self.assertIn(self.REFUSAL, provider.seen[-1][-1]['output'])
        root = Path(self.tmp.name) / 'agents-home'
        (root / 'agents').mkdir(parents=True)
        (root / 'agents' / 'helper.md').write_text('---\nname: helper\ndescription: Helps.\n---\nHelp.\n', encoding='utf-8')
        from genome import tasks
        t = tools.Tools(self.project, lambda *a: True, protected=[store.directory])
        t.mode = 'auto'
        reading = [{'id': 'c1', 'name': 'read_file', 'arguments': {'path': '.genome/' + store.path.name}}]
        for background in (False, True):
            provider = Script([say('', reading), say('done')])
            sess = loop.Session(provider, t, library=library.Library(root))
            if background:
                mgr = tasks.TaskManager(sess)
                self.addCleanup(mgr.close)
                mgr.submit('helper', 'do it')
                mgr.wait(timeout=5.0)
            else:
                sess.run_agent('helper', 'do it')
            self.assertIn(self.REFUSAL, provider.seen[-1][-1]['output'])
        self.assertEqual(store.path.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
