"""Sign in with ChatGPT (OpenAI's published flow for locally run tools): browser sign-in once, then silent refresh.

Follows developers.openai.com/siwc/token-sharing-open-source as read on 2026-11-11: dynamic client registration on the
first sign-in, PKCE (S256), a 127.0.0.1 loopback callback at /auth/callback, no client secret and no API key.
"""
import base64
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import http.client
import http.server
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

SCOPE = 'openid profile email offline_access resource.invoke chatgpt.tokens.use.direct'
PLAN_SCOPE = 'chatgpt.tokens.use.direct'
CALLBACK_PATH = '/auth/callback'
FIRST_PORT = 1455
_SHA256_PREFIX = bytes.fromhex('3031300d060960864801650304020105000420')


@dataclass(frozen=True)
class Endpoints:
    issuer: str = 'https://auth.openai.com'
    authorize: str = 'https://auth.openai.com/api/accounts/authorize'
    token: str = 'https://auth.openai.com/api/accounts/oauth/token'
    resource: str = 'https://api.openai.com/v1'


class SignInError(Exception):
    """A plain sentence the terminal can show. Never contains a token."""


def _b64(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode('ascii')


def _unb64(text):
    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))


def pkce():
    verifier = _b64(os.urandom(48))
    return verifier, _b64(hashlib.sha256(verifier.encode('ascii')).digest())


def authorize_url(endpoints, *, client_id, host_id, redirect_uri, state, nonce, challenge, app_name=None, record=None):
    query = {'client_id': client_id, 'ext_agent_host_id': host_id, 'response_type': 'code', 'redirect_uri': redirect_uri,
             'scope': SCOPE, 'resource': endpoints.resource, 'state': state, 'nonce': nonce,
             'code_challenge_method': 'S256', 'code_challenge': challenge}
    if client_id == 'dynamic_agent_client':
        query['agent_name_hint'] = app_name or 'Genome'
    elif record:
        if record.get('id_token'):
            query['id_token_hint'] = record['id_token']
        if record.get('email'):
            query['login_hint'] = record['email']
    return endpoints.authorize + '?' + urllib.parse.urlencode(query)


class _Callback(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != CALLBACK_PATH:
            self.send_error(404)
            return
        self.server.result = {key: values[0] for key, values in urllib.parse.parse_qs(parsed.query).items()}
        body = b'<!doctype html><title>Genome</title><p>Signed in. You can close this tab and go back to the terminal.</p>'
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.server.done.set()

    def log_message(self, *_):       # the callback URL carries the one-time code: never log it
        pass


def _listener():
    for port in (FIRST_PORT, 0):
        try:
            server = http.server.HTTPServer(('127.0.0.1', port), _Callback)
        except OSError:
            continue
        server.result, server.done = None, threading.Event()
        return server
    raise SignInError('Could not open a local port for the sign-in callback.')


BACKOFF = (0.5, 1, 1.5, 2, 3, 4)   # waits between the seven tries of a request whose connection failed (nothing was sent yet)
_RETRY_LOCAL = threading.local()


@contextmanager
def no_retry():
    """Thread-local context manager disabling connection retries on exposed requests without racing sibling threads."""
    depth = getattr(_RETRY_LOCAL, 'disabled', 0)
    _RETRY_LOCAL.disabled = depth + 1
    try:
        yield
    finally:
        _RETRY_LOCAL.disabled = depth


def _sleep(seconds):          # tests patch this so they never wait
    time.sleep(seconds)


CONNECT_TIMEOUT = 15          # seconds allowed to connect and finish the TLS handshake; the caller's timeout applies after


class ConnectStalled(OSError):
    """Connecting or the TLS handshake did not finish in time. Nothing was sent, so with_retry tries again."""


def _short_connect(base):
    class Connection(base):
        def connect(self):
            normal, self.timeout = self.timeout, CONNECT_TIMEOUT
            try:
                super().connect()
            except TimeoutError:
                raise ConnectStalled('connecting timed out') from None
            finally:
                self.timeout = normal
            self.sock.settimeout(normal)
    return Connection


_CONNECTIONS = {http.client.HTTPConnection: _short_connect(http.client.HTTPConnection),
                http.client.HTTPSConnection: _short_connect(http.client.HTTPSConnection)}


class _HTTPHandler(urllib.request.HTTPHandler):
    def do_open(self, http_class, req, **kwargs):
        return super().do_open(_CONNECTIONS.get(http_class, http_class), req, **kwargs)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def do_open(self, http_class, req, **kwargs):
        return super().do_open(_CONNECTIONS.get(http_class, http_class), req, **kwargs)


_OPENER = urllib.request.build_opener(_HTTPHandler, _HTTPSHandler)


def open_url(request, timeout):
    """urlopen for every provider and sign-in request: a stalled connect or handshake fails after CONNECT_TIMEOUT."""
    return _OPENER.open(request, timeout=timeout)


def with_retry(attempt):
    """Runs attempt() up to seven times when the connection itself fails (reset, refused, DNS). HTTP answers and
    timeouts after the request was sent are never retried: a refusal is an answer, and the request may have arrived.
    A stalled connect or handshake (ConnectStalled) is retried: nothing was sent."""
    delays = () if getattr(_RETRY_LOCAL, 'disabled', 0) > 0 else BACKOFF
    for wait in delays + (None,):
        try:
            return attempt()
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, OSError) as error:
            if wait is None or isinstance(error, TimeoutError) or isinstance(getattr(error, 'reason', None), TimeoutError):
                raise
            _sleep(wait)


def _post(url, fields, timeout=30):
    request = urllib.request.Request(url, data=urllib.parse.urlencode(fields).encode('ascii'),
                                     headers={'Content-Type': 'application/x-www-form-urlencoded', 'Accept': 'application/json'})

    tries = []

    def connect():                       # only the connection is retried; a reply being read is never resent
        tries.append(1)
        return open_url(request, timeout=timeout)
    try:
        with with_retry(connect) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as error:
        try:
            code = json.loads(error.read().decode('utf-8')).get('error', '')
        except Exception:
            code = ''
        if code == 'invalid_grant' and len(tries) > 1:          # an earlier try may have used up the one-time code or token
            raise SignInError('The connection dropped during sign-in. Run "genome login" again.') from None
        raise SignInError('OpenAI refused the sign-in (%s).' % (code or 'HTTP %d' % error.code)) from None
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException):
        raise SignInError('Could not reach OpenAI to finish signing in.') from None


def _get_json(url, timeout=15):
    with open_url(urllib.request.Request(url, headers={'Accept': 'application/json'}), timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def verify_rs256(token, keys):
    """True / False against the matching key; None when no usable RS256 key matches (signature not checked)."""
    try:
        head, payload, signature = token.split('.')
        header = json.loads(_unb64(head))
    except Exception:
        return False
    if header.get('alg') != 'RS256':
        return None
    for key in keys:
        if key.get('kty') != 'RSA' or (header.get('kid') and key.get('kid') != header.get('kid')):
            continue
        modulus = int.from_bytes(_unb64(key['n']), 'big')
        size = (modulus.bit_length() + 7) // 8
        digest = hashlib.sha256((head + '.' + payload).encode('ascii')).digest()
        expected = b'\x00\x01' + b'\xff' * (size - len(_SHA256_PREFIX) - len(digest) - 3) + b'\x00' + _SHA256_PREFIX + digest
        actual = pow(int.from_bytes(_unb64(signature), 'big'), int.from_bytes(_unb64(key['e']), 'big'), modulus)
        return actual.to_bytes(size, 'big') == expected
    return None


def check_id_token(token, *, endpoints, client_id, nonce, expected_subject=None, now=None, fetch=_get_json):
    """Claims are always checked. The signature is checked against OpenAI's published keys when they can be fetched;
    the token itself arrives directly from OpenAI's token endpoint over TLS in exchange for the PKCE-bound code."""
    try:
        claims = json.loads(_unb64(token.split('.')[1]))
    except Exception:
        raise SignInError('OpenAI returned an identity token Genome could not read.') from None
    audience = claims.get('aud')
    if claims.get('iss') != endpoints.issuer:
        raise SignInError('The identity token did not come from OpenAI.')
    if client_id not in (audience if isinstance(audience, list) else [audience]):
        raise SignInError('The identity token was issued for a different app.')
    if not isinstance(claims.get('exp'), (int, float)) or claims['exp'] <= (now or time.time()):
        raise SignInError('The identity token has expired.')
    if nonce is not None and claims.get('nonce') != nonce:
        raise SignInError('The identity token does not belong to this sign-in attempt.')
    if not claims.get('sub'):
        raise SignInError('The identity token names no account.')
    if expected_subject and claims['sub'] != expected_subject:
        raise SignInError('That is a different ChatGPT account from the one Genome has saved. Run "genome logout" first to switch.')
    verified = None
    try:
        keys = fetch(fetch(endpoints.issuer + '/.well-known/openid-configuration')['jwks_uri'])['keys']
        verified = verify_rs256(token, keys)
    except Exception:
        verified = None
    if verified is False:
        raise SignInError('The identity token signature does not match OpenAI\'s published keys.')
    return claims, verified is True


def _record(tokens, claims, verified, *, endpoints, client_id, host_id, previous=None):
    scopes = sorted(set((tokens.get('scope') or '').split()))
    if PLAN_SCOPE not in scopes:
        raise SignInError('Signed in, but permission to use your ChatGPT plan was not granted. Run "genome login" and allow plan usage.')
    for field in ('access_token', 'refresh_token'):
        if not tokens.get(field):
            raise SignInError('OpenAI did not return a complete sign-in.')
    return {'email': claims.get('email') or (previous or {}).get('email') or '', 'issuer': endpoints.issuer, 'subject': claims['sub'],
            'client_id': client_id, 'ext_agent_host_id': host_id, 'id_token': tokens.get('id_token') or (previous or {}).get('id_token'),
            'access_token': tokens['access_token'], 'refresh_token': tokens['refresh_token'],
            'token_type': tokens.get('token_type', 'Bearer'), 'expires_in': int(tokens.get('expires_in') or 3600),
            'scopes': scopes, 'saved_at': time.time(), 'signature_verified': verified}


def sign_in(host_id, *, record=None, endpoints=Endpoints(), open_browser=webbrowser.open, say=print, wait=300, post=_post, fetch=_get_json):
    """Opens the browser, waits for the callback, exchanges the code and returns the credential record to save."""
    server = _listener()
    redirect_uri = 'http://127.0.0.1:%d%s' % (server.server_address[1], CALLBACK_PATH)
    verifier, challenge = pkce()
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    client_id = (record or {}).get('client_id') or 'dynamic_agent_client'
    url = authorize_url(endpoints, client_id=client_id, host_id=host_id, redirect_uri=redirect_uri, state=state, nonce=nonce,
                        challenge=challenge, record=record)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        say('Opening your browser to sign in with ChatGPT. If it does not open, paste this address into your browser:')
        say(url)
        try:
            open_browser(url)
        except Exception:
            pass
        if not server.done.wait(wait):
            raise SignInError('Sign-in timed out. Run "genome login" to try again.')
        result = server.result or {}
    finally:
        server.shutdown()
        server.server_close()
    if result.get('state') != state:
        raise SignInError('The sign-in reply did not match this attempt, so it was ignored.')
    if result.get('error'):
        raise SignInError('Sign-in was declined.' if result['error'] == 'access_denied' else 'Sign-in failed (%s).' % result['error'])
    if not result.get('code'):
        raise SignInError('OpenAI did not return a sign-in code.')
    issued = result.get('client_id')
    if client_id == 'dynamic_agent_client':
        if not issued:
            raise SignInError('OpenAI did not register Genome on this account.')
        client_id = issued
    elif issued and issued != client_id:
        raise SignInError('OpenAI answered for a different app registration, so the result was rejected.')
    tokens = post(endpoints.token, {'grant_type': 'authorization_code', 'client_id': client_id, 'code': result['code'],
                                    'code_verifier': verifier, 'redirect_uri': redirect_uri, 'resource': endpoints.resource})
    if not tokens.get('id_token'):
        raise SignInError('OpenAI did not return an identity token.')
    claims, verified = check_id_token(tokens['id_token'], endpoints=endpoints, client_id=client_id, nonce=nonce,
                                      expected_subject=(record or {}).get('subject'), fetch=fetch)
    return _record(tokens, claims, verified, endpoints=endpoints, client_id=client_id, host_id=host_id, previous=record)


def refresh(record, *, endpoints=Endpoints(), post=_post):
    """Returns the replacement record. The access token, expiry, scopes and rotated refresh token change together."""
    tokens = post(endpoints.token, {'grant_type': 'refresh_token', 'client_id': record['client_id'],
                                    'refresh_token': record['refresh_token'], 'resource': endpoints.resource})
    if not tokens.get('access_token'):
        raise SignInError('OpenAI did not renew the sign-in. Run "genome login".')
    updated = dict(record)
    updated.update(access_token=tokens['access_token'], refresh_token=tokens.get('refresh_token') or record['refresh_token'],
                   expires_in=int(tokens.get('expires_in') or 3600), saved_at=time.time())
    if tokens.get('scope'):
        updated['scopes'] = sorted(set(tokens['scope'].split()))
    if tokens.get('id_token'):
        updated['id_token'] = tokens['id_token']
    if PLAN_SCOPE not in updated['scopes']:
        raise SignInError('Your ChatGPT plan permission is no longer granted. Run "genome login".')
    return updated


def expired(record, margin=300, now=None):
    return (now or time.time()) >= record.get('saved_at', 0) + record.get('expires_in', 0) - margin


def access_token(store, *, endpoints=Endpoints(), post=_post, force=False):
    """The current access token, refreshed first when it is within five minutes of expiring (or when forced)."""
    record = store.load().get('openai')
    if not record:
        raise SignInError('Not signed in. Run "genome login".')
    if record.get('api_key'):              # an OpenAI API key never expires and has nothing to refresh
        return record['api_key']
    if not force and not expired(record):
        return record['access_token']
    try:
        with store.lock():
            latest = store.load().get('openai') or record            # another Genome may have refreshed while we waited
            if latest.get('api_key'):                                 # or replaced the sign-in with an API key
                return latest['api_key']
            if latest['refresh_token'] != record['refresh_token'] and not expired(latest):
                return latest['access_token']
            updated = refresh(latest, endpoints=endpoints, post=post)
            store.update(openai=updated)
            return updated['access_token']
    except TimeoutError:
        raise SignInError('Another Genome window is renewing the sign-in. Try again in a moment.') from None
