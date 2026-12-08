"""Optional bounded-decision Jev sidecar transport, budget guard, and lifecycle controller.

A Jev answer is a fallible recommendation, never authority. Permissions, tool execution,
revision checks, protected context, and completion verification remain strictly in host code.
"""
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
import re
import select
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit
import uuid

from .decision_contracts import Decision, Envelope, ResultGate, Source
from .decision_policy import (
    MAX_REQUEST,
    MAX_RESPONSE,
    packet as build_catalog_packet,
    relevance_packet as build_relevance_packet,
    validate as validate_catalog_raw,
    validate_relevance as validate_relevance_raw,
)
from .jev import LiveBlocked

SIDE_MODES = frozenset(('off', 'shadow', 'advisory', 'bounded'))
RESULT_STATUSES = frozenset((
    'usable',
    'uncertain',
    'invalid',
    'stale',
    'unavailable',
    'cancelled',
    'budget_blocked',
))
PINNED_MODEL = 'jev-1.14.0'
DEFAULT_BASE_URL = 'https://api.typesafe.ai/v1/systemone'
POLICY_VERSION = 'jev-sidecar-v1'
DATA_SCOPE_FICTIONAL = 'fictional-v1'
MAX_CANDIDATES = 8
MAX_SNIPPETS = 8
MAX_CONTEXT_TOKENS = 8000
MAX_DEADLINE_SECONDS = 1.0
PRICE_PER_MILLION_INPUT_TOKENS = 0.042

_LOOPBACK_HOSTS = frozenset(('127.0.0.1', 'localhost', '::1'))
_TOKEN_SPLIT_RE = re.compile(r'[A-Za-z0-9_]+|[^\sA-Za-z0-9_]')
_MAX_RECORDS = 256


class JevTransportError(RuntimeError):
    """Strict transport/protocol error; never contains secrets or raw user text."""


def _is_prob(value):
    return type(value) in (int, float) and math.isfinite(value) and 0.0 <= value <= 1.0


def _strict_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError('duplicate key')
        out[k] = v
    return out


def _reject_constant(_):
    raise ValueError('non-finite constant')


def _is_loopback(host):
    return isinstance(host, str) and host.strip('[]').lower() in _LOOPBACK_HOSTS


def conservative_token_estimate(payload_or_bytes):
    """Conservative upper-bound token estimate for pre-dispatch 8K context & budget gating.

    Intentionally over-estimates relative to typical BPE tokenizers so live dispatch is
    blocked before approaching vendor or budget ceilings.
    """
    if isinstance(payload_or_bytes, (bytes, bytearray)):
        raw_bytes = bytes(payload_or_bytes)
        text = raw_bytes.decode('utf-8', errors='replace')
    else:
        text = json.dumps(payload_or_bytes, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        raw_bytes = text.encode('utf-8')
    if not raw_bytes:
        return 1
    pieces = len(_TOKEN_SPLIT_RE.findall(text))
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    byte_bound = math.ceil(len(raw_bytes) / 2.5)
    return max(pieces + non_ascii, byte_bound) + 32


@dataclass(frozen=True)
class SidecarThresholds:
    """Dev-calibrated per-question thresholds (gs-jev-pilot-v1, jev-1.14.0, 2026-11-25); never multiplied."""
    choice_confidence: float = 0.65
    applicability: float = 0.90
    relevance: float = 0.95

    def __post_init__(self):
        for val in (self.choice_confidence, self.applicability, self.relevance):
            if not _is_prob(val):
                raise ValueError('thresholds must be finite floats in [0, 1]')


CALIBRATED_PILOT_THRESHOLDS = SidecarThresholds(
    choice_confidence=0.65,
    applicability=0.90,
    relevance=0.95,
)


@dataclass(frozen=True)
class SidecarEnvelope:
    decision_id: str
    project_id: str
    session_id: str
    turn_id: str
    task_revision: int
    constraint_revision: int
    catalog_revision: int
    packet_digest: str
    policy_version: str
    policy_hash: str
    candidates: tuple
    sources: tuple
    model: str
    deadline: float
    mode: str
    data_scope: str
    kind: str
    generation: int

    def __post_init__(self):
        if self.mode not in SIDE_MODES or self.model != PINNED_MODEL or self.kind not in ('catalog', 'relevance'):
            raise ValueError('invalid sidecar envelope')
        if type(self.candidates) is not tuple or not 1 <= len(self.candidates) <= MAX_CANDIDATES:
            raise ValueError('invalid candidates')
        if len(set(self.candidates)) != len(self.candidates) or not all(type(x) is str and x for x in self.candidates):
            raise ValueError('invalid candidate ids')
        if type(self.sources) is not tuple or not all(type(s) is Source for s in self.sources):
            raise ValueError('invalid sources')
        if type(self.deadline) not in (int, float) or not 0 < self.deadline <= MAX_DEADLINE_SECONDS:
            raise ValueError('invalid deadline')
        if any(type(x) is not int or x < 0 for x in (self.task_revision, self.constraint_revision, self.catalog_revision, self.generation)):
            raise ValueError('invalid revisions')

    def to_shadow_envelope(self):
        """Convert to decision_contracts.Envelope for pure validator & ledger interoperability."""
        return Envelope(
            decision_id=self.decision_id,
            project_id=self.project_id,
            session_id=self.session_id,
            turn_id=self.turn_id,
            task_revision=self.task_revision,
            constraint_revision=self.constraint_revision,
            packet_digest=self.packet_digest,
            policy_version=self.policy_version,
            policy_hash=self.policy_hash,
            candidates=self.candidates,
            catalog_revision=self.catalog_revision,
            sources=self.sources,
            model=self.model,
            deadline=self.deadline,
            mode='shadow',
            data_scope=DATA_SCOPE_FICTIONAL,
            kind=self.kind,
        )

    def digest(self):
        raw = json.dumps([
            self.decision_id,
            self.project_id,
            self.session_id,
            self.turn_id,
            self.task_revision,
            self.constraint_revision,
            self.catalog_revision,
            self.packet_digest,
            self.policy_version,
            self.policy_hash,
            list(self.candidates),
            self.model,
            self.mode,
            self.data_scope,
            self.kind,
            self.generation,
        ], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class SidecarResult:
    """Immutable sidecar outcome. Carries zero permission tokens, commands, or callables."""
    status: str
    kind: str
    mode: str
    decision_id: str
    envelope_digest: str
    model: str = PINNED_MODEL
    distribution: tuple = ()
    confidence: float = 0.0
    applicability: float = 0.0
    relevance: tuple = ()
    recommendation: object = None
    ordered_snippet_ids: tuple = ()
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_ms: int = 0
    reason: str = ''

    def __post_init__(self):
        if self.status not in RESULT_STATUSES or self.kind not in ('catalog', 'relevance') or self.mode not in SIDE_MODES:
            raise ValueError('invalid sidecar result metadata')
        if not _is_prob(self.confidence) or not _is_prob(self.applicability):
            raise ValueError('invalid probability value')
        if type(self.distribution) is not tuple or not all(
            type(x) is tuple and len(x) == 2 and type(x[0]) is str and _is_prob(x[1]) for x in self.distribution
        ):
            raise ValueError('invalid distribution')
        if type(self.relevance) is not tuple or not all(
            type(x) is tuple and len(x) == 2 and type(x[0]) is str and _is_prob(x[1]) for x in self.relevance
        ):
            raise ValueError('invalid relevance')
        if self.recommendation is not None:
            if self.status != 'usable' or self.kind != 'catalog' or self.mode not in ('advisory', 'bounded'):
                raise ValueError('recommendation forbidden in this status/mode')
            if type(self.recommendation) is not str or self.recommendation not in {k for k, _ in self.distribution}:
                raise ValueError('recommendation must be an eligible candidate id')
        if self.ordered_snippet_ids:
            if self.status != 'usable' or self.kind != 'relevance' or self.mode != 'bounded':
                raise ValueError('ordered_snippet_ids forbidden in this status/mode')
            if type(self.ordered_snippet_ids) is not tuple or not all(type(x) is str for x in self.ordered_snippet_ids):
                raise ValueError('invalid ordered_snippet_ids')
            if set(self.ordered_snippet_ids) != {k for k, _ in self.relevance} or len(self.ordered_snippet_ids) != len(self.relevance):
                raise ValueError('ordered_snippet_ids must be an exact permutation of relevance ids')
        if any(type(x) is not int or x < 0 for x in (self.input_tokens, self.output_tokens, self.elapsed_ms)):
            raise ValueError('invalid counters')


class TokenBudgetGuard:
    """Thread-safe conservative token accounting & reservation guard.

    Unknown billed attempts (e.g., timeout/disconnect after send) remain conservatively
    reserved until explicitly reconciled.
    """

    def __init__(
        self,
        *,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
        max_total_tokens: int = 1_000_000,
        max_cost_usd: float | None = None,
        rate_per_million: float = PRICE_PER_MILLION_INPUT_TOKENS,
        token_estimator=conservative_token_estimate,
    ):
        if type(max_context_tokens) is not int or not 1 <= max_context_tokens <= MAX_CONTEXT_TOKENS:
            raise ValueError('invalid max_context_tokens')
        if type(max_total_tokens) is not int or max_total_tokens < 1:
            raise ValueError('invalid max_total_tokens')
        if max_cost_usd is not None and (type(max_cost_usd) not in (int, float) or not math.isfinite(max_cost_usd) or max_cost_usd < 0):
            raise ValueError('invalid max_cost_usd')
        if type(rate_per_million) not in (int, float) or not math.isfinite(rate_per_million) or rate_per_million < 0:
            raise ValueError('invalid rate_per_million')
        self.max_context_tokens = max_context_tokens
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = max_cost_usd
        self.rate_per_million = float(rate_per_million)
        self._estimator = token_estimator
        self._lock = threading.Lock()
        self._used_tokens = 0
        self._active: dict[str, tuple[int, bool]] = {}  # reservation_id -> (estimated_tokens, unknown_billed)

    def estimate_tokens(self, payload_or_bytes):
        if self._estimator is None or not callable(self._estimator):
            return None
        try:
            est = self._estimator(payload_or_bytes)
        except Exception:
            return None
        if type(est) is not int or est <= 0:
            return None
        return est

    def reserve(self, payload_or_bytes, *, decision_id: str = ''):
        est = self.estimate_tokens(payload_or_bytes)
        if est is None:
            return False, 'missing_token_estimator'
        if est > self.max_context_tokens:
            return False, 'context_limit_exceeded'
        with self._lock:
            reserved_now = sum(tokens for tokens, _ in self._active.values())
            projected_total = self._used_tokens + reserved_now + est
            if projected_total > self.max_total_tokens:
                return False, 'budget_exhausted'
            if self.max_cost_usd is not None:
                projected_cost = (projected_total / 1_000_000.0) * self.rate_per_million
                if projected_cost > self.max_cost_usd:
                    return False, 'cost_budget_exhausted'
            res_id = decision_id or ('res-' + uuid.uuid4().hex[:12])
            while res_id in self._active:
                res_id = res_id + '-' + uuid.uuid4().hex[:4]
            self._active[res_id] = (est, False)
            return True, res_id

    def reconcile(self, reservation_id: str, actual_input_tokens: int):
        if type(actual_input_tokens) is not int or actual_input_tokens < 0:
            raise ValueError('invalid actual_input_tokens')
        with self._lock:
            if reservation_id in self._active:
                del self._active[reservation_id]
            self._used_tokens += actual_input_tokens

    def release_unbilled(self, reservation_id: str):
        """Release reservation ONLY when request was never dispatched over the network."""
        with self._lock:
            entry = self._active.get(reservation_id)
            if entry is not None and not entry[1]:
                del self._active[reservation_id]

    def mark_unknown_billed(self, reservation_id: str):
        """Keep conservatively reserved until explicitly reconciled."""
        with self._lock:
            entry = self._active.get(reservation_id)
            if entry is not None:
                self._active[reservation_id] = (entry[0], True)

    def snapshot(self):
        with self._lock:
            reserved = sum(tokens for tokens, _ in self._active.values())
            unknown = sum(tokens for tokens, unk in self._active.values() if unk)
            total_committed = self._used_tokens + reserved
            return {
                'used_tokens': self._used_tokens,
                'reserved_tokens': reserved,
                'unknown_billed_tokens': unknown,
                'remaining_tokens': max(0, self.max_total_tokens - total_committed),
                'estimated_cost_usd': (total_committed / 1_000_000.0) * self.rate_per_million,
                'max_total_tokens': self.max_total_tokens,
                'max_context_tokens': self.max_context_tokens,
            }


def read_dotenv_key(path, key_name: str = 'TYPESAFE_API_KEY') -> str | None:
    """Read a single key from a local .env file without logging or exposing other entries."""
    from pathlib import Path
    target = Path(path)
    if not target.is_file():
        return None
    try:
        lines = target.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[7:].strip()
        if '=' not in line:
            continue
        k, v = line.split('=', 1)
        if k.strip() != key_name:
            continue
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if not val or any(c in val for c in ('\r', '\n', '\x00')):
            return None
        return val
    return None


class JevHTTPTransport:
    """Stdlib HTTP/HTTPS client pinned to jev-1.14.0 with strict caps, zero retries, and dedicated auth."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        store=None,
        model: str = PINNED_MODEL,
        allow_live: bool = False,
        require_auth: bool = True,
        ssl_context: ssl.SSLContext | None = None,
    ):
        if model != PINNED_MODEL:
            raise ValueError(f'model must be pinned to {PINNED_MODEL}')
        parsed = urlsplit(base_url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname:
            raise ValueError('invalid base_url')
        is_loop = _is_loopback(parsed.hostname)
        if not is_loop and parsed.scheme != 'https':
            raise ValueError('non-loopback transport requires https')
        if not is_loop and not require_auth:
            raise ValueError('non-loopback transport requires authentication')
        self.base_url = base_url
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == 'https' else 80)
        self._path = parsed.path or '/v1/systemone'
        if parsed.query:
            self._path = f'{self._path}?{parsed.query}'
        self._is_loopback = is_loop
        self._allow_live = bool(allow_live)
        self._require_auth = bool(require_auth)
        self._store = store
        self.model = model
        self._ssl_context = ssl_context

    @property
    def allow_live(self) -> bool:
        return self._allow_live

    def set_allow_live(self, enabled: bool) -> bool:
        self._allow_live = bool(enabled)
        return self._allow_live

    def __repr__(self):
        return f'JevHTTPTransport(host={self._host!r}, port={self._port!r}, model={self.model!r}, allow_live={self._allow_live!r})'

    def _get_api_key(self):
        if self._store is None:
            if self._require_auth:
                raise JevTransportError('missing_typesafe_credential')
            return None
        try:
            data = self._store() if callable(self._store) else self._store.load()
        except Exception as exc:
            raise JevTransportError('credential_store_error') from exc
        if not isinstance(data, dict):
            raise JevTransportError('missing_typesafe_credential')
        ts = data.get('typesafe')
        key = ts.get('api_key') if isinstance(ts, dict) else None
        if type(key) is not str or not key.strip():
            if self._require_auth:
                raise JevTransportError('missing_typesafe_credential')
            return None
        if any(c in key for c in ('\r', '\n', '\x00')):
            raise JevTransportError('invalid_typesafe_credential')
        return key.strip()

    def request(self, payload, timeout: float, cancelled: threading.Event):
        if not self._is_loopback and not self._allow_live:
            raise LiveBlocked('live TypeSafe dispatch requires explicit allow_live=True')
        if type(timeout) not in (int, float) or not 0 < timeout <= MAX_DEADLINE_SECONDS:
            raise ValueError('invalid deadline')
        if not isinstance(payload, dict) or payload.get('model') != PINNED_MODEL:
            raise ValueError(f'payload model must be pinned to {PINNED_MODEL}')

        start = time.monotonic()
        end = start + float(timeout)

        def remaining():
            if cancelled.is_set():
                raise InterruptedError('cancelled')
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError('deadline')
            return left

        remaining()
        api_key = self._get_api_key()
        remaining()
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        remaining()
        if len(body) > MAX_REQUEST:
            raise ValueError('request size exceeds 64 KiB cap')

        headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'Connection': 'close',
            'Content-Length': str(len(body)),
        }
        if api_key is not None:
            headers['Authorization'] = f'Bearer {api_key}'

        conn = None
        try:
            class _UnbufferedHTTPResponse(http.client.HTTPResponse):
                def __init__(self, sock_obj, debuglevel=0, method=None, url=None):
                    super().__init__(sock_obj, debuglevel=debuglevel, method=method, url=url)
                    self.fp.close()
                    self.fp = sock_obj.makefile('rb', buffering=0)

            def _make_conn():
                if self._scheme == 'https':
                    ctx = self._ssl_context or ssl.create_default_context()
                    c = http.client.HTTPSConnection(self._host, self._port, timeout=remaining(), context=ctx)
                else:
                    c = http.client.HTTPConnection(self._host, self._port, timeout=remaining())
                c.response_class = _UnbufferedHTTPResponse
                return c

            # Retry ONLY proven-unsent TCP/TLS handshake resets (before any HTTP bytes are written).
            max_connect_attempts = 6 if not self._is_loopback else 1
            for connect_attempt in range(max_connect_attempts):
                conn = _make_conn()
                try:
                    conn.connect()
                    break
                except (ConnectionResetError, ssl.SSLEOFError):
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                    if connect_attempt + 1 >= max_connect_attempts or remaining() <= 0.05:
                        raise
                    cancelled.wait(timeout=min(0.02, max(0.0, remaining() - 0.02)))
                    remaining()
            remaining()
            conn.putrequest('POST', self._path, skip_accept_encoding=True)
            for h_name, h_val in headers.items():
                conn.putheader(h_name, h_val)
            conn.endheaders(body)

            def _wait_readable(s):
                if s is None or s.fileno() == -1:
                    return
                if isinstance(s, ssl.SSLSocket) and s.pending() > 0:
                    return
                while True:
                    wait = min(remaining(), 0.05)
                    ready, _, _ = select.select([s], [], [], wait)
                    if ready:
                        return

            # Poll for header arrival so cancellation interrupts stalled servers without poisoning SocketIO.
            sock = conn.sock
            _wait_readable(sock)
            if sock is not None:
                sock.settimeout(remaining())

            resp = conn.getresponse()
            remaining()

            if 300 <= resp.status < 400:
                raise JevTransportError(f'http_redirect_{resp.status}')
            if resp.status != 200:
                raise JevTransportError(f'http_{resp.status}')

            cl_headers = resp.headers.get_all('Content-Length') or []
            te_headers = resp.headers.get_all('Transfer-Encoding') or []
            if len(cl_headers) > 1:
                raise JevTransportError('duplicate_content_length')
            if cl_headers and te_headers:
                raise JevTransportError('ambiguous_framing')

            expected_length = None
            if cl_headers:
                raw_cl = cl_headers[0].strip()
                if not raw_cl.isdigit():
                    raise JevTransportError('invalid_content_length')
                expected_length = int(raw_cl)
                if expected_length > MAX_RESPONSE:
                    raise JevTransportError('response_too_large')

            data = bytearray()
            raw_sock = sock
            while True:
                remaining()
                if expected_length is not None:
                    to_read = expected_length - len(data)
                    if to_read <= 0:
                        break
                    chunk_cap = min(4096, to_read)
                else:
                    chunk_cap = min(4096, (MAX_RESPONSE + 1) - len(data))
                    if chunk_cap <= 0:
                        raise JevTransportError('response_too_large')
                _wait_readable(raw_sock)
                if raw_sock is not None and raw_sock.fileno() != -1:
                    raw_sock.settimeout(remaining())
                chunk = resp.read(chunk_cap)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > MAX_RESPONSE:
                    raise JevTransportError('response_too_large')

            remaining()
            if expected_length is not None and len(data) != expected_length:
                raise JevTransportError('partial_response')
            return bytes(data)
        except (InterruptedError, TimeoutError, LiveBlocked, JevTransportError, ValueError):
            raise
        except (http.client.HTTPException, ssl.SSLError, OSError) as exc:
            raise JevTransportError('transport_io_error') from exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


_LIVE_PROB_SUM_TOL = 0.02
_LIVE_CONFIDENCE_TOL = 0.02


def _validate_rounded_catalog(shadow_env: Envelope, raw: bytes) -> Decision | None:
    """Validate a TypeSafe catalog response allowing 2-decimal API rounding on probabilities/confidence.

    Preserves every structural, strict-JSON, duplicate-key, model, usage, probability-range,
    and unique-winner check from `decision_policy.validate`, relaxing only sum/confidence
    rounding tolerance to match live `jev-1.14.0` 2-decimal serialization.
    """
    try:
        if shadow_env.kind != 'catalog' or len(shadow_env.candidates) < 2:
            return None
        if type(raw) is not bytes or len(raw) > MAX_RESPONSE:
            return None
        x = json.loads(raw.decode('utf-8'), object_pairs_hook=_strict_pairs, parse_constant=_reject_constant)
        if type(x) is not dict or set(x) != {'model', 'answers', 'usage'} or x['model'] != shadow_env.model:
            return None
        answers, usage = x['answers'], x['usage']
        if type(answers) is not dict or set(answers) != {'choice', 'applicable'}:
            return None
        if type(usage) is not dict or set(usage) != {'input_tokens', 'output_tokens'}:
            return None
        if any(type(v) is not int or not 0 <= v <= 2**63 - 1 for v in usage.values()):
            return None
        choice, app = answers['choice'], answers['applicable']
        if (
            type(choice) is not dict
            or set(choice) != {'type', 'choice', 'probabilities', 'confidence'}
            or type(app) is not dict
            or set(app) != {'type', 'noul'}
            or choice['type'] != 'choice'
            or app['type'] != 'noul'
        ):
            return None
        dist = choice['probabilities']
        if (
            type(dist) is not dict
            or set(dist) != set(shadow_env.candidates)
            or any(not _is_prob(v) for v in dist.values())
            or abs(sum(dist.values()) - 1.0) > _LIVE_PROB_SUM_TOL
        ):
            return None
        if not _is_prob(choice['confidence']) or not _is_prob(app['noul']):
            return None
        top = max(dist.values())
        if list(dist.values()).count(top) != 1 or choice['choice'] not in dist or dist[choice['choice']] != top:
            return None
        expected_conf = (top - 1.0 / len(dist)) / (1.0 - 1.0 / len(dist))
        if abs(choice['confidence'] - expected_conf) > _LIVE_CONFIDENCE_TOL:
            return None
        return Decision(
            'uncertain',
            tuple((key, float(dist[key])) for key in shadow_env.candidates),
            float(choice['confidence']),
            float(app['noul']),
            selected_index=shadow_env.candidates.index(choice['choice']),
            input_tokens=usage['input_tokens'],
            output_tokens=usage['output_tokens'],
        )
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeError, RecursionError):
        return None


def _detect_valid_tie(shadow_env: Envelope, raw: bytes):
    """Return (distribution, confidence, applicability, in_tok, out_tok) if raw is a valid tie, else None."""
    try:
        if shadow_env.kind != 'catalog' or len(shadow_env.candidates) < 2:
            return None
        if type(raw) is not bytes or len(raw) > MAX_RESPONSE:
            return None
        x = json.loads(raw.decode('utf-8'), object_pairs_hook=_strict_pairs, parse_constant=_reject_constant)
        if type(x) is not dict or set(x) != {'model', 'answers', 'usage'} or x['model'] != shadow_env.model:
            return None
        answers, usage = x['answers'], x['usage']
        if type(answers) is not dict or set(answers) != {'choice', 'applicable'}:
            return None
        if type(usage) is not dict or set(usage) != {'input_tokens', 'output_tokens'}:
            return None
        if any(type(v) is not int or not 0 <= v <= 2**63 - 1 for v in usage.values()):
            return None
        choice, app = answers['choice'], answers['applicable']
        if (
            type(choice) is not dict
            or set(choice) != {'type', 'choice', 'probabilities', 'confidence'}
            or type(app) is not dict
            or set(app) != {'type', 'noul'}
            or choice['type'] != 'choice'
            or app['type'] != 'noul'
        ):
            return None
        dist = choice['probabilities']
        if (
            type(dist) is not dict
            or set(dist) != set(shadow_env.candidates)
            or any(not _is_prob(v) for v in dist.values())
            or abs(sum(dist.values()) - 1.0) > _LIVE_PROB_SUM_TOL
        ):
            return None
        if not _is_prob(choice['confidence']) or not _is_prob(app['noul']):
            return None
        top = max(dist.values())
        if list(dist.values()).count(top) < 2:
            return None
        if choice['choice'] not in dist or dist[choice['choice']] != top:
            return None
        expected_conf = (top - 1.0 / len(dist)) / (1.0 - 1.0 / len(dist))
        if abs(choice['confidence'] - expected_conf) > _LIVE_CONFIDENCE_TOL:
            return None
        ordered = tuple((k, dist[k]) for k in shadow_env.candidates)
        return ordered, float(choice['confidence']), float(app['noul']), usage['input_tokens'], usage['output_tokens']
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeError, RecursionError):
        return None


def _policy_hash(policy_version: str, thresholds: SidecarThresholds):
    blob = json.dumps({
        'policy_version': policy_version,
        'choice_confidence': thresholds.choice_confidence,
        'applicability': thresholds.applicability,
        'relevance': thresholds.relevance,
    }, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()


def format_advisory_block(result: SidecarResult | None) -> str:
    """Return a clearly labeled non-authoritative text block for advisory/bounded catalog results."""
    if (
        result is None
        or not isinstance(result, SidecarResult)
        or result.status != 'usable'
        or result.kind != 'catalog'
        or result.mode not in ('advisory', 'bounded')
        or not isinstance(result.recommendation, str)
        or not result.recommendation
    ):
        return ''
    safe_id = re.sub(r'[\r\n\t\x00-\x1f\x7f]+', ' ', result.recommendation).strip()
    if not safe_id:
        return ''
    return (
        '[ADVISORY ONLY - NON-AUTHORITATIVE SIDECAR SUGGESTION]\n'
        f'Suggested catalog entry: {safe_id} '
        f'(model={result.model}, confidence={result.confidence:.2f}, applicability={result.applicability:.2f})\n'
        'This suggestion carries no authority, does not grant permissions or launch tools/agents, and may be ignored.'
    )


def reorder_optional_snippets(snippets, result: SidecarResult | None, *, protected_ids=()):
    """Reorder optional snippets in bounded mode without ever dropping or demoting protected snippets."""
    items = list(snippets)
    if (
        result is None
        or not isinstance(result, SidecarResult)
        or result.status != 'usable'
        or result.kind != 'relevance'
        or result.mode != 'bounded'
        or not result.ordered_snippet_ids
    ):
        return items

    by_id = {}
    for item in items:
        item_id = item['id'] if isinstance(item, dict) else item[0]
        by_id[item_id] = item
    if set(by_id) != set(result.ordered_snippet_ids) or len(by_id) != len(items):
        return items

    protected_set = set(protected_ids)
    protected_ordered = [item for item in items if (item['id'] if isinstance(item, dict) else item[0]) in protected_set]
    optional_ordered = [by_id[sid] for sid in result.ordered_snippet_ids if sid not in protected_set]
    return protected_ordered + optional_ordered


class JevSidecar:
    """Session-scoped Jev bounded-decision sidecar with lifecycle invalidation and kill switch."""

    def __init__(
        self,
        *,
        mode: str = 'off',
        transport=None,
        ledger=None,
        budget: TokenBudgetGuard | None = None,
        thresholds: SidecarThresholds | None = None,
        model: str = PINNED_MODEL,
        deadline: float = MAX_DEADLINE_SECONDS,
        data_scope: str = DATA_SCOPE_FICTIONAL,
        policy_version: str = POLICY_VERSION,
        project_id: str = 'default',
        session_id: str = 'default',
    ):
        self._lock = threading.Lock()
        self._in_flight_lock = threading.Lock()
        self._diagnostic = ''
        self._killed = False
        if type(mode) is not str or mode not in SIDE_MODES:
            self._mode = 'off'
            self._diagnostic = f'unknown_mode:{mode!r}'
        elif model != PINNED_MODEL:
            self._mode = 'off'
            self._diagnostic = f'unsupported_model:{model!r}'
        elif type(deadline) not in (int, float) or not 0 < deadline <= MAX_DEADLINE_SECONDS:
            self._mode = 'off'
            self._diagnostic = f'invalid_deadline:{deadline!r}'
        else:
            self._mode = mode

        self._transport = transport
        self._ledger = ledger
        self._budget = budget or TokenBudgetGuard()
        self._thresholds = thresholds or SidecarThresholds()
        self._model = PINNED_MODEL
        self._deadline = float(deadline) if (type(deadline) in (int, float) and 0 < deadline <= MAX_DEADLINE_SECONDS) else MAX_DEADLINE_SECONDS
        self._data_scope = data_scope if (type(data_scope) is str and data_scope) else DATA_SCOPE_FICTIONAL
        self._policy_version = policy_version if (type(policy_version) is str and policy_version) else POLICY_VERSION
        self._policy_hash = _policy_hash(self._policy_version, self._thresholds)
        self._project_id = project_id
        self._session_id = session_id

        self._generation = 0
        self._task_revision = 0
        self._constraint_revision = 0
        self._catalog_revision = 0
        self._active_cancel: threading.Event | None = None
        self._pending_gates: dict[str, tuple[ResultGate, SidecarEnvelope]] = {}
        self._records: list[dict] = []

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def diagnostic(self) -> str:
        with self._lock:
            return self._diagnostic

    @property
    def killed(self) -> bool:
        with self._lock:
            return self._killed

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def budget(self) -> TokenBudgetGuard:
        return self._budget

    def records(self) -> tuple:
        with self._lock:
            return tuple(self._records)

    def format_advisory_block(self, result: SidecarResult | None) -> str:
        return format_advisory_block(result)

    def invalidate(self, reason: str = 'lifecycle') -> int:
        """Invalidate pending and in-flight results on amendment, compact, rewind, fork, or config change."""
        with self._lock:
            self._generation += 1
            gen = self._generation
            if self._active_cancel is not None:
                self._active_cancel.set()
            for gate, _ in self._pending_gates.values():
                gate.cancel()
            self._pending_gates.clear()
            self._append_record({
                'event': 'invalidate',
                'reason': str(reason)[:64],
                'generation': gen,
            })
            return gen

    def bump_revisions(self, *, task: bool = False, constraint: bool = False, catalog: bool = False, reason: str = 'revision') -> int:
        with self._lock:
            if task:
                self._task_revision += 1
            if constraint:
                self._constraint_revision += 1
            if catalog:
                self._catalog_revision += 1
        return self.invalidate(reason)

    @property
    def model(self) -> str:
        return self._model

    @property
    def transport(self):
        return self._transport

    def set_mode(self, mode: str) -> str:
        """Change sidecar mode cleanly, invalidating pending results. Refuses re-enable after kill switch."""
        if mode not in SIDE_MODES:
            raise ValueError(f'Unknown sidecar mode: {mode!r}')
        with self._lock:
            if self._killed and mode != 'off':
                raise ValueError('Sidecar was disabled by kill switch; start a new session to re-enable')
            self._mode = mode
            self._diagnostic = '' if mode != 'off' else self._diagnostic
        self.invalidate('mode_change')
        return self._mode

    def kill_switch(self, reason: str = 'kill_switch') -> None:
        """Immediately disable sidecar, cancel pending work, ignore late responses, preserve records."""
        with self._lock:
            self._mode = 'off'
            self._killed = True
            self._diagnostic = f'killed:{str(reason)[:64]}'
            if self._transport is not None and hasattr(self._transport, 'set_allow_live'):
                self._transport.set_allow_live(False)
            self._generation += 1
            if self._active_cancel is not None:
                self._active_cancel.set()
            for gate, _ in self._pending_gates.values():
                gate.cancel()
            self._pending_gates.clear()
            self._append_record({
                'event': 'kill_switch',
                'reason': str(reason)[:64],
                'generation': self._generation,
            })

    def _append_record(self, entry: dict):
        # Caller holds self._lock. Metadata only; bounded ring buffer.
        self._records.append(entry)
        if len(self._records) > _MAX_RECORDS:
            del self._records[0]

    def _record_ledger_attempt(self, status: str, elapsed_ms: int):
        if self._ledger is None:
            return True
        ledger_status = 'uncertain' if status == 'usable' else status
        try:
            self._ledger.record(ledger_status, min(60000, max(0, int(elapsed_ms))))
            return True
        except Exception:
            return False

    def _record_ledger_decision(self, shadow_env: Envelope, decision, elapsed_ms: int):
        if self._ledger is None or not hasattr(self._ledger, 'record_decision'):
            return
        try:
            if decision.status == 'uncertain':
                self._ledger.record_decision(shadow_env, decision, min(60000, max(0, int(elapsed_ms))))
        except Exception:
            pass

    def _snapshot_state(self, task_rev, constraint_rev, catalog_rev):
        with self._lock:
            return (
                self._mode,
                self._killed,
                self._generation,
                self._task_revision if task_rev is None else task_rev,
                self._constraint_revision if constraint_rev is None else constraint_rev,
                self._catalog_revision if catalog_rev is None else catalog_rev,
            )

    def _still_fresh(self, expected_gen, expected_task_rev, expected_constraint_rev, expected_catalog_rev, cancel_event):
        with self._lock:
            if self._killed or self._mode == 'off' or cancel_event.is_set():
                return False
            if self._generation != expected_gen:
                return False
            if expected_task_rev < self._task_revision or expected_constraint_rev < self._constraint_revision or expected_catalog_rev < self._catalog_revision:
                return False
            return True

    def _register_gate(self, env: SidecarEnvelope):
        gate = ResultGate(env)
        with self._lock:
            self._pending_gates[env.decision_id] = (gate, env)
            if len(self._pending_gates) > 64:
                oldest = next(iter(self._pending_gates))
                old_gate, _ = self._pending_gates.pop(oldest)
                old_gate.cancel()

    def consume(
        self,
        result: SidecarResult | None,
        *,
        task_revision: int | None = None,
        constraint_revision: int | None = None,
        catalog_revision: int | None = None,
    ) -> SidecarResult | None:
        """Consume a usable result at most once, verifying live generation and revisions."""
        if result is None:
            return None
        if result.status != 'usable':
            return result
        with self._lock:
            if self._killed or self._mode == 'off':
                return SidecarResult(
                    status='stale',
                    kind=result.kind,
                    mode=self._mode,
                    decision_id=result.decision_id,
                    envelope_digest=result.envelope_digest,
                    reason='killed_or_off',
                )
            entry = self._pending_gates.pop(result.decision_id, None)
            if entry is None:
                return SidecarResult(
                    status='stale',
                    kind=result.kind,
                    mode=self._mode,
                    decision_id=result.decision_id,
                    envelope_digest=result.envelope_digest,
                    reason='stale_or_consumed',
                )
            gate, env = entry
            cur_task = self._task_revision if task_revision is None else task_revision
            cur_constraint = self._constraint_revision if constraint_revision is None else constraint_revision
            cur_catalog = self._catalog_revision if catalog_revision is None else catalog_revision
            fresh = (
                env.generation == self._generation
                and env.task_revision == cur_task
                and env.constraint_revision == cur_constraint
                and env.catalog_revision == cur_catalog
                and env.digest() == result.envelope_digest
            )
            if not fresh or not gate.consume(env):
                gate.cancel()
                return SidecarResult(
                    status='stale',
                    kind=result.kind,
                    mode=self._mode,
                    decision_id=result.decision_id,
                    envelope_digest=result.envelope_digest,
                    reason='stale_revision',
                )
            return result

    def recommend_catalog(
        self,
        task: str,
        candidates,
        *,
        turn_id: str = 'turn-0',
        task_revision: int | None = None,
        constraint_revision: int | None = None,
        catalog_revision: int | None = None,
        explicit_command: bool = False,
        multi_intent: bool = False,
    ) -> SidecarResult | None:
        mode, killed, gen, t_rev, c_rev, cat_rev = self._snapshot_state(task_revision, constraint_revision, catalog_revision)
        if mode == 'off' or killed:
            return None
        if explicit_command or multi_intent:
            return None

        start = time.monotonic()
        decision_id = 'cat-' + uuid.uuid4().hex[:12]

        # Validate candidate shortlist bounds & types before touching transport.
        try:
            cand_tuple = tuple((str(k), str(v)) if (isinstance(item, tuple) and len(item) == 2 and type(item[0]) is str and type(item[1]) is str) else (_ for _ in ()).throw(ValueError()) for item in candidates for k, v in (item,))
        except Exception:
            cand_tuple = ()
        if (
            type(task) is not str
            or not 2 <= len(cand_tuple) <= MAX_CANDIDATES
            or len({k for k, _ in cand_tuple}) != len(cand_tuple)
            or any(not k for k, _ in cand_tuple)
        ):
            return self._finish_local_error('invalid', 'catalog', mode, decision_id, 'invalid_candidates', start)

        if self._transport is None:
            return self._finish_local_error('unavailable', 'catalog', mode, decision_id, 'no_transport', start)

        # Enforce max 1 in-flight request per session.
        if not self._in_flight_lock.acquire(blocking=False):
            return self._finish_local_error('unavailable', 'catalog', mode, decision_id, 'concurrency_limit', start)

        cancel_event = threading.Event()
        reservation_id = None
        dispatched = False
        try:
            with self._lock:
                self._active_cancel = cancel_event

            cand_ids = tuple(k for k, _ in cand_tuple)
            dummy_env = SidecarEnvelope(
                decision_id=decision_id,
                project_id=self._project_id,
                session_id=self._session_id,
                turn_id=turn_id,
                task_revision=t_rev,
                constraint_revision=c_rev,
                catalog_revision=cat_rev,
                packet_digest='0' * 64,
                policy_version=self._policy_version,
                policy_hash=self._policy_hash,
                candidates=cand_ids,
                sources=(),
                model=self._model,
                deadline=self._deadline,
                mode=mode,
                data_scope=self._data_scope,
                kind='catalog',
                generation=gen,
            )
            try:
                payload = build_catalog_packet(dummy_env.to_shadow_envelope(), task, cand_tuple)
                raw_packet = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
            except (ValueError, TypeError):
                return self._finish_local_error('invalid', 'catalog', mode, decision_id, 'packet_build_failed', start)

            packet_digest = hashlib.sha256(raw_packet).hexdigest()
            env = SidecarEnvelope(
                decision_id=decision_id,
                project_id=self._project_id,
                session_id=self._session_id,
                turn_id=turn_id,
                task_revision=t_rev,
                constraint_revision=c_rev,
                catalog_revision=cat_rev,
                packet_digest=packet_digest,
                policy_version=self._policy_version,
                policy_hash=self._policy_hash,
                candidates=cand_ids,
                sources=(),
                model=self._model,
                deadline=self._deadline,
                mode=mode,
                data_scope=self._data_scope,
                kind='catalog',
                generation=gen,
            )
            env_digest = env.digest()
            shadow_env = env.to_shadow_envelope()

            ok_budget, res_or_reason = self._budget.reserve(raw_packet, decision_id=decision_id)
            if not ok_budget:
                return self._finish_local_error('budget_blocked', 'catalog', mode, decision_id, res_or_reason, start, env_digest=env_digest)
            reservation_id = res_or_reason

            if not self._record_ledger_attempt('pending', 0):
                self._budget.release_unbilled(reservation_id)
                reservation_id = None
                return self._finish_local_error('unavailable', 'catalog', mode, decision_id, 'ledger_failed', start, env_digest=env_digest)

            if not self._still_fresh(gen, t_rev, c_rev, cat_rev, cancel_event):
                self._budget.release_unbilled(reservation_id)
                reservation_id = None
                return self._finish_local_error('cancelled', 'catalog', mode, decision_id, 'cancelled_before_dispatch', start, env_digest=env_digest)

            remaining = self._deadline - (time.monotonic() - start)
            if remaining <= 0:
                self._budget.release_unbilled(reservation_id)
                reservation_id = None
                return self._finish_local_error('unavailable', 'catalog', mode, decision_id, 'deadline_before_dispatch', start, env_digest=env_digest)

            dispatched = True
            try:
                raw_resp = self._transport.request(payload, remaining, cancel_event)
            except InterruptedError:
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('cancelled', 'catalog', mode, decision_id, 'cancelled', start, env_digest=env_digest)
            except TimeoutError:
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('unavailable', 'catalog', mode, decision_id, 'timeout', start, env_digest=env_digest)
            except LiveBlocked:
                self._budget.release_unbilled(reservation_id)
                return self._finish_local_error('unavailable', 'catalog', mode, decision_id, 'live_blocked', start, env_digest=env_digest)
            except JevTransportError as exc:
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('unavailable', 'catalog', mode, decision_id, str(exc)[:64] or 'transport_error', start, env_digest=env_digest)
            except Exception:
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('unavailable', 'catalog', mode, decision_id, 'transport_error', start, env_digest=env_digest)

            # Validate strict response using decision_policy.validate (+ 2-decimal live rounding & tie handling)
            decision = validate_catalog_raw(shadow_env, raw_resp)
            tie_info = None
            if decision.status == 'invalid':
                rounded = _validate_rounded_catalog(shadow_env, raw_resp)
                if rounded is not None:
                    decision = rounded
                else:
                    tie_info = _detect_valid_tie(shadow_env, raw_resp)
                    if tie_info is None:
                        self._budget.mark_unknown_billed(reservation_id)
                        return self._finish_local_error('invalid', 'catalog', mode, decision_id, 'validation_failed', start, env_digest=env_digest)

            if tie_info is not None:
                dist, conf, app, in_tok, out_tok = tie_info
                chosen_id = None
            else:
                dist = decision.distribution
                conf = float(decision.confidence)
                app = float(decision.applicability)
                in_tok = decision.input_tokens
                out_tok = decision.output_tokens
                chosen_id = cand_ids[decision.selected_index] if decision.selected_index is not None else None

            self._budget.reconcile(reservation_id, in_tok)
            reservation_id = None

            elapsed_ms = min(60000, int((time.monotonic() - start) * 1000))
            if (time.monotonic() - start) > self._deadline:
                return self._finish_local_error('unavailable', 'catalog', mode, decision_id, 'deadline_exceeded', start, env_digest=env_digest)

            if not self._still_fresh(gen, t_rev, c_rev, cat_rev, cancel_event):
                status = 'cancelled' if cancel_event.is_set() else 'stale'
                return self._finish_local_error(status, 'catalog', mode, decision_id, 'stale_after_response', start, env_digest=env_digest)

            # Persist validated metadata/decision to ledger
            if tie_info is None:
                self._record_ledger_decision(shadow_env, decision, elapsed_ms)

            # Apply mode and separate per-question thresholds
            if tie_info is not None:
                res_status, recommendation, reason = 'uncertain', None, 'tie'
            elif mode == 'shadow':
                res_status, recommendation, reason = 'uncertain', None, 'shadow_only'
            elif app < self._thresholds.applicability:
                res_status, recommendation, reason = 'uncertain', None, 'below_applicability_threshold'
            elif conf < self._thresholds.choice_confidence:
                res_status, recommendation, reason = 'uncertain', None, 'below_confidence_threshold'
            else:
                res_status, recommendation, reason = 'usable', chosen_id, 'ok'

            if res_status == 'usable':
                self._register_gate(env)

            result = SidecarResult(
                status=res_status,
                kind='catalog',
                mode=mode,
                decision_id=decision_id,
                envelope_digest=env_digest,
                model=self._model,
                distribution=dist,
                confidence=conf,
                applicability=app,
                recommendation=recommendation,
                input_tokens=in_tok,
                output_tokens=out_tok,
                elapsed_ms=elapsed_ms,
                reason=reason,
            )
            self._record_ledger_attempt(res_status, elapsed_ms)
            with self._lock:
                self._append_record({
                    'event': 'decision',
                    'kind': 'catalog',
                    'mode': mode,
                    'status': res_status,
                    'reason': reason,
                    'confidence': conf,
                    'applicability': app,
                    'input_tokens': in_tok,
                    'elapsed_ms': elapsed_ms,
                })
            return result
        finally:
            if reservation_id is not None and not dispatched:
                self._budget.release_unbilled(reservation_id)
            with self._lock:
                if self._active_cancel is cancel_event:
                    self._active_cancel = None
            self._in_flight_lock.release()

    def rank_context(
        self,
        task: str,
        snippets,
        *,
        protected_ids=(),
        turn_id: str = 'turn-0',
        task_revision: int | None = None,
        constraint_revision: int | None = None,
        catalog_revision: int | None = None,
    ) -> SidecarResult | None:
        mode, killed, gen, t_rev, c_rev, cat_rev = self._snapshot_state(task_revision, constraint_revision, catalog_revision)
        if mode == 'off' or killed:
            return None

        start = time.monotonic()
        decision_id = 'rel-' + uuid.uuid4().hex[:12]

        # Normalize snippets into ((id, text), ...) and (Source, ...)
        norm_pairs = []
        norm_sources = []
        try:
            for item in snippets:
                if isinstance(item, tuple) and len(item) == 3 and type(item[0]) is str and type(item[1]) is str and type(item[2]) is Source:
                    sid, text, src = item
                elif isinstance(item, tuple) and len(item) == 2 and type(item[0]) is str and type(item[1]) is str:
                    sid, text = item
                    src = Source(sid, 1, '1970-01-01', 'host')
                elif isinstance(item, dict) and type(item.get('id')) is str and type(item.get('text')) is str:
                    sid, text = item['id'], item['text']
                    src = Source(
                        sid,
                        int(item.get('revision', 1)),
                        str(item.get('as_of', '1970-01-01')),
                        str(item.get('origin', 'host')),
                    )
                else:
                    raise ValueError('bad snippet')
                if not sid or src.id != sid:
                    raise ValueError('bad snippet id')
                norm_pairs.append((sid, text))
                norm_sources.append(src)
        except Exception:
            return self._finish_local_error('invalid', 'relevance', mode, decision_id, 'invalid_snippets', start)

        if (
            type(task) is not str
            or not 1 <= len(norm_pairs) <= MAX_SNIPPETS
            or len({sid for sid, _ in norm_pairs}) != len(norm_pairs)
        ):
            return self._finish_local_error('invalid', 'relevance', mode, decision_id, 'invalid_snippets', start)

        if self._transport is None:
            return self._finish_local_error('unavailable', 'relevance', mode, decision_id, 'no_transport', start)

        if not self._in_flight_lock.acquire(blocking=False):
            return self._finish_local_error('unavailable', 'relevance', mode, decision_id, 'concurrency_limit', start)

        cancel_event = threading.Event()
        reservation_id = None
        dispatched = False
        try:
            with self._lock:
                self._active_cancel = cancel_event

            snip_tuple = tuple(norm_pairs)
            src_tuple = tuple(norm_sources)
            snip_ids = tuple(sid for sid, _ in snip_tuple)
            dummy_env = SidecarEnvelope(
                decision_id=decision_id,
                project_id=self._project_id,
                session_id=self._session_id,
                turn_id=turn_id,
                task_revision=t_rev,
                constraint_revision=c_rev,
                catalog_revision=cat_rev,
                packet_digest='0' * 64,
                policy_version=self._policy_version,
                policy_hash=self._policy_hash,
                candidates=snip_ids,
                sources=src_tuple,
                model=self._model,
                deadline=self._deadline,
                mode=mode,
                data_scope=self._data_scope,
                kind='relevance',
                generation=gen,
            )
            try:
                payload = build_relevance_packet(dummy_env.to_shadow_envelope(), task, snip_tuple)
                raw_packet = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
            except (ValueError, TypeError):
                return self._finish_local_error('invalid', 'relevance', mode, decision_id, 'packet_build_failed', start)

            packet_digest = hashlib.sha256(raw_packet).hexdigest()
            env = SidecarEnvelope(
                decision_id=decision_id,
                project_id=self._project_id,
                session_id=self._session_id,
                turn_id=turn_id,
                task_revision=t_rev,
                constraint_revision=c_rev,
                catalog_revision=cat_rev,
                packet_digest=packet_digest,
                policy_version=self._policy_version,
                policy_hash=self._policy_hash,
                candidates=snip_ids,
                sources=src_tuple,
                model=self._model,
                deadline=self._deadline,
                mode=mode,
                data_scope=self._data_scope,
                kind='relevance',
                generation=gen,
            )
            env_digest = env.digest()
            shadow_env = env.to_shadow_envelope()

            ok_budget, res_or_reason = self._budget.reserve(raw_packet, decision_id=decision_id)
            if not ok_budget:
                return self._finish_local_error('budget_blocked', 'relevance', mode, decision_id, res_or_reason, start, env_digest=env_digest)
            reservation_id = res_or_reason

            if not self._record_ledger_attempt('pending', 0):
                self._budget.release_unbilled(reservation_id)
                reservation_id = None
                return self._finish_local_error('unavailable', 'relevance', mode, decision_id, 'ledger_failed', start, env_digest=env_digest)

            if not self._still_fresh(gen, t_rev, c_rev, cat_rev, cancel_event):
                self._budget.release_unbilled(reservation_id)
                reservation_id = None
                return self._finish_local_error('cancelled', 'relevance', mode, decision_id, 'cancelled_before_dispatch', start, env_digest=env_digest)

            remaining = self._deadline - (time.monotonic() - start)
            if remaining <= 0:
                self._budget.release_unbilled(reservation_id)
                reservation_id = None
                return self._finish_local_error('unavailable', 'relevance', mode, decision_id, 'deadline_before_dispatch', start, env_digest=env_digest)

            dispatched = True
            try:
                raw_resp = self._transport.request(payload, remaining, cancel_event)
            except InterruptedError:
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('cancelled', 'relevance', mode, decision_id, 'cancelled', start, env_digest=env_digest)
            except TimeoutError:
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('unavailable', 'relevance', mode, decision_id, 'timeout', start, env_digest=env_digest)
            except LiveBlocked:
                self._budget.release_unbilled(reservation_id)
                return self._finish_local_error('unavailable', 'relevance', mode, decision_id, 'live_blocked', start, env_digest=env_digest)
            except JevTransportError as exc:
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('unavailable', 'relevance', mode, decision_id, str(exc)[:64] or 'transport_error', start, env_digest=env_digest)
            except Exception:
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('unavailable', 'relevance', mode, decision_id, 'transport_error', start, env_digest=env_digest)

            decision = validate_relevance_raw(shadow_env, raw_resp)
            if decision.status == 'invalid':
                self._budget.mark_unknown_billed(reservation_id)
                return self._finish_local_error('invalid', 'relevance', mode, decision_id, 'validation_failed', start, env_digest=env_digest)

            self._budget.reconcile(reservation_id, decision.input_tokens)
            reservation_id = None

            elapsed_ms = min(60000, int((time.monotonic() - start) * 1000))
            if (time.monotonic() - start) > self._deadline:
                return self._finish_local_error('unavailable', 'relevance', mode, decision_id, 'deadline_exceeded', start, env_digest=env_digest)

            if not self._still_fresh(gen, t_rev, c_rev, cat_rev, cancel_event):
                status = 'cancelled' if cancel_event.is_set() else 'stale'
                return self._finish_local_error(status, 'relevance', mode, decision_id, 'stale_after_response', start, env_digest=env_digest)

            self._record_ledger_decision(shadow_env, decision, elapsed_ms)

            protected_set = set(protected_ids)
            if mode != 'bounded':
                res_status, ordered_ids, reason = 'uncertain', (), 'mode_no_reorder'
            else:
                # Never drop or demote protected snippets; reorder only optional snippets stably.
                optional_scored = [
                    (idx, sid, score)
                    for idx, (sid, score) in enumerate(decision.relevance)
                    if sid not in protected_set
                ]
                if not optional_scored or not any(score >= self._thresholds.relevance for _, _, score in optional_scored):
                    res_status, ordered_ids, reason = 'uncertain', (), 'below_relevance_threshold'
                else:
                    protected_ordered = [sid for sid, _ in decision.relevance if sid in protected_set]
                    optional_ordered = [
                        sid
                        for _, sid, _ in sorted(optional_scored, key=lambda item: (-item[2], item[0]))
                    ]
                    res_status = 'usable'
                    ordered_ids = tuple(protected_ordered + optional_ordered)
                    reason = 'ok'

            if res_status == 'usable':
                self._register_gate(env)

            result = SidecarResult(
                status=res_status,
                kind='relevance',
                mode=mode,
                decision_id=decision_id,
                envelope_digest=env_digest,
                model=self._model,
                relevance=decision.relevance,
                ordered_snippet_ids=ordered_ids,
                input_tokens=decision.input_tokens,
                output_tokens=decision.output_tokens,
                elapsed_ms=elapsed_ms,
                reason=reason,
            )
            self._record_ledger_attempt(res_status, elapsed_ms)
            with self._lock:
                self._append_record({
                    'event': 'decision',
                    'kind': 'relevance',
                    'mode': mode,
                    'status': res_status,
                    'reason': reason,
                    'snippet_count': len(decision.relevance),
                    'input_tokens': decision.input_tokens,
                    'elapsed_ms': elapsed_ms,
                })
            return result
        finally:
            if reservation_id is not None and not dispatched:
                self._budget.release_unbilled(reservation_id)
            with self._lock:
                if self._active_cancel is cancel_event:
                    self._active_cancel = None
            self._in_flight_lock.release()

    def _finish_local_error(self, status, kind, mode, decision_id, reason, start, *, env_digest=''):
        elapsed_ms = min(60000, int((time.monotonic() - start) * 1000))
        self._record_ledger_attempt(status, elapsed_ms)
        with self._lock:
            self._append_record({
                'event': 'decision',
                'kind': kind,
                'mode': mode,
                'status': status,
                'reason': reason,
                'elapsed_ms': elapsed_ms,
            })
        return SidecarResult(
            status=status,
            kind=kind,
            mode=mode,
            decision_id=decision_id,
            envelope_digest=env_digest,
            model=self._model,
            elapsed_ms=elapsed_ms,
            reason=reason,
        )
