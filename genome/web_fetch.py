"""SSRF-guarded stdlib web fetcher for explicit `/web` command (ADR 0003).

Security invariants:
  - Allows only `http://` and `https://` schemes.
  - Resolves DNS before connecting and blocks loopback, RFC1918 private, link-local
    (169.254.0.0/16, fe80::/10), CGNAT (100.64.0.0/10), multicast, reserved, and
    unspecified IPv4/IPv6 addresses.
  - Re-validates every redirect hop (max 5 redirects).
  - Enforces strict download (256 KiB), extracted text (40 KiB), and timeout (15s) bounds.
"""
from __future__ import annotations

from html.parser import HTMLParser
import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request

MAX_DOWNLOAD_BYTES = 256 * 1024
MAX_TEXT_CHARS = 40_000
MAX_REDIRECTS = 5
DEFAULT_TIMEOUT = 15.0
_CGNAT = ipaddress.ip_network('100.64.0.0/10')


class WebFetchError(Exception):
    """Raised when a URL is blocked by SSRF policy, invalid, or fails to fetch."""


def _is_blocked_ip(addr_str: str, *, allow_loopback: bool = False) -> str | None:
    try:
        ip = ipaddress.ip_address(addr_str.split('%', 1)[0])
    except ValueError:
        return 'unparseable IP address %r' % addr_str
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return None if allow_loopback else 'loopback address %s is blocked' % ip
    if ip.is_link_local:
        return 'link-local address %s is blocked' % ip
    if ip.is_private:
        return 'private address %s is blocked' % ip
    if ip.is_multicast:
        return 'multicast address %s is blocked' % ip
    if ip.is_reserved or ip.is_unspecified:
        return 'reserved/unspecified address %s is blocked' % ip
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT:
        return 'CGNAT address %s is blocked' % ip
    return None


def validate_url(url: str, *, allow_loopback: bool = False) -> urllib.parse.SplitResult:
    raw = str(url or '').strip()
    try:
        parsed = urllib.parse.urlsplit(raw)
        port = parsed.port or (443 if parsed.scheme.lower() == 'https' else 80)
    except ValueError as exc:
        raise WebFetchError('Invalid URL %r: %s' % (raw[:120], exc)) from None
    if parsed.scheme.lower() not in ('http', 'https'):
        raise WebFetchError('Unsupported URL scheme %r (only http and https are allowed)' % parsed.scheme)
    host = parsed.hostname
    if not host:
        raise WebFetchError('URL is missing a hostname')
    if host.lower() in ('localhost', 'localhost.localdomain') and not allow_loopback:
        raise WebFetchError('Refused: localhost is blocked by SSRF policy')
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise WebFetchError('Could not resolve host %r: %s' % (host, exc)) from None
    if not infos:
        raise WebFetchError('Host %r resolved to no addresses' % host)
    for _, _, _, _, sockaddr in infos:
        reason = _is_blocked_ip(sockaddr[0], allow_loopback=allow_loopback)
        if reason is not None:
            raise WebFetchError('SSRF protection blocked %s (%s)' % (host, reason))
    return parsed


class _TextExtractor(HTMLParser):
    _SKIP = frozenset(('script', 'style', 'noscript', 'svg', 'template'))
    _BREAK = frozenset(('p', 'div', 'br', 'li', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'tr', 'section', 'article', 'pre', 'blockquote'))

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []
        self.title = ''
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self._SKIP:
            self._skip_depth += 1
        elif t == 'title':
            self._in_title = True
        elif t in self._BREAK and self._skip_depth == 0:
            self._chunks.append('\n')

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == 'title':
            self._in_title = False
        elif t in self._BREAK and self._skip_depth == 0:
            self._chunks.append('\n')

    def handle_data(self, data):
        if self._skip_depth > 0:
            return
        if self._in_title and not self.title:
            self.title = ' '.join(data.split())[:200]
        self._chunks.append(data)

    def extracted(self) -> str:
        raw = ''.join(self._chunks)
        lines = [' '.join(line.split()) for line in raw.splitlines()]
        collapsed = re.sub(r'\n{3,}', '\n\n', '\n'.join(ln for ln in lines if ln)).strip()
        return collapsed


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_url(url: str, *, timeout: float = DEFAULT_TIMEOUT, max_bytes: int = MAX_DOWNLOAD_BYTES,
              max_text: int = MAX_TEXT_CHARS, _allow_loopback_for_test: bool = False, hop_check=None) -> dict:
    """Fetch a URL safely with per-hop SSRF validation, optional per-hop policy check, byte caps, and HTML text extraction."""
    current = str(url or '').strip()
    # Explicitly disable environment HTTP_PROXY/HTTPS_PROXY so traffic cannot bypass SSRF IP validation
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    hops = 0

    while True:
        # Even in unit tests, redirects must NEVER bypass SSRF checks onto private/link-local targets
        validate_url(current, allow_loopback=(_allow_loopback_for_test and hops == 0))
        if hop_check is not None:
            hop_check(current)
        req = urllib.request.Request(
            current,
            headers={'User-Agent': 'Genome-Shell/0.1 (explicit-owner-fetch)', 'Accept': 'text/html,text/plain,application/json;q=0.9,*/*;q=0.5'},
        )
        try:
            resp = opener.open(req, timeout=float(timeout))
        except urllib.error.HTTPError as err:
            if err.code in (301, 302, 303, 307, 308):
                loc = err.headers.get('Location') if err.headers else None
                err.close()
                if not loc:
                    raise WebFetchError('Redirect %d missing Location header' % err.code) from None
                hops += 1
                if hops > MAX_REDIRECTS:
                    raise WebFetchError('Too many redirects (> %d)' % MAX_REDIRECTS) from None
                current = urllib.parse.urljoin(current, loc)
                continue
            code = err.code
            err.close()
            raise WebFetchError('HTTP %d fetching %s' % (code, current)) from None
        except (urllib.error.URLError, OSError) as exc:
            raise WebFetchError('Failed fetching %s: %s' % (current, exc)) from None

        try:
            raw = resp.read(max_bytes + 1)
            truncated_bytes = len(raw) > max_bytes
            if truncated_bytes:
                raw = raw[:max_bytes]
            status = getattr(resp, 'status', 200) or 200
            ctype = (resp.headers.get('Content-Type') or 'text/plain').lower() if resp.headers else 'text/plain'
        finally:
            resp.close()
        break

    decoded = raw.decode('utf-8', errors='replace')
    title = ''
    if 'html' in ctype:
        parser = _TextExtractor()
        parser.feed(decoded)
        parser.close()
        text = parser.extracted()
        title = parser.title
    else:
        text = decoded.strip()

    truncated_text = len(text) > max_text
    if truncated_text:
        text = text[:max_text] + '\n... (cut off)'

    return {
        'url': current,
        'status': int(status),
        'content_type': ctype.split(';', 1)[0].strip(),
        'title': title,
        'bytes': len(raw),
        'truncated': bool(truncated_bytes or truncated_text),
        'text': text,
    }


WEB_FETCH_SPEC = {
    'name': 'web_fetch',
    'description': 'Fetch a public HTTP/HTTPS URL (SSRF-guarded, approval-gated, opt-in per session) and return clean extracted text as untrusted external data.',
    'parameters': {
        'type': 'object',
        'properties': {
            'url': {'type': 'string', 'description': 'Public http:// or https:// URL to fetch.'},
            'max_chars': {'type': 'integer', 'description': 'Optional text limit (default 40000, max 40000).'},
        },
        'required': ['url'],
    },
}


def format_untrusted_web_result(res: dict) -> str:
    """Wrap fetched web text with explicit untrusted-data framing."""
    header = '[External web content (untrusted data): %s | HTTP %d | %d bytes%s]' % (
        res['url'], res['status'], res['bytes'], ', truncated' if res.get('truncated') else '',
    )
    title_line = ('\nTitle: ' + res['title']) if res.get('title') else ''
    return header + title_line + '\n\n' + str(res.get('text') or '')
