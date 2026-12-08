"""Loopback-only test transport. No credentials, remote URL or live dispatch exists."""
import json
import select
import socket
import time
from .decision_policy import MAX_REQUEST, MAX_RESPONSE

_TOKEN = frozenset(b"!#$%&'*+-.^_`|~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


class LiveBlocked(RuntimeError):
    pass


class FakeHTTP:
    def __init__(self, port):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError('invalid fake port')
        self.port = port

    @staticmethod
    def live(*args, **kwargs):
        raise LiveBlocked('live dispatch requires separate authorization and implementation')

    def request(self, payload, timeout, cancelled):
        start = time.monotonic()
        if type(timeout) not in (int, float) or not 0 < timeout <= 1:
            raise ValueError('invalid deadline')
        end = start + timeout
        def remaining():
            if cancelled.is_set():
                raise InterruptedError('cancelled')
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError('deadline')
            return left
        remaining()
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        remaining()
        if len(body) > MAX_REQUEST:
            raise ValueError('request size')
        request = (b'POST /fake HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: ' + str(len(body)).encode('ascii') + b'\r\n\r\n' + body)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(remaining())
            sock.connect(('127.0.0.1', self.port))
            sock.setblocking(False)
            sent = 0
            while sent < len(request):
                _, ready, _ = select.select([], [sock], [], min(remaining(), .05))
                if ready:
                    sent += sock.send(request[sent:])
            data = bytearray()
            length = None
            header_end = None
            while True:
                ready, _, _ = select.select([sock], [], [], min(remaining(), .05))
                if not ready:
                    continue
                chunk = sock.recv(4096)
                if not chunk:
                    raise ValueError('partial response')
                data.extend(chunk)
                if header_end is None:
                    index = data.find(b'\r\n\r\n')
                    if index < 0:
                        if len(data) > 8192: raise ValueError('headers too large')
                        continue
                    if index > 8192: raise ValueError('headers too large')
                    header_end = index + 4
                    lines = bytes(data[:index]).split(b'\r\n')
                    if lines[0] not in (b'HTTP/1.1 200 OK', b'HTTP/1.0 200 OK'):
                        raise ValueError('http status')
                    headers = {}
                    for line in lines[1:]:
                        name, sep, value = line.partition(b':')
                        key = name.lower()
                        if (not sep or not name or any(c not in _TOKEN for c in name) or key in headers or
                            any(c != 9 and not 32 <= c <= 126 for c in value)):
                            raise ValueError('bad header')
                        headers[key] = value.strip()
                    if b'transfer-encoding' in headers or not headers.get(b'content-length', b'').isdigit():
                        raise ValueError('bad length')
                    length = int(headers[b'content-length'])
                    if length > MAX_RESPONSE: raise ValueError('response size')
                if len(data) - header_end >= length:
                    if len(data) - header_end != length: raise ValueError('extra body')
                    remaining()
                    return bytes(data[header_end:])
        finally:
            sock.close()
