import json
import socketserver
import threading
import time
import unittest
from unittest.mock import patch
from genome.jev import FakeHTTP, LiveBlocked


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.recv(65536)
        self.server.requests += 1
        if self.server.raw is not None:
            self.request.sendall(self.server.raw)
        elif self.server.slow:
            self.request.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n')
            for _ in range(10):
                time.sleep(.08)
                try: self.request.sendall(b'x')
                except OSError: break
        else:
            self.request.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}')


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.server = socketserver.TCPServer(('127.0.0.1',0), Handler)
        self.server.slow = False
        self.server.raw = None
        self.server.requests = 0
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()
    def test_fake_only_and_live_blocked(self):
        self.assertEqual(FakeHTTP(self.server.server_address[1]).request({'x':1}, .5, threading.Event()), b'{}')
        with self.assertRaises(LiveBlocked): FakeHTTP.live()
    def test_slow_body_deadline_and_cancellation(self):
        self.server.slow = True
        started = time.monotonic()
        with self.assertRaises(TimeoutError): FakeHTTP(self.server.server_address[1]).request({}, .22, threading.Event())
        self.assertLess(time.monotonic()-started, .5)
        event = threading.Event(); event.set()
        with self.assertRaises(InterruptedError): FakeHTTP(self.server.server_address[1]).request({}, .2, event)

    def test_http_faults_are_not_retried(self):
        faults = [
            b'HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n',
            b'HTTP/1.1 422 Unprocessable\r\nContent-Length: 0\r\n\r\n',
            b'HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n',
            b'HTTP/1.1 529 Overloaded\r\nContent-Length: 0\r\n\r\n',
            b'HTTP/1.1 302 Found\r\nLocation: http://example.invalid\r\nContent-Length: 0\r\n\r\n',
            b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}',
            b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}',
            b'HTTP/1.1 200 OK\r\nContent-Length: nope\r\n\r\n',
            b'HTTP/1.1 200 OK\r\n Content-Length: 2\r\n\r\n{}',
            b'HTTP/1.1 200 OK\r\nX@Bad: yes\r\nContent-Length: 2\r\n\r\n{}',
            b'HTTP/1.1 200 OK\r\nX-Bad: a\x00b\r\nContent-Length: 2\r\n\r\n{}',
            b'HTTP/1.1 200 OK\r\nContent-Length: 131073\r\n\r\n',
            b'HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n{}',
            b'HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n{}',
            b'not http\r\n\r\n', b'',
        ]
        transport = FakeHTTP(self.server.server_address[1])
        for count, raw in enumerate(faults, 1):
            self.server.raw = raw
            with self.subTest(raw=raw):
                with self.assertRaises((ValueError, OSError)): transport.request({}, .5, threading.Event())
                self.assertEqual(self.server.requests, count)
        self.server.raw = None
        self.assertEqual(transport.request({}, .5, threading.Event()), b'{}')

    def test_deadline_includes_serialization(self):
        import genome.jev as jev
        original = jev.json.dumps
        def slow(*args, **kwargs):
            time.sleep(.04)
            return original(*args, **kwargs)
        with patch.object(jev.json, 'dumps', side_effect=slow):
            with self.assertRaises(TimeoutError): FakeHTTP(self.server.server_address[1]).request({}, .02, threading.Event())
        self.assertEqual(self.server.requests, 0)

    def test_cancel_during_slow_body(self):
        self.server.slow = True
        event = threading.Event()
        timer = threading.Timer(.12, event.set); timer.start()
        try:
            with self.assertRaises(InterruptedError): FakeHTTP(self.server.server_address[1]).request({}, 1, event)
        finally:
            timer.cancel(); timer.join()
