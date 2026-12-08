"""An injected fictional test fixture only. Output cannot influence a session."""
import hashlib
import json
import threading
import time
from .decision_contracts import ResultGate
from .decision_policy import packet, relevance_packet, validate, validate_relevance


def _matches_packet(envelope, payload):
    """Rebuild host-owned questions; never infer the decision kind from data."""
    try:
        state = payload['state']
        if envelope.kind == 'catalog':
            entries = tuple((item['id'], item['description']) for item in state['candidates'])
            expected = packet(envelope, state['task'], entries)
        else:
            entries = tuple((item['id'], item['text']) for item in state['snippets'])
            expected = relevance_packet(envelope, state['task'], entries)
        # JSON equality distinguishes booleans from integers and rejects non-finite values.
        return json.dumps(payload, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)
    except (KeyError, TypeError, ValueError, UnicodeError, RecursionError):
        return False


class Shadow:
    def __init__(self, envelope, payload, transport, ledger):
        self.envelope, self.payload, self.transport, self.ledger = envelope, payload, transport, ledger
        self.cancelled = threading.Event()
        self.gate = ResultGate(envelope)
        self._lock = threading.Lock()
        self._started = False

    def cancel(self):
        self.gate.cancel(self.cancelled)

    def observe(self):
        with self._lock:
            if self._started:
                return
            self._started = True
        start = time.monotonic()
        status = 'unavailable'
        try:
            self.ledger.record('pending', 0)  # failure blocks dispatch
            raw_packet = json.dumps(self.payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
            snapshot = json.loads(raw_packet)
            if hashlib.sha256(raw_packet).hexdigest() != self.envelope.packet_digest or not _matches_packet(self.envelope, snapshot):
                status = 'invalid'
            elif self.cancelled.is_set():
                status = 'cancelled'
            else:
                remaining = self.envelope.deadline - (time.monotonic() - start)
                if remaining <= 0: raise TimeoutError()
                raw = self.transport.request(snapshot, remaining, self.cancelled)
                validator = validate if self.envelope.kind == 'catalog' else validate_relevance
                decision = validator(self.envelope, raw)
                def commit():
                    if decision.status == 'uncertain' and hasattr(self.ledger, 'record_decision'):
                        self.ledger.record_decision(self.envelope, decision, min(60000, int((time.monotonic() - start) * 1000)))
                outcome = self.gate.finish(self.envelope, start + self.envelope.deadline, commit)
                status = decision.status if outcome == 'committed' else outcome
        except InterruptedError:
            status = 'cancelled'
        except Exception:
            status = 'unavailable'
        try:
            self.ledger.record(status, min(60000, int((time.monotonic() - start) * 1000)))
        except Exception:
            pass
