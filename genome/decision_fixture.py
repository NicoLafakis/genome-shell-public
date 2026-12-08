"""Fixed, in-memory, fictional-only Session shadow. No caller content or I/O."""
from threading import Lock
from contextlib import contextmanager
from types import MappingProxyType

# Precomputed fictional outcomes, not model evidence or calibrated recommendations.
_FIXTURES = MappingProxyType({'catalog': ('catalog', 'uncertain', .8), 'relevance': ('relevance', 'uncertain', .7)})


class FixtureState:
    def __init__(self, kind):
        self._result = _FIXTURES[kind]
        self._lock = Lock()
        self._generation = 0
        self._pending = None
        self._records = []

    @contextmanager
    def _held(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('fixture busy')
        try:
            yield
        finally:
            self._lock.release()

    def generation(self):
        with self._held():
            return self._generation

    def invalidate(self):
        with self._held():
            self._generation += 1
            self._pending = None

    def begin(self, expected, snapshot):
        with self._held():
            if self._generation != expected:
                return None
            self._generation += 1
            token = object()
            self._pending = (token, self._generation, snapshot)
            return token

    def finish(self, token, snapshot):
        with self._held():
            pending = self._pending
            if pending is None or pending[0] is not token:
                return False
            self._pending = None
            if pending[1] != self._generation or snapshot is None or pending[2] != snapshot:
                return False
            self._records.append(self._result)
            if len(self._records) > 64:
                del self._records[0]
            return True

    def records(self):
        with self._held():
            return tuple(self._records)


class Notes(dict):
    """Invalidate on ordinary mapping mutation; values never enter the fixture ledger."""
    def __init__(self, session):
        super().__init__()
        self._session = session
    def _invalidate(self):
        self._session.fixture_cancel()
    def __setitem__(self, k, v):
        self._invalidate(); super().__setitem__(k, v)
    def __delitem__(self, k):
        self._invalidate(); super().__delitem__(k)
    def clear(self):
        self._invalidate(); super().clear()
    def pop(self, *args):
        self._invalidate(); return super().pop(*args)
    def popitem(self):
        self._invalidate(); return super().popitem()
    def setdefault(self, *args):
        self._invalidate(); return super().setdefault(*args)
    def update(self, *args, **kwargs):
        self._invalidate(); super().update(*args, **kwargs)
    def __ior__(self, other):
        self.update(other); return self
