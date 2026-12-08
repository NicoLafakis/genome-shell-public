"""One protected local file holds the sign-in and settings. Nothing here is ever printed or logged."""
import ctypes
import json
import os
from pathlib import Path
import sys
import time
import uuid


def home():
    override = os.environ.get('GENOME_HOME')
    if override:
        return Path(override)
    target = Path.home() / '.genome'          # beside .claude, .codex and .agents, the same on every system
    if not target.exists():                   # earlier versions kept this elsewhere: bring it along once
        old = (Path(os.environ.get('APPDATA') or Path.home() / 'AppData' / 'Roaming') / 'Genome' if sys.platform == 'win32'
               else Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config') / 'genome')
        try:
            if old.is_dir():
                os.replace(old, target)
        except OSError:
            pass
    return target


class _Blob(ctypes.Structure):
    _fields_ = [('size', ctypes.c_uint32), ('data', ctypes.POINTER(ctypes.c_char))]


def _dpapi(raw, protect):
    """Windows only: tie the bytes to the signed-in Windows user (DPAPI). No key is stored by Genome."""
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    buffer = ctypes.create_string_buffer(raw, len(raw))
    source, target = _Blob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), _Blob()
    call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    if not call(ctypes.byref(source), None, None, None, None, 0, ctypes.byref(target)):
        raise OSError('Windows could not %s the Genome credential file' % ('protect' if protect else 'open'))
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        kernel32.LocalFree(target.data)


class Store:
    """load() -> dict, save(dict). DPAPI-protected on Windows; owner-only (0600) elsewhere."""
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else home()
        self.path = self.directory / ('credentials.bin' if sys.platform == 'win32' else 'credentials.json')

    def load(self):
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return {}
        if sys.platform == 'win32':
            raw = _dpapi(raw, False)
        value = json.loads(raw.decode('utf-8'))
        if not isinstance(value, dict):
            raise ValueError('Genome credential file is not an object')
        return value

    def save(self, value):
        self.directory.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(value, sort_keys=True).encode('utf-8')
        if sys.platform == 'win32':
            raw = _dpapi(raw, True)
        temporary = self.path.with_name(self.path.name + '.' + uuid.uuid4().hex + '.tmp')
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def update(self, **changes):
        value = self.load()
        value.update(changes)
        self.save(value)
        return value

    def host_id(self):
        """Stable, random, per-installation; not derived from anything about the user."""
        value = self.load()
        if not value.get('host_id'):
            value = self.update(host_id='urn:uuid:' + str(uuid.uuid4()))
        return value['host_id']

    def lock(self, name='refresh', wait=30.0):
        """Serialize token refreshes across Genome processes so a rotating refresh token is never raced."""
        return _Lock(self.directory / (name + '.lock'), wait)


class _Lock:
    def __init__(self, path, wait):
        self.path, self.wait = path, wait

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.wait
        while True:
            try:
                os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > 120:      # a crashed process left it behind
                        os.unlink(self.path)
                        continue
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('another Genome process is refreshing the sign-in')
                time.sleep(0.1)

    def __exit__(self, *_):
        try:
            os.unlink(self.path)
        except OSError:
            pass
