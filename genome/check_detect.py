"""Find a project's test command by reading files in its root folder. Never runs anything, never uses the network.

Each match is only offered when its tool is installed. That is looked up without running anything: `which` searches PATH
(on Windows it honours PATHEXT, so .cmd shims such as yarn.cmd count) and `has_module` asks this interpreter whether a
module can be imported. Both are module attributes so tests and callers can swap them."""
import configparser
import importlib.util
import json
from pathlib import Path
import re
import shutil

try:
    import tomllib
except ImportError:          # Python 3.10: TOML-based rules are skipped
    tomllib = None

MAX_BYTES = 256 * 1024
NPM_PLACEHOLDER = 'echo "Error: no test specified" && exit 1'
MAKE_TEST_RULE = re.compile(r'^test\s*::?(?![:=])')     # test: / test:: / test : x, but not test := / test ::= / test ?= / test +=

which = shutil.which


def has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _read(path):
    """Text of a small root file, or None when it is missing, too big or not UTF-8."""
    try:
        if not path.is_file() or path.stat().st_size > MAX_BYTES:
            return None
        return path.read_bytes().decode('utf-8-sig')
    except (OSError, UnicodeDecodeError):
        return None


def _package(root):
    text = _read(root / 'package.json')
    if text is None:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    scripts = data.get('scripts') if isinstance(data, dict) else None
    test = scripts.get('test') if isinstance(scripts, dict) else None
    if not isinstance(test, str) or not test.strip() or test.strip() == NPM_PLACEHOLDER:
        return None
    for lock, manager in (('pnpm-lock.yaml', 'pnpm'), ('yarn.lock', 'yarn'), ('bun.lockb', 'bun'), ('bun.lock', 'bun')):
        if (root / lock).is_file():
            return manager, 'package.json has a test script; %s found' % lock
    return 'npm', 'package.json has a test script'


def _pytest(root):
    if (root / 'pytest.ini').is_file():
        return 'pytest.ini'
    if (root / 'conftest.py').is_file():
        return 'conftest.py'
    text = _read(root / 'pyproject.toml')
    if text is not None and tomllib is not None:
        try:
            tool = tomllib.loads(text).get('tool')
        except (tomllib.TOMLDecodeError, ValueError):
            tool = None
        if isinstance(tool, dict) and isinstance(tool.get('pytest'), dict) and 'ini_options' in tool['pytest']:
            return 'pyproject.toml [tool.pytest.ini_options]'
    text = _read(root / 'setup.cfg')
    if text is not None:
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read_string(text)
        except configparser.Error:
            return None
        if parser.has_section('tool:pytest'):
            return 'setup.cfg [tool:pytest]'
    return None


def _unittest_dir(root):
    for name in ('tests', 'test'):
        folder = root / name
        try:
            if folder.is_dir() and any(p.is_file() for p in folder.glob('test_*.py')):
                return name
        except OSError:
            continue
    return None


def _make_test(root):
    text = _read(root / 'Makefile')
    return text is not None and any(MAKE_TEST_RULE.match(line) for line in text.splitlines())


def _matches(root, which, has_module):
    """(command, reason, missing tool or None) for every rule that matches, highest precedence first."""
    found = _package(root)
    if found:
        manager, reason = found
        yield '%s test' % manager, reason, None if which(manager) else manager
    if (root / 'Cargo.toml').is_file():
        yield 'cargo test', 'Cargo.toml found', None if which('cargo') else 'cargo'
    if (root / 'go.mod').is_file():
        yield 'go test ./...', 'go.mod found', None if which('go') else 'go'
    source = _pytest(root)
    if source:
        # `python -m pytest` runs whichever python is on PATH; without running it, a pytest launcher on PATH or pytest
        # importable by this interpreter is the closest evidence that pytest is installed.
        missing = 'python' if not which('python') else None if (has_module('pytest') or which('pytest')) else 'pytest'
        yield 'python -m pytest -q', 'pytest is set up (%s)' % source, missing
    folder = _unittest_dir(root)
    if folder:
        yield 'python -m unittest discover -s %s -q' % folder, '%s/ has test_*.py files' % folder, None if which('python') else 'python'
    if _make_test(root):
        yield 'make test', 'Makefile has a test target', None if which('make') else 'make'


def detect(project, *, which=None, has_module=None):
    """{'command', 'reason'} for the first matching rule whose tool is installed. If rules match but none of their tools
    is installed, the first match comes back with 'missing': the tool to install; it must not be offered. Else None.
    Order: package.json, Cargo, Go, pytest, unittest, Makefile."""
    which = which or globals()['which']
    has_module = has_module or globals()['has_module']
    root = Path(project)
    try:
        if not root.is_dir():
            return None
    except OSError:
        return None
    unavailable = None
    for command, reason, missing in _matches(root, which, has_module):
        if missing is None:
            return {'command': command, 'reason': reason}
        if unavailable is None:
            unavailable = {'command': command, 'reason': reason, 'missing': missing}
    return unavailable
