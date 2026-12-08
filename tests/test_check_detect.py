"""Finding a project's test command from files in its root (no execution, no network)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from genome import check_detect

NPM_DEFAULT = 'echo "Error: no test specified" && exit 1'


class DetectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # hermetic: every tool counts as installed unless a test says otherwise
        for name, value in (('which', lambda tool: '/bin/' + tool), ('has_module', lambda module: True)):
            patcher = mock.patch.object(check_detect, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def put(self, name, text=''):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
        return path

    def package(self, test=None, **extra):
        scripts = {} if test is None else {'test': test}
        self.put('package.json', json.dumps(dict({'name': 'x', 'scripts': scripts}, **extra)))

    def command(self):
        found = check_detect.detect(self.root)
        return found and found['command']

    def test_nothing_found_returns_none(self):
        self.assertIsNone(check_detect.detect(self.root))
        self.put('README.md', '# hi')
        self.put('tests/helper.py', 'x = 1')                 # a tests folder without test_*.py files does not count
        self.assertIsNone(check_detect.detect(self.root))
        self.assertIsNone(check_detect.detect(self.root / 'missing'))

    def test_package_json_test_script_picks_manager_by_lockfile(self):
        self.package('vitest run')
        found = check_detect.detect(self.root)
        self.assertEqual(found['command'], 'npm test')
        self.assertTrue(found['reason'])
        for lock, manager in (('bun.lock', 'bun'), ('bun.lockb', 'bun'), ('yarn.lock', 'yarn'), ('pnpm-lock.yaml', 'pnpm')):
            self.put(lock)
            self.assertEqual(self.command(), '%s test' % manager, lock)

    def test_pnpm_lockfile_wins_over_other_lockfiles(self):
        self.package('jest')
        for lock in ('yarn.lock', 'bun.lockb', 'pnpm-lock.yaml'):
            self.put(lock)
        self.assertEqual(self.command(), 'pnpm test')

    def test_npm_default_placeholder_script_and_missing_or_blank_scripts_are_ignored(self):
        for test in (NPM_DEFAULT, 'echo "Error: no test specified" && exit 1 ', '', '   ', None):
            self.package(test)
            self.assertIsNone(check_detect.detect(self.root), repr(test))
        self.put('package.json', json.dumps({'scripts': {'test': 42}}))
        self.assertIsNone(check_detect.detect(self.root))
        self.put('package.json', json.dumps(['not', 'an', 'object']))
        self.assertIsNone(check_detect.detect(self.root))

    def test_ignored_npm_default_falls_through_to_next_rule(self):
        self.package(NPM_DEFAULT)
        self.put('Cargo.toml', '[package]\nname = "x"\n')
        self.assertEqual(self.command(), 'cargo test')

    def test_malformed_package_json_is_skipped_not_raised(self):
        self.put('package.json', '{"scripts": {"test": ')
        self.assertIsNone(check_detect.detect(self.root))
        (self.root / 'package.json').write_bytes(b'\xff\xfe\x00bad')
        self.put('go.mod', 'module x\n')
        self.assertEqual(self.command(), 'go test ./...')

    def test_oversized_files_are_skipped(self):
        self.put('package.json', json.dumps({'scripts': {'test': 'jest'}, 'pad': 'x' * (check_detect.MAX_BYTES + 10)}))
        self.assertIsNone(check_detect.detect(self.root))

    def test_cargo_and_go(self):
        self.put('go.mod', 'module x\n')
        self.assertEqual(self.command(), 'go test ./...')
        self.put('Cargo.toml', '[package]\n')
        self.assertEqual(self.command(), 'cargo test')           # Cargo comes before Go

    def test_pytest_configuration_sources(self):
        cases = (('pytest.ini', '[pytest]\n'),
                 ('pyproject.toml', '[project]\nname = "x"\n\n[tool.pytest.ini_options]\naddopts = "-q"\n'),
                 ('setup.cfg', '[metadata]\nname = x\n\n[tool:pytest]\ntestpaths = tests\n'),
                 ('conftest.py', 'import pytest\n'))
        for name, text in cases:
            with self.subTest(name=name):
                path = self.put(name, text)
                if name == 'pyproject.toml' and check_detect.tomllib is None:
                    self.assertIsNone(check_detect.detect(self.root))
                else:
                    self.assertEqual(self.command(), 'python -m pytest -q')
                path.unlink()

    def test_pyproject_and_setup_cfg_without_pytest_section_do_not_count(self):
        self.put('pyproject.toml', '[project]\nname = "x"\n[tool.ruff]\nline-length = 100\n')
        self.put('setup.cfg', '[metadata]\nname = x\n[flake8]\nmax-line-length = 100\n')
        self.assertIsNone(check_detect.detect(self.root))

    def test_malformed_toml_and_cfg_are_skipped(self):
        self.put('pyproject.toml', '[tool.pytest.ini_options\naddopts = ')
        self.put('setup.cfg', 'no section header here\n[tool:pytest')
        self.assertIsNone(check_detect.detect(self.root))

    def test_toml_rule_is_skipped_gracefully_without_tomllib(self):
        self.put('pyproject.toml', '[tool.pytest.ini_options]\naddopts = "-q"\n')
        with mock.patch.object(check_detect, 'tomllib', None):
            self.assertIsNone(check_detect.detect(self.root))

    def test_unittest_discovery_uses_the_real_folder_name(self):
        self.put('test/test_one.py', 'import unittest\n')
        self.assertEqual(self.command(), 'python -m unittest discover -s test -q')
        self.put('tests/test_two.py', 'import unittest\n')
        self.assertEqual(self.command(), 'python -m unittest discover -s tests -q')

    def test_pytest_wins_over_plain_unittest_folder(self):
        self.put('tests/test_one.py', '')
        self.put('conftest.py', '')
        self.assertEqual(self.command(), 'python -m pytest -q')

    def test_makefile_test_target(self):
        self.put('Makefile', 'build:\n\tcc main.c\n\ntest: build\n\t./run-tests\n')
        self.assertEqual(self.command(), 'make test')
        self.put('Makefile', 'build:\n\tcc main.c\n# test: not a target\ntesting:\n\techo\n')
        self.assertIsNone(check_detect.detect(self.root))

    def test_makefile_variable_assignments_named_test_are_not_targets(self):
        for line in ('test := 1', 'test:=1', 'test ?= 1', 'test += 1', 'test = 1', 'test ::= 1'):
            self.put('Makefile', line + '\n')
            self.assertIsNone(check_detect.detect(self.root), line)
        for line in ('test::', 'test :: build', 'test : build', 'test:'):
            self.put('Makefile', line + '\n\techo\n')
            self.assertEqual(self.command(), 'make test', line)

    def test_precedence_order(self):
        self.put('Makefile', 'test:\n\techo\n')
        self.assertEqual(self.command(), 'make test')
        self.put('tests/test_a.py', '')
        self.assertEqual(self.command(), 'python -m unittest discover -s tests -q')
        self.put('pytest.ini', '[pytest]\n')
        self.assertEqual(self.command(), 'python -m pytest -q')
        self.put('go.mod', 'module x\n')
        self.assertEqual(self.command(), 'go test ./...')
        self.put('Cargo.toml', '[package]\n')
        self.assertEqual(self.command(), 'cargo test')
        self.package('jest')
        self.assertEqual(self.command(), 'npm test')

    def test_a_missing_tool_falls_through_to_a_lower_rule_whose_tool_is_installed(self):
        self.package('jest')
        self.put('yarn.lock')
        self.put('Makefile', 'test:\n\techo\n')
        installed = {'make'}
        found = check_detect.detect(self.root, which=lambda tool: tool if tool in installed else None, has_module=lambda m: False)
        self.assertEqual(found['command'], 'make test')
        self.assertNotIn('missing', found)

    def test_when_no_installed_tool_matches_the_first_match_is_reported_as_missing(self):
        self.package('jest')
        self.put('yarn.lock')
        self.put('Cargo.toml', '[package]\n')
        found = check_detect.detect(self.root, which=lambda tool: None, has_module=lambda m: False)
        self.assertEqual((found['command'], found['missing']), ('yarn test', 'yarn'))

    def test_each_rule_checks_its_own_tool(self):
        cases = ((('package.json', None), 'npm test', 'npm'), (('pnpm-lock.yaml', ''), 'pnpm test', 'pnpm'), (('bun.lock', ''), 'bun test', 'bun'),
                 (('Cargo.toml', ''), 'cargo test', 'cargo'), (('go.mod', ''), 'go test ./...', 'go'),
                 (('tests/test_a.py', ''), 'python -m unittest discover -s tests -q', 'python'), (('Makefile', 'test:\n'), 'make test', 'make'))
        for (name, text), command, tool in cases:
            with self.subTest(command=command):
                with tempfile.TemporaryDirectory() as other:
                    self.root = Path(other)
                    self.package('jest') if name in ('package.json', 'pnpm-lock.yaml', 'bun.lock') else None
                    if name != 'package.json':
                        self.put(name, text)
                    found = check_detect.detect(self.root, which=lambda t: None if t == tool else t, has_module=lambda m: True)
                    self.assertEqual((found['command'], found.get('missing')), (command, tool))
                    found = check_detect.detect(self.root, which=lambda t: t, has_module=lambda m: True)
                    self.assertEqual((found['command'], found.get('missing')), (command, None))

    def test_pytest_needs_python_and_pytest_installed(self):
        self.put('conftest.py')
        self.put('tests/test_a.py')
        everything = lambda tool: tool
        self.assertEqual(check_detect.detect(self.root, which=everything, has_module=lambda m: m == 'pytest')['command'], 'python -m pytest -q')
        # pytest not importable here and no pytest launcher on PATH: plain unittest is offered instead
        found = check_detect.detect(self.root, which=lambda t: None if t == 'pytest' else t, has_module=lambda m: False)
        self.assertEqual(found['command'], 'python -m unittest discover -s tests -q')
        # a pytest launcher on PATH counts as installed even when this interpreter cannot see the module
        self.assertEqual(check_detect.detect(self.root, which=everything, has_module=lambda m: False)['command'], 'python -m pytest -q')
        (self.root / 'tests' / 'test_a.py').unlink()
        found = check_detect.detect(self.root, which=lambda t: None if t == 'pytest' else t, has_module=lambda m: False)
        self.assertEqual((found['command'], found['missing']), ('python -m pytest -q', 'pytest'))

    def test_default_tool_lookup_uses_shutil_which_and_runs_nothing(self):
        mock.patch.stopall()
        self.assertIs(check_detect.which, check_detect.shutil.which)
        self.put('Makefile', 'test:\n\techo\n')
        with mock.patch.object(check_detect.shutil, 'which', return_value=None) as looked_up, \
                mock.patch('subprocess.run', side_effect=AssertionError('ran')), mock.patch('subprocess.Popen', side_effect=AssertionError('ran')):
            found = check_detect.detect(self.root, which=check_detect.shutil.which)
        self.assertEqual(found['missing'], 'make')
        looked_up.assert_called_with('make')

    def test_detect_never_executes_anything(self):
        self.put('Makefile', 'test:\n\techo\n')
        with mock.patch('subprocess.run', side_effect=AssertionError('ran')), mock.patch('subprocess.Popen', side_effect=AssertionError('ran')):
            self.assertEqual(self.command(), 'make test')


if __name__ == '__main__':
    unittest.main()
