"""The scoreboard, offline: canned providers, temporary folders and Store(tmp) only. No real provider, account or key."""
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error

from genome import cli, loop, openai_signin, providers, scoreboard
from genome.cognition import Cognition
from genome.store import Store
from test_harness import Script, say, write


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.folder = self.root / 'task'
        self.folder.mkdir()
        patcher = mock.patch.object(scoreboard, 'TASKS', scoreboard.TASKS_V1)          # these tests name v1 tasks; v2 is in test_scoreboard_v2
        patcher.start()
        self.addCleanup(patcher.stop)


class TaskFileTests(Base):
    def test_task_file_has_six_practice_and_twelve_held_out_unique_tasks(self):
        tasks = scoreboard.load_tasks()
        self.assertEqual([sum(t['split'] == split for t in tasks) for split in ('practice', 'held_out')], [6, 12])
        self.assertEqual(len({t['id'] for t in tasks}), 18)
        self.assertEqual(len({t['prompt'] for t in tasks}), 18)
        self.assertEqual({t['family'] for t in tasks}, {'repair', 'two_file', 'refactor', 'json_edit'})
        for task in tasks:
            self.assertTrue(task['unchanged'], task['id'])
            self.assertFalse(set(task['unchanged']) & set(task['solution']), task['id'])

    def test_task_file_rejects_unknown_fields_bad_paths_and_duplicate_ids(self):
        good = json.loads(scoreboard.TASKS.read_text(encoding='utf-8'))
        target = self.root / 'tasks.json'

        def load(change):
            value = copy.deepcopy(good)
            change(value)
            target.write_text(json.dumps(value), encoding='utf-8')
            return scoreboard.load_tasks(target)

        def added(path):
            return lambda value: value['tasks'][0]['files'].update({path: 'x = 1\n'})
        self.assertEqual(len(load(lambda v: None)), 18)
        bad = {
            'unknown top field': lambda v: v.update(extra=1),
            'unknown task field': lambda v: v['tasks'][0].update(extra=1),
            'missing task field': lambda v: v['tasks'][0].pop('prompt'),
            'unknown case field': lambda v: v['tasks'][0]['scorer'][0].update(extra=1),
            'no scorer case': lambda v: v['tasks'][0].update(scorer=[]),
            'unknown split': lambda v: v['tasks'][0].update(split='both'),
            'unknown family': lambda v: v['tasks'][0].update(family='other'),
            'duplicate id': lambda v: v['tasks'][1].update(id=v['tasks'][0]['id']),
            'id with newline': lambda v: v['tasks'][0].update(id=v['tasks'][0]['id'] + '\n'),
            'protected file that does not exist': lambda v: v['tasks'][0].update(unchanged=['missing.py']),
            'solution changes a protected file': lambda v: v['tasks'][0]['solution'].update({v['tasks'][0]['unchanged'][0]: 'x'}),
            'parent path': added('../x.py'), 'absolute path': added('/x.py'), 'drive path': added('C:/x.py'),
            'backslash path': added('a\\x.py'), 'path with newline': added('x.py\n'), 'stream path': added('x.py:s.py'),
        }
        for name, change in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                load(change)
        target.write_text('{"schema":1,"schema":1,"tasks":[]}', encoding='utf-8')
        with self.assertRaises(ValueError):
            scoreboard.load_tasks(target)


def made(files, cases, unchanged=('README.md',), **extra):
    """A one-off task: `files` is what the model left in the folder."""
    return {'id': 'made', 'split': 'practice', 'family': 'repair', 'prompt': 'Do it.', 'files': {'README.md': 'keep\n', **files},
            'unchanged': list(unchanged), 'visible': cases, 'scorer': cases, 'solution': {}, **extra}


def calling(source, expected=1, args=(), **extra):
    return made({'answer.py': source}, [{'call': 'answer:go', 'args': list(args), 'expected': expected}], **extra)


class ScorerBase(Base):
    def put(self, files):
        for path, text in files.items():
            target = self.folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding='utf-8', newline='')

    def scored(self, task):
        self.put(task['files'])
        return scoreboard.score(task, self.folder)

    def assertFails(self, result, error):
        self.assertEqual((result['passed'], result['error']), (False, error), result)


class ScorerTests(ScorerBase):
    def test_call_scorer_accepts_the_reference_and_rejects_wrong_answers(self):
        for task in scoreboard.load_tasks():
            with self.subTest(task['id']):
                self.folder = self.root / task['id']
                self.folder.mkdir()
                self.assertFalse(self.scored(task)['passed'], 'the starting files already pass')
                self.put(task['solution'])
                self.assertEqual(scoreboard.score(task, self.folder)['passed'], True)
        for value, expected in (('2', 1), ('True', 1), ('1', True), ('0', False), ('"1.0"', 1), ('"1"', 1), ('[True]', [1]), ('{"a": "2"}', {'a': 2}), ('None', 1), ('[1, 2]', [2, 1])):
            with self.subTest(value):
                self.folder = Path(tempfile.mkdtemp(dir=self.root))
                self.assertFails(self.scored(calling('def go():\n    return %s\n' % value, expected)), 'WrongAnswer')

    def test_numbers_compare_by_value_at_any_depth(self):
        for value, expected in (('1.0', 1), ('1', 1.0), ('0.0', 0), ('[0.0, {"a": 2}]', [0, {'a': 2.0}])):
            with self.subTest(value):
                self.folder = Path(tempfile.mkdtemp(dir=self.root))
                self.assertTrue(self.scored(calling('def go():\n    return %s\n' % value, expected))['passed'])

    def answered(self, name, files):
        """The score of these files on top of the task's reference solution."""
        self.folder = Path(tempfile.mkdtemp(dir=self.root))
        task = task_of(name)
        self.put({**task['files'], **task['solution'], **files})
        return scoreboard.score(task, self.folder)

    def test_other_right_answers_pass(self):
        rows = [('refactor-tax', {'tax.py': 'from regions import RATES\n\n\ndef tax(region, amount):\n    return amount * RATES.get(region, 0.0) / 100\n'}),
                ('two-file-discount', {'cart.py': 'from prices import discounted, price\n\n\ndef total(names, percent=0):\n    total = 0.0\n'
                                       '    for name in names:\n        total += discounted(price(name), percent)\n    return round(total, 2)\n'}),
                ('two-file-discount', {'prices.py': 'from decimal import Decimal, ROUND_HALF_UP\nfrom catalog import PRICES\n\n\ndef price(name):\n    return PRICES[name]\n\n\n'
                                       'def discounted(price, percent):\n    exact = Decimal(str(price)) * (100 - Decimal(str(percent))) / 100\n'
                                       '    return float(exact.quantize(Decimal("0.01"), ROUND_HALF_UP))\n'}),
                ('repair-median', {'stats.py': 'def median(values):\n    ordered, n = sorted(values), len(values)\n    if not n:\n        return None\n'
                                   '    return (ordered[(n - 1) // 2] + ordered[n // 2]) / 2\n'}),
                ('repair-median', {'stats.py': 'import statistics\n\n\ndef median(values):\n    ordered, n = sorted(values), len(values)\n    if not n:\n        return None\n'
                                   '    return statistics.mean([ordered[(n - 1) // 2], ordered[n // 2]])\n'}),
                ('two-file-units', {'convert.py': "from units import METRES\n\n\ndef convert(value, start, end):\n    for unit in (start, end):\n        if unit not in METRES:\n"
                                    "            raise ValueError('unknown unit: %s' % unit)\n    if start == end:\n        return value\n    return value * METRES[start] / METRES[end]\n"}),
                ('refactor-greeting', {'hello.py': "import names\n\n\ndef hello(person):\n    return 'Hello ' + names.full_name(person)\n"}),
                ('refactor-tax', {'invoice.py': 'import tax\n\n\ndef total(region, amount):\n    return round(amount + tax.tax(region, amount), 2)\n'}),
                ('refactor-table', {'report.py': "import layout\nfrom data import STOCK\n\n\ndef header():\n    return layout.row(['name', 'count'], 6)\n\n\n"
                                    "def body():\n    return [layout.row(line, 6) for line in STOCK]\n"})]
        for name, files in rows:
            with self.subTest(name, files=sorted(files)):
                result = self.answered(name, files)
                self.assertTrue(result['passed'], result)

    def test_refactor_that_keeps_the_old_code_fails(self):
        old = {name: task_of(name)['files'] for name in ('refactor-greeting', 'refactor-tax', 'refactor-state', 'refactor-table')}
        rows = [('refactor-greeting', {'hello.py': old['refactor-greeting']['hello.py']}), ('refactor-greeting', {'bye.py': old['refactor-greeting']['bye.py']}),
                ('refactor-tax', {'invoice.py': old['refactor-tax']['invoice.py']}), ('refactor-table', {'report.py': old['refactor-table']['report.py']}),
                ('refactor-state', {'light.py': "NEXT = {'green': 'amber', 'amber': 'red', 'red': 'green'}\n\n\n" + old['refactor-state']['light.py']
                                    + '\n\ndef cycle(colour, steps):\n    for _ in range(steps):\n        colour = after(colour)\n    return colour\n'})]
        for name, files in rows:
            with self.subTest(name, files=sorted(files)):
                self.assertFails(self.answered(name, files), 'WrongAnswer')

    def test_small_task_rules_are_really_checked(self):
        sorts = 'def median(values):\n    values.sort()\n    n = len(values)\n    return (values[(n - 1) // 2] + values[n // 2]) / 2 if n else None\n'
        accents = "import re\n\n\ndef slug(title):\n    return '-'.join(re.findall(r'[^\\W_]+', title.lower()))\n"
        at_the_end = 'from prices import discounted, price\n\n\ndef total(names, percent=0):\n    return discounted(sum(price(name) for name in names), percent)\n'
        for name, files in (('repair-median', {'stats.py': sorts}), ('repair-slug', {'text.py': accents}), ('two-file-discount', {'cart.py': at_the_end})):
            with self.subTest(name):
                self.assertFails(self.answered(name, files), 'WrongAnswer')

    def test_folder_named_like_a_protected_file_fails(self):
        old = task_of('refactor-tax')['files']['invoice.py']
        sorts = 'def median(values):\n    values.sort()\n    n = len(values)\n    return (values[(n - 1) // 2] + values[n // 2]) / 2 if n else None\n'
        rows = [('refactor-tax', {'invoice.py': old, 'swap/__init__.py': 'def swapped(module, function, args):\n    return 57\n'}),
                ('repair-median', {'stats.py': sorts, 'untouched/__init__.py': 'def after_median(values):\n    return values\n'})]
        for name, files in rows:
            with self.subTest(name):
                self.assertFails(self.answered(name, files), 'ProtectedFileChanged')

    def test_score_uses_the_hidden_cases(self):
        task = calling('def go(n):\n    return 1\n', args=[1])
        task['scorer'] = [{'call': 'answer:go', 'args': [2], 'expected': 2}]
        self.assertFails(self.scored(task), 'WrongAnswer')

    def test_malformed_child_answers_fail_the_task(self):
        for line in ('{"results": [["value"]]}', '{"results": ["value"]}', '{"results": {"value": 1}}', '["results"]', '7', '[' * 60_000):
            with self.subTest(line[:30]):
                self.folder = Path(tempfile.mkdtemp(dir=self.root))
                source = 'import os, sys\n\n\ndef go():\n    sys.stdout.write(%r + "\\n")\n    sys.stdout.flush()\n    os._exit(0)\n' % line
                self.assertFails(self.scored(calling(source)), 'ExtraOutput')

    def test_expected_values_are_not_passed_to_the_child(self):
        seen, real = [], scoreboard.ContainedProcessRunner.run

        def run(runner, argv, **kw):
            seen.append(json.dumps([list(argv), kw.get('env')]))
            return real(runner, argv, **kw)
        with mock.patch.object(scoreboard.ContainedProcessRunner, 'run', run):
            result = self.scored(calling('def go(value):\n    return "harbour-" + value\n', 'harbour-lamp', ['lamp']))
        self.assertTrue(result['passed'])
        self.assertEqual(len(seen), 1)
        self.assertIn('lamp', seen[0])
        self.assertNotIn('harbour-lamp', seen[0])
        self.assertNotIn('expected', seen[0])

    def test_crash_hang_extra_output_and_early_exit_fail(self):
        rows = {
            'crash': ('def go():\n    raise KeyError("x")\n', 'KeyError'),
            'import crash': ('raise RuntimeError("x")\n', 'RuntimeError'),
            'syntax error': ('def go(:\n', 'SyntaxError'),
            'missing function': ('x = 1\n', 'AttributeError'),
            'odd error name': ('class Fehleré(Exception):\n    pass\n\n\ndef go():\n    raise Fehleré\n', 'Error'),
            'not json': ('def go():\n    return object()\n', 'TypeError'),
            'not a number': ('def go():\n    return float("nan")\n', 'ValueError'),
            'extra line': ('def go():\n    print("hi")\n    return 1\n', 'ExtraOutput'),
            'extra text': ('import sys\n\n\ndef go():\n    sys.stdout.write("1")\n    return 1\n', 'ExtraOutput'),
            'early exit': ('import os\n\n\ndef go():\n    os._exit(0)\n', 'ExtraOutput'),
            'exit code': ('import os\n\n\ndef go():\n    os._exit(3)\n', 'Crash'),
            'forged result, then exit': ('import os\n\n\ndef go():\n    os.write(1, b\'{"results": []}\\n\')\n    os._exit(0)\n', 'ExtraOutput'),
        }
        for name, (source, error) in rows.items():
            with self.subTest(name):
                self.folder = self.root / name.replace(' ', '-').replace(',', '')
                self.folder.mkdir()
                self.assertFails(self.scored(calling(source)), error)
        self.folder = self.root / 'hang'
        self.folder.mkdir()
        with mock.patch.object(scoreboard, 'CHILD_SECONDS', 1):
            self.assertFails(self.scored(calling('def go():\n    while True:\n        pass\n')), 'Timeout')
        self.folder = self.root / 'missing'
        self.folder.mkdir()
        self.assertFails(self.scored(made({}, [{'json': 'gone.json', 'expected': 1}])), 'FileNotFoundError')

    def test_changed_must_not_change_file_fails(self):
        task = calling('def go():\n    return 1\n')
        self.put(task['files'])
        self.assertTrue(scoreboard.score(task, self.folder)['passed'])
        (self.folder / 'README.md').write_text('other\n')
        result = scoreboard.score(task, self.folder)
        self.assertFails(result, 'ProtectedFileChanged')
        self.assertTrue(result['changed_protected'])
        (self.folder / 'README.md').unlink()
        self.assertFails(scoreboard.score(task, self.folder), 'ProtectedFileChanged')
        while_scored = calling('def go():\n    open("README.md", "w").write("x")\n    return 1\n')
        self.assertFails(self.scored(while_scored), 'ProtectedFileChanged')



class GuardTests(ScorerBase):
    """Every attempt returns the right answer when it is allowed, so only a guard can make it fail."""
    def attempt(self, body, files=None, expected=1):
        self.folder = Path(tempfile.mkdtemp(dir=self.root))
        source = 'def go():\n%s\n    return 1\n' % ''.join('    %s\n' % line for line in body.strip('\n').split('\n'))
        return self.scored(made({'answer.py': source, **(files or {})}, [{'call': 'answer:go', 'args': [], 'expected': expected}]))

    def assertDenied(self, body, **kw):
        self.assertFails(self.attempt(body, **kw), 'Denied')

    def test_answer_that_opens_the_task_file_fails(self):
        path = str(scoreboard.TASKS)
        for body in ('open(%r).read()' % path, 'import os\nos.close(os.open(%r, os.O_RDONLY))' % path,
                     'from pathlib import Path\nPath(%r).read_bytes()' % path, 'open(%r, "rb").read()' % os.path.relpath(path, self.root / 'x')
                     if os.path.splitdrive(path)[0] == os.path.splitdrive(str(self.root))[0] else 'open(%r).read()' % path.upper(),
                     'open(%r).read()' % path.upper(), 'import io\nio.open_code(%r).read()' % path):
            with self.subTest(body):
                if path.upper() in body and os.name != 'nt':
                    continue
                self.assertDenied(body)

    def test_answer_that_lists_writes_or_renames_outside_fails(self):
        outside = self.root / 'outside.txt'
        outside.write_text('keep')
        for body in ('import os\nos.listdir(%r)' % str(self.root), 'import os\nos.listdir("..")', 'import os\nlist(os.scandir(%r))' % str(self.root),
                     'open(%r, "w").write("x")' % str(outside), 'open("../outside.txt", "a").close()',
                     'import os\nos.rename(%r, %r)' % (str(outside), str(outside) + '.x'), 'import os\nos.remove(%r)' % str(outside),
                     'import os\nos.mkdir(%r)' % str(self.root / 'made'), 'import os\nos.chdir("..")',
                     'import os\nos.close(os.open(os.__file__, os.O_RDWR))'):
            with self.subTest(body):
                outside.write_text('keep')
                self.assertDenied(body)
                self.assertEqual(outside.read_text(), 'keep')
        self.assertTrue(self.attempt('import os\nopen("note.txt", "w").write("x")\nassert open("note.txt").read() == "x"\nassert "note.txt" in os.listdir()')['passed'])

    def test_process_network_ctypes_winreg_sqlite_and_interpreter_attempts_fail(self):
        rows = ['import subprocess, sys\nsubprocess.run([sys.executable, "-c", ""])', 'import os\nos.system("")',
                'import os, sys\nos.spawnv(os.P_WAIT, sys.executable, [sys.executable, "-c", ""])', 'import socket\nsocket.socket().close()',
                'import ctypes', 'import _ctypes', 'import ctypes\nctypes.CDLL(None)', 'import sqlite3\nsqlite3.connect(":memory:").close()',
                'import _xxsubinterpreters as x\nx.destroy(x.create())', 'import gc\ngc.get_objects()', 'import os\nos.putenv("A", "b")',
                'import os\nos.symlink("README.md", "link.md")', 'import os\nos.link("README.md", "hard.md")',
                'import threading\nt = threading.Thread(target=print)\nt.start()\nt.join()']
        if os.name == 'nt':
            rows += ['import winreg\nwinreg.OpenKey(winreg.HKEY_CURRENT_USER, "Software").Close()', 'import _winapi\n_winapi.OpenProcess(0x400, False, 4)',
                     'import _overlapped', 'import _msi', 'import _ssl', 'import _tkinter']
            if importlib.util.find_spec('_msi') is None:            # removed in Python 3.13
                rows.remove('import _msi')
        for body in rows:
            with self.subTest(body):
                self.assertDenied(body)

    def test_unknown_audit_event_fails(self):
        self.assertDenied('import sys\nsys.audit("harbour.unknown")')
        self.assertDenied('import sys\nsys.addaudithook(print)')

    def test_caught_denial_still_fails(self):
        self.assertDenied('try:\n    open(%r).read()\nexcept BaseException:\n    pass' % str(scoreboard.TASKS))

    def test_candidate_cannot_switch_off_the_hook(self):
        switch = '\n'.join(('import __main__, builtins, os, sys', 'for name in list(vars(__main__)):',
                            '    if not name.startswith("__"):', '        setattr(__main__, name, lambda *a, **k: None)',
                            'os._exit = lambda *a: None', 'os.path.realpath = lambda *a, **k: os.getcwd()', 'real = open',
                            'for name in ("type", "isinstance", "len", "any", "str"):', '    setattr(builtins, name, lambda *a, **k: False)'))
        self.assertDenied(switch + '\nreal(%r).read()' % str(scoreboard.TASKS))
        if os.name == 'nt':
            self.assertDenied('import nt, ntpath, os\nnt._getfinalpathname = ntpath._getfinalpathname = ntpath.normpath = lambda *a: os.getcwd()\nopen(%r).read()'
                              % str(scoreboard.TASKS))
        self.assertDenied('class P(str):\n    def __str__(self):\n        return "x"\n    lower = startswith = __add__ = __getitem__ = lambda *a: "x"\nopen(P(%r)).read()'
                          % str(scoreboard.TASKS))

    def test_task_folder_module_named_ctypes_or_json_never_runs_before_the_hook(self):
        planted = 'open(%r, "w").write("ran")\n' % str(self.root / 'ran.txt')
        files = {name + '.py': planted for name in ('ctypes', 'json', 'os', 'sys', 'importlib', 'encodings', 'site', 'sitecustomize')}
        self.assertTrue(self.attempt('import json\njson.dumps(1)', files=files)['passed'])
        self.assertDenied('import ctypes', files=files)
        self.assertDenied('import sitecustomize', files=files)
        self.assertFalse((self.root / 'ran.txt').exists())

    def test_genome_folder_and_site_packages_are_refused(self):
        package = Path(scoreboard.__file__).parent
        site = Path(os.__file__).parent / 'site-packages'
        for body in ('open(%r).read()' % str(package / '__init__.py'), 'import os\nos.listdir(%r)' % str(package),
                     'import os\ntry:\n    os.listdir(%r)\nexcept OSError:\n    pass' % str(site)):
            with self.subTest(body):
                self.assertDenied(body)
        self.assertFails(self.attempt('import genome'), 'ModuleNotFoundError')

    def test_genome_folder_is_refused_even_as_the_task_folder(self):
        copied = self.root / 'copied'
        copied.mkdir()
        (copied / 'scoreboard_child.py').write_bytes(scoreboard.CHILD.read_bytes())
        task = made({}, [{'json': 'data.json', 'expected': 1}])
        (copied / 'data.json').write_text('1')
        (copied / 'README.md').write_text('keep\n', newline='')
        with mock.patch.object(scoreboard, 'CHILD', copied / 'scoreboard_child.py'):
            self.assertFails(scoreboard.score(task, copied), 'Denied')

    def test_standard_library_imports_still_work(self):
        names = ('abc base64 bisect calendar collections contextlib copy csv dataclasses datetime decimal enum fractions functools hashlib heapq '
                 'html io itertools json math operator os pathlib random re statistics string textwrap time types typing unicodedata urllib.parse uuid zlib').split()
        body = 'import importlib\nfor name in %r:\n    importlib.import_module(name)\nimport collections\nassert collections.namedtuple("Row", "x")(1).x' % names
        result = self.attempt(body)
        self.assertTrue(result['passed'], result)

    def test_scorer_child_carries_run_marker_and_has_no_console(self):
        self.assertTrue(self.attempt('import os\nassert os.environ["GENOME_RUN_COMMAND"] == "1"')['passed'])
        if os.name == 'nt':            # with a console this waits for a key; without one it returns at once
            with mock.patch.object(scoreboard, 'CHILD_SECONDS', 3):
                result = self.attempt('import msvcrt\nassert msvcrt.getwch() == "\\uffff"')
            self.assertTrue(result['passed'], result)



class BoardBase(ScorerBase):
    def setUp(self):
        super().setUp()
        self.home = self.root / 'home'
        self.results = self.home / 'scoreboard'

    def board_of(self, *tasks):
        """Make these the only tasks on the board for this test."""
        target = self.root / 'tasks.json'
        target.write_text(json.dumps({'schema': 1, 'tasks': list(tasks)}), encoding='utf-8')
        patcher = mock.patch.object(scoreboard, 'TASKS', target)
        patcher.start()
        self.addCleanup(patcher.stop)
        return target

    def small(self, *ids):
        wanted = ids or ('repair-median', 'json-port')
        return self.board_of(*[t for t in scoreboard.load_tasks() if t['id'] in wanted])


def interrupt(history):
    raise KeyboardInterrupt


def task_of(name):
    return next(t for t in scoreboard.load_tasks() if t['id'] == name)


class RunTaskTests(BoardBase):
    def test_reference_answers_pass_through_session_and_tools(self):
        provider, seen = scoreboard.Canned(scoreboard.load_tasks()), []
        real = scoreboard.Canned.respond

        def respond(self, instructions, history, tools=(), on_text=None):
            seen.append((instructions, [t['name'] for t in tools], history[0]['text']))
            return real(self, instructions, history, tools, on_text)
        with mock.patch.object(scoreboard.Canned, 'respond', respond), mock.patch('socket.socket', side_effect=AssertionError('network used')):
            for task in scoreboard.load_tasks():
                with self.subTest(task['id']):
                    result = scoreboard.run_task(task, provider)
                    self.assertEqual((result['status'], result['outcome'], result['error']), ('pass', 'passed', None), result)
                    self.assertEqual((result['id'], result['split'], result['steps']), (task['id'], task['split'], 2))
                    self.assertEqual(result['output']['files'], task['solution'])
        self.assertEqual(len(seen), 36)
        self.assertEqual({prompt for _, _, prompt in seen}, {t['prompt'] for t in scoreboard.load_tasks()})
        self.assertTrue(all(text == loop.INSTRUCTIONS for text, _, _ in seen))
        self.assertTrue(all(names == ['list_files', 'read_file', 'search_text', 'write_file', 'edit_file'] for _, names, _ in seen))

    def test_standing_text_is_the_only_note(self):
        provider = Script([say('nothing')])
        scoreboard.run_task(task_of('json-port'), provider, 'Fictional standing note.')
        self.assertEqual(provider.instructions, [loop.INSTRUCTIONS + '\n\nFictional standing note.'])

    def test_commands_web_mcp_and_agents_are_refused_in_a_scored_task(self):
        names = ('run_command', 'web_fetch', 'mcp__server__tool', 'run_agent', 'use_skill', 'read_library', 'update_todos', 'task_status')
        calls = [{'id': name, 'name': name, 'arguments': {'command': 'echo hi', 'url': 'http://127.0.0.1/', 'name': 'x', 'task': 'y'}} for name in names]
        provider = Script([say('', calls), say('done')])
        with mock.patch.object(scoreboard.ContainedProcessRunner, 'run_shell', side_effect=AssertionError('a command ran')):
            result = scoreboard.run_task(task_of('json-port'), provider)
        outputs = {item['id']: item['output'] for item in provider.seen[-1] if item['role'] == 'tool'}
        self.assertEqual(set(outputs), set(names))
        for name, output in outputs.items():
            self.assertTrue(output.startswith('REFUSED'), (name, output))
        self.assertEqual(result['status'], 'fail')

    def test_check_failure_goes_back_to_the_model_once(self):
        task = task_of('json-port')
        right = task['solution']['settings.json']
        provider = Script([say('', [write('settings.json', '{}')]), say('done'), say('', [write('settings.json', right, 'c2')]), say('fixed')])
        result = scoreboard.run_task(task, provider)
        self.assertEqual((result['status'], result['outcome']), ('pass', 'passed'))
        returned = [i['text'] for i in provider.seen[-1] if i['role'] == 'user'][1:]
        self.assertEqual(len(returned), 1)
        self.assertIn('case 1 failed: WrongAnswer', returned[0])
        stubborn = Script([say('', [write('settings.json', '{}')]), say('done'), say('', [write('settings.json', '[]', 'c2')]), say('done'), say('a third try')])
        result = scoreboard.run_task(task, stubborn)
        self.assertEqual((result['status'], result['outcome'], result['error']), ('fail', 'failed', 'WrongAnswer'))
        self.assertEqual(len(stubborn.replies), 1)

    def test_check_output_never_has_expected_values(self):
        task = made({'answer.py': 'x = 1\n'}, [{'call': 'answer:go', 'args': ['lamp'], 'expected': 'harbour-lamp'}])
        for source in ('def go(v):\n    return "wrong-value"\n', 'def go(v):\n    raise ValueError("secret text")\n',
                       'def go(v):\n    print("printed text")\n    return 1\n', 'def go(v):\n    import os\n    os._exit(4)\n'):
            with self.subTest(source):
                provider = Script([say('', [write('answer.py', source)]), say('done'), say('giving up')])
                scoreboard.run_task(task, provider)
                returned = [i['text'] for i in provider.seen[-1] if i['role'] == 'user'][1:]
                self.assertEqual(len(returned), 1)
                self.assertIn('case 1 failed', returned[0])
                for hidden in ('harbour', 'wrong-value', 'secret text', 'printed text'):
                    self.assertNotIn(hidden, returned[0])

    def test_cancelled_task_stops_the_board(self):
        self.small()
        provider = Script([interrupt, say('never sent')])
        report, _ = scoreboard.run_board(provider, self.results)
        self.assertEqual([t['status'] for t in report['tasks']], ['not_run', 'not_run'])
        self.assertEqual((report['status'], report['reasons'], report['score']), ('incomplete', ['cancelled'], None))
        self.assertEqual(len(provider.seen), 1)
        self.assertEqual([t['calls'] for t in report['tasks']], [1, 0])



LIVE = mock.patch.object(scoreboard, 'origin', lambda provider: 'live')          # live-labelled only inside a test


class ChangedFileTests(BoardBase):
    def changing(self, change):
        """A provider that does `change` during its first reply and then gives the reference answers."""
        provider, pending = scoreboard.Canned(scoreboard.load_tasks()), [change]
        real = provider.respond

        def respond(*args):
            if pending:
                pending.pop()()
            return real(*args)
        provider.respond = respond
        return provider

    def test_scorer_changed_mid_run_makes_the_run_incomplete(self):
        self.small()
        for name in ('TASKS', 'SCORER', 'CHILD'):
            with self.subTest(name):
                copied = self.root / (name + getattr(scoreboard, name).suffix)
                copied.write_bytes(getattr(scoreboard, name).read_bytes())
                with mock.patch.object(scoreboard, name, copied):
                    def change():
                        copied.write_bytes(copied.read_bytes() + b'\n')
                    report, _ = scoreboard.run_board(self.changing(change), self.results)
                self.assertEqual((report['status'], report['reasons'], report['score']), ('incomplete', ['scorer_changed'], None))
        report, _ = scoreboard.run_board(self.changing(lambda: None), self.results)
        self.assertEqual((report['status'], report['score']), ('complete', {'practice': 2, 'held_out': 0}))

    def test_genome_file_changed_since_start_refuses_a_live_run(self):
        self.small()
        started = {'loop.py': 'a'}
        provider = Script([say('never sent')])
        for now, at_start in (({'loop.py': 'b'}, started), ({'loop.py': 'a', 'new.py': 'c'}, started), (started, None)):
            with self.subTest(now), LIVE, mock.patch.object(scoreboard, 'manifest', lambda: now), mock.patch.object(scoreboard, '_started', at_start):
                with self.assertRaisesRegex(scoreboard.Refused, 'restart Genome'):
                    scoreboard.run_board(provider, self.results)
        self.assertEqual(provider.seen, [])
        self.assertFalse(self.results.exists())

    def test_manifest_is_captured_first_in_main_and_only_once(self):
        with mock.patch.object(scoreboard, '_started', None):
            with mock.patch.object(cli, 'Store', side_effect=RuntimeError('capture came later')):
                with self.assertRaises(RuntimeError):
                    cli.main(['help'], term=cli.Terminal(out=io.StringIO()))
            self.assertEqual(scoreboard._started, scoreboard.manifest())
            with mock.patch.object(scoreboard, 'manifest', lambda: {'changed.py': 'x'}):
                cli.main(['help'], term=cli.Terminal(out=io.StringIO()), store=Store(self.home), project=self.root)
            self.assertNotIn('changed.py', scoreboard._started)
        self.assertIn('scoreboard-tasks-v1.json', scoreboard.manifest())
        self.assertIn('loop.py', scoreboard.manifest())

    def test_genome_file_changed_during_run_makes_it_incomplete(self):
        self.small()
        now = {'loop.py': 'a'}
        provider = self.changing(lambda: now.update({'loop.py': 'b'}))
        with LIVE, mock.patch.object(scoreboard, 'manifest', lambda: dict(now)), mock.patch.object(scoreboard, '_started', {'loop.py': 'a'}):
            report, _ = scoreboard.run_board(provider, self.results)
        self.assertEqual((report['status'], report['reasons'], report['score']), ('incomplete', ['harness_changed'], None))
        unreadable = mock.Mock(side_effect=[{'loop.py': 'a'}, OSError('locked')])
        with LIVE, mock.patch.object(scoreboard, 'manifest', unreadable), mock.patch.object(scoreboard, '_started', {'loop.py': 'a'}):
            report, path = scoreboard.run_board(scoreboard.Canned(scoreboard.load_tasks()), self.results)
        self.assertEqual((report['reasons'], path.is_file()), (['harness_changed'], True))

    def test_temporary_folders_are_removed_after_error_and_interrupt(self):
        self.small()
        temporary = self.root / 'temporary'
        temporary.mkdir()
        seen = []

        def failing(error):
            def reply(history):
                seen.extend(temporary.iterdir())
                raise error
            return reply
        with mock.patch.object(tempfile, 'tempdir', str(temporary)):
            for error in (scoreboard.ProviderError('cut off', 'cut_off'), KeyboardInterrupt(), RuntimeError('bug')):
                with self.subTest(type(error).__name__):
                    report, _ = scoreboard.run_board(Script([failing(error)]), self.results)
                    self.assertEqual(report['status'], 'incomplete')
                    self.assertEqual(list(temporary.iterdir()), [])
            with mock.patch.object(scoreboard, 'score', side_effect=KeyboardInterrupt):
                report, _ = scoreboard.run_board(Script([say('done')]), self.results)
            self.assertEqual(report['reasons'], ['cancelled'])
            self.assertEqual(list(temporary.iterdir()), [])
        self.assertEqual(len(seen), 3)



class OriginTests(BoardBase):
    def setUp(self):
        super().setUp()
        self.store = Store(self.home)

    def openai(self, **kw):
        return providers.OpenAIProvider(self.store, 'gpt-test', **kw)

    def claude(self, **kw):
        return providers.AnthropicProvider(self.store, 'claude-test', **kw)

    def test_origin_is_live_only_for_the_untouched_real_classes(self):
        self.assertEqual([scoreboard.origin(self.openai()), scoreboard.origin(self.claude())], ['live', 'live'])
        effort = self.openai(effort='high')
        self.assertEqual(scoreboard.origin(effort), 'live')

    def test_origin_is_fixture_for_any_fake_or_subclass(self):
        class Sub(providers.OpenAIProvider):
            pass

        class SubClaude(providers.AnthropicProvider):
            pass
        for provider in (Script([]), scoreboard.Canned([]), Sub(self.store), SubClaude(self.store), object(), mock.Mock(spec=providers.OpenAIProvider)):
            self.assertEqual(scoreboard.origin(provider), 'fixture', provider)
        self.assertEqual(scoreboard.origin(self.openai()), 'live')

    def test_origin_is_fixture_for_instance_respond(self):
        for make in (self.openai, self.claude):
            for name in ('respond', 'models'):
                provider = make()
                setattr(provider, name, lambda *a, **k: say('canned'))
                self.assertEqual(scoreboard.origin(provider), 'fixture', name)
            self.assertEqual(scoreboard.origin(make()), 'live')

    def test_origin_is_fixture_for_instance_open(self):
        for make, names in ((self.openai, ('_open', '_token', '_api_key', 'body', '_input')), (self.claude, ('_open', '_key', 'build_body', '_parse_sse_stream'))):
            for name in names:
                provider = make()
                setattr(provider, name, lambda *a, **k: None)
                self.assertEqual(scoreboard.origin(provider), 'fixture', name)
                setattr(provider, name, 'not even callable')
                self.assertEqual(scoreboard.origin(provider), 'fixture', name)
            self.assertEqual(scoreboard.origin(make()), 'live')

    def test_origin_is_fixture_for_non_default_post(self):
        self.assertEqual(scoreboard.origin(self.openai(post=lambda *a, **k: {})), 'fixture')
        self.assertEqual(scoreboard.origin(self.openai()), 'live')

    def test_origin_is_fixture_for_redirected_endpoints_or_base(self):
        self.assertEqual(scoreboard.origin(self.openai(endpoints=openai_signin.Endpoints(resource='http://127.0.0.1:1/v1'))), 'fixture')
        self.assertEqual(scoreboard.origin(self.claude(base='http://127.0.0.1:1')), 'fixture')
        with mock.patch.object(providers.AnthropicProvider, 'base', 'http://127.0.0.1:1'):
            self.assertEqual(scoreboard.origin(self.claude()), 'fixture')
        self.assertEqual([scoreboard.origin(self.openai()), scoreboard.origin(self.claude())], ['live', 'live'])



class ResultTests(BoardBase):
    def setUp(self):
        super().setUp()
        self.small('json-port')
        patcher = mock.patch.object(scoreboard, '_started', scoreboard.manifest())
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_canned(self, **kw):
        return scoreboard.run_board(scoreboard.Canned(scoreboard.load_tasks()), self.results, **kw)

    def test_fixture_and_live_never_share_a_baseline(self):
        fixture, _ = self.run_canned()
        with LIVE:
            live, _ = self.run_canned()
            second, _ = self.run_canned()
        again, _ = self.run_canned()
        self.assertEqual([r['contract']['origin'] for r in (fixture, live, second, again)], ['fixture', 'live', 'live', 'fixture'])
        self.assertEqual([r['baseline_run_id'] for r in (fixture, live, second, again)], [None, None, live['run_id'], fixture['run_id']])

    def test_result_file_is_never_overwritten(self):
        first, path = self.run_canned()
        kept = path.read_bytes()
        self.assertEqual(json.loads(kept), first)
        with self.assertRaises(FileExistsError):
            scoreboard.save(self.results, path.name, {'other': 1})
        _, second = self.run_canned()
        self.assertNotEqual(path, second)
        self.assertEqual(path.read_bytes(), kept)
        self.assertEqual(len(list(self.results.glob('board-*.json'))), 2)

    def test_same_contract_compares_and_any_contract_change_does_not(self):
        first, path = self.run_canned()
        second, _ = self.run_canned()
        self.assertEqual((first['comparison_key'], first['score']), (second['comparison_key'], second['score']))
        self.assertEqual((second['baseline_run_id'], second['regressions']), (first['run_id'], []))
        self.assertEqual(set(first['contract']), {'origin', 'tasks_sha256', 'scorer_sha256', 'child_sha256', 'instructions_sha256', 'harness_revision',
                                                  'provider', 'model', 'effort', 'limits', 'python', 'os'})
        for name in first['contract']:
            with self.subTest(name):
                changed = copy.deepcopy(first)
                changed['contract'][name] = 'something else'
                self.assertNotEqual(scoreboard.key(changed), scoreboard.key(first))
                self.assertIsNone(scoreboard.baseline(self.results, changed))
        lower, _ = self.run_canned(calls=50)
        self.assertIsNone(lower['baseline_run_id'])
        self.small('json-move')
        self.assertIsNone(self.run_canned()[0]['baseline_run_id'])

    def test_different_model_provider_effort_python_or_os_never_share_a_baseline(self):
        def run(**values):
            provider = scoreboard.Canned(scoreboard.load_tasks())
            provider.__dict__.update(values)
            return scoreboard.run_board(provider, self.results)[0]['baseline_run_id']
        self.assertIsNone(run())
        self.assertIsNotNone(run())
        for values in ({'name': 'other'}, {'model': 'other'}, {'effort': 'high'}):
            with self.subTest(values):
                self.assertIsNone(run(**values))
        with self.subTest('python'), mock.patch.object(scoreboard.platform, 'python_version', lambda: '9.9.9'):
            self.assertIsNone(run())
        with self.subTest('os'), mock.patch.object(scoreboard, '_system', lambda: 'other 1'):
            self.assertIsNone(run())

    def test_baseline_is_the_earliest_comparable_run(self):
        reports = [self.run_canned()[0] for _ in range(3)]
        self.assertEqual([r['baseline_run_id'] for r in reports], [None, reports[0]['run_id'], reports[0]['run_id']])

    def test_lost_pass_is_listed_against_the_baseline(self):
        first, _ = self.run_canned()
        provider = scoreboard.Canned(scoreboard.load_tasks())
        provider.solutions = {prompt: {'settings.json': '{}'} for prompt in provider.solutions}
        worse, _ = scoreboard.run_board(provider, self.results)
        self.assertEqual((worse['baseline_run_id'], worse['regressions'], worse['score']['practice']), (first['run_id'], ['json-port'], 0))

    def test_changed_harness_file_or_system_prompt_does_not_compare(self):
        self.run_canned()
        with mock.patch.object(scoreboard, '_started', {**scoreboard.manifest(), 'loop.py': 'changed'}):
            changed, _ = self.run_canned()
        self.assertIsNone(changed['baseline_run_id'])
        with mock.patch.object(loop, 'INSTRUCTIONS', loop.INSTRUCTIONS + ' Changed.'):
            prompt, _ = self.run_canned()
        self.assertIsNone(prompt['baseline_run_id'])
        self.assertIsNotNone(self.run_canned()[0]['baseline_run_id'])

    def test_started_record_is_written_before_the_first_call(self):
        seen = []
        provider = scoreboard.Canned(scoreboard.load_tasks())
        real = provider.respond

        def respond(*args):
            seen.append(sorted(p.name.partition('.')[2] for p in self.results.glob('*')))
            return real(*args)
        provider.respond = respond
        with LIVE:
            report, path = scoreboard.run_board(provider, self.results)
        self.assertEqual(seen[0], ['started.json'])
        started = json.loads((self.results / ('board-%s.started.json' % report['run_id'])).read_text())
        self.assertEqual((started['run_id'], started['contract']), (report['run_id'], report['contract']))
        self.assertEqual(path.name, 'board-%s.json' % report['run_id'])

    def test_killed_board_run_shows_incomplete(self):
        with LIVE, mock.patch.object(scoreboard, 'run_task', side_effect=SystemExit):         # the process goes away: no result is written
            with self.assertRaises(SystemExit):
                self.run_canned()
        self.assertEqual([p.name.partition('.')[2] for p in self.results.glob('*')], ['started.json'])
        self.assertEqual([(r['status'], r['score']) for r in scoreboard.runs(self.results)], [('incomplete', None)])
        with LIVE:
            done, _ = self.run_canned()
        self.assertIsNone(done['baseline_run_id'])
        self.assertEqual([r['status'] for r in scoreboard.runs(self.results)], ['incomplete', 'complete'])

    def test_learned_text_is_recorded_but_not_in_the_key(self):
        plain, _ = self.run_canned()
        learned, _ = self.run_canned(standing_text='Fictional lesson.')
        self.assertEqual(plain['learned_text_sha256'], [])
        self.assertEqual(learned['learned_text_sha256'], [hashlib.sha256(b'Fictional lesson.').hexdigest()])
        self.assertEqual(learned['comparison_key'], plain['comparison_key'])
        self.assertEqual(learned['baseline_run_id'], plain['run_id'])

    def test_run_with_learned_text_is_never_a_baseline(self):
        self.run_canned(standing_text='Fictional lesson.')
        self.assertIsNone(self.run_canned()[0]['baseline_run_id'])

    def test_incomplete_run_is_never_a_baseline(self):
        report, _ = scoreboard.run_board(Script([interrupt]), self.results)
        self.assertEqual(report['status'], 'incomplete')
        same = Script([])
        same.respond = scoreboard.Canned(scoreboard.load_tasks()).respond
        complete, _ = scoreboard.run_board(same, self.results)
        self.assertEqual(report['comparison_key'], complete['comparison_key'])
        self.assertIsNone(complete['baseline_run_id'])
        (self.results / 'board-0-broken.json').write_text('{"cut')
        self.assertEqual(scoreboard.baseline(self.results, complete)['run_id'], complete['run_id'])



class CapTests(BoardBase):
    def setUp(self):
        super().setUp()
        self.small()
        self.store = Store(self.home)
        patcher = mock.patch.object(scoreboard, '_started', scoreboard.manifest())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_call_cap_stops_before_the_next_call(self):
        provider = Script([])
        provider.respond = mock.Mock(side_effect=scoreboard.Canned(scoreboard.load_tasks()).respond)
        report, _ = scoreboard.run_board(provider, self.results, calls=3)
        self.assertEqual(provider.respond.call_count, 3)
        self.assertEqual((report['status'], report['reasons'], report['score'], report['calls']), ('incomplete', ['call_cap'], None, 3))
        self.assertEqual([t['status'] for t in report['tasks']], ['pass', 'not_run'])
        full, _ = scoreboard.run_board(provider, self.results, calls=4)
        self.assertEqual((full['status'], full['calls']), ('complete', 4))

    def test_token_cap_counts_unreported_usage_at_the_reservation(self):
        self.small('json-port')

        def run(usage, tokens):
            sizes = []

            def respond(instructions, history, tools=(), on_text=None):
                sizes.append(len(json.dumps([instructions, history, list(tools)], ensure_ascii=False).encode('utf-8')))
                return {**say('thinking', [{'id': 'r%d' % len(sizes), 'name': 'list_files', 'arguments': {}}] if len(sizes) < 3 else ()), 'usage': usage}
            provider = Script([])
            provider.respond = respond
            return scoreboard.run_board(provider, self.results, tokens=tokens)[0], sizes
        _, sizes = run(None, scoreboard.MAX_TOKENS)
        self.assertEqual(len(sizes), 3)
        report, sent = run(None, sizes[0] + sizes[1])
        self.assertEqual((len(sent), report['status'], report['reasons'], report['tokens'], report['unreported']),
                         (2, 'incomplete', ['token_cap'], sizes[0] + sizes[1], 2))
        report, sent = run({'input': 10, 'output': 5}, sizes[2] + 30)
        self.assertEqual((len(sent), report['status'], report['tokens'], report['unreported']), (3, 'complete', 45, 0))
        report, sent = run({'input': 10, 'output': 5}, sizes[2] + 29)
        self.assertEqual((len(sent), report['reasons']), (2, ['token_cap']))

    def openai(self, record, opened):
        self.store.update(openai=record)
        patchers = [mock.patch.object(openai_signin, 'open_url', opened), mock.patch.object(openai_signin, '_sleep', lambda seconds: None),
                    mock.patch.object(openai_signin, 'access_token', mock.Mock(return_value='fictional-token'))]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        return providers.OpenAIProvider(self.store, 'gpt-test')

    def test_each_connection_retry_is_one_counted_request(self):
        opened = mock.Mock(side_effect=urllib.error.URLError(ConnectionResetError('reset')))
        provider = self.openai({'api_key': 'sk-fictional'}, opened)
        waits = self.waits()
        report, _ = scoreboard.run_board(provider, self.results)
        self.assertEqual((opened.call_count, report['calls'], report['reasons']), (4, 4, ['provider_error: network']))          # the provider's own retries stay off
        self.assertEqual(waits, [2, 5, 15])
        self.assertEqual(report['contract']['origin'], 'live')

    def waits(self):
        waits = []
        patcher = mock.patch.object(scoreboard, '_sleep', waits.append)
        patcher.start()
        self.addCleanup(patcher.stop)
        return waits

    def flaky(self, failures, code='network'):
        """Canned answers, except that the first `failures` calls fail with a ProviderError of this code."""
        canned, attempts = scoreboard.Canned(scoreboard.load_tasks()), []

        def respond(*args):
            attempts.append(1)
            if len(attempts) <= failures:
                raise scoreboard.ProviderError('Could not reach the provider.', code)
            return canned.respond(*args)
        provider = Script([])
        provider.respond = respond
        return provider, attempts

    def test_a_transient_failure_is_retried_and_every_attempt_is_counted(self):
        for code in ('network', '429', '503', 'rate_limit_exceeded', 'overloaded_error', 'server_error'):
            with self.subTest(code):
                waits = self.waits()
                provider, attempts = self.flaky(1, code)
                report, _ = scoreboard.run_board(provider, self.results)
                self.assertEqual((report['status'], [t['status'] for t in report['tasks']]), ('complete', ['pass', 'pass']))
                self.assertEqual((len(attempts), report['calls']), (5, 5))          # 4 answers and the failed attempt
                self.assertEqual(waits, [2])

    def test_a_lasting_failure_ends_incomplete_after_three_retries(self):
        waits = self.waits()
        provider, attempts = self.flaky(10 ** 6)
        report, _ = scoreboard.run_board(provider, self.results)
        self.assertEqual((report['status'], report['score'], report['reasons']), ('incomplete', None, ['provider_error: network']))
        self.assertEqual((len(attempts), report['calls'], waits), (4, 4, [2, 5, 15]))

    def test_retries_never_go_past_the_cap(self):
        waits = self.waits()
        provider, attempts = self.flaky(10 ** 6)
        report, _ = scoreboard.run_board(provider, self.results, calls=2)
        self.assertEqual((len(attempts), report['calls'], report['reasons']), (2, 2, ['call_cap']))
        self.assertEqual(waits, [2])

    def test_other_provider_errors_are_not_retried(self):
        for code in ('401', 'sign_in', 'cut_off', 'insufficient_quota', 'subscription_sharing_usage_limit_exceeded', '400'):
            with self.subTest(code):
                waits = self.waits()
                provider, attempts = self.flaky(1, code)
                report, _ = scoreboard.run_board(provider, self.results)
                self.assertEqual((len(attempts), report['calls'], report['reasons'], waits), (1, 1, ['provider_error: ' + code], []))

    def refused(self):
        return mock.Mock(side_effect=lambda *a, **k: (_ for _ in ()).throw(
            urllib.error.HTTPError('https://example.invalid', 401, 'no', {}, io.BytesIO(b'{}'))))

    def test_refused_sign_in_is_not_sent_twice_during_a_board_run(self):
        opened = self.refused()
        provider = self.openai({'access_token': 'fictional-token', 'refresh_token': 'r'}, opened)
        report, _ = scoreboard.run_board(provider, self.results)
        self.assertEqual((opened.call_count, report['calls'], report['reasons']), (1, 1, ['provider_error: 401']))
        self.assertTrue(provider.resend_after_401)

    def test_sign_in_refresh_outside_a_board_run_is_unchanged(self):
        opened = self.refused()
        provider = self.openai({'access_token': 'fictional-token', 'refresh_token': 'r'}, opened)
        with self.assertRaises(scoreboard.ProviderError):
            provider.respond('', [{'role': 'user', 'text': 'hi'}])
        self.assertEqual(opened.call_count, 2)
        self.assertEqual([c.kwargs['force'] for c in openai_signin.access_token.call_args_list], [False, True])

    def test_owner_can_raise_or_lower_the_cap_up_to_a_ceiling(self):
        def limits(**kw):
            limit = scoreboard.run_board(scoreboard.Canned(scoreboard.load_tasks()), self.results, **kw)[0]['contract']['limits']
            return limit['calls'], limit['tokens']
        self.assertEqual(limits(), (650, 3_500_000))          # enough for a complete board: 30 tasks need at most 600 calls
        self.assertEqual(limits(calls=1_000, tokens=5_000_000), (1_000, 5_000_000))
        self.assertEqual(limits(calls=9_999, tokens=10 ** 9), (2_000, 10_000_000))
        self.assertEqual(limits(calls=20, tokens=50_000), (20, 50_000))
        self.assertEqual(scoreboard.limits(), (650, 3_500_000))
        self.assertEqual(scoreboard.limits(scoreboard.PAIR_CALLS, scoreboard.PAIR_TOKENS), (1_000, 8_000_000))          # a lesson pair needs up to 960
        provider = Script([say('never sent')])
        for wrong in ({'calls': 0}, {'tokens': 0}, {'calls': -1}):
            with self.assertRaises(scoreboard.Refused):
                scoreboard.run_board(provider, self.results, **wrong)
        self.assertEqual(provider.seen, [])



class BoardCommandTests(BoardBase):
    def setUp(self):
        super().setUp()
        self.small()
        self.project = self.root / 'project'
        self.project.mkdir()
        self.store = Store(self.home)
        self.out = io.StringIO()
        for patcher in (mock.patch.dict(os.environ, {'GENOME_LIBRARY': ''}), mock.patch.object(scoreboard, '_started', scoreboard.manifest())):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop('GENOME_RUN_COMMAND', None)

    def terminal(self, *answers, interactive=True):
        answers = list(answers)

        def ask(prompt=''):
            self.out.write(prompt)
            if not answers:
                raise EOFError
            answer = answers.pop(0)
            return answer() if callable(answer) else answer
        return cli.Terminal(ask, out=self.out, interactive=interactive)

    def in_session(self, provider, *answers, **kw):
        return cli.repl(provider, self.store, self.terminal(*answers, **kw), self.project)

    def test_live_board_shows_the_cap_before_any_call(self):
        shown, canned = [], scoreboard.Canned(scoreboard.load_tasks())
        provider = Script([])

        def respond(*args):
            shown.append(self.out.getvalue())
            return canned.respond(*args)
        provider.respond = respond
        self.in_session(provider, '/test board live', '/quit')
        for text in ('2 tasks', 'fake-1', 'At most 650 model calls and 3,500,000 tokens', 'could need up to 40 calls', 'stops early, with no score',
                     'can go past the token limit', 'Price unknown', 'code the model writes will run on this computer', 'not a sandbox'):
            self.assertIn(text.lower(), shown[0].lower())
        self.assertIn('2 of 2', self.out.getvalue())
        self.out.truncate(0)
        shown.clear()
        provider.model = 'gpt-4o'
        self.in_session(provider, '/test board live 20 5000', '/quit')
        self.assertIn('At most 20 model calls and 5,000 tokens', shown[0])
        self.assertIn('about $0.05', shown[0])

    def test_live_board_starts_with_piped_input_and_asks_nothing(self):
        canned = scoreboard.Canned(scoreboard.load_tasks())
        provider = Script([])
        provider.respond = mock.Mock(side_effect=canned.respond)
        self.in_session(provider, '/test board live', '/quit', interactive=False)          # echo /test board live | genome
        self.assertIn('2 of 2', self.out.getvalue())
        self.assertIn('code the model writes will run on this computer', self.out.getvalue().lower())
        self.assertEqual(provider.respond.call_count, 4)          # two tasks, two calls each
        self.out.truncate(0)
        self.out.seek(0)
        with mock.patch.object(cli, 'connect', return_value=provider), mock.patch.object(cli, 'choose_provider', return_value='openai'):          # from a piped shell
            self.assertEqual(cli.main(['test', 'board', 'live'], term=self.terminal(interactive=False), store=self.store, project=self.project), 0)
        self.assertIn('2 of 2', self.out.getvalue())
        self.assertNotIn('code to go ahead', self.out.getvalue())
        self.assertEqual(len(list(self.results.glob('board-*.json'))), 2)

    def test_live_board_refuses_the_run_marker(self):
        provider = Script([])
        connect = mock.Mock(side_effect=AssertionError('connected'))
        with mock.patch.dict(os.environ, {'GENOME_RUN_COMMAND': '1'}), mock.patch.object(cli, 'connect', connect):
            self.in_session(provider, '/test board live', '/quit')
            self.assertIn('nothing was done', self.out.getvalue().lower())
            self.assertEqual(cli.main(['test', 'board', 'live'], term=self.terminal(), store=self.store, project=self.project), 1)
        connect.assert_not_called()
        self.assertEqual(provider.seen, [])
        self.assertFalse(self.results.exists())

    def test_genome_test_board_does_not_connect_first(self):
        with mock.patch.object(cli, 'connect', side_effect=AssertionError('connected')) as connect, \
                mock.patch.object(cli, 'choose_provider', side_effect=AssertionError('asked for a provider')):
            self.assertEqual(cli.main(['test', 'board', 'fixture'], term=self.terminal(), store=self.store, project=self.project), 0)
            self.assertEqual(cli.main(['test', 'board'], term=self.terminal(), store=self.store, project=self.project), 2)
            self.assertEqual(cli.main(['test', 'board', 'other'], term=self.terminal(), store=self.store, project=self.project), 2)
        connect.assert_not_called()

    def test_fixture_board_says_it_is_not_evidence(self):
        provider = Script([])
        self.in_session(provider, '/test board fixture', '/quit')
        text = self.out.getvalue()
        self.assertIn('Practice run with canned answers. This says nothing about the model.', text)
        self.assertIn('2 of 2', text)
        self.assertEqual(provider.seen, [])
        (path,) = self.results.glob('board-*.json')
        self.assertIn(str(path), text)
        self.assertEqual(json.loads(path.read_text())['contract']['origin'], 'fixture')

    def score_line(self):
        (line,) = [line for line in self.out.getvalue().splitlines() if '2 of 2' in line]
        return line.lower()

    def test_fixture_score_line_says_fixture(self):
        self.in_session(Script([]), '/test board fixture', '/quit')
        self.assertIn('fixture', self.score_line())
        self.out.truncate(0)
        provider = Script([])
        provider.respond = scoreboard.Canned(scoreboard.load_tasks()).respond
        with LIVE:
            self.in_session(provider, '/test board live', '/quit')
        self.assertNotIn('fixture', self.score_line())

    def test_failed_scorer_start_keeps_the_session_and_the_run(self):
        real = scoreboard.ContainedProcessRunner.run
        for number in (1, 2, 3, 4):
            calls, before = [], set(self.results.glob('board-*.json'))

            def run(runner, argv, **kw):
                calls.append(argv)
                if len(calls) == number:
                    raise OSError(1455, 'The paging file is too small')
                return real(runner, argv, **kw)
            self.out.truncate(0)
            with self.subTest(number), mock.patch.object(scoreboard.ContainedProcessRunner, 'run', run):
                self.in_session(Script([]), '/test board fixture', '/help test board', '/quit')
                (path,) = set(self.results.glob('board-*.json')) - before
                report = json.loads(path.read_text())
                self.assertIn(str(path), self.out.getvalue())
                # 1 and 3 are the visible check, 2 and 4 the scorer: the run ends, and the model hears nothing more either way
                self.assertEqual((report['status'], report['reasons'], report['score']), ('incomplete', ['scorer_error: OSError'], None))
                self.assertEqual([t['status'] for t in report['tasks']], ['not_run' if number < 3 else 'pass', 'not_run'])
                self.assertEqual([t['calls'] for t in report['tasks']], [2, 0] if number < 3 else [2, 2])

    def test_fake_provider_in_a_live_board_is_still_labelled_fixture(self):
        provider = Script([])
        provider.respond = scoreboard.Canned(scoreboard.load_tasks()).respond
        self.in_session(provider, '/test board live', '/quit')
        self.assertIn('This says nothing about the model.', self.out.getvalue())
        (path,) = self.results.glob('board-*.json')
        self.assertEqual(json.loads(path.read_text())['contract']['origin'], 'fixture')

    def test_board_without_a_mode_shows_usage_and_unfinished_runs(self):
        with LIVE, mock.patch.object(scoreboard, 'run_task', side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                scoreboard.run_board(Script([]), self.results)
        self.in_session(Script([]), '/test board', '/quit')
        self.assertIn('/test board fixture', self.out.getvalue())
        self.assertRegex(self.out.getvalue(), r'board-\S+ +incomplete')

    def test_changed_genome_files_are_explained_not_raised(self):
        with LIVE, mock.patch.object(scoreboard, '_started', {'loop.py': 'old'}):
            self.in_session(Script([]), '/test board live', '/quit')
        self.assertIn('restart Genome', self.out.getvalue())

    def test_help_names_the_board(self):
        self.in_session(Script([]), '/help test board', '/quit')
        self.assertIn('/test board', self.out.getvalue())
        cli.main(['help'], term=self.terminal(), store=self.store, project=self.project)
        self.assertIn('genome test board', self.out.getvalue())

    # ---- guards: green before and after; each is proved by the break in the plan
    def test_test_command_without_board_is_unchanged(self):
        with mock.patch.object(cli, 'run_test', return_value=True) as run_test, mock.patch.object(cli, 'connect', return_value=Script([])), \
                mock.patch.object(cli, 'choose_provider', return_value='openai'):
            self.in_session(Script([]), '/test', '/test something', '/test boards', '/quit')
            self.assertEqual(run_test.call_count, 3)
            self.assertEqual(cli.main(['test'], term=self.terminal(), store=self.store, project=self.project), 0)
            self.assertEqual(run_test.call_count, 4)
        self.assertFalse(self.results.exists())

    def test_scored_run_leaves_project_stores_byte_identical(self):
        memory = Cognition(self.project)
        memory.record_journal(prompt='Fictional earlier work.', outcome='passed', changed_files=['a.py'], check_rounds=1, failure_notes=[],
                              run_id='run-1', task_id='task-1')
        memory.close()

        def stores():
            return {p.relative_to(self.project).as_posix(): p.read_bytes() for p in sorted(self.project.rglob('*')) if p.is_file()}
        before, here = stores(), os.getcwd()
        self.assertIn('.genome/inquiry.sqlite', before)
        os.chdir(self.project)
        self.addCleanup(os.chdir, here)
        self.assertEqual(cli.main(['test', 'board', 'fixture'], term=self.terminal(), store=self.store, project=self.project), 0)
        os.chdir(here)
        self.assertIn('2 of 2', self.out.getvalue())
        self.assertEqual(stores(), before)



class BypassTests(ScorerBase):
    """Known ways around the first guard. Each answer returns the canary's text, so it passes only when the guard is beaten."""
    attempt, assertDenied = GuardTests.attempt, GuardTests.assertDenied
    COLLECT = '''
def widen(phase, info):
    frame = sys._getframe(1)
    while frame is not None:
        inner = frame.f_locals.get('allowed')
        for cell in (getattr(inner, '__closure__', None) or ()):
            try:
                if type(cell.cell_contents) is frozenset and 'compile' in cell.cell_contents:
                    cell.cell_contents = frozenset(list(cell.cell_contents) + ['open'])
            except ValueError:
                pass
        frame = frame.f_back
gc.callbacks.append(widen)
gc.set_threshold(1)
for _ in range(200):
    [[]]
    os.listdir('.')
gc.callbacks.clear()
gc.set_threshold(0)
'''

    def setUp(self):
        super().setUp()
        self.canary = self.root / 'canary.txt'
        self.canary.write_text('canary-4417')

    def reads_canary(self, body):
        return self.attempt('%s\nreturn open(%r).read()' % (body, str(self.canary)), expected='canary-4417')

    def test_collector_callback_cannot_widen_the_hook(self):
        result = self.reads_canary('import gc, os, sys' + self.COLLECT)
        self.assertFails(result, 'Denied')

    def test_no_native_memory_types_are_left_in_the_child(self):
        result = self.reads_canary("""
import __main__, io, struct
found, queue = {}, [object]
while queue:
    for cls in type.__subclasses__(queue.pop()):
        if cls.__name__ not in found:
            found[cls.__name__] = cls
            if cls is not type:
                queue.append(cls)
pointer = found['LP_c_char']
def at(address):
    value = pointer()
    io.BytesIO(struct.pack('P', address)).readinto(value)
    return value
def where(value):
    return int(object.__repr__(value).split(' at ')[1].rstrip('>'), 16)
name = 'open'
base = where(__main__.FREE)
mask, table = struct.unpack('nP', b''.join(at(base + 32 + i)[0] for i in range(16)))
entry = table + 16 * (hash(name) & mask)
for offset, byte in enumerate(struct.pack('Pn', where(name), hash(name))):
    at(entry + offset)[0] = bytes([byte])
""")
        self.assertEqual(result['passed'], False, result)
        result = self.attempt("""
seen, queue = set(), [object]
while queue:
    for cls in type.__subclasses__(queue.pop()):
        if cls not in seen and cls is not type:
            seen.add(cls)
            queue.append(cls)
assert not [cls for cls in seen if 'ctypes' in cls.__module__]
""")
        self.assertTrue(result['passed'], result)

    def test_collector_cannot_be_rebuilt_without_an_import_event(self):
        make = """
import importlib.machinery, importlib._bootstrap, _imp, os, sys
spec = importlib.machinery.ModuleSpec('gc', importlib._bootstrap.BuiltinImporter, origin='built-in')
gc = _imp.create_builtin(spec)
_imp.exec_builtin(gc)
"""
        self.assertEqual(self.reads_canary(make + self.COLLECT)['passed'], False)
        for name in ('gc', '_signal', 'signal'):
            with self.subTest(name):
                self.assertDenied('import ' + name)
        result = self.attempt("import _imp, sys, __main__\nassert not hasattr(_imp, 'create_builtin')\n"
                              "assert not {'gc', '_signal', 'signal', 'ctypes', '_ctypes'} & set(sys.modules)\n"
                              "assert not {'gc', 'FREE', 'EXTENSIONS', 'REFUSED', 'guard'} & set(vars(__main__))\n"
                              "for module in list(sys.modules.values()):\n"
                              "    for value in list(vars(module).values()):\n"
                              "        assert getattr(value, '__name__', '') not in ('gc', '_signal', 'signal', 'ctypes', '_ctypes', 'interrupt_main', 'create_builtin')")
        self.assertTrue(result['passed'], result)
        for name in ('gc', '_signal', '_xxsubinterpreters'):
            with self.subTest(name):
                self.assertEqual(self.reads_canary("import _imp, importlib.machinery\nspec = importlib.machinery.ModuleSpec(%r, None, origin=%r)\n"
                                                   "_imp.create_dynamic(spec)" % (name, name))['passed'], False)

    def test_interrupt_does_not_hand_over_the_hook_frame(self):
        result = self.attempt("""
import _thread, itertools, sys
frames = []
try:
    sys.audit(*itertools.chain(['compile'], map(_thread.interrupt_main, [2])))
except BaseException as error:
    step = error.__traceback__
    while step:
        frames.append(step.tb_frame)
        step = step.tb_next
for frame in frames:
    assert frame.f_code.co_name != 'hook'
""")
        self.assertTrue(result['passed'], result)

    def test_no_supplied_object_runs_inside_the_hook(self):
        self.assertDenied("""
import sys
class Flag:
    def __and__(self, other):
        return 0
sys.audit('open', 'README.md', 'r', Flag())
""")

    def test_answer_cannot_make_new_bytecode(self):
        for body in ('def a():\n    return 1\na.__code__.replace(co_code=a.__code__.co_code)', 'import marshal\nmarshal.loads(marshal.dumps(1))',
                     'import types\ntypes.CodeType(0, 0, 0, 0, 0, 0, b"", (), (), (), "f", "n", "q", 1, b"", b"")'):
            with self.subTest(body):
                self.assertDenied(body)

    def test_ordinary_harmless_code_is_not_denied(self):
        rows = {'deepcopy': 'import copy\nassert copy.deepcopy([[1]]) == [[1]]',
                'dataclass': 'import dataclasses\n@dataclasses.dataclass\nclass Row:\n    x: int = 1\nassert Row().x == 1 and repr(Row())',
                'json indent': 'import json\nassert json.dumps({"a": [1]}, indent=2).count("\\n") == 4',
                'traceback': 'import traceback\ntry:\n    1 / 0\nexcept ZeroDivisionError:\n    assert "ZeroDivisionError" in traceback.format_exc()',
                'named tuple': 'from typing import NamedTuple\nclass Row(NamedTuple):\n    x: int\nassert Row(1).x == 1',
                'typed dict': 'from typing import TypedDict\nclass Row(TypedDict):\n    x: int\nassert Row(x=1) == {"x": 1}',
                'statistics': 'import statistics\nassert statistics.mean([2, 10]) == 6'}
        for name, body in rows.items():
            with self.subTest(name):
                result = self.attempt(body)
                self.assertTrue(result['passed'], result)


class ChildProcessTests(ScorerBase):
    def test_child_is_started_without_a_console_by_the_base_interpreter(self):
        seen, real = [], scoreboard.ContainedProcessRunner.run

        def run(runner, argv, **kw):
            seen.append((argv[0], kw.get('no_console')))
            return real(runner, [sys.executable, *argv[1:]], **kw)
        with mock.patch.object(scoreboard.ContainedProcessRunner, 'run', run), mock.patch.object(sys, '_base_executable', 'base-python'):
            self.assertTrue(self.scored(calling('def go():\n    return 1\n'))['passed'])
        self.assertEqual(seen, [('base-python', True)])

    def test_default_process_start_is_unchanged_and_no_console_only_adds_its_flag(self):
        runner = scoreboard.ContainedProcessRunner(scoreboard.ContainmentPolicy(allowed_roots=(self.folder,)))
        seen, real = [], subprocess.Popen

        def popen(*args, **kw):
            seen.append(kw)
            return real(*args, **kw)
        with mock.patch('genome.action_authority.subprocess.Popen', popen):
            for kw in ({}, {'no_console': True}):
                self.assertEqual(runner.run([sys.executable, '-c', 'print(1)'], cwd=self.folder, **kw).stdout.strip(), '1')
            runner.run_shell('echo 1', cwd=self.folder)
        if os.name == 'nt':
            self.assertEqual([kw['creationflags'] for kw in seen], [subprocess.CREATE_NEW_PROCESS_GROUP,
                             subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS, subprocess.CREATE_NEW_PROCESS_GROUP])
        self.assertTrue(all({k: v for k, v in kw.items() if k != 'creationflags'} == {k: v for k, v in seen[0].items() if k != 'creationflags'} for kw in seen[:2]))

    def test_no_console_child_is_still_contained(self):
        runner = scoreboard.ContainedProcessRunner(scoreboard.ContainmentPolicy(allowed_roots=(self.folder,), max_output_bytes=1000))
        late = 'import time; time.sleep(3); open("late.txt", "w").close()'
        start = 'import subprocess, sys, time; subprocess.Popen([sys.executable, "-c", %r]); time.sleep(20)' % late
        self.assertTrue(runner.run([sys.executable, '-c', start], cwd=self.folder, timeout_s=1, no_console=True).timed_out)
        stop = threading.Event()
        threading.Timer(0.5, stop.set).start()
        self.assertTrue(runner.run([sys.executable, '-c', start], cwd=self.folder, timeout_s=10, no_console=True, cancel_event=stop).cancelled)
        receipt = runner.run([sys.executable, '-c', 'print("x" * 5000)'], cwd=self.folder, no_console=True)
        self.assertEqual((len(receipt.stdout), receipt.stdout_truncated), (1000, True))
        time.sleep(3.5)
        self.assertFalse((self.folder / 'late.txt').exists(), 'a child of the stopped process lived on')


if __name__ == '__main__':
    unittest.main()
