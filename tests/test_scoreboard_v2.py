"""The second, harder scoreboard task set: the default for /test board and lesson tests. Offline only: canned answers."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from genome import scoreboard
import test_lesson_trials as trials

V2 = Path(scoreboard.__file__).with_name('scoreboard-tasks-v2.json')


def tasks():
    return scoreboard.load_tasks(V2)


def task_of(name):
    return next(task for task in tasks() if task['id'] == name)


class Folder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def put(self, files):
        folder = Path(tempfile.mkdtemp(dir=self.root))
        for path, text in files.items():
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding='utf-8', newline='')
        return folder


class TaskSetTests(Folder):
    def test_v2_is_the_default_and_v1_still_loads(self):
        self.assertEqual(scoreboard.TASKS, V2)
        self.assertEqual(scoreboard.TASKS_V1.name, 'scoreboard-tasks-v1.json')
        old = scoreboard.load_tasks(scoreboard.TASKS_V1)
        self.assertEqual([sum(t['split'] == split for t in old) for split in scoreboard.SPLITS], [6, 12])
        self.assertEqual([t['id'] for t in scoreboard.load_tasks()], [t['id'] for t in tasks()])

    def test_v2_has_six_practice_and_twenty_four_held_out_unique_tasks(self):
        found = tasks()
        held = [t for t in found if t['split'] == 'held_out']
        self.assertEqual((len(found) - len(held), len(held)), (6, 24))
        self.assertEqual(len({t['id'] for t in found}), 30)
        self.assertEqual(len({t['prompt'] for t in found}), 30)
        self.assertEqual({family: sum(t['family'] == family for t in held) for family in scoreboard.FAMILIES},
                         {family: 6 for family in scoreboard.FAMILIES})
        self.assertFalse({t['id'] for t in found} & {t['id'] for t in scoreboard.load_tasks(scoreboard.TASKS_V1)})
        for task in found:
            self.assertGreaterEqual(len(task['scorer']), 1, task['id'])

    def test_starting_files_fail_and_reference_answers_pass_the_visible_cases(self):
        for task in tasks():
            with self.subTest(task['id']):
                self.assertFalse(scoreboard.score(task, self.put(task['files']))['passed'], 'the starting files already pass')
                self.assertEqual(scoreboard._grade(task['visible'], self.put({**task['files'], **task['solution']})), (None, None))

    def test_deliberately_wrong_answers_fail_on_the_intended_detail(self):
        """(task, files on top of the reference, number of the hidden case that must catch it)."""
        percentile = task_of('repair-percentile')['solution']['stats.py'].replace(
            '    numbers = sorted(', '    values[:] = [value for value in values if value is not None]\n    numbers = sorted(')
        later_tie = task_of('repair-allocate')['solution']['share.py'].replace('(-(cents * weights[i] % whole), i)', '(-(cents * weights[i] % whole), -i)')
        half_even = task_of('two-file-line-totals')['solution']['order.py'].replace('ROUND_HALF_UP', 'ROUND_HALF_EVEN')
        no_trim = task_of('two-file-slugs')['solution']['slugs.py'].replace("[:40].rstrip('-')", '[:40]')
        isdigit = task_of('repair-versions')['solution']['versions.py'].replace("all('0' <= c <= '9' for c in part)", 'part.isdigit()')
        drift = task_of('two-file-month-ends')['solution']['billing.py'].replace(
            '    return [add_months(first, n).isoformat() for n in range(count)]\n',
            '    found = []\n    for _ in range(count):\n        found.append(first.isoformat())\n        first = add_months(first, 1)\n    return found\n')
        strict = task_of('repair-free-slots')['solution']['slots.py'].replace('begin - cursor >= minutes', 'begin - cursor > minutes')
        decimal = ("from decimal import Decimal, ROUND_HALF_UP\n\n\ndef cut(subtotal, code):\n    code = code.strip().upper()\n"
                   "    if code.startswith('PCT'):\n        exact = Decimal(str(subtotal)) * int(code[3:]) / 100\n"
                   "        return float(exact.quantize(Decimal('0.01'), ROUND_HALF_UP))\n    if code.startswith('OFF'):\n"
                   '        return min(int(code[3:]), subtotal)\n    return 0\n')
        dst = task_of('json-utc-schedule')['solution']['schedule.json'].replace('2027-03-14T14:00:00Z', '2027-03-14T13:00:00Z')
        raises = task_of('refactor-shipping-bands')['solution']['bands.py'].replace(
            'def band(weight_kg):\n', "def band(weight_kg):\n    if weight_kg <= 0:\n        raise ValueError('weight must be positive')\n")
        rows = [('repair-percentile', {'stats.py': percentile}, 7), ('repair-allocate', {'share.py': later_tie}, 1),
                ('two-file-line-totals', {'order.py': half_even}, 2), ('two-file-slugs', {'slugs.py': no_trim}, 5),
                ('repair-versions', {'versions.py': isdigit}, 9), ('two-file-month-ends', {'billing.py': drift}, 1),
                ('repair-free-slots', {'slots.py': strict}, 3), ('refactor-discount', {'discount.py': decimal}, 1),
                ('json-utc-schedule', {'schedule.json': dst}, 1), ('refactor-shipping-bands', {'bands.py': raises}, 3)]
        for name, files, case in rows:
            with self.subTest(name):
                task = task_of(name)
                self.assertNotEqual(files, {path: task['solution'][path] for path in files}, 'the wrong answer is the reference')
                result = scoreboard.score(task, self.put({**task['files'], **task['solution'], **files}))
                self.assertEqual((result['passed'], result['case']), (False, case), result)


class FixtureBoardTests(Folder):
    def test_fixture_board_passes_every_v2_task(self):
        with mock.patch.object(scoreboard, '_started', scoreboard.manifest()):
            report, path = scoreboard.run_board(scoreboard.Canned(scoreboard.load_tasks()), self.root / 'scoreboard')
        self.assertEqual((report['status'], report['contract']['origin'], report['score']), ('complete', 'fixture', {'practice': 6, 'held_out': 24}))
        self.assertEqual(report['contract']['tasks_sha256'], scoreboard._hash(V2.read_bytes()))
        self.assertTrue(path.is_file())


class LimitTests(unittest.TestCase):
    def test_default_limits_cover_a_complete_v2_board_and_lesson_test(self):
        found = scoreboard.load_tasks()
        held = sum(t['split'] == 'held_out' for t in found)
        per_task = scoreboard.MAX_STEPS * scoreboard.MAX_CHECK_ROUNDS
        self.assertGreaterEqual(scoreboard.MAX_CALLS, len(found) * per_task)
        self.assertGreaterEqual(scoreboard.PAIR_CALLS, 2 * held * per_task)
        self.assertEqual(scoreboard.limits(), (scoreboard.MAX_CALLS, scoreboard.MAX_TOKENS))
        self.assertEqual(scoreboard.limits(scoreboard.PAIR_CALLS, scoreboard.PAIR_TOKENS), (scoreboard.PAIR_CALLS, scoreboard.PAIR_TOKENS))


class RoomTests(trials.Base):
    """The k/threshold room logic with 24 held-out tasks."""
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(scoreboard, 'TASKS', V2)          # trials.Base pins the v1 tasks its own tests were written for
        patcher.start()
        self.addCleanup(patcher.stop)
        self.held = [t['id'] for t in tasks() if t['split'] == 'held_out']

    def board(self, failures):
        table = {name: ('fail', 'pass') for name in self.held[:failures]}
        with trials.LIVE, mock.patch.object(scoreboard, 'run_task', trials.table_run(table)):
            report, _ = scoreboard.run_board(trials.Fake(), self.results)
        self.assertEqual((report['status'], report['score']['held_out']), ('complete', 24 - failures))

    def test_needed_wins_fit_in_twenty_four_tasks(self):
        self.assertEqual([scoreboard.needed(k) for k in (1, 2, 3, 13, 14, 100)], [6, 7, 8, 12, 13, 18])
        self.assertEqual((scoreboard.needed(915), scoreboard.needed(916)), (24, 25))          # 12 held-out tasks were spent after k 13
        self.assertEqual(scoreboard.decide(trials.pairs(6, both_pass=18), 1)['decision'], 'supported')
        self.assertEqual(scoreboard.decide(trials.pairs(10, 2, both_pass=12), 1)['decision'], 'supported')
        self.assertEqual(scoreboard.decide(trials.pairs(5, both_pass=19), 1)['decision'], 'uncertain')
        self.assertEqual(scoreboard.decide(trials.pairs(5, both_fail=1, both_pass=18), 1)['decision'], 'uncertain')          # 5 compared
        self.assertEqual(scoreboard.decide(trials.pairs(5, 1, both_pass=18), 1)['decision'], 'rejected')

    def test_room_is_the_held_out_task_count(self):
        self.board(0)          # a board that passes everything no longer blocks a test
        provider = trials.Fake()
        with trials.LIVE, mock.patch.object(scoreboard, 'next_k', lambda *args: 916), self.assertRaisesRegex(scoreboard.Refused, 'too few held-out tasks'):
            self.pair(provider)          # k 916 needs 25 compared tasks
        self.assertEqual(provider.sent, [])
        table = {name: ('fail', 'pass') for name in self.held[:6]}
        with trials.LIVE, mock.patch.object(scoreboard, 'run_task', trials.table_run(table)):
            report, _ = self.pair()
        self.assertEqual((report['status'], len(report['tasks']), report['k'], report['decision']['decision'], report['decision']['better']),
                         ('complete', 24, 1, 'supported', 6))


if __name__ == '__main__':
    unittest.main()
