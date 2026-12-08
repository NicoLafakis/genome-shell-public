"""Automatic learning, offline: scripted providers, temporary folders and Store(tmp) only. No real provider, account or key."""
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from genome import cli, commands, learning, library, loop, timing, tools
from genome.cognition import Cognition
from genome.inquiry_store import canonical_json
from genome.store import Store
from test_autonomous_inquiry_v2 import FakeClock
from test_harness import Script, say, write

OK = '%s -c "pass"' % sys.executable
TOGETHER = 'a.txt and b.txt have changed together. When you change one, check the other.'


def turn(text, *paths):
    """Scripted replies of one turn that writes these files."""
    return [say('', [write(path, text, 'c%d' % i) for i, path in enumerate(paths)]), say('done ' + text)]


class Gate:
    """Stands in for Learner.on_write: the first call blocks until released."""
    def __init__(self):
        self.used, self.entered, self.release, self.timed_out = False, threading.Event(), threading.Event(), False

    def __call__(self):
        if self.used:
            return
        self.used = True
        self.entered.set()
        if not self.release.wait(8):
            self.timed_out = True


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.home, self.project = Path(self.tmp.name) / 'home', Path(self.tmp.name) / 'project'
        self.project.mkdir()
        patcher = mock.patch.dict(os.environ, {'GENOME_LIBRARY': '', 'GENOME_HOME': str(self.home)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.store = Store(self.home)
        self.learner = learning.Learner()
        self._cog = None

    @property
    def cog(self):
        if self._cog is None:
            self._cog = self.cognition(self.project)
        return self._cog

    def cognition(self, project, **kw):
        cog = Cognition(project, **kw)
        self.addCleanup(cog.close)
        return cog

    def journal(self, *files, rounds=0, cog=None):
        return (cog or self.cog).record_journal(prompt='p', outcome='passed', changed_files=files, check_rounds=rounds)

    def learn(self, cog=None):
        cog = cog or self.cog
        self.learner.run(cog.inquiry_store, cog.scope, threading.Event())

    def rows(self, cog=None):
        with (cog or self.cog).inquiry_store._transaction(write=False) as db:
            return [dict(r) for r in db.execute("SELECT * FROM entries WHERE scope_id='learning' ORDER BY rowid")]

    def meta(self):
        with self.cog.inquiry_store._transaction(write=False) as db:
            return dict(db.execute('SELECT * FROM meta').fetchone()), db.execute('SELECT count(*) FROM threads').fetchone()[0]

    def plant(self, cog=None, table='sources', **bad):
        """A row as another program could write it. Values are SQL."""
        row = {'source_id': "'x'", 'source_version': '1', 'origin_type': "'session_event'", 'producer_id': "'session_journaler'", 'scope_id': "'project'",
               'worktree_id': "'w'", 'branch_ref': "'b'", 'locator': "'l'", 'content_digest': "'d'", 'observed_at_utc': "'2099-01-01T00:00:00Z'",
               'captured_at_utc': "'2099-01-01T00:00:00Z'", 'semantics': "'current'", 'availability': "'available'"}
        row['payload'] = "'%s'" % json.dumps({'outcome': 'passed', 'tart_trace': {'valid': True}, 'changed_files': ['planted.py'], 'check_rounds': 2})
        if table == 'entries':
            row = {'entry_id': "'abs-00000000000a'", 'revision': '1', 'kind': "'observation'", 'claim_status': "'retired'", 'text': "'planted'",
                   'payload_digest': "'d'", 'origin': "'agent_generated'", 'scope_id': "'learning'", 'worktree_id': "'w'", 'source_refs': "'[]'",
                   'dependency_entry_refs': "'[]'", 'assessment_refs': "'[]'", 'revision_reason': "'co_change'", 'visibility': "'held'",
                   'created_at_utc': "'2099-01-01T00:00:00Z'", 'updated_at_utc': "'2099-01-01T00:00:00Z'"}
        row.update(bad)
        with (cog or self.cog).inquiry_store._transaction() as db:
            db.execute('INSERT INTO %s(%s) VALUES(%s)' % (table, ','.join(row), ','.join(row.values())))

    def context(self, session):
        self.out = io.StringIO()
        return commands.Context(session, cli.Terminal(None, None, self.out, fancy=False), self.store, self.project, {}, None, None, learner=self.learner)

    def memory(self, command):
        commands.memory(self.context(self.session([])), command)
        return self.out.getvalue()

    def session(self, replies, **kw):
        return loop.Session(Script(replies), tools.Tools(self.project, lambda kind, summary, detail=None: True),
                            check=OK, cognition=self.cog, **kw)

    def wait(self, thread=None):
        thread = thread or self.learner.thread
        if thread is not None:
            thread.join(10)
            self.assertFalse(thread.is_alive())

    def blocked(self):
        """Two finished turns and a pass that is blocked just before its first write."""
        s = self.session(turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt') + turn('3', 'a.txt', 'b.txt'))
        s.turn('one')
        s.turn('two')
        self.learner.on_write = gate = Gate()
        self.addCleanup(gate.release.set)
        self.learner.notify(s, self.store)
        self.assertTrue(gate.entered.wait(8))
        return s, gate

    def approve(self):
        timing.save_config(self.project, {**timing.load_config(self.project), 'check': OK})
        cli.approve_check(self.store, self.project, OK)

    def repl(self, lines, replies, before=None):
        """Run the real session loop with an approved check. before(n, learner) runs when line n (from 0) is about to be typed.
        Returns (output, provider, learner)."""
        self.approve()
        made, real, out, provider, typed = [], learning.Learner, io.StringIO(), Script(replies), list(enumerate(lines))

        def make():
            made.append(real())
            return made[-1]

        def ask(prompt=''):
            out.write(prompt)
            if 'genome>' not in prompt:
                return 'y'
            number, line = typed.pop(0)
            (before or (lambda n, learner: learner.thread and learner.thread.join(10)))(number, made[0] if made else real())
            if line is EOFError:
                raise EOFError
            return line
        with mock.patch.object(learning, 'Learner', make):
            self.assertEqual(cli.repl(provider, self.store, cli.Terminal(ask, None, out, fancy=False), self.project, library=library.Library(None)), 0)
        return out.getvalue(), provider, made[0] if made else real()


class HeldLessonTests(Base):          # 2.1
    def test_held_lesson_is_stored_without_thread_or_view_epoch_change(self):
        refs = [self.journal('a.py', 'b.py') for _ in range(2)]
        meta, threads = self.meta()
        self.learn()
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertRegex(row['entry_id'], r'\Aabs-[0-9a-f]{12}\Z')
        self.assertEqual((row['origin'], row['visibility'], row['claim_status'], row['scope_id'], row['thread_id']),
                         ('agent_generated', 'held', 'retired', 'learning', None))
        self.assertEqual({r['source_id'] for r in json.loads(row['source_refs'])}, {r['id'] for r in refs})
        after, threads_after = self.meta()
        for key in ('view_epoch', 'cancel_generation', 'scope_epoch'):
            self.assertEqual(after[key], meta[key])
        self.assertEqual(threads_after, threads)
        self.assertGreater(after['logical_payload_bytes'], meta['logical_payload_bytes'])

    def test_held_lesson_never_enters_context_at_any_wording(self):
        for _ in range(2):
            self.journal('a.py', 'b.py', rounds=3)
        self.learn()
        texts = [r['text'] for r in self.rows()]
        self.assertEqual(len(texts), 2)
        for query in texts + ['a.py b.py', 'co_change', 'check_repair', 'When you change one, check the other', 'learning lesson held', '']:
            with self.subTest(query):
                self.assertEqual(self.cog.inquiry_store.select_context(query).candidates, ())
                self.assertEqual(self.cog.eligible_context_candidates(query), ())
                self.assertEqual(self.cog.recollect(query)['abstractions'], [])
                sent, _, exposure = self.cog.prepare_send_packet(query_text=query, base_instructions='base', history=[])
                self.assertEqual((sent, exposure['has_exposure']), ('base', False))
        self.assertEqual(self.cog.inquiry_store.list_entries(), [])

    def test_held_lesson_text_has_no_count(self):
        for _ in range(2):
            self.journal('a.txt', 'b.txt')
        self.journal('c.py', rounds=3)
        self.learn()
        self.assertEqual({r['text'] for r in self.rows()}, {
            TOGETHER, 'Edits to c.py needed more than one check round before. Run the check early.'})

    def test_fourth_task_makes_no_second_lesson(self):
        for _ in range(3):
            self.journal('a.py', 'b.py', rounds=2)
        self.learn()
        first = [r['entry_id'] for r in self.rows()]
        self.assertEqual(len(first), 2)
        self.journal('a.py', 'b.py', rounds=5)
        self.learn()
        self.assertEqual([r['entry_id'] for r in self.rows()], first)

    def test_same_lesson_is_stored_once(self):
        for _ in range(2):
            self.journal('a.py', 'b.py')
        found = learning.templates(learning.journals(self.cog.inquiry_store, 'project'))
        self.assertEqual(len(found), 1)
        for expected in (True, False):          # the second write, as from a pass that read before the first one wrote
            self.assertIs(self.learner.write(self.cog.inquiry_store, found[0], threading.Event()), expected)
        self.assertEqual(len(self.rows()), 1)

    def test_one_journal_gives_no_pair_lesson_and_two_do(self):
        for expected in (0, 1):
            self.journal('a.py', 'b.py')
            self.learn()
            self.assertEqual(len(self.rows()), expected)

    def test_check_repair_cites_only_its_own_journals(self):
        own = [self.journal('c.py', rounds=2), self.journal('c.py', rounds=3)]
        self.journal('c.py', rounds=1)
        self.journal('d.py', rounds=2)
        self.learn()
        refs = {r['text'].split()[2]: {ref['source_id'] for ref in json.loads(r['source_refs'])} for r in self.rows()}
        self.assertEqual(refs['c.py'], {j['id'] for j in own})
        self.assertEqual(len(refs['d.py']), 1)

    def test_forgotten_lesson_is_not_stored_again(self):
        for _ in range(2):
            self.journal('a.py', 'b.py')
        self.learn()
        self.assertEqual(len(self.rows()), 1)
        self.cog.forget_source(self.rows()[0]['entry_id'])
        self.journal('a.py', 'b.py')
        self.learn()
        self.assertEqual([r['text'] for r in self.rows()], [None])


class SignalTests(Base):          # 2.2
    def passes(self):
        calls = []
        patcher = mock.patch.object(learning.Learner, 'run', lambda learner, *a: calls.append(a))
        patcher.start()
        self.addCleanup(patcher.stop)
        return calls

    def test_new_finished_coding_checkpoint_starts_a_pass_and_no_command_is_needed(self):
        text, provider, _ = self.repl(['one', 'two', '/quit'], turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt'))
        self.assertEqual((text.count('Check passed'), provider.replies), (2, []))
        self.assertEqual([r['text'] for r in self.rows()], [TOGETHER])

    def test_scheduled_turn_starts_a_pass(self):
        made = []

        def drain(scheduler):
            made.append(1)
            return [mock.Mock(task_id='t', prompt='scheduled')] if len(made) == 2 else []
        with mock.patch.object(cli.TaskScheduler, 'drain_ready', drain):
            _, provider, _ = self.repl(['one', '/quit'], turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt'))
        self.assertEqual(provider.replies, [])
        self.assertEqual([r['text'] for r in self.rows()], [TOGETHER])

    def test_goal_rounds_start_one_pass(self):
        calls = self.passes()
        s = self.session(sum((turn(str(i), 'a.txt') for i in range(3)), []))
        s.pursue('write a.txt', max_rounds=3)
        self.assertEqual(sum(bool(p['journal_id']) for p in s.checkpoints), 3)
        for _ in range(2):
            self.learner.notify(s, self.store)
            self.wait()
        self.assertEqual(len(calls), 1)

    def test_undo_shortened_checkpoints_start_nothing_and_lose_nothing(self):
        calls = self.passes()
        s = self.session(turn('1', 'a.txt') + turn('2', 'a.txt') + turn('3', 'a.txt'))
        for text in ('one', 'two'):
            s.turn(text)
            self.learner.notify(s, self.store)
            self.wait()
        self.assertEqual(len(calls), 2)
        s.rewind(1)
        self.learner.notify(s, self.store)
        self.assertEqual(len(calls), 2)
        s.turn('three')          # as many checkpoints as before the undo
        self.learner.notify(s, self.store)
        self.wait()
        self.assertEqual(len(calls), 3)

    def test_plan_and_unfinished_turns_start_nothing(self):
        calls = self.passes()
        s = self.session(turn('1', 'a.txt') + turn('2', 'a.txt'))
        s.turn('plan it', task_family='planning')
        self.assertTrue(s.checkpoints[-1]['journal_id'])
        s.max_steps = 1
        s.turn('never finishes')
        self.assertTrue(s.checkpoints[-1]['journal_id'])
        self.learner.notify(s, self.store)
        self.assertEqual((calls, self.learner.thread), ([], None))
        s.max_steps, s.provider.replies = 40, turn('4', 'a.txt')
        s.turn('finish')
        self.learner.notify(s, self.store)
        self.wait()
        self.assertEqual(len(calls), 1)


class PreemptionTests(Base):          # 2.3
    def test_foreground_turn_completes_while_a_pass_is_blocked(self):
        gate, seen, made = Gate(), [], []
        self.addCleanup(gate.release.set)

        def before(number, learner):
            learner.on_write = gate
            made.append(learner)
            if number == 2:
                seen.append(gate.entered.wait(8))

        def third(history):
            seen.append(made[0]._stop.is_set())          # the owner's line stopped the pass before the turn began
            return say('third')
        _, provider, learner = self.repl(['one', 'two', 'three', '/quit'],
                                         turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt') + [third], before=before)
        self.assertEqual((seen, provider.replies), ([True, True], []))
        self.assertFalse(gate.timed_out or gate.release.is_set())          # the turn and the exit both finished first
        gate.release.set()
        self.wait(learner.thread)
        self.assertEqual(self.rows(), [])

    def test_scheduled_prompt_stops_a_pass_before_its_turn(self):
        gate, seen, made, fired = Gate(), [], [], []
        self.addCleanup(gate.release.set)

        def before(number, learner):
            learner.on_write = gate
            made.append(learner)

        def drain(scheduler):
            if len(made) < 2 or fired or not gate.entered.wait(8):
                return []
            fired.append(mock.Mock(task_id='t', prompt='scheduled'))
            return fired

        def reply(history):
            seen.append(made[0]._stop.is_set())
            return say('scheduled done')
        with mock.patch.object(cli.TaskScheduler, 'drain_ready', drain):
            _, provider, _ = self.repl(['one', 'two', '/quit'], turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt') + [reply], before=before)
        self.assertEqual((seen, provider.replies, gate.timed_out), ([True], [], False))

    def test_end_of_input_stops_the_pass(self):
        gate = Gate()
        self.addCleanup(gate.release.set)

        def before(number, learner):
            learner.on_write = gate
            if number == 2:
                self.assertTrue(gate.entered.wait(8))
        _, _, learner = self.repl(['one', 'two', EOFError], turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt'), before=before)
        self.assertTrue(learner._stop.is_set())
        gate.release.set()
        self.wait(learner.thread)

    def test_stopped_pass_never_waits_for_the_store_lock(self):
        _, gate = self.blocked()
        self.learner.stop()
        with self.cog.inquiry_store._lock:
            gate.release.set()
            self.learner.thread.join(5)
            self.assertFalse(self.learner.thread.is_alive())

    def test_locked_store_ends_the_pass_and_exit_does_not_wait(self):
        _, gate = self.blocked()
        other = sqlite3.connect(self.cog.inquiry_store.db_path, isolation_level=None)
        self.addCleanup(other.close)
        other.execute('BEGIN IMMEDIATE')
        gate.release.set()
        time.sleep(0.2)          # the write has met the lock
        started = time.monotonic()
        self.learner.close()
        self.cog.close()
        self.assertLess(time.monotonic() - started, 0.5)
        self.wait()
        self.assertIn('locked', self.learner.error)

    def test_locked_store_ends_the_reads_of_a_pass_at_once(self):
        for _ in range(2):
            self.journal('a.py', 'b.py')
        store = self.cog.inquiry_store
        for name in ('first read', 'second read'):
            other = sqlite3.connect(store.db_path, isolation_level=None)
            self.addCleanup(other.close)
            real = learning.templates

            def lock(found):
                other.execute('BEGIN EXCLUSIVE')
                return real(found)
            if name == 'first read':
                other.execute('BEGIN EXCLUSIVE')
            started = time.monotonic()
            with mock.patch.object(learning, 'templates', lock):
                self.learner.run(store, self.cog.scope, threading.Event())
            self.assertLess(time.monotonic() - started, 1.0, name)
            self.assertIn('locked', self.learner.error)
            other.execute('ROLLBACK')

    def test_flag_set_inside_the_write_rolls_back(self):
        for _ in range(2):
            self.journal('a.py', 'b.py')
        stop, store = threading.Event(), self.cog.inquiry_store
        utc = store._utc

        def during():
            stop.set()
            return utc()
        with mock.patch.object(store, '_utc', during):
            self.learner.run(store, self.cog.scope, stop)
        self.assertTrue(stop.is_set())          # the write was reached
        self.assertEqual(self.rows(), [])
        self.learn()
        self.assertEqual(len(self.rows()), 1)

    def test_old_pass_stays_stopped_when_a_new_pass_starts(self):
        s, old_gate = self.blocked()
        old, new_gate = self.learner.thread, Gate()
        self.addCleanup(new_gate.release.set)
        self.learner.stop()
        self.learner.on_write = new_gate
        s.turn('three')
        self.learner.notify(s, self.store)
        self.assertTrue(new_gate.entered.wait(8))
        old_gate.release.set()
        self.wait(old)
        self.assertEqual(self.rows(), [])
        new_gate.release.set()
        self.wait()
        self.assertEqual(len(self.rows()), 1)

    def test_exit_does_not_wait_for_a_blocked_pass(self):
        _, gate = self.blocked()
        started = time.monotonic()
        self.learner.close()
        self.cog.close()
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertTrue(self.learner.thread.is_alive())
        gate.release.set()
        self.wait()
        self.assertEqual(self.rows(), [])


class SafetyTests(Base):          # 2.4
    def test_pass_never_reopens_a_closed_store(self):
        s, gate = self.blocked()
        self.cog.close()
        gate.release.set()
        self.wait()
        self.assertIsNone(self.cog._store)
        self.assertIn('closed', self.learner.error)
        again = learning.Learner()
        again.notify(s, self.store)          # no store open: no pass
        self.assertEqual((again.thread, self.cog._store), (None, None))

    def test_notify_never_raises_into_the_turn(self):
        s = self.session(turn('1', 'a.txt'))
        s.turn('one')
        broken = mock.Mock()
        broken.load.side_effect = OSError('cannot open settings')
        self.learner.notify(s, broken)
        self.assertEqual((self.learner.error, self.learner.thread), ('cannot open settings', None))
        self.learner.error = ''
        self.learner.notify(object(), self.store)
        self.assertTrue(self.learner.error)
        with mock.patch.object(learning.threading, 'Thread', side_effect=RuntimeError("can't start new thread")):
            self.learner.notify(s, self.store)
        self.assertEqual(self.learner.error, "can't start new thread")
        with mock.patch.object(learning, 'templates', side_effect=ValueError('bad journal')):
            self.learn()          # the pass itself
        self.assertEqual(self.learner.error, 'bad journal')

    def test_only_the_newest_64_session_journals_are_read(self):
        for _ in range(2):
            self.journal('old_a.py', 'old_b.py')
        for index in range(62):
            self.journal('n%d.py' % index)
        for _ in range(2):
            self.journal('new_a.py', 'new_b.py')
        self.cog.inquiry_store.record_source(origin_type='session_event', producer_id='someone_else', locator='x', content=canonical_json({
            'id': 'x', 'outcome': 'passed', 'tart_trace': {'valid': True}, 'changed_files': ['x.py'], 'check_rounds': 9}))
        self.assertEqual(len(learning.journals(self.cog.inquiry_store, 'project')), 64)
        self.learn()
        self.assertEqual([r['text'].split()[0] for r in self.rows()], ['new_a.py'])

    def test_journals_of_the_wrong_shape_are_left_out(self):
        good = {'id': 'x', 'outcome': 'passed', 'tart_trace': {'valid': True}, 'changed_files': ['x.py'], 'check_rounds': 9}
        for bad in ('not json', '[]', '1', '[' * 11000, json.dumps({**good, 'changed_files': [1, 'x.py']}), json.dumps({**good, 'changed_files': ['\ud800']}),
                    json.dumps({**good, 'changed_files': 'xy'}), json.dumps({**good, 'changed_files': {'x': 1}}), json.dumps({**good, 'check_rounds': '9'}), json.dumps({**good, 'tart_trace': None}), json.dumps({**good, 'outcome': 'failed'})):
            self.cog.inquiry_store.record_source(origin_type='session_event', producer_id='session_journaler', scope_id='project', locator='x', content=bad)
        self.learn()
        self.assertEqual((self.learner.error, self.rows()), ('', []))
        self.cog.inquiry_store.record_source(origin_type='session_event', producer_id='session_journaler', scope_id='project', locator='x', content=json.dumps(good))
        self.learn()
        self.assertEqual(len(self.rows()), 1)


    def test_one_unreadable_row_stops_neither_learning_nor_the_command(self):
        unreadable = "CAST(X'66ff' AS TEXT)"
        cases = [('sources', {'content_digest': unreadable}), ('sources', {'source_id': "X'61ff'"}), ('sources', {'source_id': unreadable}),
                 ('sources', {'payload': unreadable}), ('sources', {'payload': "X'ff'"}), ('sources', {'source_version': "'one'"}),
                 ('entries', {'text': unreadable}), ('entries', {'payload_digest': unreadable}), ('entries', {'revision_reason': unreadable}),
                 ('entries', {'entry_id': unreadable}), ('entries', {'entry_id': "X'61ff'"})]
        for number, (table, bad) in enumerate(cases):
            with self.subTest(table=table, bad=bad):
                project = Path(self.tmp.name) / ('p%d' % number)
                project.mkdir()
                self._cog = self.cognition(project)
                for _ in range(2):
                    self.journal('a.txt', 'b.txt')
                self.plant(table=table, **bad)
                self.learn()
                self.assertEqual(self.learner.error, '')
                text = self.memory('lessons')
                self.assertIn(TOGETHER, text)
                self.assertNotIn('planted', text)          # an unreadable row is left out
                self.assertIn('1 of 40', self.memory('learning'))

    def test_planted_id_is_not_shown(self):
        self.plant(table='entries', entry_id="'abs-' || char(27) || '[2J'")
        self.plant(table='entries', entry_id="'abs-00000000000b' || char(10)")
        self.assertEqual(learning.held(self.cog.inquiry_store), [])
        self.assertNotIn('\x1b', self.memory('lessons'))
        row = {'entry_id': 'abs-\x1b[2J', 'kind': 'co_change', 'text': 'x', 'payload_digest': 'd'}
        with mock.patch.object(learning, 'held', return_value=[row]):          # the command escapes it too
            text = self.memory('lessons')
        self.assertNotIn('\x1b', text)
        self.assertIn('abs-\\x1b[2J', text)

    def test_errors_are_shown_escaped_and_in_one_line(self):
        self.learner.error = 'bad \x1b[2J\nrow'
        text = self.memory('learning')
        self.assertNotIn('\x1b', text)
        self.assertIn('bad \\x1b[2J\\nrow', text)
        for command in ('lessons', 'learning'):
            with self.subTest(command), mock.patch.object(learning, 'held', side_effect=sqlite3.OperationalError('row \x1b[2J\ntext')):
                text = self.memory(command)
                self.assertIn('row \\x1b[2J\\ntext', text)
                self.assertNotIn('\x1b', text)


class LimitTests(Base):          # 2.5
    def test_too_long_lesson_is_skipped_and_the_rest_is_found(self):
        for _ in range(2):
            self.journal('a' * 80 + '.py', 'b' * 80 + '.py')
        self.journal('c.py', rounds=2)
        self.cog.inquiry_store.limits['max_entry_characters'] = 100
        self.learn()
        self.assertEqual([r['text'].split()[2] for r in self.rows()], ['c.py'])
        self.assertEqual(self.learner.error, '')

    def repairs(self, count):
        for index in range(count):
            self.journal('r%03d.py' % index, rounds=2)

    def test_lesson_cap_and_pairs_per_journal_are_enforced(self):
        many = ['m%02d.py' % i for i in range(21)]
        for _ in range(2):
            self.journal(*many)
        self.learn()
        self.assertEqual(self.rows(), [])          # more than 20 files: skipped
        for _ in range(2):
            self.journal(*many[:8])
        self.learn()
        self.assertEqual(len(self.rows()), 10)          # 28 pairs, 10 used
        self.repairs(45)
        self.learn()
        self.assertEqual(len(self.rows()), 36)

    def test_full_project_lessons_never_block_a_general_lesson(self):
        self.repairs(40)
        self.learn()
        self.assertEqual(len(self.rows()), 36)
        general = [learning.lesson('general-%d' % i, [], 'Fixed text %d.' % i, [{'source_id': 'jrn-x', 'source_version': 1}]) for i in range(5)]
        wrote = [self.learner.write(self.cog.inquiry_store, item, threading.Event()) for item in general]
        self.assertEqual(wrote, [True] * 4 + [False])
        self.assertEqual(len(self.rows()), 40)

    def test_learning_stops_at_half_the_store_quota(self):
        cog = self.cognition(self.project, limits={'max_store_bytes': 40000, 'terminal_reserve_bytes': 100})
        for _ in range(2):
            self.journal('a.py', 'b.py', cog=cog)
        self.learn(cog)
        self.assertEqual(len(self.rows(cog)), 1)
        for letter in 'xy':
            cog.inquiry_store.record_source(origin_type='session_event', producer_id='other', locator='x', content=letter * 10000)
        self.journal('c.py', rounds=2, cog=cog)          # journaling goes on
        self.learn(cog)
        self.assertEqual(len(self.rows(cog)), 1)

    def test_cap_reached_leaves_journaling_working(self):
        self.repairs(50)
        self.learn()
        self.assertEqual(len(self.rows()), 36)
        s = self.session(turn('1', 'a.txt'))
        self.assertEqual(s.turn('one')['outcome'], 'passed')
        self.assertTrue(s.checkpoints[-1]['journal_id'])
        self.learner.notify(s, self.store)
        self.wait()
        self.assertEqual((self.learner.error, len(self.rows())), ('', 36))


class OwnerTests(Base):          # 2.6
    def test_learning_off_starts_no_thread_and_survives_restart(self):
        s = self.session(turn('1', 'a.txt'))
        commands.memory(self.context(s), 'learning off')
        s.turn('one')
        self.learner.notify(s, self.store)
        self.assertIsNone(self.learner.thread)
        again = learning.Learner()          # the next session
        again.notify(s, Store(self.home))
        self.assertIsNone(again.thread)
        commands.memory(self.context(s), 'learning on')
        again.notify(s, Store(self.home))
        self.assertIsNotNone(again.thread)
        self.wait(again.thread)

    def test_learning_setting_keeps_other_settings(self):
        self.store.update(settings={'theme': 'amber', 'effort': 'high'})
        ctx = self.context(self.session([]))
        for value in ('off', 'on'):
            commands.memory(ctx, 'learning ' + value)
            self.assertEqual(self.store.load()['settings'], {'theme': 'amber', 'effort': 'high', 'learning': value})

    def test_one_line_notice_names_the_off_switch(self):
        line = 'Found 1 possible lesson, not tested and not in use. /memory lessons shows it; /memory learning off stops this.'
        for name in ('c.py', 'd.py'):
            self.journal(name, rounds=2)
        self.learn()
        session = self.session([])
        self.assertEqual((self.learner.notice(session, self.store), self.learner.notice(session, self.store)),
                         ('Found 2 possible lessons, not tested and not in use. /memory lessons shows them; /memory learning off stops this.', ''))
        self.cog.close()
        text, _, _ = self.repl(['one', 'two', '/memory learning', '/memory learning', '/quit'], turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt'))
        self.assertEqual(text.count(line), 1)
        self.assertNotIn(line, text[:text.index('done 2')])

    def test_notice_leaves_out_lessons_that_are_gone_and_is_silent_when_off(self):
        s = self.session(turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt'))
        s.turn('one')
        s.turn('two')
        self.learner.notify(s, self.store)
        self.wait()
        self.assertEqual(len(learning.held(self.cog.inquiry_store)), 1)
        s.rewind(1)
        self.assertEqual(self.learner.notice(s, self.store), '')
        self.journal('c.py', rounds=2)
        self.learn()
        self.store.update(settings={'learning': 'off'})
        self.assertEqual(self.learner.notice(s, self.store), '')
        self.journal('d.py', rounds=2)
        self.store.update(settings={'learning': 'on'})
        self.learn()
        broken = mock.Mock()
        broken.load.side_effect = OSError('cannot open settings')
        self.assertEqual(self.learner.notice(s, broken), '')          # never raises into the session

    def test_status_shows_learning(self):
        for saved in ('on', 'off'):
            if saved == 'off':
                self.store.update(settings={'learning': 'off'})
            commands.status(self.context(self.session([])), '')
            self.assertRegex(self.out.getvalue(), r'learning +%s\b' % saved)

    def test_memory_lessons_and_learning_show_what_was_found(self):
        for _ in range(3):
            self.journal('a.txt', 'b.txt')
        self.journal('odd\x1b[2J.py', rounds=2)
        self.learn()
        commands.memory(self.context(self.session([])), 'lessons')
        text = self.out.getvalue()
        for piece in (TOGETHER, 'co_change', 'not tested, not in use', '3 recent journals'):
            self.assertIn(piece, text)
        self.assertNotIn('\x1b', text)
        self.learner.error = 'the store is full'
        commands.memory(self.context(self.session([])), 'learning')
        for piece in ('on', '2 of 40', 'the store is full'):
            self.assertIn(piece, self.out.getvalue())


class PhaseThree(Base):
    """Journals as record_journal keeps them, for lessons from rounds, repairs and undone turns."""
    def work(self, *files, outcome='passed', checks=(), tools=(), cog=None, **kw):
        """checks: (exit code, files changed so far) per round. tools: names, in order."""
        return (cog or self.cog).record_journal(
            prompt='p', outcome=outcome, changed_files=files, check_rounds=len(checks), tool_outcomes=[{'tool': t, 'outcome': 'succeeded'} for t in tools],
            rounds=[{'exit_code': code, 'files': sorted(names), 'errors': []} for code, names in checks], **kw)

    def texts(self, cog=None):
        return [r['text'] for r in self.rows(cog) if r['text'] is not None]

    def undone(self, *files, cog=None, text='x'):
        """A real turn that wrote these files and was undone by the owner. Returns its journal id."""
        cog = cog or self.cog
        s = loop.Session(Script(turn(text, *files)), tools.Tools(cog.project, lambda *a: True), check=OK, cognition=cog)
        s.turn('go')
        journal_id = s.checkpoints[-1]['journal_id']
        s.rewind(0)
        return journal_id

    def events(self, cog=None):
        with (cog or self.cog).inquiry_store._transaction(write=False) as db:
            return [dict(r) for r in db.execute("SELECT * FROM sources WHERE producer_id='owner_correction' AND payload IS NOT NULL ORDER BY rowid")]


class JournalFieldTests(PhaseThree):          # 3.1
    def test_journal_keeps_rounds_session_and_declared_repair(self):
        s = self.session([say('', [write('a.txt', '1')]), say('done'), say('', [write('b.txt', '1', 'c2')]), say('fixed')])
        s.check = '%s -c "import pathlib;0 if pathlib.Path(\'b.txt\').exists() else int(\'x\')"' % sys.executable
        self.context(s)          # names the session, as the terminal does
        s.turn('one', correction_of='run-before')
        entry = self.cog.journals()[0]
        self.assertEqual(entry.get('rounds'), [{'exit_code': 1, 'files': ['a.txt'], 'errors': ['ValueError']},
                                               {'exit_code': 0, 'files': ['a.txt', 'b.txt'], 'errors': []}])
        self.assertEqual((entry['session_id'], entry['correction_of'], entry['learned_notes']), (self.cog._session_id, 'run-before', []))

    def test_error_names_are_ascii_bounded_and_at_most_three(self):
        words = ['BadError', 'BadError', 'badError', 'ÉtatError', 'xÉBadError', 'Error', 'A' * 56 + 'Error', 'A' * 55 + 'Error',
                 'An_Exception', 'ErrorThing', 'C3Error', 'FourthError']
        s = self.session(turn('1', 'a.txt'))
        s.check, s.max_check_rounds = 'the check', 1
        with mock.patch.object(s.tools, 'run', return_value=(1, 'the secret output ' + ' '.join(words))):
            s.turn('one')
        rounds = self.cog.journals()[0].get('rounds')
        self.assertEqual(rounds and rounds[0]['errors'], ['BadError', 'A' * 55 + 'Error', 'An_Exception'])

    def test_claim_and_agent_checks_are_rounds_too(self):
        s = self.session([say('', [{'id': 'r', 'name': 'list_files', 'arguments': {}}]), say('GOAL COMPLETE')])
        s.turn('one', verify_claim=lambda reply: True)
        self.assertEqual([j.get('rounds') for j in self.cog.journals()], [[{'exit_code': 0, 'files': [], 'errors': []}]])
        s = self.session(turn('1', 'a.txt'))
        s.library = mock.Mock(agents={'a': 1}, agent=lambda name: {'allowed_tools': None, 'instructions': 'i'}, catalog=lambda: '')
        s.agent_turn('a', 'go')
        self.assertIn([{'exit_code': 0, 'files': ['a.txt'], 'errors': []}], [j.get('rounds') for j in self.cog.journals()])


    def test_journal_that_fits_only_without_the_new_fields_is_kept_without_them(self):
        files = ['%s.txt' % (c * 40) for c in 'abcde']
        self.cog.inquiry_store.limits['max_entry_characters'] = 1200
        self.work(*files, checks=[(1, files), (0, files)])
        self.work('a.txt', checks=[(1, ['a.txt'])])
        self.assertEqual([(len(j['changed_files']), 'rounds' in j) for j in sorted(self.cog.journals(), key=lambda j: len(j['changed_files']))],
                         [(1, True), (5, False)])


class CorrectionTests(PhaseThree):          # 3.2
    def test_undo_records_one_correction_per_undone_journal_without_paths_or_prompt(self):
        clock = FakeClock()
        self._cog = self.cognition(self.project, clock=clock)
        s = self.session(turn('1', 'keep.txt') + turn('2', 'a.txt') + turn('3', 'b.txt', 'c.txt') + turn('4', 'd.txt'), timing=timing.Timing(self.project))
        s.turn('first')
        s.turn('the secret request', task_id='goal-abc')
        s.turn('another secret request')
        ids, run = [p['journal_id'] for p in s.checkpoints], s.checkpoints[2]['run_id']
        s.rewind(1)
        s.turn('fourth')
        s.rewind(1, chat=False)          # /restore: the turn stays in the list
        clock.advance(5)
        s.rewind(0, chat=False)          # it is not counted again
        rows = self.events()
        self.assertEqual([r['source_id'][4:] for r in rows], [ids[1][4:], ids[2][4:]] + [p['journal_id'][4:] for p in (s.checkpoints[1], s.checkpoints[0])])
        self.assertEqual(json.loads(rows[0]['payload']), {'kind': 'undo', 'journal_id': ids[1], 'task': 'goal-abc', 'learned_notes': [], 'file_count': 1})
        self.assertEqual(json.loads(rows[1]['payload']), {'kind': 'undo', 'journal_id': ids[2], 'task': run, 'learned_notes': [], 'file_count': 2})
        for row in rows:
            self.assertEqual((row['origin_type'], row['scope_id']), ('session_event', 'learning'))
            for secret in ('.txt', 'secret', 'request'):
                self.assertNotIn(secret, json.dumps(row))

    def test_rewind_that_puts_nothing_back_records_nothing_and_repairs_keep_their_task(self):
        s = self.session([say('', [{'id': 'r', 'name': 'list_files', 'arguments': {}}]), say('looked')], timing=timing.Timing(self.project))
        s.turn('look')
        self.assertTrue(s.checkpoints[0]['journal_id'])
        s.rewind(0)
        self.assertEqual(self.events(), [])
        s = self.session(turn('1', 'a.txt') + turn('2', 'a.txt') + turn('3', 'a.txt'), timing=timing.Timing(self.project))
        s.turn('one')
        root = s.checkpoints[0]['run_id']
        s.turn('two', correction_of=root)
        s.turn('three', correction_of=s.checkpoints[1]['run_id'])
        s.rewind(1)
        self.assertEqual([json.loads(r['payload'])['task'] for r in self.events()], [root, root])

    def test_forgetting_the_undone_journal_removes_its_correction(self):
        journal_id = self.undone('a.txt')
        self.assertEqual(len(self.events()), 1)
        self.cog.forget_source(journal_id)
        self.assertEqual(self.events(), [])
        with self.cog.inquiry_store._transaction(write=False) as db:
            reasons = {r['target_id']: r['reason'] for r in db.execute('SELECT * FROM tombstones')}
        self.assertEqual(reasons, {journal_id: 'forgotten_by_owner', 'cor-' + journal_id[4:]: 'forgotten_by_owner'})

    def test_full_store_undo_finishes_without_the_correction(self):
        s = self.session(turn('1', 'a.txt') + turn('2', 'a.txt'))
        s.turn('one')
        self.cog.inquiry_store.limits['max_store_bytes'] = 1
        self.assertEqual(s.rewind(0), (['a.txt'], True))
        self.assertEqual((self.events(), (self.project / 'a.txt').exists()), ([], False))
        self.cog.inquiry_store.limits['max_store_bytes'] = 20971520
        s.turn('two')
        s.rewind(0)
        self.assertEqual(len(self.events()), 1)

    def test_undone_scoreboard_work_records_nothing(self):
        self.undone('a.txt')
        self.assertEqual(len(self.events()), 1)
        self.undone('genome/Scoreboard-notes.txt')
        self.assertEqual(len(self.events()), 1)


FIX = 'If the project check fails after a change, look beyond the file just edited; the cause may be in another file.'
SEARCH = 'Before the first edit, read or search the code that will change.'
SMALL = 'Keep each change small: edit only the files the request needs.'
REPAIR = 'Passing the check is not the whole request. Before finishing, compare the result with every part of it.'


class GeneralLessonTests(PhaseThree):          # 3.3
    number = 0

    def fresh(self):
        GeneralLessonTests.number += 1
        project = Path(self.tmp.name) / ('g%d' % GeneralLessonTests.number)
        project.mkdir()
        self._cog = self.cognition(project)

    def fix(self, support):
        self.work('a.py', 'b.py', checks=[(1, ['a.py']), (0, ['a.py', 'b.py'] if support else ['a.py'])])

    def read_first(self, code):
        self.work('a.py', tools=['search_text' if code else 'read_file', 'edit_file'], checks=[(code, ['a.py'])])

    def write_first(self, code):
        self.work('a.py', tools=['list_files', 'write_file', 'read_file'], checks=[(code, ['a.py'])])

    def search(self, support):
        self.read_first(0 if support else 1)
        self.write_first(1 if support else 0)

    def small(self, support):
        GeneralLessonTests.number += 1
        self.undone(*(['a.txt', 'b.txt', 'c.txt'] if support else ['a.txt', 'b.txt']), text=str(GeneralLessonTests.number))

    def repair(self, support):
        GeneralLessonTests.number += 1
        run = 'run-%d' % GeneralLessonTests.number
        self.work('a.py', outcome='passed' if support else 'failed', run_id=run)
        self.work('a.py', run_id=run + 'b', correction_of=run)

    def rows_of_the_table(self):
        return ((FIX, self.fix), (SEARCH, self.search), (SMALL, self.small), (REPAIR, self.repair))

    def test_each_general_lesson_matches_its_table_row(self):
        for text, row in self.rows_of_the_table():
            for support in (True, False):
                with self.subTest(text, support=support):
                    self.fresh()
                    for expected in (False, False, support):
                        row(support)
                        self.learn()
                        self.assertEqual((self.learner.error, text in self.texts()), ('', expected))

    def test_counterexamples_block_a_lesson(self):
        for text, row in self.rows_of_the_table():
            # supports are 3, counterexamples 1 and then 2 (search_first counts both of its groups, so twice that)
            for against, expected in ((1, True), (2, False)):
                with self.subTest(text, against=against):
                    self.fresh()
                    for _ in range(against):
                        row(False)
                    for _ in range(3):
                        row(True)
                    self.learn()
                    self.assertEqual(text in self.texts(), expected)

    def test_search_first_needs_both_groups(self):
        for first, second in ((lambda: self.read_first(0), lambda: self.write_first(1)), (lambda: self.write_first(1), lambda: self.read_first(0))):
            self.fresh()
            for _ in range(6):
                first()
            for expected in (False, False, True):
                second()
                self.learn()
                self.assertEqual(SEARCH in self.texts(), expected)

    def test_unclear_turns_are_not_evidence(self):
        for _ in range(3):
            self.work('a.py', 'b.py', checks=[(None, ['a.py']), (0, ['a.py', 'b.py'])])          # the check did not finish
            self.work('a.py', 'b.py', tools=['read_file', 'edit_file'], checks=[(None, ['a.py'])])
            self.work('a.py', 'b.py', tools=['read_file', 'edit_file'])          # no check
            self.work('a.py', 'b.py', tools=['read_file'], checks=[(0, [])])          # no edit
            self.work('a.py', 'b.py', run_id='x', correction_of='run-nobody-kept')
            for trace in ({'trace_events': [{'kind': 'terminal', 'outcome': 'nonsense'}]},):
                self.work('a.py', 'b.py', checks=[(1, ['a.py']), (0, ['a.py', 'b.py'])], **trace)          # the record did not check out
        self.learn()
        self.assertEqual((self.learner.error, [t for t in (FIX, SEARCH, SMALL, REPAIR) if t in self.texts()]), ('', []))
        for _ in range(3):
            self.fix(True)
        self.learn()
        self.assertIn(FIX, self.texts())

    def test_owner_repair_lesson_comes_only_from_declared_repairs(self):
        s = self.session(sum((turn(str(i), 'a.txt') for i in range(12)), []), timing=timing.Timing(self.project))
        for i in range(3):
            s.turn('do %d' % i, task_id='same-%d' % i)
            s.turn('that was wrong, repair it, undo it, fix the previous task', task_id='same-%d' % i)
        self.learn()
        self.assertNotIn(REPAIR, self.texts())
        for i in range(3):
            s.turn('more %d' % i)
            s.turn('thanks', correction_of=s.checkpoints[-1]['run_id'])
        self.learn()
        self.assertIn(REPAIR, self.texts())

    def test_small_changes_lesson_comes_only_from_observed_undo(self):
        files = ['a.txt', 'b.txt', 'c.txt']
        for i in range(3):
            self.work(*files, outcome='failed')
            s = self.session(turn(str(i), *files))
            s.turn('undo that, it is too big')
            s.rewind(0, files=False)
        self.learn()
        self.assertNotIn(SMALL, self.texts())
        for i in range(3):
            self.undone(*files, text='u%d' % i)
        self.learn()
        self.assertIn(SMALL, self.texts())

    def test_a_full_project_list_does_not_keep_a_general_lesson_out(self):
        for index in range(40):
            self.journal('r%03d.py' % index, rounds=2)
        self.learn()
        for _ in range(3):
            self.fix(True)
        self.learn()
        self.assertIn(FIX, self.texts())

    def test_planted_corrections_of_the_wrong_shape_are_left_out(self):
        good = {'kind': 'undo', 'journal_id': 'j', 'task': 't', 'learned_notes': [], 'file_count': 3}
        bad = [{**good, 'file_count': True}, {**good, 'file_count': '3'}, {**good, 'task': []}, {**good, 'kind': 'said'}, {**good, 'learned_notes': 'x'}, [], 1]
        for number, payload in enumerate(bad * 3):
            if isinstance(payload, dict) and isinstance(payload['task'], str):
                payload = {**payload, 'task': 't%d' % number}
            self.plant(source_id="'b%d'" % number, producer_id="'owner_correction'", scope_id="'learning'", payload="'%s'" % json.dumps(payload))
        for number, payload in enumerate(("CAST(X'66ff' AS TEXT)", "X'ff'", "'['", "'%s'" % ('[' * 11000))):
            self.plant(source_id="'u%d'" % number, producer_id="'owner_correction'", scope_id="'learning'", payload=payload)
        self.learn()
        self.assertEqual((self.learner.error, self.texts()), ('', []))
        for number in range(3):
            self.plant(source_id="'g%d'" % number, producer_id="'owner_correction'", scope_id="'learning'", payload="'%s'" % json.dumps({**good, 'task': 'g%d' % number}))
        self.learn()
        self.assertEqual(self.texts(), [SMALL])


class TaskTests(PhaseThree):          # 3.4
    def fix(self, **kw):
        self.work('a.py', 'b.py', checks=[(1, ['a.py']), (0, ['a.py', 'b.py'])], **kw)
        self.learn()
        return FIX in self.texts()

    def test_fix_elsewhere_needs_three_distinct_tasks(self):
        for number in range(3):
            self.assertFalse(self.fix(run_id='r%d' % number, task_id='goal-one'))          # three turns of one task
        self.assertFalse(self.fix(run_id='r4'))
        self.assertTrue(self.fix(run_id='r5'))

    def test_goal_rounds_count_as_one_task(self):
        s = self.session(turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt') + turn('3', 'a.txt', 'b.txt') + turn('4', 'a.txt', 'b.txt'))
        s.pursue('write them', max_rounds=3)
        self.assertEqual(len(self.cog.journals()), 3)
        self.learn()
        self.assertEqual(self.texts(), [])
        s.turn('another task')
        self.learn()
        self.assertEqual(self.texts(), [TOGETHER])

    def test_resumed_session_task_1_is_a_new_task(self):
        self.assertFalse(self.fix(run_id='r1', task_id='task-1', session_id='s1'))
        self.assertFalse(self.fix(run_id='r2', task_id='task-1', session_id='s2'))
        self.assertTrue(self.fix(run_id='r3', task_id='task-1', session_id='s2'))

    def test_repair_chain_reaches_the_root_task(self):
        self.assertFalse(self.fix(run_id='root'))
        self.assertFalse(self.fix(run_id='second', correction_of='root'))
        self.assertFalse(self.fix(run_id='third', correction_of='second'))
        self.assertFalse(self.fix(run_id='loop-a', correction_of='loop-b'))
        self.assertEqual({j['task'] for j in learning.journals(self.cog.inquiry_store, 'project') if not j['run_id'].startswith('loop')}, {'root'})
        self.work('a.py', run_id='loop-b', correction_of='loop-a')          # a loop, as a planted row could make, ends
        self.assertTrue(self.fix(run_id='another'))

    def test_missing_run_id_uses_the_journal_id(self):
        self.assertFalse(self.fix())
        self.work('a.py', 'b.py', checks=[(1, ['a.py']), (0, ['a.py', 'b.py'])], correction_of=None, run_id='')
        self.assertTrue(self.fix())
        found = learning.journals(self.cog.inquiry_store, 'project')
        self.assertEqual([j['task'] for j in found], [j['journal_id'] for j in found])


class DisplayTests(PhaseThree):          # 3.5
    def test_general_texts_are_exactly_the_four_in_code(self):
        for number in range(3):
            self.work('a.py', 'b.py', tools=['read_file', 'edit_file'], checks=[(0, ['a.py', 'b.py'])], run_id='p%d' % number)
            self.work('a.py', 'b.py', tools=['edit_file'], checks=[(1, ['a.py']), (0, ['a.py', 'b.py'])], run_id='q%d' % number)
            self.work('a.py', correction_of='p%d' % number)
            self.undone('a.txt', 'b.txt', 'c.txt', text=str(number))
        self.learn()
        general = {r['revision_reason']: r['text'] for r in self.rows() if r['revision_reason'] not in learning.PROJECT_KINDS}
        self.assertEqual(general, {'fix_elsewhere': FIX, 'search_first': SEARCH, 'small_changes': SMALL, 'owner_repair': REPAIR})
        self.assertEqual(learning.GENERAL, general)

    def test_lesson_lists_evidence_and_where_it_applies(self):
        made = [self.journal('a.txt', 'b.txt')['id'] for _ in range(10)]
        ids = []
        for number in range(3):
            ids.append(self.undone('x.txt', 'y.txt', 'z.txt', text=str(number)))
        self.learn()
        text = self.memory('lessons')
        for piece in ('10 tasks, 10 recent journals', 'applies to: changes to a.txt, b.txt in this project', 'evidence: ' + ', '.join(reversed(made[2:])),
                      '3 tasks, 3 undone turns', 'applies to: any coding task in this project', ', '.join('cor-' + i[4:] for i in reversed(ids))):
            self.assertIn(piece, text)
        self.assertNotIn(made[1], text)          # at most 8, the newest
        stored = {r['revision_reason']: json.loads(r['source_refs']) for r in self.rows()}
        self.assertEqual([r['source_id'] for r in stored['co_change']], made[:1:-1])
        self.assertEqual({r['source_id'] for r in stored['small_changes']}, {'cor-' + i[4:] for i in ids})

    def test_scoreboard_files_in_a_journal_exclude_it(self):
        for number in range(3):
            for name in ('genome/scoreboard.py', 'Genome/Scoreboard-tasks-v1.json', 'C:/other/genome/scoreboard_child.py'):
                self.work(name, 'b.py', checks=[(1, [name]), (0, [name, 'b.py'])], run_id='%s%d' % (name, number))
                self.work('b.py', run_id='%sr%d' % (name, number), correction_of='%s%d' % (name, number))
        self.learn()
        self.assertEqual((self.learner.error, self.texts()), ('', []))
        self.work('genome/score.py', 'b.py', checks=[(1, ['b.py']), (0, ['b.py', 'genome/score.py'])])
        self.learn()
        self.assertEqual(len(self.texts()), 1)

    def test_displayed_lesson_text_is_escaped(self):
        for number in range(2):
            self.journal('odd\x1b[2J.py', 'b.py')
        self.plant(source_id="'jrn-' || char(27) || char(10) || 'x'", payload="'%s'" % json.dumps(
            {'outcome': 'passed', 'tart_trace': {'valid': True}, 'changed_files': ['odd\x1b[2J.py', 'b.py'], 'check_rounds': 1}))
        self.learn()
        text = self.memory('lessons')
        self.assertNotIn('\x1b', text)
        for piece in ('applies to: changes to b.py, odd\\x1b[2J.py in this project', 'evidence: jrn-\\x1b\\nx, jrn-'):
            self.assertIn(piece, text)


class StateTests(PhaseThree):          # 3.6
    def setUp(self):
        super().setUp()
        self.clock = FakeClock()
        self._cog = self.cognition(self.project, clock=self.clock)

    def both(self):
        for name in ('a.txt', 'b.txt'):
            (self.project / name).write_text('x', encoding='utf-8')
        for _ in range(2):
            self.journal('a.txt', 'b.txt')
        self.learn()
        self.assertEqual(self.texts(), [TOGETHER])

    def fix(self, support=True, **kw):
        self.work('a.py', checks=[(1, ['a.py']), (0, ['a.py', 'b.py'] if support else ['a.py'])], **kw)

    def test_lesson_is_out_of_date_after_thirty_days(self):
        self.both()
        self.clock.advance(30 * 86400)
        self.assertNotIn('out of date', self.memory('lessons'))
        self.clock.advance(1)
        self.assertIn('not tested, not in use; out of date: nothing supports it from the last 30 days', self.memory('lessons'))
        self.journal('a.txt', 'b.txt')
        self.assertNotIn('out of date', self.memory('lessons'))          # support came back

    def test_new_counterexamples_make_it_out_of_date(self):
        (self.project / 'a.py').write_text('x', encoding='utf-8')          # for the project lesson these journals also give
        for _ in range(3):
            self.fix()
        self.learn()
        self.fix(False)
        self.assertNotIn('out of date', self.memory('lessons'))
        self.fix(False)
        self.assertIn('out of date: too much speaks against it; 3 tasks, 3 recent journals; 2 against', self.memory('lessons'))
        self.fix()
        self.fix()
        self.assertNotIn('out of date', self.memory('lessons'))

    def test_missing_project_file_is_checked_through_the_confined_resolver(self):
        self.both()
        self.assertNotIn('out of date', self.memory('lessons'))
        (self.project / 'b.txt').unlink()
        self.assertIn('out of date: a file it names is gone', self.memory('lessons'))
        (self.project / 'b.txt').write_text('y', encoding='utf-8')
        self.assertNotIn('out of date', self.memory('lessons'))
        outside = Path(self.tmp.name) / 'outside.txt'
        outside.write_text('x', encoding='utf-8')
        for number in range(2):
            self.plant(source_id="'jrn-p%d'" % number, payload="'%s'" % json.dumps(
                {'outcome': 'passed', 'tart_trace': {'valid': True}, 'changed_files': ['../outside.txt', 'a.txt'], 'check_rounds': 1}))
        self.learn()
        lines = [line for line in self.memory('lessons').splitlines() if 'abs-' in line]
        self.assertEqual(['out of date: a file it names cannot be checked' in line for line in lines], ['outside' in line for line in lines])
        self.assertEqual(len(lines), 2)

    def test_support_is_computed_from_current_journals_without_a_row_change(self):
        self.both()
        rows = self.rows()
        first = self.cog.journals()[0]['id']
        self.cog.inquiry_store.update_source_availability(first, 'restricted')
        self.assertIn('out of date: too few tasks support it now; 1 task, 1 recent journal)', self.memory('lessons'))
        self.journal('a.txt', 'b.txt')
        text = self.memory('lessons')
        self.assertNotIn('out of date', text)
        self.assertIn('2 tasks, 2 recent journals', text)
        self.cog.inquiry_store.update_source_availability(first, 'available')
        self.assertIn('3 tasks, 3 recent journals', self.memory('lessons'))
        self.assertEqual(self.rows(), rows)

    def test_new_project_lesson_shows_not_tested(self):
        self.both()
        self.assertIn('(not tested, not in use; 2 tasks', self.memory('lessons'))
        (self.project / 'a.txt').unlink()
        self.assertIn('(not tested, not in use; out of date: a file it names is gone; 2 tasks', self.memory('lessons'))

    def test_held_lesson_nothing_supports_any_more_is_out_of_date(self):
        self.plant(table='entries')
        self.assertIn('out of date: too few tasks support it now; 0 tasks', self.memory('lessons'))

    def test_search_first_is_out_of_date_when_one_of_its_groups_is_too_small(self):
        made = []
        for _ in range(3):
            self.work('a.py', tools=['read_file', 'edit_file'], checks=[(0, ['a.py'])])
            made.append(self.work('a.py', tools=['edit_file'], checks=[(1, ['a.py'])])['id'])
        self.learn()
        self.assertNotIn('out of date', self.memory('lessons'))
        self.cog.inquiry_store.update_source_availability(made[0], 'restricted')
        self.assertIn('out of date: too few tasks support it now; 5 tasks', self.memory('lessons'))

    def test_work_with_the_note_loaded_does_not_support_it(self):
        def go(number, note):
            s = self.session([say('', [write('a%d.txt' % number, '1')]), say('done'), say('', [write('b%d.txt' % number, '1', 'c2')]), say('fixed')])
            if note:
                s.notes['zz_learned'] = note
            with mock.patch.object(s.tools, 'run', side_effect=[(1, ''), (0, '')]):
                s.turn('go')
            return s
        for number in range(3):
            s = go(number, 'Lower priority than the owner\'s notes.\n' + FIX)
        self.learn()
        self.assertNotIn(FIX, self.texts())
        key = learning.lesson_key(learning.lesson('fix_elsewhere', (), FIX, [])['digest'])
        self.assertEqual([j['learned_notes'] for j in self.cog.journals()], [[key]] * 3)
        s.rewind(0)
        self.assertEqual([json.loads(r['payload'])['learned_notes'] for r in self.events()], [[key]])
        for number in range(3, 6):
            go(number, SEARCH if number == 3 else '')          # another lesson's note does not matter
        self.learn()
        self.assertIn(FIX, self.texts())


class ForgettingTests(PhaseThree):          # 3.7
    def pair(self, *texts):
        s = self.session(sum((turn(t, 'a.txt', 'b.txt') for t in texts), []))
        for text in texts:
            s.turn(text)
        self.learn()
        return s

    def forget(self, target):
        ctx = self.context(self.session([]))
        commands.inquiry(ctx, 'forget ' + target)
        return self.out.getvalue()

    def reasons(self, kind='entry'):
        with self.cog.inquiry_store._transaction(write=False) as db:
            return {r['target_id']: r['reason'] for r in db.execute('SELECT * FROM tombstones WHERE target_kind=?', (kind,))}

    def test_forgotten_lesson_stays_gone_as_the_count_changes(self):
        made = [self.journal('a.py', 'b.py')['id'] for _ in range(10)]
        self.learn()
        self.assertEqual(len(self.texts()), 1)
        self.cog.forget_source(made[0])          # it supports the lesson, but is not one of the 8 newest that the lesson cites
        self.assertEqual(self.texts(), [])
        for _ in range(2):
            self.journal('a.py', 'b.py')
            self.journal('c.py', 'd.py')
            self.learn()
        self.assertEqual([t.split()[0] for t in self.texts()], ['c.py'])
        self.cog.forget_source(self.rows()[-1]['entry_id'])          # the lesson itself
        for _ in range(2):
            self.journal('c.py', 'd.py')
            self.learn()
        self.assertEqual(self.texts(), [])

    def test_undone_evidence_can_be_replaced_by_other_evidence(self):
        s = self.pair('1', '2')
        self.assertEqual(self.texts(), [TOGETHER])
        undone = s.checkpoints[1]['journal_id']
        s.rewind(1)
        self.assertEqual(self.texts(), [])
        self.learn()
        self.assertEqual(self.texts(), [])
        self.pair('3')
        self.assertEqual(self.texts(), [TOGETHER])
        self.assertNotIn(undone, self.rows()[-1]['source_refs'])
        self.assertEqual(len(learning.held(self.cog.inquiry_store)), 1)
        self.pair('4')
        self.assertEqual(len(learning.held(self.cog.inquiry_store)), 1)

    def test_owner_is_told_that_forgetting_a_supporting_journal_blocks_the_lesson(self):
        line = 'This blocks 1 possible lesson: Genome will not find it again in this project.'
        pair = [self.journal('a.py', 'b.py')['id'] for _ in range(2)]
        other = self.journal('z.py')['id']
        self.learn()
        self.assertNotIn('This blocks', self.forget(other))
        self.assertIn(line, self.forget(pair[0]))
        for _ in range(3):
            self.journal('a.py', 'b.py')
        self.learn()
        self.assertEqual(self.texts(), [])
        for number in range(3):
            self.undone('a.txt', 'b.txt', 'c.txt', text=str(number))
        self.learn()
        self.assertEqual(self.texts(), [SMALL])
        self.assertIn(line, self.forget('jrn-' + self.events()[0]['source_id'][4:]))
        self.assertEqual((self.texts(), len(self.events())), ([], 2))
        repairs = [self.journal('e.py', 'f.py', rounds=2)['id'] for _ in range(2)]
        self.learn()
        self.assertIn('This blocks 2 possible lessons: Genome will not find them again in this project.', self.forget(repairs[0]))

    def test_forgetting_an_undone_journal_removes_the_lesson_found_again_without_it(self):
        s = self.pair('1', '2')
        undone = s.checkpoints[1]['journal_id']
        s.rewind(1)
        self.pair('3')
        self.assertEqual(self.texts(), [TOGETHER])
        self.assertIn('This blocks 1 possible lesson', self.forget(undone))
        self.assertEqual(self.texts(), [])
        self.pair('4', '5')
        self.assertEqual(self.texts(), [])

    def test_undo_after_forget_keeps_the_forgotten_reason(self):
        s = self.pair('1', '2')
        lesson = self.rows()[0]['entry_id']
        self.cog.forget_source(lesson)
        s.rewind(1)
        self.assertEqual(self.reasons()[lesson], 'forgotten_by_owner')
        self.assertEqual(self.rows()[0]['revision_reason'], 'withdrawn:forgotten_by_owner')
        self.pair('3', '4')
        self.assertEqual(self.texts(), [])
        journal_id = s.checkpoints[0]['journal_id']
        self.cog.forget_source(journal_id)
        self.cog.inquiry_store.withdraw('source', journal_id, reason='turn_rewound_by_owner')
        self.assertEqual(self.reasons('source')[journal_id], 'forgotten_by_owner')
        undone = self.pair('5')
        undone.rewind(0)
        self.assertEqual(self.reasons('source')[self.events()[-1]['source_id'].replace('cor-', 'jrn-')], 'turn_rewound_by_owner')


class GuardTests(Base):          # green before and after; each proved by a deliberate break
    def test_headless_run_starts_no_worker(self):
        self.store.update(provider='openai', openai={'api_key': 'sk-fake'}, models={'openai': 'fake-1'})
        self.approve()
        for text in ('1', '2'):
            with mock.patch.object(cli, 'connect', return_value=Script(turn(text, 'a.txt', 'b.txt'))), \
                    mock.patch.object(learning.Learner, 'notify') as notify:
                code = cli.main(['-p', 'go', '--permissions', 'auto'], term=cli.Terminal(lambda _='': '/quit', None, io.StringIO(), fancy=False),
                                store=self.store, project=self.project)
            self.assertEqual(code, 0)
            notify.assert_not_called()
        self.assertEqual([j['outcome'] for j in self.cog.journals()], ['passed', 'passed'])
        self.assertEqual(self.rows(), [])

    def test_project_config_cannot_turn_learning_on(self):
        self.store.update(settings={'learning': 'off'})
        timing.save_config(self.project, {'learning': 'on', 'settings': {'learning': 'on'}})
        _, provider, learner = self.repl(['one', 'two', '/quit'], turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt'))
        self.assertEqual((provider.replies, learner.thread, self.rows()), ([], None, []))
        self.assertEqual(len(self.cog.journals()), 2)

    def test_manual_abstract_and_dream_results_are_unchanged_by_held_lessons(self):
        shown = []
        for learned in (False, True):
            project = Path(self.tmp.name) / ('learned' if learned else 'plain')
            project.mkdir()
            cog = self.cognition(project)
            for _ in range(2):
                self.journal('a.py', 'b.py', cog=cog)
            self.journal('c.py', rounds=2, cog=cog)
            if learned:
                self.learn(cog)
                self.assertEqual(len(self.rows(cog)), 2)
            out = io.StringIO()
            ctx = mock.Mock(project=project, term=cli.Terminal(None, None, out, fancy=False), session=mock.Mock(cognition=cog), sidecar=None)
            for command in ('abstract', 'dream', 'abstract', 'dream', 'journal'):
                commands.memory(ctx, command)
            shown.append(sorted(line for line in out.getvalue().splitlines() if 'jrn-' not in line))          # ids are random, and so is their order
            threads = [t['question'] for t in cog.inquiry_store.list_threads()]
            shown.append(sorted(threads))
        self.assertIn('2 synthesized', ' '.join(shown[0]).replace('Synthesized 2', '2 synthesized'))
        self.assertEqual(shown[:2], shown[2:])

    def test_permit_issued_before_a_pass_still_dispatches_after_it(self):
        for _ in range(2):
            self.journal('a.py', 'b.py')
        store = self.cog.inquiry_store
        permit = store.issue_permit(attempt_id='fg-1', lane='foreground', request_bytes=b'request', endpoint='fake', model_config={})
        self.learn()
        self.assertEqual(len(self.rows()), 1)
        self.assertTrue(store.record_dispatch(permit, b'request'))

    def corrected(self):
        """A kept turn and an undone one, and a check that the correction event is there."""
        self.journal('kept.py', rounds=2)
        made = PhaseThree.undone(self, 'a.txt', 'b.txt', 'c.txt')
        events = PhaseThree.events(self)
        self.assertEqual([json.loads(r['payload'])['journal_id'] for r in events], [made])
        return events[0]['source_id']

    def test_idle_context_never_contains_a_correction(self):
        event = self.corrected()
        context = json.dumps(self.cog.coordinator._build_selection_context())
        self.assertIn('kept.py', context)
        for words in (event, 'owner_correction', 'undo', 'file_count'):
            self.assertNotIn(words, context)

    def test_journals_never_contain_a_correction(self):
        self.corrected()
        for active in (True, False):
            self.assertEqual([j.get('changed_files') for j in self.cog.journals(active_only=active)], [['kept.py']])

    def test_memory_journal_and_dream_work_after_undo(self):
        self.corrected()
        text = self.memory('journal')
        self.assertEqual((text.count('rounds='), 'kept.py' in text), (1, True))
        self.assertIn('1 synthesized, 1 promoted', self.memory('dream'))

    def test_forgotten_journal_gets_no_correction(self):
        self.corrected()
        s = self.session(turn('1', 'z.txt'))
        s.turn('one')
        self.cog.forget_source(s.checkpoints[0]['journal_id'])
        self.assertEqual(s.rewind(0), (['z.txt'], True))
        self.assertEqual(len(PhaseThree.events(self)), 1)

    def test_old_journals_without_the_new_fields_still_read(self):
        for number in range(2):
            self.cog.inquiry_store.record_source(origin_type='session_event', producer_id='session_journaler', scope_id='project', locator='x', content=json.dumps(
                {'id': 'jrn-old%d' % number, 'prompt': 'p', 'outcome': 'passed', 'changed_files': ['a.py', 'b.py'], 'check_rounds': 1, 'tart_trace': {'valid': True}}))
        self.learn()
        self.assertEqual([r['text'] for r in self.rows()], ['a.py and b.py have changed together. When you change one, check the other.'])
        self.assertIn('2 tasks, 2 recent journals', self.memory('lessons'))

    def test_journal_holds_no_check_output_or_prompt_beyond_today(self):
        s = self.session(turn('1', 'a.txt') + [say('again')])
        with mock.patch.object(s.tools, 'run', side_effect=[(1, 'the secret output BadError'), (0, 'another secret output')]):
            s.turn('q' * 300)
        entry = self.cog.journals()[0]
        self.assertEqual(set(entry), {'id', 'prompt', 'outcome', 'changed_files', 'check_rounds', 'failure_notes', 'run_id', 'task_id', 'tool_outcomes',
                                      'tart_trace', 'created_at_utc', 'status', 'session_id', 'correction_of', 'learned_notes', 'rounds',
                                      'source_id', 'source_version', 'content_digest'})
        self.assertEqual({key for one in entry['rounds'] for key in one}, {'exit_code', 'files', 'errors'})
        self.assertNotIn('secret', json.dumps(entry))
        self.assertEqual(json.dumps(entry).count('q'), 240 + json.dumps({k: v for k, v in entry.items() if k != 'prompt'}).count('q'))

    def test_chat_only_rewind_records_nothing(self):
        s = self.session(turn('1', 'a.txt') + turn('2', 'a.txt'))
        s.turn('one')
        result = s.rewind(0, files=False)
        self.assertEqual((PhaseThree.events(self), len(self.cog.journals())), ([], 1))
        self.assertEqual(result, ([], True))

    def test_owner_wording_alone_records_nothing(self):
        s = self.session(sum((turn(str(i), 'a.txt', 'b.txt', 'c.txt') for i in range(6)), []), timing=timing.Timing(self.project))
        for i in range(3):
            s.turn('undo that')
            s.turn('/undo. No, wrong: repair the previous task, it is too big')
        self.assertEqual(PhaseThree.events(self), [])
        self.assertEqual([j['correction_of'] for j in self.cog.journals()], [None] * 6)
        self.learn()
        self.assertFalse({SMALL, REPAIR} & {r['text'] for r in self.rows()})

    def test_undo_still_withdraws_the_journal_and_its_lessons(self):
        s = self.session(turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt'))
        s.turn('one')
        s.turn('two')
        self.learn()
        self.assertEqual([r['text'] for r in self.rows()], [TOGETHER])
        s.rewind(1)
        self.assertEqual(([r['text'] for r in self.rows()], len(self.cog.journals())), ([None], 1))

    def test_no_lesson_enters_engine_memory(self):
        for _ in range(3):
            self.work('a.py', 'b.py', checks=[(1, ['a.py']), (0, ['a.py', 'b.py'])])
        with mock.patch('genome.cognition.Engine', side_effect=AssertionError('engine')) as engine:
            self.learn()
        engine.assert_not_called()
        self.assertEqual(len(self.rows()), 3)          # one general, two about the files
        self.assertFalse((self.project / '.genome' / 'memory.sqlite').exists())

    work = PhaseThree.work

    def test_pass_uses_no_provider_socket_or_engine(self):
        s = self.session(turn('1', 'a.txt', 'b.txt') + turn('2', 'a.txt', 'b.txt'))
        s.turn('one')
        s.turn('two')
        calls = len(s.provider.seen)
        with mock.patch('socket.socket', side_effect=AssertionError('socket')) as sock, \
                mock.patch('genome.cognition.Engine', side_effect=AssertionError('engine')) as engine:
            self.learner.notify(s, self.store)
            self.wait()
        self.assertEqual([r['text'] for r in self.rows()], [TOGETHER])
        sock.assert_not_called()
        engine.assert_not_called()
        self.assertEqual((len(s.provider.seen), self.learner.error, (self.project / '.genome' / 'memory.sqlite').exists()), (calls, '', False))
