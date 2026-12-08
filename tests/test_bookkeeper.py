"""Disposable timing fixtures test ledger/estimator behavior, not coding ETAs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from genome.bookkeeper import APPLICATION_ID, Bookkeeper, comparison_key, main, profile


PROFILE = {'task_family': 'fictional-repair', 'scope': 'one-function',
           'model': 'fictional:model-v1', 'model_config': 'fixture-config-v1',
           'tools': ['editor-v1', 'test-v1'], 'context': 'small', 'harness_revision': 'fixture-rev',
           'validation_profile': 'fixture-oracle-v1', 'environment': 'fixture-host', 'parallelism': 1}


class Clock:
    def __init__(self):
        self.tick = 0
        self.wall = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def now(self):
        return self.tick, self.wall.isoformat()

    def advance(self, seconds, *, wall_seconds=None):
        self.tick += int(seconds * 1_000_000_000)
        self.wall += timedelta(seconds=seconds if wall_seconds is None else wall_seconds)


class BookkeeperTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'timing.sqlite'
        self.clock = Clock()
        self.ledger = Bookkeeper(self.path, fixture_clock=self.clock)
        self.addCleanup(self.ledger.close)

    def success(self, seconds, *, ledger=None, clock=None, metadata=None):
        ledger, clock = ledger or self.ledger, clock or self.clock
        run = ledger.start(PROFILE if metadata is None else metadata)
        clock.advance(seconds)
        ledger.validate(run, 'passed', 'fictional:check')
        ledger.finish(run, 'succeeded')
        return run

    def test_measured_work_waits_retry_and_validation(self):
        run = self.ledger.start(PROFILE)
        self.clock.advance(4)
        self.ledger.validate(run, 'failed', 'fixture:failed-tests')
        self.ledger.retry(run, 'repair failed tests')
        self.clock.advance(3)
        self.ledger.wait(run, 'human')
        self.clock.advance(60)
        self.ledger.resume(run)
        self.clock.advance(2)
        self.ledger.wait(run, 'service')
        self.clock.advance(10)
        self.ledger.resume(run)
        self.clock.advance(1)
        self.ledger.validate(run, 'passed', 'fixture:passed-tests')
        done = self.ledger.finish(run, 'succeeded')
        self.assertEqual(done['active_seconds'], 10)
        self.assertEqual(done['external_wait_seconds'], 70)
        self.assertEqual(done['elapsed_seconds'], 80)
        self.assertEqual(done['retry_count'], 1)
        self.assertEqual(done['retries'][0]['validation']['status'], 'failed')
        self.assertEqual(done['validation']['attempt'], 2)
        self.assertEqual(done['origin'], 'fixture')

    def test_runtime_observation_is_elapsed_not_external_task_success(self):
        with Bookkeeper(self.path) as runtime:
            run = runtime.start(PROFILE)
            time.sleep(.005)
            result = runtime.finish(run, 'failed')
            self.assertGreater(result['active_seconds'], 0)
            self.assertEqual(result['origin'], 'observed')
            self.assertEqual(runtime.estimate(PROFILE)['sample_size'], 0)
            self.assertEqual(runtime.estimate(PROFILE)['observed_outcomes']['failed'], 1)

    def test_cold_start_and_fixtures_never_become_eta(self):
        self.assertEqual(self.ledger.estimate(PROFILE)['status'], 'cold_start')
        self.success(30)
        estimate = self.ledger.estimate(PROFILE, rough_prior_seconds=90)
        self.assertEqual(estimate['sample_size'], 0)
        self.assertEqual(estimate['excluded_fixture_runs'], 1)
        self.assertIsNone(estimate['remaining_active_seconds'])
        self.assertIsNone(estimate['completion_eta_utc'])
        self.assertEqual(estimate['rough_prior']['source'], 'caller_supplied_not_observed')
        self.assertEqual(estimate['rough_prior']['remaining_active_seconds'], 90)

    def test_distribution_and_conditional_remaining_with_explicit_test_clock(self):
        # Runtime-clock replacement is confined to this disposable test database.
        # These simulated observed rows are never retained as real history.
        with patch('genome.bookkeeper._RuntimeClock', return_value=self.clock):
            with Bookkeeper(self.path) as runtime:
                for duration in (10, 20, 30, 40, 100):
                    self.success(duration, ledger=runtime)
                failed = runtime.start(PROFILE)
                self.clock.advance(1)
                runtime.finish(failed, 'failed')
                opened = runtime.start(PROFILE)
                estimate = runtime.estimate(PROFILE)
                self.assertEqual(estimate['status'], 'observed_history')
                self.assertEqual(estimate['sample_size'], 5)
                self.assertEqual(estimate['total_active_seconds'],
                                 {'n': 5, 'mean': 40, 'p50': 30, 'p80': 40,
                                  'p90': 100, 'minimum': 10, 'maximum': 100})
                self.assertEqual(estimate['observed_outcomes']['failed'], 1)
                self.assertEqual(estimate['observed_outcomes']['active'], 1)
                estimate = runtime.estimate(PROFILE, elapsed_active_seconds=25)
                self.assertEqual(estimate['remaining_sample_size'], 3)
                self.assertEqual(estimate['status'], 'sparse_history')
                self.assertEqual(estimate['remaining_active_seconds']['p50'], 15)
                self.assertEqual(estimate['remaining_active_seconds']['p90'], 75)
                self.assertEqual(runtime.get(opened)['status'], 'active')
                estimate = runtime.estimate(PROFILE, elapsed_active_seconds=100)
                self.assertEqual(estimate['status'], 'beyond_observed_history')
                self.assertIsNone(estimate['remaining_active_seconds'])

    def test_zero_duration_initial_sample_and_exceeded_prior_are_honest(self):
        with patch('genome.bookkeeper._RuntimeClock', return_value=self.clock):
            with Bookkeeper(self.path) as runtime:
                self.success(0, ledger=runtime)
                self.assertEqual(runtime.estimate(PROFILE)['remaining_active_seconds']['p50'], 0)
                estimate = runtime.estimate(PROFILE, elapsed_active_seconds=5, rough_prior_seconds=2)
                self.assertEqual(estimate['status'], 'beyond_observed_history')
                self.assertTrue(estimate['rough_prior']['exceeded'])

    def test_exact_profiles_never_pool_model_context_or_configuration(self):
        with patch('genome.bookkeeper._RuntimeClock', return_value=self.clock):
            with Bookkeeper(self.path) as runtime:
                self.success(10, ledger=runtime)
                for key in PROFILE:
                    variant = dict(PROFILE)
                    variant[key] = (2 if key == 'parallelism' else ['other-tool'] if key == 'tools' else 'other')
                    with self.subTest(key=key):
                        self.assertEqual(runtime.estimate(variant)['sample_size'], 0)
                reordered = dict(PROFILE, tools=['test-v1', 'editor-v1', 'test-v1'])
                self.assertEqual(runtime.estimate(reordered)['sample_size'], 1)

    def test_unknown_metadata_never_becomes_evidence_backed_eta(self):
        with patch('genome.bookkeeper._RuntimeClock', return_value=self.clock):
            with Bookkeeper(self.path) as runtime:
                for value in ('unknown', 'UNSPECIFIED', ' unknown '):
                    for key in ('model', 'tools'):
                        metadata = dict(PROFILE, **{key: [value] if key == 'tools' else value})
                        self.success(10, ledger=runtime, metadata=metadata)
                        estimate = runtime.estimate(metadata)
                        self.assertEqual(estimate['status'], 'insufficient_metadata')
                        self.assertEqual(estimate['sample_size'], 0)

    def test_retry_invalidates_current_success_validation(self):
        run = self.ledger.start(PROFILE)
        self.ledger.validate(run, 'passed', 'fixture:before-retry')
        self.ledger.retry(run, 'new attempt')
        with self.assertRaisesRegex(ValueError, 'passing current-attempt'):
            self.ledger.finish(run, 'succeeded')
        self.ledger.validate(run, 'not_run', 'fixture:no-check')
        with self.assertRaises(ValueError):
            self.ledger.finish(run, 'succeeded')
        self.ledger.validate(run, 'passed', 'fixture:new-check')
        self.assertEqual(self.ledger.finish(run, 'succeeded')['validation']['attempt'], 2)

    def test_invalid_transitions_rollback_elapsed_and_events(self):
        run = self.ledger.start(PROFILE)
        self.clock.advance(3)
        with self.assertRaises(ValueError):
            self.ledger.resume(run)
        self.assertEqual(self.ledger.events(run), [])
        self.ledger.wait(run, 'queue')
        self.clock.advance(5)
        for operation in (lambda: self.ledger.wait(run, 'human'),
                          lambda: self.ledger.retry(run, 'retry'),
                          lambda: self.ledger.validate(run, 'passed', 'fixture:x'),
                          lambda: self.ledger.finish(run, 'succeeded')):
            with self.assertRaises(ValueError):
                operation()
        self.ledger.resume(run)
        done = self.ledger.finish(run, 'cancelled')
        self.assertEqual(done['active_seconds'], 3)
        self.assertEqual(done['wait_seconds']['queue'], 5)
        self.assertEqual(len(self.ledger.events(run)), 3)

    def test_idempotent_retry_and_finish_do_not_double_count(self):
        run = self.ledger.start(PROFILE, run_id='run-1')
        self.assertEqual(self.ledger.start(PROFILE, run_id='run-1'), run)
        self.clock.advance(3)
        first = self.ledger.retry(run, 'repair', event_id='retry-1')
        self.clock.advance(4)
        self.assertEqual(self.ledger.retry(run, 'repair', event_id='retry-1'), first)
        with self.assertRaisesRegex(ValueError, 'different content'):
            self.ledger.retry(run, 'different', event_id='retry-1')
        self.ledger.validate(run, 'passed', 'fixture:check')
        finished = self.ledger.finish(run, 'succeeded', event_id='end')
        self.clock.advance(100)
        self.assertEqual(self.ledger.finish(run, 'succeeded', event_id='end'), finished)
        self.assertEqual(finished['active_seconds'], 7)
        self.assertEqual(finished['retry_count'], 1)
        with self.assertRaisesRegex(ValueError, 'terminal'):
            self.ledger.wait(run, 'human')

    def test_reopened_run_has_unknown_gap_and_explicit_interrupt_fences_owner(self):
        run = self.ledger.start(PROFILE)
        self.clock.advance(3)
        self.ledger.wait(run, 'service')
        self.clock.advance(100)
        with Bookkeeper(self.path, fixture_clock=Clock()) as other:
            pending = other.get(run)
            self.assertIsNone(pending['elapsed_seconds'])
            self.assertEqual(pending['active_seconds'], 3)
            self.assertEqual(pending['observation'], 'last_recorded_boundary')
            with self.assertRaisesRegex(ValueError, 'another recorder'):
                other.resume(run)
            interrupted = other.interrupt(run, 'process stopped', event_id='recover')
            self.assertFalse(interrupted['timing_complete'])
            self.assertIsNone(interrupted['elapsed_seconds'])
            self.assertEqual(interrupted['accounted_elapsed_seconds'], 3)
            with self.assertRaisesRegex(ValueError, 'terminal'):
                self.ledger.resume(run)

    def test_utc_jump_does_not_change_monotonic_duration(self):
        run = self.ledger.start(PROFILE)
        self.clock.advance(5, wall_seconds=-300)
        result = self.ledger.finish(run, 'failed')
        self.assertEqual(result['active_seconds'], 5)
        self.assertEqual(result['clock_adjustments'], 1)

    def test_monotonic_regression_is_rejected_without_writes(self):
        self.clock.advance(10)
        run = self.ledger.start(PROFILE)
        self.clock.advance(-5)
        with self.assertRaisesRegex(ValueError, 'backwards'):
            self.ledger.finish(run, 'failed')
        self.assertEqual(self.ledger.events(run), [])
        self.ledger.interrupt(run, 'clock discontinuity')
        self.assertFalse(self.ledger.get(run)['timing_complete'])

    def test_invalid_numbers_and_profiles_are_rejected(self):
        for value in (True, -1, float('inf'), float('nan'), '1'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.ledger.estimate(PROFILE, elapsed_active_seconds=value)
        for value in (True, 0, -1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                self.ledger.estimate(PROFILE, rough_prior_seconds=value)
        for variant in ({}, dict(PROFILE, extra='x'), dict(PROFILE, parallelism=True),
                        dict(PROFILE, tools='shell'), dict(PROFILE, scope='')):
            with self.assertRaises(ValueError):
                self.ledger.start(variant)
        for bad_id in ('', 0, False):
            with self.assertRaises(ValueError):
                self.ledger.start(PROFILE, run_id=bad_id)
        self.assertEqual(comparison_key(PROFILE), comparison_key(profile(PROFILE)))

    def test_foreign_future_and_malformed_schemas_are_refused_unchanged(self):
        for kind in ('foreign', 'future', 'malformed'):
            path = Path(self.temp.name) / f'{kind}.sqlite'
            with closing(sqlite3.connect(path)) as conn:
                conn.execute('CREATE TABLE runs (wrong TEXT)')
                conn.execute('CREATE TABLE events (wrong TEXT)')
                if kind != 'foreign':
                    conn.execute(f'PRAGMA application_id={APPLICATION_ID}')
                    conn.execute('PRAGMA user_version=' + ('2' if kind == 'future' else '1'))
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'unsupported'):
                Bookkeeper(path)
            self.assertEqual(path.read_bytes(), before)

    def test_read_only_open_and_cli_never_initialize_or_change_files(self):
        empty = Path(self.temp.name) / 'empty.sqlite'
        empty.touch()
        with self.assertRaises(ValueError):
            main(['--database', str(empty), '--run', 'missing'])
        self.assertEqual(empty.read_bytes(), b'')
        run = self.success(4)
        before = self.path.read_bytes()
        with Bookkeeper(self.path, read_only=True) as reader:
            self.assertEqual(reader.get(run)['active_seconds'], 4)
            self.assertEqual(reader.estimate(PROFILE)['excluded_fixture_runs'], 1)
            with self.assertRaisesRegex(RuntimeError, 'read-only'):
                reader.start(PROFILE)
        self.assertEqual(self.path.read_bytes(), before)

    def test_event_capacity_preserves_finish_and_interruption(self):
        with patch('genome.bookkeeper.MAX_EVENTS', 1):
            run = self.ledger.start(PROFILE)
            self.ledger.validate(run, 'passed', 'fixture:passed')
            with self.assertRaisesRegex(ValueError, 'event limit'):
                self.ledger.retry(run, 'too many')
            self.assertEqual(self.ledger.finish(run, 'succeeded')['status'], 'succeeded')
            other = self.ledger.start(PROFILE)
            self.ledger.wait(other, 'human')
            self.assertEqual(self.ledger.interrupt(other, 'stopped')['status'], 'interrupted')

    def test_multiple_runs_are_independent_not_summed_as_wall_time(self):
        a = self.ledger.start(PROFILE)
        self.clock.advance(2)
        b = self.ledger.start(PROFILE)
        self.clock.advance(3)
        self.assertEqual(self.ledger.finish(a, 'failed')['active_seconds'], 5)
        self.assertEqual(self.ledger.finish(b, 'failed')['active_seconds'], 3)

    def test_concurrent_same_event_is_idempotent_and_completion_is_single(self):
        run = self.ledger.start(PROFILE)
        self.clock.advance(2)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: self.ledger.retry(run, 'repair', event_id='one'), range(16)))
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(self.ledger.get(run)['retry_count'], 1)
        self.ledger.validate(run, 'passed', 'fixture:passed')
        def finish(index):
            try:
                return self.ledger.finish(run, 'succeeded', event_id=str(index))['status']
            except ValueError:
                return 'terminal'
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(finish, range(8)))
        self.assertEqual(outcomes.count('succeeded'), 1)

    def test_multiple_processes_initialize_and_write_without_lost_records(self):
        path = Path(self.temp.name).resolve() / 'shared.sqlite'
        script = '''
import json,sys
from genome.bookkeeper import Bookkeeper
class Clock:
    def now(self): return 0, '2026-01-01T00:00:00+00:00'
with Bookkeeper(sys.argv[1], fixture_clock=Clock()) as ledger:
    for i in range(5):
        run=ledger.start(json.loads(sys.argv[2]))
        ledger.validate(run,'passed','fixture:passed')
        ledger.finish(run,'succeeded')
'''
        processes = [subprocess.Popen([sys.executable, '-B', '-S', '-c', script, str(path), json.dumps(PROFILE)],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]
        for process in processes:
            try:
                out, err = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                out, err = process.communicate()
                self.fail('bounded child process timed out: ' + err)
            self.assertEqual(process.returncode, 0, out + err)
        with closing(sqlite3.connect(path)) as conn:
            self.assertEqual(conn.execute('SELECT count(*) FROM runs').fetchone()[0], 20)
            self.assertEqual(conn.execute('SELECT count(*) FROM events').fetchone()[0], 40)
        with Bookkeeper(path) as reader:
            self.assertEqual(reader.estimate(PROFILE)['excluded_fixture_runs'], 20)

    def test_close_leaves_open_runs_unfinished_and_fork_identity_is_rejected(self):
        run = self.ledger.start(PROFILE)
        with patch('genome.bookkeeper.os.getpid', return_value=os.getpid() + 1):
            with self.assertRaisesRegex(RuntimeError, 'another process'):
                self.ledger.get(run)
        self.ledger.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            self.ledger.get(run)
        with Bookkeeper(self.path) as reader:
            self.assertEqual(reader.get(run)['status'], 'active')
            self.assertIsNone(reader.get(run)['elapsed_seconds'])


if __name__ == '__main__':
    unittest.main()
