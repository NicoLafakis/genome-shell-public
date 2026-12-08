"""Fixed fictional timing oracles. No observed task samples or live-model claims."""

from datetime import datetime, timedelta, timezone

from .bookkeeper import Bookkeeper


CASES = {
    'bookkeeper_timing': 'task_timing',
    'bookkeeper_event_fencing': 'timing_integrity',
    'bookkeeper_cold_start': 'eta_evidence',
}
PROFILE = {
    'task_family': 'code_repair', 'scope': 'single_fixture', 'model': 'fictional-model',
    'model_config': 'fixture-config-v1', 'tools': ['fixture-tool'], 'context': 'fixed-context', 'harness_revision': 'fixture-v1',
    'validation_profile': 'fixed-oracle-v1', 'environment': 'fictional', 'parallelism': 1,
}


class Clock:
    def __init__(self):
        self.seconds = 0

    def now(self):
        return (self.seconds * 1_000_000_000,
                (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=self.seconds)).isoformat())

    def advance(self, seconds):
        self.seconds += seconds


def _rejected(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError('invalid bookkeeping transition was accepted')


def check(name, path):
    clock = Clock()
    with Bookkeeper(path, fixture_clock=clock) as ledger:
        if name == 'bookkeeper_timing':
            run = ledger.start(PROFILE, run_id='timed-fixture')
            clock.advance(10)
            for reason, seconds in [('human', 20), ('service', 30), ('queue', 40)]:
                ledger.wait(run, reason)
                clock.advance(seconds)
                ledger.resume(run)
            ledger.validate(run, 'passed', 'fixture:first-attempt')
            clock.advance(5)
            ledger.retry(run, 'fixture revision')
            assert ledger.get(run)['validation'] is None, 'retry retained obsolete validation'
            _rejected(lambda: ledger.finish(run, 'succeeded'))
            clock.advance(7)
            ledger.validate(run, 'passed', 'fixture:current-attempt')
            final = ledger.finish(run, 'succeeded')
            assert final['origin'] == 'fixture'
            assert final['active_seconds'] == 22, final
            assert final['wait_seconds'] == {'human': 20, 'service': 30, 'queue': 40}, final
            assert final['external_wait_seconds'] == 90 and final['elapsed_seconds'] == 112
            assert final['retry_count'] == 1 and final['attempt'] == 2
            assert final['validation']['attempt'] == 2
            assert final['validation']['authenticity'] == 'caller_reported_not_independently_verified'
            _rejected(lambda: ledger.resume(run))
            return {'origin': 'fixture', 'active_seconds': 22, 'wait_seconds': final['wait_seconds'],
                    'retry_count': 1, 'validation': final['validation']}
        if name == 'bookkeeper_event_fencing':
            run = ledger.start(PROFILE, run_id='event-fixture')
            assert ledger.start(PROFILE, run_id=run) == run
            clock.advance(3)
            first = ledger.wait(run, 'service', event_id='wait-once')
            clock.advance(9)
            assert ledger.wait(run, 'service', event_id='wait-once') == first
            _rejected(lambda: ledger.wait(run, 'human', event_id='wait-once'))
            assert len(ledger.events(run)) == 1
            ledger.resume(run, event_id='resume-once')
            before = ledger.get(run)
            with Bookkeeper(path, fixture_clock=clock) as other:
                _rejected(lambda: other.retry(run, 'foreign recorder'))
                assert other.get(run)['observation'] == 'last_recorded_boundary'
                clock.advance(100)
                stopped = other.interrupt(run, 'fixture lost recorder', event_id='stop-once')
                assert other.interrupt(run, 'fixture lost recorder', event_id='stop-once') == stopped
                assert stopped['status'] == 'interrupted' and not stopped['timing_complete']
                assert stopped['elapsed_seconds'] is None
                assert stopped['active_seconds'] == before['active_seconds'] == 3
                assert stopped['wait_seconds'] == before['wait_seconds']
            _rejected(lambda: ledger.retry(run, 'stale recorder'))
            _rejected(lambda: ledger.finish(run, 'failed'))
            assert len(ledger.events(run)) == 3
            return {'origin': 'fixture', 'duplicate_event_counted_once': True,
                    'interrupted_gap_unmeasured': True, 'stale_recorder_fenced': True}
        if name == 'bookkeeper_cold_start':
            for index, seconds in enumerate((10, 20, 30)):
                run = ledger.start(PROFILE, run_id=f'eta-fixture-{index}')
                clock.advance(seconds)
                ledger.validate(run, 'passed', 'fixture:validation')
                ledger.finish(run, 'succeeded')
            estimate = ledger.estimate(PROFILE)
            assert estimate['status'] == 'cold_start', estimate
            assert estimate['sample_size'] == estimate['remaining_sample_size'] == 0
            assert estimate['excluded_fixture_runs'] == 3
            assert estimate['total_active_seconds'] is None and estimate['remaining_active_seconds'] is None
            assert estimate['external_wait_forecast_seconds'] is None and estimate['completion_eta_utc'] is None
            assert not any(estimate['observed_outcomes'].values())
            prior = ledger.estimate(PROFILE, elapsed_active_seconds=5, rough_prior_seconds=60)
            assert prior['status'] == 'cold_start' and prior['sample_size'] == 0
            assert prior['rough_prior'] == {'source': 'caller_supplied_not_observed',
                                           'total_active_seconds': 60, 'remaining_active_seconds': 55,
                                           'exceeded': False}
            return {'origin': 'fixture', 'estimate': estimate, 'rough_prior': prior['rough_prior']}
        raise ValueError(f'unknown bookkeeper control: {name}')
