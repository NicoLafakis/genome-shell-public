"""Opt-in coding-task elapsed-time ledger. No provider or automatic task hooks."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import threading
import time
import uuid


SCHEMA_VERSION = 1
APPLICATION_ID = 0x47424B31
MAX_RUNS = 10000
MAX_EVENTS = 2000
PROFILE_FIELDS = {'task_family', 'scope', 'model', 'model_config', 'tools', 'context',
                  'harness_revision', 'validation_profile', 'environment', 'parallelism'}
WAIT_REASONS = {'human', 'service', 'queue'}
TERMINAL = {'succeeded', 'failed', 'cancelled', 'interrupted'}
SCHEMA_SQL = {
    'runs': 'CREATE TABLE runs (id TEXT PRIMARY KEY, profile_key TEXT NOT NULL, record TEXT NOT NULL)',
    'events': 'CREATE TABLE events (run_id TEXT NOT NULL REFERENCES runs(id), event_id TEXT NOT NULL, payload TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(run_id,event_id))',
    'run_profile': 'CREATE INDEX run_profile ON runs(profile_key)',
}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _label(value, name, limit=160):
    if (type(value) is not str or not value.strip() or len(value) > limit
            or any(ord(c) < 32 for c in value)):
        raise ValueError(f'{name} must be a nonempty bounded label')
    return value.strip()


def profile(value):
    """Normalize a declared comparison profile; do not infer missing metadata."""
    if type(value) is not dict or set(value) != PROFILE_FIELDS:
        raise ValueError('profile must contain exactly ' + ', '.join(sorted(PROFILE_FIELDS)))
    result = {key: _label(value[key], key) for key in PROFILE_FIELDS - {'tools', 'parallelism'}}
    tools = value['tools']
    if type(tools) not in (list, tuple) or len(tools) > 32:
        raise ValueError('tools must be a bounded list')
    result['tools'] = sorted({_label(tool, 'tool') for tool in tools})
    parallelism = value['parallelism']
    if type(parallelism) is not int or not 1 <= parallelism <= 128:
        raise ValueError('parallelism must be an integer from 1 to 128')
    result['parallelism'] = parallelism
    return result


def comparison_key(value):
    return hashlib.sha256(_json(profile(value)).encode()).hexdigest()


def _known(value):
    labels = [v for v in value.values() if type(v) is str] + value['tools']
    return all(v.strip().lower() not in {'unknown', 'unspecified'} for v in labels)


def _timestamp(value):
    if type(value) is not str:
        raise ValueError('UTC timestamp must be a string')
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError('timestamp must have a UTC offset')
    return stamp


class _RuntimeClock:
    def now(self):
        return time.perf_counter_ns(), datetime.now(timezone.utc).isoformat()


class Bookkeeper:
    """One recorder session; independent sessions may share the ledger.

    Supplying fixture_clock always labels records fixture. Its now() returns
    (monotonic nanoseconds, ISO UTC timestamp). Never supply production secrets.
    """
    def __init__(self, path, *, fixture_clock=None, read_only=False):
        self.path = Path(path)
        self.session = uuid.uuid4().hex
        self.pid = os.getpid()
        self.origin = 'fixture' if fixture_clock is not None else 'observed'
        self._clock = fixture_clock if fixture_clock is not None else _RuntimeClock()
        self._lock = threading.RLock()
        self._closed = False
        self._read_only = read_only
        with self._transaction(write=not read_only) as conn:
            schema = dict(conn.execute("SELECT name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
            app = conn.execute('PRAGMA application_id').fetchone()[0]
            version = conn.execute('PRAGMA user_version').fetchone()[0]
            if not schema and app == version == 0 and not read_only:
                for sql in SCHEMA_SQL.values():
                    conn.execute(sql)
                conn.execute(f'PRAGMA application_id={APPLICATION_ID}')
                conn.execute(f'PRAGMA user_version={SCHEMA_VERSION}')
            elif app != APPLICATION_ID or version != SCHEMA_VERSION or schema != SCHEMA_SQL:
                raise ValueError('foreign or unsupported bookkeeper database; no migration')

    @contextmanager
    def _transaction(self, *, write=True):
        with self._lock:
            if self._closed or os.getpid() != self.pid:
                raise RuntimeError('recorder closed or used from another process')
            if write and self._read_only:
                raise RuntimeError('read-only ledger')
            location = self.path.resolve().as_uri() + ('?mode=ro' if self._read_only else '?mode=rwc')
            conn = sqlite3.connect(location, uri=True, timeout=10, isolation_level=None)
            try:
                conn.execute('PRAGMA foreign_keys=ON')
                conn.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                yield conn
                conn.execute('COMMIT')
            except BaseException:
                if conn.in_transaction:
                    conn.execute('ROLLBACK')
                raise
            finally:
                conn.close()

    def close(self):
        """Does not fabricate completion or close an unobserved interval."""
        with self._lock:
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _now(self):
        tick, stamp = self._clock.now()
        if type(tick) is not int or tick < 0:
            raise ValueError('monotonic clock must return nonnegative integer nanoseconds')
        _timestamp(stamp)
        return tick, stamp

    @staticmethod
    def _load(conn, run_id):
        _label(run_id, 'run_id')
        row = conn.execute('SELECT record FROM runs WHERE id=?', (run_id,)).fetchone()
        if row is None:
            raise KeyError('unknown run')
        return json.loads(row[0])

    @staticmethod
    def _save(conn, run):
        conn.execute('UPDATE runs SET record=? WHERE id=?', (_json(run), run['run_id']))

    def start(self, metadata, *, run_id=None):
        metadata = profile(metadata)
        run_id = _label(uuid.uuid4().hex if run_id is None else run_id, 'run_id')
        with self._transaction() as conn:
            row = conn.execute('SELECT record FROM runs WHERE id=?', (run_id,)).fetchone()
            if row is not None:
                existing = json.loads(row[0])
                if existing['session'] == self.session and existing['profile'] == metadata:
                    return run_id
                raise ValueError('run_id already belongs to another start')
            if conn.execute('SELECT count(*) FROM runs').fetchone()[0] >= MAX_RUNS:
                raise ValueError('ledger run limit reached; retain history and use a new ledger')
            tick, stamp = self._now()
            record = {'run_id': run_id, 'session': self.session, 'origin': self.origin,
                      'profile': metadata, 'status': 'active', 'started_at_utc': stamp,
                      'finished_at_utc': None, 'last_at_utc': stamp, 'last_tick_ns': tick,
                      'active_ns': 0, 'wait_ns': {reason: 0 for reason in sorted(WAIT_REASONS)},
                      'wait_reason': None, 'timing_complete': True, 'clock_adjustments': 0,
                      'attempt': 1, 'retries': [], 'validation': None, 'revision': 0}
            conn.execute('INSERT INTO runs VALUES (?,?,?)',
                         (run_id, comparison_key(metadata), _json(record)))
        return run_id

    def _settle(self, run):
        tick, stamp = self._now()
        delta = tick - run['last_tick_ns']
        if delta < 0:
            raise ValueError('monotonic clock moved backwards; timing not recorded')
        if _timestamp(stamp) < _timestamp(run['last_at_utc']):
            run['clock_adjustments'] += 1
        if run['status'] == 'active':
            run['active_ns'] += delta
        else:
            run['wait_ns'][run['wait_reason']] += delta
        run['last_tick_ns'], run['last_at_utc'] = tick, stamp

    def _change(self, run_id, kind, values, event_id, apply, *, recover=False):
        event_id = _label(uuid.uuid4().hex if event_id is None else event_id, 'event_id')
        payload = _json({'kind': kind, **values})
        with self._transaction() as conn:
            run = self._load(conn, run_id)
            prior = conn.execute('SELECT payload,result FROM events WHERE run_id=? AND event_id=?',
                                 (run_id, event_id)).fetchone()
            if prior:
                if prior[0] != payload:
                    raise ValueError('event_id reused with different content')
                return json.loads(prior[1])
            if run['status'] in TERMINAL:
                raise ValueError('run is terminal')
            if not recover and run['session'] != self.session:
                raise ValueError('run belongs to another recorder session')
            if kind not in {'finish', 'interrupt'} and conn.execute(
                    'SELECT count(*) FROM events WHERE run_id=?', (run_id,)).fetchone()[0] >= MAX_EVENTS:
                raise ValueError('run event limit reached')
            if not recover:
                self._settle(run)
            apply(run)
            run['revision'] += 1
            self._save(conn, run)
            result = self._view(run, ongoing=False)
            conn.execute('INSERT INTO events VALUES (?,?,?,?)', (run_id, event_id, payload, _json(result)))
            return result

    def wait(self, run_id, reason, *, event_id=None):
        if reason not in WAIT_REASONS:
            raise ValueError('wait reason must be human, service or queue')
        def apply(run):
            if run['status'] != 'active':
                raise ValueError('already waiting; resume before another wait')
            run['status'], run['wait_reason'] = 'waiting', reason
        return self._change(run_id, 'wait', {'reason': reason}, event_id, apply)

    def resume(self, run_id, *, event_id=None):
        def apply(run):
            if run['status'] != 'waiting':
                raise ValueError('run is not waiting')
            run['status'], run['wait_reason'] = 'active', None
        return self._change(run_id, 'resume', {}, event_id, apply)

    def retry(self, run_id, reason, *, event_id=None):
        reason = _label(reason, 'retry reason')
        def apply(run):
            if run['status'] != 'active':
                raise ValueError('resume before retry')
            run['retries'].append({'attempt': run['attempt'], 'reason': reason,
                                   'at_utc': run['last_at_utc'], 'active_ns': run['active_ns'],
                                   'validation': run['validation']})
            run['attempt'] += 1
            run['validation'] = None
        return self._change(run_id, 'retry', {'reason': reason}, event_id, apply)

    def validate(self, run_id, status, evidence_ref, *, event_id=None):
        if status not in {'passed', 'failed', 'not_run'}:
            raise ValueError('validation status must be passed, failed or not_run')
        evidence_ref = _label(evidence_ref, 'validation evidence reference', 512)
        def apply(run):
            if run['status'] != 'active':
                raise ValueError('resume before recording validation')
            run['validation'] = {'status': status, 'evidence_ref': evidence_ref,
                                 'attempt': run['attempt'], 'at_utc': run['last_at_utc'],
                                 'authenticity': 'caller_reported_not_independently_verified'}
        return self._change(run_id, 'validate', {'status': status, 'evidence_ref': evidence_ref}, event_id, apply)

    def finish(self, run_id, outcome, *, event_id=None):
        if outcome not in {'succeeded', 'failed', 'cancelled'}:
            raise ValueError('finish outcome must be succeeded, failed or cancelled')
        def apply(run):
            if outcome == 'succeeded' and (run['status'] != 'active' or
                    not run['validation'] or run['validation']['status'] != 'passed'):
                raise ValueError('success requires active run and passing current-attempt validation')
            run['status'], run['wait_reason'] = outcome, None
            run['finished_at_utc'] = run['last_at_utc']
            run['last_tick_ns'] = None
        return self._change(run_id, 'finish', {'outcome': outcome}, event_id, apply)

    def interrupt(self, run_id, reason, *, event_id=None):
        """Explicitly fence a lost/stopped run. Never estimate the unobserved gap.

        Can fence a live recorder too: callers must decide that interruption is
        intended. A retry is a new run, not a fabricated continuation clock.
        """
        reason = _label(reason, 'interruption reason')
        def apply(run):
            _, stamp = self._now()
            run.update(status='interrupted', timing_complete=False, wait_reason=None,
                       last_tick_ns=None, finished_at_utc=stamp, interruption_reason=reason)
        return self._change(run_id, 'interrupt', {'reason': reason}, event_id, apply, recover=True)

    def curate_correction(self, prior_run_id, current_run_id, *, task_id, correction_reason='explicit_task_correction', event_id=None):
        """Fold an explicitly linked same-task prior run under an identical comparison profile (`V2-R20`, `F06`, `V2-A21`, `V2-A22`).

        Never merges independent tasks merely because they modified the same file, and never merges
        runs with different models, check contracts, environments, or profile fields. Preserves
        consistent attempt/validation metadata and records an auditable event in `events`.
        """
        task_id = _label(task_id, 'task_id')
        correction_reason = _label(correction_reason, 'correction_reason')
        event_id = _label(uuid.uuid4().hex if event_id is None else event_id, 'event_id')
        if prior_run_id == current_run_id:
            raise ValueError('prior_run_id and current_run_id must be distinct')
        payload = _json({'kind': 'curate_correction', 'prior_run_id': prior_run_id, 'task_id': task_id, 'reason': correction_reason})
        with self._transaction() as conn:
            prior = self._load(conn, prior_run_id)
            current = self._load(conn, current_run_id)
            existing = conn.execute('SELECT payload,result FROM events WHERE run_id=? AND event_id=?',
                                    (current_run_id, event_id)).fetchone()
            if existing:
                if existing[0] != payload:
                    raise ValueError('event_id reused with different content')
                return json.loads(existing[1])
            if prior.get('status') != 'succeeded' or current.get('status') != 'succeeded':
                raise ValueError('both runs must be succeeded before curating a correction')
            if comparison_key(prior['profile']) != comparison_key(current['profile']) or prior['profile'] != current['profile']:
                raise ValueError('cannot fold runs across different exact comparison profiles')
            if prior.get('origin') != current.get('origin'):
                raise ValueError('cannot fold runs across different origins')

            _, stamp = self._now()
            prior_attempt = int(prior.get('attempt', 1))
            curr_attempt = int(current.get('attempt', 1))
            total_attempt = prior_attempt + curr_attempt

            current['active_ns'] = int(prior.get('active_ns', 0)) + int(current.get('active_ns', 0))
            wait1, wait2 = prior.get('wait_ns') or {}, current.get('wait_ns') or {}
            for k in sorted(WAIT_REASONS):
                current.setdefault('wait_ns', {})[k] = int(wait1.get(k, 0)) + int(wait2.get(k, 0))

            shifted_curr_retries = []
            for r in (current.get('retries') or ()):
                rc = dict(r)
                rc['attempt'] = int(rc.get('attempt', 1)) + prior_attempt
                if isinstance(rc.get('validation'), dict):
                    vc = dict(rc['validation'])
                    vc['attempt'] = int(vc.get('attempt', 1)) + prior_attempt
                    rc['validation'] = vc
                shifted_curr_retries.append(rc)

            fold_entry = {
                'attempt': prior_attempt,
                'reason': f'folded_prior_run:{prior_run_id}:{correction_reason}',
                'at_utc': stamp,
                'active_ns': int(prior.get('active_ns', 0)),
                'validation': prior.get('validation'),
            }
            current['retries'] = list(prior.get('retries') or []) + [fold_entry] + shifted_curr_retries
            current['attempt'] = total_attempt
            if isinstance(current.get('validation'), dict):
                val = dict(current['validation'])
                val['attempt'] = total_attempt
                current['validation'] = val
            current['task_id'] = task_id
            current['correction_of'] = prior_run_id
            current['curated_from'] = prior_run_id
            current['revision'] = int(current.get('revision', 0)) + 1

            prior['status'] = 'interrupted'
            prior['timing_complete'] = False
            prior['superseded_by'] = current_run_id
            prior['task_id'] = task_id
            prior['interruption_reason'] = f'superseded_by_correction:{current_run_id}'
            prior['revision'] = int(prior.get('revision', 0)) + 1

            self._save(conn, prior)
            self._save(conn, current)
            result = self._view(current, ongoing=False)
            conn.execute('INSERT INTO events VALUES (?,?,?,?)', (current_run_id, event_id, payload, _json(result)))
            conn.execute('INSERT INTO events VALUES (?,?,?,?)', (prior_run_id, 'sup-' + event_id[:28], _json({'kind': 'superseded', 'by': current_run_id, 'task_id': task_id}), _json(self._view(prior, ongoing=False))))
            return result

    def invalidate_rewind(self, run_ids, *, reason='rewound_by_owner'):
        """Transactionally invalidate rewound/undone runs in `Bookkeeper` with event records (`V2-R20`, `F06`, `V2-A22`)."""
        reason = _label(reason, 'invalidation reason')
        ids = [ _label(r, 'run_id') for r in (run_ids or ()) if r ]
        if not ids:
            return 0
        count = 0
        with self._transaction() as conn:
            _, stamp = self._now()
            for rid in ids:
                row = conn.execute('SELECT record FROM runs WHERE id=?', (rid,)).fetchone()
                if not row:
                    continue
                run = json.loads(row[0])
                if run.get('status') in ('succeeded', 'active', 'waiting'):
                    run['status'] = 'cancelled'
                    run['wait_reason'] = None
                    run['last_tick_ns'] = None
                    run['finished_at_utc'] = run.get('finished_at_utc') or stamp
                    run['invalidation_reason'] = reason
                    run['revision'] = int(run.get('revision', 0)) + 1
                    self._save(conn, run)
                    view = self._view(run, ongoing=False)
                    ev_id = 'rw-' + uuid.uuid4().hex[:24]
                    conn.execute('INSERT INTO events VALUES (?,?,?,?)',
                                 (rid, ev_id, _json({'kind': 'rewind_invalidate', 'reason': reason}), _json(view)))
                    count += 1
        return count

    def _view(self, run, *, ongoing):
        value = json.loads(_json(run))
        observed_now = ongoing and value['status'] not in TERMINAL and value['session'] == self.session
        if observed_now:
            self._settle(value)
        seconds = lambda ns: ns / 1_000_000_000
        value['active_seconds'] = seconds(value.pop('active_ns'))
        value['wait_seconds'] = {k: seconds(v) for k, v in value.pop('wait_ns').items()}
        value['external_wait_seconds'] = sum(value['wait_seconds'].values())
        value['accounted_elapsed_seconds'] = value['active_seconds'] + value['external_wait_seconds']
        value['elapsed_seconds'] = (value['accounted_elapsed_seconds'] if value['timing_complete']
                                    and (value['status'] in TERMINAL or observed_now) else None)
        value['observation'] = ('current_session_snapshot' if observed_now else
                                'terminal' if value['status'] in TERMINAL else 'last_recorded_boundary')
        value['retry_count'] = len(value['retries'])
        value.pop('session')
        value.pop('last_tick_ns')
        return value

    def get(self, run_id):
        with self._transaction(write=False) as conn:
            return self._view(self._load(conn, run_id), ongoing=True)

    def events(self, run_id):
        with self._transaction(write=False) as conn:
            self._load(conn, run_id)
            return [{'event_id': row[0], **json.loads(row[1]), 'result': json.loads(row[2])}
                    for row in conn.execute('SELECT event_id,payload,result FROM events WHERE run_id=? ORDER BY rowid', (run_id,))]

    def estimate(self, metadata, *, elapsed_active_seconds=0, rough_prior_seconds=None):
        """Remaining work estimate conditional on comparable validated successes.

        Excludes waits, failures, unfinished tasks and fixtures. Percentiles are
        observed order statistics, not a confidence interval or success promise.
        """
        metadata = profile(metadata)
        if (type(elapsed_active_seconds) not in (int, float) or
                not math.isfinite(elapsed_active_seconds) or elapsed_active_seconds < 0):
            raise ValueError('elapsed active seconds must be finite and nonnegative')
        if rough_prior_seconds is not None:
            if (type(rough_prior_seconds) not in (int, float) or
                    not math.isfinite(rough_prior_seconds) or rough_prior_seconds <= 0):
                raise ValueError('rough prior seconds must be finite and positive')
        with self._transaction(write=False) as conn:
            cohort = [json.loads(row[0]) for row in conn.execute(
                'SELECT record FROM runs WHERE profile_key=?', (comparison_key(metadata),))]
        observed = [run for run in cohort if run['origin'] == 'observed']
        successes = [run for run in observed if run['status'] == 'succeeded' and run['timing_complete']
                     and run['validation'] and run['validation']['status'] == 'passed']
        sample = [run['active_ns'] / 1_000_000_000 for run in successes] if _known(metadata) else []
        remaining = [duration - elapsed_active_seconds for duration in sample
                     if elapsed_active_seconds == 0 or duration > elapsed_active_seconds]
        def distribution(values):
            ordered = sorted(values)
            if not ordered:
                return None
            return {'n': len(ordered), 'mean': statistics.fmean(ordered),
                    'p50': ordered[math.ceil(.50 * len(ordered)) - 1],
                    'p80': ordered[math.ceil(.80 * len(ordered)) - 1],
                    'p90': ordered[math.ceil(.90 * len(ordered)) - 1],
                    'minimum': ordered[0], 'maximum': ordered[-1]}
        count = len(remaining)
        status = ('insufficient_metadata' if not _known(metadata) else
                  'cold_start' if not sample else 'beyond_observed_history' if not remaining else
                  'sparse_history' if count < 5 else 'observed_history')
        result = {'profile': metadata, 'comparison_key': comparison_key(metadata), 'status': status,
                  'basis': 'exact_profile_observed_validated_successes_only',
                  'validation_authenticity': 'caller_reported_not_independently_verified',
                  'sample_size': len(sample), 'remaining_sample_size': count,
                  'excluded_fixture_runs': len(cohort) - len(observed),
                  'observed_outcomes': {state: sum(r['status'] == state for r in observed)
                                        for state in sorted(TERMINAL | {'active', 'waiting'})},
                  'total_active_seconds': distribution(sample),
                  'remaining_active_seconds': distribution(remaining),
                  'elapsed_active_seconds': elapsed_active_seconds,
                  'external_wait_forecast_seconds': None,
                  'completion_eta_utc': None,
                  'caveat': 'Conditional on validated success; waits and failure risk are not predicted. '
                            'Observed percentiles are not confidence bounds. Parallel task times are not additive.'}
        if not remaining and rough_prior_seconds is not None:
            result['rough_prior'] = {'source': 'caller_supplied_not_observed',
                                     'total_active_seconds': rough_prior_seconds,
                                     'remaining_active_seconds': max(0, rough_prior_seconds - elapsed_active_seconds),
                                     'exceeded': elapsed_active_seconds >= rough_prior_seconds}
        return result


def main(argv=None):
    """Read-only CLI; recording stays inside an explicit long-lived harness."""
    import argparse
    parser = argparse.ArgumentParser(description='Read opt-in Genome coding-task timing records')
    parser.add_argument('--database', type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--run', help='Show a run; another session cannot time its open interval')
    choice.add_argument('--profile', type=Path, help='JSON comparison profile for an estimate')
    parser.add_argument('--elapsed-active-seconds', type=float, default=0)
    parser.add_argument('--rough-prior-seconds', type=float)
    args = parser.parse_args(argv)
    if not args.database.is_file():
        parser.error('database must already exist; CLI does not create a ledger')
    with Bookkeeper(args.database, read_only=True) as ledger:
        result = (ledger.get(args.run) if args.run else ledger.estimate(
            json.loads(args.profile.read_text(encoding='utf-8')), elapsed_active_seconds=args.elapsed_active_seconds,
            rough_prior_seconds=args.rough_prior_seconds))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
