"""In-session recurring cron & one-shot task scheduler (stdlib-only, foreground-safe).

Zero background threads when no active tasks exist; fired tasks queue safely for
foreground pickup via `drain_ready()` so they never collide with active terminal turns.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import threading
import time


def _parse_cron_field(field, low, high, *, allow_seven_as_zero=False):
    values = set()
    parts = field.split(',')
    if not parts or any(not p for p in parts):
        raise ValueError('empty cron list item in %r' % field)
    for part in parts:
        step = 1
        if '/' in part:
            pieces = part.split('/')
            if len(pieces) != 2 or not pieces[1].isdigit():
                raise ValueError('invalid cron step in %r' % part)
            step = int(pieces[1])
            if step <= 0:
                raise ValueError('cron step must be >= 1 in %r' % part)
            base = pieces[0]
        else:
            base = part
        if base == '*':
            start, end = low, high
        elif '-' in base:
            bounds = base.split('-')
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ValueError('invalid cron range in %r' % part)
            start, end = int(bounds[0]), int(bounds[1])
            max_allowed = 7 if allow_seven_as_zero else high
            if start < low or end > max_allowed or start > end:
                raise ValueError('cron range out of bounds in %r' % part)
        else:
            if not base.isdigit():
                raise ValueError('invalid cron value %r' % part)
            start = end = int(base)
            max_allowed = 7 if allow_seven_as_zero else high
            if start < low or start > max_allowed:
                raise ValueError('cron value out of bounds in %r' % part)
        for v in range(start, end + 1, step):
            values.add(0 if (allow_seven_as_zero and v == 7) else v)
    return frozenset(values)


@dataclass(frozen=True)
class CronSchedule:
    expr: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_wildcard: bool
    dow_wildcard: bool

    def matches(self, dt):
        if dt.minute not in self.minutes or dt.hour not in self.hours or dt.month not in self.months:
            return False
        dom_ok = dt.day in self.days_of_month
        cron_dow = (dt.weekday() + 1) % 7   # Sunday=0, Monday=1 .. Saturday=6
        dow_ok = cron_dow in self.days_of_week
        if not self.dom_wildcard and not self.dow_wildcard:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def next_after(self, timestamp, *, tz=timezone.utc):
        """Return next epoch timestamp strictly after `timestamp` matching this schedule."""
        base = datetime.fromtimestamp(float(timestamp), tz=tz)
        candidate = base.replace(second=0, microsecond=0) + timedelta(minutes=1)
        limit = candidate + timedelta(days=366 * 4 + 2)
        while candidate <= limit:
            if candidate.month not in self.months:
                year = candidate.year + (1 if candidate.month == 12 else 0)
                month = 1 if candidate.month == 12 else candidate.month + 1
                candidate = candidate.replace(year=year, month=month, day=1, hour=0, minute=0)
                continue
            dom_ok = candidate.day in self.days_of_month
            dow_ok = ((candidate.weekday() + 1) % 7) in self.days_of_week
            day_ok = (dom_ok or dow_ok) if (not self.dom_wildcard and not self.dow_wildcard) else (dom_ok and dow_ok)
            if not day_ok:
                candidate = (candidate + timedelta(days=1)).replace(hour=0, minute=0)
                continue
            if candidate.hour not in self.hours:
                candidate = (candidate + timedelta(hours=1)).replace(minute=0)
                continue
            if candidate.minute not in self.minutes:
                candidate += timedelta(minutes=1)
                continue
            return candidate.timestamp()
        raise ValueError('cron expression %r has no matching timestamp within 4 years' % self.expr)


def parse_cron(expr):
    """Parse a standard 5-field cron expression: `minute hour dom month dow`."""
    if not isinstance(expr, str):
        raise ValueError('cron expression must be a string')
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError('cron expression must have exactly 5 fields (minute hour dom month dow)')
    minutes = _parse_cron_field(fields[0], 0, 59)
    hours = _parse_cron_field(fields[1], 0, 23)
    dom = _parse_cron_field(fields[2], 1, 31)
    months = _parse_cron_field(fields[3], 1, 12)
    dow = _parse_cron_field(fields[4], 0, 6, allow_seven_as_zero=True)
    return CronSchedule(
        expr=' '.join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=dom,
        months=months,
        days_of_week=dow,
        dom_wildcard=fields[2] == '*',
        dow_wildcard=fields[4] == '*',
    )


@dataclass
class ScheduledTask:
    id: str
    prompt: str
    kind: str                        # 'once' | 'cron'
    created_at: float
    next_run_at: float | None
    cron_expr: str | None = None
    delay_seconds: float | None = None
    max_runs: int | None = None
    runs: int = 0
    paused: bool = False
    cancelled: bool = False
    last_run_at: float | None = None
    label: str = ''

    @property
    def active(self):
        if self.cancelled or self.paused or self.next_run_at is None:
            return False
        if self.max_runs is not None and self.runs >= self.max_runs:
            return False
        return True

    @property
    def completed(self):
        if self.cancelled:
            return True
        if self.max_runs is not None and self.runs >= self.max_runs:
            return True
        return self.next_run_at is None


@dataclass(frozen=True)
class FiredTask:
    task_id: str
    prompt: str
    fired_at: float
    run_number: int
    kind: str
    label: str = ''


class TaskScheduler:
    """In-session scheduler supporting one-shot timers and 5-field cron schedules."""

    def __init__(self, *, clock=None, on_fire=None, start_thread=True, tz=timezone.utc):
        self._clock = clock or time.time
        self._on_fire = on_fire
        self._start_thread = bool(start_thread)
        self._tz = tz
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._tasks = {}             # id -> ScheduledTask
        self._crons = {}             # id -> CronSchedule
        self._ready = []             # list[FiredTask]
        self._seq = 0
        self._closed = False
        self._thread = None

    def _has_active_locked(self):
        return any(task.active for task in self._tasks.values())

    def _ensure_thread_locked(self):
        if not self._start_thread or self._closed or not self._has_active_locked():
            return
        if self._thread is not None and self._thread.is_alive():
            self._cond.notify_all()
            return
        self._thread = threading.Thread(target=self._run_loop, name='genome-scheduler', daemon=True)
        self._thread.start()

    def _run_loop(self):
        while True:
            callbacks = []
            with self._cond:
                if self._closed or not self._has_active_locked():
                    self._thread = None
                    return
                now = float(self._clock())
                callbacks = self._collect_due_locked(now)
                if not self._has_active_locked():
                    self._thread = None
                    should_exit = True
                else:
                    next_due = min(t.next_run_at for t in self._tasks.values() if t.active and t.next_run_at is not None)
                    wait = max(0.0, min(next_due - float(self._clock()), 0.25))
                    should_exit = False
                    if wait > 0:
                        self._cond.wait(timeout=wait)
            self._deliver_callbacks(callbacks)
            if should_exit:
                return

    def _deliver_callbacks(self, fired):
        if not self._on_fire or not fired:
            return
        for item in fired:
            try:
                self._on_fire(item)
            except Exception:
                pass

    def _collect_due_locked(self, now):
        fired = []
        for task in list(self._tasks.values()):
            if not task.active or task.next_run_at is None:
                continue
            if now >= task.next_run_at:
                task.runs += 1
                task.last_run_at = now
                event = FiredTask(
                    task_id=task.id,
                    prompt=task.prompt,
                    fired_at=now,
                    run_number=task.runs,
                    kind=task.kind,
                    label=task.label,
                )
                self._ready.append(event)
                fired.append(event)
                if task.kind == 'once' or (task.max_runs is not None and task.runs >= task.max_runs):
                    task.next_run_at = None
                else:
                    schedule = self._crons[task.id]
                    task.next_run_at = schedule.next_after(now, tz=self._tz)
        return fired

    def add_once(self, prompt, delay_seconds, *, label=''):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt must be a non-empty string')
        if isinstance(delay_seconds, bool) or not isinstance(delay_seconds, (int, float)) or delay_seconds < 0:
            raise ValueError('delay_seconds must be a non-negative number')
        with self._cond:
            if self._closed:
                raise RuntimeError('scheduler is closed')
            self._seq += 1
            now = float(self._clock())
            task = ScheduledTask(
                id='task-%d' % self._seq,
                prompt=prompt.strip(),
                kind='once',
                created_at=now,
                next_run_at=now + float(delay_seconds),
                delay_seconds=float(delay_seconds),
                max_runs=1,
                label=str(label or ''),
            )
            self._tasks[task.id] = task
            self._ensure_thread_locked()
            self._cond.notify_all()
            return task

    def add_cron(self, prompt, cron_expr, *, max_runs=None, label=''):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt must be a non-empty string')
        if max_runs is not None and (isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs <= 0):
            raise ValueError('max_runs must be a positive integer or None')
        schedule = parse_cron(cron_expr)
        with self._cond:
            if self._closed:
                raise RuntimeError('scheduler is closed')
            self._seq += 1
            now = float(self._clock())
            task = ScheduledTask(
                id='task-%d' % self._seq,
                prompt=prompt.strip(),
                kind='cron',
                created_at=now,
                next_run_at=schedule.next_after(now, tz=self._tz),
                cron_expr=schedule.expr,
                max_runs=max_runs,
                label=str(label or ''),
            )
            self._tasks[task.id] = task
            self._crons[task.id] = schedule
            self._ensure_thread_locked()
            self._cond.notify_all()
            return task

    def get_task(self, task_id):
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self, *, include_completed=False):
        with self._lock:
            tasks = list(self._tasks.values())
            if not include_completed:
                tasks = [t for t in tasks if not t.completed]
            return tasks

    def pause(self, task_id):
        with self._cond:
            task = self._tasks.get(task_id)
            if task is None or task.completed:
                return False
            task.paused = True
            self._cond.notify_all()
            return True

    def resume(self, task_id):
        with self._cond:
            task = self._tasks.get(task_id)
            if task is None or task.completed or not task.paused:
                return False
            task.paused = False
            now = float(self._clock())
            if task.kind == 'cron' and (task.next_run_at is None or task.next_run_at <= now):
                task.next_run_at = self._crons[task.id].next_after(now, tz=self._tz)
            self._ensure_thread_locked()
            self._cond.notify_all()
            return True

    def cancel(self, task_id):
        with self._cond:
            task = self._tasks.get(task_id)
            if task is None or task.cancelled:
                return False
            task.cancelled = True
            task.next_run_at = None
            self._cond.notify_all()
            return True

    def tick(self):
        with self._cond:
            if self._closed:
                return []
            fired = self._collect_due_locked(float(self._clock()))
            if not self._has_active_locked():
                self._cond.notify_all()
        self._deliver_callbacks(fired)
        return fired

    def pending_count(self):
        with self._lock:
            return len(self._ready)

    def drain_ready(self):
        self.tick()
        with self._lock:
            out = list(self._ready)
            self._ready.clear()
            return out

    def has_active_thread(self):
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lock:
            if self._thread is thread:
                self._thread = None

    def format_status(self):
        tasks = self.list_tasks(include_completed=False)
        pending = self.pending_count()
        if not tasks and not pending:
            return 'No scheduled tasks.'
        lines = []
        for task in tasks:
            state = 'paused' if task.paused else 'active'
            spec = task.cron_expr if task.kind == 'cron' else ('once (%.0fs)' % (task.delay_seconds or 0))
            runs = '%d/%d' % (task.runs, task.max_runs) if task.max_runs is not None else str(task.runs)
            lines.append('  %s [%s] %s runs=%s — %s' % (task.id, state, spec, runs, task.prompt[:80]))
        if pending:
            lines.append('  (%d fired task(s) queued for next turn)' % pending)
        return '\n'.join(lines)
