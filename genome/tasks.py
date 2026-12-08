"""Background / parallel read-only subagent TaskManager (PRD 0002 Track 1, ADR 0004, stdlib-only).

Invariants:
  - Zero background threads exist when no background tasks are launched.
  - Background subagents default strictly to `readonly` (no concurrent file writes or shell commands).
  - Worker threads NEVER mutate parent `session.history`, `session.usage`, or `session.checkpoints`.
  - Foreground collection (`collect()` / `wait()`) merges report and exposure refs idempotently.
  - Each finished task's usage is merged into the session exactly once, on the foreground thread, at the first of
    notification, collection, clearing or being dropped past the retained limit (so /new, /resume, /fork and /provider never lose it).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
import uuid

from . import library as library_module, ui as ui_module
from .tools import SPECS, Tools

MAX_CONCURRENT_DEFAULT = 4
MAX_RETAINED_DEFAULT = 32
MAX_LOG_CHARS = 65_536

TASK_STATUS_SPEC = {
    'name': 'task_status',
    'description': 'Inspect or collect results from background specialist agent tasks launched with run_agent(background=true).',
    'parameters': {
        'type': 'object',
        'properties': {
            'action': {'type': 'string', 'enum': ['list', 'inspect', 'wait', 'collect', 'cancel'], 'description': 'Action to perform.'},
            'task_id': {'type': 'string', 'description': 'Optional task ID (e.g. t-1234abcd).'},
        },
        'required': ['action'],
    },
}


@dataclass
class BackgroundTask:
    task_id: str
    agent_name: str
    prompt: str
    status: str = 'queued'  # queued | running | completed | failed | cancelled
    started_at: float = 0.0
    finished_at: float | None = None
    report: str = ''
    error: str = ''
    usage: dict = field(default_factory=lambda: {'requests': 0, 'tool_calls': 0, 'input': 0, 'output': 0, 'unreported': 0})
    exposure: dict = field(default_factory=dict)
    collected: bool = False
    notified: bool = False
    usage_merged: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _done_event: threading.Event = field(default_factory=threading.Event)
    _child_tools: object = None
    _thread: threading.Thread | None = None

    def elapsed_seconds(self) -> float:
        if not self.started_at:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)


class _SilentBufferUI:
    """Thread-safe silent UI for background subagents (never touches terminal stdout/stdin)."""

    def __init__(self, limit: int = MAX_LOG_CHARS):
        self._limit = limit
        self._chunks: list[str] = []
        self._size = 0

    def _append(self, text: str) -> None:
        if not text or self._size >= self._limit:
            return
        keep = text[: self._limit - self._size]
        self._chunks.append(keep)
        self._size += len(keep)

    def thinking(self, on): pass
    def text(self, delta): self._append(str(delta or ''))
    def reply_end(self): self._append('\n')
    def tool(self, call): self._append('[tool %s]\n' % call.get('name', ''))
    def tool_done(self, call, output): pass
    def note(self, text, kind='info'): self._append('[%s] %s\n' % (kind, text))


class TaskManager:
    """Bounded, read-only background subagent runner with foreground-only state merge."""

    def __init__(self, session, *, max_concurrent: int = MAX_CONCURRENT_DEFAULT, max_retained: int = MAX_RETAINED_DEFAULT):
        self.session = session
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_retained = max(1, int(max_retained))
        self._sem = threading.Semaphore(self.max_concurrent)
        self._lock = threading.RLock()
        self._tasks: dict[str, BackgroundTask] = {}
        self._order: list[str] = []

    def _prune_locked(self) -> None:
        while len(self._order) > self.max_retained:
            victim = next((tid for tid in self._order if self._tasks[tid].status in ('completed', 'failed', 'cancelled')), None)
            if victim is None:
                break
            self._merge_usage_locked(self._tasks[victim])
            self._order.remove(victim)
            self._tasks.pop(victim, None)

    def submit(self, agent_name: str, task_text: str) -> BackgroundTask:
        """Validate parent context & agent on foreground thread, then launch read-only worker."""
        session = self.session
        lib = session.library
        agent = lib.agent(agent_name) if lib is not None else None
        if agent is None:
            known = ', '.join(sorted(lib.agents)) if lib is not None else 'none'
            raise ValueError('No agent named %r. Known agents: %s' % (agent_name, known))
        if not isinstance(task_text, str) or not task_text.strip():
            raise ValueError('A task description is required.')

        # Snapshot valid parent history and owner constraints strictly on the foreground thread
        valid_parent_history = list(session.history)
        inherited_exp = {'inherited_exposure_refs': [], 'inherited_candidate_refs': [], 'inherited_source_refs': []}
        if session.cognition is not None:
            valid_parent_history, inherited_exp = session.cognition.inquiry_store.project_valid_history(
                valid_parent_history, scope_id=session.cognition.scope
            )
        for item in valid_parent_history:
            if item.get('role') != 'user':
                continue
            origin = item.get('origin')
            if origin not in ('owner', 'harness', 'library', 'agent', 'model') or (
                origin == 'owner' and (not isinstance(item.get('owner_text'), str) or item.get('owner_context_complete') is False)
            ):
                raise ValueError('Parent conversation has unknown or incomplete owner context; start a new conversation or work directly.')

        owner_inputs = [item['owner_text'] for item in valid_parent_history if item.get('origin') == 'owner' and isinstance(item.get('owner_text'), str)]
        parent_notes = dict(session.notes)
        parent_check = session.check
        parent_roots = list(session.tools.roots)
        extra = ['use_skill', 'read_library']
        allowed = None if agent['allowed_tools'] is None else set(agent['allowed_tools']) | set(extra)
        if session.tools.allowed is not None:
            allowed = set(session.tools.allowed) if allowed is None else allowed & session.tools.allowed
        specs = [s for s in SPECS + library_module.SPECS if s['name'] != 'run_agent' and (allowed is None or s['name'] in allowed)]

        task_id = 't-' + uuid.uuid4().hex[:8]
        bg = BackgroundTask(task_id=task_id, agent_name=agent_name, prompt=task_text.strip())
        with self._lock:
            self._tasks[task_id] = bg
            self._order.append(task_id)
            self._prune_locked()

        def _worker():
            from .loop import Session
            acquired, child = False, None
            try:
                while not bg.cancel_event.is_set():
                    if self._sem.acquire(timeout=0.05):
                        acquired = True
                        break
                if bg.cancel_event.is_set():
                    with self._lock:
                        bg.status = 'cancelled'
                        bg.finished_at = time.monotonic()
                    return
                with self._lock:
                    bg.status = 'running'
                    bg.started_at = time.monotonic()

                bridge = (
                    '\n\nYou are running as a read-only background specialist agent inside Genome. '
                    'Files your instructions place under ~/.claude/ or ~/.agents/ are in the owner\'s library: '
                    'read them with read_library. Do not attempt file writes or shell commands. '
                    'Finish with your report as plain text.'
                )
                child_tools = Tools(
                    session.tools.root,
                    lambda *a: False,
                    command_timeout=session.tools.command_timeout,
                    allowed=allowed,
                    hooks=session.hooks,
                    policy=getattr(session.tools, 'policy', None),
                    protected=getattr(session.tools, 'protected', ()),
                    cancel_event=bg.cancel_event,
                )
                child_tools.roots = list(parent_roots)
                child_tools.mode = 'readonly'  # Hard invariant: background subagents default strictly readonly
                with self._lock:
                    bg._child_tools = child_tools

                child = Session(
                    session.provider,
                    child_tools,
                    ui=_SilentBufferUI(),
                    library=lib,
                    instructions=agent['instructions'] + bridge,
                    specs=specs,
                    nested=True,
                    max_steps=30,
                    cognition=session.cognition,
                    hooks=session.hooks,
                    cancel_event=bg.cancel_event,
                )
                child.notes = dict(parent_notes)
                if owner_inputs:
                    child.notes['owner_context'] = 'Exact owner inputs supplied to the parent, in order; apply the relevant constraints to this task:\n\n' + '\n\n'.join(owner_inputs)
                if parent_check:
                    child.notes['parent_check'] = 'The parent project check is `%s`.' % parent_check
                user_item = {'role': 'user', 'text': bg.prompt, 'origin': 'owner', 'owner_text': bg.prompt}
                if inherited_exp['inherited_exposure_refs'] or inherited_exp['inherited_candidate_refs'] or inherited_exp['inherited_source_refs']:
                    user_item.update(
                        candidate_refs=inherited_exp['inherited_candidate_refs'],
                        source_refs=inherited_exp['inherited_source_refs'],
                        inherited_exposure_refs=inherited_exp['inherited_exposure_refs'],
                    )
                child.history.append(user_item)
                child._current_query = bg.prompt

                finished = child._work()
                last_ast = next((i for i in reversed(child.history) if i['role'] == 'assistant' and i.get('text')), None)
                report = last_ast['text'] if last_ast else '(the background agent returned no report)'
                if not finished and not bg.cancel_event.is_set():
                    report += '\n\n(Note: background agent reached its step limit before finishing.)'
                exposure = {
                    k: last_ast[k] for k in ('exposure_id', 'candidate_refs', 'source_refs', 'inherited_exposure_refs')
                    if last_ast and k in last_ast
                }
                with self._lock:
                    bg.report = report
                    bg.usage = {k: int(child.usage.get(k, 0)) for k in ('requests', 'tool_calls', 'input', 'output', 'unreported')}
                    bg.exposure = exposure
                    bg.status = 'cancelled' if bg.cancel_event.is_set() else 'completed'
                    bg.finished_at = time.monotonic()
            except Exception as exc:
                with self._lock:
                    bg.error = str(exc) or type(exc).__name__
                    if child is not None:
                        bg.usage = {k: int(child.usage.get(k, 0)) for k in ('requests', 'tool_calls', 'input', 'output', 'unreported')}
                    bg.status = 'cancelled' if bg.cancel_event.is_set() else 'failed'
                    bg.finished_at = time.monotonic()
            finally:
                if acquired:
                    self._sem.release()
                bg._done_event.set()

        th = threading.Thread(target=_worker, name='genome-bg-' + task_id, daemon=True)
        bg._thread = th
        th.start()
        return bg

    def list(self) -> list[BackgroundTask]:
        with self._lock:
            return [self._tasks[tid] for tid in self._order if tid in self._tasks]

    def get(self, task_id: str) -> BackgroundTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def _merge_usage_locked(self, t: BackgroundTask) -> None:
        if t.usage_merged or t.status not in ('completed', 'failed', 'cancelled'):
            return
        t.usage_merged = True
        for key in ('requests', 'tool_calls', 'input', 'output', 'unreported'):
            self.session.usage[key] += int(t.usage.get(key, 0))

    def drain_notifications(self) -> list[BackgroundTask]:
        """Return newly finished tasks that haven't been announced between REPL prompts yet; their usage joins the session now."""
        out = []
        with self._lock:
            for tid in self._order:
                t = self._tasks.get(tid)
                if t and t.status in ('completed', 'failed', 'cancelled') and not t.notified:
                    t.notified = True
                    self._merge_usage_locked(t)
                    out.append(t)
        return out

    def wait(self, task_id: str | None = None, *, timeout: float | None = None) -> list[BackgroundTask]:
        targets = [self.get(task_id)] if task_id else self.list()
        targets = [t for t in targets if t is not None]
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        for t in targets:
            while not t._done_event.is_set():
                remaining = 0.05 if deadline is None else min(0.05, max(0.0, deadline - time.monotonic()))
                t._done_event.wait(timeout=remaining)
                if deadline is not None and time.monotonic() >= deadline:
                    break
        return targets

    def collect(self, task_id: str | None = None, *, append_history: bool = True) -> list[BackgroundTask]:
        """Foreground-thread idempotent merge of finished task report(s), usage, and exposure refs into parent Session.

        When called from inside a model `task_status` tool call (`append_history=False`), rolls up usage and
        marks the task collected without inserting a `user` message between `assistant(tool_use)` and `tool(tool_result)`.
        """
        targets = [self.get(task_id)] if task_id else [t for t in self.list() if t.status in ('completed', 'failed')]
        collected = []
        for t in targets:
            if t is None or t.status not in ('completed', 'failed'):
                continue
            with self._lock:
                if t.collected:
                    collected.append(t)
                    continue
                t.collected = True
                t.notified = True
                report_text = t.report if t.status == 'completed' else ('Background agent failed: %s' % t.error)
                self._merge_usage_locked(t)
                exposure_copy = dict(t.exposure)
            if append_history:
                item = {
                    'role': 'user',
                    'origin': 'agent',
                    'text': 'Background agent %s (%s) completed on: %s\n\nIts report:\n%s' % (t.agent_name, t.task_id, t.prompt, report_text),
                }
                if exposure_copy:
                    item.update(exposure_copy)
                self.session.history.append(item)
            collected.append(t)
        return collected

    def cancel(self, task_id: str | None = None) -> int:
        targets = [self.get(task_id)] if task_id else self.list()
        count = 0
        for t in targets:
            if t is None:
                continue
            with self._lock:
                if t.status in ('completed', 'failed', 'cancelled'):
                    continue
                t.cancel_event.set()
                child_tools = t._child_tools
            if child_tools is not None and hasattr(child_tools, 'stop'):
                try:
                    child_tools.stop('task_cancelled')
                except Exception:
                    pass
            count += 1
        return count

    def clear(self) -> int:
        with self._lock:
            finished = [tid for tid in self._order if self._tasks[tid].status in ('completed', 'failed', 'cancelled')]
            for tid in finished:
                self._merge_usage_locked(self._tasks[tid])
                self._order.remove(tid)
                self._tasks.pop(tid, None)
            return len(finished)

    def close(self, timeout: float = 3.0) -> None:
        self.cancel(None)
        deadline = time.monotonic() + max(0.1, float(timeout))
        for t in self.list():
            if t._thread is not None and t._thread.is_alive():
                rem = max(0.0, deadline - time.monotonic())
                t._thread.join(timeout=rem)
