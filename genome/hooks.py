"""Lifecycle hook engine: pre_tool, post_tool, pre_turn, post_turn, stop (stdlib-only, fail-closed config).

Hooks can observe or FURTHER restrict actions (exit 2 or stdout JSON {"allow": false}),
and can NEVER weaken or bypass Genome's readonly or ask approval gates.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import time

HOOK_EVENTS = ('pre_tool', 'post_tool', 'pre_turn', 'post_turn', 'stop')
BLOCKABLE_EVENTS = frozenset(('pre_tool', 'pre_turn'))
DEFAULT_TIMEOUT = 10.0
MAX_TIMEOUT = 60.0
PAYLOAD_LIMIT = 65_536
OUTPUT_LIMIT = 20_480


class HookConfigError(Exception):
    """Raised when `.genome/hooks.json` is malformed."""


@dataclass(frozen=True)
class HookSpec:
    id: str
    event: str
    command: tuple[str, ...] | str
    matcher: str | None = None
    timeout: float = DEFAULT_TIMEOUT
    enabled: bool = True


@dataclass(frozen=True)
class HookResult:
    hook_id: str
    event: str
    exit_code: int | None
    allowed: bool
    reason: str = ''
    stdout: str = ''
    stderr: str = ''
    timed_out: bool = False
    error: str = ''
    duration_ms: int = 0


@dataclass(frozen=True)
class HookOutcome:
    allowed: bool
    messages: tuple[str, ...] = ()
    results: tuple[HookResult, ...] = ()
    blocked_by: str | None = None
    reason: str = ''


def _bound_payload(payload):
    raw = json.dumps(payload if payload is not None else {}, ensure_ascii=False, default=str).encode('utf-8')
    if len(raw) <= PAYLOAD_LIMIT:
        return raw
    trimmed = {'_truncated': True, 'original_bytes': len(raw)}
    if isinstance(payload, dict):
        for key, value in payload.items():
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
            candidate = dict(trimmed)
            candidate[str(key)] = text[:2048]
            encoded = json.dumps(candidate, ensure_ascii=False).encode('utf-8')
            if len(encoded) <= PAYLOAD_LIMIT:
                trimmed = candidate
            else:
                break
    out = json.dumps(trimmed, ensure_ascii=False).encode('utf-8')
    if len(out) <= PAYLOAD_LIMIT:
        return out
    return json.dumps({'_truncated': True, 'original_bytes': len(raw)}, ensure_ascii=False).encode('utf-8')


def _bound_text(raw):
    text = raw.decode('utf-8', 'replace') if isinstance(raw, (bytes, bytearray)) else str(raw or '')
    if len(text) <= OUTPUT_LIMIT:
        return text
    return text[:OUTPUT_LIMIT] + '\n... (cut off)'


def parse_hooks_config(data, source='<memory>'):
    """Strictly validate a hooks config dict. Fails closed (raises HookConfigError) on any error."""
    if not isinstance(data, dict):
        raise HookConfigError('%s: root must be a JSON object' % source)
    raw_hooks = data.get('hooks')
    if not isinstance(raw_hooks, dict):
        raise HookConfigError('%s: "hooks" must be a JSON object' % source)
    specs = {event: [] for event in HOOK_EVENTS}
    seen_ids = set()
    for event, entries in raw_hooks.items():
        if event not in HOOK_EVENTS:
            raise HookConfigError('%s: unknown hook event %r' % (source, event))
        if not isinstance(entries, list):
            raise HookConfigError('%s: event %r must be a list of hooks' % (source, event))
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise HookConfigError('%s: %s[%d] must be an object' % (source, event, idx))
            hook_id = entry.get('id')
            if hook_id is None:
                hook_id = '%s-%d' % (event, idx + 1)
            if not isinstance(hook_id, str) or not hook_id.strip():
                raise HookConfigError('%s: %s[%d] "id" must be a non-empty string' % (source, event, idx))
            if hook_id in seen_ids:
                raise HookConfigError('%s: duplicate hook id %r' % (source, hook_id))
            seen_ids.add(hook_id)
            command = entry.get('command')
            if isinstance(command, list) and command and all(isinstance(p, str) and p.strip() for p in command):
                normalized_cmd = tuple(command)
            else:
                raise HookConfigError('%s: hook %r "command" must be a non-empty argv list of strings (shell strings are forbidden)' % (source, hook_id))
            matcher = entry.get('matcher')
            if matcher is not None:
                if not isinstance(matcher, str):
                    raise HookConfigError('%s: hook %r "matcher" must be a string' % (source, hook_id))
                if matcher:
                    try:
                        re.compile(matcher)
                    except re.error as exc:
                        raise HookConfigError('%s: hook %r invalid matcher regex: %s' % (source, hook_id, exc)) from None
                else:
                    matcher = None
            timeout = entry.get('timeout', DEFAULT_TIMEOUT)
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
                raise HookConfigError('%s: hook %r "timeout" must be a positive number' % (source, hook_id))
            timeout = min(float(timeout), MAX_TIMEOUT)
            enabled = entry.get('enabled', True)
            if type(enabled) is not bool:
                raise HookConfigError('%s: hook %r "enabled" must be a boolean' % (source, hook_id))
            specs[event].append(HookSpec(
                id=hook_id,
                event=event,
                command=normalized_cmd,
                matcher=matcher,
                timeout=timeout,
                enabled=enabled,
            ))
    return specs


class HookRegistry:
    """Loads `.genome/hooks.json` for a project and runs matching lifecycle hooks."""

    def __init__(self, project_root, *, enabled=True):
        self.project_root = Path(project_root).resolve()
        self.config_path = self.project_root / '.genome' / 'hooks.json'
        self.enabled = bool(enabled)
        self.config_errors = []
        self._hooks = {event: [] for event in HOOK_EVENTS}
        self._plugin_hooks = {event: [] for event in HOOK_EVENTS}
        self._disabled_ids = set()
        self._enabled_overrides = set()
        self.load()

    def set_plugin_hooks(self, specs):
        """Register plugin-contributed hooks (always disabled by default; revokes prior enable overrides if removed or changed)."""
        old_sigs = {
            s.id: (s.event, tuple(s.command), s.matcher, s.timeout)
            for ev in HOOK_EVENTS
            for s in self._plugin_hooks.get(ev, ())
        }
        new_map = {event: [] for event in HOOK_EVENTS}
        new_sigs = {}
        for spec in specs or ():
            if spec.event in HOOK_EVENTS:
                normalized = HookSpec(
                    id=spec.id,
                    event=spec.event,
                    command=tuple(spec.command),
                    matcher=spec.matcher,
                    timeout=spec.timeout,
                    enabled=False,
                )
                new_map[spec.event].append(normalized)
                new_sigs[normalized.id] = (normalized.event, normalized.command, normalized.matcher, normalized.timeout)
        # Fail-closed: any removed or modified plugin hook loses any prior session enable override
        for hook_id, old_sig in old_sigs.items():
            if hook_id not in new_sigs or new_sigs[hook_id] != old_sig:
                self._enabled_overrides.discard(hook_id)
        for hook_id in new_sigs:
            if hook_id not in old_sigs:
                self._enabled_overrides.discard(hook_id)
        self._plugin_hooks = new_map

    def _all_event_hooks(self, event):
        return list(self._hooks.get(event, ())) + list(self._plugin_hooks.get(event, ()))

    def load(self):
        self._hooks = {event: [] for event in HOOK_EVENTS}
        self.config_errors = []
        if not self.config_path.is_file():
            return True
        try:
            raw = json.loads(self.config_path.read_text(encoding='utf-8'))
            self._hooks = parse_hooks_config(raw, source=str(self.config_path))
            return True
        except (OSError, UnicodeError, ValueError, HookConfigError) as exc:
            self.config_errors.append(str(exc))
            self._hooks = {event: [] for event in HOOK_EVENTS}
            return False

    def _is_hook_enabled(self, spec):
        if spec.id in self._disabled_ids:
            return False
        if spec.id in self._enabled_overrides:
            return True
        return spec.enabled

    def list_hooks(self, event=None):
        events = (event,) if event is not None else HOOK_EVENTS
        out = []
        for ev in events:
            for spec in self._all_event_hooks(ev):
                out.append(HookSpec(
                    id=spec.id,
                    event=spec.event,
                    command=spec.command,
                    matcher=spec.matcher,
                    timeout=spec.timeout,
                    enabled=self._is_hook_enabled(spec),
                ))
        return out

    def enable(self, hook_id):
        if not any(s.id == hook_id for ev in HOOK_EVENTS for s in self._all_event_hooks(ev)):
            return False
        self._disabled_ids.discard(hook_id)
        self._enabled_overrides.add(hook_id)
        return True

    def disable(self, hook_id):
        if not any(s.id == hook_id for ev in HOOK_EVENTS for s in self._all_event_hooks(ev)):
            return False
        self._enabled_overrides.discard(hook_id)
        self._disabled_ids.add(hook_id)
        return True

    def pause(self):
        self.enabled = False

    def resume(self):
        self.enabled = True

    @staticmethod
    def _matches(spec, payload):
        if not spec.matcher:
            return True
        target = ''
        if isinstance(payload, dict):
            raw = payload.get('tool') or payload.get('name') or ''
            target = str(raw) if raw is not None else ''
        if not target:
            return False
        return target == spec.matcher or bool(re.search(spec.matcher, target))

    def _execute(self, spec, payload_bytes):
        started = time.monotonic()
        cmd = list(spec.command)
        try:
            done = subprocess.run(
                cmd,
                shell=False,
                cwd=self.project_root,
                input=payload_bytes,
                capture_output=True,
                timeout=spec.timeout,
            )
        except subprocess.TimeoutExpired:
            elapsed = int((time.monotonic() - started) * 1000)
            return HookResult(
                hook_id=spec.id,
                event=spec.event,
                exit_code=None,
                allowed=True,
                reason='hook %r timed out after %.1fs' % (spec.id, spec.timeout),
                timed_out=True,
                error='timeout',
                duration_ms=elapsed,
            )
        except OSError as exc:
            elapsed = int((time.monotonic() - started) * 1000)
            return HookResult(
                hook_id=spec.id,
                event=spec.event,
                exit_code=None,
                allowed=True,
                reason='hook %r failed to run: %s' % (spec.id, exc),
                error=str(exc),
                duration_ms=elapsed,
            )

        elapsed = int((time.monotonic() - started) * 1000)
        stdout = _bound_text(done.stdout).strip()
        stderr = _bound_text(done.stderr).strip()
        can_block = spec.event in BLOCKABLE_EVENTS

        if done.returncode == 0:
            allowed, reason = True, ''
            if stdout:
                try:
                    parsed = json.loads(stdout)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    if parsed.get('allow') is False and can_block:
                        allowed = False
                        reason = str(parsed.get('reason') or parsed.get('message') or ('Blocked by hook %s' % spec.id))
                    elif parsed.get('message') or parsed.get('reason'):
                        reason = str(parsed.get('message') or parsed.get('reason'))
                else:
                    reason = stdout
            return HookResult(
                hook_id=spec.id,
                event=spec.event,
                exit_code=0,
                allowed=allowed,
                reason=reason,
                stdout=stdout,
                stderr=stderr,
                duration_ms=elapsed,
            )

        if done.returncode == 2:
            reason = ''
            if stdout:
                try:
                    parsed = json.loads(stdout)
                    if isinstance(parsed, dict):
                        reason = str(parsed.get('reason') or parsed.get('message') or '')
                except ValueError:
                    pass
            reason = reason or stderr or stdout or ('Blocked by hook %s' % spec.id)
            return HookResult(
                hook_id=spec.id,
                event=spec.event,
                exit_code=2,
                allowed=not can_block,
                reason=reason,
                stdout=stdout,
                stderr=stderr,
                duration_ms=elapsed,
            )

        detail = stderr or stdout or ('exit code %d' % done.returncode)
        return HookResult(
            hook_id=spec.id,
            event=spec.event,
            exit_code=done.returncode,
            allowed=True,
            reason='hook %r exited %d: %s' % (spec.id, done.returncode, detail[:200]),
            stdout=stdout,
            stderr=stderr,
            error='exit_%d' % done.returncode,
            duration_ms=elapsed,
        )

    def run(self, event, payload=None):
        if event not in HOOK_EVENTS or not self.enabled:
            return HookOutcome(allowed=True)
        candidates = [s for s in self._all_event_hooks(event) if self._is_hook_enabled(s) and self._matches(s, payload)]
        if not candidates:
            return HookOutcome(allowed=True)
        envelope = dict(payload) if isinstance(payload, dict) else {'payload': payload}
        envelope.setdefault('event', event)
        payload_bytes = _bound_payload(envelope)
        results, messages = [], []
        for spec in candidates:
            result = self._execute(spec, payload_bytes)
            results.append(result)
            if result.reason:
                messages.append(result.reason)
            if not result.allowed:
                return HookOutcome(
                    allowed=False,
                    messages=tuple(messages),
                    results=tuple(results),
                    blocked_by=spec.id,
                    reason=result.reason,
                )
        return HookOutcome(allowed=True, messages=tuple(messages), results=tuple(results))

    def status(self):
        return {
            'enabled': self.enabled,
            'config_path': str(self.config_path),
            'config_errors': list(self.config_errors),
            'hooks': [
                {'id': h.id, 'event': h.event, 'matcher': h.matcher, 'timeout': h.timeout, 'enabled': h.enabled}
                for h in self.list_hooks()
            ],
        }

    def format_status(self):
        lines = ['Hooks: %s' % ('active' if self.enabled else 'paused')]
        if self.config_errors:
            lines.append('Config errors (rejected fail-closed):')
            for err in self.config_errors:
                lines.append('  - %s' % err)
        listed = self.list_hooks()
        if not listed:
            lines.append('  (no hooks configured in .genome/hooks.json)')
            return '\n'.join(lines)
        for h in listed:
            state = 'on' if h.enabled else 'off'
            match = ' matcher=%r' % h.matcher if h.matcher else ''
            lines.append('  [%s] %s (%s%s, timeout=%.0fs)' % (state, h.id, h.event, match, h.timeout))
        return '\n'.join(lines)
