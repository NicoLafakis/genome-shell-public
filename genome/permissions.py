"""Asymmetric permission rule engine (ADR 0002, stdlib-only).

Invariants:
  - Every new, resumed, or forked session starts in `ask` mode with ZERO allow rules.
  - `allow` rules are strictly in-memory and session-scoped; persisted `allow` keys in
    `permissions.json` are rejected fail-closed and recorded in `config_errors`.
  - `deny` rules may be session-, project- (.genome/permissions.json), or user-scoped
    (~/.genome/permissions.json) and ALWAYS take precedence over `edits`, `auto`, and `allow`.
"""
from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
import sys
import uuid

_PATH_TOOLS = frozenset(('read_file', 'write_file', 'edit_file', 'list_files', 'search_text'))
_CI_TOOLS = frozenset(('web_fetch',))


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    raw = json.dumps(data, indent=2, sort_keys=True).encode('utf-8')
    try:
        with tmp.open('wb') as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def normalize_rule(rule: str) -> str:
    cleaned = str(rule or '').strip()
    if not cleaned:
        raise ValueError('Rule must be non-empty (e.g. "run_command:pytest*" or "write_file:.env*")')
    if '\n' in cleaned or '\r' in cleaned or '\x00' in cleaned:
        raise ValueError('Rule contains forbidden control characters')
    return cleaned


def _rule_matches(rule: str, tool_name: str, target: str) -> bool:
    """Match `tool` or `tool:glob` against `(tool_name, target)`. Strips whitespace and normalizes case on Windows path tools."""
    tool_pat, sep, target_pat = rule.partition(':')
    if not fnmatch.fnmatchcase(tool_name, tool_pat.strip()):
        return False
    if not sep:
        return True
    norm_target = str(target or '').strip().replace('\\', '/')
    pat = target_pat.strip().replace('\\', '/')
    if (sys.platform == 'win32' and tool_name in _PATH_TOOLS) or tool_name in _CI_TOOLS:
        norm_target = norm_target.lower()
        pat = pat.lower()
    if fnmatch.fnmatchcase(norm_target, pat):
        return True
    # Also match basename for file-path tools only (e.g., `.env*` matches `sub/.env.local`, never arbitrary URL paths)
    if tool_name in _PATH_TOOLS and '/' in norm_target and '/' not in pat and fnmatch.fnmatchcase(norm_target.rsplit('/', 1)[-1], pat):
        return True
    return False


class PermissionPolicy:
    """Fail-closed asymmetric rule evaluator: persistent deny + session-only allow."""

    def __init__(self, project_root, *, user_dir=None):
        self.project_root = Path(project_root).resolve()
        self.user_dir = Path(user_dir).resolve() if user_dir is not None else None
        self.session_allows: list[str] = []
        self.session_denies: list[str] = []
        self.project_denies: list[str] = []
        self.user_denies: list[str] = []
        self.config_errors: list[str] = []
        self.reload()

    def _path(self, scope: str) -> Path:
        if scope == 'project':
            return self.project_root / '.genome' / 'permissions.json'
        if scope == 'user' and self.user_dir is not None:
            return self.user_dir / 'permissions.json'
        raise ValueError('Scope %r is unavailable' % scope)

    def _load_file(self, path: Path) -> list[str]:
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, UnicodeError, ValueError) as exc:
            self.config_errors.append('%s: %s' % (path, exc))
            return []
        if not isinstance(data, dict):
            self.config_errors.append('%s: root must be a JSON object' % path)
            return []
        if 'allow' in data:
            self.config_errors.append('%s: persisted "allow" rules are forbidden by Genome fail-closed policy and were ignored' % path)
        raw_deny = data.get('deny', [])
        if not isinstance(raw_deny, list) or not all(isinstance(r, str) for r in raw_deny):
            self.config_errors.append('%s: "deny" must be a list of rule strings' % path)
            return []
        out = []
        for item in raw_deny:
            try:
                out.append(normalize_rule(item))
            except ValueError as exc:
                self.config_errors.append('%s: invalid deny rule %r (%s)' % (path, item, exc))
        return out

    def reload(self) -> None:
        self.config_errors = []
        self.user_denies = self._load_file(self.user_dir / 'permissions.json') if self.user_dir else []
        self.project_denies = self._load_file(self.project_root / '.genome' / 'permissions.json')

    def all_denies(self) -> list[str]:
        seen, out = set(), []
        for rule in self.user_denies + self.project_denies + self.session_denies:
            if rule not in seen:
                seen.add(rule)
                out.append(rule)
        return out

    def add_session_allow(self, rule: str) -> str:
        norm = normalize_rule(rule)
        if norm not in self.session_allows:
            self.session_allows.append(norm)
        return norm

    def add_deny(self, rule: str, *, scope: str = 'session') -> str:
        norm = normalize_rule(rule)
        if scope == 'session':
            if norm not in self.session_denies:
                self.session_denies.append(norm)
            return norm
        if scope not in ('project', 'user'):
            raise ValueError('Scope must be session, project, or user')
        path = self._path(scope)
        current = list(self.project_denies if scope == 'project' else self.user_denies)
        if norm not in current:
            current.append(norm)
        _atomic_write_json(path, {'schema_version': 1, 'deny': current})
        self.reload()
        return norm

    def clear_session_allows(self) -> None:
        self.session_allows.clear()

    def clear_denies(self, *, scope: str = 'session') -> None:
        if scope == 'session':
            self.session_denies.clear()
            return
        if scope in ('project', 'user'):
            path = self._path(scope)
            if path.is_file():
                _atomic_write_json(path, {'schema_version': 1, 'deny': []})
            self.reload()

    def check_deny(self, tool_name: str, target: str) -> str | None:
        """Return denial reason if any active deny rule matches `(tool_name, target)`, else None."""
        for rule in self.all_denies():
            if _rule_matches(rule, tool_name, target):
                return 'denied by rule %r' % rule
        return None

    def evaluate(self, tool_name: str, target: str, *, mode: str = 'ask', kind: str = 'command') -> tuple[str, str]:
        """Return `(decision, reason)` where decision is `'deny' | 'allow' | 'ask'`."""
        denied = self.check_deny(tool_name, target)
        if denied is not None:
            return 'deny', denied
        if mode == 'readonly':
            return 'deny', 'this session is read-only right now; describe the change instead of making it'
        if mode == 'auto' or (mode == 'edits' and kind == 'write'):
            return 'allow', 'permission mode %s' % mode
        for rule in self.session_allows:
            if _rule_matches(rule, tool_name, target):
                return 'allow', 'allowed by session rule %r' % rule
        return 'ask', 'requires owner approval'
