"""Stdlib-only REPL Tab completer for `/commands`, `/skills`, `/agents`, and `@files` (ADR 0003).

Gracefully degrades to a no-op on platforms/terminals where `readline` is absent.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import commands as commands_module, tools as tools_module

CORE_COMMANDS = (
    '/help', '/model', '/provider', '/check', '/test', '/goal', '/usage', '/timing',
    '/skills', '/skill', '/agents', '/agent', '/plugins', '/clear', '/logout', '/quit', '/exit',
)


class ReplCompleter:
    """Produces sorted completion candidates for slash commands, skills, custom commands, and `@file` paths."""

    def __init__(self, project_root, *, library=None, custom_commands_fn=None, file_limit: int = 2000):
        self.project_root = Path(project_root).resolve()
        self.library = library
        self._custom_commands_fn = custom_commands_fn
        self._file_limit = int(file_limit)
        self._matches: list[str] = []

    def _slash_candidates(self) -> list[str]:
        items = set(CORE_COMMANDS)
        items.update(commands_module.COMMANDS.keys())
        items.update(commands_module.POINTERS.keys())
        if self._custom_commands_fn is not None:
            try:
                for name in self._custom_commands_fn():
                    items.add('/' + name)
            except Exception:
                pass
        if self.library is not None:
            for name in getattr(self.library, 'skills', ()):
                items.add('/' + name)
            for qname, entry in getattr(self.library, 'qualified_skills', {}).items():
                if entry.get('enabled', True):
                    items.add('/' + qname)
        return sorted(items)

    def _file_candidates(self) -> list[str]:
        out = []
        for dirpath, dirnames, filenames in os.walk(self.project_root):
            dirnames[:] = sorted(n for n in dirnames if n not in tools_module.SKIP)
            base = Path(dirpath)
            for fname in sorted(filenames):
                try:
                    rel = (base / fname).relative_to(self.project_root).as_posix()
                except ValueError:
                    continue
                out.append('@' + rel)
                if len(out) >= self._file_limit:
                    return out
        return out

    def candidates(self, prefix: str) -> list[str]:
        text = str(prefix or '')
        if text.startswith('/'):
            low = text.lower()
            return [c for c in self._slash_candidates() if c.lower().startswith(low)]
        if text.startswith('$') and self.library is not None:
            low = text[1:].lower()
            enabled_q = {q for q, e in getattr(self.library, 'qualified_skills', {}).items() if e.get('enabled', True)}
            names = sorted(set(getattr(self.library, 'skills', ())) | enabled_q)
            return ['$' + n for n in names if n.lower().startswith(low)]
        if text.startswith('@'):
            low = text.lower()
            return [c for c in self._file_candidates() if c.lower().startswith(low)]
        return []

    def complete(self, text: str, state: int) -> str | None:
        if state == 0:
            self._matches = self.candidates(text)
        return self._matches[state] if state < len(self._matches) else None


def install_readline_completer(completer: ReplCompleter) -> bool:
    """Attach `completer` to stdlib `readline` if available. Returns False cleanly when unavailable."""
    try:
        import readline
    except Exception:
        return False
    if readline is None or not hasattr(readline, 'set_completer'):
        return False
    try:
        readline.set_completer_delims(' \t\n')
        readline.set_completer(completer.complete)
        readline.parse_and_bind('tab: complete')
        return True
    except Exception:
        return False
