"""Pure-stdlib Windows (`msvcrt`) and POSIX (`termios`) inline `/` and `@` interactive picker (PRD 0002 Track 2, ADR 0005).

Falls back transparently to standard `read_multiline()` when non-TTY, `NO_COLOR`, `TERM=dumb`,
`GENOME_SIMPLE_INPUT=1`, or when a custom `ask` function is supplied (preserving all scripted tests).
"""
from __future__ import annotations

import os
import sys
import time

MAX_MENU_ROWS = 8
CACHE_TTL_SECONDS = 5.0


def should_use_picker(term, *, stdin=None) -> bool:
    """Return True only for genuine interactive ANSI terminals using stock `input`."""
    if not getattr(term, 'fancy', False):
        return False
    if getattr(term, 'ask', None) is not input:
        return False
    if os.environ.get('NO_COLOR') or os.environ.get('TERM') == 'dumb' or os.environ.get('GENOME_SIMPLE_INPUT') == '1':
        return False
    stream = sys.stdin if stdin is None else stdin
    try:
        return bool(stream is not None and stream.isatty())
    except Exception:
        return False


def _active_token_span(buf: str, cursor: int) -> tuple[int, int, str] | None:
    """Return `(start, end, token)` if cursor sits inside a leading `/` command or `@file`/`$skill` token."""
    left = buf[:cursor]
    if not left:
        return None
    # Leading slash command at column 0 (no whitespace before cursor)
    if left.startswith('/') and ' ' not in left and '\t' not in left:
        end = cursor
        while end < len(buf) and not buf[end].isspace():
            end += 1
        return 0, end, buf[:end]
    # `@file` or `$skill` token after whitespace (or at start of line)
    start = cursor
    while start > 0 and not buf[start - 1].isspace():
        start -= 1
    token = buf[start:cursor]
    if token.startswith(('@', '$')):
        end = cursor
        while end < len(buf) and not buf[end].isspace():
            end += 1
        return start, end, buf[start:end]
    return None


def _read_win_key() -> str:
    import msvcrt
    ch = msvcrt.getwch()
    if ch in ('\x00', '\xe0'):
        code = msvcrt.getwch()
        return {'H': 'UP', 'P': 'DOWN', 'K': 'LEFT', 'M': 'RIGHT', 'G': 'HOME', 'O': 'END', 'S': 'DELETE'}.get(code, '')
    if ch == '\x03':
        return 'CTRL_C'
    if ch == '\x04':
        return 'CTRL_D'
    if ch in ('\r', '\n'):
        return 'ENTER'
    if ch == '\t':
        return 'TAB'
    if ch == '\x1b':
        return 'ESC'
    if ch in ('\x08', '\x7f'):
        return 'BACKSPACE'
    return ch if ch.isprintable() else ''


def _read_posix_key() -> str:
    ch = sys.stdin.read(1)
    if not ch:
        return 'CTRL_D'
    if ch == '\x03':
        return 'CTRL_C'
    if ch == '\x04':
        return 'CTRL_D'
    if ch in ('\r', '\n'):
        return 'ENTER'
    if ch == '\t':
        return 'TAB'
    if ch in ('\x08', '\x7f'):
        return 'BACKSPACE'
    if ch == '\x1b':
        try:
            import select
            ready, _, _ = select.select([sys.stdin], [], [], 0.03)
            if not ready:
                return 'ESC'
        except Exception:
            pass
        nxt = sys.stdin.read(1)
        if nxt == '[':
            code = sys.stdin.read(1)
            if code == 'A': return 'UP'
            if code == 'B': return 'DOWN'
            if code == 'D': return 'LEFT'
            if code == 'C': return 'RIGHT'
            if code == 'H': return 'HOME'
            if code == 'F': return 'END'
            if code == '3':
                sys.stdin.read(1)
                return 'DELETE'
        return 'ESC'
    return ch if ch.isprintable() else ''


class _CachedCompleter:
    """Short TTL cache around `ReplCompleter.candidates()` so keystrokes stay <5ms."""

    def __init__(self, completer):
        self._inner = completer
        self._file_cache: list[str] | None = None
        self._file_stamp = 0.0

    def candidates(self, prefix: str) -> list[str]:
        if self._inner is None:
            return []
        if prefix.startswith('@'):
            now = time.monotonic()
            if self._file_cache is None or (now - self._file_stamp) > CACHE_TTL_SECONDS:
                self._file_cache = self._inner.candidates('@')
                self._file_stamp = now
            low = prefix.lower()
            return [c for c in self._file_cache if c.lower().startswith(low)]
        return self._inner.candidates(prefix)


def _render(out, prompt_display: str, buf: str, cursor: int, matches: list[str], selected: int, style=None) -> int:
    """Render the current input line plus up to MAX_MENU_ROWS inline dropdown items below it. Returns rows drawn below."""
    out.write('\r\x1b[2K' + prompt_display + buf)
    shown = matches[:MAX_MENU_ROWS]
    if shown:
        for idx, item in enumerate(shown):
            out.write('\r\n\x1b[2K')
            marker = '▸ ' if idx == selected else '  '
            label = marker + item
            if style is not None and getattr(style, 'fancy', False):
                label = style.fit(style.paint(label, 'accent', 'bold') if idx == selected else style.paint(label, 'dim'), style.width() - 2)
            out.write('  ' + label)
        out.write('\x1b[J')
        # Move cursor back up to input line and re-anchor column cleanly
        out.write('\x1b[%dA\r%s%s' % (len(shown), prompt_display, buf))
    else:
        out.write('\x1b[J')
    # Position cursor accurately on prompt line
    tail = len(buf) - cursor
    if tail > 0:
        out.write('\x1b[%dD' % tail)
    out.flush()
    return len(shown)


def read_interactive_line(prompt_display: str, completer, *, history=None, style=None, out=None, read_key=None) -> str:
    """Read a single line with live `/` and `@` inline completion and prompt history navigation."""
    out = out or sys.stdout
    hist = list(history or ())
    hist_idx = len(hist)
    saved_draft = ''
    cached = _CachedCompleter(completer)

    buf = ''
    cursor = 0
    dismissed = False
    selected = 0
    navigated = False

    def _current_matches() -> tuple[tuple[int, int, str] | None, list[str]]:
        if dismissed:
            return None, []
        span = _active_token_span(buf, cursor)
        if span is None:
            return None, []
        _, _, tok = span
        return span, cached.candidates(tok)

    raw_posix = False
    old_termios = None
    fd = None
    if read_key is None:
        if sys.platform == 'win32':
            read_key = _read_win_key
        else:
            import termios
            import tty
            fd = sys.stdin.fileno()
            old_termios = termios.tcgetattr(fd)
            tty.setraw(fd)
            raw_posix = True
            read_key = _read_posix_key

    rendered_dropdown = False
    try:
        out.write(prompt_display)
        out.flush()
        while True:
            key = read_key()
            if not key:
                continue
            if key == 'CTRL_C':
                out.write('\r\x1b[J\r\n')
                out.flush()
                rendered_dropdown = False
                raise KeyboardInterrupt
            if key == 'CTRL_D':
                if not buf:
                    out.write('\r\x1b[J\r\n')
                    out.flush()
                    rendered_dropdown = False
                    raise EOFError
                continue

            span, matches = _current_matches()
            shown_count = min(len(matches), MAX_MENU_ROWS)

            if key == 'ESC':
                dismissed = True
                selected = 0
                navigated = False
            elif key == 'TAB':
                if span is not None and matches:
                    choice = matches[selected % shown_count]
                    start, end, _ = span
                    buf = buf[:start] + choice + buf[end:]
                    cursor = start + len(choice)
                    selected = 0
                    navigated = False
                    dismissed = True
            elif key == 'ENTER':
                if navigated and span is not None and matches:
                    choice = matches[selected % shown_count]
                    start, end, _ = span
                    buf = buf[:start] + choice + buf[end:]
                    cursor = start + len(choice)
                    selected = 0
                    navigated = False
                    dismissed = True
                else:
                    out.write('\r\x1b[2K' + prompt_display + buf + '\x1b[J\r\n')
                    out.flush()
                    rendered_dropdown = False
                    return buf
            elif key == 'UP':
                if shown_count:
                    selected = (selected - 1) % shown_count
                    navigated = True
                elif hist and hist_idx > 0:
                    if hist_idx == len(hist):
                        saved_draft = buf
                    hist_idx -= 1
                    buf = hist[hist_idx]
                    cursor = len(buf)
                    dismissed = True
                    navigated = False
            elif key == 'DOWN':
                if shown_count:
                    selected = (selected + 1) % shown_count
                    navigated = True
                elif hist and hist_idx < len(hist):
                    hist_idx += 1
                    buf = saved_draft if hist_idx == len(hist) else hist[hist_idx]
                    cursor = len(buf)
                    dismissed = True
                    navigated = False
            elif key == 'LEFT':
                if cursor > 0:
                    cursor -= 1
                navigated = False
            elif key == 'RIGHT':
                if cursor < len(buf):
                    cursor += 1
                navigated = False
            elif key == 'HOME':
                cursor = 0
                navigated = False
            elif key == 'END':
                cursor = len(buf)
                navigated = False
            elif key == 'BACKSPACE':
                if cursor > 0:
                    buf = buf[: cursor - 1] + buf[cursor:]
                    cursor -= 1
                    dismissed = False
                    selected = 0
                    navigated = False
            elif key == 'DELETE':
                if cursor < len(buf):
                    buf = buf[:cursor] + buf[cursor + 1:]
                    dismissed = False
                    selected = 0
                    navigated = False
            elif len(key) == 1:
                buf = buf[:cursor] + key + buf[cursor:]
                cursor += 1
                dismissed = False
                selected = 0
                navigated = False

            _, new_matches = _current_matches()
            if new_matches and selected >= min(len(new_matches), MAX_MENU_ROWS):
                selected = 0
            rendered_dropdown = _render(out, prompt_display, buf, cursor, new_matches, selected, style=style) > 0
    finally:
        if rendered_dropdown:
            try:
                out.write('\r\x1b[J\r\n')
                out.flush()
            except Exception:
                pass
        if raw_posix and old_termios is not None and fd is not None:
            import termios
            termios.tcsetattr(fd, termios.TCSADRAIN, old_termios)
