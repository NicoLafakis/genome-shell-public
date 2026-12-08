"""How Genome looks in the terminal. Colour and frames when the terminal supports them; plain text otherwise.

Standard library only: ANSI escape codes, no curses, no extra packages. Honors NO_COLOR and non-interactive output.
"""
import difflib
import os
import re
import shutil
import sys
import threading
import time

COLORS = {'accent': '38;5;79', 'dim': '38;5;245', 'ok': '38;5;114', 'bad': '38;5;203', 'warn': '38;5;221',
          'add': '38;5;114', 'cut': '38;5;203', 'bold': '1', 'text': '0'}
_BASE = dict(COLORS)
THEMES = {'default': {}, 'amber': {'accent': '38;5;214'}, 'violet': {'accent': '38;5;141'},
          'mono': {name: '0' for name in ('accent', 'dim', 'ok', 'bad', 'warn', 'add', 'cut')}}


def set_theme(name):
    COLORS.update(_BASE)
    COLORS.update(THEMES.get(name, {}))


_ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
VERBS = {'list_files': 'List', 'read_file': 'Read', 'search_text': 'Search', 'write_file': 'Write', 'edit_file': 'Edit', 'run_command': 'Run'}
FRAMES = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'


def _windows_ansi():
    """Turn on escape-code handling in older Windows consoles. Windows Terminal already has it."""
    if sys.platform != 'win32':
        return True
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def visible(text):
    return len(_ANSI.sub('', text))


class Style:
    def __init__(self, out, fancy=None):
        if fancy is None:
            fancy = bool(getattr(out, 'isatty', lambda: False)()) and not os.environ.get('NO_COLOR') and os.environ.get('TERM') != 'dumb'
            if fancy:
                try:
                    '╭─╮│╰╯❯●▸⎿✓✗◆⠋…·'.encode(getattr(out, 'encoding', None) or 'utf-8')
                except (UnicodeError, LookupError):
                    fancy = False
            fancy = fancy and _windows_ansi()
        self.fancy = fancy

    def paint(self, text, *names):
        if not self.fancy or not names:
            return text
        return '\x1b[%sm%s\x1b[0m' % (';'.join(COLORS[name] for name in names), text)

    def width(self):
        return max(40, min(shutil.get_terminal_size((96, 24)).columns, 100))

    def fit(self, text, room):
        """Cut a line to `room` visible characters without splitting an escape code."""
        if visible(text) <= room:
            return text
        out, count, index = [], 0, 0
        while index < len(text) and count < room - 1:
            match = _ANSI.match(text, index)
            if match:
                out.append(match.group())
                index = match.end()
            else:
                out.append(text[index])
                count += 1
                index += 1
        return ''.join(out) + '…' + ('\x1b[0m' if self.fancy else '')

    def box(self, lines, title='', color='accent', indent=0):
        """A rounded frame around `lines`, leaving `indent` columns free for the caller. Returns the finished lines."""
        inner = self.width() - 4 - indent
        edge = lambda text: self.paint(text, color)
        head = '─ %s ' % title if title else ''
        top = edge('╭' + head) if not title else edge('╭─ ') + self.paint(title, color, 'bold') + edge(' ')
        top += edge('─' * max(0, inner + 2 - visible(head)) + '╮')
        body = [edge('│') + ' ' + self.fit(line, inner) + ' ' * max(0, inner - visible(self.fit(line, inner))) + ' ' + edge('│') for line in lines]
        return [top] + body + [edge('╰' + '─' * (inner + 2) + '╯')]

    def rule(self):
        return self.paint('─' * self.width(), 'dim')


def preview(style, kind, detail, limit=14):
    """The lines shown inside an approval frame: a small diff for edits, the first lines for new files, the command itself."""
    detail = detail or {}
    if kind in ('command', 'web_fetch') or str(kind).startswith('mcp:'):
        prefix = 'GET ' if kind == 'web_fetch' else '$ '
        return [style.paint(prefix, 'dim') + line for line in str(detail.get('command', '')).splitlines()[:6]] or ['']
    old, new = detail.get('old'), detail.get('new')
    if old is None:
        fresh = (new or '').splitlines()
        lines = [style.paint('+ ' + line, 'add') for line in fresh[:limit]]
        if len(fresh) > limit:
            lines.append(style.paint('… %d more lines' % (len(fresh) - limit), 'dim'))
        return lines or [style.paint('(empty file)', 'dim')]
    lines = []
    for line in difflib.unified_diff(old.splitlines(), (new or '').splitlines(), lineterm='', n=1):
        if line.startswith(('---', '+++')):
            continue
        if line.startswith('@@'):
            if lines:
                lines.append(style.paint('  ⋯', 'dim'))
        elif line.startswith('+'):
            lines.append(style.paint('+ ' + line[1:], 'add'))
        elif line.startswith('-'):
            lines.append(style.paint('- ' + line[1:], 'cut'))
        else:
            lines.append(style.paint('  ' + line[1:], 'dim'))
    if len(lines) > limit:
        lines = lines[:limit] + [style.paint('… %d more changed lines' % (len(lines) - limit), 'dim')]
    return lines or [style.paint('(no visible change)', 'dim')]


def summarize(name, output):
    """One short line about what a tool returned. The model sees the full output; the owner sees this."""
    first = output.split('\n', 1)[0]
    if output.startswith(('REFUSED', 'ERROR')):
        return first[:120], 'bad'
    count = output.count('\n') + 1
    if name == 'read_file':
        return '%d line%s' % (count, '' if count == 1 else 's'), 'dim'
    if name == 'list_files':
        return ('empty' if output == '(empty)' else '%d entr%s' % (count, 'y' if count == 1 else 'ies')), 'dim'
    if name == 'search_text':
        return ('no matches' if output == 'no matches' else '%d match%s' % (count, '' if count == 1 else 'es')), 'dim'
    if name == 'run_command':
        return first, ('dim' if first == 'exit code: 0' else 'warn')
    return first[:120], 'dim'


def brief(arguments):
    for key in ('path', 'command', 'pattern'):
        if isinstance(arguments.get(key), str):
            return arguments[key][:120]
    return ''


class Spinner:
    """A one-line "thinking" indicator. start() and stop() are safe to call in any order, any number of times."""
    def __init__(self, style, out, label='Thinking'):
        self.style, self.out, self.label = style, out, label
        self._stop, self._thread, self._lock = threading.Event(), None, threading.Lock()

    def start(self):
        with self._lock:
            if self._thread is not None or not self.style.fancy:
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._spin, daemon=True)
            self._thread.start()

    def _spin(self):
        began, index = time.monotonic(), 0
        while not self._stop.wait(0.08):
            seconds = int(time.monotonic() - began)
            self.out.write('\r' + self.style.paint(FRAMES[index % len(FRAMES)], 'accent') + ' '
                           + self.style.paint('%s… %ds   ctrl+c to stop' % (self.label, seconds), 'dim'))
            self.out.flush()
            index += 1

    def stop(self):
        with self._lock:
            thread, self._thread = self._thread, None
        if thread is None:
            return
        self._stop.set()
        thread.join(1)
        self.out.write('\r\x1b[2K')
        self.out.flush()


class PlainUI:
    """No decoration: used for pipes, logs, NO_COLOR and tests."""
    def __init__(self, on_text=None, say=None):
        self._text, self._say = on_text, say or (lambda text: None)

    def thinking(self, on):
        pass

    def text(self, delta):
        if self._text:
            self._text(delta)

    def reply_end(self):
        pass

    def tool(self, call):
        self._say('\n  > %s %s' % (call['name'], brief(call['arguments'])))

    def tool_done(self, call, output):
        pass

    def note(self, text, kind='info'):
        self._say('\n  ' + text)


class FancyUI:
    def __init__(self, style, out):
        self.style, self.out, self.spinner, self._replying = style, out, Spinner(style, out), False

    def _write(self, text):
        self.out.write(text)
        self.out.flush()

    def thinking(self, on):
        if on:
            self.spinner.start()
        else:
            self.spinner.stop()

    def text(self, delta):
        if not delta:
            return
        if not self._replying:
            self._write('\n' + self.style.paint('●', 'accent') + ' ')
            self._replying = True
        self._write(delta.replace('\n', '\n  '))

    def reply_end(self):
        if self._replying:
            self._write('\n')
            self._replying = False

    def tool(self, call):
        self.reply_end()
        verb = VERBS.get(call['name'], call['name'])
        self._write('\n  ' + self.style.paint('▸', 'accent') + ' ' + self.style.paint(verb, 'bold') + '  '
                    + self.style.fit(brief(call['arguments']), self.style.width() - 14) + '\n')

    def tool_done(self, call, output):
        text, color = summarize(call['name'], output)
        self._write('    ' + self.style.paint('⎿ ' + text, color) + '\n')

    def note(self, text, kind='info'):
        self.reply_end()
        mark, color = {'check': ('◇', 'accent'), 'bad': ('✗', 'bad'), 'warn': ('!', 'warn'), 'ok': ('✓', 'ok')}.get(kind, ('·', 'dim'))
        self._write('\n  ' + self.style.paint(mark + ' ' + text, color) + '\n')
