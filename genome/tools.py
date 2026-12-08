"""The model's hands, confined to the project folder. Reading is free; writing and running commands ask first."""
import codecs
from fnmatch import fnmatchcase
import os
from pathlib import Path
import re
import subprocess
import threading

from . import action_authority, contracts
from .permissions import PermissionPolicy

SKIP = {'.git', 'node_modules', '__pycache__', '.venv', 'venv', 'dist', 'build', '.genome', '.next', 'target'}
READ_LIMIT, OUTPUT_LIMIT, LIST_LIMIT, MATCH_LIMIT = 16_384, 20_000, 400, 100
SEARCH_LIMIT, SEARCH_ENTRY_LIMIT, SEARCH_SCAN_LIMIT = 8192, 2000, 32 * 1024 * 1024
READ_SCAN_LIMIT, SEARCH_FILE_LIMIT, READ_CHUNK = 32 * 1024 * 1024, 2_000_000, 4096
_LINE_BREAK = re.compile(r'\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]')


def _bounded_int(value, name, low, high=None):
    if type(value) is not int or value < low or (high is not None and value > high):
        raise Refused(name + (f' must be between {low} and {high}' if high is not None
                              else f' must be an integer of at least {low}'))
    return value


def _utf8_prefix(text, max_bytes):
    return text.encode('utf-8')[:max(0, max_bytes)].decode('utf-8', errors='ignore')


def _line_parts(stream):
    """Yield (text, followed by separator) using splitlines rules and bounded buffering.

    The end-of-input marker differentiates a read ceiling from EOF without
    treating an incomplete multibyte character at the ceiling as corruption.
    """
    decode = codecs.getincrementaldecoder('utf-8')(errors='replace')
    remaining, trail = READ_SCAN_LIMIT, ''
    while remaining > 0:
        raw = stream.read(min(READ_CHUNK, remaining))
        remaining -= len(raw)
        data = trail + decode.decode(raw, final=not raw)
        trail = ''
        if raw and data.endswith('\r'):
            data, trail = data[:-1], '\r'
        last = 0
        for match in _LINE_BREAK.finditer(data):
            yield data[last:match.start()], True
            last = match.end()
        if last < len(data):
            yield data[last:], False
        if not raw:
            return
    if stream.tell() < os.fstat(stream.fileno()).st_size:
        yield None, False
        return
    data = trail + decode.decode(b'', final=True)
    last = 0
    for match in _LINE_BREAK.finditer(data):
        yield data[last:match.start()], True
        last = match.end()
    if last < len(data):
        yield data[last:], False


def _search_excerpt(line, match):
    start, end = match.span()
    clean = line.strip()
    if (len(clean.encode('utf-8')) <= 240
            and len(line) - len(line.lstrip()) <= start <= end <= len(line.rstrip())):
        return '', clean
    left = max(0, start - 20)
    before = line[left:start]
    visible = _utf8_prefix(line[start:], 240 - len(before.encode('utf-8')))
    flags = ['clipped']
    if start + len(visible) < end:
        flags.append('partial match')
    return f':{start + 1}', (f'[{", ".join(flags)}] ' + before + visible)


def _include_matches(relative, pattern):
    if '/' not in pattern:
        return fnmatchcase(relative.rsplit('/', 1)[-1], pattern)
    # A ** segment matches zero or more path components. Iterative DP avoids
    # deep recursion and backtracking on user-provided globs.
    names = relative.split('/')
    offsets = {0}
    for part in pattern.split('/'):
        if part == '**':
            offsets = set(range(min(offsets), len(names) + 1))
        else:
            offsets = {i + 1 for i in offsets if i < len(names) and fnmatchcase(names[i], part)}
        if not offsets:
            return False
    return len(names) in offsets

RUN_MARKER = 'GENOME_RUN_COMMAND'  # distinguishes subprocesses started by a session

SPECS = [
    {'name': 'list_files', 'description': 'List files and folders under a path in the project (two levels deep).',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string', 'description': 'Folder, relative to the project. Default "."'}}}},
    {'name': 'read_file', 'description': 'Read a bounded, numbered text window. Search for an unknown symbol first; read near its matching line. Follow any line/column continuation.',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'start_line': {'type': 'integer', 'description': 'First 1-based line; default 1.'},
                    'max_lines': {'type': 'integer', 'minimum': 1, 'maximum': 500, 'description': 'Just the lines needed; default 120.'},
                    'start_column': {'type': 'integer', 'minimum': 1, 'description': '1-based Unicode character on the first line; default 1.'}}, 'required': ['path']}},
    {'name': 'search_text', 'description': 'Search for a regular expression. Prefer a known path or include glob, then read the matching range. Results are bounded; narrow the scope when limited.',
     'parameters': {'type': 'object', 'properties': {'pattern': {'type': 'string'}, 'path': {'type': 'string'}, 'include': {'type': 'string', 'description': 'Relative glob, or empty for no filter.'},
                    'max_hits': {'type': 'integer', 'minimum': 1, 'maximum': 100, 'description': 'Default 25; ask for fewer when possible.'}}, 'required': ['pattern']}},
    {'name': 'write_file', 'description': 'Create a file or replace its whole content. The owner is asked first.',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}}, 'required': ['path', 'content']}},
    {'name': 'edit_file', 'description': 'Replace one exact piece of text in a file. old_text must appear exactly once. The owner is asked first.',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'old_text': {'type': 'string'}, 'new_text': {'type': 'string'}},
                    'required': ['path', 'old_text', 'new_text']}},
    {'name': 'run_command', 'description': 'Run a shell command in the project folder (tests, builds, git status). The owner is asked first.',
     'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}},
]


class Refused(Exception):
    pass


class Tools:
    """approve(kind, summary, detail) -> bool is asked before every write and every command.
    detail: {'path', 'old', 'new'} for file changes (old is None for a new file), {'command'} for commands."""
    def __init__(self, root, approve, *, command_timeout=120, extras=None, allowed=None, hooks=None, mcp_registry=None, protected=(),
                 policy=None, grant_store=None, session_generation=None, cancel_event=None, use_containment=True):
        self.root = Path(root).resolve()
        self.protected = tuple(Path(os.path.realpath(p)) for p in protected)      # the Genome settings folder: file tools never reach it
        self.approve, self.command_timeout = approve, command_timeout
        self.extras = dict(extras or {})          # name -> callable(**arguments) -> text: tools that are not about project files
        self.allowed = None if allowed is None else set(allowed)     # None = every tool; otherwise only these names
        self.hooks = hooks
        self.mcp_registry = mcp_registry
        self.policy = policy
        self.grant_store = grant_store
        if session_generation is None:
            self.session_generation = grant_store.next_session_generation() if grant_store is not None else 1
        else:
            self.session_generation = max(1, int(session_generation))
        self.cancel_event = cancel_event if cancel_event is not None else threading.Event()
        self._use_containment = bool(use_containment)
        self.changed, self.commands = set(), []
        self.roots = []          # extra folders the owner added with /add-dir; reached by absolute path
        self.journal = []        # (path, bytes before the change or None when the file was new): what /rewind puts back
        self.mode = 'ask'        # ask: every write and command asks | edits: file changes go ahead, commands ask | auto | readonly
        self.last_outcome = None # structured outcome of the last tool call: {'tool', 'outcome', 'effect', 'exit_code', 'timed_out', 'reason'}
        self.last_discovery = None  # authenticated in loop by exact Tools.call implementation
        self.last_receipt = None # latest ProcessReceipt from ContainedProcessRunner
        self._confiner = None
        self._runner = None
        self._rebuild_containment()

    def _rebuild_containment(self):
        if not self._use_containment or not self.root.is_dir():
            self._confiner = None
            self._runner = None
            return
        roots = tuple([self.root] + [r for r in self.roots if r.is_dir()])
        cpol = action_authority.ContainmentPolicy(
            allowed_roots=roots,
            blocked_path_patterns=(),  # Sensitive path blocking is governed explicitly by PermissionPolicy
            max_output_bytes=max(65536, OUTPUT_LIMIT * 2),
            default_timeout_s=float(max(1, self.command_timeout)),
        )
        self._confiner = action_authority.PathConfiner(cpol)
        self._runner = action_authority.ContainedProcessRunner(cpol)

    def stop(self, reason='stopped_by_owner'):
        """Immediately signal cancellation and durably revoke active session generation if GrantStore is attached."""
        self.cancel_event.set()
        if self.grant_store is not None:
            return self.grant_store.revoke_session(self.session_generation, str(reason or 'stopped_by_owner'))
        return None

    def begin_generation(self):
        """Advance to a fresh unrevoked session generation and clear cancellation flag for the next owner prompt."""
        self.cancel_event = threading.Event()
        next_gen = self.session_generation + 1
        if self.grant_store is not None:
            next_gen = max(next_gen, self.grant_store.next_session_generation())
        self.session_generation = next_gen
        return self.session_generation

    def is_stopped(self):
        if self.cancel_event.is_set():
            return True
        if self.grant_store is not None and self.grant_store.is_session_revoked(self.session_generation):
            return True
        return False

    def add_root(self, folder):
        target = Path(folder).expanduser().resolve()
        if not target.is_dir():
            raise Refused('there is no folder at %s' % target)
        if target != self.root and target not in self.roots:
            self.roots.append(target)
            self._rebuild_containment()
        return target

    def _ok(self, kind, summary, detail, *, tool_name=None, target=None):
        if self.policy is not None:
            tname = tool_name or (self.last_outcome.get('tool') if isinstance(self.last_outcome, dict) else kind)
            tgt = target
            if tgt is None and isinstance(detail, dict):
                tgt = detail.get('path') or detail.get('command') or ''
            decision, reason = self.policy.evaluate(str(tname), str(tgt or ''), mode=self.mode, kind=kind)
            if decision == 'deny':
                raise Refused(reason)
            if decision == 'allow':
                return True
            return self.approve(kind, summary, detail)
        if self.mode == 'readonly':
            raise Refused('this session is read-only right now; describe the change instead of making it')
        if self.mode == 'auto' or (self.mode == 'edits' and kind == 'write'):
            return True
        return self.approve(kind, summary, detail)

    def _remember(self, target):
        try:
            self.journal.append((target, target.read_bytes() if target.is_file() else None))
        except OSError:
            self.journal.append((target, None))

    def _is_protected(self, target):
        """True for the Genome settings folder and anything in it, however it is spelled or linked to."""
        if not self.protected:
            return False
        real = Path(os.path.realpath(target))
        for base in self.protected:
            for part in (real, *real.parents):
                if os.path.normcase(part) == os.path.normcase(base):
                    return True
                try:
                    if os.path.samefile(part, base):
                        return True
                except OSError:
                    pass
        return False

    def _path(self, value):
        target = self._confined(value)
        if self._is_protected(target):
            raise Refused("that path is in the Genome settings folder, which the file tools never open")
        return target

    def _confined(self, value):
        if not isinstance(value, str) or not value.strip():
            raise Refused('a path is required')
        if self._confiner is not None:
            # Rebuild lazily if a caller mutated self.roots directly
            expected_roots = tuple([self.root] + [r for r in self.roots if r.is_dir()])
            if self._confiner.policy.allowed_roots != tuple(Path(os.path.realpath(r)) for r in expected_roots):
                self._rebuild_containment()
            try:
                return self._confiner.resolve(value, base_dir=self.root, allow_missing=True)
            except contracts.Invalid as exc:
                msg = str(exc)
                if 'escapes allowed_roots' in msg:
                    raise Refused('that path is outside the project folder (%s)' % msg) from None
                raise Refused(msg) from None
        target = (self.root / value).resolve()
        if not any(target == base or base in target.parents for base in [self.root] + self.roots):
            raise Refused('that path is outside the project folder')
        return target

    def _relative(self, target):
        if target == self.root or self.root in target.parents:
            return target.relative_to(self.root).as_posix() or '.'
        return target.as_posix()

    def discovery_scope(self):
        """Snapshot the local authority for a transient, wire-only receipt."""
        if self.is_stopped():
            return None
        policy = self.policy
        if policy is not None:
            if type(policy) is not PermissionPolicy or policy.config_errors:
                return None
            rules = (tuple(policy.session_allows), tuple(policy.session_denies),
                     tuple(policy.project_denies), tuple(policy.user_denies))
        else:
            rules = ()
        return (self.root, tuple(self.roots), self.protected, self.mode, self.session_generation,
                frozenset(self.allowed) if self.allowed is not None else None, id(policy), rules)

    def call(self, name, arguments):
        """Always returns text for the model; a refusal or failure is text too, never an exception."""
        self.last_outcome = {'tool': str(name), 'outcome': 'failed', 'effect': None, 'exit_code': None, 'timed_out': False, 'reason': None}
        self.last_discovery = None
        is_mcp = isinstance(name, str) and name.startswith('mcp__')
        is_effectful = name in ('write_file', 'edit_file', 'run_command', 'web_fetch') or is_mcp
        is_stop_gated = is_effectful or name == 'run_agent'
        if self.is_stopped() and is_stop_gated:
            self.last_outcome.update(outcome='failed', effect='not_occurred' if is_effectful else None, reason='session_stopped')
            return 'REFUSED: session was stopped/revoked; start a new prompt to continue'
        if self.allowed is not None and name not in self.allowed:
            self.last_outcome.update(outcome='failed', effect='not_occurred' if is_effectful else None, reason='tool_not_allowed')
            return 'REFUSED: this agent is not allowed to use %s' % name
        if self.policy is not None and isinstance(arguments, dict):
            arg_target = str(arguments.get('path') or arguments.get('command') or arguments.get('url') or arguments.get('pattern') or arguments.get('name') or '')
            deny_reason = self.policy.check_deny(str(name), arg_target)
            if deny_reason is not None:
                self.last_outcome.update(outcome='failed', effect='not_occurred' if is_effectful else None, reason=deny_reason)
                return 'REFUSED: %s' % deny_reason
        handler = self.extras.get(name) or getattr(self, 'tool_' + str(name), None)
        if handler is None:
            self.last_outcome.update(outcome='failed', reason='unknown_tool')
            return 'ERROR: there is no tool named %r' % name
        if self.hooks is not None:
            hook_out = self.hooks.run('pre_tool', {'tool': str(name), 'arguments': arguments if isinstance(arguments, dict) else {}})
            if not hook_out.allowed:
                reason = hook_out.reason or hook_out.blocked_by or 'pre_tool'
                self.last_outcome.update(outcome='failed', effect='not_occurred', reason='blocked_by_hook:' + str(reason))
                return 'REFUSED: blocked by hook (%s)' % reason
        try:
            if is_mcp:            # own approval kind per server: "always" for a shell command or another server never covers it
                server = getattr(self.mcp_registry, 'server_for', lambda _n: None)(name) or name.split('__')[1]
                if not self._ok('mcp:' + server, 'MCP tool: ' + name, {'command': '%s(%s)' % (name, arguments)}, tool_name=name):
                    raise Refused('the owner said no to this MCP tool call')
            result = handler(**{k: v for k, v in arguments.items() if isinstance(k, str)})
            if self.last_outcome.get('reason') is None and not (isinstance(result, str) and (result.startswith('REFUSED') or result.startswith('ERROR'))):
                if name not in ('write_file', 'edit_file', 'run_command'):
                    self.last_outcome.update(outcome='succeeded', effect='occurred' if (is_mcp or name == 'web_fetch') else None)
            elif isinstance(result, str) and (result.startswith('REFUSED') or result.startswith('ERROR')):
                eff = 'not_occurred' if result.startswith('REFUSED') else ('unknown' if (is_mcp or name == 'web_fetch') else None)
                if name in ('write_file', 'edit_file', 'run_command'):
                    eff = 'not_occurred'
                self.last_outcome.update(outcome='failed', effect=eff, reason='extra_refused_or_error')
            if (name in _DISCOVERY_METHODS and not self.extras.get(name)
                    and getattr(handler, '__self__', None) is self
                    and getattr(handler, '__func__', None) is _DISCOVERY_METHODS[name]
                    and self.last_outcome.get('outcome') == 'succeeded'):
                self.last_discovery = name
            if self.hooks is not None:
                self.hooks.run('post_tool', {'tool': str(name), 'outcome': self.last_outcome.get('outcome')})
            return result
        except Refused as refusal:
            self.last_outcome.update(outcome='failed', effect='not_occurred' if is_effectful else None, reason=str(refusal))
            return 'REFUSED: %s' % refusal
        except TypeError:
            self.last_outcome.update(outcome='failed', effect='not_occurred' if is_effectful else None, reason='wrong_arguments')
            return 'ERROR: wrong arguments for %s' % name
        except (OSError, UnicodeError, re.error, subprocess.SubprocessError) as error:
            eff = 'unknown' if is_effectful else None
            self.last_outcome.update(outcome='failed', effect=eff, reason=str(error) or type(error).__name__)
            return 'ERROR: %s' % (str(error) or type(error).__name__)

    def _check_policy_deny(self, tool_name, target_path):
        if self.policy is None:
            return
        for candidate in (self._relative(target_path), target_path.as_posix()):
            reason = self.policy.check_deny(tool_name, candidate)
            if reason is not None:
                raise Refused(reason)

    def tool_list_files(self, path='.'):
        base, lines = self._path(path), []
        self._check_policy_deny('list_files', base)
        if not base.is_dir():
            raise Refused('that is not a folder')
        for folder, names, files in os.walk(base):
            depth = len(Path(folder).relative_to(base).parts)
            names[:] = sorted(n for n in names if n not in SKIP and not self._is_protected(Path(folder) / n)) if depth < 2 else []
            for name in sorted(names):
                lines.append(self._relative(Path(folder) / name) + '/')
            for name in sorted(files):
                lines.append(self._relative(Path(folder) / name))
            if len(lines) >= LIST_LIMIT:
                lines = lines[:LIST_LIMIT] + ['... (list cut off)']
                break
        return '\n'.join(lines) or '(empty)'

    def tool_read_file(self, path, start_line=1, max_lines=120, start_column=1):
        target = self._path(path)
        self._check_policy_deny('read_file', target)
        if not target.is_file():
            raise Refused('there is no file at that path')
        start_line = max(1, int(start_line or 1))
        max_lines = _bounded_int(max_lines, 'max_lines', 1, 500)
        start_column = _bounded_int(start_column, 'start_column', 1)
        out, size, number, seen = [], 0, 1, 0
        # Reserve the complete continuation/footer, including the join newline.
        cap = READ_LIMIT - 180
        row_started = False

        def continuation(line, column=1):
            marker = f'... (cut off; continue with start_line={line}'
            if column != 1:
                marker += f', start_column={column}; partial line'
            return marker + ')'

        with target.open('rb') as stream:
            for part, el in _line_parts(stream):
                if part is None:
                    out.append('\n... (read byte limit; requested range may be partial or unreachable)')
                    break
                if number < start_line:
                    if el:
                        number += 1
                    continue
                if number >= start_line + max_lines:
                    out.append('\n' + continuation(number))
                    break
                offset = start_column - 1 if number == start_line else 0
                take = part[max(0, offset - seen):]
                if seen + len(part) < offset:
                    if el:
                        raise Refused('start_column is beyond the end of the requested line')
                    seen += len(part)
                    continue
                if take or el:
                    if not row_started:
                        prefix = ('\n' if out else '') + f'{number:5d}  '
                        if len(prefix.encode()) >= cap - size:
                            out.append('\n' + continuation(number, max(seen, offset) + 1))
                            break
                        out.append(prefix)
                        size += len(prefix.encode())
                        row_started = True
                    visible = _utf8_prefix(take, cap - size)
                    out.append(visible)
                    size += len(visible.encode())
                    if visible != take:
                        out.append('\n' + continuation(number, max(seen, offset) + len(visible) + 1))
                        break
                seen += len(part)
                if el:
                    number, seen, row_started = number + 1, 0, False
            else:
                if number == start_line and seen and seen < start_column - 1:
                    raise Refused('start_column is beyond the end of the requested line')
        return ''.join(out).lstrip('\n') or '(empty file)'

    def _files(self, base):
        """Legacy attachment-name resolution; independent of bounded search."""
        if base.is_file():
            yield base
            return
        for folder, names, files in os.walk(base):
            names[:] = sorted(n for n in names if n not in SKIP and not self._is_protected(Path(folder) / n))
            for name in sorted(files):
                yield Path(folder) / name

    def tool_search_text(self, pattern, path='.', include=None, max_hits=25):
        expression = re.compile(pattern)
        max_hits = _bounded_int(max_hits, 'max_hits', 1, MATCH_LIMIT)
        if include == '':         # Some providers supply an empty optional placeholder.
            include = None
        if include is not None and (not isinstance(include, str) or len(include) > 512
                                    or Path(include).is_absolute() or Path(include).drive
                                    or '..' in include.replace(chr(92), '/').split('/')):
            raise Refused('include must be a nonempty relative glob')
        if include is not None:
            include = include.replace(chr(92), '/')
        root_target = self._path(path)
        self._check_policy_deny('search_text', root_target)
        # Count directories and nonmatching filenames before filtering; a giant
        # directory must not require unbounded sorting or accumulation first.
        entered, scanned, out_bytes, hits = 0, 0, 0, []
        reason = None
        if root_target.is_file():
            pending = [(root_target, False)]
        else:
            pending = [(root_target, True)]
        scope = root_target if root_target.is_dir() else root_target.parent
        scan_exhausted = False
        while pending:
            target, directory = pending.pop()
            if directory:
                children = []
                try:
                    self._check_policy_deny('search_text', target)
                    resolved_folder = self._path(str(target))
                    if resolved_folder != target:
                        continue
                    with os.scandir(resolved_folder) as entries:
                        for entry in entries:
                            if entered >= SEARCH_ENTRY_LIMIT:
                                scan_exhausted = True
                                break
                            entered += 1
                            child = Path(entry.path)
                            isdir = entry.is_dir(follow_symlinks=False)
                            if isdir and (entry.name in SKIP or self._is_protected(child)):
                                continue
                            children.append((child, isdir))
                except (OSError, Refused):
                    continue
                pending.extend(sorted(children, reverse=True))
                if scan_exhausted:
                    reason = 'entry limit'
                    # Complete only the files already collected, never open
                    # another directory after exhausting discovery.
                    pending = [item for item in pending if not item[1]]
                continue
            if include is not None and not _include_matches(target.relative_to(scope).as_posix(), include):
                continue
            try:
                self._check_policy_deny('search_text', target)
                resolved = self._path(str(target))
                self._check_policy_deny('search_text', resolved)
            except Refused:
                continue
            try:
                size = resolved.stat().st_size
                if not resolved.is_file() or size > SEARCH_FILE_LIMIT:
                    continue
                remaining = SEARCH_SCAN_LIMIT - scanned
                if size > remaining:
                    reason = 'byte limit'
                    break
                with resolved.open('rb') as stream:
                    raw = stream.read(min(remaining, SEARCH_FILE_LIMIT))
                scanned += len(raw)
                if len(raw) == min(remaining, SEARCH_FILE_LIMIT) and resolved.stat().st_size > len(raw):
                    if scanned >= SEARCH_SCAN_LIMIT:
                        reason = 'byte limit'
                        break
                    continue
                lines = raw.decode('utf-8').splitlines()
            except (OSError, UnicodeError):
                continue
            for number, line in enumerate(lines, 1):
                match = expression.search(line)
                if match is None:
                    continue
                col, excerpt = _search_excerpt(line, match)
                hit = f'{self._relative(resolved)}:{number}{col}: {excerpt}'
                size = len(hit.encode()) + 1
                if out_bytes + size > SEARCH_LIMIT - 180:
                    reason = reason or 'output byte limit'
                    break
                if len(hits) == max_hits:
                    reason = reason or 'hit limit'
                    break
                hits.append(hit)
                out_bytes += size
            if reason and reason != 'entry limit':
                break
            if reason == 'entry limit' and (out_bytes >= SEARCH_LIMIT - 180 or len(hits) == max_hits):
                break
        if reason:
            if not hits:
                hits.append('No matches shown in the checked scope.')
            hits.append(f'... ({reason}; results incomplete; narrow path/include or name a specific file)')
        return '\n'.join(hits) or 'no matches'

    def tool_write_file(self, path, content):
        target = self._path(path)
        self._check_policy_deny('write_file', target)
        if not isinstance(content, str):
            raise Refused('content must be text')
        action = 'Replace' if target.exists() else 'Create'
        old = None
        if target.is_file():
            try:
                old = target.read_text(encoding='utf-8')
            except (OSError, UnicodeError):
                old = ''
        if not self._ok('write', '%s %s (%d characters)' % (action, self._relative(target), len(content)),
                        {'path': self._relative(target), 'old': old, 'new': content}, tool_name='write_file', target=self._relative(target)):
            raise Refused('the owner said no to this write')
        self._remember(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8', newline='')
        self.changed.add(self._relative(target))
        eff = 'not_occurred' if old is not None and old == content else 'occurred'
        self.last_outcome.update(outcome='succeeded', effect=eff, reason='no_op_identical' if eff == 'not_occurred' else 'file_written')
        return '%sd %s' % (action, self._relative(target))

    def tool_edit_file(self, path, old_text, new_text):
        target = self._path(path)
        self._check_policy_deny('edit_file', target)
        if not target.is_file():
            raise Refused('there is no file at that path')
        with target.open('r', encoding='utf-8', newline='') as stream:
            current = stream.read()
        count = current.count(old_text) if old_text else 0
        if count != 1:
            raise Refused('old_text must appear exactly once in the file; it appears %d times' % count)
        if not self._ok('write', 'Edit %s (replace %d characters with %d)' % (self._relative(target), len(old_text), len(new_text)),
                        {'path': self._relative(target), 'old': old_text, 'new': new_text}, tool_name='edit_file', target=self._relative(target)):
            raise Refused('the owner said no to this edit')
        self._remember(target)
        updated = current.replace(old_text, new_text)
        target.write_text(updated, encoding='utf-8', newline='')
        self.changed.add(self._relative(target))
        eff = 'not_occurred' if updated == current else 'occurred'
        self.last_outcome.update(outcome='succeeded', effect=eff, reason='no_op_identical' if eff == 'not_occurred' else 'file_edited')
        return 'Edited %s' % self._relative(target)

    def run(self, command, timeout=None):
        """(exit code or None on timeout/cancel, combined output). Uses ContainedProcessRunner when active.
        timeout overrides command_timeout for this call only (the project check uses a longer one)."""
        self.last_receipt = None
        limit = self.command_timeout if timeout is None else timeout
        if self._runner is not None:
            try:
                if isinstance(command, (list, tuple)):
                    receipt = self._runner.run(
                        list(command),
                        cwd=self.root,
                        timeout_s=float(limit),
                        env={RUN_MARKER: '1'},
                        cancel_event=self.cancel_event,
                    )
                else:
                    receipt = self._runner.run_shell(
                        str(command),
                        cwd=self.root,
                        timeout_s=float(limit),
                        env={RUN_MARKER: '1'},
                        cancel_event=self.cancel_event,
                    )
            except (contracts.Invalid, contracts.Stale, OSError) as exc:
                return None, 'Could not run command: %s' % exc
            self.last_receipt = receipt
            if receipt.cancelled:
                return None, 'The command was stopped (cancelled; in-flight effects unknown).'
            if receipt.timed_out:
                return None, 'The command was stopped after %d seconds.' % limit
            output = receipt.stdout + receipt.stderr
            if len(output) > OUTPUT_LIMIT:
                output = output[:OUTPUT_LIMIT // 2] + '\n... (middle cut) ...\n' + output[-OUTPUT_LIMIT // 2:]
            return receipt.exit_code, output
        try:
            done = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, timeout=limit,
                                  stdin=subprocess.DEVNULL, env=dict(os.environ, **{RUN_MARKER: '1'}))
        except subprocess.TimeoutExpired:
            return None, 'The command was stopped after %d seconds.' % limit
        output = (done.stdout + done.stderr).decode('utf-8', 'replace')
        if len(output) > OUTPUT_LIMIT:
            output = output[:OUTPUT_LIMIT // 2] + '\n... (middle cut) ...\n' + output[-OUTPUT_LIMIT // 2:]
        return done.returncode, output

    def tool_run_command(self, command):
        if not isinstance(command, str) or not command.strip():
            raise Refused('a command is required')
        if self.is_stopped():
            raise Refused('session was stopped/revoked; start a new prompt to run commands')
        if not self._ok('command', 'Run: ' + command, {'command': command}, tool_name='run_command', target=command):
            raise Refused('the owner said no to this command')
        code, output = self.run(command)
        self.commands.append(command)
        if code is None:
            receipt = self.last_receipt
            if receipt is not None and receipt.cancelled:
                self.last_outcome.update(outcome='failed', effect='unknown', exit_code=None, timed_out=False, reason='command_cancelled')
                return 'exit code: none (cancelled)\n%s' % (output or '(no output)')
            if receipt is None and self._runner is not None:
                self.last_outcome.update(outcome='failed', effect='not_occurred', exit_code=None, timed_out=False, reason='command_spawn_failed')
                return 'exit code: none (spawn failed)\n%s' % (output or '(no output)')
            self.last_outcome.update(outcome='failed', effect='unknown', exit_code=None, timed_out=True, reason='command_timed_out')
            return 'exit code: none (timed out)\n%s' % (output or '(no output)')
        elif code == 0:
            self.last_outcome.update(outcome='succeeded', effect='occurred', exit_code=0, timed_out=False, reason='exit_0')
        else:
            self.last_outcome.update(outcome='failed', effect='occurred', exit_code=code, timed_out=False, reason='nonzero_exit_%d' % code)
        return 'exit code: %s\n%s' % (code, output or '(no output)')


_DISCOVERY_METHODS = {name: getattr(Tools, "tool_" + name) for name in ("read_file", "search_text")}
