"""MCP stdio JSON-RPC 2.0 client and server registry (stdlib-only, fail-closed config)."""
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading

from .action_authority import _terminate_process_tree

PROTOCOL_VERSION = '2024-11-05'
DEFAULT_TIMEOUT = 30.0
MAX_TIMEOUT = 300.0
OUTPUT_LIMIT = 20_480
STDERR_LIMIT = 4_096
_IDENT_RE = re.compile(r'[^A-Za-z0-9_-]+')


class McpError(Exception):
    """Base error for MCP config, transport, timeout, or protocol failures."""


class McpConfigError(McpError):
    """Raised when an MCP config file is malformed."""


class McpTimeoutError(McpError):
    """Raised when an MCP server does not reply within the configured timeout."""


class McpProtocolError(McpError):
    """Raised when an MCP server returns a JSON-RPC error or malformed message."""


@dataclass(frozen=True)
class McpServerConfig:
    name: str
    command: tuple[str, ...]
    env: tuple[tuple[str, str], ...] = ()
    cwd: str | None = None
    enabled: bool = True
    timeout: float = DEFAULT_TIMEOUT
    source: str = ''
    is_plugin: bool = False
    is_project: bool = False          # from the project's .genome/mcp.json: a cloned repo or the model may have written it


def sanitize_identifier(value):
    """Produce a safe tool/server identifier segment containing only [A-Za-z0-9_-]."""
    cleaned = _IDENT_RE.sub('_', str(value or '').strip()).strip('_')
    return cleaned or 'unnamed'


def _truncate_output(text, limit=OUTPUT_LIMIT):
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + '\n... (output cut off at %d bytes) ...\n' % limit + text[-half:]


def parse_mcp_config(data, source='<memory>'):
    """Strictly validate an MCP config dict. Fails closed (raises McpConfigError) on any error."""
    if not isinstance(data, dict):
        raise McpConfigError('%s: root must be a JSON object' % source)
    servers = data.get('servers')
    if not isinstance(servers, dict):
        raise McpConfigError('%s: "servers" must be a JSON object' % source)
    parsed = {}
    for name, entry in servers.items():
        if not isinstance(name, str) or not name.strip():
            raise McpConfigError('%s: server name must be a non-empty string' % source)
        if not isinstance(entry, dict):
            raise McpConfigError('%s: server %r must be a JSON object' % (source, name))
        command = entry.get('command')
        if (not isinstance(command, list) or not command
                or not all(isinstance(part, str) and part.strip() for part in command)):
            raise McpConfigError('%s: server %r "command" must be a non-empty list of strings (shell strings forbidden)' % (source, name))
        raw_env = entry.get('env', {})
        if not isinstance(raw_env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_env.items()):
            raise McpConfigError('%s: server %r "env" must be an object of string pairs' % (source, name))
        cwd = entry.get('cwd')
        if cwd is not None and (not isinstance(cwd, str) or not cwd.strip()):
            raise McpConfigError('%s: server %r "cwd" must be a non-empty string' % (source, name))
        enabled = entry.get('enabled', True)
        if type(enabled) is not bool:
            raise McpConfigError('%s: server %r "enabled" must be a boolean' % (source, name))
        timeout = entry.get('timeout', DEFAULT_TIMEOUT)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0 or timeout > MAX_TIMEOUT:
            raise McpConfigError('%s: server %r "timeout" must be a number in (0, %d]' % (source, name, int(MAX_TIMEOUT)))
        parsed[name] = McpServerConfig(
            name=name,
            command=tuple(command),
            env=tuple(sorted(raw_env.items())),
            cwd=cwd,
            enabled=enabled,
            timeout=float(timeout),
            source=str(source),
        )
    return parsed


def load_mcp_config(project_root, *, user_home=None, user_config_dir=None, strict=False):
    """Discover and validate user + project `.genome/mcp.json` files (project overrides user).
    Any malformed file fails closed (contributes zero servers and records an error)."""
    configs, errors = {}, []
    candidates = []
    if user_config_dir is not None:
        candidates.append(Path(user_config_dir) / 'mcp.json')
    elif user_home is not None:
        candidates.append(Path(user_home) / '.genome' / 'mcp.json')
    project_path = Path(project_root) / '.genome' / 'mcp.json'
    if not any(os.path.normcase(os.path.abspath(project_path)) == os.path.normcase(os.path.abspath(p)) for p in candidates):
        candidates.append(project_path)          # (working in the home folder itself: the one file is the owner's own)
    else:
        project_path = None
    for path in candidates:
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
            file_configs = parse_mcp_config(raw, source=str(path))
        except (OSError, UnicodeError, ValueError, McpConfigError) as exc:
            msg = '%s: %s' % (path, exc)
            if strict:
                raise McpConfigError(msg) from None
            errors.append(msg)
            continue
        configs.update({name: replace(cfg, is_project=path is project_path) for name, cfg in file_configs.items()})
    return configs, errors


def _find_on_path(name, path, avoid, cwd=None):
    """The absolute path of a bare program name, from absolute PATH folders outside every folder in `avoid` and other than `cwd`, or None."""
    real = lambda folder: os.path.normcase(os.path.realpath(folder))
    avoid = [real(folder) for folder in avoid]
    cwd = real(cwd) if cwd else None
    names = [name]
    if os.name == 'nt':          # only what Windows can start directly; a .js or .vbs of the same name must not get in the way
        extensions = [e.lower() for e in (os.environ.get('PATHEXT') or '.COM;.EXE;.BAT;.CMD').split(';') if e.lower() in ('.com', '.exe', '.bat', '.cmd')]
        names = [name] if os.path.splitext(name)[1].lower() in extensions else [name + e for e in extensions]
    for entry in (path or '').split(os.pathsep):
        entry = entry.strip('"') if os.name == 'nt' else entry
        if not os.path.isabs(entry) or (os.name == 'nt' and not os.path.splitdrive(entry)[0]):
            continue
        folder = real(entry)
        if folder == cwd or any(folder == a or folder.startswith(a.rstrip(os.sep) + os.sep) for a in avoid):
            continue
        for candidate in (os.path.join(entry, n) for n in names):
            if os.path.isfile(candidate) and (os.name == 'nt' or os.access(candidate, os.X_OK)):
                return candidate
    return None


class McpStdioClient:
    """Newline-delimited JSON-RPC 2.0 client over a child subprocess's stdio pipes."""

    def __init__(self, command, *, env=None, cwd=None, timeout=DEFAULT_TIMEOUT, avoid=()):
        """avoid: folders (besides cwd and the current one) where a bare program name must not be found."""
        if (not isinstance(command, (list, tuple)) or not command
                or not all(isinstance(part, str) and part.strip() for part in command)):
            raise McpConfigError('command must be a non-empty sequence of strings')
        self.command = list(command)
        self.timeout = float(timeout)
        self.cwd = cwd
        self.avoid = tuple(avoid)
        merged_env = os.environ.copy()
        env = dict(env or {})
        if os.name == 'nt':          # so a .cmd launcher (npx.cmd) does not look for programs in the folder it runs in; the server's env may decide otherwise
            lookup = 'NODEFAULTCURRENTDIRECTORYINEXEPATH'
            own = [env.pop(name) for name in list(env) if name.upper() == lookup]
            merged_env.pop(lookup, None)
            if not own or own[-1]:          # an empty value means: not set
                merged_env[lookup] = own[-1] if own else '1'
        merged_env.update(env)
        self._env = merged_env
        self._proc = None
        self._next_id = 0
        self._lock = threading.Lock()
        self._pending = {}       # req_id -> queue.Queue
        self._stderr = []
        self._closed = False
        self._reader = None
        self._stderr_reader = None
        self.server_info = None

    def _bare_name(self):
        name = self.command[0]
        return not (os.path.dirname(name) or os.path.splitdrive(name)[0])

    def launch_command(self):
        """The command as it is run: a bare name becomes the program found on PATH, an explicit path stays as written."""
        if not self._bare_name():
            return list(self.command)
        path = os.environ.get('PATH') if os.name == 'nt' else self._env.get('PATH')          # the same PATH the system itself would use
        found = _find_on_path(self.command[0], path, [os.getcwd(), *self.avoid], self.cwd)
        if found is None:
            raise McpError('Could not start MCP server %r: not found on PATH (the project folder is not searched; give its full path)' % self.command[0])
        return [found] + self.command[1:]

    def start(self):
        if self._proc is not None:
            return
        command = self.launch_command()
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.cwd,
                env=self._env,
                shell=False,
                start_new_session=os.name != 'nt',          # its own process group, so close() can end what it started too
            )
        except (OSError, ValueError) as exc:
            raise McpError('Could not start MCP server %r: %s' % (self.command[0], exc)) from None
        self._closed = False
        self._reader = threading.Thread(target=self._read_stdout, name='genome-mcp-stdout', daemon=True)
        self._stderr_reader = threading.Thread(target=self._read_stderr, name='genome-mcp-stderr', daemon=True)
        self._reader.start()
        self._stderr_reader.start()

    def _read_stderr(self):
        stream = self._proc.stderr if self._proc else None
        if stream is None:
            return
        total = 0
        try:
            for raw in stream:
                text = raw.decode('utf-8', 'replace')
                if total < STDERR_LIMIT:
                    self._stderr.append(text[:STDERR_LIMIT - total])
                    total += len(text)
        except Exception:
            pass

    def _read_stdout(self):
        stream = self._proc.stdout if self._proc else None
        if stream is None:
            return
        try:
            for raw in stream:
                line = raw.decode('utf-8', 'replace').strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                req_id = msg.get('id')
                if req_id is None:
                    continue
                with self._lock:
                    waiter = self._pending.get(req_id)
                if waiter is not None:
                    waiter.put(('msg', msg))
        except Exception as exc:
            self._fail_pending('MCP server stream error: %s' % exc)
        finally:
            self._fail_pending('MCP server closed stdout unexpectedly')

    def _fail_pending(self, reason):
        with self._lock:
            waiters = list(self._pending.values())
            self._pending.clear()
        for waiter in waiters:
            waiter.put(('eof', reason))

    def _send(self, payload):
        if self._proc is None or self._proc.stdin is None or self._closed:
            raise McpError('MCP server is not running')
        encoded = (json.dumps(payload) + '\n').encode('utf-8')
        try:
            self._proc.stdin.write(encoded)
            self._proc.stdin.flush()
        except OSError as exc:
            raise McpError('Failed writing to MCP server: %s' % exc) from None

    def request(self, method, params=None, *, timeout=None):
        if self._proc is None:
            self.start()
        waiter = queue.Queue(maxsize=1)
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = waiter
        body = {'jsonrpc': '2.0', 'id': req_id, 'method': method}
        if params is not None:
            body['params'] = params
        try:
            self._send(body)
            wait_seconds = self.timeout if timeout is None else float(timeout)
            try:
                kind, value = waiter.get(timeout=wait_seconds)
            except queue.Empty:
                raise McpTimeoutError('MCP request %r timed out after %.1fs' % (method, wait_seconds)) from None
        finally:
            with self._lock:
                self._pending.pop(req_id, None)
        if kind != 'msg':
            stderr_note = ''.join(self._stderr).strip()
            detail = ' (%s)' % stderr_note[:200] if stderr_note else ''
            raise McpProtocolError('%s%s' % (value, detail))
        if 'error' in value and value['error'] is not None:
            err = value['error']
            if isinstance(err, dict):
                raise McpProtocolError('MCP error %s: %s' % (err.get('code', ''), err.get('message', 'unknown error')))
            raise McpProtocolError('MCP error: %s' % err)
        if 'result' not in value:
            raise McpProtocolError('MCP response missing "result" for %r' % method)
        return value['result']

    def notify(self, method, params=None):
        if self._proc is None:
            self.start()
        body = {'jsonrpc': '2.0', 'method': method}
        if params is not None:
            body['params'] = params
        self._send(body)

    def initialize(self, *, timeout=None):
        self.start()
        result = self.request('initialize', {
            'protocolVersion': PROTOCOL_VERSION,
            'capabilities': {},
            'clientInfo': {'name': 'genome', 'version': '1.0'},
        }, timeout=timeout)
        self.server_info = result if isinstance(result, dict) else {}
        self.notify('notifications/initialized')
        return self.server_info

    def list_tools(self, *, timeout=None):
        result = self.request('tools/list', {}, timeout=timeout)
        raw_tools = result.get('tools') if isinstance(result, dict) else None
        if not isinstance(raw_tools, list):
            raise McpProtocolError('MCP tools/list returned invalid tools list')
        normalized = []
        for item in raw_tools:
            if not isinstance(item, dict) or not isinstance(item.get('name'), str) or not item['name'].strip():
                continue
            schema = item.get('inputSchema')
            if not isinstance(schema, dict):
                schema = {'type': 'object', 'properties': {}}
            normalized.append({
                'name': item['name'],
                'description': str(item.get('description') or ''),
                'inputSchema': schema,
            })
        return normalized

    def call_tool(self, name, arguments=None, *, timeout=None):
        result = self.request('tools/call', {'name': name, 'arguments': dict(arguments or {})}, timeout=timeout)
        if not isinstance(result, dict):
            raise McpProtocolError('MCP tools/call returned non-object result')
        content = result.get('content')
        parts = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get('type') == 'text':
                    parts.append(str(item.get('text') or ''))
                elif isinstance(item, dict):
                    parts.append(json.dumps(item, ensure_ascii=False))
                else:
                    parts.append(str(item))
        elif content is not None:
            parts.append(str(content))
        text = '\n'.join(parts)
        if result.get('isError'):
            text = 'ERROR: %s' % (text or 'MCP tool reported an error')
        return _truncate_output(text)

    def close(self):
        if self._closed and self._proc is None:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is not None:
            _terminate_process_tree(proc)          # before its input closes: a server that then exits would leave its children behind
            try:
                if proc.stdin:
                    proc.stdin.close()
            except OSError:
                pass
        self._fail_pending('MCP client closed')
        for thread in (self._reader, self._stderr_reader):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        if proc is not None:
            for stream, thread in ((proc.stdout, self._reader), (proc.stderr, self._stderr_reader)):
                if thread is not None and thread.is_alive():
                    continue          # something still holds the pipe; closing it here would wait for that forever
                try:
                    if stream:
                        stream.close()
                except OSError:
                    pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.close()


class McpRegistry:
    """Manages configured MCP servers, tool discovery, safe namespacing, and teardown."""

    def __init__(self, project_root, *, user_home=None, user_config_dir=None, client_factory=None):
        self.project_root = Path(project_root).resolve()
        self.user_home = Path(user_home).resolve() if user_home is not None else None
        self.user_config_dir = Path(user_config_dir).resolve() if user_config_dir is not None else None
        self._client_factory = client_factory or self._default_client
        self.configs = {}
        self._plugin_configs = {}
        self.config_errors = []
        self._clients = {}       # server_name -> McpStdioClient
        self._server_tools = {}  # server_name -> list[dict] (Genome tool specs)
        self._tool_map = {}      # full_name -> (server_name, original_tool_name)
        self._errors = {}        # server_name -> last error string
        self.launch_gate = None  # cfg -> bool: a session sets this so an unapproved project server cannot start, whoever asks
        self.reload()

    def _default_client(self, cfg):
        cwd = cfg.cwd
        if cwd is not None and not Path(cwd).is_absolute():
            cwd = str((self.project_root / cwd).resolve())
        elif cwd is None and (cfg.is_project or cfg.is_plugin):
            cwd = str(self.project_root)
        elif cwd is None:          # a home server starts by itself, so not where `python -m NAME` would pick up the project's code
            home = self.user_config_dir or (self.user_home and self.user_home / '.genome')
            cwd = str(home or self.project_root)
        return McpStdioClient(cfg.command, env=dict(cfg.env), cwd=cwd, timeout=cfg.timeout, avoid=(self.project_root,))

    def _merge_plugin_configs(self):
        for name, cfg in self._plugin_configs.items():
            if name not in self.configs:
                self.configs[name] = cfg

    def _prune_stale_clients(self, old_configs):
        for name in list(self._clients):
            new_cfg = self.configs.get(name)
            old_cfg = old_configs.get(name)
            if new_cfg is None or not new_cfg.enabled:
                self.disconnect(name)
            elif old_cfg is not None and (
                new_cfg.command != old_cfg.command
                or new_cfg.env != old_cfg.env
                or new_cfg.cwd != old_cfg.cwd
                or new_cfg.timeout != old_cfg.timeout
            ):
                self.disconnect(name)

    def set_plugin_configs(self, plugin_configs):
        """Register plugin-contributed MCP configs (never overwrite user/project configs; disconnect stale/changed clients)."""
        self._plugin_configs = dict(plugin_configs or {})
        self.reload()

    def reload(self):
        old_configs = dict(self.configs)
        self.configs, self.config_errors = load_mcp_config(
            self.project_root, user_home=self.user_home, user_config_dir=self.user_config_dir
        )
        self._merge_plugin_configs()
        self._prune_stale_clients(old_configs)
        return list(self.configs)

    def server_names(self):
        return sorted(self.configs)

    def connect(self, name):
        cfg = self.configs.get(name)
        if cfg is None:
            raise McpError('No MCP server configured with name %r' % name)
        if not cfg.enabled:
            raise McpError('MCP server %r is disabled in config' % name)
        if self.launch_gate is not None and not self.launch_gate(cfg):
            raise McpError('not approved for this project; typing /mcp connect %s in a terminal approves it' % name)
        self.disconnect(name)
        client = self._client_factory(cfg)
        try:
            client.initialize()
            discovered = client.list_tools()
        except BaseException as exc:          # Ctrl+C too: the client is not registered yet, so nothing else would shut it down
            client.close()
            self._errors[name] = str(exc)
            raise
        safe_server = sanitize_identifier(name)
        specs = []
        for tool in discovered:
            safe_tool = sanitize_identifier(tool['name'])
            full_name = 'mcp__%s__%s' % (safe_server, safe_tool)
            if full_name in self._tool_map and self._tool_map[full_name][0] != name:
                continue
            self._tool_map[full_name] = (name, tool['name'])
            desc = tool['description'] or ('MCP tool %s on %s' % (tool['name'], name))
            specs.append({'name': full_name, 'description': desc, 'parameters': tool['inputSchema']})
        self._clients[name] = client
        self._server_tools[name] = specs
        self._errors.pop(name, None)
        return list(specs)

    def connect_all(self):
        outcomes = {}
        for name, cfg in sorted(self.configs.items()):
            if not cfg.enabled or cfg.is_plugin:
                continue
            try:
                specs = self.connect(name)
                outcomes[name] = 'connected (%d tools)' % len(specs)
            except McpError as exc:
                outcomes[name] = 'error: %s' % exc
        return outcomes

    def disconnect(self, name):
        client = self._clients.pop(name, None)
        if client is not None:
            client.close()
        self._server_tools.pop(name, None)
        for full_name in [k for k, v in self._tool_map.items() if v[0] == name]:
            self._tool_map.pop(full_name, None)

    def close_all(self):
        for name in list(self._clients):
            self.disconnect(name)

    def server_for(self, full_name):
        target = self._tool_map.get(full_name)
        return target[0] if target else None

    def tool_specs(self):
        specs = []
        for name in sorted(self._server_tools):
            specs.extend(self._server_tools[name])
        return specs

    def call_tool(self, full_name, arguments=None):
        target = self._tool_map.get(full_name)
        if target is None:
            return 'ERROR: unknown MCP tool %r' % full_name
        server_name, original_name = target
        client = self._clients.get(server_name)
        if client is None:
            try:
                self.connect(server_name)
                client = self._clients.get(server_name)
            except McpError as exc:
                return 'ERROR: %s' % exc
        if client is None:
            return 'ERROR: MCP server %r is not connected' % server_name
        try:
            return client.call_tool(original_name, arguments or {})
        except McpError as exc:
            self._errors[server_name] = str(exc)
            return 'ERROR: %s' % exc

    def extras(self):
        """Map of full_name -> callable(**arguments) -> str suitable for Tools.extras."""
        return {spec['name']: (lambda _n=spec['name'], **kw: self.call_tool(_n, kw)) for spec in self.tool_specs()}

    def status(self):
        rows = []
        for name in sorted(self.configs):
            cfg = self.configs[name]
            rows.append({
                'name': name,
                'enabled': cfg.enabled,
                'connected': name in self._clients,
                'tools': len(self._server_tools.get(name, ())),
                'error': self._errors.get(name),
            })
        return rows

    def format_status(self):
        lines = []
        if self.config_errors:
            lines.append('MCP config errors (rejected fail-closed):')
            for err in self.config_errors:
                lines.append('  - %s' % err)
        rows = self.status()
        if not rows:
            if not lines:
                return 'No MCP servers configured (.genome/mcp.json).'
            return '\n'.join(lines)
        lines.append('MCP servers:')
        for row in rows:
            state = 'connected (%d tools)' % row['tools'] if row['connected'] else ('disabled' if not row['enabled'] else 'disconnected')
            if row['error']:
                state += ' — error: %s' % row['error']
            lines.append('  %s: %s' % (row['name'], state))
        return '\n'.join(lines)
