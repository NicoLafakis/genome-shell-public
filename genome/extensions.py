"""4-tier Skills & Fail-Closed Plugin Extension Registry (stdlib-only).

Discovery precedence (highest to lowest):
  1. project  : <project>/.genome/{skills,agents,plugins} and <project>/.agents/{skills,agents}
  2. user     : ~/.genome/{skills,agents,plugins}
  3. library  : ~/.agents/{skills,agents} and ~/.agents/plugins/marketplace.json (STRICTLY READ-ONLY)
  4. builtin  : optional built-in skills

Security invariants:
  - Genome NEVER writes to, modifies, or deletes anything inside `library_root` (~/.agents).
  - Plugin-contributed MCP servers start disconnected and are skipped by auto connect_all().
  - Plugin-contributed lifecycle hooks start disabled (enabled=False) and require explicit opt-in.
  - All plugin/skill installs stage atomically and enforce symlink-safe path confinement.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

from . import hooks as hooks_module, library as library_module, mcp as mcp_module

SLUG_RE = re.compile(r'^[a-z0-9][a-z0-9_-]{0,63}$')
COMMAND_LIMIT = 60_000


class ExtensionError(Exception):
    """Raised on invalid extension manifests, path escapes, or read-only library writes."""


def _slugify(raw: str) -> str:
    cleaned = re.sub(r'[^a-z0-9_-]+', '-', str(raw or '').strip().lower()).strip('-_')[:64]
    if not cleaned or not SLUG_RE.match(cleaned):
        raise ExtensionError('Invalid extension name %r (must match [a-z0-9][a-z0-9_-]{0,63})' % raw)
    return cleaned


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


def _load_json_object(path: Path) -> tuple[dict, str | None]:
    if not path.is_file():
        return {}, None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, ValueError) as exc:
        return {}, '%s: %s' % (path, exc)
    if not isinstance(data, dict):
        return {}, '%s: root must be a JSON object' % path
    return data, None


def _is_within(path: Path, root: Path) -> bool:
    try:
        resolved = path.resolve()
        root_res = root.resolve()
    except OSError:
        return False
    return resolved == root_res or root_res in resolved.parents


def _is_link_or_junction(entry: Path) -> bool:
    if entry.is_symlink():
        return True
    is_junc = getattr(os.path, 'isjunction', None)
    if is_junc is not None:
        try:
            return bool(is_junc(entry))
        except OSError:
            return False
    return False


def _assert_tree_confined(root: Path) -> None:
    """Reject any symlink or Windows NTFS junction inside `root` that resolves outside `root`."""
    root_res = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
        dp = Path(dirpath)
        for name in list(dirnames) + list(filenames):
            entry = dp / name
            try:
                if _is_link_or_junction(entry):
                    target = entry.resolve()
                    if target != root_res and root_res not in target.parents:
                        raise ExtensionError('Symlink/junction escape rejected: %s -> %s' % (entry.name, target))
            except ExtensionError:
                raise
            except OSError as exc:
                raise ExtensionError('Unreadable entry %s: %s' % (entry.name, exc)) from None


def _normalize_mcp_block(raw_mcp, *, plugin_name: str, source: str) -> dict[str, mcp_module.McpServerConfig]:
    """Normalize Genome `mcp`, Claude/Gemini `mcpServers`, or `mcp_servers` into strict McpServerConfig objects."""
    if raw_mcp is None:
        return {}
    if not isinstance(raw_mcp, dict):
        raise ExtensionError('%s: mcp configuration must be a JSON object' % source)
    servers_raw = raw_mcp.get('servers') if isinstance(raw_mcp.get('servers'), dict) else raw_mcp
    normalized_servers = {}
    for srv_name, entry in servers_raw.items():
        if not isinstance(entry, dict):
            raise ExtensionError('%s: MCP server %r must be an object' % (source, srv_name))
        copied = dict(entry)
        cmd = copied.get('command')
        args = copied.pop('args', None)
        if isinstance(cmd, str) and isinstance(args, list):
            # Support Claude/Gemini {"command": "node", "args": ["server.js"]} ONLY when command is a single executable token (no whitespace shell string)
            if not cmd.strip() or any(ch in cmd for ch in (' ', '\t', ';', '|', '&', '\n', '\r')):
                raise ExtensionError('%s: MCP server %r command must be an argv list or single executable with args list (shell strings forbidden)' % (source, srv_name))
            copied['command'] = [cmd] + list(args)
        namespaced = '%s:%s' % (plugin_name, str(srv_name).strip())
        normalized_servers[namespaced] = copied
    try:
        parsed = mcp_module.parse_mcp_config({'servers': normalized_servers}, source=source)
    except mcp_module.McpConfigError as exc:
        raise ExtensionError(str(exc)) from None
    return {
        k: replace(cfg, is_plugin=True, source='plugin:%s' % plugin_name)
        for k, cfg in parsed.items()
    }


def _normalize_hooks_block(raw_hooks, *, plugin_name: str, source: str) -> list[hooks_module.HookSpec]:
    """Normalize plugin hooks into fail-closed disabled HookSpec list with `<plugin>:<id>` namespacing."""
    if raw_hooks is None:
        return []
    if not isinstance(raw_hooks, dict):
        raise ExtensionError('%s: hooks configuration must be a JSON object' % source)
    inner = raw_hooks.get('hooks') if isinstance(raw_hooks.get('hooks'), dict) else raw_hooks
    namespaced_map = {}
    for event, entries in inner.items():
        if not isinstance(entries, list):
            raise ExtensionError('%s: hooks.%s must be a list' % (source, event))
        out_entries = []
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ExtensionError('%s: hooks.%s[%d] must be an object' % (source, event, idx))
            copied = dict(item)
            raw_id = copied.get('id') or ('%s-%d' % (event, idx + 1))
            copied['id'] = '%s:%s' % (plugin_name, str(raw_id).strip())
            copied['enabled'] = False  # Fail-closed invariant: plugin hooks always start disabled
            out_entries.append(copied)
        namespaced_map[event] = out_entries
    try:
        parsed = hooks_module.parse_hooks_config({'hooks': namespaced_map}, source=source)
    except hooks_module.HookConfigError as exc:
        raise ExtensionError(str(exc)) from None
    specs = []
    for event in hooks_module.HOOK_EVENTS:
        for spec in parsed.get(event, ()):
            specs.append(replace(spec, enabled=False))
    return specs


def parse_plugin_manifest(folder: Path, *, fallback_name: str | None = None) -> dict:
    """Parse `plugin.json`, `.claude-plugin/plugin.json`, `gemini-extension.json`, or implicit plugin layout."""
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ExtensionError('Plugin folder does not exist: %s' % folder)
    _assert_tree_confined(folder)

    manifest_path = None
    manifest_format = 'implicit'
    for rel, fmt in (
        ('plugin.json', 'genome'),
        ('.claude-plugin/plugin.json', 'claude'),
        ('gemini-extension.json', 'gemini'),
    ):
        cand = folder / rel
        if cand.is_file():
            manifest_path = cand
            manifest_format = fmt
            break

    data = {}
    raw_bytes = b''
    if manifest_path is not None:
        try:
            raw_bytes = manifest_path.read_bytes()
            data = json.loads(raw_bytes.decode('utf-8'))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ExtensionError('Invalid plugin manifest %s: %s' % (manifest_path.name, exc)) from None
        if not isinstance(data, dict):
            raise ExtensionError('Plugin manifest %s must be a JSON object' % manifest_path.name)

    name = _slugify(data.get('name') or fallback_name or folder.name)
    version = str(data.get('version') or '0.0.0')
    description = str(data.get('description') or '')

    def _safe_subdir(rel_val, default_rel):
        rel_str = str(rel_val or default_rel).strip()
        if not rel_str or Path(rel_str).is_absolute() or '..' in Path(rel_str).parts:
            raise ExtensionError('Invalid plugin subdir %r' % rel_str)
        sub = (folder / rel_str).resolve()
        if not _is_within(sub, folder):
            raise ExtensionError('Plugin subdir escapes root: %r' % rel_str)
        return sub

    skills_dir = _safe_subdir(data.get('skills_dir'), 'skills')
    agents_dir = _safe_subdir(data.get('agents_dir'), 'agents')
    commands_dir = _safe_subdir(data.get('commands_dir'), 'commands')

    # Discover MCP from manifest or `.mcp.json` / `mcp.json`
    mcp_source = None
    for key in ('mcp', 'mcpServers', 'mcp_servers'):
        if key in data:
            mcp_source = data[key]
            break
    if mcp_source is None:
        for fname in ('.mcp.json', 'mcp.json'):
            if (folder / fname).is_file():
                mdata, merr = _load_json_object(folder / fname)
                if merr:
                    raise ExtensionError(merr)
                mcp_source = mdata.get('mcpServers') or mdata
                break
    mcp_configs = _normalize_mcp_block(mcp_source, plugin_name=name, source=str(manifest_path or folder))

    # Discover hooks from manifest or `hooks/hooks.json` / `hooks.json`
    hooks_source = data.get('hooks')
    if hooks_source is None:
        for rel in ('hooks/hooks.json', 'hooks.json'):
            if (folder / rel).is_file():
                hdata, herr = _load_json_object(folder / rel)
                if herr:
                    raise ExtensionError(herr)
                hooks_source = hdata
                break
    hook_specs = _normalize_hooks_block(hooks_source, plugin_name=name, source=str(manifest_path or folder))

    # Scan artifact names for preview
    skill_names = sorted(
        p.name for p in library_module._children(skills_dir)
        if library_module._is(p, 'dir') and library_module._is(p / 'SKILL.md', 'file')
    ) if library_module._is(skills_dir, 'dir') else []
    agent_names = []
    if library_module._is(agents_dir, 'dir'):
        for p in library_module._children(agents_dir):
            if p.suffix == '.md' and library_module._is(p, 'file'):
                txt = p.read_text(encoding='utf-8', errors='replace')
                fields, _ = library_module.front_matter(txt)
                if fields.get('name') or fields.get('description'):
                    agent_names.append(fields.get('name') or p.stem)
    command_names = sorted(
        p.stem.lower() for p in library_module._children(commands_dir)
        if p.suffix == '.md' and library_module._is(p, 'file')
    ) if library_module._is(commands_dir, 'dir') else []

    digest_payload = json.dumps({
        'name': name,
        'version': version,
        'skills': skill_names,
        'agents': sorted(agent_names),
        'commands': command_names,
        'mcp': sorted(mcp_configs),
        'hooks': sorted(h.id for h in hook_specs),
        'raw_manifest': hashlib.sha256(raw_bytes).hexdigest(),
    }, sort_keys=True).encode('utf-8')

    return {
        'name': name,
        'version': version,
        'description': description,
        'format': manifest_format,
        'path': folder,
        'skills_dir': skills_dir,
        'agents_dir': agents_dir,
        'commands_dir': commands_dir,
        'skills': skill_names,
        'agents': sorted(agent_names),
        'commands': command_names,
        'mcp_servers': sorted(mcp_configs),
        'mcp_configs': mcp_configs,
        'hooks': sorted(h.id for h in hook_specs),
        'hook_specs': hook_specs,
        'manifest_digest': hashlib.sha256(digest_payload).hexdigest(),
    }


def format_manifest_preview(preview: dict, source: str, destination: Path) -> str:
    """Human-readable manifest preview shown before plugin install or update."""
    lines = [
        'Manifest preview: %s v%s (%s)' % (preview['name'], preview['version'], preview['format']),
        '  source:      %s' % source,
        '  destination: %s' % destination,
    ]
    if preview.get('description'):
        lines.append('  description: %s' % preview['description'][:120])
    lines.append('  skills (%d):      %s' % (len(preview['skills']), ', '.join(preview['skills']) or 'none'))
    lines.append('  agents (%d):      %s' % (len(preview['agents']), ', '.join(preview['agents']) or 'none'))
    lines.append('  commands (%d):    %s' % (len(preview['commands']), ', '.join(preview['commands']) or 'none'))
    lines.append('  MCP servers (%d): %s' % (len(preview['mcp_servers']), ', '.join(preview['mcp_servers']) or 'none'))
    lines.append('  hooks (%d):       %s' % (len(preview['hooks']), ', '.join(preview['hooks']) or 'none'))
    if preview['mcp_servers'] or preview['hooks']:
        lines.append('  trust policy: bundled MCP servers start disconnected; bundled hooks start disabled/paused until explicitly enabled.')
    return '\n'.join(lines)


def _is_git_url(source: str) -> bool:
    s = str(source or '').strip()
    return s.startswith(('https://', 'http://', 'ssh://', 'git@', 'git://')) or s.endswith('.git')


def _stage_source(source: str, staging_parent: Path) -> tuple[Path, str]:
    """Copy a local directory or shallow-clone a git repository into a sibling `.staging-<uuid>` folder."""
    staging_parent.mkdir(parents=True, exist_ok=True)
    staged = staging_parent / ('.staging-' + uuid.uuid4().hex[:12])
    src_str = str(source or '').strip()
    if not src_str:
        raise ExtensionError('A local path or git URL is required')

    local = Path(src_str).expanduser()
    if local.exists() and local.is_dir():
        _assert_tree_confined(local)
        try:
            shutil.copytree(local, staged, symlinks=False, ignore=shutil.ignore_patterns('.git', '__pycache__', '.venv', 'node_modules'))
        except OSError as exc:
            shutil.rmtree(staged, ignore_errors=True)
            raise ExtensionError('Could not copy source %s: %s' % (local, exc)) from None
        return staged, 'local'

    if _is_git_url(src_str):
        if not shutil.which('git'):
            raise ExtensionError('git is required to install from %s' % src_str)
        try:
            done = subprocess.run(
                ['git', 'clone', '--depth', '1', '--', src_str, str(staged)],
                shell=False,
                capture_output=True,
                timeout=90,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            shutil.rmtree(staged, ignore_errors=True)
            raise ExtensionError('git clone failed: %s' % exc) from None
        if done.returncode != 0:
            err = (done.stderr or done.stdout).decode('utf-8', 'replace').strip()[:200]
            shutil.rmtree(staged, ignore_errors=True)
            raise ExtensionError('git clone failed: %s' % (err or 'exit %d' % done.returncode))
        git_dir = staged / '.git'
        if git_dir.exists():
            shutil.rmtree(git_dir, ignore_errors=True)
        try:
            _assert_tree_confined(staged)
        except ExtensionError:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        return staged, 'git'

    raise ExtensionError('Source not found (must be an existing folder or git URL): %s' % src_str)


class ExtensionRegistry:
    """Unified 4-tier registry for skills, agents, plugin commands, plugin MCP configs, and plugin hooks.

    Exposes the full `genome.library.Library` interface so Session/CLI callers stay 100% compatible.
    """

    def __init__(self, project_root, *, user_dir=None, library_root=None, builtin_skills=None):
        self.project_root = Path(project_root).resolve()
        self.user_dir = Path(user_dir).resolve() if user_dir is not None else None
        self.library_root = Path(library_root).resolve() if library_root is not None else None
        self.root = self.library_root  # Backward-compatible attribute used by cli.py banner & commands.py
        self._builtin_skills = dict(builtin_skills or {})

        self.all_skills = {}
        self.skills = {}
        self.qualified_skills = {}
        self.all_agents = {}
        self.agents = {}
        self.qualified_agents = {}
        self.commands = {}
        self.plugins = []
        self.plugin_mcp_configs = {}
        self.plugin_hook_specs = []
        self.diagnostics = []
        self._readable_roots = set()
        self._skill_folder_map = {}
        self._disabled_skills = set()
        self._disabled_agents = set()
        self.reload()

    # ---- state files -----------------------------------------------------------------------------------------
    def _state_path(self, scope: str) -> Path:
        if scope == 'project':
            return self.project_root / '.genome' / 'extensions.json'
        if scope == 'user' and self.user_dir is not None:
            return self.user_dir / 'extensions.json'
        raise ExtensionError('Scope %r is unavailable' % scope)

    def _guard_not_library(self, target: Path) -> None:
        if self.library_root is not None and _is_within(target, self.library_root):
            raise ExtensionError('Refused: Genome never writes to the owner library (%s)' % self.library_root)

    def _load_state(self, scope: str) -> dict:
        try:
            path = self._state_path(scope)
        except ExtensionError:
            return {}
        data, err = _load_json_object(path)
        if err:
            self.diagnostics.append({'kind': 'config_error', 'scope': scope, 'message': err})
            return {}
        return data

    def _save_state(self, scope: str, data: dict) -> None:
        path = self._state_path(scope)
        self._guard_not_library(path)
        payload = dict(data)
        payload['schema_version'] = 1
        _atomic_write_json(path, payload)

    def _marketplaces_path(self) -> Path:
        base = self.user_dir if self.user_dir is not None else (self.project_root / '.genome')
        return base / 'marketplaces.json'

    # ---- scanning --------------------------------------------------------------------------------------------
    def reload(self) -> None:
        self.all_skills = {}
        self.skills = {}
        self.qualified_skills = {}
        self.all_agents = {}
        self.agents = {}
        self.qualified_agents = {}
        self.commands = {}
        self.plugins = []
        self.plugin_mcp_configs = {}
        self.plugin_hook_specs = []
        self.diagnostics = []
        self._readable_roots = set()
        self._skill_folder_map = {}
        if self.library_root and library_module._is(self.library_root, 'dir'):
            self._readable_roots.add(self.library_root)

        user_state = self._load_state('user') if self.user_dir is not None else {}
        proj_state = self._load_state('project')

        disabled_skills = set((user_state.get('skills') or {}).get('disabled') or ())
        disabled_skills |= set((proj_state.get('skills') or {}).get('disabled') or ())
        disabled_skills -= set((proj_state.get('skills') or {}).get('enabled') or ())
        self._disabled_skills = disabled_skills

        disabled_agents = set((user_state.get('agents') or {}).get('disabled') or ())
        disabled_agents |= set((proj_state.get('agents') or {}).get('disabled') or ())
        disabled_agents -= set((proj_state.get('agents') or {}).get('enabled') or ())
        self._disabled_agents = disabled_agents

        # Tier 1: Project (.genome and .agents inside project + project skill links)
        self._scan_dir(self.project_root / '.genome', tier='project')
        self._scan_dir(self.project_root / '.agents', tier='project')
        self._scan_links((proj_state.get('skills') or {}).get('links') or {}, tier='project')

        # Tier 2: User (~/.genome + user skill links)
        if self.user_dir is not None:
            self._scan_dir(self.user_dir, tier='user')
            self._scan_links((user_state.get('skills') or {}).get('links') or {}, tier='user')

        # Tier 3: Owner library (~/.agents, strictly read-only)
        if self.library_root is not None and library_module._is(self.library_root, 'dir'):
            self._scan_dir(self.library_root, tier='library')

        # Managed plugins (project scope overrides user scope)
        seen_plugin_names = set()
        for scope, state in (('project', proj_state), ('user', user_state)):
            installed = (state.get('plugins') or {}).get('installed') or {}
            if not isinstance(installed, dict):
                continue
            for pname, meta in sorted(installed.items()):
                if pname in seen_plugin_names or not isinstance(meta, dict):
                    continue
                seen_plugin_names.add(pname)
                self._load_managed_plugin(pname, meta, scope=scope)

        # Legacy read-only ~/.agents/plugins/marketplace.json
        if self.library_root is not None and library_module._is(self.library_root, 'dir'):
            self._scan_legacy_marketplace(seen_plugin_names)

        # Tier 4: Built-in skills
        for bname, binfo in sorted(self._builtin_skills.items()):
            entry = {
                'name': bname,
                'qualified_name': bname,
                'description': binfo.get('description', ''),
                'path': binfo.get('path'),
                'inline_text': binfo.get('text'),
                'plugin': None,
                'tier': 'builtin',
                'enabled': bname not in self._disabled_skills,
                'approx_tokens': max(1, len(binfo.get('text') or '') // 4),
                'warnings': [],
            }
            self.all_skills.setdefault(bname, entry)

        # Finalize active (enabled) maps
        self.skills = {k: v for k, v in self.all_skills.items() if v.get('enabled', True)}
        self.agents = {k: v for k, v in self.all_agents.items() if v.get('enabled', True)}

    def _register_skill(self, entry: dict) -> None:
        name = entry['name']
        qname = entry['qualified_name']
        if qname != name:
            self.qualified_skills[qname] = entry
        if name in self.all_skills:
            existing = self.all_skills[name]
            if existing.get('path') != entry.get('path'):
                self.diagnostics.append({
                    'kind': 'skill_collision',
                    'name': name,
                    'winner': '%s (%s)' % (existing.get('qualified_name'), existing.get('tier')),
                    'shadowed': '%s (%s)' % (qname, entry.get('tier')),
                    'message': 'Skill %r shadowed by %s; use %s explicitly' % (name, existing.get('tier'), qname),
                })
            return
        self.all_skills[name] = entry

    def _register_agent(self, entry: dict) -> None:
        name = entry['name']
        qname = entry['qualified_name']
        if qname != name:
            self.qualified_agents[qname] = entry
        if name in self.all_agents:
            existing = self.all_agents[name]
            if existing.get('path') != entry.get('path'):
                self.diagnostics.append({
                    'kind': 'agent_collision',
                    'name': name,
                    'winner': '%s (%s)' % (existing.get('qualified_name'), existing.get('tier')),
                    'shadowed': '%s (%s)' % (qname, entry.get('tier')),
                    'message': 'Agent %r shadowed by %s; use %s explicitly' % (name, existing.get('tier'), qname),
                })
            return
        self.all_agents[name] = entry

    def _scan_skill_folder(self, folder: Path, *, tier: str, plugin: str | None = None, forced_name: str | None = None, enabled_override: bool | None = None) -> None:
        skill_file = folder / 'SKILL.md'
        text = self._read_file(skill_file)
        if text is None:
            return
        fields, _, warnings = library_module.front_matter_with_warnings(text)
        raw_name = forced_name or fields.get('name') or folder.name
        if not isinstance(raw_name, str) or not raw_name.strip() or any(ch in raw_name for ch in ('/', '\\', '\x00')) or raw_name.strip() in ('.', '..'):
            self.diagnostics.append({'kind': 'invalid_skill_name', 'path': str(skill_file), 'message': 'Invalid skill name %r in %s' % (raw_name, skill_file)})
            return
        name = raw_name.strip()
        qname = ('%s:%s' % (plugin, name)) if plugin else name
        if warnings:
            for w in warnings:
                self.diagnostics.append({'kind': 'frontmatter_warning', 'path': str(skill_file), 'message': '%s: %s' % (name, w)})
        enabled = (name not in self._disabled_skills and qname not in self._disabled_skills)
        if enabled_override is False:
            enabled = False
        entry = {
            'name': name,
            'qualified_name': qname,
            'description': fields.get('description', ''),
            'path': skill_file,
            'plugin': plugin,
            'tier': tier,
            'enabled': enabled,
            'approx_tokens': max(1, len(text) // 4),
            'warnings': list(warnings),
        }
        try:
            resolved_folder = folder.resolve()
            self._readable_roots.add(resolved_folder)
            self._skill_folder_map.setdefault(name, resolved_folder)
            self._skill_folder_map[qname] = resolved_folder
        except OSError:
            pass
        self._register_skill(entry)

    def _scan_links(self, links: dict, *, tier: str) -> None:
        if not isinstance(links, dict):
            return
        for name, raw_path in sorted(links.items()):
            folder = Path(str(raw_path)).expanduser()
            if not library_module._is(folder, 'dir') or not library_module._is(folder / 'SKILL.md', 'file'):
                self.diagnostics.append({'kind': 'broken_link', 'name': name, 'message': 'Linked skill %r missing at %s' % (name, raw_path)})
                continue
            self._scan_skill_folder(folder, tier=tier, forced_name=name)

    def _scan_dir(self, base: Path, *, tier: str, plugin: str | None = None, enabled_override: bool | None = None) -> None:
        if not library_module._is(base, 'dir'):
            return
        skills_dir = base / 'skills'
        agents_dir = base / 'agents'
        if library_module._is(skills_dir, 'dir'):
            for folder in (p for p in library_module._children(skills_dir) if library_module._is(p, 'dir')):
                self._scan_skill_folder(folder, tier=tier, plugin=plugin, enabled_override=enabled_override)
        if library_module._is(agents_dir, 'dir'):
            for path in (p for p in library_module._children(agents_dir) if p.suffix == '.md' and library_module._is(p, 'file')):
                text = self._read_file(path)
                if text is None:
                    continue
                fields, _, warnings = library_module.front_matter_with_warnings(text)
                if not fields.get('name') and not fields.get('description'):
                    continue
                name = fields.get('name') or path.stem
                qname = ('%s:%s' % (plugin, name)) if plugin else name
                if warnings:
                    for w in warnings:
                        self.diagnostics.append({'kind': 'frontmatter_warning', 'path': str(path), 'message': '%s: %s' % (name, w)})
                wanted = [t.strip().lower() for t in fields.get('tools', '').split(',') if t.strip()]
                enabled = (name not in self._disabled_agents and qname not in self._disabled_agents)
                if enabled_override is False:
                    enabled = False
                entry = {
                    'name': name,
                    'qualified_name': qname,
                    'description': fields.get('description', ''),
                    'path': path,
                    'declared_tools': wanted,
                    'plugin': plugin,
                    'tier': tier,
                    'enabled': enabled,
                    'approx_tokens': max(1, len(text) // 4),
                    'warnings': list(warnings),
                }
                try:
                    self._readable_roots.add(path.parent.resolve())
                except OSError:
                    pass
                self._register_agent(entry)

    def _scan_plugin_commands(self, commands_dir: Path, *, plugin_name: str) -> None:
        if not library_module._is(commands_dir, 'dir'):
            return
        for path in library_module._children(commands_dir):
            if path.suffix != '.md' or not library_module._is(path, 'file'):
                continue
            text = self._read_file(path)
            if text is None:
                continue
            if len(text) > COMMAND_LIMIT:
                text = text[:COMMAND_LIMIT]
            fields, body = library_module.front_matter(text)
            stem = path.stem.lower()
            qname = '%s:%s' % (plugin_name, stem)
            rec = {'name': stem, 'qualified_name': qname, 'description': fields.get('description', ''), 'body': body, 'path': path, 'plugin': plugin_name}
            self.commands[qname] = rec
            if stem in self.commands:
                self.diagnostics.append({
                    'kind': 'command_collision',
                    'name': stem,
                    'message': 'Plugin command /%s shadowed; use /%s explicitly' % (stem, qname),
                })
            else:
                self.commands[stem] = rec

    def _expected_plugins_root(self, scope: str) -> Path | None:
        if scope == 'project':
            return (self.project_root / '.genome' / 'plugins').resolve()
        if scope == 'user' and self.user_dir is not None:
            return (self.user_dir / 'plugins').resolve()
        return None

    def _confined_plugin_dir(self, raw_path, scope: str) -> Path | None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return None
        root = self._expected_plugins_root(scope)
        if root is None:
            return None
        try:
            cand = Path(raw_path).expanduser().resolve()
        except OSError:
            return None
        if cand == root or root not in cand.parents:
            return None
        return cand

    def _load_managed_plugin(self, name: str, meta: dict, *, scope: str) -> None:
        enabled = bool(meta.get('enabled', True))
        folder = self._confined_plugin_dir(meta.get('path'), scope)
        if folder is None:
            self.diagnostics.append({'kind': 'unconfined_plugin_path', 'name': name, 'message': 'Rejected plugin %r with path outside %s plugins folder' % (name, scope)})
            self.plugins.append({
                'name': name, 'version': meta.get('version', '0.0.0'), 'description': '',
                'path': str(meta.get('path') or ''), 'present': False, 'enabled': False, 'scope': scope,
                'source': meta.get('source', ''), 'source_type': meta.get('source_type', 'local'),
                'error': 'path outside managed plugins directory',
                'skills': [], 'agents': [], 'commands': [], 'mcp_servers': [], 'hooks': [], 'managed': True,
            })
            return
        if not library_module._is(folder, 'dir'):
            self.diagnostics.append({'kind': 'missing_plugin', 'name': name, 'message': 'Installed plugin %r missing at %s' % (name, folder)})
            self.plugins.append({
                'name': name, 'version': meta.get('version', '0.0.0'), 'description': '',
                'path': str(folder), 'present': False, 'enabled': enabled, 'scope': scope,
                'source': meta.get('source', ''), 'source_type': meta.get('source_type', 'local'),
                'skills': [], 'agents': [], 'commands': [], 'mcp_servers': [], 'hooks': [], 'managed': True,
            })
            return
        try:
            manifest = parse_plugin_manifest(folder, fallback_name=name)
        except ExtensionError as exc:
            self.diagnostics.append({'kind': 'plugin_error', 'name': name, 'message': str(exc)})
            self.plugins.append({
                'name': name, 'version': meta.get('version', '0.0.0'), 'description': '',
                'path': str(folder), 'present': False, 'enabled': False, 'scope': scope,
                'source': meta.get('source', ''), 'source_type': meta.get('source_type', 'local'),
                'error': str(exc), 'skills': [], 'agents': [], 'commands': [], 'mcp_servers': [], 'hooks': [], 'managed': True,
            })
            return

        self.plugins.append({
            'name': manifest['name'],
            'version': manifest['version'],
            'description': manifest['description'],
            'format': manifest['format'],
            'path': str(folder),
            'present': True,
            'enabled': enabled,
            'scope': scope,
            'source': meta.get('source', str(folder)),
            'source_type': meta.get('source_type', 'local'),
            'skills': list(manifest['skills']),
            'agents': list(manifest['agents']),
            'commands': list(manifest['commands']),
            'mcp_servers': list(manifest['mcp_servers']),
            'hooks': list(manifest['hooks']),
            'manifest_digest': manifest['manifest_digest'],
            'managed': True,
        })
        if not enabled:
            return
        try:
            self._readable_roots.add(folder.resolve())
        except OSError:
            pass
        if library_module._is(manifest['skills_dir'], 'dir'):
            for sf in (p for p in library_module._children(manifest['skills_dir']) if library_module._is(p, 'dir')):
                self._scan_skill_folder(sf, tier='plugin', plugin=manifest['name'])
        if library_module._is(manifest['agents_dir'], 'dir'):
            # Reuse _scan_dir on a synthetic parent only if standard; otherwise scan agents directly
            self._scan_agents_dir(manifest['agents_dir'], tier='plugin', plugin=manifest['name'])
        self._scan_plugin_commands(manifest['commands_dir'], plugin_name=manifest['name'])
        self.plugin_mcp_configs.update(manifest['mcp_configs'])
        self.plugin_hook_specs.extend(manifest['hook_specs'])

    def _scan_agents_dir(self, agents_dir: Path, *, tier: str, plugin: str | None = None) -> None:
        if not library_module._is(agents_dir, 'dir'):
            return
        for path in (p for p in library_module._children(agents_dir) if p.suffix == '.md' and library_module._is(p, 'file')):
            text = self._read_file(path)
            if text is None:
                continue
            fields, _, warnings = library_module.front_matter_with_warnings(text)
            if not fields.get('name') and not fields.get('description'):
                continue
            name = fields.get('name') or path.stem
            qname = ('%s:%s' % (plugin, name)) if plugin else name
            wanted = [t.strip().lower() for t in fields.get('tools', '').split(',') if t.strip()]
            enabled = (name not in self._disabled_agents and qname not in self._disabled_agents)
            self._register_agent({
                'name': name,
                'qualified_name': qname,
                'description': fields.get('description', ''),
                'path': path,
                'declared_tools': wanted,
                'plugin': plugin,
                'tier': tier,
                'enabled': enabled,
                'approx_tokens': max(1, len(text) // 4),
                'warnings': list(warnings),
            })

    def _scan_legacy_marketplace(self, seen_plugin_names: set) -> None:
        mp = self.library_root / 'plugins' / 'marketplace.json'
        text = self._read_file(mp)
        if text is None:
            return
        try:
            listed = json.loads(text).get('plugins', [])
        except (ValueError, AttributeError):
            return
        for entry in listed if isinstance(listed, list) else []:
            if not isinstance(entry, dict) or not entry.get('name'):
                continue
            pname = str(entry['name'])
            if pname in seen_plugin_names:
                continue
            relative = (entry.get('source') or {}).get('path') if isinstance(entry.get('source'), dict) else None
            folder = None
            if isinstance(relative, str):
                try:
                    cand = (self.library_root / relative).resolve()
                    if cand == self.library_root or self.library_root in cand.parents:
                        folder = cand
                except OSError:
                    folder = None
            present = bool(folder and library_module._is(folder, 'dir'))
            if not present:
                self.diagnostics.append({'kind': 'missing_plugin', 'name': pname, 'message': 'Library plugin %r folder %s is missing' % (pname, relative)})
            self.plugins.append({
                'name': pname, 'version': '0.0.0', 'description': str(entry.get('description') or ''),
                'path': relative, 'present': present, 'enabled': present, 'scope': 'library',
                'skills': [], 'agents': [], 'commands': [], 'mcp_servers': [], 'hooks': [], 'managed': False,
            })
            if present:
                self._scan_dir(folder, tier='library', plugin=pname)

    @staticmethod
    def _read_file(path: Path) -> str | None:
        try:
            return path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            return None

    # ---- Library-compatible API ------------------------------------------------------------------------------
    def __bool__(self):
        return bool(self.skills or self.agents)

    def resolve_skill(self, name: str, *, include_disabled: bool = False) -> dict | None:
        pool_main = self.all_skills if include_disabled else self.skills
        if name in pool_main:
            return pool_main[name]
        if name in self.qualified_skills:
            entry = self.qualified_skills[name]
            if include_disabled or entry.get('enabled', True):
                return entry
        return None

    def resolve_agent(self, name: str, *, include_disabled: bool = False) -> dict | None:
        pool_main = self.all_agents if include_disabled else self.agents
        if name in pool_main:
            return pool_main[name]
        if name in self.qualified_agents:
            entry = self.qualified_agents[name]
            if include_disabled or entry.get('enabled', True):
                return entry
        return None

    def read(self, relative: str) -> str:
        text = str(relative).replace('\\', '/').strip()
        for prefix in ('~/.claude/', '~/.agents/', '.claude/', '.agents/'):
            if text.startswith(prefix):
                text = text[len(prefix):]
        rel = Path(text.lstrip('/'))
        if rel.is_absolute() or rel.drive or '..' in rel.parts:
            return 'REFUSED: that path is outside the library folder'

        # Support `<skill_name>/<subpath>` and `skills/<skill_name>/<subpath>` across all 4 tiers
        parts = rel.parts
        skill_candidates = []
        if len(parts) >= 2 and parts[0] == 'skills' and parts[1] in self._skill_folder_map:
            skill_candidates.append((self._skill_folder_map[parts[1]], Path(*parts[2:]) if len(parts) > 2 else Path('.')))
        elif len(parts) >= 1 and parts[0] in self._skill_folder_map:
            skill_candidates.append((self._skill_folder_map[parts[0]], Path(*parts[1:]) if len(parts) > 1 else Path('.')))
        for base, sub_rel in skill_candidates:
            try:
                target = (base / sub_rel).resolve()
            except OSError:
                continue
            if target != base and base not in target.parents:
                continue
            if library_module._is(target, 'dir'):
                return '\n'.join(p.name + ('/' if library_module._is(p, 'dir') else '') for p in library_module._children(target)[:300]) or '(empty)'
            content = self._read_file(target)
            if content is not None:
                return content if len(content) <= library_module.READ_LIMIT else content[:library_module.READ_LIMIT] + '\n... (cut off)'

        bases = []
        if self.library_root and library_module._is(self.library_root, 'dir'):
            bases.append(self.library_root)
        bases.extend(sorted(self._readable_roots))
        if not bases:
            return 'REFUSED: no library folder is set'
        for base in bases:
            lexical = Path(os.path.normpath(str(base / rel)))
            if lexical != base and base not in lexical.parents:
                continue
            try:
                target = (base / rel).resolve()
            except OSError:
                continue
            if not any(target == r or r in target.parents for r in self._readable_roots):
                continue
            if library_module._is(target, 'dir'):
                return '\n'.join(p.name + ('/' if library_module._is(p, 'dir') else '') for p in library_module._children(target)[:300]) or '(empty)'
            content = self._read_file(target)
            if content is not None:
                return content if len(content) <= library_module.READ_LIMIT else content[:library_module.READ_LIMIT] + '\n... (cut off)'
        return 'REFUSED: there is no file at that path in the library'

    def skill_files(self, skill: dict) -> list[str]:
        """List companion files inside a skill folder using paths readable via `read_library`."""
        if skill.get('inline_text') is not None or not skill.get('path'):
            return []
        folder = skill['path'].parent
        if self.library_root and _is_within(folder, self.library_root):
            try:
                return sorted(p.relative_to(self.library_root).as_posix() for p in folder.rglob('*') if p.name != 'SKILL.md' and library_module._is(p, 'file'))[:40]
            except OSError:
                return []
        prefix = skill.get('qualified_name') or skill['name']
        try:
            return sorted(prefix + '/' + p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.name != 'SKILL.md' and library_module._is(p, 'file'))[:40]
        except OSError:
            return []

    def skill_text(self, name: str) -> str:
        skill = self.resolve_skill(name, include_disabled=False)
        if not skill:
            disabled = self.resolve_skill(name, include_disabled=True)
            if disabled and not disabled.get('enabled', True):
                return 'REFUSED: skill %r is currently disabled. Use /skills enable %s.' % (name, name)
            return 'REFUSED: there is no skill named %r. Known skills: %s' % (name, ', '.join(sorted(self.skills)) or 'none')
        if skill.get('inline_text') is not None:
            return skill['inline_text']
        others = self.skill_files(skill)
        text = self._read_file(skill['path']) or ''
        if len(text) > library_module.READ_LIMIT:
            text = text[:library_module.READ_LIMIT] + '\n... (cut off)'
        return text + ('\n\n[Other files in this skill, readable with read_library: %s]' % ', '.join(others) if others else '')

    def agent(self, name: str) -> dict | None:
        entry = self.resolve_agent(name, include_disabled=False)
        if not entry:
            return None
        _, body = library_module.front_matter(self._read_file(entry['path']) or '')
        allowed = None
        if entry['declared_tools']:
            allowed = sorted({tool for declared in entry['declared_tools'] for tool in library_module.TOOL_MAP.get(declared, [])})
        return {'name': name, 'instructions': body, 'allowed_tools': allowed}

    def catalog(self, limit: int = 110) -> str:
        def lines(items):
            out = []
            for i in sorted(items.values(), key=lambda x: x['name']):
                desc = ' '.join((i['description'] or 'no description').split())[:limit]
                out.append('- %s: %s' % (i['name'], desc))
            return out
        parts = []
        if self.skills:
            parts.append('Skills available (call use_skill with the name to load full instructions before doing that kind of work):\n' + '\n'.join(lines(self.skills)))
        if self.agents:
            parts.append('Specialist agents available (call run_agent with the name and a task; it works in this project and reports back):\n' + '\n'.join(lines(self.agents)))
        return '\n\n'.join(parts)

    def candidate_metadata(self, limit: int = 8, query: str = '') -> tuple[tuple[str, str], ...]:
        return library_module.rank_candidates(self.skills, self.agents, query, limit)

    # ---- skill mutations -------------------------------------------------------------------------------------
    def set_skill_enabled(self, name: str, enabled: bool, *, scope: str = 'project') -> dict:
        entry = self.resolve_skill(name, include_disabled=True)
        if entry is None:
            raise ExtensionError('No skill named %r' % name)
        state = self._load_state(scope)
        skills_cfg = dict(state.get('skills') or {})
        disabled = set(skills_cfg.get('disabled') or ())
        enabled_ov = set(skills_cfg.get('enabled') or ())
        if enabled:
            disabled.discard(name)
            if scope == 'project':
                enabled_ov.add(name)
        else:
            enabled_ov.discard(name)
            disabled.add(name)
        skills_cfg['disabled'] = sorted(disabled)
        if enabled_ov:
            skills_cfg['enabled'] = sorted(enabled_ov)
        else:
            skills_cfg.pop('enabled', None)
        state['skills'] = skills_cfg
        self._save_state(scope, state)
        self.reload()
        return self.resolve_skill(name, include_disabled=True)

    def install_skill(self, source: str, *, scope: str = 'user') -> dict:
        target_root = (self.project_root / '.genome' / 'skills') if scope == 'project' else ((self.user_dir / 'skills') if self.user_dir else None)
        if target_root is None:
            raise ExtensionError('User scope directory is not configured')
        self._guard_not_library(target_root)
        staged, _ = _stage_source(source, target_root)
        try:
            skill_md = staged / 'SKILL.md'
            if not skill_md.is_file():
                raise ExtensionError('Source does not contain a SKILL.md file: %s' % source)
            fields, _ = library_module.front_matter(skill_md.read_text(encoding='utf-8', errors='replace'))
            name = _slugify(fields.get('name') or Path(source).stem)
            dest = target_root / name
            self._guard_not_library(dest)
            if dest.exists():
                backup = target_root / ('.backup-' + uuid.uuid4().hex[:8])
                os.replace(dest, backup)
                try:
                    os.replace(staged, dest)
                except BaseException:
                    os.replace(backup, dest)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            else:
                os.replace(staged, dest)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        self.reload()
        return self.resolve_skill(name, include_disabled=True)

    def link_skill(self, path: str, *, scope: str = 'project') -> dict:
        folder = Path(path).expanduser().resolve()
        if not folder.is_dir() or not (folder / 'SKILL.md').is_file():
            raise ExtensionError('Skill link target must be a directory containing SKILL.md: %s' % folder)
        _assert_tree_confined(folder)
        fields, _ = library_module.front_matter((folder / 'SKILL.md').read_text(encoding='utf-8', errors='replace'))
        name = _slugify(fields.get('name') or folder.name)
        state = self._load_state(scope)
        skills_cfg = dict(state.get('skills') or {})
        links = dict(skills_cfg.get('links') or {})
        links[name] = str(folder)
        skills_cfg['links'] = links
        state['skills'] = skills_cfg
        self._save_state(scope, state)
        self.reload()
        return self.resolve_skill(name, include_disabled=True)

    def uninstall_skill(self, name: str, *, scope: str | None = None) -> bool:
        entry = self.resolve_skill(name, include_disabled=True)
        if entry is None:
            raise ExtensionError('No skill named %r' % name)
        if entry.get('tier') == 'library' or (entry.get('path') and self.library_root and _is_within(entry['path'], self.library_root)):
            raise ExtensionError('Refused: skill %r belongs to the read-only owner library (~/.agents). Use /skills disable %s instead.' % (name, name))
        if entry.get('tier') == 'plugin':
            raise ExtensionError('Skill %r is provided by plugin %r. Uninstall or disable the plugin instead.' % (name, entry.get('plugin')))

        scopes = (scope,) if scope else ('project', 'user')
        removed = False
        for sc in scopes:
            try:
                state = self._load_state(sc)
            except ExtensionError:
                continue
            links = dict((state.get('skills') or {}).get('links') or {})
            if name in links:
                links.pop(name, None)
                skills_cfg = dict(state.get('skills') or {})
                skills_cfg['links'] = links
                state['skills'] = skills_cfg
                self._save_state(sc, state)
                removed = True
            skills_root = (self.project_root / '.genome' / 'skills') if sc == 'project' else ((self.user_dir / 'skills') if self.user_dir else None)
            if skills_root is not None and SLUG_RE.match(name.lower()):
                try:
                    root_res = skills_root.resolve()
                    base = (skills_root / name).resolve()
                except OSError:
                    base = None
                if base is not None and base != root_res and root_res in base.parents and base.is_dir():
                    self._guard_not_library(base)
                    shutil.rmtree(base)
                    removed = True
        if not removed:
            raise ExtensionError('Skill %r is not managed by Genome' % name)
        self.reload()
        return True

    # ---- plugin mutations ------------------------------------------------------------------------------------
    def install_plugin(self, source: str, *, scope: str = 'user', confirm_fn=None, enabled: bool = True) -> dict | None:
        target_root = (self.project_root / '.genome' / 'plugins') if scope == 'project' else ((self.user_dir / 'plugins') if self.user_dir else None)
        if target_root is None:
            raise ExtensionError('User scope directory is not configured')
        self._guard_not_library(target_root)

        staged, src_type = _stage_source(source, target_root)
        try:
            manifest = parse_plugin_manifest(staged)
            dest = target_root / manifest['name']
            self._guard_not_library(dest)
            preview = {
                'name': manifest['name'],
                'version': manifest['version'],
                'description': manifest['description'],
                'format': manifest['format'],
                'skills': manifest['skills'],
                'agents': manifest['agents'],
                'commands': manifest['commands'],
                'mcp_servers': manifest['mcp_servers'],
                'mcp_configs': manifest['mcp_configs'],
                'hooks': manifest['hooks'],
                'hook_specs': manifest['hook_specs'],
                'manifest_digest': manifest['manifest_digest'],
                'destination': str(dest),
                'source': str(source),
            }
            if confirm_fn is not None and not confirm_fn(preview):
                shutil.rmtree(staged, ignore_errors=True)
                return None

            if dest.exists():
                backup = target_root / ('.backup-' + uuid.uuid4().hex[:8])
                os.replace(dest, backup)
                try:
                    os.replace(staged, dest)
                except BaseException:
                    os.replace(backup, dest)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            else:
                os.replace(staged, dest)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise

        state = self._load_state(scope)
        plugins_cfg = dict(state.get('plugins') or {})
        installed = dict(plugins_cfg.get('installed') or {})
        installed[manifest['name']] = {
            'path': str(dest),
            'source': str(Path(source).expanduser().resolve()) if src_type == 'local' else str(source),
            'source_type': src_type,
            'version': manifest['version'],
            'enabled': bool(enabled),
            'installed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'manifest_digest': manifest['manifest_digest'],
        }
        plugins_cfg['installed'] = installed
        state['plugins'] = plugins_cfg
        self._save_state(scope, state)
        self.reload()
        return next((p for p in self.plugins if p['name'] == manifest['name']), preview)

    def _find_managed_plugin(self, name: str) -> tuple[str, dict] | None:
        for sc in ('project', 'user'):
            state = self._load_state(sc)
            installed = (state.get('plugins') or {}).get('installed') or {}
            if name in installed and isinstance(installed[name], dict):
                return sc, installed[name]
        return None

    def set_plugin_enabled(self, name: str, enabled: bool) -> dict:
        found = self._find_managed_plugin(name)
        if found is None:
            raise ExtensionError('No managed plugin named %r' % name)
        scope, meta = found
        state = self._load_state(scope)
        state['plugins']['installed'][name]['enabled'] = bool(enabled)
        self._save_state(scope, state)
        self.reload()
        return next(p for p in self.plugins if p['name'] == name)

    def update_plugin(self, name: str | None = None, *, confirm_fn=None):
        if name is None:
            results = []
            for p in list(self.plugins):
                if p.get('managed'):
                    res = self.update_plugin(p['name'], confirm_fn=confirm_fn)
                    if res is not None:
                        results.append(res)
            return results
        found = self._find_managed_plugin(name)
        if found is None:
            raise ExtensionError('No managed plugin named %r' % name)
        scope, meta = found
        source = meta.get('source')
        if not source:
            raise ExtensionError('Plugin %r has no recorded source to update from' % name)
        return self.install_plugin(source, scope=scope, confirm_fn=confirm_fn, enabled=bool(meta.get('enabled', True)))

    def uninstall_plugin(self, name: str, *, scope: str | None = None) -> bool:
        scopes = (scope,) if scope else ('project', 'user')
        for sc in scopes:
            try:
                state = self._load_state(sc)
            except ExtensionError:
                continue
            installed = dict((state.get('plugins') or {}).get('installed') or {})
            if name not in installed:
                continue
            meta = installed.pop(name)
            folder = self._confined_plugin_dir(meta.get('path'), sc)
            if folder is not None and folder.is_dir():
                self._guard_not_library(folder)
                shutil.rmtree(folder)
            state.setdefault('plugins', {})['installed'] = installed
            self._save_state(sc, state)
            self.reload()
            return True
        raise ExtensionError('No managed plugin named %r (plugins in ~/.agents are read-only)' % name)

    # ---- marketplaces ----------------------------------------------------------------------------------------
    def marketplace_list(self) -> dict:
        data, err = _load_json_object(self._marketplaces_path())
        if err:
            self.diagnostics.append({'kind': 'config_error', 'message': err})
        catalogs = dict(data.get('marketplaces') or {})
        if self.library_root and (self.library_root / 'plugins' / 'marketplace.json').is_file():
            catalogs.setdefault('library', {'source': str(self.library_root / 'plugins' / 'marketplace.json'), 'type': 'library', 'readonly': True})
        return catalogs

    def marketplace_add(self, name: str, source: str) -> dict:
        slug = _slugify(name)
        src_str = str(source or '').strip()
        if not src_str:
            raise ExtensionError('Marketplace source path or git URL is required')
        path = self._marketplaces_path()
        self._guard_not_library(path)
        data, _ = _load_json_object(path)
        mps = dict(data.get('marketplaces') or {})
        entry = {'source': src_str, 'type': 'git' if _is_git_url(src_str) else 'local', 'added_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        mps[slug] = entry
        _atomic_write_json(path, {'schema_version': 1, 'marketplaces': mps})
        return entry

    def marketplace_remove(self, name: str) -> bool:
        path = self._marketplaces_path()
        data, _ = _load_json_object(path)
        mps = dict(data.get('marketplaces') or {})
        if name not in mps:
            return False
        mps.pop(name)
        _atomic_write_json(path, {'schema_version': 1, 'marketplaces': mps})
        return True

    def marketplace_browse(self, name: str | None = None) -> list[dict]:
        catalogs = self.marketplace_list()
        targets = {name: catalogs[name]} if name else catalogs
        if name and name not in catalogs:
            raise ExtensionError('Unknown marketplace %r' % name)
        entries = []
        for mp_name, meta in sorted(targets.items()):
            raw_src = str(meta.get('source') or '').strip()
            staged_tmp = None
            try:
                if meta.get('type') == 'git' or _is_git_url(raw_src):
                    stage_parent = self._marketplaces_path().parent
                    staged_tmp, _ = _stage_source(raw_src, stage_parent)
                    json_file = staged_tmp / 'marketplace.json'
                    if not json_file.is_file():
                        json_file = staged_tmp / 'plugins' / 'marketplace.json'
                else:
                    src = Path(raw_src).expanduser()
                    json_file = src / 'marketplace.json' if src.is_dir() else src
                if not json_file.is_file():
                    continue
                data, err = _load_json_object(json_file)
                if err:
                    continue
                for item in data.get('plugins') or []:
                    if isinstance(item, dict) and item.get('name'):
                        src_obj = item.get('source')
                        src_path = src_obj.get('path') if isinstance(src_obj, dict) else (src_obj if isinstance(src_obj, str) else '')
                        entries.append({
                            'marketplace': mp_name,
                            'name': str(item['name']),
                            'description': str(item.get('description') or ''),
                            'source': src_path or '',
                        })
            finally:
                if staged_tmp is not None:
                    shutil.rmtree(staged_tmp, ignore_errors=True)
        return entries
