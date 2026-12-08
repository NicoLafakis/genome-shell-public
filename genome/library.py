"""The owner's shared library of skills, agents and plugins (by default the `.agents` folder in their home directory).

Read only. Genome never writes here. Layout understood:
  skills/<name>/SKILL.md        front matter: name, description
  agents/<name>.md              front matter: name, description, tools; the body is the agent's instructions
  plugins/marketplace.json      {"plugins": [{"name", "source": {"path"}}]}; a plugin folder may hold its own skills/ and agents/
"""
import json
import os
import re
from pathlib import Path

READ_LIMIT = 60_000
TOOL_MAP = {'read': ['read_file'], 'glob': ['list_files'], 'ls': ['list_files'], 'grep': ['search_text'], 'bash': ['run_command'],
            'write': ['write_file'], 'edit': ['edit_file'], 'multiedit': ['edit_file']}


def default_root():
    override = os.environ.get('GENOME_LIBRARY')
    if override is not None:
        return Path(override) if override.strip() else None
    candidate = Path.home() / '.agents'
    return candidate if _is(candidate, 'dir') else None


def _is(path, kind):
    """is_dir / is_file that treat an unreadable entry (a broken link, a folder that is offline) as absent."""
    try:
        return path.is_dir() if kind == 'dir' else path.is_file()
    except OSError:
        return False


def _children(folder):
    try:
        return sorted(folder.iterdir())
    except OSError:
        return []


FRONTMATTER_LIMIT = 16_384


def _strip_quotes(value):
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
        return value[1:-1]
    return value


def _fold_yaml_lines(lines):
    """Fold YAML `>` block lines: adjacent non-empty lines join with spaces; blank lines separate paragraphs."""
    paragraphs, current = [], []
    for line in lines:
        if not line.strip():
            if current:
                paragraphs.append(' '.join(current))
                current = []
        else:
            current.append(line.strip())
    if current:
        paragraphs.append(' '.join(current))
    return '\n\n'.join(paragraphs)


def front_matter_with_warnings(text):
    """({key: value}, body, warnings). Pure-stdlib YAML frontmatter parser supporting multiline `|`/`>` blocks and lists."""
    warnings = []
    if not text.startswith('---'):
        return {}, text, warnings
    first_nl = text.find('\n')
    if first_nl < 0:
        return {}, text, ['Unclosed YAML frontmatter header']
    if text[3:first_nl].strip():
        return {}, text, warnings
    search_slice = text[:FRONTMATTER_LIMIT]
    end = -1
    pos = first_nl + 1
    for line in search_slice[first_nl + 1:].splitlines(keepends=True):
        if line.strip() == '---':
            end = pos
            break
        pos += len(line)
    if end < 0:
        warnings.append('Unclosed YAML frontmatter header (or exceeds %d-char limit)' % FRONTMATTER_LIMIT)
        return {}, text, warnings

    header = text[first_nl + 1:end]
    body_start = end + len(text[end:].splitlines(keepends=True)[0])
    body = text[body_start:].lstrip('\n')
    fields = {}
    lines = header.splitlines()
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        idx += 1
        stripped = raw.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if raw.startswith((' ', '\t', '-')):
            continue
        key, colon, value = raw.partition(':')
        if not colon or not key.strip():
            warnings.append('Malformed frontmatter line: %r' % raw[:60])
            continue
        k = key.strip().lower()
        v = value.strip()

        # YAML block scalar (`|`, `|-`, `|+`, `>`, `>-`, `>+`)
        if v in ('|', '|-', '|+', '>', '>-', '>+'):
            block = []
            while idx < len(lines):
                nxt = lines[idx]
                if nxt.strip() == '' or nxt.startswith((' ', '\t')):
                    block.append(nxt)
                    idx += 1
                else:
                    break
            non_empty = [ln for ln in block if ln.strip()]
            min_indent = min((len(ln) - len(ln.lstrip(' \t')) for ln in non_empty), default=0)
            dedented = [ln[min_indent:] if len(ln) >= min_indent else '' for ln in block]
            while dedented and not dedented[-1].strip():
                dedented.pop()
            if v.startswith('>'):
                fields[k] = _fold_yaml_lines(dedented)
            else:
                fields[k] = '\n'.join(dedented)
            continue

        # Inline bracket list: `tags: [a, b]`
        if v.startswith('[') and v.endswith(']'):
            items = [_strip_quotes(item.strip()) for item in v[1:-1].split(',') if item.strip()]
            fields[k] = ', '.join(items)
            continue

        # Empty value followed by indented YAML list (`- item`) or indented continuation
        if not v:
            sub_list, sub_lines = [], []
            while idx < len(lines):
                nxt = lines[idx]
                if not nxt.strip():
                    sub_lines.append('')
                    idx += 1
                elif nxt.startswith((' ', '\t')):
                    ns = nxt.strip()
                    if ns.startswith('- '):
                        sub_list.append(_strip_quotes(ns[2:].strip()))
                    else:
                        sub_lines.append(ns)
                    idx += 1
                else:
                    break
            if sub_list:
                fields[k] = ', '.join(sub_list)
            elif sub_lines:
                fields[k] = _fold_yaml_lines(sub_lines)
            else:
                fields[k] = ''
            continue

        # Standard single-line scalar (with optional indented continuation lines if unquoted)
        cleaned = _strip_quotes(v)
        cont = []
        while idx < len(lines):
            nxt = lines[idx]
            if nxt.startswith((' ', '\t')) and nxt.strip() and not nxt.strip().startswith('- '):
                cont.append(nxt.strip())
                idx += 1
            else:
                break
        fields[k] = ' '.join([cleaned] + cont) if cont else cleaned
    return fields, body, warnings


def front_matter(text):
    """({key: value}, body). Supports single-line values, multiline YAML `|`/`>` blocks, and simple lists."""
    fields, body, _ = front_matter_with_warnings(text)
    return fields, body


class Library:
    def __init__(self, root=None):
        self.root = Path(root).resolve() if root else None
        self.skills, self.agents, self.plugins = {}, {}, []
        self._skill_roots = set()
        if self.root and _is(self.root, 'dir'):
            self._scan(self.root)
            self._plugins()

    def _read(self, path):
        try:
            return path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            return None

    def _scan(self, base, plugin=None):
        skills, agents = base / 'skills', base / 'agents'
        if _is(skills, 'dir'):
            for folder in (p for p in _children(skills) if _is(p, 'dir')):
                text = self._read(folder / 'SKILL.md')
                if text is None:
                    continue
                fields, _ = front_matter(text)
                name = fields.get('name') or folder.name
                self.skills.setdefault(name, {'name': name, 'description': fields.get('description', ''),
                                              'path': folder / 'SKILL.md', 'plugin': plugin})
                try:
                    self._skill_roots.add(folder.resolve())
                except OSError:
                    pass
        if _is(agents, 'dir'):
            for path in (p for p in _children(agents) if p.suffix == '.md' and _is(p, 'file')):
                text = self._read(path)
                if text is None:
                    continue
                fields, body = front_matter(text)
                if not fields.get('name') and not fields.get('description'):
                    continue                                  # a plain document, not an agent definition
                name = fields.get('name') or path.stem
                wanted = [t.strip().lower() for t in fields.get('tools', '').split(',') if t.strip()]
                self.agents.setdefault(name, {'name': name, 'description': fields.get('description', ''), 'path': path,
                                              'declared_tools': wanted, 'plugin': plugin})

    def _plugins(self):
        text = self._read(self.root / 'plugins' / 'marketplace.json')
        if text is None:
            return
        try:
            listed = json.loads(text).get('plugins', [])
        except (ValueError, AttributeError):
            return
        for entry in listed if isinstance(listed, list) else []:
            if not isinstance(entry, dict) or not entry.get('name'):
                continue
            relative = (entry.get('source') or {}).get('path') if isinstance(entry.get('source'), dict) else None
            folder = self._inside(relative) if isinstance(relative, str) else None
            present = bool(folder and _is(folder, 'dir'))
            self.plugins.append({'name': entry['name'], 'path': relative, 'present': present})
            if present:
                self._scan(folder, plugin=entry['name'])

    def _inside(self, relative):
        try:
            target = (self.root / relative).resolve()
        except OSError:
            return None
        return target if target == self.root or self.root in target.parents else None

    def _inside_read(self, relative):
        candidate_rel = Path(relative)
        if candidate_rel.is_absolute() or candidate_rel.drive:
            return None
        lexical = Path(os.path.normpath(str(self.root / relative)))
        if lexical != self.root and self.root not in lexical.parents:
            return None
        try:
            target = (self.root / relative).resolve()
        except OSError:
            return None
        if target == self.root or self.root in target.parents:
            return target
        if any(target == base or base in target.parents for base in self._skill_roots):
            return target
        return None

    def __bool__(self):
        return bool(self.skills or self.agents)

    def read(self, relative):
        """Text of a file inside the library, or a plain refusal. `~/.claude/agents/...` paths written in agent specs map here."""
        if not self.root:
            return 'REFUSED: no library folder is set'
        text = str(relative).replace('\\', '/').strip()
        for prefix in ('~/.claude/', '~/.agents/', '.claude/', '.agents/'):
            if text.startswith(prefix):
                text = text[len(prefix):]
        target = self._inside_read(text.lstrip('/'))
        if target is None:
            return 'REFUSED: that path is outside the library folder'
        if _is(target, 'dir'):
            return '\n'.join(p.name + ('/' if _is(p, 'dir') else '') for p in _children(target)[:300]) or '(empty)'
        content = self._read(target)
        if content is None:
            return 'REFUSED: there is no file at that path in the library'
        return content if len(content) <= READ_LIMIT else content[:READ_LIMIT] + '\n... (cut off)'

    def skill_text(self, name):
        skill = self.skills.get(name)
        if not skill:
            return 'REFUSED: there is no skill named %r. Known skills: %s' % (name, ', '.join(sorted(self.skills)) or 'none')
        folder = skill['path'].parent
        others = []
        try:
            others = sorted(p.relative_to(self.root).as_posix() for p in folder.rglob('*') if p.name != 'SKILL.md' and _is(p, 'file'))[:40]
        except OSError:
            pass
        text = self._read(skill['path']) or ''
        if len(text) > READ_LIMIT:
            text = text[:READ_LIMIT] + '\n... (cut off)'
        return text + ('\n\n[Other files in this skill, readable with read_library: %s]' % ', '.join(others) if others else '')

    def agent(self, name):
        entry = self.agents.get(name)
        if not entry:
            return None
        _, body = front_matter(self._read(entry['path']) or '')
        allowed = None
        if entry['declared_tools']:
            allowed = sorted({tool for declared in entry['declared_tools'] for tool in TOOL_MAP.get(declared, [])})
        return {'name': name, 'instructions': body, 'allowed_tools': allowed}

    def catalog(self, limit=110):
        """A compact list for the model: one line per skill and agent."""
        def lines(items):
            return ['- %s: %s' % (i['name'], (i['description'] or 'no description')[:limit]) for i in sorted(items.values(), key=lambda i: i['name'])]
        parts = []
        if self.skills:
            parts.append('Skills available (call use_skill with the name to load full instructions before doing that kind of work):\n' + '\n'.join(lines(self.skills)))
        if self.agents:
            parts.append('Specialist agents available (call run_agent with the name and a task; it works in this project and reports back):\n' + '\n'.join(lines(self.agents)))
        return '\n\n'.join(parts)

    def candidate_metadata(self, limit=8, query=''):
        """Metadata-only `(id, description)` shortlist for bounded sidecar routing; never reads full files."""
        return rank_candidates(self.skills, self.agents, query, limit)


_STOP = {'the', 'and', 'for', 'with', 'this', 'that', 'you', 'your', 'please', 'into', 'from', 'what', 'how', 'can', 'are', 'use'}


def _words(text):
    return {w[:-1] if w.endswith('s') else w for w in re.findall(r'[a-z0-9]+', str(text or '').lower()) if len(w) > 2 and w not in _STOP}


def rank_candidates(skills, agents, query, limit=8):
    """Up to 8 `(id, description)` pairs from all skills and agents, most word overlap with the request first, then by name."""
    asked, rows = _words(query), []
    for kind, items in (('skill', skills), ('agent', agents)):
        for item in items.values():
            desc = ' '.join((item['description'] or item['name']).split())[:160]
            score = 2 * len(asked & _words(item['name'].replace('-', ' '))) + len(asked & _words(desc))
            rows.append((-score, item['name'], kind, desc))
    rows.sort()
    return tuple(('%s:%s' % (kind, name), desc) for _, name, kind, desc in rows[:max(0, min(int(limit), 8))])


SPECS = [
    {'name': 'use_skill', 'description': 'Load the full instructions for one of the owner\'s skills by name.',
     'parameters': {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']}},
    {'name': 'read_library', 'description': 'Read a file or list a folder inside the owner\'s skills and agents library (read only).',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}},
    {'name': 'run_agent', 'description': 'Hand a task to one of the owner\'s specialist agents. It works in this project with its own instructions and returns its report. Pass background=true for read-only parallel background execution.',
     'parameters': {'type': 'object', 'properties': {'name': {'type': 'string'}, 'task': {'type': 'string'}, 'background': {'type': 'boolean'}}, 'required': ['name', 'task']}},
]
