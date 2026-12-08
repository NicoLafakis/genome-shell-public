"""Saved conversations, kept inside the project's own `.genome` folder (which ignores itself in git). Nothing leaves the computer."""
import json
import os
from pathlib import Path
import re
import secrets
import time

_SAFE = re.compile(r'[^A-Za-z0-9_.-]+')


def new_id():
    return time.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(2)


def slug(text):
    return _SAFE.sub('-', text.strip()).strip('-.')[:60]


class Shelf:
    """One folder of saved conversations: `sessions` (every conversation, saved as you go) or `chats` (ones you named on purpose)."""
    def __init__(self, project, kind='sessions'):
        self.directory = Path(project) / '.genome' / kind

    def _path(self, key):
        return self.directory / (slug(key) + '.json')

    def save(self, key, record):
        self.directory.mkdir(parents=True, exist_ok=True)
        ignore = self.directory.parent / '.gitignore'
        if not ignore.exists():
            ignore.write_text('*\n', encoding='utf-8')
        record = dict(record, id=slug(key), updated=time.time())
        temporary = self._path(key).with_suffix('.tmp')
        temporary.write_text(json.dumps(record), encoding='utf-8')
        os.replace(temporary, self._path(key))
        return record

    def load(self, key):
        try:
            record = json.loads(self._path(key).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) and isinstance(record.get('history'), list) else None

    def delete(self, key):
        try:
            self._path(key).unlink()
            return True
        except OSError:
            return False

    def all(self):
        """Newest first. Unreadable files are skipped."""
        found = []
        try:
            paths = list(self.directory.glob('*.json'))
        except OSError:
            paths = []
        for path in paths:
            record = self.load(path.stem)
            if record:
                first = next((i.get('text', '') for i in record['history'] if i.get('role') == 'user'), '')
                found.append({'id': path.stem, 'name': record.get('name') or '', 'updated': record.get('updated') or 0,
                              'turns': sum(i.get('role') == 'user' for i in record['history']), 'first': ' '.join(first.split())[:70]})
        return sorted(found, key=lambda entry: entry['updated'], reverse=True)


def transcript(record_name, history):
    """The conversation as plain Markdown, for /export."""
    lines = ['# Genome session' + (': ' + record_name if record_name else ''), '']
    for item in history:
        if item.get('role') == 'user':
            lines += ['## You', '', item.get('text', ''), '']
        elif item.get('role') == 'assistant':
            if item.get('text'):
                lines += ['## Genome', '', item['text'], '']
            for call in item.get('calls') or []:
                lines += ['- tool: `%s` %s' % (call.get('name'), json.dumps(call.get('arguments', {}))[:200]), '']
        elif item.get('role') == 'tool':
            output = str(item.get('output', ''))
            lines += ['```', output[:1500] + ('\n... (cut)' if len(output) > 1500 else ''), '```', '']
    return '\n'.join(lines)
