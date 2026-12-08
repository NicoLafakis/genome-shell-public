"""Automatic learning: finds possible lessons in finished work and holds them. They are not tested and Genome never adds them to a prompt.

One pass is a short-lived background thread that gets the inquiry store, a scope and its own stop event, and nothing else: no
provider, no network, no Engine. It reads the newest journals, works outside any transaction and writes each lesson in a short
transaction of its own, so the owner's turn and exit never wait for it.
"""
from collections import deque
from datetime import datetime, timedelta
from itertools import combinations, islice
import json
import re
import threading
import uuid

from .inquiry_store import canonical_json, sha256_hex

SCOPE = 'learning'
PROJECT_KINDS = ('co_change', 'check_repair')
MAX_LESSONS, MAX_PROJECT_LESSONS = 40, 36          # the rest are kept free for the general lessons
MAX_JOURNALS, MAX_FILES, MAX_PAIRS, MAX_EVIDENCE = 64, 20, 10, 8
GENERAL = {          # the complete set of general lessons; nothing is ever filled in
    'fix_elsewhere': 'If the project check fails after a change, look beyond the file just edited; the cause may be in another file.',
    'search_first': 'Before the first edit, read or search the code that will change.',
    'small_changes': 'Keep each change small: edit only the files the request needs.',
    'owner_repair': 'Passing the check is not the whole request. Before finishing, compare the result with every part of it.',
}
MINIMUM = {'co_change': 2, 'check_repair': 1}          # distinct tasks behind a lesson; general lessons need 3
FORGOTTEN = "EXISTS (SELECT 1 FROM tombstones WHERE target_kind='entry' AND target_id=entry_id AND reason='forgotten_by_owner')"
MAX_AGE, TIME = timedelta(days=30), '%Y-%m-%dT%H:%M:%SZ'


class _Stopped(Exception):
    pass


def on_scoreboard(files):
    """Whether work on these files touched the scoreboard. Such work is never learned from."""
    return any(re.search(r'(^|/)genome/scoreboard', name.casefold()) for name in files)


def task_key(work, runs):
    """The task a journal or checkpoint belongs to: the goal, or the run, or (when the owner declared a repair) the task of the run it repairs."""
    seen = set()
    while True:
        if str(work['task_id'] or '').startswith('goal-'):
            return work['task_id']
        prior = work['correction_of']
        if not prior or prior in seen:
            return work['run_id'] or work['journal_id']
        if prior not in runs:
            return prior
        seen.add(prior)
        work = runs[prior]


def lesson(kind, files, text, refs):
    """The digest names the lesson by kind and files. It survives withdrawal, so a lesson is held once and stays forgotten."""
    return {'kind': kind, 'files': sorted(files), 'text': text, 'digest': sha256_hex({'kind': kind, 'files': sorted(files)}), 'refs': refs}


def lesson_key(digest):
    return 'lsn-' + digest[:12]


def notes_in_use(notes):
    """The keys of the general lessons in the learned note a session sends."""
    text = notes.get('zz_learned') or ''
    return [lesson_key(lesson(kind, (), one, [])['digest']) for kind, one in GENERAL.items() if one in text]


def _readable(row, names):
    """The text columns of a row that were read as bytes. Raises ValueError for text that cannot be decoded."""
    return {name: row[name].decode('utf-8') for name in names}


def _sources(store, producer, scope, shape, wait):
    """shape(payload) of the newest records, newest first, each with its refs and at (when it was recorded).
    Rows are project data: anything unreadable or of the wrong shape is left out."""
    with store._transaction(write=False, wait=wait) as db:
        rows = db.execute(
            '''SELECT CAST(source_id AS BLOB) AS source_id, source_version, CAST(content_digest AS BLOB) AS content_digest,
                      CAST(captured_at_utc AS BLOB) AS at, CAST(payload AS BLOB) AS payload FROM sources
               WHERE origin_type='session_event' AND producer_id=? AND scope_id=?
               AND availability='available' AND typeof(payload)='text' AND typeof(source_id)='text'
               AND typeof(content_digest)='text' AND typeof(source_version)='integer' AND typeof(captured_at_utc)='text'
               AND NOT EXISTS (SELECT 1 FROM tombstones WHERE target_kind='source' AND target_id=source_id)
               ORDER BY captured_at_utc DESC, sources.rowid DESC LIMIT ?''', (producer, scope, MAX_JOURNALS)).fetchall()
    out = []
    for row in rows:
        try:
            columns = _readable(row, ('source_id', 'content_digest', 'at', 'payload'))
            data, at = shape(json.loads(columns.pop('payload'))), columns.pop('at')
            datetime.strptime(at, TIME)
            out.append({**data, 'at': at, 'refs': [{**columns, 'source_version': row['source_version']}]})
        except (ValueError, TypeError, KeyError, RecursionError):
            continue
    return out


def _names(value):
    """A list of ordinary text, or an error."""
    if type(value) is not list:
        raise ValueError
    '\n'.join(value).encode('utf-8')
    return value


def _journal(data):
    files, checks = sorted(set(_names(data['changed_files']))), []
    ids = {name: data.get(name) for name in ('run_id', 'task_id', 'correction_of')}
    if type(data['check_rounds']) is not int or on_scoreboard(files) or any(value is not None and type(value) is not str for value in ids.values()):
        raise ValueError
    for entry in data.get('rounds') or ():
        if entry['exit_code'] is not None and type(entry['exit_code']) is not int:
            raise ValueError
        checks.append((entry['exit_code'], set(_names(entry['files']))))
    return {**ids, 'files': files, 'rounds': data['check_rounds'], 'checks': checks, 'outcome': data['outcome'],
            'valid': data['tart_trace']['valid'] is True and len(files) <= MAX_FILES, 'notes': set(_names(data.get('learned_notes') or [])),
            'tools': [tool['tool'] for tool in data.get('tool_outcomes') or () if tool['outcome'] == 'succeeded']}


def journals(store, scope, wait=None):
    """What the newest turn journals say. Work on the scoreboard is left out."""
    out = _sources(store, 'session_journaler', scope, _journal, wait)
    for journal in out:
        journal['journal_id'] = journal['refs'][0]['source_id']
    runs = by_run(out)
    for journal in out:
        journal['task'] = task_key(journal, runs)
    return out


def by_run(found):
    return {journal['run_id']: journal for journal in found if journal['run_id']}


def _correction(data):
    if data['kind'] != 'undo' or type(data['task']) is not str or type(data['file_count']) is not int:
        raise ValueError
    return {'task': data['task'], 'notes': set(_names(data['learned_notes'])), 'files': data['file_count']}


def corrections(store, wait=None):
    """The newest turns the owner undid."""
    return _sources(store, 'owner_correction', SCOPE, _correction, wait)


def tally(kind, files, text, groups, against=()):
    """A lesson with the distinct tasks for and against it. Every group of supports must reach the minimum.
    Work done while the lesson's own learned note was loaded does not count."""
    item = lesson(kind, files, text, [])
    groups = [[e for e in group if lesson_key(item['digest']) not in e['notes']] for group in groups]
    against = [e for e in against if lesson_key(item['digest']) not in e['notes']]
    supports = sorted((e for group in groups for e in group), key=lambda e: e['at'], reverse=True)
    item.update(refs=list({ref['source_id']: ref for e in supports for ref in e['refs']}.values()), newest=supports[0]['at'] if supports else '',
                tasks=len({e['task'] for e in supports}), against=len({e['task'] for e in against}),
                enough=all(len({e['task'] for e in group}) >= MINIMUM.get(kind, 3) for group in groups))
    return item


def ready(item):
    return not weak(item)


def weak(item):
    """Why the evidence for and against a lesson does not carry it now, or ''."""
    if not item['enough']:
        return 'too few tasks support it now'
    if item['kind'] not in PROJECT_KINDS and item['tasks'] <= 2 * item['against']:
        return 'too much speaks against it'
    return ''


def out_of_date(item, now, resolver):
    """Why a lesson is out of date, or ''. Computed when shown; resolver is the session's confined path check."""
    reason = weak(item) if item else 'too few tasks support it now'
    if reason:
        return reason
    if datetime.strptime(now, TIME) - datetime.strptime(item['newest'], TIME) > MAX_AGE:
        return 'nothing supports it from the last 30 days'
    for name in item['files'] if resolver is not None else ():
        try:
            if not resolver(name).is_file():
                return 'a file it names is gone'
        except Exception:
            return 'a file it names cannot be checked'
    return ''


def project_tallies(found):
    """Every project lesson these journals hint at. The text is fixed apart from file names and holds no count."""
    pairs, repairs, out = {}, {}, []
    for journal in found:
        files = journal['files']
        if journal['outcome'] != 'passed' or not journal['valid']:
            continue
        for pair in islice(combinations(files, 2), MAX_PAIRS):
            pairs.setdefault(pair, []).append(journal)
        if files and journal['rounds'] > 1:
            repairs.setdefault(tuple(files), []).append(journal)
    for (a, b), group in sorted(pairs.items()):
        out.append(tally('co_change', (a, b), '%s and %s have changed together. When you change one, check the other.' % (a, b), [group]))
    for files, group in sorted(repairs.items()):
        out.append(tally('check_repair', files, 'Edits to %s needed more than one check round before. Run the check early.' % ', '.join(files), [group]))
    return out


def templates(found):
    """Every project lesson these journals support."""
    return [item for item in project_tallies(found) if ready(item)]


def _fix_elsewhere(work):
    """Per task, from its first failed check to the next passed one: was a file changed that had not been changed before the failure?"""
    tasks, supports, against = {}, [], []
    for journal in work:
        tasks.setdefault(journal['task'], []).insert(0, journal)          # oldest first
    for task, turns in tasks.items():
        before, failed, fixed, used = set(), None, None, []
        for journal in turns:
            used.insert(0, journal)
            for code, files in journal['checks']:
                if code and failed is None:
                    failed = before | files
                elif code == 0 and failed is not None and fixed is None:
                    fixed = before | files
            if fixed is not None:
                break
            before |= set(journal['files'])
        if fixed:
            (supports if fixed - failed else against).append({
                'task': task, 'at': used[0]['at'], 'refs': [ref for journal in used for ref in journal['refs']],
                'notes': set().union(*(journal['notes'] for journal in turns))})
    return [supports], against


def _search_first(work):
    """Per turn with an edit: did it read or search before it, and did its first check pass?"""
    groups, against = ([], []), []
    for journal in work:
        edit = next((i for i, name in enumerate(journal['tools']) if name in ('write_file', 'edit_file')), None)
        if edit is None or not journal['checks'] or journal['checks'][0][0] is None:
            continue
        read, passed = any(name in ('read_file', 'search_text') for name in journal['tools'][:edit]), journal['checks'][0][0] == 0
        (against if read != passed else groups[0] if read else groups[1]).append(journal)
    return groups, against


def _small_changes(undone):
    """Per turn the owner undid: did it change 3 or more files, or 1 or 2?"""
    return [[e for e in undone if e['files'] >= 3]], [e for e in undone if e['files'] in (1, 2)]


def _owner_repair(work, runs):
    """Per repair the owner declared: had the repaired run passed its check?"""
    supports, against = [], []
    for journal in work:
        repaired = runs.get(journal['correction_of'])
        if repaired is not None and repaired['valid']:
            (supports if repaired['outcome'] == 'passed' else against).append(
                {**journal, 'refs': journal['refs'] + repaired['refs'], 'notes': journal['notes'] | repaired['notes']})
    return [supports], against


def general_tallies(found, undone):
    """The four general lessons, with what is for and against each."""
    work = [journal for journal in found if journal['valid']]
    rules = {'fix_elsewhere': _fix_elsewhere(work), 'search_first': _search_first(work), 'small_changes': _small_changes(undone),
             'owner_repair': _owner_repair(work, by_run(found))}
    return [tally(kind, (), text, *rules[kind]) for kind, text in GENERAL.items()]


def tallies(store, scope):
    """What the current journals and undone turns say for and against each lesson, by digest. Stored lessons are not changed by it."""
    found = journals(store, scope)
    return {item['digest']: item for item in general_tallies(found, corrections(store)) + project_tallies(found)}


def forgotten(store):
    """The digests of the lessons the owner forgot, directly or through a source. They are never stored again."""
    with store._transaction(write=False) as db:
        return {r[0] for r in db.execute('SELECT CAST(payload_digest AS BLOB) FROM entries WHERE scope_id=? AND %s' % FORGOTTEN, (SCOPE,))}


def behind(store, scope, source_ids):
    """The held lessons these sources support now, or were stored with once (an earlier copy may have been lost through undo)."""
    digests = {digest.encode() for digest, item in tallies(store, scope).items() if any(ref['source_id'] in source_ids for ref in item['refs'])}
    with store._transaction(write=False) as db:
        for row in db.execute('SELECT CAST(payload_digest AS BLOB), CAST(source_refs AS BLOB) FROM entries WHERE scope_id=?', (SCOPE,)):
            if any(b'"%s"' % source_id.encode() in row[1] for source_id in source_ids):
                digests.add(row[0])
    return [item['entry_id'] for item in held(store) if item['payload_digest'].encode() in digests]


def held(store, wait=None):
    """The held lessons, oldest first, for showing to the owner. Unreadable rows are left out, as in journals()."""
    names = ('entry_id', 'kind', 'text', 'payload_digest')
    with store._transaction(write=False, wait=wait) as db:
        rows = db.execute(
            '''SELECT CAST(entry_id AS BLOB) AS entry_id, CAST(revision_reason AS BLOB) AS kind, CAST(text AS BLOB) AS text,
                      CAST(payload_digest AS BLOB) AS payload_digest FROM entries
               WHERE scope_id=? AND visibility='held' AND typeof(entry_id)='text' AND typeof(revision_reason)='text'
               AND typeof(text)='text' AND typeof(payload_digest)='text' ORDER BY rowid''', (SCOPE,)).fetchall()
    out = []
    for row in rows:
        try:
            item = _readable(row, names)
        except ValueError:
            continue
        if re.fullmatch('abs-[0-9a-f]{12}', item['entry_id']):
            out.append(item)
    return out


def trial(store, scope, entry_id, now, resolver):
    """(the held lesson with this id, '') when it may be tested, or (None, why not). A test is never spent on an out-of-date lesson."""
    row = next((item for item in held(store) if item['entry_id'] == entry_id), None)
    if row is None:
        return None, 'No possible lesson has that id. /memory lessons lists them.'
    stale = out_of_date(tallies(store, scope).get(row['payload_digest']), now, resolver)
    if stale:
        return None, 'This lesson is out of date: %s. It is not tested.' % stale
    return row, ''


def proven(item, settings, provider):
    """Whether the code's own text of this lesson won a live pair for the current task file, provider, model, effort and Genome
    files. Recomputed from the kept result files each time; a row or a review is never proof."""
    from . import scoreboard          # it imports this module
    try:
        found = scoreboard.decided(scoreboard.lesson_text(item), settings, provider)
    except Exception:
        return False
    return found is not None and found['decision']['decision'] == 'supported'


def enabled(settings):
    """On unless the owner turned it off. The settings file is Genome's own, so a project cannot change this."""
    return (settings.load().get('settings') or {}).get('learning') != 'off'


class Learner:
    """The learning of one interactive session. A pass that the owner's next line stops finds the rest after a later turn."""
    def __init__(self):
        self.error, self.thread = '', None
        self._seen, self._found, self._stop = set(), deque(), threading.Event()

    def on_write(self):
        """Called before each write takes the store lock; tests block here."""

    def notify(self, session, settings):
        """Start one pass when a coding turn finished since the last one. Never raises and never waits."""
        try:
            new = {p['journal_id'] for p in session.checkpoints
                   if p.get('finished') and p.get('task_family') == 'coding-turn' and p.get('journal_id')} - self._seen
            store = session.cognition._store          # never the property, which opens a closed store again
            if not new or store is None or not store._open or not enabled(settings):
                return
            stop = threading.Event()
            thread = threading.Thread(target=self.run, args=(store, session.cognition.scope, stop), name='genome-learning', daemon=True)
            thread.start()
            self.thread, self._stop = thread, stop
            self._seen |= new
        except Exception as error:
            self.error = str(error)

    def run(self, store, scope, stop):
        """One pass."""
        try:
            longest = int(store.limits['max_entry_characters'])
            read = journals(store, scope, wait=0)
            project = templates(read)
            general = [item for item in general_tallies(read, corrections(store, wait=0)) if ready(item)]
            found = [item for item in general + project if len(item['text']) <= longest]          # full project places end the pass
            with store._transaction(write=False, wait=0) as db:
                known = {r[0] for r in db.execute(          # held now, or forgotten by the owner; a lesson lost through undo may be found again
                    'SELECT CAST(payload_digest AS BLOB) FROM entries WHERE scope_id=? AND (text IS NOT NULL OR %s)' % FORGOTTEN, (SCOPE,))}
            for item in found:
                if item['digest'].encode() not in known and not self.write(store, item, stop):
                    break          # no room
            self.error = ''
        except _Stopped:
            pass
        except Exception as error:
            self.error = str(error)

    def write(self, store, item, stop):
        """Hold one lesson. False when it is there already or there is no room. A stop rolls the write back."""
        self.on_write()
        if stop.is_set():
            raise _Stopped
        with store._transaction(wait=0) as db:          # it holds the store lock, so it never waits for another program
            if stop.is_set():
                raise _Stopped
            count, project = db.execute(          # counted by SQLite: a row that cannot be decoded must not stop learning
                "SELECT count(*), coalesce(sum(revision_reason IN (?, ?)), 0) FROM entries WHERE scope_id=? AND visibility='held' AND text IS NOT NULL",
                (*PROJECT_KINDS, SCOPE)).fetchone()
            total = db.execute('SELECT logical_payload_bytes FROM meta').fetchone()[0] + len(item['text'].encode('utf-8'))
            if (count >= MAX_LESSONS or (item['kind'] in PROJECT_KINDS and project >= MAX_PROJECT_LESSONS)
                    or total * 2 > int(store.limits['max_store_bytes'])          # half is left for journals
                    or db.execute('SELECT 1 FROM entries WHERE scope_id=? AND payload_digest=? AND (text IS NOT NULL OR %s)' % FORGOTTEN,
                                  (SCOPE, item['digest'])).fetchone()):
                return False
            now, entry_id = store._utc(), 'abs-' + uuid.uuid4().hex[:12]
            db.execute(
                'INSERT INTO entries VALUES(?,1,NULL,?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,?,?,?,?,?)',
                (entry_id, 'observation', 'retired', item['text'], item['digest'], 'agent_generated', SCOPE,
                 store.identity.worktree_id, canonical_json(item['refs'][:MAX_EVIDENCE]), '[]', '[]', item['kind'], 'held', now, now))
            db.execute('UPDATE meta SET logical_payload_bytes=? WHERE singleton=1', (total,))
            if stop.is_set():
                raise _Stopped
        self._found.append(entry_id)
        return True

    def notice(self, session, settings):
        """One line about what was found since the last call and is still held, or ''. Never raises."""
        try:
            found = [self._found.popleft() for _ in range(len(self._found))]
            if not found or not enabled(settings):
                return ''
            there = {item['entry_id'] for item in held(session.cognition._store, wait=0)}
        except Exception as error:
            self.error = str(error)
            return ''
        count = sum(entry_id in there for entry_id in found)
        return '' if not count else ('Found %d possible lesson%s, not tested and not in use. /memory lessons shows %s; /memory learning off stops this.'
                                     % (count, *(('', 'it') if count == 1 else ('s', 'them'))))

    def stop(self):
        """Stop the running pass, without waiting."""
        self._stop.set()

    def close(self):
        self.stop()
        if self.thread is not None:
            self.thread.join(0.2)
