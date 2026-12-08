"""Safe self-change: the one change Genome may make to how it works, and only after the owner answers yes at a real keyboard.

The only place written is <Genome settings>/learned/<project key>/active/<lesson key>.md (and inert proposals/). No public
function takes a path: the path is built here from ids of a fixed form. The text is always one of the code's own lessons.
"""
import json
import os
from pathlib import Path
import re
import stat

from . import learning, scoreboard
from .inquiry_store import InquiryStore, resolve_project_identity, utc_now

AREA = 'learned'
HEADER = ('Lessons from Genome\'s own tests that the owner approved for this project. They rank below the owner\'s notes above: '
          'where they differ, follow the owner.')
_PROJECT, _LESSON = re.compile(r'proj-[0-9a-f]{24}'), re.compile(r'lsn-[0-9a-f]{12}')
_REPARSE = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)


class Unrecorded(Exception):
    """The lesson was applied, but the log line could not be written."""


class Refused(Exception):
    """A plain sentence for the terminal: nothing was written."""


def key_of(kind):
    """The lesson key of one of the code's own general lessons: stable however often the lesson is found."""
    return learning.lesson_key(learning.lesson(kind, (), learning.GENERAL[kind], [])['digest'])


KEYS = {key_of(kind): kind for kind in learning.GENERAL}


def project_key(project):
    return resolve_project_identity(project).project_owner_key


def _linked(place, file=False):
    """True for a symbolic link, a junction or any other redirection; for a file, also a second hard link to it."""
    try:
        found = os.lstat(place)
    except FileNotFoundError:
        return False
    return (stat.S_ISLNK(found.st_mode) or bool(getattr(found, 'st_file_attributes', 0) & _REPARSE)
            or (stat.S_ISREG(found.st_mode) and found.st_nlink != 1 if file else not stat.S_ISDIR(found.st_mode)))


def _place(store, project_key, *names, make=False):
    """settings/learned/<project key>/<names>. Every part below the settings folder is checked; the real path must stay inside learned/."""
    if type(project_key) is not str or not _PROJECT.fullmatch(project_key):
        raise Refused('That is not a project of Genome\'s own form. Nothing was written.')
    area = Path(store.directory) / AREA
    place, parts = area, (project_key, *names)
    if _linked(area):
        raise Refused('The learned folder is a link. Nothing was written.')
    if make:
        area.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(parts, 1):
        place = place / name
        last = number == len(parts)
        if _linked(place, file=last and name.endswith(('.md', '.jsonl'))):
            raise Refused('A part of the learned folder is a link. Nothing was written.')
        if make and not last:
            place.mkdir(exist_ok=True)
    real, inside = os.path.normcase(os.path.realpath(place)), os.path.normcase(os.path.realpath(area))
    if os.path.commonpath([real, inside]) != inside or real == inside:
        raise Refused('The learned folder leads elsewhere. Nothing was written.')
    return place


def target(store, project_key, lesson_key):
    """Where an applied lesson is kept."""
    if type(lesson_key) is not str or not _LESSON.fullmatch(lesson_key):
        raise Refused('That is not a lesson of Genome\'s own form. Nothing was written.')
    return _place(store, project_key, 'active', lesson_key + '.md')


def _exclusive(place, text):
    """Create the file; it must not exist yet."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    try:
        descriptor = os.open(place, flags, 0o600)
    except FileExistsError:
        raise Refused('That file is there already. Nothing was changed.') from None
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(text.encode('utf-8'))
        stream.flush()
        os.fsync(stream.fileno())


def _write_new(store, project_key, lesson_key, text):
    target(store, project_key, lesson_key)          # the ids and every existing part, before anything is made
    _exclusive(_place(store, project_key, 'active', lesson_key + '.md', make=True), text)


def _hash(text):
    return scoreboard._hash(text.encode('utf-8'))


def current(text, provider):
    """What an approval binds: the exact text, provider, model, effort and what the measurement depends on (task file, scorer,
    child, fixed text the model sees). Other Genome files are not part of it."""
    return {'text_sha256': _hash(text), 'provider': provider.name, 'model': provider.model, 'effort': getattr(provider, 'effort', 'default'),
            'measurement_sha256': scoreboard.measurement_revision()}


def _forgetting(inquiry):
    """The digests of the lessons the owner forgot, from the store and from its recovery file. Raises when either cannot be read:
    a read-only store does not put back what was forgotten after a restore."""
    gone = {digest.decode('utf-8') for digest in learning.forgotten(inquiry)}
    kept = inquiry._load_highwater()
    if not isinstance(kept, dict) or kept.get('corrupt') or not isinstance(kept.get('tombstones'), list):
        raise Refused('What you forgot cannot be read, so no learned note is used.')
    with inquiry._transaction(write=False) as db:
        for item in kept['tombstones']:
            if (isinstance(item, dict) and item.get('target_kind') == 'entry' and item.get('reason') == 'forgotten_by_owner'
                    and str(item.get('target_id')).startswith('abs-')):
                row = db.execute('SELECT CAST(payload_digest AS BLOB) FROM entries WHERE entry_id=?', (item['target_id'],)).fetchone()
                if row is None:
                    raise Refused('What you forgot cannot be matched to a lesson, so no learned note is used.')
                gone.add(row[0].decode('utf-8'))
    return gone


def _state(project, scope, now):
    """kind -> why it may not be used now ('' when it may), read from the project store opened read-only."""
    inquiry = InquiryStore(project, read_only=True)
    try:
        gone, seen = _forgetting(inquiry), learning.tallies(inquiry, scope)
    finally:
        inquiry.close()

    def why(kind):
        digest = learning.lesson(kind, (), learning.GENERAL[kind], [])['digest']
        if digest in gone:
            return 'forgotten'
        stale = learning.out_of_date(seen.get(digest), now, None)
        return 'out of date: %s' % stale if stale else ''
    return why


def _proof(kind, store, provider):
    """The kept live pair that decided this text 'supported' for this provider now, or None."""
    try:
        found = scoreboard.decided(learning.GENERAL[kind], store, provider)
    except Exception:
        return None
    return found if found is not None and found['decision']['decision'] == 'supported' else None


def ready(store, project, kind, provider, scope, now):
    """(lesson key, text, evidence) when this lesson may be proposed or applied now. Raises Refused with the reason."""
    if kind not in learning.GENERAL:
        raise Refused('This lesson is not one of Genome\'s own lessons. Nothing was changed.')
    if _proof(kind, store, provider) is None:
        raise Refused('This lesson has not won a live test with this model, effort and these scoreboard tasks. Nothing was changed. '
                      '/test board lesson ID live tests it.')
    reason = _state(project, scope, now)(kind)
    if reason:
        raise Refused('This lesson is %s. Nothing was changed.' % reason)
    lesson_key, text = key_of(kind), learning.GENERAL[kind]
    place = target(store, project_key(project), lesson_key)
    if place.exists() and place.read_bytes() != text.encode('utf-8'):
        raise Refused('A different text is kept for this lesson already. Nothing was changed. /memory undo %s removes it.' % lesson_key)
    return lesson_key, text, _proof(kind, store, provider)


def apply(store, project, kind, provider, scope, now):
    """Called only after the owner answered yes at a real keyboard. The file first, then the approval: a crash in between leaves a file that does not load.
    When the file already holds exactly this text, only the approval is written again."""
    lesson_key, text, evidence = ready(store, project, kind, provider, scope, now)
    pkey = project_key(project)
    with store.lock('learned'):          # file and approval together: another window's start never sees one without the other
        if not target(store, pkey, lesson_key).exists():
            _write_new(store, pkey, lesson_key, text)
        approved = _approvals(store)
        mine = dict(approved.get(pkey)) if isinstance(approved.get(pkey), dict) else {}
        mine[lesson_key] = {**current(text, provider), 'at': utc_now(), 'evidence': evidence['pair_id'] + '.json'}
        store.update(approved_learned={**approved, pkey: mine})
    try:
        _log(store, 'applied', pkey, lesson_key, _hash(text), evidence)
    except (OSError, Refused):
        raise Unrecorded('Applied, but the record of it could not be written. /memory undo %s removes it.' % lesson_key) from None
    return lesson_key


def _stop(store, pkey, lesson_key, event, reason=''):
    """The approval first, then the file: a stop half done leaves a file that does not load. Returns whether anything was there."""
    place = target(store, pkey, lesson_key)
    with store.lock('learned'):
        approved = _approvals(store)
        mine = dict(approved.get(pkey)) if isinstance(approved.get(pkey), dict) else {}
        record = mine.pop(lesson_key, None)
        if record is not None:
            store.update(approved_learned={**approved, pkey: mine})
    there = place.exists()
    if there:
        place.unlink()
    proposal = _place(store, pkey, 'proposals', lesson_key + '.md')          # its text goes too
    if proposal.exists():
        proposal.unlink()
    if record is not None or there:
        kind = KEYS.get(lesson_key)
        sha = record.get('text_sha256') if isinstance(record, dict) else None
        _log(store, event, pkey, lesson_key, sha if isinstance(sha, str) else _hash(learning.GENERAL[kind]) if kind else None, reason=reason)
    return record is not None or there


def undo(store, project, lesson_key):
    """Always available, with no code: taking a change back never needs proof."""
    if not _stop(store, project_key(project), lesson_key, 'undone'):
        raise Refused('Nothing is applied under %s in this project. /memory changes lists what is.' % lesson_key)


def _log(store, event, pkey, lesson_key, text_sha256, evidence=None, reason=''):
    """learned/log.jsonl, append only: ids, hashes, the evidence file name and the time. No prompt and no project text."""
    area = Path(store.directory) / AREA
    place = area / 'log.jsonl'
    if _linked(area) or _linked(place, file=True):
        raise Refused('The learned folder is a link. Nothing was written.')
    area.mkdir(parents=True, exist_ok=True)
    record = {'event': event, 'project': pkey, 'lesson': lesson_key, 'text_sha256': text_sha256, 'at': utc_now(),
              'evidence': evidence['pair_id'] + '.json' if evidence else None}
    if reason:
        record['reason'] = reason
    descriptor = os.open(place, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, 'O_BINARY', 0), 0o600)
    with os.fdopen(descriptor, 'ab') as stream:
        stream.write((json.dumps(record, sort_keys=True) + '\n').encode('utf-8'))


def propose(store, project, kind, provider, scope, now):
    """An inert proposal file with the lesson's text. Nothing loads it."""
    lesson_key, text, evidence = ready(store, project, kind, provider, scope, now)
    pkey = project_key(project)
    place = _place(store, pkey, 'proposals', lesson_key + '.md', make=True)
    try:
        _exclusive(place, text)
    except Refused:
        if place.read_bytes() != text.encode('utf-8'):
            raise Refused('A different proposal is kept there already. Nothing was changed.') from None
    _log(store, 'proposed', pkey, lesson_key, _hash(text), evidence)
    return lesson_key, text, evidence


def changes(store, project):
    """(the approvals of this project, its log records, oldest first). Unreadable log lines are left out."""
    pkey = project_key(project)
    approved = _approvals(store).get(pkey)
    records, place = [], Path(store.directory) / AREA / 'log.jsonl'
    try:
        lines = place.read_text(encoding='utf-8').splitlines() if not _linked(place, file=True) else []
    except OSError:
        lines = []
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get('project') == pkey:
            records.append(record)
    return (approved if isinstance(approved, dict) else {}), records


CODE = {          # the complete set of code proposals: text for the owner to read; nothing applies them
    'edit_once': ('Proposal, not applied: edits fail when old_text appears more than once in a file. Genome could show the model '
                  'the line numbers of every match so it can choose. A person would make and test this change in Genome\'s code.'),
}


def propose_code(store, project, limit):
    """learned/<project key>/proposals/code-<limit>.md with the code's own text. There is no function that applies it."""
    if type(limit) is not str or limit not in CODE:
        raise Refused('Genome has no proposal for that. Nothing was written.')
    place = _place(store, project_key(project), 'proposals', 'code-%s.md' % limit, make=True)
    try:
        _exclusive(place, CODE[limit])
    except Refused:
        if place.read_bytes() != CODE[limit].encode('utf-8'):
            raise


def note(texts):
    """The learned note: worded as below the owner's own notes, in the code's order."""
    ordered = [text for text in learning.GENERAL.values() if text in texts]
    return '\n\n'.join([HEADER] + ordered) if ordered else ''


def _approvals(store):
    value = store.load().get('approved_learned')
    return value if isinstance(value, dict) else {}


def _tidy(store, pkey):
    """At start: a file without an approval (an apply stopped half way) is removed. Under the lock, so an apply in another window
    is never caught between its file and its approval."""
    active = target(store, pkey, 'lsn-' + '0' * 12).parent
    with store.lock('learned'):
        approved = _approvals(store).get(pkey)
        approved = approved if isinstance(approved, dict) else {}
        for place in active.glob('lsn-*.md') if active.is_dir() else ():
            if _LESSON.fullmatch(place.stem) and place.stem not in approved:
                target(store, pkey, place.stem).unlink()


def load(store, project, provider, scope, now, start=False):
    """The texts that load now. With no approval for this project, the project store is not opened. A forgotten lesson stops at
    once: its approval and its text are removed, and the log keeps only its hash."""
    pkey = project_key(project)
    if start:
        _tidy(store, pkey)
    approved = _approvals(store).get(pkey)
    if not isinstance(approved, dict) or not approved:
        return []
    kinds = [KEYS[lesson_key] for lesson_key in sorted(approved) if lesson_key in KEYS]
    if not kinds:
        return []
    why, out = _state(project, scope, now), []
    for kind in kinds:
        lesson_key, text, record = key_of(kind), learning.GENERAL[kind], approved[key_of(kind)]
        reason = why(kind)
        if reason == 'forgotten':
            _stop(store, pkey, lesson_key, 'stopped', 'forgotten')
            continue
        if reason or not isinstance(record, dict) or any(record.get(name) != value for name, value in current(text, provider).items()):
            continue
        try:
            if target(store, pkey, lesson_key).read_bytes() != text.encode('utf-8'):
                continue
        except (OSError, Refused):
            continue
        if _proof(kind, store, provider) is not None:
            out.append(text)
    return out
