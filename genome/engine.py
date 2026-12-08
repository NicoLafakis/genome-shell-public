"""Contained synthetic Genome engine: no assistant imports or live adapters.

Every use admission and invalidation shares a short BEGIN IMMEDIATE boundary.
Only known pure fixture computation occurs outside those transactions.
"""
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from .recall_policy import query_tokens, score
from .recall_view import ScopedRecallRows
from . import recall_view, recall_context, recall_graph
from ._json_serialization import _encode_permissive
from .authority import FixtureAuthority
from .contracts import (Artifact, Busy, InputStamp, Invalid, Proposal, Recall,
                        Reflection, Stale, Unavailable, bounded_count, bounded_text, QuerySpec, RelevantRecall, RelatedRecall, RelatedPath)
from .policy import (DEFAULT, DIMENSIONS, Assertions, Freshness, check_receipt, digest,
                     literal_receipt, new_evidence, timestamp, validate_evidence)
from .ownership import Ownership
from .verifier import fixture_outputs, verify
from .offline import FictionalProvider, read_sources, validate_tool_arguments, verify_offline

APPLICATION_ID = 0x4B475031
SCHEMA_VERSION = 2
MAX_RECORDS = 128
MAX_AUDIT = 1000
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), fence INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS sources (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, owner TEXT NOT NULL, scope TEXT NOT NULL, speaker TEXT NOT NULL, origin TEXT NOT NULL, episode TEXT NOT NULL, kind TEXT NOT NULL, value TEXT, conditions TEXT NOT NULL, uses TEXT NOT NULL, parents TEXT NOT NULL, valid INTEGER NOT NULL, expiry REAL, supersedes TEXT, contradiction TEXT, evidence TEXT NOT NULL, freshness TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chains (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, state TEXT NOT NULL, cancel_generation INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, chain_id TEXT NOT NULL REFERENCES chains(id), revision INTEGER NOT NULL, state TEXT NOT NULL, owner TEXT NOT NULL, scope TEXT NOT NULL, request TEXT, deliverables TEXT NOT NULL, source_refs TEXT NOT NULL, operation_id TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS results (operation_id TEXT PRIMARY KEY, task_id TEXT NOT NULL UNIQUE REFERENCES tasks(id), stamp TEXT NOT NULL, payload TEXT, digest TEXT NOT NULL, available INTEGER NOT NULL, evidence TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (id TEXT PRIMARY KEY, chain_id TEXT NOT NULL REFERENCES chains(id), revision INTEGER NOT NULL, kind TEXT NOT NULL, stamp TEXT NOT NULL, completed INTEGER NOT NULL DEFAULT 0, reason TEXT, UNIQUE(chain_id,revision,kind));
CREATE TABLE IF NOT EXISTS memory (id TEXT PRIMARY KEY, owner TEXT NOT NULL, scope TEXT NOT NULL, kind TEXT NOT NULL, value TEXT, conditions TEXT NOT NULL, valid INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS supports (memory_id TEXT NOT NULL REFERENCES memory(id), cluster TEXT NOT NULL, source_id TEXT NOT NULL REFERENCES sources(id), source_revision INTEGER NOT NULL, refs TEXT NOT NULL, original_task TEXT NOT NULL, PRIMARY KEY(memory_id,cluster));
CREATE TABLE IF NOT EXISTS audit (id TEXT PRIMARY KEY, kind TEXT NOT NULL, entity TEXT NOT NULL, revision INTEGER NOT NULL, fence INTEGER NOT NULL, status TEXT NOT NULL);
"""


def encode(value):
    return _encode_permissive(value)


def decode_stamp(value):
    data = json.loads(value)
    data['sources'] = tuple((x[0], x[1], tuple(x[2])) for x in data['sources'])
    return InputStamp(**data)


def stamp_json(stamp):
    return encode(asdict(stamp))


class Engine:
    """One explicitly invoked authoritative engine over a fictional database."""

    def __init__(self, path, *, mode='fixture'):
        if mode not in ('fixture', 'offline', 'subject-aware'):
            raise Invalid('Unknown engine mode')
        self.mode = mode
        self.schema_version = {'fixture': SCHEMA_VERSION, 'offline': 3, 'subject-aware': 4}[mode]
        self.path = Path(path).resolve()
        if not self.path.parent.is_dir():
            raise Invalid('Explicit existing fictional state directory required')
        self.authority = FixtureAuthority()
        self._guard = threading.RLock()
        self._open = False
        self._ready = False
        self._ownership = Ownership(self.path)
        try:
            with closing(self._connect()) as db:
                # Inspect BEFORE any DDL, version or fence mutation.
                tables = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                app = db.execute('PRAGMA application_id').fetchone()[0]
                version = db.execute('PRAGMA user_version').fetchone()[0]
                if tables and (app != APPLICATION_ID or version != self.schema_version):
                    raise Invalid(f'Refusing incompatible/non-prototype schema; version {self.schema_version} required (no migration)')
                if not tables and (app not in (0, APPLICATION_ID) or version not in (0, self.schema_version)):
                    raise Invalid('Refusing unknown database version')
                if tables:
                    self._validate_schema(db)
                    self._validate_metadata(db)
                db.execute('BEGIN IMMEDIATE')
                try:
                    for statement in SCHEMA.split(';'):
                        if statement.strip():
                            db.execute(statement)
                    if self.mode == 'offline':
                        db.execute('CREATE TABLE IF NOT EXISTS offline_operations (task_id TEXT PRIMARY KEY REFERENCES tasks(id), projection TEXT NOT NULL, projection_digest TEXT NOT NULL)')
                    if self.mode == 'subject-aware':
                        db.execute('CREATE TABLE IF NOT EXISTS subject_attribution (source_id TEXT PRIMARY KEY REFERENCES sources(id), source_revision INTEGER NOT NULL, subject TEXT NOT NULL, speaker TEXT NOT NULL, origin TEXT NOT NULL, quote_speaker TEXT)')
                    db.execute(f'PRAGMA application_id={APPLICATION_ID}')
                    db.execute(f'PRAGMA user_version={self.schema_version}')
                    db.execute('INSERT OR IGNORE INTO meta VALUES(1,0)')
                    db.execute('UPDATE meta SET fence=fence+1 WHERE singleton=1')
                    self.fence = db.execute('SELECT fence FROM meta').fetchone()[0]
                    self._open = True
                    self._expire(db)
                    db.commit()
                except BaseException:
                    db.rollback()
                    raise
            self._ready = True
        except BaseException:
            self._open = False
            self._ownership.close()
            raise

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=0.75, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA busy_timeout=750')
        return db

    @contextmanager
    def _transaction(self, **_private):
        _recall_context = _private.get('_recall_context')
        with self._guard:
            if not self._open or not self._ready or self._ownership.file is None:
                raise Stale('Engine closed or startup dispatch closed')
            db = self._connect()
            try:
                db.execute('BEGIN IMMEDIATE')
                if db.execute('SELECT fence FROM meta').fetchone()[0] != self.fence:
                    raise Stale('Persisted engine fence changed')
                if _recall_context is None:
                    self._validate_metadata(db)
                else:
                    self._validate_metadata(db, _recall_context=_recall_context)
                self._expire(db)
                # Expiry is durable even when the requested admission is rejected.
                db.commit()
                db.execute('BEGIN IMMEDIATE')
                if _recall_context is not None:
                    if db.execute('SELECT fence FROM meta').fetchone()[0] != self.fence:
                        raise recall_context.RecallContextChanged()
                    _recall_context.guard(self)
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise
            finally:
                db.close()

    def close(self):
        with self._guard:
            self._ready = False
            self._open = False
            self._ownership.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _audit(self, db, kind, entity, revision, status):
        db.execute('INSERT INTO audit VALUES(?,?,?,?,?,?)',
                   (uuid.uuid4().hex, kind, entity, revision, self.fence, status))
        db.execute('DELETE FROM audit WHERE rowid IN (SELECT rowid FROM audit ORDER BY rowid DESC LIMIT -1 OFFSET ?)', (MAX_AUDIT,))

    @staticmethod
    def _capacity(db, table):
        if table not in {'sources', 'tasks', 'memory'}:
            raise Invalid('Unknown bounded corpus')
        if db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] >= MAX_RECORDS:
            raise Invalid('Fictional corpus capacity 128 reached; use a new fixture database')

    def _validate_schema(self, db):
        expected = {
            'meta': 'singleton fence',
            'sources': 'id revision owner scope speaker origin episode kind value conditions uses parents valid expiry supersedes contradiction evidence freshness',
            'chains': 'id revision state cancel_generation',
            'tasks': 'id chain_id revision state owner scope request deliverables source_refs operation_id',
            'results': 'operation_id task_id stamp payload digest available evidence',
            'outbox': 'id chain_id revision kind stamp completed reason',
            'memory': 'id owner scope kind value conditions valid',
            'supports': 'memory_id cluster source_id source_revision refs original_task',
            'audit': 'id kind entity revision fence status',
        }
        if self.mode == 'offline':
            expected['offline_operations'] = 'task_id projection projection_digest'
        if self.mode == 'subject-aware':
            expected['subject_attribution'] = 'source_id source_revision subject speaker origin quote_speaker'
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables != set(expected):
            raise Invalid(f'Malformed/foreign schema-v{self.schema_version} table set')
        for table, columns in expected.items():
            actual = [row[1] for row in db.execute(f'PRAGMA table_info({table})')]
            if actual != columns.split():
                raise Invalid(f'Malformed schema-v{self.schema_version} columns')

    @staticmethod
    def _decode_refs(value, *, _loads=None):
        try:
            rows = (json.loads if _loads is None else _loads)(value)
            if not isinstance(rows, list) or len(rows) > 16:
                raise Invalid('Malformed support source closure')
            if type(rows) is list and not rows:
                return ()
            result = []
            for row in rows:
                if (not isinstance(row, list) or len(row) != 3 or
                        not isinstance(row[0], str) or len(row[0]) != 32 or
                        type(row[1]) is not int or row[1] < 1):
                    raise Invalid('Malformed source revision')
                uses = Engine._uses(row[2])
                if list(uses) != row[2]:
                    raise Invalid('Noncanonical source uses')
                result.append((row[0], row[1], uses))
            if (len(result) > 1 or result and type(result[0][0]) is not str) and len({x[0] for x in result}) != len(result):
                raise Invalid('Duplicate source lineage')
            return tuple(result)
        except (ValueError, TypeError, KeyError) as exc:
            raise Invalid('Malformed source closure JSON') from exc

    def _validate_metadata(self, db, **_private):
        _recall_context = _private.get('_recall_context')
        """Validate persisted policy/evidence before fence or housekeeping writes."""
        try:
            decoded = {}
            def source_json(value):
                if type(value) is not str:
                    return json.loads(value)
                if value not in decoded:
                    decoded[value] = json.loads(value)
                return decoded[value]
            for row in db.execute('SELECT * FROM sources').fetchall():
                freshness_data = source_json(row['freshness'])
                freshness = Freshness.parse(freshness_data, time.time())
                parents = self._decode_refs(row['parents'], _loads=source_json)
                refs = parents
                refs = tuple(sorted((*refs, (row['id'], row['revision'],
                                            tuple(source_json(row['uses']))))))
                evidence = json.loads(row['evidence'])
                validate_evidence(evidence, content=row['value'],
                                  refs=refs, source=row['id'], revision=row['revision'])
                if _recall_context is not None:
                    _recall_context.add_source(row, freshness, freshness_data['observed_at'], parents, evidence)
            del source_json, decoded
            if self.mode == 'subject-aware':
                for row in db.execute('SELECT a.*,s.revision,s.speaker AS source_speaker,s.origin AS source_origin FROM subject_attribution a LEFT JOIN sources s ON s.id=a.source_id').fetchall():
                    self._attribution(row['subject'], row['speaker'], row['origin'], row['quote_speaker'])
                    if row['revision'] != row['source_revision'] or row['speaker'] != row['source_speaker'] or row['origin'] != row['source_origin']:
                        raise Invalid('Subject attribution differs from source revision')
            for row in db.execute('SELECT refs FROM supports').fetchall():
                refs = self._decode_refs(row['refs'])
                if _recall_context is not None:
                    _recall_context.add_refs(row['refs'], refs)
            if self.mode == 'offline':
                for task in db.execute('SELECT id,deliverables FROM tasks'):
                    if json.loads(task['deliverables']) == ['offline-v1'] and db.execute('SELECT 1 FROM offline_operations WHERE task_id=?', (task['id'],)).fetchone() is None:
                        raise Invalid('Missing offline operation')
                for entry in db.execute('SELECT * FROM offline_operations'):
                    projection = json.loads(entry['projection'])
                    if digest(projection) != entry['projection_digest'] or set(projection) != {'version', 'request_digest', 'context_digest', 'sources', 'claims'} or projection['version'] != 'offline-v1':
                        raise Invalid('Malformed offline projection')
                    refs = self._decode_refs(encode(projection['sources']))
                    task = db.execute('SELECT * FROM tasks WHERE id=?', (entry['task_id'],)).fetchone()
                    if task is None or json.loads(task['deliverables']) != ['offline-v1'] or refs != self._decode_refs(task['source_refs']):
                        raise Invalid('Offline projection task mismatch')
                    for key in ('request_digest', 'context_digest'):
                        value = projection[key]
                        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                            raise Invalid('Malformed offline digest')
                    if task['request'] is not None and digest(task['request']) != projection['request_digest']:
                        raise Invalid('Offline request binding mismatch')
                    claims = projection['claims']
                    if not isinstance(claims, list) or len(claims) > 5:
                        raise Invalid('Malformed offline claims')
                    for claim in claims:
                        if not isinstance(claim, dict) or set(claim) != {'id', 'supports_digest', 'source_ids'} or not isinstance(claim['id'], str) or len(claim['id']) != 64 or not isinstance(claim['supports_digest'], str) or len(claim['supports_digest']) != 64 or not isinstance(claim['source_ids'], list) or len(claim['source_ids']) > 128 or any(not isinstance(x, str) or len(x) != 32 for x in claim['source_ids']) or claim['source_ids'] != sorted(set(claim['source_ids'])):
                            raise Invalid('Malformed offline claim')
                        current = self._valid_supports(db, claim['id'], task['owner'], task['scope'])
                        if current and digest(current) == claim['supports_digest']:
                            ids = sorted({ref[0] for support in current for ref in self._decode_refs(support[3])})
                            if ids != claim['source_ids']:
                                raise Invalid('Offline recall closure mismatch')
            for row in db.execute('SELECT * FROM results').fetchall():
                receipt = json.loads(row['evidence'])
                stamp = decode_stamp(row['stamp'])
                task = db.execute('SELECT deliverables FROM tasks WHERE id=?', (row['task_id'],)).fetchone()
                data = dict(receipt)
                identity = data.pop('id')
                if data.get('criterion') == 'offline-v1' and self.mode == 'offline':
                    entry = db.execute('SELECT * FROM offline_operations WHERE task_id=?', (row['task_id'],)).fetchone()
                    expected = {'criterion': 'offline-v1', 'digest': row['digest'], 'refs': json.loads(encode(stamp.sources)), 'source': None, 'revision': None, 'items': ['offline-v1'], 'independent_correctness': 'not-established', 'operation_id': row['operation_id'], 'projection_digest': entry['projection_digest'] if entry else None, 'verifier': 'offline-v1', 'criteria': 'offline-v1'}
                    if entry is None or data != expected or identity != digest(data) or row['available'] and digest(json.loads(row['payload'])) != row['digest']:
                        raise Invalid('Malformed offline receipt')
                    continue
                if (identity != digest(data) or set(data) != {
                        'criterion','digest','refs','source','revision','items','independent_correctness'}
                        or data['criterion'] != 'fixture-contract'
                        or data['digest'] != row['digest']
                        or data['refs'] != json.loads(encode(stamp.sources))
                        or data['items'] != json.loads(task['deliverables'])
                        or data['source'] is not None or data['revision'] is not None
                        or data['independent_correctness'] != 'not-established'
                        or row['available'] and digest(json.loads(row['payload'])) != row['digest']):
                    raise Invalid('Malformed fixture-contract receipt')
            if _recall_context is not None:
                _recall_context.capture(db)
        except (ValueError, TypeError, KeyError, IndexError, sqlite3.DatabaseError) as exc:
            raise Invalid('Malformed persisted prototype metadata') from exc

    def _source_report(self, db, sid, cache=None):
        cache = {} if cache is None else cache
        if sid in cache:
            return cache[sid]
        row = db.execute('SELECT * FROM sources WHERE id=?', (sid,)).fetchone()
        loads = db.loads if isinstance(db, recall_view.ScopedRecallRows) else json.loads
        data = loads(row['evidence'])
        parents = [self._source_report(db, ref[0], cache) for ref in loads(row['parents'])]
        report = {key: options[0] for key, options in DIMENSIONS.items()}
        report.update(assertions=data['assertions'], checks=data['checks'],
                      independent_correctness='not-established',
                      freshness=loads(row['freshness']),
                      basis={key: [] for key in DIMENSIONS})
        for key, options in DIMENSIONS.items():
            # A check is scoped to this exact item; owner acceptance has no check in this prototype.
            checks = [check for check in data['checks'] if
                      key == 'grounding' or key == 'checklist' and check['items']]
            if checks:
                report[key] = options[1]
                report['basis'][key] = [{'type': 'bounded-check', 'source': sid,
                                        'revision': row['revision'], 'check': c['id'],
                                        'criterion': c['criterion']} for c in checks]
            elif key == 'owner_acceptance':
                if not parents and data['assertions'][key] == options[1]:
                    report[key] = options[1]
                    report['basis'][key] = [{'type':'caller-assertion', 'source':sid,
                                            'revision':row['revision']}]
            elif (data['assertions'][key] == options[1] and
                  all(parent[key] == options[1] for parent in parents)):
                report[key] = options[1]
                report['basis'][key] = [{'type':'caller-assertion', 'source':sid,
                                        'revision':row['revision']}]
                for parent in parents:
                    report['basis'][key].extend(parent['basis'][key])
        # Complete ancestry can share parents. Keep provenance bounded and avoid repeated recursion.
        for key in DIMENSIONS:
            report['basis'][key] = list({encode(item): item for item in report['basis'][key]}.values())
        cache[sid] = report
        return report

    def source_evidence(self, source_id):
        """Current metadata admission; caller assertions are explicitly identified."""
        with self._transaction() as db:
            row = db.execute('SELECT owner,scope FROM sources WHERE id=?', (source_id,)).fetchone()
            if row is None:
                raise Stale('Unknown source')
            self._expand(db, [source_id], row['owner'], row['scope'], 'recall')
            return self._source_report(db, source_id)

    def check_literal(self, source_id, *, expected_value, items=()):
        """A bounded exact-source check, never owner authentication or factual truth."""
        # Reject malformed caller input before the state/expiry transaction.
        bounded_text(expected_value, 'expected literal')
        if not isinstance(items, (tuple, list)) or len(items) > 16:
            raise Invalid('At most 16 literal checklist items')
        items = tuple(items)
        for item in items:
            bounded_text(item, 'literal checklist item', 256)
        with self._transaction() as db:
            row = db.execute('SELECT * FROM sources WHERE id=?', (source_id,)).fetchone()
            if row is None:
                raise Stale('Unknown source')
            refs = self._expand(db, [source_id], row['owner'], row['scope'], 'reflect')
            receipt = literal_receipt(row['value'], expected_value, items, refs, source_id, row['revision'])
            data = json.loads(row['evidence'])
            data['checks'] = [receipt]
            db.execute('UPDATE sources SET evidence=? WHERE id=?', (encode(data), source_id))
            self._audit(db, 'literal-check', source_id, row['revision'], 'bounded-source-only')
            return receipt

    def add_source(self, *, value, owner, scope, conditions=None, episode,
                   speaker=None, origin='direct', kind='preference', parents=(),
                   uses=('result', 'reflect', 'recall'), expiry=None,
                   supersedes=None, contradiction=None, evidence=None,
                   semantics=None, volatility='stable', observed_at=DEFAULT,
                   _subject_attribution=None):
        for name, item in [('value', value), ('owner', owner), ('scope', scope),
                           ('episode', episode), ('origin', origin), ('kind', kind)]:
            bounded_text(item, name)
        speaker = owner if speaker is None else bounded_text(speaker, 'speaker')
        if _subject_attribution is not None:
            if self.mode != 'subject-aware':
                raise Invalid('Subject-aware mode required')
            subject, attributed_speaker, attributed_origin, quote_speaker = _subject_attribution
            self._attribution(subject, attributed_speaker, attributed_origin, quote_speaker)
            if speaker != attributed_speaker or origin != attributed_origin:
                raise Invalid('Subject attribution differs from source')
        conditions = self._context(conditions or {})
        uses = self._uses(uses)
        if not isinstance(parents, (tuple, list)):
            raise Invalid('Parents must be a bounded explicit sequence')
        parents = tuple(parents)
        if len(parents) > 16 or len(set(parents)) != len(parents):
            raise Invalid('At most 16 unique parents')
        if expiry is not None and (type(expiry) not in (int, float) or not float('-inf') < expiry < float('inf')):
            raise Invalid('Finite expiry required')
        evidence = new_evidence(evidence)
        # Pure input validation happens before any expiry/fence/state mutation.
        Freshness.create(semantics=semantics, volatility=volatility,
                         observed_at=observed_at, parents=(), now=time.time())
        if expiry is not None:
            expiry = timestamp(expiry, 'expiry')
        sid = uuid.uuid4().hex
        evidence = new_evidence(evidence['assertions'], source=sid, revision=1, content=value)
        with self._transaction() as db:
            self._capacity(db, 'sources')
            refs = self._expand(db, parents, owner, scope, 'result')
            parent_policies = [Freshness.parse(json.loads(db.execute(
                'SELECT freshness FROM sources WHERE id=?', (ref[0],)).fetchone()[0]), time.time())
                for ref in refs]
            freshness = Freshness.create(semantics=semantics, volatility=volatility,
                                         observed_at=observed_at, parents=parent_policies, now=time.time())
            links = []
            for link in (supersedes, contradiction):
                if link is None:
                    links.append(None)
                    continue
                bounded_text(link, 'source relationship ID', 32)
                related = db.execute('SELECT revision,owner,scope FROM sources WHERE id=?', (link,)).fetchone()
                if related is None or related['owner'] != owner or related['scope'] != scope:
                    raise Invalid('Source relationship must name an existing same-scope source ID')
                links.append(f'{link}:{related["revision"]}')
            db.execute('INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                       (sid, 1, owner, scope, speaker, origin, episode, kind, value,
                        encode(conditions), encode(uses), encode(refs), 1, expiry,
                        links[0], links[1], encode(evidence), encode(asdict(freshness))))
            if _subject_attribution is not None:
                db.execute('INSERT INTO subject_attribution VALUES(?,?,?,?,?,?)',
                           (sid, 1, subject, speaker, origin, quote_speaker))
            self._audit(db, 'source', sid, 1, 'created')
        return sid

    @staticmethod
    def _attribution(subject, speaker, origin, quote_speaker):
        for name, value in (('subject', subject), ('speaker', speaker)):
            bounded_text(value, name, 256)
            if not value.strip() or value != value.strip():
                raise Invalid(f'Explicit {name} required')
        if origin not in ('direct', 'quote', 'reported'):
            raise Invalid('Explicit source origin required')
        if origin == 'quote':
            bounded_text(quote_speaker, 'quote speaker', 256)
            if not quote_speaker.strip() or quote_speaker != quote_speaker.strip():
                raise Invalid('Explicit quote speaker required')
        elif quote_speaker is not None:
            raise Invalid('Quote speaker requires quote origin')
        return (subject, speaker, origin, quote_speaker)

    def add_subject_source(self, *, value, owner, scope, episode, subject, speaker,
                           origin, quote_speaker, **kwargs):
        """Persist caller-declared attribution, not inferred or verified identity."""
        if self.mode != 'subject-aware':
            raise Invalid('Subject-aware mode required')
        attribution = self._attribution(subject, speaker, origin, quote_speaker)
        return self.add_source(value=value, owner=owner, scope=scope, episode=episode,
                               speaker=speaker, origin=origin,
                               _subject_attribution=attribution, **kwargs)

    @staticmethod
    def _context(value):
        if not isinstance(value, dict) or len(value) > 16:
            raise Invalid('Context must have at most 16 conditions')
        for key, item in value.items():
            bounded_text(key, 'condition key', 128)
            bounded_text(item, 'condition value', 256)
        return value

    @staticmethod
    def _uses(uses):
        if not isinstance(uses, (tuple, list)) or len(uses) > 3:
            raise Invalid('At most three explicit source uses')
        uses = tuple(sorted(set(uses)))
        if any(item not in {'result', 'reflect', 'recall'} for item in uses):
            raise Invalid('Unknown source use restriction')
        return uses

    def _expand(self, db, sources, owner, scope, purpose):
        found = {}
        pending = list(sources)
        loads = db.loads if isinstance(db, recall_view.ScopedRecallRows) else json.loads
        facts = db.context if isinstance(db, recall_view.ScopedRecallRows) else None
        while pending:
            sid = pending.pop()
            if sid in found:
                continue
            row = db.execute('SELECT * FROM sources WHERE id=?', (sid,)).fetchone()
            if row is None or not row['valid'] or row['owner'] != owner or row['scope'] != scope:
                raise Stale('Source missing, invalid or outside owner/scope')
            if facts is None:
                Freshness.parse(loads(row['freshness']), time.time()).require_current_use(time.time())
            else:
                prepared = facts.prepare_freshness(row['freshness'], loads)
                now = time.time()
                facts.parse_freshness(prepared, now).require_current_use(time.time())
                facts.dynamic_guard()
            uses = tuple(loads(row['uses']))
            expired = purpose not in uses or row['expiry'] is not None and row['expiry'] <= time.time()
            if facts is not None:
                facts.dynamic_guard()
            if expired:
                raise Stale('Source permission or expiry failed')
            found[sid] = (sid, row['revision'], uses)
            parents = loads(row['parents'])
            for parent in parents:
                current = db.execute('SELECT revision FROM sources WHERE id=?', (parent[0],)).fetchone()
                if current is None or current[0] != parent[1]:
                    raise Stale('Derived source ancestry changed')
                pending.append(parent[0])
            if len(found) + len(set(pending) - set(found)) > 16:
                raise Invalid('At most 16 complete source lineage entries')
        return tuple(sorted(found.values()))

    def _validate_projection(self, db, task, projection):
        if task['request'] is None or digest(task['request']) != projection['request_digest']:
            raise Stale('Offline request changed')
        for claim in projection['claims']:
            row = db.execute('SELECT * FROM memory WHERE id=?', (claim['id'],)).fetchone()
            if row is None or not row['valid'] or row['owner'] != task['owner'] or row['scope'] != task['scope']:
                raise Stale('Offline recall invalidated')
            supports = self._valid_supports(db, claim['id'], task['owner'], task['scope'])
            if not supports or digest(supports) != claim['supports_digest']:
                raise Stale('Offline recall support changed')

    def request_offline(self, *, request, owner, scope, sources=(), context=None):
        if self.mode != 'offline':
            raise Unavailable('Offline mode required')
        self.authority.require('local-result')
        bounded_text(request, 'request', 4000)
        bounded_text(owner, 'owner')
        bounded_text(scope, 'scope')
        context = self._context(context if context is not None else {})
        if not isinstance(sources, (tuple, list)) or len(sources) > 16 or len(set(sources)) != len(sources):
            raise Invalid('At most 16 unique sources')
        task_id, chain_id, operation = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
        with self._transaction() as db:
            self._capacity(db, 'tasks')
            refs = self._expand(db, sources, owner, scope, 'result')
            claims = []
            for row in db.execute('SELECT * FROM memory WHERE valid=1 AND owner=? AND scope=? ORDER BY id', (owner, scope)).fetchall():
                if not all(context.get(k) == v for k, v in json.loads(row['conditions']).items()):
                    continue
                supports = self._valid_supports(db, row['id'], owner, scope)
                if supports:
                    closures = sorted({ref[0] for support in supports for ref in self._decode_refs(support[3])})
                    claims.append({'id': row['id'], 'supports_digest': digest(supports), 'source_ids': closures})
                if len(claims) == 5:
                    break
            projection = {'version':'offline-v1', 'request_digest':digest(request), 'context_digest':digest(context),
                          'sources':json.loads(encode(refs)), 'claims':claims}
            db.execute('INSERT INTO chains VALUES(?,1,?,0)', (chain_id, 'requested'))
            db.execute('INSERT INTO tasks VALUES(?,?,1,?,?,?,?,?,?,?)',
                       (task_id, chain_id, 'requested', owner, scope, request, encode(['offline-v1']), encode(refs), operation))
            db.execute('INSERT INTO offline_operations VALUES(?,?,?)', (task_id, encode(projection), digest(projection)))
            self._audit(db, 'request', task_id, 1, 'requested')
        return task_id

    def _offline_input(self, task_id):
        with self._transaction() as db:
            task = self._task(db, task_id)
            stamp = self._stamp(task)
            self._validate(db, stamp, 'result')
            entry = db.execute('SELECT * FROM offline_operations WHERE task_id=?', (task_id,)).fetchone()
            if entry is None or task['state'] != 'requested':
                raise Stale('Offline task unavailable')
            projection = json.loads(entry['projection'])
            values = [{'type':'source', 'id':ref[0], 'value':db.execute('SELECT value FROM sources WHERE id=?', (ref[0],)).fetchone()[0]} for ref in stamp.sources]
            values += [{'type':'recall', 'id':claim['id'], 'value':db.execute('SELECT value FROM memory WHERE id=?', (claim['id'],)).fetchone()[0]} for claim in projection['claims']]
            return stamp, task['operation_id'], task['request'], values, entry['projection_digest']

    def _reconcile_offline(self, task_id, stamp, operation):
        with self._transaction() as db:
            row = db.execute('SELECT * FROM results WHERE task_id=? AND operation_id=?', (task_id, operation)).fetchone()
            if row is None or not row['available']:
                raise Stale('Offline operation unavailable')
            final = decode_stamp(row['stamp'])
            self._validate(db, final, 'result', ignore_fence=True)
            original = replace(final, task_revision=final.task_revision-1, chain_revision=final.chain_revision-1, fence=self.fence)
            if original != stamp:
                raise Stale('Offline reconciliation lineage differs')
            return Artifact(task_id, operation, replace(final, fence=self.fence))

    def execute_offline(self, task_id, *, deadline_seconds=5, crash=None, _provider=None):
        if self.mode != 'offline':
            raise Unavailable('Offline mode required')
        if type(deadline_seconds) not in (int, float) or not 0 < deadline_seconds <= 30:
            raise Invalid('Offline deadline must be within 30 seconds')
        deadline = time.monotonic() + deadline_seconds
        # Private injection is for trusted offline tests only; built-in is pure.
        provider = FictionalProvider() if _provider is None else _provider
        stamp, operation, request, values, projection_digest = self._offline_input(task_id)
        if len(encode([request, values]).encode('utf-8')) > 65536:
            raise Invalid('Offline input budget exceeded')
        invocation = provider.first(request, tuple(dict(v) for v in values))
        if time.monotonic() >= deadline:
            raise Unavailable('Offline deadline exceeded')
        if not isinstance(invocation, dict) or set(invocation) != {'tool', 'arguments'} or invocation['tool'] != 'read_sources':
            raise Invalid('Unknown or malformed tool invocation')
        validate_tool_arguments(invocation['arguments'])
        try:
            _, _, _, current_values, _ = self._offline_input(task_id)
        except Stale:
            return self._reconcile_offline(task_id, stamp, operation)
        tool_result = read_sources(invocation['arguments'], current_values)
        try:
            self._offline_input(task_id)
        except Stale:
            return self._reconcile_offline(task_id, stamp, operation)
        result = provider.second(request, tool_result)
        if time.monotonic() >= deadline:
            raise Unavailable('Offline deadline exceeded')
        if not isinstance(result, dict) or set(result) != {'brief'} or not isinstance(result['brief'], str):
            raise Invalid('Malformed offline result')
        result = dict(result)
        if len(result['brief'].encode('utf-8')) > 4096:
            raise Invalid('Offline output byte budget exceeded')
        verify_offline(request, values, result)
        if time.monotonic() >= deadline:
            raise Unavailable('Offline deadline exceeded')
        with self._transaction() as db:
            if time.monotonic() >= deadline:
                raise Unavailable('Offline deadline exceeded')
            existing = db.execute('SELECT * FROM results WHERE operation_id=? AND task_id=?', (operation, task_id)).fetchone()
            if existing is not None:
                final = decode_stamp(existing['stamp'])
                self._validate(db, final, 'result', ignore_fence=True)
                original = replace(final, task_revision=final.task_revision-1, chain_revision=final.chain_revision-1, fence=self.fence)
                if stamp != original or not existing['available'] or json.loads(existing['payload']) != result:
                    raise Stale('Offline receipt retry differs or is unavailable')
                return Artifact(task_id, operation, replace(final, fence=self.fence))
            task = self._validate(db, stamp, 'result')
            if task['state'] != 'requested':
                raise Stale('Offline operation already completed')
            db.execute("UPDATE tasks SET state='satisfied',revision=revision+1 WHERE id=?", (task_id,))
            db.execute("UPDATE chains SET state='satisfied',revision=revision+1 WHERE id=?", (task['chain_id'],))
            final = self._stamp(self._task(db, task_id))
            data = {'criterion':'offline-v1', 'digest':digest(result), 'refs':json.loads(encode(final.sources)),
                    'source':None, 'revision':None, 'items':['offline-v1'], 'independent_correctness':'not-established',
                    'operation_id':operation, 'projection_digest':projection_digest, 'verifier':'offline-v1', 'criteria':'offline-v1'}
            receipt = {'id':digest(data), **data}
            db.execute('INSERT INTO results VALUES(?,?,?,?,?,1,?)', (operation, task_id, stamp_json(final), encode(result), digest(result), encode(receipt)))
            db.execute('INSERT INTO outbox(id,chain_id,revision,kind,stamp) VALUES(?,?,?,?,?)', (uuid.uuid4().hex, task['chain_id'], final.chain_revision, 'satisfied', stamp_json(final)))
            self._audit(db, 'satisfaction', task_id, final.task_revision, 'verified-available')
            self._fault(crash)
            return Artifact(task_id, operation, final)

    def request(self, *, request, sources=(), owner, scope, deliverables=('brief',)):
        self.authority.require('local-result')
        bounded_text(request, 'request', 4000)
        bounded_text(owner, 'owner')
        bounded_text(scope, 'scope')
        if not isinstance(sources, (tuple, list)) or not isinstance(deliverables, (tuple, list)):
            raise Invalid('Sources/deliverables require bounded explicit sequences')
        sources, deliverables = tuple(sources), tuple(deliverables)
        if len(sources) > 16 or len(set(sources)) != len(sources):
            raise Invalid('At most 16 unique sources')
        if not 1 <= len(deliverables) <= 16 or len(set(deliverables)) != len(deliverables):
            raise Invalid('At most 16 unique deliverables')
        fixture_outputs(request, deliverables, [])
        tid, cid, operation = uuid.uuid4().hex, uuid.uuid4().hex, uuid.uuid4().hex
        with self._transaction() as db:
            self._capacity(db, 'tasks')
            refs = self._expand(db, sources, owner, scope, 'result')
            db.execute('INSERT INTO chains VALUES(?,1,?,0)', (cid, 'requested'))
            db.execute('INSERT INTO tasks VALUES(?,?,1,?,?,?,?,?,?,?)',
                       (tid, cid, 'requested', owner, scope, request, encode(deliverables), encode(refs), operation))
            self._audit(db, 'request', tid, 1, 'requested')
        return tid

    def _task(self, db, task_id):
        row = db.execute('SELECT t.*,c.revision AS chain_revision,c.cancel_generation,c.state AS chain_state FROM tasks t JOIN chains c ON c.id=t.chain_id WHERE t.id=?', (task_id,)).fetchone()
        if row is None:
            raise Stale('Unknown task')
        return row

    def _stamp(self, task):
        refs = tuple((x[0], x[1], tuple(x[2])) for x in json.loads(task['source_refs']))
        return InputStamp(task['id'], task['revision'], task['chain_id'],
                          task['chain_revision'], task['cancel_generation'], self.fence,
                          refs, task['owner'], task['scope'])

    def _validate(self, db, stamp, purpose, *, ignore_fence=False):
        if not isinstance(stamp, InputStamp) or stamp.sources is None:
            raise Stale('Missing RM01 InputStamp/lineage')
        if not ignore_fence and stamp.fence != self.fence:
            raise Stale('Old engine fence')
        task = self._task(db, stamp.task_id)
        expected = self._stamp(task)
        if replace(stamp, fence=self.fence) != expected:
            raise Stale('Task/chain/cancel/source lineage differs')
        if task['state'] in {'cancelled', 'invalidated'}:
            raise Stale('Task cancelled or invalidated')
        refs = self._expand(db, [x[0] for x in stamp.sources], stamp.owner, stamp.scope, purpose)
        if refs != stamp.sources:
            raise Stale('Source revisions or restrictions changed')
        if self.mode == 'offline':
            entry = db.execute('SELECT projection FROM offline_operations WHERE task_id=?', (task['id'],)).fetchone()
            if entry is not None:
                self._validate_projection(db, task, json.loads(entry['projection']))
        return task

    def dispatch(self, task_id):
        with self._transaction() as db:
            task = self._task(db, task_id)
            stamp = self._stamp(task)
            self._validate(db, stamp, 'result')
            if task['state'] != 'requested':
                raise Stale('Only requested task can dispatch')
            values = [db.execute('SELECT value FROM sources WHERE id=?', (s[0],)).fetchone()[0] for s in stamp.sources]
            request, deliverables, operation = task['request'], json.loads(task['deliverables']), task['operation_id']
        outputs = fixture_outputs(request, deliverables, values)
        return Proposal(task_id, operation, stamp, outputs)

    @staticmethod
    def _fault(crash):
        if crash == 'before_commit':
            raise RuntimeError('Synthetic precommit crash injection')
        if crash == 'exit_before_commit':
            os._exit(71)
        if crash is not None:
            raise Invalid('Unknown synthetic fault point')

    def publish(self, proposal, *, crash=None):
        if (not isinstance(proposal, Proposal) or not isinstance(proposal.stamp, InputStamp)
                or proposal.stamp.sources is None or proposal.stamp.fence != self.fence
                or proposal.task_id != proposal.stamp.task_id):
            raise Stale('Missing result proposal lineage')
        if not isinstance(proposal.outputs, dict) or len(proposal.outputs) > 16:
            raise Invalid('Malformed worker outputs')
        # Freeze the exact immutable string values verified and later committed.
        outputs = dict(proposal.outputs)
        if any(not isinstance(k, str) or not isinstance(v, str) or len(v) > 4096 for k, v in outputs.items()):
            raise Invalid('Malformed worker output values')
        # Independent verifier outside commit transaction; commit revalidates stamp.
        with self._transaction() as db:
            current = db.execute('SELECT * FROM results WHERE operation_id=?', (proposal.operation_id,)).fetchone()
            if current is not None:
                handle = Artifact(current['task_id'], current['operation_id'], decode_stamp(current['stamp']))
                self._validate(db, handle.stamp, 'result', ignore_fence=True)
                original = replace(handle.stamp, task_revision=handle.stamp.task_revision - 1,
                                   chain_revision=handle.stamp.chain_revision - 1, fence=self.fence)
                if proposal.stamp != original or proposal.task_id != current['task_id']:
                    raise Stale('Receipt retry lacks original proposal lineage')
                if not current['available']:
                    raise Stale('Existing receipt invalidated')
                if outputs != json.loads(current['payload']):
                    raise Invalid('Receipt identity cannot be reused for changed outputs')
                return replace(handle, stamp=replace(handle.stamp, fence=self.fence))
            task = self._validate(db, proposal.stamp, 'result')
            if task['state'] != 'requested' or proposal.task_id != task['id'] or proposal.operation_id != task['operation_id']:
                raise Stale('Proposal identity/state differs')
            request, deliverables = task['request'], json.loads(task['deliverables'])
            values = [db.execute('SELECT value FROM sources WHERE id=?', (s[0],)).fetchone()[0] for s in proposal.stamp.sources]
        verify(request, deliverables, values, outputs)
        payload = encode(outputs)
        with self._transaction() as db:
            task = self._validate(db, proposal.stamp, 'result')
            if task['state'] != 'requested':
                raise Stale('Conditional task revision lost')
            changed = db.execute('UPDATE tasks SET state=?,revision=revision+1 WHERE id=? AND revision=? AND state=?',
                                 ('satisfied', task['id'], proposal.stamp.task_revision, 'requested')).rowcount
            if changed != 1:
                raise Stale('Task CAS lost')
            db.execute('UPDATE chains SET state=?,revision=revision+1 WHERE id=? AND revision=?',
                       ('satisfied', task['chain_id'], proposal.stamp.chain_revision))
            final_stamp = self._stamp(self._task(db, task['id']))
            receipt = check_receipt(criterion='fixture-contract', content=outputs,
                                    refs=final_stamp.sources, items=deliverables)
            db.execute('INSERT INTO results VALUES(?,?,?,?,?,1,?)',
                       (proposal.operation_id, task['id'], stamp_json(final_stamp), payload,
                        digest(outputs), encode(receipt)))
            db.execute('INSERT INTO outbox(id,chain_id,revision,kind,stamp) VALUES(?,?,?,?,?)',
                       (uuid.uuid4().hex, task['chain_id'], final_stamp.chain_revision, 'satisfied', stamp_json(final_stamp)))
            self._audit(db, 'satisfaction', task['id'], final_stamp.task_revision, 'verified-available')
            self._fault(crash)
            return Artifact(task['id'], proposal.operation_id, final_stamp)

    def read_artifact(self, handle, *, include_evidence=False):
        if (not isinstance(handle, Artifact) or not isinstance(handle.stamp, InputStamp)
                or handle.task_id != handle.stamp.task_id):
            raise Stale('Artifact handle lacks lineage')
        with self._transaction() as db:
            self._validate(db, handle.stamp, 'result')
            result = db.execute('SELECT * FROM results WHERE operation_id=? AND task_id=?', (handle.operation_id, handle.task_id)).fetchone()
            if result is None or not result['available']:
                raise Stale('Artifact unavailable')
            if replace(decode_stamp(result['stamp']), fence=self.fence) != handle.stamp:
                raise Stale('Artifact receipt stamp differs')
            # Delivery/admission linearizes here, serialized with invalidation.
            outputs = json.loads(result['payload'])
            if include_evidence:
                return {'outputs': outputs, 'evidence': json.loads(result['evidence'])}
            return outputs

    def result_handle(self, task_id):
        """Reconcile a committed local receipt, never resubmit an effect."""
        with self._transaction() as db:
            row = db.execute('SELECT * FROM results WHERE task_id=?', (task_id,)).fetchone()
            if row is None or not row['available']:
                raise Stale('No current local receipt')
            original = decode_stamp(row['stamp'])
            self._validate(db, original, 'result', ignore_fence=True)
            return Artifact(task_id, row['operation_id'], replace(original, fence=self.fence))

    def status(self, task_id):
        with self._transaction() as db:
            task = self._task(db, task_id)
            return {key: task[key] for key in ('id', 'revision', 'chain_id', 'chain_revision', 'state', 'cancel_generation')}

    def cancel(self, task_id):
        with self._transaction() as db:
            task = self._task(db, task_id)
            # Completed evidence is historical; cancellation of done work is a no-op.
            if task['state'] == 'satisfied':
                return 'already-completed'
            db.execute("UPDATE tasks SET state='cancelled',revision=revision+1 WHERE id=?", (task_id,))
            db.execute("UPDATE chains SET state='cancelled',revision=revision+1,cancel_generation=cancel_generation+1 WHERE id=?", (task['chain_id'],))
            self._audit(db, 'cancel', task_id, task['revision'] + 1, 'cancelled')
        return 'cancelled'

    def _candidates(self, db, stamp):
        rows = [dict(db.execute('SELECT * FROM sources WHERE id=?', (sid,)).fetchone())
                for sid, _, _ in stamp.sources]
        return self._extract_candidates(db, rows)

    def _extract_candidates(self, db, rows):
        candidates = []
        for row in rows:
            if self.mode == 'subject-aware':
                attribution = db.execute('SELECT * FROM subject_attribution WHERE source_id=?', (row['id'],)).fetchone()
                if (attribution is None or attribution['source_revision'] != row['revision']
                        or attribution['subject'] != row['owner']
                        or attribution['speaker'] != row['owner']
                        or attribution['origin'] != 'direct' or attribution['quote_speaker'] is not None):
                    continue
            if (row['speaker'] == row['owner'] and row['origin'] == 'direct'
                    and row['kind'] in {'preference', 'terminology'} and not json.loads(row['parents'])):
                candidates.append((row['id'], row['revision'], row['owner'], row['scope'], row['kind'],
                                   row['value'], row['conditions'], row['episode']))
        return tuple(candidates)

    def prepare_reflection(self):
        with self._transaction() as db:
            for event in db.execute('SELECT * FROM outbox WHERE completed=0 ORDER BY rowid LIMIT 16').fetchall():
                original = decode_stamp(event['stamp'])
                try:
                    self._validate(db, original, 'reflect', ignore_fence=True)
                except Stale:
                    db.execute("UPDATE outbox SET completed=1,reason='no-claim-invalidated' WHERE id=?", (event['id'],))
                    continue
                stamp = replace(original, fence=self.fence)
                rows = [dict(db.execute('SELECT * FROM sources WHERE id=?', (sid,)).fetchone())
                        for sid, _, _ in stamp.sources]
                event_id = event['id']
                candidates = self._extract_candidates(db, rows)
                break
            else:
                return None
        # The bounded candidate snapshot is computed/prepared before later commit.
        return Reflection(event_id, stamp, candidates)

    def commit_reflection(self, packet, *, defer=False, crash=None):
        if not isinstance(packet, Reflection):
            raise Stale('Missing reflection packet')
        with self._transaction() as db:
            self._validate(db, packet.stamp, 'reflect')
            event = db.execute('SELECT * FROM outbox WHERE id=?', (packet.event_id,)).fetchone()
            if event is None or decode_stamp(event['stamp']).task_id != packet.stamp.task_id:
                raise Stale('Reflection event mismatch')
            if event['completed']:
                return 'completed'
            if defer:
                return 'deferred'
            if packet.candidates != self._candidates(db, packet.stamp):
                raise Stale('Reflection candidate derivation differs')
            for sid, revision, owner, scope, kind, value, conditions, episode in packet.candidates:
                semantics = json.loads(db.execute('SELECT freshness FROM sources WHERE id=?', (sid,)).fetchone()[0])['semantics']
                claim = hashlib.sha256(encode((owner, scope, kind, value, conditions, semantics)).encode()).hexdigest()
                if db.execute('SELECT id FROM memory WHERE id=?', (claim,)).fetchone() is None:
                    self._capacity(db, 'memory')
                db.execute('INSERT OR IGNORE INTO memory VALUES(?,?,?,?,?,?,1)', (claim, owner, scope, kind, value, conditions))
                # Invalidated claim may only reactivate on explicit fresh valid evidence.
                db.execute('UPDATE memory SET value=?,conditions=?,valid=1 WHERE id=?', (value, conditions, claim))
                refs = self._expand(db, [sid], owner, scope, 'reflect')
                db.execute('INSERT OR IGNORE INTO supports VALUES(?,?,?,?,?,?)',
                           (claim, episode, sid, revision, encode(refs), packet.stamp.task_id))
            db.execute("UPDATE outbox SET completed=1,reason=? WHERE id=?", ('learned' if packet.candidates else 'no-new-claim', packet.event_id))
            self._audit(db, 'reflection', packet.event_id, packet.stamp.chain_revision, 'completed')
            self._fault(crash)
        return 'completed'

    def pump(self, *, limit=16):
        bounded_count(limit, 16, 'reflection limit')
        outcomes = []
        for _ in range(limit):
            packet = self.prepare_reflection()
            if packet is None:
                break
            outcomes.append(self.commit_reflection(packet))
        return outcomes

    def _valid_supports(self, db, memory_id, owner, scope):
        """Committed claims use their actual support, never the original whole task."""
        permitted = []
        loads = db.loads if isinstance(db, recall_view.ScopedRecallRows) else json.loads
        facts = db.context if isinstance(db, recall_view.ScopedRecallRows) else None
        for row in db.execute('SELECT * FROM supports WHERE memory_id=? ORDER BY cluster', (memory_id,)).fetchall():
            if facts is not None and type(row['refs']) is str and row['refs'] in facts.refs:
                refs = facts.refs[row['refs']]
            else:
                refs = self._decode_refs(row['refs'], _loads=loads)
            try:
                current = self._expand(db, [row['source_id']], owner, scope, 'recall')
            except Stale:
                continue
            if current != refs:
                continue
            source = db.execute('SELECT * FROM sources WHERE id=?', (row['source_id'],)).fetchone()
            # A support identity cannot authorize another value/condition/kind.
            memory = db.execute('SELECT * FROM memory WHERE id=?', (memory_id,)).fetchone()
            if (source['revision'] != row['source_revision'] or
                    any(source[key] != memory[key] for key in ('value','kind','conditions'))):
                continue
            if self.mode == 'subject-aware':
                attribution = db.execute('SELECT * FROM subject_attribution WHERE source_id=?', (row['source_id'],)).fetchone()
                if (attribution is None or attribution['source_revision'] != source['revision']
                        or attribution['subject'] != owner or attribution['speaker'] != owner
                        or attribution['origin'] != 'direct' or attribution['quote_speaker'] is not None):
                    continue
            deferred = facts.report(db, source, row, attribution) if facts is not None else None
            report = deferred if deferred is not None else encode(self._source_report(db, row['source_id']))
            permitted.append((row['source_id'], row['source_revision'], row['cluster'],
                              row['refs'], report, row['original_task']))
        return tuple(permitted)

    @staticmethod
    def _claim_evidence(supports):
        result = {key: options[0] for key, options in DIMENSIONS.items()}
        result.update(independent_correctness='not-established',
                      basis={key: [] for key in DIMENSIONS})
        # Alternatives are independent support sets, not joint task dependencies.
        for support in supports:
            report = json.loads(support[4])
            for key in ('grounding','checklist'):
                if report[key] == DIMENSIONS[key][1]:
                    result[key] = report[key]
                    result['basis'][key].extend(report['basis'][key])
        # Acceptance belongs to the source item, never a newly learned claim.
        return result

    @staticmethod
    def _claim_freshness(supports):
        policies = [json.loads(item[4])['freshness'] for item in supports]
        semantics = {p['semantics'] for p in policies}
        if len(semantics) != 1:
            # Historical/current observations are distinct claims (identity includes policy semantics).
            raise Invalid('Mixed historical/current claim support')
        return {'semantics': policies[0]['semantics'],
                'alternatives': policies}

    def select_recall(self, *, owner, scope, context, limit=5):
        bounded_count(limit, 5, 'recall limit')
        bounded_text(owner, 'owner')
        bounded_text(scope, 'scope')
        context = self._context(context)
        with self._transaction() as db:
            entries = []
            # Permission/validity/context filtering precedes deterministic ID ranking.
            for row in db.execute('SELECT * FROM memory WHERE valid=1 AND owner=? AND scope=? ORDER BY id', (owner, scope)).fetchall():
                conditions = json.loads(row['conditions'])
                if not all(context.get(key) == value for key, value in conditions.items()):
                    continue
                supports = self._valid_supports(db, row['id'], owner, scope)
                if supports:
                    entries.append((row['id'], supports))
                if len(entries) == limit:
                    break
            return Recall(owner, scope, tuple(sorted(context.items())), self.fence, tuple(entries))

    def deliver_recall(self, packet):
        if not isinstance(packet, Recall) or packet.fence != self.fence:
            raise Stale('Missing/old recall lineage')
        if len(packet.entries) > 5:
            raise Invalid('Recall packet exceeds budget')
        with self._transaction() as db:
            return self._render_recall(db, packet)

    def _render_recall(self, db, packet):
        delivered = []
        for claim, supports in packet.entries:
            row = db.execute('SELECT * FROM memory WHERE id=?', (claim,)).fetchone()
            if row is None or not row['valid'] or row['owner'] != packet.owner or row['scope'] != packet.scope:
                raise Stale('Recall invalidated before delivery')
            if not all(dict(packet.context).get(k) == v for k, v in json.loads(row['conditions']).items()):
                raise Stale('Recall context differs')
            current = self._valid_supports(db, claim, packet.owner, packet.scope)
            if not supports or current != supports:
                raise Stale('Recall provenance changed before delivery')
            provenance = []
            for sid, revision, cluster, refs_json, report_json, original_task in supports:
                refs = self._decode_refs(refs_json)
                report = json.loads(report_json)
                attribution = None
                if self.mode == 'subject-aware':
                    a = db.execute('SELECT subject,speaker,origin,quote_speaker FROM subject_attribution WHERE source_id=?', (sid,)).fetchone()
                    attribution = dict(a)
                provenance.append({'source': sid, 'revision': revision, 'cluster': cluster,
                                   'derivation': [x[0] for x in refs],
                                   'owner': packet.owner, 'scope': packet.scope,
                                   'uses': list(next(x[2] for x in refs if x[0] == sid)),
                                   'original_task': original_task, 'evidence': report})
                if attribution is not None:
                    provenance[-1]['attribution'] = attribution
            delivered.append({'value': row['value'], 'kind': row['kind'], 'provenance': provenance,
                              'support_count': len(supports),
                              'evidence': self._claim_evidence(supports),
                              'freshness': self._claim_freshness(supports)})
        if self.mode == 'subject-aware':
            for item in delivered:
                item['subject'] = packet.owner
        return delivered

    def _relevant_entries(self, db, owner, scope, context, runs, limit, **_private):
        _recall_context = _private.get('_recall_context')
        ranked = []
        unique_query = frozenset(runs)
        rows = db.execute('SELECT * FROM memory WHERE valid=1 AND owner=? AND scope=? ORDER BY id', (owner, scope)).fetchall()
        view = ScopedRecallRows(db, owner, scope, rows) if _recall_context is None else ScopedRecallRows(db, owner, scope, rows, context=_recall_context)
        loads = view.loads if isinstance(view, recall_view.ScopedRecallRows) else json.loads
        for row in rows:
            if not all(context.get(k) == v for k, v in loads(row['conditions']).items()):
                continue
            supports = self._valid_supports(view, row['id'], owner, scope)
            if not supports:
                continue
            value, _ = score(runs, row['value'], _unique_query=unique_query)
            if value:
                ranked.append((row['id'], supports, value))
        result = tuple(sorted(ranked, key=lambda x: (-x[2], x[0]))[:limit])
        if _recall_context is not None:
            _recall_context.guard(self)
            projected = []
            for claim, supports, value in result:
                materialized = []
                for support in supports:
                    if type(support[4]) is recall_context.DeferredReport:
                        report = encode(self._source_report(view, support[0]))
                        support = (*support[:4], report, support[5])
                    materialized.append(support)
                projected.append((claim, tuple(materialized), value))
            result = tuple(projected)
            _recall_context.guard(self)
        return result

    def select_relevant_recall(self, *, owner, scope, context, query, limit=5):
        if type(query) is not QuerySpec:
            raise Invalid('Expected query specification')
        if type(query.policy) is str and query.policy == recall_graph.POLICY:
            return self._select_related_recall(owner, scope, context, query, limit)
        runs = query_tokens(query.text, query.policy)
        bounded_count(limit, 5, 'recall limit')
        bounded_text(owner, 'owner')
        bounded_text(scope, 'scope')
        context = self._context(context)
        if self.mode != 'subject-aware':
            raise Unavailable('Relevant recall requires subject-aware mode')
        facts = recall_context.enter(self, owner, scope)
        if facts is None:
            with self._transaction() as db:
                entries = self._relevant_entries(db, owner, scope, context, runs, limit)
                return RelevantRecall(owner, scope, tuple(sorted(context.items())), self.fence,
                                      query.policy, query.text, digest({'text': query.text, 'policy': query.policy}), limit, entries)
        try:
            with self._transaction(_recall_context=facts) as db:
                entries = self._relevant_entries(db, owner, scope, context, runs, limit, _recall_context=facts)
                packet = RelevantRecall(owner, scope, tuple(sorted(context.items())), self.fence,
                                        query.policy, query.text, digest({'text': query.text, 'policy': query.policy}), limit, entries)
                facts.guard(self)
                return packet
        except recall_context.RecallContextChanged:
            raise Stale('Relevant recall validation context changed') from None

    def deliver_relevant_recall(self, packet):
        if type(packet) is RelatedRecall:
            return self._deliver_related_recall(packet)
        if type(packet) is not RelevantRecall:
            raise Stale('Missing relevant recall lineage')
        runs = query_tokens(packet.query_text, packet.policy)
        bounded_count(packet.limit, 5, 'recall limit')
        bounded_text(packet.owner, 'owner')
        bounded_text(packet.scope, 'scope')
        if type(packet.context) is not tuple:
            raise Invalid('Invalid recall context')
        try:
            context = self._context(dict(packet.context))
        except (TypeError, ValueError):
            raise Invalid('Invalid recall context') from None
        if tuple(sorted(context.items())) != packet.context or packet.format != 'relevant-v1':
            raise Invalid('Invalid relevant recall format')
        if (type(packet.fence) is not int or type(packet.query_digest) is not str
                or packet.query_digest != digest({'text': packet.query_text, 'policy': packet.policy})
                or type(packet.entries) is not tuple or len(packet.entries) > packet.limit):
            raise Invalid('Invalid relevant recall packet')
        for entry in packet.entries:
            if (type(entry) is not tuple or len(entry) != 3 or type(entry[0]) is not str
                    or len(entry[0]) != 64 or any(c not in '0123456789abcdef' for c in entry[0])
                    or type(entry[1]) is not tuple or not 1 <= len(entry[1]) <= MAX_RECORDS
                    or type(entry[2]) is not int or not (1 <= entry[2] <= len(set(runs))
                        or len(runs) >= 2 and entry[2] == len(set(runs)) + 4)):
                raise Invalid('Invalid relevant recall entry')
            for support in entry[1]:
                if (type(support) is not tuple or len(support) != 6
                        or type(support[1]) is not int or support[1] < 1
                        or any(type(support[i]) is not str for i in (0, 2, 3, 4, 5))):
                    raise Invalid('Invalid relevant recall support')
                self._validate_relevant_support(support)
        if self.mode != 'subject-aware':
            raise Unavailable('Relevant recall requires subject-aware mode')
        facts = recall_context.enter(self, packet.owner, packet.scope)
        if facts is None:
            with self._transaction() as db:
                current = self._relevant_entries(db, packet.owner, packet.scope, context, runs, packet.limit)
                if packet.fence != self.fence or current != packet.entries:
                    raise Stale('Relevant recall snapshot changed')
                legacy = Recall(packet.owner, packet.scope, packet.context, packet.fence,
                                tuple((claim, supports) for claim, supports, _ in current))
                delivered = self._render_recall(db, legacy)
                for item, (_, _, value) in zip(delivered, current):
                    _, reason = score(runs, item['value'])
                    item['retrieval'] = dict(policy=packet.policy, score=value, reason=reason)
                return delivered
        try:
            with self._transaction(_recall_context=facts) as db:
                current = self._relevant_entries(db, packet.owner, packet.scope, context, runs, packet.limit, _recall_context=facts)
                if packet.fence != self.fence or current != packet.entries:
                    raise Stale('Relevant recall snapshot changed')
                legacy = Recall(packet.owner, packet.scope, packet.context, packet.fence,
                                tuple((claim, supports) for claim, supports, _ in current))
                delivered = self._render_recall(db, legacy)
                for item, (_, _, value) in zip(delivered, current):
                    _, reason = score(runs, item['value'])
                    item['retrieval'] = dict(policy=packet.policy, score=value, reason=reason)
                facts.guard(self)
                return delivered
        except recall_context.RecallContextChanged:
            raise Stale('Relevant recall validation context changed') from None

    def _related_packet(self, db, owner, scope, context, text, runs, limit):
        if db.execute('SELECT fence FROM meta').fetchone()[0] != self.fence:
            raise Stale('Related recall fence changed')
        eligible = []
        roots = set()
        for row in db.execute('SELECT * FROM memory WHERE valid=1 AND owner=? AND scope=? ORDER BY id',
                              (owner, scope)).fetchall():
            if not all(context.get(key) == value for key, value in json.loads(row['conditions']).items()):
                continue
            supports = self._valid_supports(db, row['id'], owner, scope)
            if supports:
                eligible.append((row['id'], supports, row['value']))
                roots.update((support[0], support[1]) for support in supports)
        links = []
        for sid, revision in sorted(roots):
            row = db.execute('SELECT revision,supersedes,contradiction FROM sources WHERE id=?', (sid,)).fetchone()
            if row is not None and row['revision'] == revision:
                links.append((sid, revision, row['supersedes'], row['contradiction']))
        ranking = recall_graph.rank_related(eligible=tuple(eligible), links=tuple(links), runs=runs,
            owner=owner, scope=scope, limit=limit)
        return RelatedRecall(format=recall_graph.FORMAT, owner=owner, scope=scope,
            context=tuple(sorted(context.items())), fence=self.fence, policy=recall_graph.POLICY,
            query_text=text, query_digest=digest({'text': text, 'policy': recall_graph.POLICY}), limit=limit,
            entries=ranking.selected_entries, paths=ranking.selected_paths, incomplete=ranking.incomplete)

    def _select_related_recall(self, owner, scope, context, query, limit):
        runs = query_tokens(query.text, 'lexical-v1')
        bounded_count(limit, 5, 'recall limit')
        bounded_text(owner, 'owner'); bounded_text(scope, 'scope')
        context = self._context(context)
        if self.mode != 'subject-aware':
            raise Unavailable('Related recall requires subject-aware mode')
        with self._transaction() as db:
            return self._related_packet(db, owner, scope, context, query.text, runs, limit)

    def _validate_related_packet(self, packet):
        if set(vars(packet)) != set(RelatedRecall.__dataclass_fields__):
            raise Invalid('Invalid related recall fields')
        if (type(packet.policy) is not str or packet.policy != recall_graph.POLICY or
                type(packet.format) is not str or packet.format != recall_graph.FORMAT):
            raise Invalid('Invalid related recall policy or format')
        runs = query_tokens(packet.query_text, 'lexical-v1')
        bounded_count(packet.limit, 5, 'recall limit')
        bounded_text(packet.owner, 'owner'); bounded_text(packet.scope, 'scope')
        if type(packet.context) is not tuple:
            raise Invalid('Invalid recall context')
        try:
            context = self._context(dict(packet.context))
        except (TypeError, ValueError):
            raise Invalid('Invalid recall context') from None
        if tuple(sorted(context.items())) != packet.context:
            raise Invalid('Invalid recall context')
        if (type(packet.fence) is not int or type(packet.query_digest) is not str or
                packet.query_digest != digest({'text': packet.query_text, 'policy': packet.policy}) or
                type(packet.entries) is not tuple or len(packet.entries) > packet.limit or
                type(packet.paths) is not tuple or len(packet.paths) != len(packet.entries) or
                type(packet.incomplete) is not bool):
            raise Invalid('Invalid related recall packet')
        identities = set()
        for entry in packet.entries:
            if (type(entry) is not tuple or len(entry) != 3 or type(entry[0]) is not str or
                    len(entry[0]) != 64 or any(c not in '0123456789abcdef' for c in entry[0]) or
                    entry[0] in identities or type(entry[1]) is not tuple or not 1 <= len(entry[1]) <= MAX_RECORDS or
                    type(entry[2]) is not int or not (1 <= entry[2] <= len(set(runs)) or
                        len(runs) >= 2 and entry[2] == len(set(runs)) + 4)):
                raise Invalid('Invalid related recall entry')
            identities.add(entry[0])
            self._validate_related_supports(entry[1])
        direct, adjacent = [], []
        earlier = {}
        for entry, path in zip(packet.entries, packet.paths):
            claim, supports, value = entry
            if path is None:
                if adjacent: raise Invalid('Related recall direct entries must precede neighbors')
                direct.append((-value, claim)); earlier[claim] = entry
                continue
            adjacent.append((-value, claim))
            if type(path) is not RelatedPath or set(vars(path)) != set(RelatedPath.__dataclass_fields__):
                raise Invalid('Invalid related recall path')
            self._validate_related_node(path.seed_claim, packet, False)
            self._validate_related_node(path.neighbor_claim, packet, False)
            self._validate_related_node(path.source_endpoint, packet, True)
            self._validate_related_node(path.target_endpoint, packet, True)
            if (type(path.seed_score) is not int or path.seed_score != value or
                    type(path.edge_type) is not str or path.edge_type not in ('supersedes', 'contradiction') or
                    path.neighbor_claim[3] != claim or path.seed_claim[3] == claim or
                    path.seed_claim[3] not in earlier):
                raise Invalid('Incoherent related recall path')
            self._validate_related_supports(path.seed_supports)
            seed = earlier[path.seed_claim[3]]
            if path.seed_score != seed[2] or path.seed_supports != seed[1]:
                raise Invalid('Incoherent related recall seed')
            a, b = path.source_endpoint[3:], path.target_endpoint[3:]
            seed_roots = {(row[0], row[1]) for row in seed[1]}
            neighbor_roots = {(row[0], row[1]) for row in supports}
            if not (a in seed_roots and b in neighbor_roots or b in seed_roots and a in neighbor_roots):
                raise Invalid('Related path endpoints require admitted support roots')
        if direct != sorted(direct) or adjacent != sorted(adjacent):
            raise Invalid('Invalid related recall order')
        return runs, context

    def _validate_related_supports(self, supports):
        if type(supports) is not tuple or not 1 <= len(supports) <= MAX_RECORDS:
            raise Invalid('Invalid related recall supports')
        for support in supports:
            if (type(support) is not tuple or len(support) != 6 or type(support[1]) is not int or
                    support[1] < 1 or any(type(support[i]) is not str for i in (0, 2, 3, 4, 5))):
                raise Invalid('Invalid related recall support')
            self._validate_relevant_support(support)

    @staticmethod
    def _validate_related_node(node, packet, source):
        if (type(node) is not tuple or len(node) != (5 if source else 4) or
                type(node[0]) is not str or type(node[3]) is not str):
            raise Invalid('Invalid related recall node')
        # Ownership labels inherit the same string semantics as the public API.
        bounded_text(node[1], 'owner')
        bounded_text(node[2], 'scope')
        if (node[0] != ('source' if source else 'claim') or node[1:3] != (packet.owner, packet.scope) or
                len(node[3]) != (32 if source else 64) or
                not source and any(c not in '0123456789abcdef' for c in node[3]) or
                source and (type(node[4]) is not int or node[4] < 1)):
            raise Invalid('Invalid related recall node')

    def _deliver_related_recall(self, packet):
        runs, context = self._validate_related_packet(packet)
        if self.mode != 'subject-aware':
            raise Unavailable('Related recall requires subject-aware mode')
        with self._transaction() as db:
            current = self._related_packet(db, packet.owner, packet.scope, context, packet.query_text, runs, packet.limit)
            if current != packet:
                raise Stale('Related recall snapshot changed')
            legacy = Recall(packet.owner, packet.scope, packet.context, packet.fence,
                            tuple((claim, supports) for claim, supports, _ in current.entries))
            delivered = self._render_recall(db, legacy)
            for item, (_, _, value), path in zip(delivered, current.entries, current.paths):
                if path is None:
                    _, reason = score(runs, item['value'])
                    retrieval = dict(policy=packet.policy, score=value, reason=reason, incomplete=packet.incomplete)
                else:
                    retrieval = dict(policy=packet.policy, score=value, reason='explicit-related', incomplete=packet.incomplete,
                        path=dict(seed_claim_id=path.seed_claim[3], edge_type=path.edge_type,
                                  source_id=path.source_endpoint[3], source_revision=path.source_endpoint[4],
                                  target_id=path.target_endpoint[3], target_revision=path.target_endpoint[4]))
                item['retrieval'] = retrieval
            return delivered

    def _validate_relevant_support(self, support):
        """Check internal packet encoding without database reads or maintenance."""
        sid, revision, cluster, refs_json, report_json, task = support
        if len(sid) != 32 or len(task) != 32:
            raise Invalid('Invalid relevant recall identity')
        bounded_text(cluster, 'support cluster')
        try:
            refs = self._decode_refs(refs_json)
        except RecursionError:
            raise Invalid('Invalid relevant recall closure') from None
        if not refs or not any(s == sid and r == revision for s, r, _ in refs) or encode(refs) != refs_json:
            raise Invalid('Invalid relevant recall closure')
        try:
            report = json.loads(report_json)
            if type(report) is not dict or set(report) != set(DIMENSIONS) | {'assertions', 'checks', 'independent_correctness', 'freshness', 'basis'}:
                raise Invalid('Invalid relevant recall report')
            if report['independent_correctness'] != 'not-established' or encode(report) != report_json:
                raise Invalid('Invalid relevant recall report')
            if type(report['assertions']) is not dict or set(report['assertions']) != set(DIMENSIONS):
                raise Invalid('Invalid relevant recall assertions')
            Assertions.parse(report['assertions'])
            Freshness.parse(report['freshness'], time.time())
            if type(report['basis']) is not dict or set(report['basis']) != set(DIMENSIONS):
                raise Invalid('Invalid relevant recall basis')
            identities = {(s, r) for s, r, _ in refs}
            for dimension, options in DIMENSIONS.items():
                basis = report['basis'][dimension]
                if report[dimension] not in options or type(basis) is not list or len(basis) > 16:
                    raise Invalid('Invalid relevant recall basis')
                for item in basis:
                    if type(item) is not dict or item.get('type') not in ('caller-assertion', 'bounded-check'):
                        raise Invalid('Invalid relevant recall basis')
                    keys = {'type', 'source', 'revision'} | ({'check', 'criterion'} if item['type'] == 'bounded-check' else set())
                    if set(item) != keys or type(item['revision']) is not int or (item['source'], item['revision']) not in identities:
                        raise Invalid('Invalid relevant recall basis')
                    if item['type'] == 'bounded-check' and (item['criterion'] != 'literal-extraction' or type(item['check']) is not str or len(item['check']) != 64):
                        raise Invalid('Invalid relevant recall basis')
            checks = report['checks']
            if type(checks) is not list or len(checks) > 1:
                raise Invalid('Invalid relevant recall checks')
            for check in checks:
                if type(check) is not dict or set(check) != {'id', 'criterion', 'digest', 'refs', 'source', 'revision', 'items', 'independent_correctness'}:
                    raise Invalid('Invalid relevant recall check')
                if (check['criterion'] != 'literal-extraction' or check['independent_correctness'] != 'not-established'
                        or check['source'] != sid or type(check['revision']) is not int or check['revision'] != revision
                        or type(check['digest']) is not str or len(check['digest']) != 64
                        or self._decode_refs(encode(check['refs'])) != refs
                        or check['id'] != digest({k: v for k, v in check.items() if k != 'id'})
                        or type(check['items']) is not list or len(check['items']) > 16):
                    raise Invalid('Invalid relevant recall check')
                for item in check['items']:
                    bounded_text(item, 'checked literal item', 256)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as error:
            raise Invalid('Invalid relevant recall report encoding') from error

    def _invalidate(self, db, source_id, *, mode, value=None, uses=None):
        root = db.execute('SELECT * FROM sources WHERE id=?', (source_id,)).fetchone()
        if root is None:
            raise Stale('Unknown source')
        if mode == 'expiry' and not root['valid']:
            return  # Ancestor invalidation may already have expired this descendant.
        if not root['valid'] and mode != 'forget':
            raise Stale('Cannot reconstruct inactive source')
        affected = {source_id}
        rows = db.execute('SELECT id,parents FROM sources').fetchall()
        # Parent refs already contain complete ancestry, so one bounded scan suffices.
        for row in rows:
            if any(x[0] == source_id for x in json.loads(row['parents'])):
                affected.add(row['id'])
        if self.mode == 'subject-aware':
            for sid in affected:
                db.execute('DELETE FROM subject_attribution WHERE source_id=?', (sid,))
        for sid in affected:
            if sid == source_id and mode == 'correct':
                db.execute('UPDATE sources SET revision=revision+1,value=?,supersedes=?,evidence=? WHERE id=?',
                           (value, f'{source_id}:{root["revision"]}', encode(new_evidence(source=sid, revision=root["revision"] + 1, content=value)), sid))
            elif sid == source_id and mode == 'restrict':
                db.execute('UPDATE sources SET revision=revision+1,uses=?,evidence=? WHERE id=?',
                           (encode(uses), encode(new_evidence(source=sid, revision=root["revision"] + 1, content=root["value"])), sid))
            else:
                db.execute("UPDATE sources SET revision=revision+1,value=NULL,conditions='{}',valid=0,evidence=? WHERE id=?",
                           (encode(new_evidence(source=sid, revision=db.execute('SELECT revision FROM sources WHERE id=?', (sid,)).fetchone()[0] + 1)), sid))
        for task in db.execute('SELECT * FROM tasks').fetchall():
            offline_refs = set()
            if self.mode == 'offline':
                entry = db.execute('SELECT projection FROM offline_operations WHERE task_id=?', (task['id'],)).fetchone()
                if entry:
                    claims = json.loads(entry['projection'])['claims']
                    offline_refs = {sid for claim in claims for sid in claim['source_ids']}
                    # Inspect durable support rows before deleting them; a stale evidence
                    # digest must not prevent scrubbing a dependent offline result.
                    for claim in claims:
                        for support in db.execute('SELECT refs FROM supports WHERE memory_id=?', (claim['id'],)):
                            offline_refs.update(ref[0] for ref in self._decode_refs(support['refs']))
            if offline_refs.intersection(affected) or any(x[0] in affected for x in json.loads(task['source_refs'])):
                # Historical verification metadata remains; future use is refused.
                db.execute('UPDATE results SET available=0,payload=NULL WHERE task_id=?', (task['id'],))
                if mode == 'forget' or (self.mode == 'offline' and entry is not None):
                    db.execute('UPDATE tasks SET request=NULL WHERE id=?', (task['id'],))
                if task['state'] == 'requested':
                    db.execute("UPDATE tasks SET state='invalidated',revision=revision+1 WHERE id=?", (task['id'],))
        for memory in db.execute('SELECT id FROM memory').fetchall():
            for support in db.execute('SELECT cluster,refs FROM supports WHERE memory_id=?', (memory['id'],)).fetchall():
                if any(x[0] in affected for x in self._decode_refs(support['refs'])):
                    db.execute('DELETE FROM supports WHERE memory_id=? AND cluster=?',
                               (memory['id'], support['cluster']))
            if db.execute('SELECT 1 FROM supports WHERE memory_id=?', (memory['id'],)).fetchone() is None:
                db.execute("UPDATE memory SET valid=0,value=NULL,conditions='{}' WHERE id=?", (memory['id'],))
        self._audit(db, mode, source_id, root['revision'] + 1, 'acknowledged')

    def _expire(self, db):
        for row in db.execute('SELECT id FROM sources WHERE valid=1 AND expiry IS NOT NULL AND expiry<=?', (time.time(),)).fetchall():
            self._invalidate(db, row['id'], mode='expiry')

    def correct(self, source_id, value):
        bounded_text(value, 'correction')
        with self._transaction() as db:
            self._invalidate(db, source_id, mode='correct', value=value)

    def correct_subject_source(self, source_id, value, *, subject, speaker, origin, quote_speaker):
        """Correction invalidates prior support and requires fresh declared attribution."""
        if self.mode != 'subject-aware':
            raise Invalid('Subject-aware mode required')
        bounded_text(value, 'correction')
        self._attribution(subject, speaker, origin, quote_speaker)
        with self._transaction() as db:
            self._invalidate(db, source_id, mode='correct', value=value)
            row = db.execute('SELECT revision FROM sources WHERE id=?', (source_id,)).fetchone()
            db.execute('UPDATE sources SET speaker=?,origin=? WHERE id=?', (speaker, origin, source_id))
            db.execute('INSERT INTO subject_attribution VALUES(?,?,?,?,?,?)',
                       (source_id, row['revision'], subject, speaker, origin, quote_speaker))

    def restrict(self, source_id, uses):
        uses = self._uses(uses)
        with self._transaction() as db:
            self._invalidate(db, source_id, mode='restrict', uses=uses)

    def forget(self, source_id):
        with self._transaction() as db:
            self._invalidate(db, source_id, mode='forget')
        return 'active-influence-removed; encrypted archive unavailable'

    def recover(self, source_id):
        raise Unavailable('Encrypted user-bound recovery archive unavailable')

    @staticmethod
    def capabilities():
        return {'provider': 'unavailable', 'budget': 'unavailable', 'voice': 'unavailable',
                'live_adapters': 'unavailable', 'archive': 'unavailable', 'authority': 'fixture-only'}

    def counts(self):
        with self._transaction() as db:
            result = {name: db.execute(f'SELECT count(*) FROM {name}').fetchone()[0] for name in ('outbox', 'results', 'supports')}
            result['memory'] = db.execute('SELECT count(*) FROM memory WHERE valid=1').fetchone()[0]
            result['completed_events'] = db.execute('SELECT count(*) FROM outbox WHERE completed=1').fetchone()[0]
            return result


recall_context.bind_stock(Engine)
