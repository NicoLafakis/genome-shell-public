"""Explicit opt-in Genome schema migrations and SQLite workload scaling benchmarks.

Pure Python 3.10+ standard library only. Leaves Engine.__init__'s refusal of
mismatched schemas completely intact; migrations only occur when explicitly
invoked through migrate_database(), after acquiring the OS Ownership lock,
verifying schema/integrity, and writing a verified byte-for-byte backup.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import time
import uuid

from .contracts import Invalid
from .engine import APPLICATION_ID, MAX_AUDIT, SCHEMA
from .ownership import Ownership


MODE_TO_VERSION = {'fixture': 2, 'offline': 3, 'subject-aware': 4}
VERSION_TO_MODE = {v: k for k, v in MODE_TO_VERSION.items()}
SUPPORTED_MIGRATIONS = frozenset({
    ('fixture', 'offline'),
    ('fixture', 'subject-aware'),
    ('offline', 'subject-aware'),
})

_CORE_TABLES = {
    'meta': 'singleton fence',
    'sources': (
        'id revision owner scope speaker origin episode kind value conditions '
        'uses parents valid expiry supersedes contradiction evidence freshness'
    ),
    'chains': 'id revision state cancel_generation',
    'tasks': 'id chain_id revision state owner scope request deliverables source_refs operation_id',
    'results': 'operation_id task_id stamp payload digest available evidence',
    'outbox': 'id chain_id revision kind stamp completed reason',
    'memory': 'id owner scope kind value conditions valid',
    'supports': 'memory_id cluster source_id source_revision refs original_task',
    'audit': 'id kind entity revision fence status',
}

_OFFLINE_TABLE_DDL = (
    'CREATE TABLE offline_operations '
    '(task_id TEXT PRIMARY KEY REFERENCES tasks(id), projection TEXT NOT NULL, projection_digest TEXT NOT NULL)'
)
_SUBJECT_TABLE_DDL = (
    'CREATE TABLE subject_attribution '
    '(source_id TEXT PRIMARY KEY REFERENCES sources(id), source_revision INTEGER NOT NULL, '
    'subject TEXT NOT NULL, speaker TEXT NOT NULL, origin TEXT NOT NULL, quote_speaker TEXT)'
)

_PRESERVED_CORE_TABLES = ('sources', 'chains', 'tasks', 'results', 'outbox', 'memory', 'supports')


def _expected_tables_for_mode(mode: str) -> dict[str, str]:
    expected = dict(_CORE_TABLES)
    if mode == 'offline':
        expected['offline_operations'] = 'task_id projection projection_digest'
    elif mode == 'subject-aware':
        expected['subject_attribution'] = 'source_id source_revision subject speaker origin quote_speaker'
    return expected


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _connect_readonly(path: Path) -> sqlite3.Connection:
    uri = path.resolve().as_uri() + '?mode=ro'
    db = sqlite3.connect(uri, uri=True, timeout=1.0, isolation_level=None)
    db.row_factory = sqlite3.Row
    return db


@dataclass(frozen=True)
class DatabaseInspection:
    path: str
    exists: bool
    size_bytes: int
    sha256: str
    application_id: int
    schema_version: int
    mode: str | None
    tables: tuple[str, ...]
    table_counts: dict[str, int]
    integrity_ok: bool
    foreign_keys_ok: bool
    schema_valid: bool
    notes: tuple[str, ...]


def inspect_database(path: str | Path) -> DatabaseInspection:
    """Inspect a Genome SQLite database strictly read-only without mutating a single byte."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise Invalid(f'Database file does not exist: {resolved}')

    size_bytes = resolved.stat().st_size
    digest_hex = _file_sha256(resolved)
    notes: list[str] = []

    try:
        with closing(_connect_readonly(resolved)) as db:
            app_id = int(db.execute('PRAGMA application_id').fetchone()[0])
            version = int(db.execute('PRAGMA user_version').fetchone()[0])
            integrity_rows = [r[0] for r in db.execute('PRAGMA integrity_check').fetchall()]
            integrity_ok = integrity_rows == ['ok']
            if not integrity_ok:
                notes.append(f'integrity_check_failed:{",".join(map(str, integrity_rows[:3]))}')
            fk_rows = db.execute('PRAGMA foreign_key_check').fetchall()
            foreign_keys_ok = len(fk_rows) == 0
            if not foreign_keys_ok:
                notes.append(f'foreign_key_violations:{len(fk_rows)}')

            table_names = tuple(
                sorted(row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())
            )
            counts: dict[str, int] = {}
            for tbl in table_names:
                escaped = tbl.replace('"', '""')
                counts[tbl] = int(db.execute(f'SELECT count(*) FROM "{escaped}"').fetchone()[0])

            mode = VERSION_TO_MODE.get(version) if app_id == APPLICATION_ID else None
            schema_valid = False
            if app_id != APPLICATION_ID:
                notes.append(f'foreign_application_id:{hex(app_id)}')
            elif mode is None:
                notes.append(f'unsupported_schema_version:{version}')
            else:
                expected = _expected_tables_for_mode(mode)
                if set(table_names) != set(expected):
                    notes.append('table_set_mismatch')
                else:
                    cols_ok = True
                    for tbl, expected_cols in expected.items():
                        actual_cols = [r[1] for r in db.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
                        if actual_cols != expected_cols.split():
                            notes.append(f'column_mismatch:{tbl}')
                            cols_ok = False
                    schema_valid = cols_ok
    except sqlite3.DatabaseError as exc:
        return DatabaseInspection(
            path=str(resolved),
            exists=True,
            size_bytes=size_bytes,
            sha256=digest_hex,
            application_id=0,
            schema_version=0,
            mode=None,
            tables=(),
            table_counts={},
            integrity_ok=False,
            foreign_keys_ok=False,
            schema_valid=False,
            notes=(f'sqlite_error:{exc}',),
        )

    return DatabaseInspection(
        path=str(resolved),
        exists=True,
        size_bytes=size_bytes,
        sha256=digest_hex,
        application_id=app_id,
        schema_version=version,
        mode=mode,
        tables=table_names,
        table_counts=counts,
        integrity_ok=integrity_ok,
        foreign_keys_ok=foreign_keys_ok,
        schema_valid=schema_valid,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class MigrationReport:
    source_path: str
    source_mode: str
    source_version: int
    target_mode: str
    target_version: int
    backup_path: str | None
    backup_sha256: str | None
    dry_run: bool
    preserved_row_counts: dict[str, int]
    unattributed_legacy_sources: tuple[str, ...]
    integrity_ok: bool
    foreign_keys_ok: bool
    steps_applied: tuple[str, ...]


def _choose_backup_path(source: Path, source_version: int, explicit: str | Path | None) -> Path:
    if explicit is not None:
        bp = Path(explicit).resolve()
        if bp == source:
            raise Invalid('backup_path cannot be the same as source_path')
        if not bp.parent.is_dir():
            raise Invalid('backup_path parent directory must exist')
        return bp
    base = source.with_name(f'{source.name}.v{source_version}.bak')
    if not base.exists():
        return base
    return source.with_name(f'{source.name}.v{source_version}.{int(time.time())}.{uuid.uuid4().hex[:6]}.bak')


def migrate_database(
    source_path: str | Path,
    target_mode: str,
    *,
    backup_path: str | Path | None = None,
    dry_run: bool = False,
) -> MigrationReport:
    """Explicit opt-in forward schema migration with Ownership lock and verified backup.

    Supported paths:
      - fixture (v2) -> offline (v3)
      - fixture (v2) -> subject-aware (v4)
      - offline (v3) -> subject-aware (v4) (refused if offline-v1 rows exist to avoid data loss)

    Legacy sources migrated to subject-aware (v4) are explicitly left unattributed
    (zero fabricated rows in subject_attribution) and listed in the MigrationReport.
    """
    if target_mode not in MODE_TO_VERSION:
        raise Invalid(f'Unknown target_mode: {target_mode!r}')
    resolved = Path(source_path).resolve()
    if not resolved.is_file():
        raise Invalid(f'Source database does not exist: {resolved}')

    # Acquire OS Ownership lock so no active Engine can race the migration.
    ownership = Ownership(resolved)
    try:
        inspection = inspect_database(resolved)
        if not inspection.integrity_ok or not inspection.foreign_keys_ok:
            raise Invalid(f'Refusing corrupt/inconsistent database before migration: {inspection.notes}')
        if inspection.application_id != APPLICATION_ID or inspection.mode is None or not inspection.schema_valid:
            raise Invalid(f'Refusing foreign/unsupported/malformed database before migration: {inspection.notes}')

        source_mode = inspection.mode
        source_version = inspection.schema_version
        target_version = MODE_TO_VERSION[target_mode]
        if (source_mode, target_mode) not in SUPPORTED_MIGRATIONS:
            raise Invalid(
                f'Unsupported migration path: {source_mode} (v{source_version}) -> {target_mode} (v{target_version})'
            )

        # Read-only preflight checks for data-safety and legacy source inventory.
        with closing(_connect_readonly(resolved)) as ro_db:
            if source_mode == 'offline' and target_mode == 'subject-aware':
                offline_count = int(ro_db.execute('SELECT count(*) FROM offline_operations').fetchone()[0])
                offline_tasks = int(
                    ro_db.execute("SELECT count(*) FROM tasks WHERE deliverables='[\"offline-v1\"]'").fetchone()[0]
                )
                offline_results = 0
                for row in ro_db.execute('SELECT evidence FROM results').fetchall():
                    try:
                        ev = json.loads(row['evidence'])
                    except (ValueError, TypeError):
                        ev = {}
                    if ev.get('criterion') == 'offline-v1':
                        offline_results += 1
                if offline_count or offline_tasks or offline_results:
                    raise Invalid(
                        'Refusing lossy migration from offline (v3) to subject-aware (v4): '
                        'database contains offline-v1 operations/results not supported by v4 schema'
                    )

            unattributed_sources = (
                tuple(row[0] for row in ro_db.execute('SELECT id FROM sources ORDER BY id').fetchall())
                if target_mode == 'subject-aware'
                else ()
            )

        pre_counts = {tbl: inspection.table_counts.get(tbl, 0) for tbl in _PRESERVED_CORE_TABLES}
        steps: list[str] = []
        if source_mode == 'fixture' and target_mode == 'offline':
            steps = ['create_table:offline_operations', 'set_user_version:3', 'audit:migration']
        elif source_mode == 'fixture' and target_mode == 'subject-aware':
            steps = [
                'create_table:subject_attribution',
                'leave_legacy_sources_unattributed',
                'set_user_version:4',
                'audit:migration',
            ]
        elif source_mode == 'offline' and target_mode == 'subject-aware':
            steps = [
                'drop_empty_table:offline_operations',
                'create_table:subject_attribution',
                'leave_legacy_sources_unattributed',
                'set_user_version:4',
                'audit:migration',
            ]

        if dry_run:
            return MigrationReport(
                source_path=str(resolved),
                source_mode=source_mode,
                source_version=source_version,
                target_mode=target_mode,
                target_version=target_version,
                backup_path=None,
                backup_sha256=None,
                dry_run=True,
                preserved_row_counts=pre_counts,
                unattributed_legacy_sources=unattributed_sources,
                integrity_ok=True,
                foreign_keys_ok=True,
                steps_applied=tuple(steps),
            )

        # Create and verify byte-for-byte backup BEFORE any write to source_path.
        chosen_backup = _choose_backup_path(resolved, source_version, backup_path)
        shutil.copy2(resolved, chosen_backup)
        backup_sha = _file_sha256(chosen_backup)
        if backup_sha != inspection.sha256:
            raise Invalid('Backup verification SHA-256 mismatch; aborting migration before write')

        db = sqlite3.connect(resolved, timeout=1.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA synchronous=FULL')
            db.execute('PRAGMA busy_timeout=1000')
            db.execute('BEGIN IMMEDIATE')
            try:
                cur_app = int(db.execute('PRAGMA application_id').fetchone()[0])
                cur_ver = int(db.execute('PRAGMA user_version').fetchone()[0])
                if cur_app != APPLICATION_ID or cur_ver != source_version:
                    raise Invalid('Database header changed concurrently before migration transaction')

                if source_mode == 'fixture' and target_mode == 'offline':
                    db.execute(_OFFLINE_TABLE_DDL)
                elif source_mode == 'fixture' and target_mode == 'subject-aware':
                    db.execute(_SUBJECT_TABLE_DDL)
                elif source_mode == 'offline' and target_mode == 'subject-aware':
                    db.execute('DROP TABLE offline_operations')
                    db.execute(_SUBJECT_TABLE_DDL)

                db.execute(f'PRAGMA user_version={target_version}')
                fence_row = db.execute('SELECT fence FROM meta WHERE singleton=1').fetchone()
                fence = int(fence_row[0]) if fence_row is not None else 0
                audit_status = (
                    'legacy-sources-unattributed' if target_mode == 'subject-aware' else 'migrated'
                )
                db.execute(
                    'INSERT INTO audit VALUES(?,?,?,?,?,?)',
                    (
                        uuid.uuid4().hex,
                        'migration',
                        f'v{source_version}->v{target_version}',
                        target_version,
                        fence,
                        audit_status,
                    ),
                )
                db.execute(
                    'DELETE FROM audit WHERE rowid IN (SELECT rowid FROM audit ORDER BY rowid DESC LIMIT -1 OFFSET ?)',
                    (MAX_AUDIT,),
                )

                integrity_rows = [r[0] for r in db.execute('PRAGMA integrity_check').fetchall()]
                fk_rows = db.execute('PRAGMA foreign_key_check').fetchall()
                if integrity_rows != ['ok'] or fk_rows:
                    raise Invalid(
                        f'Post-migration validation failed (integrity={integrity_rows}, fk_errors={len(fk_rows)})'
                    )
                db.commit()
            except BaseException:
                db.rollback()
                raise
        finally:
            db.close()

        post = inspect_database(resolved)
        if not post.schema_valid or not post.integrity_ok or not post.foreign_keys_ok:
            raise Invalid(f'Post-commit migrated schema inspection failed: {post.notes}')
        post_counts = {tbl: post.table_counts.get(tbl, 0) for tbl in _PRESERVED_CORE_TABLES}
        if post_counts != pre_counts:
            raise Invalid(f'Row preservation mismatch after migration: before={pre_counts}, after={post_counts}')

        return MigrationReport(
            source_path=str(resolved),
            source_mode=source_mode,
            source_version=source_version,
            target_mode=target_mode,
            target_version=target_version,
            backup_path=str(chosen_backup),
            backup_sha256=backup_sha,
            dry_run=False,
            preserved_row_counts=post_counts,
            unattributed_legacy_sources=unattributed_sources,
            integrity_ok=post.integrity_ok,
            foreign_keys_ok=post.foreign_keys_ok,
            steps_applied=tuple(steps),
        )
    finally:
        ownership.close()


@dataclass(frozen=True)
class WorkloadSample:
    record_count: int
    insert_p50_ms: float
    insert_p95_ms: float
    select_p50_ms: float
    select_p95_ms: float
    recall_p50_ms: float
    recall_p95_ms: float
    db_size_bytes: int
    journal_mode: str
    synchronous_mode: str


@dataclass(frozen=True)
class WorkloadReport:
    samples: tuple[WorkloadSample, ...]
    synchronous_mode: str
    durability_note: str
    platform: str
    sqlite_version: str
    elapsed_ms: int


def _percentile_ms(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(math.ceil((pct / 100.0) * len(ordered))) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return round(ordered[idx], 4)


def _durability_note(sync_mode: str) -> str:
    if sync_mode == 'FULL':
        return (
            'synchronous=FULL flushes to stable storage at commit for power-loss durability; '
            'Engine transactions remain serialized via in-process lock and BEGIN IMMEDIATE '
            '(WAL alone does not create concurrent Engine reads).'
        )
    if sync_mode == 'NORMAL':
        return (
            'synchronous=NORMAL reduces commit fsync overhead but risks losing recent committed '
            'transactions on OS crash/power loss (and rollback-journal corruption in DELETE mode); '
            'do not assume NORMAL is safe for durable production state without reassessment.'
        )
    return (
        'synchronous=EXTRA adds extra directory sync guarantees at higher commit latency; '
        'Engine transactions remain serialized via in-process lock and BEGIN IMMEDIATE.'
    )


def measure_sqlite_workload(
    db_dir: str | Path,
    *,
    record_counts: tuple[int, ...] | list[int] = (32, 64, 128),
    synchronous_mode: str = 'FULL',
) -> WorkloadReport:
    """Measure real SQLite insert/select/recall latencies on disposable temp Genome-schema DBs."""
    base_dir = Path(db_dir).resolve()
    if not base_dir.is_dir():
        raise Invalid(f'Benchmark db_dir must be an existing directory: {base_dir}')
    sync_upper = str(synchronous_mode).upper()
    if sync_upper not in ('FULL', 'NORMAL', 'EXTRA'):
        raise Invalid(f'Unsupported synchronous_mode (refusing unsafe/unknown mode): {synchronous_mode!r}')
    counts = tuple(record_counts)
    if not counts or any(type(n) is not int or n < 1 or n > 4096 for n in counts):
        raise Invalid('record_counts must be a non-empty sequence of ints in 1..4096')

    t_all = time.monotonic()
    samples: list[WorkloadSample] = []

    for count in counts:
        temp_db = base_dir / f'genome_bench_{count}_{uuid.uuid4().hex[:8]}.sqlite'
        try:
            db = sqlite3.connect(temp_db, timeout=2.0, isolation_level=None)
            try:
                db.execute('PRAGMA foreign_keys=ON')
                db.execute(f'PRAGMA synchronous={sync_upper}')
                journal_mode = str(db.execute('PRAGMA journal_mode').fetchone()[0])
                db.execute('BEGIN IMMEDIATE')
                for stmt in SCHEMA.split(';'):
                    if stmt.strip():
                        db.execute(stmt)
                db.execute(f'PRAGMA application_id={APPLICATION_ID}')
                db.execute('PRAGMA user_version=2')
                db.execute('INSERT OR IGNORE INTO meta VALUES(1,1)')
                db.commit()

                insert_lat: list[float] = []
                select_lat: list[float] = []
                recall_lat: list[float] = []
                source_ids: list[str] = []

                for i in range(count):
                    sid = uuid.uuid4().hex
                    mid = hashlib.sha256(f'claim-{i}'.encode()).hexdigest()
                    source_ids.append(sid)
                    t0 = time.perf_counter()
                    db.execute('BEGIN IMMEDIATE')
                    db.execute(
                        'INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (
                            sid, 1, 'Ada', 'work', 'Ada', 'direct', f'ep-{i}', 'preference',
                            f'synthetic value {i}', '{}', '["recall","reflect","result"]', '[]',
                            1, None, None, None, '{}', '{}',
                        ),
                    )
                    db.execute(
                        'INSERT INTO memory VALUES(?,?,?,?,?,?,1)',
                        (mid, 'Ada', 'work', 'preference', f'synthetic value {i}', '{}'),
                    )
                    db.execute(
                        'INSERT INTO supports VALUES(?,?,?,?,?,?)',
                        (mid, f'ep-{i}', sid, 1, '[]', f'task-{i}'),
                    )
                    db.commit()
                    insert_lat.append((time.perf_counter() - t0) * 1000.0)

                for sid in source_ids:
                    t0 = time.perf_counter()
                    db.execute('SELECT id, value, revision FROM sources WHERE id=?', (sid,)).fetchone()
                    select_lat.append((time.perf_counter() - t0) * 1000.0)

                recall_iterations = min(count, 32)
                for _ in range(recall_iterations):
                    t0 = time.perf_counter()
                    db.execute(
                        'SELECT m.id, m.value, s.source_id, src.revision '
                        'FROM memory m '
                        'JOIN supports s ON s.memory_id = m.id '
                        'JOIN sources src ON src.id = s.source_id '
                        'WHERE m.valid=1 AND m.owner=? AND m.scope=? AND src.valid=1 '
                        'ORDER BY m.id LIMIT 5',
                        ('Ada', 'work'),
                    ).fetchall()
                    recall_lat.append((time.perf_counter() - t0) * 1000.0)
            finally:
                db.close()

            size_bytes = temp_db.stat().st_size
            samples.append(
                WorkloadSample(
                    record_count=count,
                    insert_p50_ms=_percentile_ms(insert_lat, 50.0),
                    insert_p95_ms=_percentile_ms(insert_lat, 95.0),
                    select_p50_ms=_percentile_ms(select_lat, 50.0),
                    select_p95_ms=_percentile_ms(select_lat, 95.0),
                    recall_p50_ms=_percentile_ms(recall_lat, 50.0),
                    recall_p95_ms=_percentile_ms(recall_lat, 95.0),
                    db_size_bytes=size_bytes,
                    journal_mode=journal_mode,
                    synchronous_mode=sync_upper,
                )
            )
        finally:
            for suffix in ('', '-journal', '-wal', '-shm'):
                candidate = Path(str(temp_db) + suffix)
                if candidate.exists():
                    try:
                        candidate.unlink()
                    except OSError:
                        pass

    elapsed_ms = int(round((time.monotonic() - t_all) * 1000))
    return WorkloadReport(
        samples=tuple(samples),
        synchronous_mode=sync_upper,
        durability_note=_durability_note(sync_upper),
        platform=f'{platform.system()} {platform.release()} ({os.name})',
        sqlite_version=sqlite3.sqlite_version,
        elapsed_ms=elapsed_ms,
    )


class WorkloadBenchmark:
    """Namespace facade for evidence-backed SQLite workload scaling measurements."""

    @staticmethod
    def measure_sqlite_workload(
        db_dir: str | Path,
        *,
        record_counts: tuple[int, ...] | list[int] = (32, 64, 128),
        synchronous_mode: str = 'FULL',
    ) -> WorkloadReport:
        return measure_sqlite_workload(
            db_dir,
            record_counts=record_counts,
            synchronous_mode=synchronous_mode,
        )


def main(argv=None):
    """CLI entrypoint for explicit opt-in schema inspection, migration, and SQLite workload benchmarking."""
    import argparse
    from dataclasses import asdict
    import tempfile

    parser = argparse.ArgumentParser(prog='genome migrate', description='Explicit opt-in Genome Engine schema migration and SQLite workload benchmark.')
    sub = parser.add_subparsers(dest='action')

    p_ins = sub.add_parser('inspect', help='Read-only schema inspection of a Genome Engine SQLite database')
    p_ins.add_argument('database', help='Path to the SQLite database')

    p_run = sub.add_parser('run', help='Migrate a Genome Engine SQLite database to a newer mode')
    p_run.add_argument('database', help='Path to the SQLite database')
    p_run.add_argument('--to', required=True, choices=('offline', 'subject-aware'), help='Target engine mode')
    p_run.add_argument('--backup', default=None, help='Explicit backup file path')
    p_run.add_argument('--dry-run', action='store_true', help='Validate migration plan without mutating the database')

    p_bench = sub.add_parser('benchmark', help='Measure disposable SQLite workload latencies')
    p_bench.add_argument('--counts', default='32,64,128', help='Comma-separated record counts')
    p_bench.add_argument('--sync', default='FULL', choices=('FULL', 'NORMAL', 'EXTRA'), help='SQLite synchronous mode')

    args = parser.parse_args(argv)
    if args.action == 'inspect':
        print(json.dumps(asdict(inspect_database(args.database)), indent=2, sort_keys=True))
        return 0
    if args.action == 'run':
        report = migrate_database(args.database, args.to, backup_path=args.backup, dry_run=bool(args.dry_run))
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
        return 0
    if args.action == 'benchmark':
        counts = tuple(int(part.strip()) for part in args.counts.split(',') if part.strip())
        with tempfile.TemporaryDirectory() as tmp:
            report = measure_sqlite_workload(tmp, record_counts=counts, synchronous_mode=args.sync)
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
        return 0
    parser.print_help()
    return 2
