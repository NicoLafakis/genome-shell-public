"""Scoped action authority, durable Stop revocation, and OS process/filesystem containment.

Pure Python 3.10+ standard library only. Graduates the authorization_experiment
semantics into a thread-safe, optional SQLite-backed enforcement layer with
fail-closed grant evaluation, symlink/junction-aware filesystem confinement,
and OS-specific process-group isolation and descendant cleanup.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import stat
import subprocess
import threading
import time
from typing import Any
import uuid

from .contracts import Invalid, Stale, bounded_text


_GRANT_SCHEMA = """
CREATE TABLE IF NOT EXISTS grants (
    grant_id TEXT PRIMARY KEY,
    actor TEXT NOT NULL,
    operation TEXT NOT NULL,
    target_pattern TEXT NOT NULL,
    allowed_args_digest TEXT,
    arg_constraints TEXT,
    session_generation INTEGER NOT NULL,
    issued_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    delegation_chain TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0,
    revoke_reason TEXT,
    revoked_at REAL
);
CREATE INDEX IF NOT EXISTS idx_grants_op_gen ON grants(operation, session_generation);
CREATE TABLE IF NOT EXISTS revoked_sessions (
    session_generation INTEGER PRIMARY KEY,
    revoked_at REAL NOT NULL,
    reason TEXT NOT NULL
);
"""


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_args_digest(arguments: Any) -> str:
    """Deterministic SHA-256 digest of action arguments."""
    normalized = {} if arguments is None else arguments
    return hashlib.sha256(_canonical_json(normalized).encode('utf-8')).hexdigest()


def _normalize_target(target: str) -> str:
    bounded_text(target, 'target', 1024)
    if '\x00' in target:
        raise Invalid('NUL byte in target rejected')
    normalized = target.replace('\\', '/')
    parts = [p for p in normalized.split('/') if p]
    if any(p == '..' for p in parts):
        raise Invalid('Parent traversal (..) in target rejected')
    return normalized


def _validate_delegation_chain(actor: str, chain: tuple[tuple[str, str], ...]) -> None:
    if not isinstance(chain, tuple):
        raise Invalid('delegation_chain must be a tuple of (from_actor, to_actor) pairs')
    if not chain:
        return
    seen: set[str] = set()
    prev_dst: str | None = None
    for hop in chain:
        if (
            not isinstance(hop, tuple)
            or len(hop) != 2
            or not isinstance(hop[0], str)
            or not isinstance(hop[1], str)
            or not hop[0]
            or not hop[1]
            or hop[0] == hop[1]
        ):
            raise Invalid('Malformed delegation hop')
        src, dst = hop
        if prev_dst is not None and src != prev_dst:
            raise Invalid('Discontinuous delegation chain')
        if prev_dst is None:
            seen.add(src)
        if dst in seen:
            raise Invalid('Cyclic delegation chain')
        seen.add(dst)
        prev_dst = dst
    if prev_dst != actor:
        raise Invalid('Delegation chain endpoint must match grant actor')


def _validate_finite_timestamp(value: float, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise Invalid(f'{name} must be finite nonnegative float')
    return float(value)


@dataclass(frozen=True)
class Grant:
    grant_id: str
    actor: str
    operation: str
    target_pattern: str
    allowed_args_digest: str | None
    arg_constraints: dict[str, Any] | None
    session_generation: int
    issued_at: float
    expires_at: float
    delegation_chain: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        bounded_text(self.grant_id, 'grant_id', 128)
        bounded_text(self.actor, 'actor', 256)
        bounded_text(self.operation, 'operation', 128)
        _normalize_target(self.target_pattern)
        if type(self.session_generation) is not int or self.session_generation < 1:
            raise Invalid('session_generation must be an integer >= 1')
        issued = _validate_finite_timestamp(self.issued_at, 'issued_at')
        expires = _validate_finite_timestamp(self.expires_at, 'expires_at')
        if expires <= issued:
            raise Invalid('expires_at must be strictly greater than issued_at')
        if self.allowed_args_digest is not None:
            if (
                not isinstance(self.allowed_args_digest, str)
                or len(self.allowed_args_digest) != 64
                or any(c not in '0123456789abcdef' for c in self.allowed_args_digest)
            ):
                raise Invalid('allowed_args_digest must be a 64-char lowercase hex sha256')
        if self.arg_constraints is not None and not isinstance(self.arg_constraints, dict):
            raise Invalid('arg_constraints must be a dict or None')
        _validate_delegation_chain(self.actor, self.delegation_chain)


@dataclass(frozen=True)
class AuthDecision:
    allowed: bool
    reason: str
    grant_id: str | None
    checked_at: float


@dataclass(frozen=True)
class RevocationReceipt:
    target_type: str
    target_id: str
    revoked_at: float
    reason: str
    durable: bool


def _match_arg_constraints(arguments: Any, constraints: dict[str, Any]) -> bool:
    if not isinstance(arguments, dict):
        return False
    # Fail closed: reject unexpected argument keys outside declared constraints.
    if set(arguments) - set(constraints):
        return False
    for key, rule in constraints.items():
        if key not in arguments:
            return False
        val = arguments[key]
        if isinstance(rule, dict):
            if not rule or (set(rule) - {'eq', 'in', 'prefix', 'regex'}):
                return False
            if 'eq' in rule:
                expected = rule['eq']
                if type(val) is not type(expected) or val != expected:
                    return False
            if 'in' in rule:
                choices = rule['in']
                if not any(type(val) is type(c) and val == c for c in choices):
                    return False
            if 'prefix' in rule:
                if not isinstance(val, str) or not val.startswith(str(rule['prefix'])):
                    return False
            if 'regex' in rule:
                if not isinstance(val, str) or not re.search(str(rule['regex']), val):
                    return False
        else:
            if type(val) is not type(rule) or val != rule:
                return False
    return True


def _arguments_match_grant(grant: Grant, arguments: Any) -> bool:
    normalized = {} if arguments is None else arguments
    if grant.allowed_args_digest is not None:
        try:
            if canonical_args_digest(normalized) != grant.allowed_args_digest:
                return False
        except (TypeError, ValueError):
            return False
    if grant.arg_constraints is not None:
        if not _match_arg_constraints(normalized, grant.arg_constraints):
            return False
    if grant.allowed_args_digest is None and grant.arg_constraints is None:
        if normalized not in ({}, (), []):
            return False
    return True


def _target_matches_pattern(target: str, pattern: str) -> bool:
    try:
        norm_target = _normalize_target(target)
        norm_pattern = _normalize_target(pattern)
    except Invalid:
        return False
    return fnmatch.fnmatchcase(norm_target, norm_pattern)


def _is_attenuated_target(parent_pattern: str, child_pattern: str) -> bool:
    norm_parent = _normalize_target(parent_pattern)
    norm_child = _normalize_target(child_pattern)
    if norm_child == norm_parent:
        return True
    # Strict attenuation: narrowed pattern cannot introduce wildcard metacharacters
    # and must itself match the parent's pattern.
    if any(ch in norm_child for ch in ('*', '?', '[')):
        return False
    return fnmatch.fnmatchcase(norm_child, norm_parent)


class GrantStore:
    """Thread-safe, fail-closed authority store with optional durable SQLite persistence."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._db_path = Path(db_path).resolve() if db_path is not None else None
        self._mem_db: sqlite3.Connection | None = None
        if self._db_path is None:
            self._mem_db = sqlite3.connect(':memory:', check_same_thread=False, isolation_level=None)
            self._mem_db.row_factory = sqlite3.Row
            self._init_schema(self._mem_db)
        else:
            if not self._db_path.parent.is_dir():
                raise Invalid('GrantStore database parent directory must exist')
            with closing(self._connect()) as db:
                self._init_schema(db)

    def _connect(self) -> sqlite3.Connection:
        if self._db_path is None:
            if self._mem_db is None:
                raise Stale('GrantStore closed')
            return self._mem_db
        db = sqlite3.connect(self._db_path, timeout=2.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('PRAGMA busy_timeout=2000')
        return db

    @staticmethod
    def _init_schema(db: sqlite3.Connection) -> None:
        db.execute('BEGIN IMMEDIATE')
        try:
            for stmt in _GRANT_SCHEMA.split(';'):
                if stmt.strip():
                    db.execute(stmt)
            db.commit()
        except BaseException:
            db.rollback()
            raise

    def close(self) -> None:
        with self._lock:
            if self._mem_db is not None:
                self._mem_db.close()
                self._mem_db = None

    def __enter__(self) -> GrantStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _run_write(self, fn):
        if self._db_path is None:
            with self._lock:
                db = self._connect()
                db.execute('BEGIN IMMEDIATE')
                try:
                    result = fn(db)
                    db.commit()
                    return result
                except BaseException:
                    db.rollback()
                    raise
        # File-backed SQLite: short independent connection + BEGIN IMMEDIATE commit
        # so Stop revocations commit durably without blocking on any unrelated lock.
        with closing(self._connect()) as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                result = fn(db)
                db.commit()
                return result
            except BaseException:
                db.rollback()
                raise

    def _run_read(self, fn):
        if self._db_path is None:
            with self._lock:
                return fn(self._connect())
        with closing(self._connect()) as db:
            return fn(db)

    @staticmethod
    def _row_to_grant(row: sqlite3.Row) -> Grant:
        chain_raw = json.loads(row['delegation_chain'])
        chain = tuple((str(pair[0]), str(pair[1])) for pair in chain_raw)
        constraints = json.loads(row['arg_constraints']) if row['arg_constraints'] is not None else None
        return Grant(
            grant_id=row['grant_id'],
            actor=row['actor'],
            operation=row['operation'],
            target_pattern=row['target_pattern'],
            allowed_args_digest=row['allowed_args_digest'],
            arg_constraints=constraints,
            session_generation=row['session_generation'],
            issued_at=row['issued_at'],
            expires_at=row['expires_at'],
            delegation_chain=chain,
        )

    def issue(
        self,
        *,
        actor: str,
        operation: str,
        target_pattern: str,
        session_generation: int,
        issued_at: float | None = None,
        expires_at: float | None = None,
        ttl_s: float = 300.0,
        allowed_args_digest: str | None = None,
        arg_constraints: dict[str, Any] | None = None,
        delegation_chain: tuple[tuple[str, str], ...] = (),
        grant_id: str | None = None,
    ) -> Grant:
        now = time.time() if issued_at is None else issued_at
        exp = (now + ttl_s) if expires_at is None else expires_at
        gid = grant_id or uuid.uuid4().hex
        grant = Grant(
            grant_id=gid,
            actor=actor,
            operation=operation,
            target_pattern=target_pattern,
            allowed_args_digest=allowed_args_digest,
            arg_constraints=dict(arg_constraints) if arg_constraints is not None else None,
            session_generation=session_generation,
            issued_at=now,
            expires_at=exp,
            delegation_chain=tuple(delegation_chain),
        )

        def _tx(db: sqlite3.Connection) -> Grant:
            revoked = db.execute(
                'SELECT 1 FROM revoked_sessions WHERE session_generation=?',
                (grant.session_generation,),
            ).fetchone()
            if revoked is not None:
                raise Stale(f'Cannot issue grant for revoked session generation {grant.session_generation}')
            db.execute(
                'INSERT INTO grants(grant_id, actor, operation, target_pattern, allowed_args_digest, '
                'arg_constraints, session_generation, issued_at, expires_at, delegation_chain, revoked) '
                'VALUES(?,?,?,?,?,?,?,?,?,?,0)',
                (
                    grant.grant_id,
                    grant.actor,
                    grant.operation,
                    grant.target_pattern,
                    grant.allowed_args_digest,
                    _canonical_json(grant.arg_constraints) if grant.arg_constraints is not None else None,
                    grant.session_generation,
                    grant.issued_at,
                    grant.expires_at,
                    _canonical_json([list(h) for h in grant.delegation_chain]),
                ),
            )
            return grant

        return self._run_write(_tx)

    def delegate(
        self,
        parent_grant_id: str,
        *,
        from_actor: str,
        to_actor: str,
        target_pattern: str | None = None,
        expires_at: float | None = None,
        now: float | None = None,
    ) -> Grant:
        """Attenuated delegation: derives a narrower or equal child grant from an active parent."""
        bounded_text(parent_grant_id, 'parent_grant_id', 128)
        bounded_text(from_actor, 'from_actor', 256)
        bounded_text(to_actor, 'to_actor', 256)
        check_now = time.time() if now is None else _validate_finite_timestamp(now, 'now')

        def _tx(db: sqlite3.Connection) -> Grant:
            row = db.execute('SELECT * FROM grants WHERE grant_id=?', (parent_grant_id,)).fetchone()
            if row is None:
                raise Stale(f'Unknown parent grant: {parent_grant_id}')
            if row['revoked']:
                raise Stale('Cannot delegate a revoked grant')
            if db.execute(
                'SELECT 1 FROM revoked_sessions WHERE session_generation=?',
                (row['session_generation'],),
            ).fetchone() is not None:
                raise Stale('Cannot delegate inside a revoked session generation')
            parent = self._row_to_grant(row)
            if parent.actor != from_actor:
                raise Invalid('Only current grant holder can delegate')
            if check_now < parent.issued_at or check_now >= parent.expires_at:
                raise Stale('Parent grant is not active at delegation time')
            child_target = parent.target_pattern if target_pattern is None else target_pattern
            if not _is_attenuated_target(parent.target_pattern, child_target):
                raise Invalid('Delegation cannot widen target_pattern')
            child_exp = parent.expires_at if expires_at is None else _validate_finite_timestamp(expires_at, 'expires_at')
            if child_exp > parent.expires_at:
                raise Invalid('Delegation cannot extend expires_at beyond parent grant')
            if child_exp <= check_now:
                raise Invalid('Delegated expires_at must be in the future')
            new_chain = parent.delegation_chain + ((from_actor, to_actor),)
            child = Grant(
                grant_id=uuid.uuid4().hex,
                actor=to_actor,
                operation=parent.operation,
                target_pattern=child_target,
                allowed_args_digest=parent.allowed_args_digest,
                arg_constraints=dict(parent.arg_constraints) if parent.arg_constraints is not None else None,
                session_generation=parent.session_generation,
                issued_at=check_now,
                expires_at=child_exp,
                delegation_chain=new_chain,
            )
            db.execute(
                'INSERT INTO grants(grant_id, actor, operation, target_pattern, allowed_args_digest, '
                'arg_constraints, session_generation, issued_at, expires_at, delegation_chain, revoked) '
                'VALUES(?,?,?,?,?,?,?,?,?,?,0)',
                (
                    child.grant_id,
                    child.actor,
                    child.operation,
                    child.target_pattern,
                    child.allowed_args_digest,
                    _canonical_json(child.arg_constraints) if child.arg_constraints is not None else None,
                    child.session_generation,
                    child.issued_at,
                    child.expires_at,
                    _canonical_json([list(h) for h in child.delegation_chain]),
                ),
            )
            return child

        return self._run_write(_tx)

    def revoke(self, grant_id: str, reason: str) -> RevocationReceipt:
        bounded_text(grant_id, 'grant_id', 128)
        bounded_text(reason, 'reason', 512)
        revoked_at = time.time()

        def _tx(db: sqlite3.Connection) -> RevocationReceipt:
            db.execute(
                'UPDATE grants SET revoked=1, revoke_reason=?, revoked_at=? WHERE grant_id=?',
                (reason, revoked_at, grant_id),
            )
            return RevocationReceipt(
                target_type='grant',
                target_id=grant_id,
                revoked_at=revoked_at,
                reason=reason,
                durable=(self._db_path is not None),
            )

        return self._run_write(_tx)

    def revoke_session(self, session_generation: int, reason: str) -> RevocationReceipt:
        """Immediate Stop: durably revokes all future permissions for session_generation.

        Acknowledges durable=True only after the SQLite transaction commits.
        """
        if type(session_generation) is not int or session_generation < 1:
            raise Invalid('session_generation must be an integer >= 1')
        bounded_text(reason, 'reason', 512)
        revoked_at = time.time()

        def _tx(db: sqlite3.Connection) -> RevocationReceipt:
            db.execute(
                'INSERT OR REPLACE INTO revoked_sessions(session_generation, revoked_at, reason) VALUES(?,?,?)',
                (session_generation, revoked_at, reason),
            )
            db.execute(
                'UPDATE grants SET revoked=1, revoke_reason=?, revoked_at=? WHERE session_generation=?',
                (reason, revoked_at, session_generation),
            )
            return RevocationReceipt(
                target_type='session_generation',
                target_id=str(session_generation),
                revoked_at=revoked_at,
                reason=reason,
                durable=(self._db_path is not None),
            )

        return self._run_write(_tx)

    def is_session_revoked(self, session_generation: int) -> bool:
        if type(session_generation) is not int or session_generation < 1:
            return True

        def _q(db: sqlite3.Connection) -> bool:
            return (
                db.execute(
                    'SELECT 1 FROM revoked_sessions WHERE session_generation=?',
                    (session_generation,),
                ).fetchone()
                is not None
            )

        return self._run_read(_q)

    def next_session_generation(self) -> int:
        """Return the smallest monotonic session_generation strictly greater than any recorded grant or revocation."""
        def _q(db: sqlite3.Connection) -> int:
            r1 = db.execute('SELECT COALESCE(MAX(session_generation), 0) AS m FROM revoked_sessions').fetchone()
            r2 = db.execute('SELECT COALESCE(MAX(session_generation), 0) AS m FROM grants').fetchone()
            hi = max(int(r1['m']) if r1 else 0, int(r2['m']) if r2 else 0)
            return hi + 1

        return self._run_read(_q)

    def check(
        self,
        actor: str,
        operation: str,
        target: str,
        arguments: Any = None,
        *,
        session_generation: int,
        now: float | None = None,
    ) -> AuthDecision:
        """Fail-closed authorization decision against current durable grant state."""
        checked_at = time.time() if now is None else float(now)
        if not isinstance(actor, str) or not actor:
            return AuthDecision(False, 'invalid_actor', None, checked_at)
        if not isinstance(operation, str) or not operation:
            return AuthDecision(False, 'invalid_operation', None, checked_at)
        if type(session_generation) is not int or session_generation < 1:
            return AuthDecision(False, 'invalid_session_generation', None, checked_at)
        try:
            _normalize_target(target)
        except Invalid:
            return AuthDecision(False, 'invalid_target', None, checked_at)

        def _q(db: sqlite3.Connection) -> AuthDecision:
            if db.execute(
                'SELECT 1 FROM revoked_sessions WHERE session_generation=?',
                (session_generation,),
            ).fetchone() is not None:
                return AuthDecision(False, 'session_revoked', None, checked_at)

            rows = db.execute(
                'SELECT * FROM grants WHERE operation=? AND session_generation=? ORDER BY rowid',
                (operation, session_generation),
            ).fetchall()
            if not rows:
                return AuthDecision(False, 'no_matching_grant', None, checked_at)

            last_reason = 'no_matching_grant'
            for row in rows:
                try:
                    grant = self._row_to_grant(row)
                except (Invalid, ValueError, TypeError):
                    last_reason = 'invalid_grant_record'
                    continue
                if grant.actor != actor:
                    last_reason = 'wrong_actor'
                    continue
                if row['revoked']:
                    last_reason = 'grant_revoked'
                    continue
                if checked_at < grant.issued_at or checked_at >= grant.expires_at:
                    last_reason = 'grant_expired'
                    continue
                if not _target_matches_pattern(target, grant.target_pattern):
                    last_reason = 'target_mismatch'
                    continue
                if not _arguments_match_grant(grant, arguments):
                    last_reason = 'arguments_mismatch'
                    continue
                return AuthDecision(True, 'authorized', grant.grant_id, checked_at)

            return AuthDecision(False, last_reason, None, checked_at)

        return self._run_read(_q)


@dataclass(frozen=True)
class ContainmentPolicy:
    allowed_roots: tuple[Path, ...]
    allowed_env_keys: tuple[str, ...] = (
        'PATH',
        'PATHEXT',
        'SYSTEMROOT',
        'COMSPEC',
        'TEMP',
        'TMP',
        'HOME',
        'USERPROFILE',
        'LANG',
        'LC_ALL',
        'PYTHONUTF8',
        'PYTHONIOENCODING',
    )
    blocked_path_patterns: tuple[str, ...] = (
        '.env',
        '.env.*',
        '*.pem',
        '*.key',
        '*.p12',
        '*.pfx',
        'id_rsa',
        'id_ed25519',
        '.git/config',
        '.ssh/*',
    )
    blocked_env_patterns: tuple[str, ...] = (
        '*KEY*',
        '*SECRET*',
        '*TOKEN*',
        '*PASSWORD*',
        '*CREDENTIAL*',
        '*AUTH*',
    )
    max_output_bytes: int = 65536
    default_timeout_s: float = 15.0

    def __post_init__(self) -> None:
        if not self.allowed_roots:
            raise Invalid('ContainmentPolicy requires at least one allowed_root')
        resolved_roots: list[Path] = []
        for root in self.allowed_roots:
            p = Path(os.path.realpath(root))
            if not p.is_dir():
                raise Invalid(f'allowed_root must be an existing directory: {root}')
            resolved_roots.append(p)
        object.__setattr__(self, 'allowed_roots', tuple(resolved_roots))
        if type(self.max_output_bytes) is not int or self.max_output_bytes < 1:
            raise Invalid('max_output_bytes must be >= 1')
        if type(self.default_timeout_s) not in (int, float) or self.default_timeout_s <= 0:
            raise Invalid('default_timeout_s must be > 0')


def _is_within_any_root(candidate: Path, roots: tuple[Path, ...]) -> Path | None:
    cand_str = str(candidate)
    for root in roots:
        root_str = str(root)
        try:
            common = os.path.commonpath([root_str, cand_str])
        except ValueError:
            continue
        if os.path.normcase(common) == os.path.normcase(root_str):
            return root
    return None


def _is_reparse_or_link(path: Path) -> bool:
    try:
        if os.path.islink(path):
            return True
        isjunction = getattr(os.path, 'isjunction', None)
        if callable(isjunction) and isjunction(path):
            return True
        if os.name == 'nt':
            st = os.lstat(path)
            attrs = getattr(st, 'st_file_attributes', 0)
            reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
            if attrs & reparse:
                return True
    except OSError:
        return False
    return False


class PathConfiner:
    """Symlink- and junction-aware path confinement and environment sanitizer."""

    def __init__(self, policy: ContainmentPolicy) -> None:
        if not isinstance(policy, ContainmentPolicy):
            raise Invalid('Expected ContainmentPolicy')
        self.policy = policy

    def _matches_blocked_path(self, rel_posix: str, name: str) -> bool:
        rel_cmp = rel_posix.lower() if os.name == 'nt' else rel_posix
        name_cmp = name.lower() if os.name == 'nt' else name
        for pat in self.policy.blocked_path_patterns:
            pat_cmp = pat.lower() if os.name == 'nt' else pat
            if fnmatch.fnmatchcase(name_cmp, pat_cmp) or fnmatch.fnmatchcase(rel_cmp, pat_cmp):
                return True
        return False

    def resolve(
        self,
        candidate: str | Path,
        *,
        base_dir: str | Path | None = None,
        allow_missing: bool = False,
    ) -> Path:
        raw_str = str(candidate)
        if not raw_str or '\x00' in raw_str:
            raise Invalid('Empty or NUL-containing path rejected')
        # Block Windows alternate data streams (colon after drive prefix).
        colon_check = raw_str[2:] if (os.name == 'nt' and len(raw_str) >= 2 and raw_str[1] == ':') else raw_str
        if ':' in colon_check:
            raise Invalid(f'Disallowed colon / alternate stream in path: {raw_str!r}')

        path_obj = Path(raw_str)
        if not path_obj.is_absolute():
            anchor = Path(os.path.realpath(base_dir)) if base_dir is not None else self.policy.allowed_roots[0]
            if _is_within_any_root(anchor, self.policy.allowed_roots) is None:
                raise Invalid(f'base_dir outside allowed_roots: {anchor}')
            joined = anchor / path_obj
        else:
            joined = path_obj

        # 1. Lexical containment check (before symlink resolution).
        lexical = Path(os.path.normpath(os.path.abspath(str(joined))))
        if _is_within_any_root(lexical, self.policy.allowed_roots) is None:
            raise Invalid(f'Lexical path escapes allowed_roots: {candidate!r}')

        # 2. Walk every existing component along the lexical path and verify no symlink/junction escapes.
        current = Path(lexical.anchor)
        for part in lexical.parts[1:]:
            current = current / part
            if current.exists() or _is_reparse_or_link(current):
                if _is_reparse_or_link(current):
                    target_real = Path(os.path.realpath(current))
                    if _is_within_any_root(target_real, self.policy.allowed_roots) is None:
                        raise Invalid(f'Symlink/junction component escapes allowed_roots: {current}')

        # 3. Final resolved realpath containment check.
        resolved = Path(os.path.realpath(lexical))
        matched_root = _is_within_any_root(resolved, self.policy.allowed_roots)
        if matched_root is None:
            raise Invalid(f'Resolved path escapes allowed_roots: {candidate!r}')

        if not allow_missing and not resolved.exists():
            raise Invalid(f'Confined path does not exist: {candidate!r}')

        # 4. Sensitive filename/path pattern blocking.
        try:
            rel_posix = resolved.relative_to(matched_root).as_posix()
        except ValueError:
            rel_posix = resolved.name
        if rel_posix != '.' and self._matches_blocked_path(rel_posix, resolved.name):
            raise Invalid(f'Sensitive path blocked by ContainmentPolicy: {rel_posix!r}')

        return resolved

    def _is_blocked_env_key(self, key: str) -> bool:
        upper = key.upper()
        return any(fnmatch.fnmatchcase(upper, pat.upper()) for pat in self.policy.blocked_env_patterns)

    def sanitize_env(
        self,
        extra_env: dict[str, str] | None = None,
        *,
        inherit_env: dict[str, str] | None = None,
    ) -> dict[str, str]:
        source = os.environ if inherit_env is None else inherit_env
        allowed_upper = {k.upper() for k in self.policy.allowed_env_keys}
        clean: dict[str, str] = {}
        for k, v in source.items():
            if not isinstance(k, str) or not isinstance(v, str):
                continue
            if k.upper() in allowed_upper and not self._is_blocked_env_key(k):
                clean[k] = v
        if extra_env:
            for k, v in extra_env.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    continue
                if '\x00' in k or '\x00' in v:
                    raise Invalid('NUL byte in environment variable rejected')
                if not self._is_blocked_env_key(k):
                    clean[k] = v
        return clean


@dataclass(frozen=True)
class ProcessReceipt:
    argv: tuple[str, ...]
    cwd: str
    exit_code: int | None
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    timed_out: bool
    cancelled: bool
    elapsed_ms: int
    cancel_latency_ms: int | None
    effect_status: str
    limitations: tuple[str, ...]


def _read_bounded_stream(stream, max_bytes: int, sink: list[Any]) -> None:
    chunks: list[bytes] = []
    total = 0
    truncated = False
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            if total < max_bytes:
                keep = chunk[: max_bytes - total]
                chunks.append(keep)
                total += len(keep)
                if len(keep) < len(chunk):
                    truncated = True
            else:
                truncated = True
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    sink.append((b''.join(chunks), truncated))


def _system_program(name: str) -> str:
    """Full path of a Windows program, from the system itself: a bare name would be looked up in the current (project) folder first."""
    import ctypes
    buffer = ctypes.create_unicode_buffer(260)
    if not ctypes.windll.kernel32.GetSystemDirectoryW(buffer, len(buffer)):
        raise OSError('the Windows system folder could not be found')
    return os.path.join(buffer.value, name)


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    """OS-specific process-group/tree termination (best-effort cleanup, not a kernel sandbox)."""
    if proc.poll() is not None:
        return
    if os.name == 'nt':
        # On Windows, proc.terminate() kills only the direct PID and orphans descendants.
        # Use taskkill /F /T /PID to terminate the full process tree, then ensure proc is dead.
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        try:
            subprocess.run(
                [_system_program('taskkill.exe'), '/F', '/T', '/PID', str(proc.pid)],
                capture_output=True,
                timeout=5.0,
                creationflags=creationflags,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass
    else:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass


class ContainedProcessRunner:
    """Runs explicit argv commands inside confined cwd with allowlisted env and tree cleanup."""

    LIMITATIONS = (
        'process_groups_are_containment_and_cleanup_not_a_full_os_kernel_sandbox',
        'in_flight_external_or_filesystem_effects_before_termination_cannot_be_undone',
        f'platform:{os.name}',
    )

    def __init__(self, policy: ContainmentPolicy) -> None:
        self.policy = policy
        self.confiner = PathConfiner(policy)

    def run(
        self,
        argv: tuple[str, ...] | list[str],
        *,
        cwd: str | Path,
        timeout_s: float | None = None,
        env: dict[str, str] | None = None,
        cancel_event: threading.Event | None = None,
        grant_store: GrantStore | None = None,
        actor: str | None = None,
        operation: str | None = None,
        target: str | None = None,
        arguments: Any = None,
        session_generation: int | None = None,
        no_console: bool = False,
    ) -> ProcessReceipt:
        if isinstance(argv, (str, bytes)) or not isinstance(argv, (list, tuple)) or not argv:
            raise Invalid('ContainedProcessRunner requires a non-empty explicit argv sequence (shell=False)')
        if any(not isinstance(part, str) or not part or '\x00' in part for part in argv):
            raise Invalid('All argv entries must be non-empty strings without NUL bytes')
        return self._execute(
            popen_args=list(argv),
            receipt_argv=tuple(argv),
            executable=None,
            cwd=cwd,
            timeout_s=timeout_s,
            env=env,
            cancel_event=cancel_event,
            grant_store=grant_store,
            actor=actor,
            operation=operation,
            target=target,
            arguments=arguments,
            session_generation=session_generation,
            no_console=no_console,
        )

    def run_shell(
        self,
        command: str,
        *,
        cwd: str | Path,
        timeout_s: float | None = None,
        env: dict[str, str] | None = None,
        cancel_event: threading.Event | None = None,
        grant_store: GrantStore | None = None,
        actor: str | None = None,
        operation: str | None = None,
        target: str | None = None,
        arguments: Any = None,
        session_generation: int | None = None,
    ) -> ProcessReceipt:
        """Run an explicit shell command string inside confined cwd with sanitized env and process-tree cleanup.

        Uses `COMSPEC /d /s /c "<command>"` with `shell=False` on Windows (avoiding MSVC `list2cmdline` quote
        mangling of `cmd.exe` commands) and `/bin/sh -c <command>` with `shell=False` on POSIX.
        """
        if not isinstance(command, str) or not command.strip() or '\x00' in command:
            raise Invalid('Shell command must be a non-empty string without NUL bytes')
        if os.name == 'nt':
            import shutil
            raw_comspec = os.environ.get('COMSPEC') or 'cmd.exe'
            comspec = shutil.which(raw_comspec) or raw_comspec
            popen_args: Any = f'"{comspec}" /d /s /c "{command}"'
            receipt_argv = (comspec, '/d', '/s', '/c', command)
            executable: str | None = comspec if os.path.isabs(comspec) else None
        else:
            popen_args = ['/bin/sh', '-c', command]
            receipt_argv = ('/bin/sh', '-c', command)
            executable = None
        return self._execute(
            popen_args=popen_args,
            receipt_argv=receipt_argv,
            executable=executable,
            cwd=cwd,
            timeout_s=timeout_s,
            env=env,
            cancel_event=cancel_event,
            grant_store=grant_store,
            actor=actor,
            operation=operation,
            target=target,
            arguments=arguments,
            session_generation=session_generation,
        )

    def _execute(
        self,
        *,
        popen_args: Any,
        receipt_argv: tuple[str, ...],
        executable: str | None,
        cwd: str | Path,
        timeout_s: float | None,
        env: dict[str, str] | None,
        cancel_event: threading.Event | None,
        grant_store: GrantStore | None,
        actor: str | None,
        operation: str | None,
        target: str | None,
        arguments: Any,
        session_generation: int | None,
        no_console: bool = False,
    ) -> ProcessReceipt:
        effective_timeout = self.policy.default_timeout_s if timeout_s is None else float(timeout_s)
        if effective_timeout <= 0 or effective_timeout > 3600:
            raise Invalid('timeout_s must be in (0, 3600]')

        confined_cwd = self.confiner.resolve(cwd)
        if not confined_cwd.is_dir():
            raise Invalid(f'Confined cwd is not a directory: {confined_cwd}')

        if grant_store is not None:
            if actor is None or operation is None or target is None or session_generation is None:
                raise Invalid('grant_store enforcement requires actor, operation, target, and session_generation')
            decision = grant_store.check(
                actor,
                operation,
                target,
                arguments,
                session_generation=session_generation,
            )
            if not decision.allowed:
                raise Stale(f'Action authority denied before spawn: {decision.reason}')

        clean_env = self.confiner.sanitize_env(extra_env=env)
        popen_kwargs: dict[str, Any] = {
            'cwd': str(confined_cwd),
            'env': clean_env,
            'shell': False,
            'stdin': subprocess.DEVNULL,
            'stdout': subprocess.PIPE,
            'stderr': subprocess.PIPE,
        }
        if executable is not None:
            popen_kwargs['executable'] = executable
        if os.name == 'nt':
            popen_kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
            if no_console:
                popen_kwargs['creationflags'] |= subprocess.DETACHED_PROCESS
        else:
            popen_kwargs['start_new_session'] = True

        t0 = time.monotonic()
        deadline = t0 + effective_timeout
        proc = subprocess.Popen(popen_args, **popen_kwargs)

        stdout_sink: list[Any] = []
        stderr_sink: list[Any] = []
        t_out = threading.Thread(
            target=_read_bounded_stream,
            args=(proc.stdout, self.policy.max_output_bytes, stdout_sink),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_read_bounded_stream,
            args=(proc.stderr, self.policy.max_output_bytes, stderr_sink),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        timed_out = False
        cancelled = False
        cancel_latency_ms: int | None = None

        last_revoke_poll = 0.0
        try:
            while proc.poll() is None:
                now_mono = time.monotonic()
                revoked_now = False
                if (
                    grant_store is not None
                    and session_generation is not None
                    and (now_mono - last_revoke_poll >= 0.05 or last_revoke_poll == 0.0)
                ):
                    last_revoke_poll = now_mono
                    revoked_now = grant_store.is_session_revoked(session_generation)
                stop_requested = (
                    (cancel_event is not None and cancel_event.is_set())
                    or revoked_now
                )
                if stop_requested:
                    cancelled = True
                    cancel_t0 = time.monotonic()
                    _terminate_process_tree(proc)
                    cancel_latency_ms = int(round((time.monotonic() - cancel_t0) * 1000))
                    break
                if now_mono >= deadline:
                    timed_out = True
                    cancel_t0 = time.monotonic()
                    _terminate_process_tree(proc)
                    cancel_latency_ms = int(round((time.monotonic() - cancel_t0) * 1000))
                    break
                time.sleep(0.01)
        except BaseException:
            _terminate_process_tree(proc)
            raise
        finally:
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)

        out_bytes, out_trunc = stdout_sink[0] if stdout_sink else (b'', False)
        err_bytes, err_trunc = stderr_sink[0] if stderr_sink else (b'', False)
        elapsed_ms = int(round((time.monotonic() - t0) * 1000))

        if cancelled:
            effect_status = 'cancelled_unknown_effects'
        elif timed_out:
            effect_status = 'timed_out_unknown_effects'
        else:
            effect_status = 'completed'

        return ProcessReceipt(
            argv=receipt_argv,
            cwd=str(confined_cwd),
            exit_code=proc.returncode,
            stdout=out_bytes.decode('utf-8', errors='replace'),
            stderr=err_bytes.decode('utf-8', errors='replace'),
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
            timed_out=timed_out,
            cancelled=cancelled,
            elapsed_ms=elapsed_ms,
            cancel_latency_ms=cancel_latency_ms,
            effect_status=effect_status,
            limitations=self.LIMITATIONS,
        )
