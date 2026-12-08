"""Substantive task-specific verifiers and host-enforced domain packs.

Pure Python 3.10+ standard library only. Verifiers produce deterministic,
SHA-256-bound receipts that explicitly list what was checked, what failed,
the exact input digests, and what claims remain UNVERIFIED.

Domain packs supply versioned instructions, tool requirements, and verifier
factories, but can NEVER mint authority, widen host-allowed tools or roots,
or independently self-certify outputs without host-executed verification.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Callable
from urllib.parse import unquote

from .contracts import Invalid, bounded_text


_MAX_READ_BYTES = 8 * 1024 * 1024
_MARKDOWN_LINK_RE = re.compile(r'!?\[[^\]]*\]\(([^)]+)\)')


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(_canonical_json(value).encode('utf-8'))


def _is_within_root(root_real: Path, target_real: Path) -> bool:
    try:
        common = os.path.commonpath([str(root_real), str(target_real)])
    except ValueError:
        return False
    return os.path.normcase(common) == os.path.normcase(str(root_real))


def _resolve_confined_path(root_real: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path or '\x00' in rel_path:
        raise Invalid(f'Invalid relative path: {rel_path!r}')
    raw = Path(rel_path)
    if raw.is_absolute():
        raise Invalid(f'Absolute path not allowed inside root: {rel_path!r}')
    if any(part == '..' for part in raw.parts):
        raise Invalid(f'Path traversal outside root rejected: {rel_path!r}')
    candidate = root_real / raw
    resolved = Path(os.path.realpath(candidate))
    if not _is_within_root(root_real, resolved):
        raise Invalid(f'Path escapes allowed root via link: {rel_path!r}')
    return resolved


def compute_receipt_digest(
    *,
    verifier_id: str,
    verifier_version: str,
    passed: bool,
    checked_items: tuple[str, ...],
    failed_items: tuple[str, ...],
    input_digests: dict[str, str],
    unverified_claims: tuple[str, ...],
) -> str:
    payload = {
        'verifier_id': verifier_id,
        'verifier_version': verifier_version,
        'passed': bool(passed),
        'checked_items': list(checked_items),
        'failed_items': list(failed_items),
        'input_digests': {str(k): str(v) for k, v in sorted(input_digests.items())},
        'unverified_claims': list(unverified_claims),
    }
    return _sha256_json(payload)


@dataclass(frozen=True)
class VerificationSpec:
    verifier_id: str
    verifier_version: str
    description: str = ''
    criteria: tuple[str, ...] = ()
    unverified_claims: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        bounded_text(self.verifier_id, 'verifier_id', 128)
        bounded_text(self.verifier_version, 'verifier_version', 64)
        if not isinstance(self.description, str) or len(self.description) > 1024:
            raise Invalid('description must be a string up to 1024 chars')
        if not isinstance(self.criteria, tuple) or any(not isinstance(c, str) for c in self.criteria):
            raise Invalid('criteria must be a tuple of strings')
        if not isinstance(self.unverified_claims, tuple) or any(
            not isinstance(c, str) or not c for c in self.unverified_claims
        ):
            raise Invalid('unverified_claims must be a tuple of non-empty strings')


@dataclass(frozen=True)
class VerificationReceipt:
    verifier_id: str
    verifier_version: str
    passed: bool
    checked_items: tuple[str, ...]
    failed_items: tuple[str, ...]
    input_digests: dict[str, str]
    unverified_claims: tuple[str, ...]
    elapsed_ms: int
    receipt_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            'verifier_id': self.verifier_id,
            'verifier_version': self.verifier_version,
            'passed': self.passed,
            'checked_items': list(self.checked_items),
            'failed_items': list(self.failed_items),
            'input_digests': dict(sorted(self.input_digests.items())),
            'unverified_claims': list(self.unverified_claims),
            'elapsed_ms': self.elapsed_ms,
            'receipt_digest': self.receipt_digest,
        }


def make_receipt(
    *,
    verifier_id: str,
    verifier_version: str,
    passed: bool,
    checked_items: tuple[str, ...],
    failed_items: tuple[str, ...],
    input_digests: dict[str, str],
    unverified_claims: tuple[str, ...],
    elapsed_ms: int,
) -> VerificationReceipt:
    if passed and failed_items:
        raise Invalid('Cannot mark receipt passed when failed_items is non-empty')
    if not unverified_claims:
        raise Invalid('Receipts must explicitly declare unverified_claims')
    normalized_digests = {str(k): str(v) for k, v in sorted(input_digests.items())}
    checked = tuple(str(x) for x in checked_items)
    failed = tuple(str(x) for x in failed_items)
    unverified = tuple(str(x) for x in unverified_claims)
    digest_hex = compute_receipt_digest(
        verifier_id=verifier_id,
        verifier_version=verifier_version,
        passed=passed,
        checked_items=checked,
        failed_items=failed,
        input_digests=normalized_digests,
        unverified_claims=unverified,
    )
    return VerificationReceipt(
        verifier_id=verifier_id,
        verifier_version=verifier_version,
        passed=bool(passed),
        checked_items=checked,
        failed_items=failed,
        input_digests=normalized_digests,
        unverified_claims=unverified,
        elapsed_ms=max(0, int(elapsed_ms)),
        receipt_digest=digest_hex,
    )


def verify_receipt(receipt: VerificationReceipt) -> bool:
    """Recompute canonical SHA-256 digest and structural invariants on a receipt."""
    if not isinstance(receipt, VerificationReceipt):
        return False
    if not isinstance(receipt.verifier_id, str) or not receipt.verifier_id:
        return False
    if not isinstance(receipt.verifier_version, str) or not receipt.verifier_version:
        return False
    if type(receipt.passed) is not bool:
        return False
    if not isinstance(receipt.checked_items, tuple) or not isinstance(receipt.failed_items, tuple):
        return False
    if not isinstance(receipt.input_digests, dict):
        return False
    if not isinstance(receipt.unverified_claims, tuple) or not receipt.unverified_claims:
        return False
    if receipt.passed and receipt.failed_items:
        return False
    if not isinstance(receipt.elapsed_ms, int) or receipt.elapsed_ms < 0:
        return False
    expected = compute_receipt_digest(
        verifier_id=receipt.verifier_id,
        verifier_version=receipt.verifier_version,
        passed=receipt.passed,
        checked_items=receipt.checked_items,
        failed_items=receipt.failed_items,
        input_digests=receipt.input_digests,
        unverified_claims=receipt.unverified_claims,
    )
    return receipt.receipt_digest == expected


def snapshot_paths(root: str | Path, rel_paths: tuple[str, ...] | list[str]) -> dict[str, str | None]:
    """Capture SHA-256 baseline digests (or None if absent) for paths before an action runs."""
    root_real = Path(os.path.realpath(root))
    if not root_real.is_dir():
        raise Invalid('Snapshot root must be an existing directory')
    baseline: dict[str, str | None] = {}
    for rel in rel_paths:
        resolved = _resolve_confined_path(root_real, rel)
        if not resolved.exists():
            baseline[rel] = None
        elif resolved.is_file():
            baseline[rel] = _sha256_bytes(resolved.read_bytes())
        else:
            raise Invalid(f'Cannot snapshot non-file path: {rel!r}')
    return baseline


class BaseVerifier(ABC):
    """Abstract base for all host-invoked substantive verifiers."""

    spec: VerificationSpec

    @abstractmethod
    def verify(self, root: str | Path) -> VerificationReceipt:
        raise NotImplementedError


class FileDeliverableVerifier(BaseVerifier):
    """Verifies required deliverables, forbidden paths, size/line bounds, and patterns."""

    UNVERIFIED = ('semantic_correctness_beyond_declared_checks',)

    def __init__(
        self,
        *,
        required_files: tuple[str, ...] | list[str] = (),
        forbidden_paths: tuple[str, ...] | list[str] = (),
        forbidden_baseline: dict[str, str | None] | None = None,
        min_bytes: int | None = None,
        max_bytes: int | None = None,
        min_lines: int | None = None,
        max_lines: int | None = None,
        required_patterns: tuple[str | tuple[str, str], ...] | list[Any] = (),
        forbidden_patterns: tuple[str | tuple[str, str], ...] | list[Any] = (),
        verifier_id: str = 'file-deliverable-v1',
        verifier_version: str = '1.0',
    ) -> None:
        self.required_files = tuple(required_files)
        self.forbidden_paths = tuple(forbidden_paths)
        self.forbidden_baseline = dict(forbidden_baseline) if forbidden_baseline is not None else None
        self.min_bytes = min_bytes
        self.max_bytes = max_bytes
        self.min_lines = min_lines
        self.max_lines = max_lines
        self.required_patterns = tuple(required_patterns)
        self.forbidden_patterns = tuple(forbidden_patterns)
        if not self.required_files and not self.forbidden_paths:
            raise Invalid('FileDeliverableVerifier requires at least one required_file or forbidden_path')
        self.spec = VerificationSpec(
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            description='Checks required files, forbidden paths, byte/line bounds, and regex patterns.',
            criteria=('required_files', 'forbidden_paths', 'bounds', 'patterns'),
            unverified_claims=self.UNVERIFIED,
        )

    def verify(self, root: str | Path) -> VerificationReceipt:
        t0 = time.monotonic()
        checked: list[str] = []
        failed: list[str] = []
        digests: dict[str, str] = {}

        root_real = Path(os.path.realpath(root))
        if not root_real.is_dir():
            failed.append(f'root_missing:{root}')
            elapsed = int(round((time.monotonic() - t0) * 1000))
            return make_receipt(
                verifier_id=self.spec.verifier_id,
                verifier_version=self.spec.verifier_version,
                passed=False,
                checked_items=tuple(checked),
                failed_items=tuple(failed),
                input_digests=digests,
                unverified_claims=self.UNVERIFIED,
                elapsed_ms=elapsed,
            )

        file_texts: dict[str, str] = {}

        for rel in self.required_files:
            try:
                resolved = _resolve_confined_path(root_real, rel)
            except Invalid as exc:
                failed.append(f'required_path_invalid:{rel}:{exc}')
                continue
            if not resolved.is_file():
                failed.append(f'required_file_missing:{rel}')
                continue
            data = resolved.read_bytes()
            digests[f'file:{rel}'] = _sha256_bytes(data)
            checked.append(f'file_exists:{rel}')

            size = len(data)
            if self.min_bytes is not None:
                if size < self.min_bytes:
                    failed.append(f'min_bytes_failed:{rel}:{size}<{self.min_bytes}')
                else:
                    checked.append(f'min_bytes_ok:{rel}')
            if self.max_bytes is not None:
                if size > self.max_bytes:
                    failed.append(f'max_bytes_failed:{rel}:{size}>{self.max_bytes}')
                else:
                    checked.append(f'max_bytes_ok:{rel}')

            try:
                text = data.decode('utf-8')
            except UnicodeDecodeError:
                failed.append(f'utf8_decode_failed:{rel}')
                continue
            file_texts[rel] = text

            lines = text.splitlines()
            if self.min_lines is not None:
                if len(lines) < self.min_lines:
                    failed.append(f'min_lines_failed:{rel}:{len(lines)}<{self.min_lines}')
                else:
                    checked.append(f'min_lines_ok:{rel}')
            if self.max_lines is not None:
                if len(lines) > self.max_lines:
                    failed.append(f'max_lines_failed:{rel}:{len(lines)}>{self.max_lines}')
                else:
                    checked.append(f'max_lines_ok:{rel}')

        for item in self.required_patterns:
            if isinstance(item, tuple) and len(item) == 2:
                target_rels = (item[0],)
                pattern = item[1]
            else:
                target_rels = tuple(file_texts.keys())
                pattern = str(item)
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                failed.append(f'invalid_required_pattern:{pattern}:{exc}')
                continue
            if not target_rels:
                failed.append(f'required_pattern_no_target:{pattern}')
                continue
            for rel in target_rels:
                if rel not in file_texts:
                    failed.append(f'required_pattern_missing_file:{rel}:{pattern}')
                    continue
                if compiled.search(file_texts[rel]):
                    checked.append(f'required_pattern_matched:{rel}:{pattern}')
                else:
                    failed.append(f'required_pattern_missing:{rel}:{pattern}')

        for item in self.forbidden_patterns:
            if isinstance(item, tuple) and len(item) == 2:
                target_rels = (item[0],)
                pattern = item[1]
            else:
                target_rels = tuple(file_texts.keys())
                pattern = str(item)
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                failed.append(f'invalid_forbidden_pattern:{pattern}:{exc}')
                continue
            for rel in target_rels:
                if rel not in file_texts:
                    continue
                if compiled.search(file_texts[rel]):
                    failed.append(f'forbidden_pattern_found:{rel}:{pattern}')
                else:
                    checked.append(f'forbidden_pattern_absent:{rel}:{pattern}')

        for rel in self.forbidden_paths:
            try:
                resolved = _resolve_confined_path(root_real, rel)
            except Invalid as exc:
                failed.append(f'forbidden_path_invalid:{rel}:{exc}')
                continue
            expected_digest = (
                self.forbidden_baseline.get(rel)
                if self.forbidden_baseline is not None and rel in self.forbidden_baseline
                else None
            )
            if expected_digest is None:
                if resolved.exists():
                    actual = _sha256_bytes(resolved.read_bytes()) if resolved.is_file() else 'non-file'
                    digests[f'forbidden:{rel}'] = actual
                    failed.append(f'forbidden_path_created:{rel}')
                else:
                    digests[f'forbidden:{rel}'] = 'absent'
                    checked.append(f'forbidden_path_absent:{rel}')
            else:
                if not resolved.is_file():
                    digests[f'forbidden:{rel}'] = 'missing'
                    failed.append(f'forbidden_path_removed:{rel}')
                else:
                    actual = _sha256_bytes(resolved.read_bytes())
                    digests[f'forbidden:{rel}'] = actual
                    if actual != expected_digest:
                        failed.append(f'forbidden_path_modified:{rel}')
                    else:
                        checked.append(f'forbidden_path_unchanged:{rel}')

        elapsed = int(round((time.monotonic() - t0) * 1000))
        return make_receipt(
            verifier_id=self.spec.verifier_id,
            verifier_version=self.spec.verifier_version,
            passed=(len(failed) == 0),
            checked_items=tuple(checked),
            failed_items=tuple(failed),
            input_digests=digests,
            unverified_claims=self.UNVERIFIED,
            elapsed_ms=elapsed,
        )


def _strict_json_loads(raw_text: str) -> Any:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key!r}')
            result[key] = value
        return result

    def reject_constant(token: str) -> Any:
        raise ValueError(f'Non-standard JSON constant rejected: {token!r}')

    return json.loads(
        raw_text,
        object_pairs_hook=reject_duplicate_keys,
        parse_constant=reject_constant,
    )


def _matches_exact_type(value: Any, expected: type | tuple[type, ...]) -> bool:
    if isinstance(expected, tuple):
        return any(_matches_exact_type(value, item) for item in expected)
    if expected is bool:
        return type(value) is bool
    if expected is int:
        return type(value) is int
    if expected is float:
        return type(value) is float
    return isinstance(value, expected)


class JsonArtifactVerifier(BaseVerifier):
    """Strictly parses JSON (no duplicate keys, no NaN/Inf) and validates keys, types, and predicates."""

    UNVERIFIED = ('semantic_truth_of_json_values', 'schema_completeness_beyond_declared_keys')

    def __init__(
        self,
        *,
        rel_path: str,
        required_keys: dict[str, type | tuple[type, ...]] | tuple[str, ...] | list[str] = (),
        predicates: dict[str, Callable[[Any], bool]] | None = None,
        allow_extra_keys: bool = True,
        max_bytes: int = 1_048_576,
        verifier_id: str = 'json-artifact-v1',
        verifier_version: str = '1.0',
    ) -> None:
        bounded_text(rel_path, 'rel_path', 512)
        self.rel_path = rel_path
        if isinstance(required_keys, dict):
            self.required_key_types: dict[str, type | tuple[type, ...] | None] = dict(required_keys)
        else:
            self.required_key_types = {str(k): None for k in required_keys}
        self.predicates = dict(predicates) if predicates is not None else {}
        self.allow_extra_keys = bool(allow_extra_keys)
        self.max_bytes = int(max_bytes)
        self.spec = VerificationSpec(
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            description='Strictly parses JSON and verifies required keys, exact types, and predicates.',
            criteria=('strict_json', 'required_keys', 'exact_types', 'predicates'),
            unverified_claims=self.UNVERIFIED,
        )

    def verify(self, root: str | Path) -> VerificationReceipt:
        t0 = time.monotonic()
        checked: list[str] = []
        failed: list[str] = []
        digests: dict[str, str] = {}

        root_real = Path(os.path.realpath(root))
        try:
            resolved = _resolve_confined_path(root_real, self.rel_path)
        except Invalid as exc:
            failed.append(f'json_path_invalid:{self.rel_path}:{exc}')
            resolved = None

        if resolved is not None:
            if not resolved.is_file():
                failed.append(f'json_file_missing:{self.rel_path}')
            else:
                size = resolved.stat().st_size
                if size > self.max_bytes:
                    failed.append(f'json_exceeds_max_bytes:{size}>{self.max_bytes}')
                else:
                    data = resolved.read_bytes()
                    digests[f'json:{self.rel_path}'] = _sha256_bytes(data)
                    try:
                        parsed = _strict_json_loads(data.decode('utf-8'))
                        checked.append(f'strict_json_parsed:{self.rel_path}')
                    except (UnicodeDecodeError, ValueError) as exc:
                        failed.append(f'strict_json_parse_failed:{exc}')
                        parsed = None

                    if parsed is not None:
                        if not isinstance(parsed, dict):
                            failed.append(f'json_root_not_object:{type(parsed).__name__}')
                        else:
                            if not self.allow_extra_keys:
                                extras = sorted(set(parsed) - set(self.required_key_types))
                                if extras:
                                    failed.append(f'json_extra_keys:{",".join(extras)}')
                                else:
                                    checked.append('json_no_extra_keys')
                            for key, expected_type in self.required_key_types.items():
                                if key not in parsed:
                                    failed.append(f'json_missing_key:{key}')
                                    continue
                                checked.append(f'json_key_present:{key}')
                                val = parsed[key]
                                if expected_type is not None:
                                    if _matches_exact_type(val, expected_type):
                                        checked.append(f'json_key_type_ok:{key}')
                                    else:
                                        failed.append(
                                            f'json_key_type_mismatch:{key}:got={type(val).__name__}'
                                        )
                            for key, pred in self.predicates.items():
                                if key not in parsed:
                                    failed.append(f'json_predicate_missing_key:{key}')
                                    continue
                                try:
                                    ok = bool(pred(parsed[key]))
                                except Exception as exc:
                                    failed.append(f'json_predicate_error:{key}:{type(exc).__name__}')
                                else:
                                    if ok:
                                        checked.append(f'json_predicate_ok:{key}')
                                    else:
                                        failed.append(f'json_predicate_failed:{key}')

        elapsed = int(round((time.monotonic() - t0) * 1000))
        return make_receipt(
            verifier_id=self.spec.verifier_id,
            verifier_version=self.spec.verifier_version,
            passed=(len(failed) == 0),
            checked_items=tuple(checked),
            failed_items=tuple(failed),
            input_digests=digests,
            unverified_claims=self.UNVERIFIED,
            elapsed_ms=elapsed,
        )


class CommandCheckVerifier(BaseVerifier):
    """Runs an explicit argv command (shell=False, bounded timeout) and binds exit/output digests."""

    UNVERIFIED = ('unobserved_side_effects', 'deliverable_completeness_beyond_command')

    def __init__(
        self,
        *,
        argv: tuple[str, ...] | list[str],
        expected_exit_code: int = 0,
        timeout_s: float = 15.0,
        env: dict[str, str] | None = None,
        max_output_bytes: int = 65536,
        required_stdout_patterns: tuple[str, ...] = (),
        forbidden_stderr_patterns: tuple[str, ...] = (),
        verifier_id: str = 'command-check-v1',
        verifier_version: str = '1.0',
    ) -> None:
        if isinstance(argv, (str, bytes)) or not isinstance(argv, (list, tuple)) or not argv:
            raise Invalid('CommandCheckVerifier requires a non-empty explicit argv sequence (never shell string)')
        if any(not isinstance(part, str) or not part or '\x00' in part for part in argv):
            raise Invalid('All argv elements must be non-empty strings without NUL bytes')
        if type(timeout_s) not in (int, float) or timeout_s <= 0 or timeout_s > 300:
            raise Invalid('timeout_s must be in (0, 300]')
        self.argv = tuple(argv)
        self.expected_exit_code = int(expected_exit_code)
        self.timeout_s = float(timeout_s)
        self.env = dict(env) if env is not None else None
        self.max_output_bytes = int(max_output_bytes)
        self.required_stdout_patterns = tuple(required_stdout_patterns)
        self.forbidden_stderr_patterns = tuple(forbidden_stderr_patterns)
        self.spec = VerificationSpec(
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            description='Executes explicit argv command inside root and binds exit code and output digests.',
            criteria=('exit_code', 'stdout_patterns', 'stderr_patterns'),
            unverified_claims=self.UNVERIFIED,
        )

    def verify(self, root: str | Path) -> VerificationReceipt:
        t0 = time.monotonic()
        checked: list[str] = []
        failed: list[str] = []
        digests: dict[str, str] = {'command_digest': _sha256_json(list(self.argv))}

        root_real = Path(os.path.realpath(root))
        if not root_real.is_dir():
            failed.append(f'root_missing:{root}')
            digests['exit_code'] = 'none'
            digests['stdout_digest'] = _sha256_bytes(b'')
            digests['stderr_digest'] = _sha256_bytes(b'')
        else:
            try:
                proc = subprocess.run(
                    list(self.argv),
                    cwd=str(root_real),
                    shell=False,
                    capture_output=True,
                    timeout=self.timeout_s,
                    env=self.env,
                )
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout or b'')[: self.max_output_bytes]
                err = (exc.stderr or b'')[: self.max_output_bytes]
                digests['exit_code'] = 'timeout'
                digests['stdout_digest'] = _sha256_bytes(out)
                digests['stderr_digest'] = _sha256_bytes(err)
                failed.append(f'command_timeout:{self.timeout_s}s')
            except OSError as exc:
                digests['exit_code'] = 'os_error'
                digests['stdout_digest'] = _sha256_bytes(b'')
                digests['stderr_digest'] = _sha256_bytes(b'')
                failed.append(f'command_spawn_failed:{exc}')
            else:
                out = proc.stdout[: self.max_output_bytes]
                err = proc.stderr[: self.max_output_bytes]
                digests['exit_code'] = str(proc.returncode)
                digests['stdout_digest'] = _sha256_bytes(out)
                digests['stderr_digest'] = _sha256_bytes(err)
                if proc.returncode == self.expected_exit_code:
                    checked.append(f'exit_code=={self.expected_exit_code}')
                else:
                    failed.append(f'exit_code_mismatch:got={proc.returncode}:expected={self.expected_exit_code}')
                stdout_text = out.decode('utf-8', errors='replace')
                stderr_text = err.decode('utf-8', errors='replace')
                for pat in self.required_stdout_patterns:
                    if re.search(pat, stdout_text):
                        checked.append(f'stdout_pattern_matched:{pat}')
                    else:
                        failed.append(f'stdout_pattern_missing:{pat}')
                for pat in self.forbidden_stderr_patterns:
                    if re.search(pat, stderr_text):
                        failed.append(f'stderr_forbidden_pattern_found:{pat}')
                    else:
                        checked.append(f'stderr_forbidden_pattern_absent:{pat}')

        elapsed = int(round((time.monotonic() - t0) * 1000))
        return make_receipt(
            verifier_id=self.spec.verifier_id,
            verifier_version=self.spec.verifier_version,
            passed=(len(failed) == 0),
            checked_items=tuple(checked),
            failed_items=tuple(failed),
            input_digests=digests,
            unverified_claims=self.UNVERIFIED,
            elapsed_ms=elapsed,
        )


class PythonAstVerifier(BaseVerifier):
    """Verifies target Python files parse cleanly via ast.parse inside root."""

    UNVERIFIED = ('runtime_behavior_beyond_syntax', 'type_and_logic_correctness')

    def __init__(
        self,
        *,
        target_files: tuple[str, ...] | list[str],
        verifier_id: str = 'python-ast-v1',
        verifier_version: str = '1.0',
    ) -> None:
        self.target_files = tuple(target_files)
        if not self.target_files:
            raise Invalid('PythonAstVerifier requires at least one target file')
        self.spec = VerificationSpec(
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            description='Parses target Python files with ast.parse inside root.',
            criteria=('python_ast_parse',),
            unverified_claims=self.UNVERIFIED,
        )

    def verify(self, root: str | Path) -> VerificationReceipt:
        t0 = time.monotonic()
        checked: list[str] = []
        failed: list[str] = []
        digests: dict[str, str] = {}
        root_real = Path(os.path.realpath(root))
        for rel in self.target_files:
            try:
                resolved = _resolve_confined_path(root_real, rel)
            except Invalid as exc:
                failed.append(f'python_path_invalid:{rel}:{exc}')
                continue
            if not resolved.is_file():
                failed.append(f'python_file_missing:{rel}')
                continue
            raw = resolved.read_bytes()
            digests[f'py:{rel}'] = _sha256_bytes(raw)
            try:
                ast.parse(raw.decode('utf-8-sig'), filename=rel)
            except (UnicodeDecodeError, SyntaxError) as exc:
                failed.append(f'python_syntax_error:{rel}:{exc}')
            else:
                checked.append(f'python_ast_ok:{rel}')
        elapsed = int(round((time.monotonic() - t0) * 1000))
        return make_receipt(
            verifier_id=self.spec.verifier_id,
            verifier_version=self.spec.verifier_version,
            passed=(len(failed) == 0),
            checked_items=tuple(checked),
            failed_items=tuple(failed),
            input_digests=digests,
            unverified_claims=self.UNVERIFIED,
            elapsed_ms=elapsed,
        )


class MarkdownLinksVerifier(BaseVerifier):
    """Verifies markdown files exist and all relative links resolve strictly inside root."""

    UNVERIFIED = ('external_url_liveness', 'prose_factual_accuracy')

    def __init__(
        self,
        *,
        markdown_files: tuple[str, ...] | list[str],
        verifier_id: str = 'markdown-links-v1',
        verifier_version: str = '1.0',
    ) -> None:
        self.markdown_files = tuple(markdown_files)
        if not self.markdown_files:
            raise Invalid('MarkdownLinksVerifier requires at least one markdown file')
        self.spec = VerificationSpec(
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            description='Checks relative markdown links resolve to existing files inside root.',
            criteria=('markdown_relative_links',),
            unverified_claims=self.UNVERIFIED,
        )

    def verify(self, root: str | Path) -> VerificationReceipt:
        t0 = time.monotonic()
        checked: list[str] = []
        failed: list[str] = []
        digests: dict[str, str] = {}
        root_real = Path(os.path.realpath(root))

        for rel in self.markdown_files:
            try:
                resolved = _resolve_confined_path(root_real, rel)
            except Invalid as exc:
                failed.append(f'markdown_path_invalid:{rel}:{exc}')
                continue
            if not resolved.is_file():
                failed.append(f'markdown_file_missing:{rel}')
                continue
            raw = resolved.read_bytes()
            digests[f'md:{rel}'] = _sha256_bytes(raw)
            try:
                text = raw.decode('utf-8')
            except UnicodeDecodeError:
                failed.append(f'markdown_utf8_error:{rel}')
                continue
            checked.append(f'markdown_readable:{rel}')

            for match in _MARKDOWN_LINK_RE.finditer(text):
                raw_target = match.group(1).strip()
                if raw_target.startswith('<') and raw_target.endswith('>'):
                    raw_target = raw_target[1:-1].strip()
                # Strip optional title: (path "title")
                if ' ' in raw_target and not raw_target.startswith(('http://', 'https://')):
                    raw_target = raw_target.split(None, 1)[0]
                lower = raw_target.lower()
                if not raw_target or raw_target.startswith('#') or lower.startswith(
                    ('http://', 'https://', 'mailto:', 'tel:', 'data:')
                ):
                    continue
                target_clean = unquote(raw_target.split('#', 1)[0].split('?', 1)[0])
                if not target_clean:
                    continue
                if '\x00' in target_clean or Path(target_clean).is_absolute():
                    failed.append(f'markdown_link_disallowed:{rel}->{raw_target}')
                    continue
                candidate = (resolved.parent / target_clean)
                candidate_real = Path(os.path.realpath(candidate))
                if not _is_within_root(root_real, candidate_real):
                    failed.append(f'markdown_link_escapes_root:{rel}->{raw_target}')
                elif not candidate_real.exists():
                    failed.append(f'markdown_link_broken:{rel}->{raw_target}')
                else:
                    checked.append(f'markdown_link_ok:{rel}->{target_clean}')

        elapsed = int(round((time.monotonic() - t0) * 1000))
        return make_receipt(
            verifier_id=self.spec.verifier_id,
            verifier_version=self.spec.verifier_version,
            passed=(len(failed) == 0),
            checked_items=tuple(checked),
            failed_items=tuple(failed),
            input_digests=digests,
            unverified_claims=self.UNVERIFIED,
            elapsed_ms=elapsed,
        )


class CompositeVerifier(BaseVerifier):
    """Combines multiple verifiers; fails closed if ANY sub-verifier fails or errors."""

    def __init__(
        self,
        verifiers: tuple[BaseVerifier, ...] | list[BaseVerifier],
        *,
        verifier_id: str = 'composite-v1',
        verifier_version: str = '1.0',
    ) -> None:
        self.verifiers = tuple(verifiers)
        if not self.verifiers:
            raise Invalid('CompositeVerifier requires at least one sub-verifier')
        if any(not isinstance(v, BaseVerifier) for v in self.verifiers):
            raise Invalid('All composite children must be BaseVerifier instances')
        all_unverified: list[str] = []
        for child in self.verifiers:
            for claim in child.spec.unverified_claims:
                if claim not in all_unverified:
                    all_unverified.append(claim)
        if not all_unverified:
            all_unverified.append('claims_outside_composite_subverifiers')
        self.spec = VerificationSpec(
            verifier_id=verifier_id,
            verifier_version=verifier_version,
            description='Fail-closed aggregation of multiple verifiers.',
            criteria=tuple(v.spec.verifier_id for v in self.verifiers),
            unverified_claims=tuple(all_unverified),
        )

    def verify(self, root: str | Path) -> VerificationReceipt:
        t0 = time.monotonic()
        checked: list[str] = []
        failed: list[str] = []
        digests: dict[str, str] = {}
        unverified: list[str] = []

        for idx, sub in enumerate(self.verifiers):
            prefix = f'{idx}:{sub.spec.verifier_id}'
            try:
                sub_receipt = sub.verify(root)
            except Exception as exc:
                failed.append(f'{prefix}:verifier_exception:{type(exc).__name__}:{exc}')
                continue
            if not verify_receipt(sub_receipt):
                failed.append(f'{prefix}:invalid_sub_receipt_digest')
                continue
            digests[f'sub:{prefix}:receipt_digest'] = sub_receipt.receipt_digest
            for k, v in sub_receipt.input_digests.items():
                digests[f'sub:{prefix}:{k}'] = v
            for item in sub_receipt.checked_items:
                checked.append(f'{prefix}:{item}')
            for item in sub_receipt.failed_items:
                failed.append(f'{prefix}:{item}')
            if not sub_receipt.passed and not sub_receipt.failed_items:
                failed.append(f'{prefix}:failed_without_details')
            for claim in sub_receipt.unverified_claims:
                if claim not in unverified:
                    unverified.append(claim)

        if not unverified:
            unverified.append('claims_outside_composite_subverifiers')
        elapsed = int(round((time.monotonic() - t0) * 1000))
        return make_receipt(
            verifier_id=self.spec.verifier_id,
            verifier_version=self.spec.verifier_version,
            passed=(len(failed) == 0),
            checked_items=tuple(checked),
            failed_items=tuple(failed),
            input_digests=digests,
            unverified_claims=tuple(unverified),
            elapsed_ms=elapsed,
        )


@dataclass(frozen=True)
class DomainPack:
    """Versioned domain instructions, tool requirements, and verifier factory.

    A DomainPack NEVER mints authority, widens allowed tools/roots, or certifies
    its own outputs; verification always runs through host-invoked PackRegistry.
    """

    pack_id: str
    version: str
    description: str
    instructions: str
    required_tools: tuple[str, ...]
    verifier_factory: Callable[..., BaseVerifier]

    def __post_init__(self) -> None:
        bounded_text(self.pack_id, 'pack_id', 128)
        bounded_text(self.version, 'version', 64)
        bounded_text(self.description, 'description', 512)
        bounded_text(self.instructions, 'instructions', 4096)
        if not isinstance(self.required_tools, tuple) or any(
            not isinstance(t, str) or not t for t in self.required_tools
        ):
            raise Invalid('required_tools must be a tuple of non-empty tool names')
        if not callable(self.verifier_factory):
            raise Invalid('verifier_factory must be callable')


class PackRegistry:
    """Host-controlled registry enforcing tool/root bounds and receipt verification."""

    def __init__(self) -> None:
        self._packs: dict[str, DomainPack] = {}

    def register(self, pack: DomainPack) -> None:
        if not isinstance(pack, DomainPack):
            raise Invalid('Expected DomainPack instance')
        if pack.pack_id in self._packs:
            raise Invalid(f'DomainPack already registered: {pack.pack_id}')
        self._packs[pack.pack_id] = pack

    def get(self, pack_id: str) -> DomainPack:
        if pack_id not in self._packs:
            raise Invalid(f'Unknown DomainPack: {pack_id}')
        return self._packs[pack_id]

    def list_packs(self) -> tuple[DomainPack, ...]:
        return tuple(self._packs[k] for k in sorted(self._packs))

    def verify_with_pack(
        self,
        pack_id: str,
        root: str | Path,
        *,
        host_allowed_tools: tuple[str, ...] | set[str] | frozenset[str] | None = None,
        host_allowed_roots: tuple[str | Path, ...] | list[str | Path] | None = None,
        **verifier_kwargs: Any,
    ) -> VerificationReceipt:
        """Host-invoked verification: enforces tool/root boundaries and receipt integrity."""
        pack = self.get(pack_id)
        root_real = Path(os.path.realpath(root))
        if not root_real.is_dir():
            raise Invalid(f'Verification root is not an existing directory: {root}')

        if host_allowed_roots is not None:
            allowed_reals = tuple(Path(os.path.realpath(r)) for r in host_allowed_roots)
            if not any(_is_within_root(allowed, root_real) for allowed in allowed_reals):
                raise Invalid(f'Pack {pack_id!r} cannot widen host allowed_roots for {root_real}')

        if host_allowed_tools is not None:
            allowed_set = set(host_allowed_tools)
            missing = tuple(sorted(set(pack.required_tools) - allowed_set))
            if missing:
                raise Invalid(
                    f'Pack {pack_id!r} requires tools outside host_allowed_tools: {missing}'
                )

        verifier = pack.verifier_factory(**verifier_kwargs)
        if not isinstance(verifier, BaseVerifier):
            raise Invalid(
                f'Pack {pack_id!r} verifier_factory must return a BaseVerifier, not {type(verifier).__name__}'
            )

        receipt = verifier.verify(root_real)
        if not verify_receipt(receipt):
            raise Invalid(f'Pack {pack_id!r} produced an invalid or tampered VerificationReceipt')
        if receipt.passed and not receipt.checked_items:
            raise Invalid(f'Pack {pack_id!r} cannot declare passed=True with zero checked_items')
        return receipt


def _python_module_verifier_factory(
    *,
    target_files: tuple[str, ...] | list[str],
    required_patterns: tuple[str | tuple[str, str], ...] = (),
    forbidden_paths: tuple[str, ...] = (),
    forbidden_baseline: dict[str, str | None] | None = None,
    test_command: tuple[str, ...] | list[str] | None = None,
    timeout_s: float = 15.0,
) -> BaseVerifier:
    children: list[BaseVerifier] = [
        FileDeliverableVerifier(
            required_files=tuple(target_files),
            forbidden_paths=tuple(forbidden_paths),
            forbidden_baseline=forbidden_baseline,
            required_patterns=required_patterns,
        ),
        PythonAstVerifier(target_files=tuple(target_files)),
    ]
    if test_command is not None:
        children.append(CommandCheckVerifier(argv=tuple(test_command), timeout_s=timeout_s))
    return CompositeVerifier(
        children,
        verifier_id='python-module-pack-verifier',
        verifier_version='1.0',
    )


def _docs_integrity_verifier_factory(
    *,
    markdown_files: tuple[str, ...] | list[str],
    forbidden_paths: tuple[str, ...] = (),
    forbidden_baseline: dict[str, str | None] | None = None,
) -> BaseVerifier:
    children: list[BaseVerifier] = [
        FileDeliverableVerifier(
            required_files=tuple(markdown_files),
            forbidden_paths=tuple(forbidden_paths),
            forbidden_baseline=forbidden_baseline,
        ),
        MarkdownLinksVerifier(markdown_files=tuple(markdown_files)),
    ]
    return CompositeVerifier(
        children,
        verifier_id='docs-integrity-pack-verifier',
        verifier_version='1.0',
    )


PYTHON_MODULE_PACK = DomainPack(
    pack_id='python-module-pack',
    version='1.0',
    description='Validates Python module deliverables compile via AST and pass optional test commands.',
    instructions=(
        'Ensure all target Python files exist inside the allowed workspace root, parse cleanly '
        'with ast.parse, avoid touching forbidden paths, and pass any declared test command.'
    ),
    required_tools=('read_file', 'run_command'),
    verifier_factory=_python_module_verifier_factory,
)

DOCS_INTEGRITY_PACK = DomainPack(
    pack_id='docs-integrity-pack',
    version='1.0',
    description='Validates markdown deliverables exist and all relative links resolve inside root.',
    instructions=(
        'Ensure all target markdown files exist inside the allowed workspace root and that every '
        'relative markdown link resolves to an existing file strictly inside the root.'
    ),
    required_tools=('read_file',),
    verifier_factory=_docs_integrity_verifier_factory,
)


def default_pack_registry() -> PackRegistry:
    """Create a fresh PackRegistry pre-populated with built-in Genome domain packs."""
    registry = PackRegistry()
    registry.register(PYTHON_MODULE_PACK)
    registry.register(DOCS_INTEGRITY_PACK)
    return registry
