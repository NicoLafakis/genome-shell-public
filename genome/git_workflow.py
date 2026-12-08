"""Safe `shell=False` git and GitHub CLI (`gh`) workflow helpers for `/commit`, `/worktree`, and `/pr`."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

GIT_TIMEOUT = 60.0
DIFF_LIMIT = 24_000


class GitWorkflowError(Exception):
    """Raised when git/gh is unavailable or a repository operation fails."""


def _run(argv: list[str], cwd: Path, *, timeout: float = GIT_TIMEOUT) -> tuple[int, str, str]:
    try:
        done = subprocess.run(argv, shell=False, cwd=cwd, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise GitWorkflowError('%r is not installed or not on PATH.' % argv[0]) from None
    except subprocess.TimeoutExpired:
        raise GitWorkflowError('Command timed out: %s' % ' '.join(argv[:3])) from None
    except OSError as exc:
        raise GitWorkflowError(str(exc)) from None
    return (
        done.returncode,
        done.stdout.decode('utf-8', errors='replace'),
        done.stderr.decode('utf-8', errors='replace'),
    )


def ensure_git(cwd: Path) -> None:
    if not shutil.which('git'):
        raise GitWorkflowError('git is not installed or not on PATH.')
    code, _, _ = _run(['git', 'rev-parse', '--is-inside-work-tree'], cwd)
    if code != 0:
        raise GitWorkflowError('This folder is not a git repository.')


def status_short(cwd: Path) -> str:
    ensure_git(cwd)
    _, out, _ = _run(['git', 'status', '--short'], cwd)
    return out.strip()


def diff_for_commit(cwd: Path) -> tuple[bool, str]:
    """Return `(has_staged, diff_text)`. Uses staged diff if present, otherwise HEAD/working-tree diff."""
    ensure_git(cwd)
    _, staged, _ = _run(['git', 'diff', '--cached'], cwd)
    if staged.strip():
        return True, staged[:DIFF_LIMIT]
    code, diff, _ = _run(['git', 'diff', 'HEAD'], cwd)
    if code != 0:
        _, diff, _ = _run(['git', 'diff'], cwd)
    return False, diff[:DIFF_LIMIT]


def git_commit(cwd: Path, message: str, *, stage_all_tracked: bool = False) -> str:
    ensure_git(cwd)
    msg = str(message or '').strip()
    if not msg:
        raise GitWorkflowError('Commit message must not be empty.')
    if stage_all_tracked:
        code, out, err = _run(['git', 'add', '-u'], cwd)
        if code != 0:
            raise GitWorkflowError((err or out).strip() or 'git add -u failed')
    code, out, err = _run(['git', 'commit', '-m', msg], cwd)
    if code != 0:
        raise GitWorkflowError((err or out).strip() or 'git commit failed')
    return (out or err).strip()


def worktree_list(cwd: Path) -> str:
    ensure_git(cwd)
    code, out, err = _run(['git', 'worktree', 'list'], cwd)
    if code != 0:
        raise GitWorkflowError((err or out).strip() or 'git worktree list failed')
    return out.strip()


def worktree_add(cwd: Path, branch: str, path: str | None = None) -> Path:
    ensure_git(cwd)
    branch = str(branch or '').strip()
    if not branch or branch.startswith('-'):
        raise GitWorkflowError('Invalid branch name %r.' % branch)
    dest = Path(path).expanduser().resolve() if path else (cwd.parent / (cwd.name + '-' + branch.replace('/', '-')))
    if dest.exists():
        raise GitWorkflowError('Target worktree path already exists: %s' % dest)
    # Check if branch exists already
    code, _, _ = _run(['git', 'show-ref', '--verify', '--quiet', 'refs/heads/' + branch], cwd)
    argv = ['git', 'worktree', 'add', str(dest), branch] if code == 0 else ['git', 'worktree', 'add', '-b', branch, str(dest)]
    rc, out, err = _run(argv, cwd)
    if rc != 0:
        raise GitWorkflowError((err or out).strip() or 'git worktree add failed')
    return dest


def worktree_remove(cwd: Path, path: str, *, force: bool = False) -> str:
    ensure_git(cwd)
    dest = Path(path).expanduser().resolve()
    argv = ['git', 'worktree', 'remove'] + (['--force'] if force else []) + [str(dest)]
    rc, out, err = _run(argv, cwd)
    if rc != 0:
        raise GitWorkflowError((err or out).strip() or 'git worktree remove failed')
    return (out or err).strip() or str(dest)


def ensure_gh() -> None:
    if not shutil.which('gh'):
        raise GitWorkflowError('GitHub CLI (`gh`) is not installed or not on PATH. Install from https://cli.github.com/ and run `gh auth login`.')


def pr_status(cwd: Path) -> str:
    ensure_git(cwd)
    ensure_gh()
    rc, out, err = _run(['gh', 'pr', 'status'], cwd)
    if rc != 0:
        raise GitWorkflowError((err or out).strip() or 'gh pr status failed')
    return out.strip()


def pr_view(cwd: Path) -> str:
    ensure_git(cwd)
    ensure_gh()
    rc, out, err = _run(['gh', 'pr', 'view'], cwd)
    if rc != 0:
        raise GitWorkflowError((err or out).strip() or 'gh pr view failed')
    return out.strip()


def diff_for_pr(cwd: Path) -> str:
    """Return branch commit diff against base branch (falling back to working-tree diff if none)."""
    ensure_git(cwd)
    for ref in ('@{u}', 'origin/main', 'origin/master', 'main', 'master'):
        rc, base, _ = _run(['git', 'merge-base', 'HEAD', ref], cwd)
        if rc == 0 and base.strip():
            rc2, diff, _ = _run(['git', 'diff', base.strip() + '...HEAD'], cwd)
            if rc2 == 0 and diff.strip():
                return diff[:DIFF_LIMIT]
    _, fallback = diff_for_commit(cwd)
    return fallback


def pr_create(cwd: Path, title: str, body: str) -> str:
    ensure_git(cwd)
    ensure_gh()
    rc, out, err = _run(['gh', 'pr', 'create', '--title', title.strip(), '--body', body.strip()], cwd)
    if rc != 0:
        raise GitWorkflowError((err or out).strip() or 'gh pr create failed')
    return (out or err).strip()
