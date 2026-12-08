"""Always-on timing of every coding turn, through the Genome bookkeeper. Best effort: it can lose a record, never a turn."""
import hashlib
import json
from pathlib import Path
import platform
import uuid

from . import REVISION


class Timing:
    def __init__(self, project):
        self.directory = Path(project) / '.genome'
        self.path = self.directory / 'timing.sqlite'
        self.errors, self._book = 0, None

    def _ledger(self):
        if self._book is None:
            from .bookkeeper import Bookkeeper
            self.directory.mkdir(parents=True, exist_ok=True)
            ignore = self.directory / '.gitignore'
            if not ignore.exists():
                ignore.write_text('*\n', encoding='utf-8')
            self._book = Bookkeeper(self.path)
        return self._book

    @staticmethod
    def profile(provider, model, tool_names, check, *, task_family='coding-turn', scope='project-folder', effort=None, context='interactive-session'):
        """Declared, never inferred. Runs are only compared when every field matches exactly.
        Default effort and an interactive session give the same profile as samples saved before effort and context were recorded."""
        contract = 'check:' + hashlib.sha256(check.encode('utf-8')).hexdigest()[:12] if check else 'check:none'
        ordered_tools = sorted(tool_names)
        if len(ordered_tools) > 32:
            ordered_tools = ordered_tools[:31] + ['tools:+%d' % (len(ordered_tools) - 31)]
        return {'task_family': str(task_family or 'coding-turn'), 'scope': str(scope or 'project-folder'),
                'model': '%s:%s' % (provider, model),
                'model_config': 'effort:%s' % effort if effort and effort != 'default' else 'provider-default',
                'tools': ordered_tools, 'context': str(context or 'interactive-session'),
                'harness_revision': REVISION, 'validation_profile': contract,
                'environment': platform.system() or 'os-not-reported', 'parallelism': 1}

    def _try(self, action):
        try:
            return action(self._ledger())
        except Exception:
            self.errors += 1
            return None

    def start(self, profile, *, run_id=None):
        return self._try(lambda book: book.start(profile, run_id=run_id))

    def wait(self, run, reason='human'):
        if run:
            self._try(lambda book: book.wait(run, reason))

    def resume(self, run):
        if run:
            self._try(lambda book: book.resume(run))

    def retry(self, run, reason='project check failed'):
        """Record a failed check attempt and advance the run to its next attempt on the same clock."""
        if not run:
            return
        def _step(book):
            book.validate(run, 'failed', reason)
            book.retry(run, reason)
        self._try(_step)

    def end(self, run, outcome, evidence=''):
        """outcome: 'passed' (the project check passed), 'failed', 'unchecked' (no check ran), 'cancelled' or 'error'."""
        if not run:
            return
        def close(book):
            if outcome == 'passed':
                book.validate(run, 'passed', evidence or 'project check passed')
                book.finish(run, 'succeeded')
            elif outcome == 'failed':
                book.validate(run, 'failed', evidence or 'project check failed')
                book.finish(run, 'failed')
            elif outcome == 'unchecked':        # finished, but nothing verified it: recorded, never counted as a success sample
                book.interrupt(run, 'finished-without-a-check')
            elif outcome == 'cancelled':
                book.finish(run, 'cancelled')
            else:
                book.finish(run, 'failed')
        self._try(close)

    def curate_correction(self, prior_run_id, current_run_id, *, task_id=None, correction_reason='explicit_task_correction'):
        """Fold an explicitly linked same-task prior run under a compatible profile via `Bookkeeper.curate_correction` (`V2-R20`, `F06`, `V2-A21`, `V2-A22`)."""
        if not prior_run_id or not current_run_id or prior_run_id == current_run_id or not self.path.is_file():
            return False
        tid = str(task_id or ('task-' + str(prior_run_id)[:24]))
        res = self._try(lambda book: book.curate_correction(prior_run_id, current_run_id, task_id=tid, correction_reason=correction_reason))
        return res is not None

    def curate_rewind(self, run_ids, *, reason='rewound_by_owner'):
        """Invalidate runs whose changes were undone/rewound via `Bookkeeper.invalidate_rewind` (`V2-R20`, `F06`, `V2-A22`)."""
        ids = [r for r in (run_ids or ()) if r]
        if not ids or not self.path.is_file():
            return 0
        res = self._try(lambda book: book.invalidate_rewind(ids, reason=reason))
        return int(res or 0)

    def estimate(self, profile):
        if not self.path.is_file():
            return None
        return self._try(lambda book: book.estimate(profile))


def load_config(project):
    try:
        value = json.loads((Path(project) / '.genome' / 'config.json').read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(project, value):
    directory = Path(project) / '.genome'
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / '.gitignore').exists():
        (directory / '.gitignore').write_text('*\n', encoding='utf-8')
    (directory / 'config.json').write_text(json.dumps(value, indent=2, sort_keys=True), encoding='utf-8')
