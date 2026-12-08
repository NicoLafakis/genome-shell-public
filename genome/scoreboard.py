"""The scoreboard: fixed coding tasks run through a real Session and Tools, scored by a fixed deterministic scorer.

Every answer runs in a guarded child process (scoreboard_child.py). That is a guard, not a sandbox. Expected values stay
in this process. Results are kept under the Genome settings folder, in scoreboard/, and are never overwritten.
"""
import copy
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import time
import uuid

from . import learning, loop, openai_signin
from .action_authority import ContainedProcessRunner, ContainmentPolicy
from .openai_signin import Endpoints
from .providers import AnthropicProvider, OpenAIProvider, ProviderError
from .response_evaluation import _hash, _json
from .tools import RUN_MARKER, SPECS, Tools

CHILD_SECONDS, DENIED = 10, 97
MAX_CALLS, MAX_TOKENS = 650, 3_500_000              # a board: enough for every task to use every step (at most 600 calls)
PAIR_CALLS, PAIR_TOKENS = 1_000, 8_000_000          # a lesson pair: at most 960 calls
CEILING_CALLS, CEILING_TOKENS = 2_000, 10_000_000   # the owner may raise or lower the limits, never past these
MAX_STEPS, MAX_CHECK_ROUNDS, OUTPUT_LIMIT = 10, 2, 20_000
RETRY_WAITS = (2, 5, 15)      # seconds before each of up to three more tries after a transient provider error; every try is a counted call
TRANSIENT = frozenset({'network', '429', '500', '502', '503', '504', 'rate_limit_exceeded', 'rate_limit_error', 'server_error',
                       'overloaded_error', 'api_error'})          # a dropped connection, a busy server or a short rate limit
CHECK, CLAUDE_BASE = 'board check', 'https://api.anthropic.com/v1'
NOTE = 'zz_learned'           # the standing-note key: it sorts after the owner's personality and project notes
TOOL_NAMES = ('list_files', 'read_file', 'search_text', 'write_file', 'edit_file')

SCORER, CHILD = Path(__file__), Path(__file__).with_name('scoreboard_child.py')
TASKS = Path(__file__).with_name('scoreboard-tasks-v2.json')          # 6 practice, 24 held out: harder, so a lesson has room to help
TASKS_V1 = Path(__file__).with_name('scoreboard-tasks-v1.json')       # 6 practice, 12 held out; kept loadable. Runs compare only within one task file
SPLITS, FAMILIES = ('practice', 'held_out'), ('repair', 'two_file', 'refactor', 'json_edit')
_started = None               # the manifest captured when this process started
_ID = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')
_PATH = re.compile(r'[A-Za-z0-9_]+(?:/[A-Za-z0-9_]+)*\.(?:py|json|md|txt)')
_CALL = re.compile(r'[a-z_][a-z0-9_]*:[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*')
_ERROR = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,59}')
_TASK_KEYS = {'id', 'split', 'family', 'prompt', 'files', 'unchanged', 'visible', 'scorer', 'solution'}


class Refused(Exception):
    """A plain sentence for the terminal: the run did not start."""


def _need(condition, message):
    if not condition:
        raise ValueError('scoreboard tasks: ' + message)


def _text_files(value):
    return isinstance(value, dict) and bool(value) and all(_PATH.fullmatch(path) and isinstance(text, str) for path, text in value.items())


def _valid_case(case):
    if not isinstance(case, dict):
        return False
    if set(case) == {'call', 'args', 'expected'}:
        return isinstance(case['call'], str) and bool(_CALL.fullmatch(case['call'])) and isinstance(case['args'], list)
    return set(case) == {'json', 'expected'} and isinstance(case['json'], str) and bool(_PATH.fullmatch(case['json']))


def load_tasks(path=None):
    value = _json(Path(path or TASKS).read_bytes())
    _need(isinstance(value, dict) and set(value) == {'schema', 'tasks'} and value['schema'] == 1 and isinstance(value['tasks'], list),
          'unknown schema or field')
    seen = set()
    for task in value['tasks']:
        _need(isinstance(task, dict) and set(task) == _TASK_KEYS, 'unknown or missing task field')
        _need(isinstance(task['id'], str) and _ID.fullmatch(task['id']) and task['id'] not in seen, 'bad or duplicate id')
        seen.add(task['id'])
        _need(task['split'] in SPLITS and task['family'] in FAMILIES, 'unknown split or family')
        _need(isinstance(task['prompt'], str) and task['prompt'].strip(), 'empty prompt')
        _need(_text_files(task['files']) and _text_files(task['solution']), 'bad file path or content')
        _need(isinstance(task['unchanged'], list) and task['unchanged'] and set(task['unchanged']) <= set(task['files'])
              and not set(task['unchanged']) & set(task['solution']), 'bad list of unchanged files')
        for cases in (task['visible'], task['scorer']):
            _need(isinstance(cases, list) and cases and all(_valid_case(case) for case in cases), 'bad case')
    return value['tasks']


def _same(value, expected):
    """Equal as JSON, with numbers by value: 1 is 1.0, but not "1" and not true."""
    if type(value) in (int, float) and type(expected) in (int, float):
        return value == expected
    if type(value) is not type(expected):
        return False
    if isinstance(value, list):
        return len(value) == len(expected) and all(map(_same, value, expected))
    if isinstance(value, dict):
        return value.keys() == expected.keys() and all(_same(value[name], expected[name]) for name in expected)
    return value == expected


def _ask(cases, folder, cancel_event=None):
    """The child's answer to each case, or the one error name that covers them all. Expected values stay here."""
    payload = json.dumps([{key: case[key] for key in ('call', 'args', 'json') if key in case} for case in cases])
    runner = ContainedProcessRunner(ContainmentPolicy(allowed_roots=(Path(folder),)))
    python = getattr(sys, '_base_executable', None) or sys.executable          # a venv launcher would start a second process with a console
    receipt = runner.run([python, '-I', '-B', '-S', str(CHILD), payload], cwd=folder, timeout_s=CHILD_SECONDS, env={RUN_MARKER: '1'},
                         cancel_event=cancel_event, no_console=True)
    if receipt.cancelled:
        return None, 'Cancelled'
    if receipt.timed_out:
        return None, 'Timeout'
    if receipt.exit_code == DENIED:
        return None, 'Denied'
    if receipt.exit_code != 0:
        return None, 'Crash'
    try:
        line = receipt.stdout.replace('\r\n', '\n')
        if line.count('\n') != 1 or not line.endswith('\n'):
            raise ValueError
        answer = _json(line)
        if not isinstance(answer, dict) or set(answer) != {'results'}:
            raise ValueError
        results = answer['results']
        if not isinstance(results, list) or len(results) != len(cases) or not all(isinstance(r, dict) and len(r) == 1 and set(r) <= {'value', 'error'} for r in results):
            raise ValueError
    except (ValueError, TypeError, KeyError, RecursionError):
        return None, 'ExtraOutput'
    return results, None


def _grade(cases, folder, cancel_event=None):
    """(number of the first failed case, bounded error name), or (None, None) when every case passes."""
    results, error = _ask(cases, folder, cancel_event)
    if error:
        return 1, error
    for number, (case, result) in enumerate(zip(cases, results), 1):
        if 'error' in result:
            name = result['error']
            return number, name if isinstance(name, str) and _ERROR.fullmatch(name) else 'Error'
        if not _same(result['value'], case['expected']):
            return number, 'WrongAnswer'
    return None, None


def _protected_changed(task, folder):
    for path in task['unchanged']:
        target = Path(folder) / path
        if target.with_suffix('').is_dir():          # a package of that name would be imported instead
            return True
        try:
            if target.read_bytes() != task['files'][path].encode('utf-8'):
                return True
        except OSError:
            return True
    return False


def score(task, folder):
    before = _protected_changed(task, folder)
    case, error = _grade(task['scorer'], folder)
    changed = before or _protected_changed(task, folder)          # the scored code may have changed it just now
    if changed:
        case, error = None, 'ProtectedFileChanged'
    return {'passed': error is None, 'case': case, 'error': error, 'changed_protected': changed}


def origin(provider):
    """'live' only for an untouched real provider talking to its real address. Computed, never supplied."""
    kind, values = type(provider), getattr(provider, '__dict__', {})
    if kind not in (OpenAIProvider, AnthropicProvider):
        return 'fixture'
    if any(callable(getattr(kind, name, None)) or (callable(value) and name != '_post') for name, value in values.items()):
        return 'fixture'
    if kind is OpenAIProvider:
        real = values.get('_post') is openai_signin._post and type(values.get('endpoints')) is Endpoints and values['endpoints'] == Endpoints()
    else:
        real = provider.base == CLAUDE_BASE
    return 'live' if real else 'fixture'


def manifest():
    """SHA-256 of every shipped Genome file, as TART records it."""
    root = Path(__file__).resolve().parent
    return {p.relative_to(root).as_posix(): _hash(p.read_bytes()) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.py', '.json')}


def capture():
    """Called first in cli.main(): the files this process was started from. Later calls keep the first answer."""
    global _started
    if _started is None:
        try:
            _started = manifest()
        except OSError:
            pass             # a live run is then refused


def _as_started():
    """False as well when a file cannot be read: a run is never lost over it, only marked incomplete."""
    try:
        return _started is not None and manifest() == _started
    except OSError:
        return False


def _fixed_files():
    """SHA-256 of the task file, the scorer and the child; None for one that cannot be read."""
    found = {}
    for name, path in (('tasks_sha256', TASKS), ('scorer_sha256', SCORER), ('child_sha256', CHILD)):
        try:
            found[name] = _hash(path.read_bytes())
        except OSError:
            found[name] = None
    return found


class CapReached(ProviderError):
    """The board's own limit: the next call was not sent."""


def _sleep(seconds):          # tests patch this so they never wait
    time.sleep(seconds)


class CappedProvider:
    """Counts every call before it is sent and refuses past the cap. No hidden second request: the provider's own connection
    retries and the sign-in resend are off, on a copy, so the owner's provider is unchanged. A transient error (TRANSIENT) is
    tried again here, up to three more times after RETRY_WAITS, and each try is one more counted call within the same cap."""
    def __init__(self, provider, calls, tokens):
        self.inner, self.max_calls, self.max_tokens = copy.copy(provider), calls, tokens
        self.inner.resend_after_401 = False
        self.calls = self.tokens = self.unreported = 0

    def __getattr__(self, name):
        return getattr(self.__dict__['inner'], name)

    def _admit(self, reserved):
        if self.calls >= self.max_calls:
            raise CapReached('The call limit was reached.', 'call_cap')
        if self.tokens + reserved > self.max_tokens:
            raise CapReached('The token limit was reached.', 'token_cap')

    def respond(self, instructions, history, tools=(), on_text=None):
        # One token for each UTF-8 byte of input: assumed to be an upper bound, not verified.
        reserved = len(json.dumps([instructions, history, list(tools)], ensure_ascii=False).encode('utf-8', 'surrogatepass'))
        for wait in RETRY_WAITS + (None,):
            self._admit(reserved)
            self.calls, self.tokens, self.unreported = self.calls + 1, self.tokens + reserved, self.unreported + 1
            try:
                with openai_signin.no_retry():
                    reply = self.inner.respond(instructions, history, tools, on_text)
                break
            except CapReached:
                raise
            except ProviderError as error:          # a failed try keeps its reservation: it may have used tokens
                if wait is None or str(error.code) not in TRANSIENT:
                    raise
                self._admit(reserved)          # no wait for a try the cap would refuse
                _sleep(wait)
        usage = reply.get('usage')
        if usage:
            self.tokens, self.unreported = self.tokens - reserved + usage['input'] + usage['output'], self.unreported - 1
        return reply


class Canned:
    """Plays back each task's reference solution: proves the path works, says nothing about any model."""
    name, label, model = 'fixture', 'Canned answers', 'canned'

    def __init__(self, tasks):
        self.solutions = {task['prompt']: task['solution'] for task in tasks}

    def respond(self, instructions, history, tools=(), on_text=None):
        if history[-1]['role'] == 'tool':
            return {'text': 'Done.', 'calls': []}
        return {'text': '', 'calls': [{'id': 'c%d' % number, 'name': 'write_file', 'arguments': {'path': path, 'content': text}}
                                      for number, (path, text) in enumerate(self.solutions[history[0]['text']].items())]}


class BoardTools(Tools):
    """The file tools in one temporary folder. The only thing that runs is the board's own check, through the guarded child."""
    def __init__(self, folder, task):
        super().__init__(folder, lambda *_: False, allowed=TOOL_NAMES)
        self.mode, self.task = 'edits', task

    def run(self, command, timeout=None):
        if command != CHECK:
            return None, 'Only the board check runs here.'
        case, error = _grade(self.task['visible'], self.root, self.cancel_event)          # a failed start ends the run, not the model's fault
        return (0, 'All visible cases passed.') if error is None else (1, 'case %d failed: %s' % (case, error))


def _result(task, **values):
    return {'id': task['id'], 'split': task['split'], 'family': task['family'], 'status': 'not_run', 'outcome': None, 'error': None,
            'case': None, 'changed_protected': False, 'steps': 0, 'calls': 0, 'tool_calls': 0, 'usage': None, 'output': None, **values}


def run_task(task, provider, standing_text=''):
    """One task in a fresh temporary folder, through a real Session and Tools. A provider error or Ctrl+C here is the caller's."""
    with tempfile.TemporaryDirectory(prefix='genome-board-', ignore_cleanup_errors=True) as folder:
        for path, text in task['files'].items():
            target = Path(folder) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding='utf-8', newline='')
        tools = BoardTools(folder, task)
        session = loop.Session(provider, tools, check=CHECK, max_steps=MAX_STEPS, max_check_rounds=MAX_CHECK_ROUNDS,
                               specs=[spec for spec in SPECS if spec['name'] in TOOL_NAMES])
        if standing_text:
            session.notes[NOTE] = standing_text
        outcome = session.turn(task['prompt'])['outcome']
        files = {path: (tools.root / path).read_text(encoding='utf-8', errors='replace')[:OUTPUT_LIMIT]
                 for path in sorted(tools.changed) if (tools.root / path).is_file()}
        done = _result(task, outcome=outcome, steps=session.usage['requests'], tool_calls=session.usage['tool_calls'],
                       usage={key: session.usage[key] for key in ('input', 'output', 'unreported')},
                       output={'reply': session.last_reply()[:OUTPUT_LIMIT], 'files': files})
        if outcome != 'cancelled':
            scored = score(task, folder)
            done.update(status='pass' if scored.pop('passed') else 'fail', **scored)
        return done


def instructions_sha256():
    """The fixed text the model sees on the board: the instructions and the board's tool descriptions."""
    return _digest({'instructions': _hash(loop.INSTRUCTIONS.encode('utf-8')), 'tools': [spec for spec in SPECS if spec['name'] in TOOL_NAMES]})


def measurement():
    """What a measurement depends on, apart from provider, model and effort: the task file, the scorer, the child and the fixed
    text the model sees. Other Genome files are not part of it, so an ordinary change to Genome keeps proof and applied notes."""
    return {**_fixed_files(), 'instructions_sha256': instructions_sha256()}


def measurement_revision():
    return _digest(measurement())


def harness_revision():
    """One id for the Genome files this process started from and the fixed instructions. Catalog and notes are not part of it."""
    files = manifest() if _started is None else _started
    return _digest({'files': files, 'instructions': _hash(loop.INSTRUCTIONS.encode('utf-8'))})


def _digest(value):
    return _hash(json.dumps(value, sort_keys=True).encode('utf-8'))


def _system():
    return '%s %s' % (sys.platform, sys.getwindowsversion().build if sys.platform == 'win32' else os.uname().release)


def save(directory, name, payload):
    """Exclusive creation keeps every earlier record unchanged."""
    return write(directory, name, payload)[0]


def write(directory, name, payload):
    """save(), also returning the exact bytes written."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target, raw = directory / name, json.dumps(payload, indent=2).encode('utf-8')
    with target.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return target, raw


def key(report):
    return _digest(report['contract'])


def runs(directory):
    """Every board run kept here, oldest first. A started record without a result is an incomplete run."""
    found = {}
    for path in sorted(Path(directory).glob('board-*.json')):
        try:
            record = _json(path.read_bytes())
            if path.name.endswith('.started.json'):
                found.setdefault(record['run_id'], {**record, 'status': 'incomplete', 'score': None})
            else:
                found[record['run_id']] = record
        except (OSError, ValueError, TypeError, KeyError):
            continue             # a damaged file is never a result
    return [found[run_id] for run_id in sorted(found)]


def compare(directory, with_text, without_text):
    """The newest complete live run with with_text, and the newest complete live run before it with the same key whose learned text is
    without_text, so the two differ by exactly one lesson. None when either is missing. Worse: 2 or more fewer held-out passes, or a
    must-not-change file changed in a task where the earlier run did not change one. Never undoes anything."""
    def whole(run):          # a damaged file is never a result
        return (run.get('status') == 'complete' and isinstance(run.get('contract'), dict) and run['contract'].get('origin') == 'live'
                and isinstance(run.get('tasks'), list) and all(isinstance(task, dict) and {'id', 'split', 'status', 'changed_protected'} <= set(task)
                                                               for task in run['tasks']))
    complete = [run for run in runs(directory) if whole(run)]
    after = next((run for run in reversed(complete) if run.get('learned_text_sha256') == _learned(with_text)), None)
    before = after and next((run for run in reversed(complete) if run['run_id'] < after['run_id'] and key(run) == key(after)
                             and run.get('learned_text_sha256') == _learned(without_text)), None)
    if not before:
        return None
    held = [[task for task in run['tasks'] if task['split'] == 'held_out'] for run in (before, after)]
    passes = [sum(task['status'] == 'pass' for task in tasks) for tasks in held]
    earlier = {task['id'] for task in held[0] if task['changed_protected']}
    changed = sorted(task['id'] for task in held[1] if task['changed_protected'] and task['id'] not in earlier)
    return {'before': passes[0], 'after': passes[1], 'of': len(held[1]), 'changed': changed, 'worse': passes[0] - passes[1] >= 2 or bool(changed)}


def baseline(directory, report):
    """The earliest complete comparable run with no learned text, or None."""
    for run in runs(directory):
        if run.get('status') == 'complete' and run.get('learned_text_sha256') == [] and isinstance(run.get('contract'), dict) and key(run) == key(report):
            return run
    return None


# ---- testing one lesson: the decision is fixed in code
LEVEL = Fraction(1, 20)


def threshold(k):
    """The k-th live decision on one task file, provider and model must clear 0.05 / (k(k+1))."""
    return LEVEL / (k * (k + 1))


def p_value(wins, losses):
    """One-sided exact sign test: the chance of this many wins or more if the lesson made no difference."""
    tasks = wins + losses
    return Fraction(sum(math.comb(tasks, n) for n in range(wins, tasks + 1)), 2 ** tasks)


def needed(k):
    """Wins with no loss that the k-th decision needs: also the fewest compared tasks that can decide it."""
    wins = 0
    while p_value(wins, 0) > threshold(k):
        wins += 1
    return wins


def _tokens(result):
    """Input plus output tokens of one arm, or None when its usage is missing or partly unreported."""
    usage = result.get('usage')
    if not isinstance(usage, dict) or usage.get('unreported'):
        return None
    return usage['input'] + usage['output']


def decide(pairs, k):
    """pairs: (without, with) results of the held-out tasks. A task counts for the lesson when only the arm with it passes, or both
    pass and the arm with it used fewer tokens; against it when the reverse. Ties, both failing and unknown token counts are not
    counted. A changed must-not-change file in the arm with the lesson drops it."""
    fixed = broken = cheaper = costlier = tokens_without = tokens_with = 0
    for without, with_ in pairs:
        passed = (without['status'] == 'pass', with_['status'] == 'pass')
        if passed == (False, True):
            fixed += 1
        elif passed == (True, False):
            broken += 1
        elif passed == (True, True):
            used = (_tokens(without), _tokens(with_))
            if None not in used:
                tokens_without, tokens_with = tokens_without + used[0], tokens_with + used[1]
                cheaper, costlier = cheaper + (used[1] < used[0]), costlier + (used[1] > used[0])
    better, worse = fixed + cheaper, broken + costlier
    if any(with_['changed_protected'] for _, with_ in pairs):
        decision = 'rejected'
    elif p_value(better, worse) <= threshold(k):
        decision = 'supported'
    else:          # too few tasks differed to ever decide: never dropped for that
        decision = 'uncertain' if better + worse < needed(k) else 'rejected'
    return {'decision': decision, 'better': better, 'worse': worse, 'fixed': fixed, 'broken': broken, 'cheaper': cheaper, 'costlier': costlier,
            'tokens_without': tokens_without, 'tokens_with': tokens_with,
            'without_failures': sum(without['status'] != 'pass' for without, _ in pairs), 'k': k}


def _room(k):
    """Refused, before anything is spent, when the current task file has fewer held-out tasks than the k-th decision needs."""
    if sum(task['split'] == 'held_out' for task in load_tasks()) < needed(k):
        raise Refused('This task set has too few held-out tasks for this test. Nothing was spent.')


def limits(calls=MAX_CALLS, tokens=MAX_TOKENS):
    """The owner may raise or lower the limits, up to a fixed ceiling."""
    if calls < 1 or tokens < 1:
        raise Refused('The limits must be at least 1.')
    return min(calls, CEILING_CALLS), min(tokens, CEILING_TOKENS)


def _run_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8]


def _contract(provider, source, fixed, calls, tokens):
    return {'origin': source, **fixed, 'instructions_sha256': instructions_sha256(), 'harness_revision': harness_revision(),
            'provider': provider.name, 'model': provider.model,
            'effort': getattr(provider, 'effort', 'default'),
            'limits': {'calls': calls, 'tokens': tokens, 'steps': MAX_STEPS, 'check_rounds': MAX_CHECK_ROUNDS, 'child_seconds': CHILD_SECONDS},
            'python': platform.python_version(), 'os': _system()}


def _learned(standing_text):
    return [_hash(standing_text.encode('utf-8'))] if standing_text else []


def run_board(provider, directory, *, calls=MAX_CALLS, tokens=MAX_TOKENS, standing_text='', on_progress=None):
    """Every task once. Returns (report, path of the kept result)."""
    calls, tokens = limits(calls, tokens)
    fixed, source = _fixed_files(), origin(provider)
    live = source == 'live'
    if live and not _as_started():
        raise Refused('Genome\'s own files changed since it started. Please restart Genome, then run the board again.')
    tasks, done, reasons = load_tasks(), [], []
    report = {'suite': 'Genome scoreboard', 'report_schema': 1, 'run_id': _run_id(), 'contract': _contract(provider, source, fixed, calls, tokens),
              'learned_text_sha256': _learned(standing_text)}
    report['comparison_key'] = key(report)
    if live:
        save(directory, 'board-%s.started.json' % report['run_id'], report)
    capped = CappedProvider(provider, calls, tokens)
    try:
        for task in tasks:
            before = capped.calls
            result = run_task(task, capped, standing_text)
            result['calls'] = capped.calls - before
            if result['outcome'] == 'cancelled':
                reasons.append('cancelled')
                break
            done.append(result)
            if on_progress:
                on_progress(result)
    except KeyboardInterrupt:
        reasons.append('cancelled')
    except CapReached as error:
        reasons.append(error.code)
    except ProviderError as error:
        reasons.append('provider_error: ' + str(error.code or 'unknown'))
    except Exception as error:          # not the model's fault: the run is kept, without a score
        reasons.append('scorer_error: ' + type(error).__name__)
    after = _fixed_files()
    if after != fixed:
        reasons.append('scorer_changed')
    if live and not _as_started():
        reasons.append('harness_changed')
    rest = [_result(task) for task in tasks[len(done):]]
    if rest:
        rest[0]['calls'] = capped.calls - sum(result['calls'] for result in done)          # made before it was interrupted
    done += rest
    report.update(status='incomplete' if reasons else 'complete', reasons=reasons, fixed_files_after=after, tasks=done,
                  calls=capped.calls, tokens=capped.tokens, unreported=capped.unreported,
                  score=None if reasons else {split: sum(r['status'] == 'pass' for r in done if r['split'] == split) for split in SPLITS})
    base = baseline(directory, report)
    passed = set() if base is None or reasons else {r['id'] for r in base['tasks'] if r['status'] == 'pass'}
    report.update(baseline_run_id=None if base is None else base['run_id'],
                  regressions=[r['id'] for r in done if r['id'] in passed and r['status'] != 'pass'])
    return report, save(directory, 'board-%s.json' % report['run_id'], report)


def next_k(directory, group):
    """One more than the highest k of the live pairs started for this task file, provider and model (group).
    Only started pair records count, so an abort, kill or cap spends its k."""
    found = [re.fullmatch(r'pair-%s-k([0-9]{4,})\.started\.json' % group, path.name) for path in Path(directory).glob('pair-%s-k*.started.json' % group)]
    return max((int(match.group(1)) for match in found if match), default=0) + 1


def arm_order(task):
    """Which arm runs first, fixed by the task id."""
    return ['with', 'without'] if int(_hash(task['id'].encode('utf-8'))[:8], 16) % 2 else ['without', 'with']


def lesson_text(lesson):
    """The code's own text of a held lesson. The project store, which model-run code can write, only says which one."""
    kind = lesson.get('kind')
    if kind in learning.PROJECT_KINDS:
        raise Refused('This lesson names files in this project. The fixed tasks do not have them, so it cannot be tested here.')
    if kind not in learning.GENERAL or lesson.get('text') != learning.GENERAL[kind]:
        raise Refused('This lesson is not one of Genome\'s own lessons, so it is not tested.')
    return learning.GENERAL[kind]


MEASURED = ('tasks_sha256', 'scorer_sha256', 'child_sha256', 'instructions_sha256', 'provider', 'model', 'effort')


def decision_key(text, contract):
    """One completed decision per lesson text, task file, scorer and child, fixed text the model sees, provider, model and effort.
    Other Genome files are not part of it. It belongs to the text, not to a row."""
    return _digest({'text_sha256': _hash(text.encode('utf-8')), **{name: contract[name] for name in MEASURED}})


def decided(text, store, provider):
    """The newest kept complete live pair that decided this text for the current measurement (task file, scorer, child, fixed
    text), provider, model and effort, or None. A result counts only while its SHA-256 equals the one kept for it in the protected
    settings file."""
    wanted = decision_key(text, {**measurement(), 'provider': provider.name, 'model': provider.model, 'effort': getattr(provider, 'effort', 'default')})
    kept = store.load().get('scoreboard_results')
    kept = kept if isinstance(kept, dict) else {}
    for path in sorted((Path(store.directory) / 'scoreboard').glob('pair-*.json'), reverse=True):
        if not re.fullmatch(r'pair-[0-9a-f]{16}-k[0-9]{4,}\.json', path.name):          # started records and practice runs decide nothing
            continue
        try:
            raw = path.read_bytes()
            if kept.get(path.name[:-len('.json')]) != _hash(raw):
                continue
            record = _json(raw)
            if (record['status'] == 'complete' and record['contract']['origin'] == 'live' and record['decision_key'] == wanted
                    and record['decision']['decision'] in ('supported', 'rejected', 'uncertain')):
                return record
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            continue             # a damaged file is never a result
    return None


def run_pair(provider, store, lesson, *, standing_text='', calls=PAIR_CALLS, tokens=PAIR_TOKENS, on_progress=None):
    """The held-out tasks with and without one lesson's text; everything else is identical. Returns (report, path of the kept result)."""
    text = lesson_text(lesson)
    calls, tokens = limits(calls, tokens)
    directory = Path(store.directory) / 'scoreboard'
    fixed, source = _fixed_files(), origin(provider)
    tasks, done, reasons = [task for task in load_tasks() if task['split'] == 'held_out'], [], []
    report = {'suite': 'Genome lesson pair', 'report_schema': 1, 'run_id': _run_id(), 'contract': _contract(provider, source, fixed, calls, tokens),
              'learned_text_sha256': _learned(standing_text), 'lesson': {'kind': lesson['kind'], 'text_sha256': _hash(text.encode('utf-8'))}}
    report.update(comparison_key=key(report), decision_key=decision_key(text, report['contract']))
    live, group = source == 'live', _digest({name: report['contract'][name] for name in ('tasks_sha256', 'provider', 'model')})[:16]
    if live and not _as_started():
        raise Refused('Genome\'s own files changed since it started. Please restart Genome, then test the lesson again.')
    if live and decided(text, store, provider) is not None:
        raise Refused('This lesson already has a decision for this model, effort and these tasks. It is not tested again. /memory lessons shows it.')
    k = next_k(directory, group)
    while live:          # the started record spends k, before the first call
        _room(k)
        report.update(k=k, pair_id='pair-%s-k%04d' % (group, k))
        if decided(text, store, provider) is not None:          # again, just before k is spent: another window may have decided it
            raise Refused('This lesson already has a decision for this model, effort and these tasks. It is not tested again. /memory lessons shows it.')
        try:
            save(directory, report['pair_id'] + '.started.json', report)
            break
        except FileExistsError:          # another window took this k
            k += 1
    if not live:
        report.update(k=k, pair_id='pair-%s-fixture-%s' % (group, report['run_id']))
    capped = CappedProvider(provider, calls, tokens)
    texts = {'without': standing_text, 'with': '\n\n'.join(part for part in (standing_text, text) if part)}
    try:
        for task in tasks:
            arms = {}
            for name in arm_order(task):
                before = capped.calls
                arms[name] = run_task(task, capped, texts[name])
                arms[name]['calls'] = capped.calls - before
                if arms[name]['outcome'] == 'cancelled':
                    raise KeyboardInterrupt
            done.append({'id': task['id'], 'order': arm_order(task), **arms})
            if on_progress:
                on_progress(done[-1])
    except KeyboardInterrupt:
        reasons.append('cancelled')
    except CapReached as error:
        reasons.append(error.code)
    except ProviderError as error:
        reasons.append('provider_error: ' + str(error.code or 'unknown'))
    except Exception as error:          # not the model's fault: the run is kept, without a decision
        reasons.append('scorer_error: ' + type(error).__name__)
    after = _fixed_files()
    if after != fixed:
        reasons.append('scorer_changed')
    if live and not _as_started():
        reasons.append('harness_changed')
    decision = None if reasons else decide([(task['without'], task['with']) for task in done], k)
    if decision and not live:
        decision['decision'] = 'uncertain'          # a fake provider's result is never evidence, whatever its score
    report.update(status='incomplete' if reasons else 'complete', reasons=reasons, fixed_files_after=after, tasks=done,
                  calls=capped.calls, tokens=capped.tokens, unreported=capped.unreported, decision=decision)
    path, raw = write(directory, report['pair_id'] + '.json', report)
    report['recorded'] = False          # not in the kept file: whether the protected settings file holds its SHA-256
    if live and decision:          # the settings file keeps what was written; proof is read against it
        try:
            with store.lock('scoreboard-results'):
                kept = store.load().get('scoreboard_results')
                store.update(scoreboard_results={**(kept if isinstance(kept, dict) else {}), report['pair_id']: _hash(raw)})
            report['recorded'] = True
        except (OSError, TimeoutError):          # the result stays kept; unrecorded, it proves nothing
            pass
    return report, path
