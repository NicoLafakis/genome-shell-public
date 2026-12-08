"""Session commands beyond the core set in cli.py. Each takes the shared Context and the text after the command name.

A command returns None when it is finished, or a piece of text that the caller should send to the model as the next turn.
"""
import difflib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

from . import (
    REVISION,
    VERSION,
    extensions as extensions_module,
    git_workflow,
    inquiry_store,
    learning,
    library as library_module,
    permissions as permissions_module,
    providers as providers_module,
    scoreboard,
    self_change,
    sessions as sessions_module,
    timing as timing_module,
    ui as ui_module,
    web_fetch,
)
from .tools import RUN_MARKER, Refused

NOTES_FILE, NOTES_LIMIT = 'AGENTS.md', 20_000
MODES = {'ask': 'every file change and every command asks first',
         'edits': 'file changes go ahead without asking; commands still ask',
         'auto': 'nothing asks. Use only in a folder you can afford to have changed',
         'readonly': 'no file changes and no commands at all'}
PERSONALITIES = {'default': '',
                 'concise': 'Style: keep replies short. Lead with the result. No preamble, no recap.',
                 'teach': 'Style: the owner does not write code. Explain what you did and why in plain language, define any technical term you must use, and say what to check.'}
SETTINGS = {'steps': ('max_steps', 'most model steps in one turn', 5, 200), 'rounds': ('max_check_rounds', 'tries at a failing check', 1, 10),
            'timeout': ('command_timeout', 'seconds before a command is stopped', 5, 3600)}
PLAN = ('Plan only. Do not change any file or run any command: this turn is read-only and such calls are refused. '
        'Read what you need, then give a numbered plan: the files you would change, what changes in each, the order, the risks, '
        'and how the result would be checked. End by asking whether to go ahead.\n\nTask: ')


class Context:
    def __init__(self, session, term, store, project, config, library, run_turn, reset_approvals=None, *,
                 idle_scheduler=None, mcp_registry=None, hooks=None, task_scheduler=None, sidecar=None, policy=None, task_manager=None, learner=None):
        self.session, self.term, self.store, self.project = session, term, store, project
        self.config, self.library, self.run_turn = config, library, run_turn
        self.reset_approvals = reset_approvals or (lambda: None)
        self.idle_scheduler = idle_scheduler
        self.mcp_registry = mcp_registry
        self.hooks = hooks
        self.task_scheduler, self.learner = task_scheduler, learner
        self.sidecar = sidecar
        self.policy = policy if policy is not None else getattr(session.tools, 'policy', None)
        self.task_manager = task_manager if task_manager is not None else getattr(session, 'task_manager', None)
        self.shelf, self.chats = sessions_module.Shelf(project), sessions_module.Shelf(project, 'chats')
        self.sid, self.name, self.started, self.last_error = sessions_module.new_id(), '', time.monotonic(), ''
        self._sync_session_id()

    def _sync_session_id(self):
        cog = getattr(self.session, 'cognition', None)
        if cog is not None:
            cog._session_id = self.sid

    # ---- saved conversations -------------------------------------------------------------------------------
    def record(self):
        return {'name': self.name, 'provider': self.session.provider.name, 'model': self.session.provider.model,
                'history': self.session.history, 'goal': self.session.goal, 'todos': self.session.todos}

    def autosave(self):
        if self.session.history:
            try:
                self.shelf.save(self.sid, self.record())
            except (OSError, TypeError, ValueError) as error:
                self.last_error = 'could not save the session: %s' % error

    def adopt(self, record, sid=None):
        self.reset_permissions()
        session = self.session
        raw_hist = list(record.get('history') or [])
        if getattr(session, 'cognition', None) is not None:
            raw_hist, _ = session.cognition.inquiry_store.project_valid_history(raw_hist, scope_id=session.cognition.scope)
        session.history[:] = raw_hist
        session.goal, session.todos = record.get('goal'), list(record.get('todos') or [])
        session.checkpoints.clear()
        self.name = record.get('name') or ''
        self.sid = sid or sessions_module.new_id()
        self._sync_session_id()

    def reset_permissions(self):
        self.session.fixture_cancel()
        self.session.tools.mode = 'ask'
        self.reset_approvals()
        if self.policy is not None:
            self.policy.clear_session_allows()
        if hasattr(self.session, 'set_web_tool'):
            self.session.set_web_tool(False)
        if self.task_manager is not None:
            self.task_manager.close(timeout=3.0)
            self.task_manager.clear()
        if hasattr(self.session.tools, 'is_stopped') and self.session.tools.is_stopped():
            self.session.tools.begin_generation()
        cog = getattr(self.session, 'cognition', None)
        if cog is not None and cog._coordinator is not None:
            cog.coordinator.stop('session_reset')
        if self.idle_scheduler is not None:
            self.idle_scheduler.stop()
        if self.sidecar is not None:
            self.sidecar.invalidate('session_reset')
            tr = getattr(self.sidecar, 'transport', None)
            if tr is not None and hasattr(tr, 'set_allow_live'):
                tr.set_allow_live(False)

    def fresh(self):
        self.autosave()
        self.reset_permissions()
        self.session.history.clear()
        self.session.checkpoints.clear()
        self.session.goal, self.session.todos = None, []
        self.sid, self.name = sessions_module.new_id(), ''
        self._sync_session_id()

    # ---- standing text ---------------------------------------------------------------------------------------
    def load_notes(self):
        path = self.project / NOTES_FILE
        try:
            text = path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            text = ''
        self.session.notes['project'] = ('The owner\'s standing notes for this project, from %s. Follow them:\n\n%s' % (NOTES_FILE, text[:NOTES_LIMIT])) if text.strip() else ''
        return text

    def settings(self):
        return dict(self.store.load().get('settings') or {})

    def apply_settings(self):
        saved = self.settings()
        ui_module.set_theme(saved.get('theme', 'default'))
        self.session.notes['personality'] = PERSONALITIES.get(saved.get('personality', 'default'), '')
        saved_effort = saved.get('effort')
        if saved_effort in providers_module.EFFORT_LEVELS:
            self.session.provider.effort = saved_effort
        for key, (attribute, _, low, high) in SETTINGS.items():
            value = self.config.get(key)
            if isinstance(value, int) and low <= value <= high:
                setattr(self.session.tools if attribute == 'command_timeout' else self.session, attribute, value)


def _age(stamp):
    seconds = max(0, time.time() - stamp)
    for size, unit in ((86400, 'd'), (3600, 'h'), (60, 'm')):
        if seconds >= size:
            return '%d%s ago' % (seconds // size, unit)
    return 'just now'


def _rows(ctx, rows):
    for label, value in rows:
        ctx.term.say('  %s %s' % (ctx.term.style.paint('%-12s' % label, 'dim'), value))


# ---- session ---------------------------------------------------------------------------------------------------
def resume(ctx, rest):
    ctx.autosave()
    saved = [entry for entry in ctx.shelf.all() if entry['id'] != ctx.sid][:10]
    if not saved:
        ctx.term.say('No earlier sessions are saved for this folder.')
        return
    choice = rest
    if not choice:
        ctx.term.title('Pick a session to resume:')
        for number, entry in enumerate(saved, 1):
            ctx.term.option(number, entry['name'] or entry['first'] or entry['id'], '%d turns, %s' % (entry['turns'], _age(entry['updated'])))
        choice = ctx.term.prompt('Session [1]: ').strip() or '1'
    entry = saved[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= len(saved) else next((e for e in saved if e['id'] == choice), None)
    record = entry and ctx.shelf.load(entry['id'])
    if not record:
        ctx.term.bad('There is no saved session %s.' % choice)
        return
    ctx.adopt(record, entry['id'])
    ctx.term.good('Resumed %s (%d turns). Files are as they are on disk now.' % (ctx.name or entry['first'] or entry['id'], entry['turns']))


def new(ctx, rest):
    ctx.fresh()
    ctx.term.good('New conversation. The previous one is saved; /resume brings it back.')


def fork(ctx, rest):
    if not ctx.session.history:
        ctx.term.say('Nothing to fork yet.')
        return
    ctx.autosave()
    ctx.reset_permissions()
    if getattr(ctx.session, 'cognition', None) is not None:
        valid_hist, _ = ctx.session.cognition.inquiry_store.project_valid_history(ctx.session.history, scope_id=ctx.session.cognition.scope)
        ctx.session.history[:] = valid_hist
    ctx.sid, ctx.name = sessions_module.new_id(), (rest or (ctx.name + ' (fork)' if ctx.name else 'fork'))
    ctx._sync_session_id()
    ctx.autosave()
    ctx.term.good('Forked. You are now in a copy named "%s"; the original is saved untouched.' % ctx.name)


def rename(ctx, rest):
    if not rest:
        ctx.term.say('Usage: /rename NAME')
        return
    ctx.name = rest[:80]
    ctx.autosave()
    ctx.term.good('This session is now named "%s".' % ctx.name)


def chat(ctx, rest):
    action, _, tag = rest.partition(' ')
    tag = sessions_module.slug(tag)
    if action == 'list' or not action:
        saved = ctx.chats.all()
        if not saved:
            ctx.term.say('No named chats saved. /chat save NAME keeps this conversation under a name.')
        for entry in saved:
            ctx.term.say('  %s  %s' % (ctx.term.style.paint('%-24s' % entry['id'], 'bold'), ctx.term.style.paint('%d turns, %s' % (entry['turns'], _age(entry['updated'])), 'dim')))
    elif action not in ('save', 'resume', 'delete') or not tag:
        ctx.term.say('Usage: /chat save NAME | /chat resume NAME | /chat list | /chat delete NAME')
    elif action == 'save':
        if not ctx.session.history:
            ctx.term.say('Nothing to save yet.')
        else:
            ctx.chats.save(tag, ctx.record())
            ctx.term.good('Saved this conversation as "%s".' % tag)
    elif action == 'resume':
        record = ctx.chats.load(tag)
        if not record:
            ctx.term.bad('There is no saved chat named %s. /chat list shows them.' % tag)
        else:
            ctx.autosave()
            ctx.adopt(record)
            ctx.term.good('Resumed "%s" as a new session; the saved copy stays as it was.' % tag)
    elif ctx.chats.delete(tag):
        ctx.term.good('Deleted "%s".' % tag)
    else:
        ctx.term.bad('There is no saved chat named %s.' % tag)


def export(ctx, rest):
    if not ctx.session.history:
        ctx.term.say('Nothing to export yet.')
        return
    try:
        target = ctx.session.tools._path(rest or 'genome-session-%s.md' % ctx.sid)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(sessions_module.transcript(ctx.name, ctx.session.history), encoding='utf-8')
    except (Refused, OSError) as error:
        ctx.term.bad('Could not export: %s' % error)
        return
    ctx.term.good('Conversation written to %s' % ctx.session.tools._relative(target))


# ---- context ---------------------------------------------------------------------------------------------------
def compact(ctx, rest):
    ctx.term.hint('  Summarizing the conversation...')
    done = ctx.session.compact(rest)
    if done is None:
        ctx.term.say('Nothing to compact yet.')
        return
    ctx.term.good('Compacted %d messages; retained user-role messages and a model-generated summary of %d characters.' % (done[0], len(done[1])))
    ctx.term.hint('  /rewind can still put files back, but not the conversation from before this point.')


def add_dir(ctx, rest):
    tools = ctx.session.tools
    if rest:
        try:
            target = tools.add_root(rest)
        except Refused as error:
            ctx.term.bad(str(error).capitalize() + '.')
            return
        ctx.session.history.append({'role': 'user', 'origin': 'harness', 'text': 'I added another folder you may work in: %s . Reach its files by absolute path.' % target.as_posix()})
        ctx.term.good('Added %s. Changes there still ask first.' % target)
    _rows(ctx, [('project', str(tools.root))] + [('also', str(folder)) for folder in tools.roots])


_AT = re.compile(r'(?<!\S)@([^\s@]+)')


def attach(ctx, line):
    """Replace nothing in the text; append the content of every file named with @. Returns (text for the model, attached paths)."""
    tools, attached, extra = ctx.session.tools, [], []
    index = None
    for token in dict.fromkeys(_AT.findall(line)):
        token = token.rstrip('.,;:!?)')
        target = None
        try:
            exact = tools._path(token)
            if exact.is_file():
                target = exact
        except Refused:
            pass
        if target is None:
            if index is None:
                index = []
                for path in tools._files(tools.root):
                    index.append(path)
                    if len(index) >= 20_000:
                        break
            wanted = token.replace('\\', '/').lower()
            matches = [p for p in index if tools._relative(p).lower().endswith(wanted) and
                       (len(tools._relative(p)) == len(wanted) or tools._relative(p)[-len(wanted) - 1] == '/')] or \
                      [p for p in index if wanted in p.name.lower()]
            if len(matches) == 1:
                target = matches[0]
            elif matches:
                ctx.term.hint('  @%s matches %d files (%s...). Be more specific.' % (token, len(matches), ', '.join(tools._relative(p) for p in matches[:3])))
        if target is not None:
            name = tools._relative(target)
            try:
                content = tools.tool_read_file(name)
            except Refused as exc:
                ctx.term.bad('  @%s skipped: %s' % (name, exc))
                continue
            attached.append(name)
            extra.append('[File %s]\n%s' % (name, content))
    return ('\n\n'.join([line] + extra), attached)


def shell(ctx, command):
    """A line the owner typed with a leading !. They typed it, so it runs without asking; the model is told what happened."""
    if not command:
        ctx.term.say('Usage: !command   (runs in the project folder)')
        return
    code, output = ctx.session.tools.run(command)
    ctx.term.say(output.rstrip() or '(no output)')
    (ctx.term.good if code == 0 else ctx.term.bad)('  exit code: %s' % ('none (timed out)' if code is None else code))
    ctx.session.history.append({'role': 'user', 'origin': 'harness', 'text': 'I ran this command myself: `%s`\nexit code: %s\n%s' % (command, code, output or '(no output)')})


# ---- model, account, settings ----------------------------------------------------------------------------------
def status(ctx, rest):
    session, saved = ctx.session, ctx.store.load()
    record = saved.get('openai') or {}
    account = 'API key' if session.provider.name != 'openai' or record.get('api_key') else record.get('email') or 'ChatGPT account'
    goal = session.goal
    _rows(ctx, [('provider', '%s (%s)' % (session.provider.label, account)), ('model', str(session.provider.model)),
                ('effort', str(getattr(session.provider, 'effort', 'default'))),
                ('folder', str(session.tools.root))] + [('also', str(folder)) for folder in session.tools.roots] + [
                ('check', session.check or 'none'), ('permissions', '%s: %s' % (session.tools.mode, MODES[session.tools.mode])),
                ('session', '%s%s, %d messages' % (ctx.sid, ' "%s"' % ctx.name if ctx.name else '', len(session.history))),
                ('context', '{:,} tokens in the last request'.format(session.last_input) if session.last_input else 'not reported yet'),
                ('learning', (saved.get('settings') or {}).get('learning', 'on')),
                ('goal', '%s (%s, round %d)' % (goal['text'][:60], goal['status'], goal['rounds']) if goal else 'none'),
                ('library', '%d skills, %d agents' % (len(ctx.library.skills), len(ctx.library.agents)) if ctx.library is not None else 'none')])
    ctx.term.hint('  Genome cannot see how much of your plan allowance or API budget is left. /usage shows this session\'s counts.')


def permissions(ctx, rest):
    tools = ctx.session.tools
    parts = rest.strip().split()
    sub = parts[0].lower() if parts else ''
    args = parts[1:] if parts else []

    if rest in MODES:
        ctx.session.fixture_cancel()
        ctx.reset_approvals()
        if ctx.policy is not None:
            ctx.policy.clear_session_allows()
        if ctx.sidecar is not None and hasattr(ctx.sidecar, 'bump_revisions'):
            ctx.sidecar.bump_revisions(constraint=True)
        tools.mode = rest
        ctx.term.good('Permissions: %s. %s.' % (rest, MODES[rest].capitalize()))
        ctx.term.hint('  This lasts for this session only. Every new session starts at "ask".')
        return

    if sub == 'allow':
        if ctx.policy is None:
            ctx.term.bad('Permission rule policy is not attached to this session.')
            return
        if not args or any(a in ('--project', '--user') for a in args):
            ctx.term.bad('Session-only allow rules only (persisting allows is forbidden). Usage: /permissions allow TOOL[:GLOB]')
            return
        try:
            rule = ctx.policy.add_session_allow(' '.join(args))
        except ValueError as exc:
            ctx.term.bad(str(exc))
            return
        if ctx.sidecar is not None and hasattr(ctx.sidecar, 'bump_revisions'):
            ctx.sidecar.bump_revisions(constraint=True)
        ctx.term.good('Added session-only allow rule: %s (cleared on /new, /resume, /fork, or exit).' % rule)
        return

    if sub == 'deny':
        if ctx.policy is None:
            ctx.term.bad('Permission rule policy is not attached to this session.')
            return
        scope = 'session'
        rule_parts = []
        for tok in args:
            if tok == '--project':
                scope = 'project'
            elif tok == '--user':
                scope = 'user'
            elif tok == '--session':
                scope = 'session'
            else:
                rule_parts.append(tok)
        if not rule_parts:
            ctx.term.say('Usage: /permissions deny TOOL[:GLOB] [--session|--project|--user]')
            return
        try:
            rule = ctx.policy.add_deny(' '.join(rule_parts), scope=scope)
        except ValueError as exc:
            ctx.term.bad(str(exc))
            return
        if ctx.sidecar is not None and hasattr(ctx.sidecar, 'bump_revisions'):
            ctx.sidecar.bump_revisions(constraint=True)
        ctx.term.good('Added %s deny rule: %s (overrides all modes including auto).' % (scope, rule))
        return

    if sub == 'rules':
        if ctx.policy is None:
            ctx.term.say('Mode: %s (no rule policy attached).' % tools.mode)
            return
        _rows(ctx, [
            ('mode', '%s (%s)' % (tools.mode, MODES[tools.mode])),
            ('allow(sess)', ', '.join(ctx.policy.session_allows) or 'none'),
            ('deny(sess)', ', '.join(ctx.policy.session_denies) or 'none'),
            ('deny(proj)', ', '.join(ctx.policy.project_denies) or 'none'),
            ('deny(user)', ', '.join(ctx.policy.user_denies) or 'none'),
        ])
        for err in ctx.policy.config_errors:
            ctx.term.bad('  config warning: ' + err)
        return

    if sub == 'clear':
        if ctx.policy is None:
            return
        target = args[0].lower() if args else 'allow'
        scope = 'project' if '--project' in args else ('user' if '--user' in args else 'session')
        if target in ('allow', 'all'):
            ctx.policy.clear_session_allows()
        if target in ('deny', 'all'):
            ctx.policy.clear_denies(scope=scope)
        if ctx.sidecar is not None and hasattr(ctx.sidecar, 'bump_revisions'):
            ctx.sidecar.bump_revisions(constraint=True)
        ctx.term.good('Cleared %s rules (%s scope).' % (target, scope))
        return

    if rest:
        ctx.term.say('Choose one of: ' + ', '.join(MODES) + '   (or: allow RULE | deny RULE | rules | clear)')
    for name, meaning in MODES.items():
        ctx.term.say('  %s %s%s' % (ctx.term.style.paint('%-9s' % name, 'bold'), meaning, ctx.term.style.paint('   (current)', 'accent') if name == tools.mode else ''))


def config(ctx, rest):
    key, _, value = rest.partition(' ')
    session = ctx.session
    if key in SETTINGS:
        attribute, meaning, low, high = SETTINGS[key]
        if not value.strip().isdigit() or not low <= int(value) <= high:
            ctx.term.say('%s must be a whole number from %d to %d.' % (key, low, high))
            return
        ctx.config[key] = int(value)
        timing_module.save_config(ctx.project, ctx.config)
        ctx.apply_settings()
        ctx.term.good('%s set to %s for this project.' % (key, value.strip()))
        return
    if key:
        ctx.term.say('Settable here: steps, rounds, timeout. The rest have their own commands, shown below.')
    saved = ctx.settings()
    _rows(ctx, [('steps', '%d   %s   /config steps N' % (session.max_steps, SETTINGS['steps'][1])),
                ('rounds', '%d   %s   /config rounds N' % (session.max_check_rounds, SETTINGS['rounds'][1])),
                ('timeout', '%d   %s   /config timeout N' % (session.tools.command_timeout, SETTINGS['timeout'][1])),
                ('check', '%s   /check' % (session.check or 'none')), ('permissions', '%s   /permissions' % session.tools.mode),
                ('theme', '%s   /theme' % saved.get('theme', 'default')), ('personality', '%s   /personality' % saved.get('personality', 'default')),
                ('effort', '%s   /effort' % getattr(session.provider, 'effort', 'default')),
                ('model', '%s   /model' % session.provider.model)])


def _choice(ctx, rest, options, key, label, apply):
    if rest in options:
        saved = ctx.settings()
        saved[key] = rest
        ctx.store.update(settings=saved)
        apply()
        ctx.term.good('%s: %s.' % (label, rest))
        return
    if rest:
        ctx.term.say('Choose one of: ' + ', '.join(options))
    current = ctx.settings().get(key, 'default')
    for name in options:
        ctx.term.say('  %s%s' % (ctx.term.style.paint(name, 'bold'), ctx.term.style.paint('   (current)', 'accent') if name == current else ''))


def personality(ctx, rest):
    _choice(ctx, rest, PERSONALITIES, 'personality', 'Personality', ctx.apply_settings)


def theme(ctx, rest):
    _choice(ctx, rest, ui_module.THEMES, 'theme', 'Theme', ctx.apply_settings)
    if not ctx.term.fancy:
        ctx.term.hint('  Colours only show in a terminal that supports them.')


# ---- code ------------------------------------------------------------------------------------------------------
def _paint_diff(ctx, text):
    paint = ctx.term.style.paint
    for line in text.splitlines():
        color = 'add' if line.startswith('+') and not line.startswith('+++') else 'cut' if line.startswith('-') and not line.startswith('---') else \
                'accent' if line.startswith('@@') else None
        ctx.term.say(paint(line, color) if color else line)


def diff(ctx, rest):
    tools = ctx.session.tools
    code, _ = tools.run('git rev-parse --is-inside-work-tree')
    if code == 0:
        _, state = tools.run('git status --short')
        if not state.strip():
            ctx.term.say('No changes: the folder matches the last commit.')
            return
        ctx.term.say(state.rstrip())
        code, changes = tools.run('git diff HEAD')
        if code != 0:
            _, changes = tools.run('git diff')
        if changes.strip():
            ctx.term.say()
            _paint_diff(ctx, changes)
        ctx.term.hint('  Lines marked ?? are new files git is not tracking yet.')
        return
    first = {}
    for target, before in tools.journal:
        first.setdefault(target, before)
    if not first:
        ctx.term.say('This folder is not a git repository and Genome has changed nothing in this session.')
        return
    for target, before in first.items():
        old = (before or b'').decode('utf-8', 'replace').splitlines()
        try:
            now = target.read_text(encoding='utf-8', errors='replace').splitlines()
        except OSError:
            now = []
        name = tools._relative(target)
        _paint_diff(ctx, '\n'.join(difflib.unified_diff(old, now, 'before/' + name, 'now/' + name, lineterm='')) or '%s: back to how it started' % name)
    ctx.term.hint('  Not a git repository, so this shows only what Genome changed in this session.')


def rewind(ctx, rest, files=True, chat=True):
    points = ctx.session.checkpoints
    if not points:
        ctx.term.say('Nothing to go back to yet. Checkpoints are made at the start of every turn and last until you quit.')
        return
    which, _, what = rest.partition(' ')
    if what in ('chat', 'files'):
        chat, files = what == 'chat', what == 'files'
    if not which or not which.isdigit() or not 1 <= int(which) <= len(points):
        journal = ctx.session.tools.journal
        for number, point in enumerate(points, 1):
            end = points[number]['journal'] if number < len(points) else len(journal)
            count = len({target for target, _ in journal[point['journal']:end]})
            ctx.term.option(number, ' '.join(point['text'].split())[:64], '%d file change%s' % (count, '' if count == 1 else 's'))
        ctx.term.say('  /rewind N goes back to just before turn N (conversation and files).  /rewind N chat  or  /rewind N files  does one only.  /undo is the last turn.')
        return
    restored, rewound = ctx.session.rewind(int(which) - 1, chat=chat, files=files)
    parts = []
    if files:
        parts.append('put back %d file%s%s' % (len(restored), '' if len(restored) == 1 else 's', ': ' + ', '.join(restored) if restored else ''))
    if chat:
        parts.append('conversation rewound' if rewound else 'conversation could not be rewound past a /compact')
    ctx.term.good('Went back to before turn %s: %s.' % (which, '; '.join(parts)))
    ctx.term.hint('  Commands the model ran are not undone, only file changes made through Genome.')


def undo(ctx, rest):
    rewind(ctx, str(len(ctx.session.checkpoints)) if ctx.session.checkpoints else '')


def restore(ctx, rest):
    rewind(ctx, (rest or str(len(ctx.session.checkpoints))) + ' files' if ctx.session.checkpoints else '')


# ---- planning --------------------------------------------------------------------------------------------------
def plan(ctx, rest):
    if not rest:
        ctx.term.say('Usage: /plan what you want done.   Genome reads the project and proposes a plan; nothing is changed until you say go.')
        return
    tools, before = ctx.session.tools, ctx.session.tools.mode
    ctx.session.fixture_cancel()
    tools.mode = 'readonly'
    try:
        try:
            ctx.run_turn(PLAN + rest, owner_input=rest, task_family='planning')
        except TypeError:
            ctx.run_turn(PLAN + rest, owner_input=rest)
    finally:
        tools.mode = before
    ctx.term.hint('  Nothing was changed. Say "go ahead" to carry it out, or say what to change in the plan.')


def todos(ctx, rest):
    if not ctx.session.todos:
        ctx.term.say('No to-do list yet. The model keeps one during multi-step work.')
    for item in ctx.session.todos:
        ctx.term.say('  %s %s' % ('[x]' if item['done'] else '[ ]', ctx.term.style.paint(item['text'], 'dim') if item['done'] else item['text']))


def side(ctx, rest):
    if not rest:
        ctx.term.say('Usage: /side a quick question.   It is answered without tools and is not added to the conversation.')
        return
    ctx.term.say(ctx.session.aside(rest).strip() or '(no answer)')
    ctx.term.hint('  Side answer. The main conversation is unchanged.')


# ---- notes, extensions, diagnostics ----------------------------------------------------------------------------
def tested(store, provider, item):
    """What the kept live results say about a held lesson for this provider now. Never read from the row."""
    from . import cli
    try:
        found = scoreboard.decided(scoreboard.lesson_text(item), store, provider)
    except Exception:
        found = None
    if found is None:
        return 'not tested'
    decision = found['decision']
    return {'supported': 'kept with %s: %d better, %d worse' % (cli.shown(found['contract']['model']), decision['better'], decision['worse']),
            'rejected': 'dropped: no measured benefit',
            'uncertain': 'could not be shown on these tasks: %d better, %d worse' % (decision['better'], decision['worse'])}[decision['decision']]


def _now(cog):
    clock = getattr(cog, '_clock', None)
    return str(clock.utc_now()) if clock is not None else inquiry_store.utc_now()


def learned_change(ctx, action, entry_id):
    """/memory propose|apply ID. The row only says which lesson; the text is the code's own and must have won a live test."""
    from . import cli
    cog, provider = ctx.session.cognition, ctx.session.provider
    if action == 'apply' and not cli.typed_by_owner(ctx.term):          # a real keyboard: piped input could be the model's
        ctx.term.bad('Type this yourself in a Genome terminal. Nothing was done.')
        return
    try:
        row = next((item for item in learning.held(cog.inquiry_store) if item['entry_id'] == entry_id), None)
        if row is None:
            ctx.term.bad('No possible lesson has that id. /memory lessons lists them.')
            return
        scoreboard.lesson_text(row)          # refuses text that is not the code's own, and project lessons
        lesson_key, text, evidence = self_change.ready(ctx.store, ctx.project, row['kind'], provider, cog.scope, _now(cog))
    except (scoreboard.Refused, self_change.Refused) as error:
        ctx.term.bad(str(error))
        return
    except Exception as error:
        ctx.term.bad('Could not read the lessons: %s' % cli.shown(error))
        return
    decision = evidence['decision']
    ctx.term.say('Lesson %s. The full text Genome would follow in this project, below your own notes:' % lesson_key)
    ctx.term.say('  ' + cli.shown(text))
    ctx.term.say('Kept in: %s' % cli.shown(self_change.target(ctx.store, self_change.project_key(ctx.project), lesson_key)))
    ctx.term.say('Tested with %s, %s, effort %s: %d better, %d worse on the held-out tasks. Evidence: %s.json' % (
        cli.shown(evidence['contract']['provider']), cli.shown(evidence['contract']['model']), cli.shown(evidence['contract']['effort']),
        decision['better'], decision['worse'], evidence['pair_id']))
    ctx.term.say('It is used only with this model and effort and these scoreboard tasks and instructions, and stops if it goes out of date or you forget it.')
    if action == 'propose':
        try:
            self_change.propose(ctx.store, ctx.project, row['kind'], provider, cog.scope, _now(cog))
        except (self_change.Refused, OSError) as error:
            ctx.term.bad(cli.shown(error))
            return
        ctx.term.good('Proposed, not applied. /memory apply %s applies it after you say yes.' % entry_id)
        return
    if not owner_yes(ctx.term, '  Apply this lesson? [y/N]: '):
        return
    unrecorded = None
    try:
        self_change.apply(ctx.store, ctx.project, row['kind'], provider, cog.scope, _now(cog))
    except self_change.Unrecorded as error:
        unrecorded = error
    except (self_change.Refused, OSError, TimeoutError) as error:
        ctx.term.bad(cli.shown(error))
        return
    refresh_learned(ctx)
    ctx.term.good('Applied. Not yet re-tested: /test board live.')
    if unrecorded is not None:
        ctx.term.bad(cli.shown(unrecorded))
    ctx.term.hint('  /memory undo %s removes it. /memory changes lists what is applied.' % lesson_key)


def _loaded(note):
    """The code's own lesson texts in a learned note, in the code's order."""
    return [text for text in learning.GENERAL.values() if text in (note or '')]


def _since(directory, loaded, text):
    """Board runs with and without one applied lesson, the other lessons that load now held the same."""
    others = [one for one in loaded if one != text]
    return scoreboard.compare(directory, self_change.note(others + [text]), self_change.note(others))


def _counts(found):
    return '%d of %d before, %d of %d after; one run each, this may be chance.' % (found['before'], found['of'], found['after'], found['of'])


def _worse(found, lesson_key):
    from . import cli
    changed = ' A must-not-change file was changed in: %s.' % ', '.join(cli.shown(one) for one in found['changed']) if found['changed'] else ''
    return 'Worse on the held-out tasks since %s was applied: %s%s Nothing was undone. /memory undo %s removes it.' % (
        lesson_key, _counts(found), changed, lesson_key)


def learned_changes(ctx):
    """/memory changes: what is applied in this project, whether it is in use now, its re-test and its record."""
    from . import cli
    try:
        approved, records = self_change.changes(ctx.store, ctx.project)
    except Exception as error:
        ctx.term.bad('Could not read the applied changes: %s' % cli.shown(error))
        return
    loaded, directory = _loaded(ctx.session.notes.get(scoreboard.NOTE)), ctx.store.directory / 'scoreboard'
    if not approved:
        ctx.term.say('Nothing is applied in this project. /memory lessons lists the lessons; /memory apply ID applies a tested one.')
    for lesson_key in sorted(approved):
        kind, record = self_change.KEYS.get(lesson_key), approved[lesson_key]
        if kind is None or not isinstance(record, dict):
            ctx.term.say('  %s  not one of Genome\'s own lessons, never used. /memory undo %s removes it.' % (cli.shown(lesson_key), cli.shown(lesson_key)))
            continue
        text = learning.GENERAL[kind]
        ctx.term.say('  %s  %s  %s' % (lesson_key, 'in use now' if text in loaded else 'not in use now', cli.shown(text)))
        ctx.term.hint('      tested with %s, %s, effort %s; applied %s; evidence %s' % tuple(
            cli.shown(record.get(name)) for name in ('provider', 'model', 'effort', 'at', 'evidence')))
        try:
            found = _since(directory, loaded, text)
        except Exception as error:
            ctx.term.bad('      Could not read the board results: %s' % cli.shown(error))
            continue
        if found is None:
            ctx.term.say('      Not yet re-tested: /test board live.')
        elif found['worse']:
            ctx.term.bad('      ' + _worse(found, lesson_key))
        else:
            ctx.term.say('      Re-tested: %s /memory undo %s removes it.' % (_counts(found), lesson_key))
    for record in records[-10:]:
        ctx.term.hint('  %s  %s  %s%s' % (cli.shown(record.get('at')), cli.shown(record.get('event')), cli.shown(record.get('lesson')),
                                         ' (%s)' % cli.shown(record['reason']) if record.get('reason') else ''))


def refresh_learned(ctx, start=False):
    """The learned note as it may load now: approved, proven, not out of date, not forgotten, for this provider, model, effort and
    Genome. Never raises; when anything cannot be read, nothing loads."""
    session = ctx.session
    try:
        cog = getattr(session, 'cognition', None)
        text = self_change.note(self_change.load(ctx.store, ctx.project, session.provider, getattr(cog, 'scope', 'project'), _now(cog), start=start))
    except Exception:
        text = ''
    if session.notes.get(scoreboard.NOTE, '') != text:
        session.notes[scoreboard.NOTE] = text


def memory(ctx, rest):
    action, _, text = rest.partition(' ')
    path = ctx.project / NOTES_FILE
    cog = getattr(ctx.session, 'cognition', None)
    if action == 'add' and text.strip():
        try:
            existing = path.read_text(encoding='utf-8') if path.is_file() else '# Project notes\n'
            path.write_text(existing.rstrip('\n') + '\n- ' + text.strip() + '\n', encoding='utf-8')
        except OSError as error:
            ctx.term.bad('Could not write %s: %s' % (NOTES_FILE, error))
            return
        ctx.load_notes()
        if ctx.sidecar is not None and hasattr(ctx.sidecar, 'bump_revisions'):
            ctx.sidecar.bump_revisions(constraint=True)
        ctx.term.good('Added to %s. Genome reads it at the start of every session in this folder.' % NOTES_FILE)
    elif action == 'notate' and text.strip() and cog is not None:
        entry = cog.notate(text.strip())
        if ctx.sidecar is not None and hasattr(ctx.sidecar, 'bump_revisions'):
            ctx.sidecar.bump_revisions(constraint=True)
        ctx.term.good('Recorded %s notation (%s).' % (entry['kind'], entry['source_id'][:12]))
    elif action == 'journal' and cog is not None:
        items = cog.journals()
        if not items:
            ctx.term.say('No episodic journals recorded yet.')
            return
        for j in items[-10:]:
            ctx.term.say('  %s  %-9s  rounds=%d  files=%s' % (j['id'], j['outcome'], j['check_rounds'], ', '.join(j['changed_files']) or 'none'))
    elif action == 'abstract' and cog is not None:
        created = cog.synthesize_abstractions()
        all_abs = cog.abstractions(active_only=True)
        ctx.term.good('Synthesized %d new candidate abstraction(s) (%d active total).' % (len(created), len(all_abs)))
        for a in all_abs:
            ctx.term.say('  [%s] %s' % (a['status'], a['rule']))
    elif action == 'dream' and cog is not None:
        report = cog.dream()
        ctx.term.good('Dream consolidation %s: %d synthesized, %d promoted (JEV lever=%s).' % (
            report['status'], report['synthesized'], report['promoted'], report['jev_validated']))
    elif action == 'lessons' and cog is not None:
        from . import cli
        try:
            items = learning.held(cog.inquiry_store)
            seen = learning.tallies(cog.inquiry_store, cog.scope)
        except Exception as error:
            ctx.term.bad('Could not read the lessons: %s' % cli.shown(error))
            return
        if not items:
            ctx.term.say('No possible lessons found yet.')
        for item in items:
            now = seen.get(item['payload_digest'])
            tasks, refs, against = (now['tasks'], now['refs'], now['against']) if now else (0, [], 0)
            stale = learning.out_of_date(now, cog.inquiry_store._utc(), cog.file_resolver)
            kind = 'undone turn' if item['kind'] == 'small_changes' else 'recent journal'
            used = learning.GENERAL.get(item['kind']) == item['text'] and item['text'] in _loaded(ctx.session.notes.get(scoreboard.NOTE))
            ctx.term.say('  %s  %-12s  %s  (%s, %s; %s%d task%s, %d %s%s%s)' % (
                cli.shown(item['entry_id']), cli.shown(item['kind']), cli.shown(item['text']), tested(ctx.store, ctx.session.provider, item),
                'in use' if used else 'not in use', 'out of date: %s; ' % stale if stale else '',
                tasks, '' if tasks == 1 else 's', len(refs), kind, '' if len(refs) == 1 else 's', '; %d against' % against if against else ''))
            if now:
                ctx.term.hint('      applies to: %s' % cli.shown('changes to %s in this project' % ', '.join(now['files']) if now['files'] else 'any coding task in this project'))
                ctx.term.hint('      evidence: %s' % ', '.join(cli.shown(ref['source_id'][:40]) for ref in refs[:learning.MAX_EVIDENCE]))
    elif action == 'learning' and text.strip() in ('', 'on', 'off'):
        from . import cli
        if text.strip():
            saved = ctx.settings()
            saved['learning'] = text.strip()
            ctx.store.update(settings=saved)
            ctx.term.good('Automatic learning is %s.' % text.strip())
            return
        ctx.term.say('Automatic learning is %s. /memory learning %s changes it.' % (('on', 'off') if learning.enabled(ctx.store) else ('off', 'on')))
        if cog is not None:
            try:
                ctx.term.say('  %d of %d possible lessons held, not tested and not in use. /memory lessons shows them.' % (
                    len(learning.held(cog.inquiry_store)), learning.MAX_LESSONS))
            except Exception as error:
                ctx.term.bad('  Could not read the lessons: %s' % cli.shown(error))
        if ctx.learner is not None and ctx.learner.error:
            ctx.term.bad('  The last pass ended early: %s' % cli.shown(ctx.learner.error))
    elif action in ('propose', 'apply') and text.strip() and cog is not None:
        learned_change(ctx, action, text.strip())
    elif action == 'undo' and text.strip():
        from . import cli
        try:
            self_change.undo(ctx.store, ctx.project, text.strip())
        except Exception as error:          # damaged files never end the session
            ctx.term.bad(cli.shown(error))
            return
        refresh_learned(ctx)
        ctx.term.good('Undone. Genome no longer uses %s in this project.' % text.strip())
    elif action == 'changes':
        learned_changes(ctx)
    elif action == 'recall' and text.strip() and cog is not None:
        res = cog.recollect(text.strip())
        if not res['claims'] and not res['abstractions']:
            ctx.term.say('No matching recollections.')
            return
        for c in res['claims']:
            ctx.term.say('  [%s] %s' % (c['kind'], c['value']))
        for a in res['abstractions']:
            ctx.term.say('  [abstraction] %s' % a['rule'])
    elif action in ('reload', 'refresh'):
        ctx.term.good('Reloaded %s (%d characters).' % (NOTES_FILE, len(ctx.load_notes())))
    elif action in ('', 'show', 'list'):
        text = ctx.load_notes()
        if not text.strip():
            ctx.term.say('This project has no %s yet. /memory add TEXT starts one.' % NOTES_FILE)
            return
        ctx.term.hint('  %s, %d characters%s' % (path, len(text), ', only the first %d are given to the model' % NOTES_LIMIT if len(text) > NOTES_LIMIT else ''))
        if action != 'list':
            ctx.term.say(text.rstrip()[:4000] + ('\n... (more in the file)' if len(text) > 4000 else ''))
    else:
        ctx.term.say('Usage: /memory | /memory add TEXT | /memory reload | /memory notate TEXT | /memory journal | /memory abstract | /memory dream | /memory recall QUERY | /memory lessons | /memory learning [on|off] | /memory propose ID | /memory apply ID | /memory undo KEY | /memory changes')


def inquiry(ctx, rest):
    """Manage autonomous idle inquiry: status, on, pause, resume, off, list, inspect, park, forget (`V2-R18`, `V2-A18`)."""
    cog = getattr(ctx.session, 'cognition', None)
    if cog is None:
        ctx.term.bad('Cognitive inquiry runtime is not attached to this session.')
        return
    coord = cog.coordinator
    coord.provider = ctx.session.provider
    action, _, arg = rest.strip().partition(' ')
    action = action.lower()
    arg = arg.strip()

    if action in ('', 'status'):
        st = coord.status()
        al = st.get('allowance')
        rows = [
            ('inquiry', '%s (%s, mode=%s)' % (st['display_state'], st['state'], st['mode'])),
            ('eligible', '%s (%s)' % ('yes' if st['eligible'] else 'no', st['reason'])),
            ('question', st['current_question'] or 'none'),
            ('checkpoint', st['last_checkpoint_at_utc'] or 'none'),
            ('threads', '%d open, %d parked, %d entries' % (st['open_threads'], st['parked_threads'], st['active_entries'])),
        ]
        if ctx.idle_scheduler is not None:
            rows.append(('scheduler', 'running' if ctx.idle_scheduler.running else 'stopped'))
        if st.get('capacity_wait'):
            rows.append(('wait', st['capacity_wait']))
        if al:
            rows.append(('allowance', '%s (%d/%d calls left, %d in / %d out tokens left)' % (
                al['allowance_period_id'], al['remaining_calls'], al['consumed_calls'] + al['reserved_calls'] + al['remaining_calls'],
                al['remaining_input_tokens'], al['remaining_output_tokens'])))
        else:
            rows.append(('allowance', 'none configured'))
        _rows(ctx, rows)
    elif action in ('on', 'enable'):
        period_id = arg or ctx.config.get('allowance_period_id') or ('allow-' + ctx.project.name.lower()[:20] + '-v2')
        roots = [ctx.session.tools.root] + list(ctx.session.tools.roots)
        domains = ctx.config.get('allowed_domains') or ('general', 'architecture', 'codebase')
        try:
            st = coord.activate(
                allowance_period_id=period_id,
                allowed_roots=roots,
                allowed_domains=domains,
                provider=ctx.session.provider,
            )
            if ctx.idle_scheduler is not None:
                ctx.idle_scheduler.start()
            al = st['allowance']
            ctx.term.good('Idle inquiry enabled (mode=%s, allowance=%s, %d calls remaining).' % (st['mode'], period_id, al['remaining_calls']))
        except Exception as exc:
            ctx.term.bad('Could not enable inquiry: %s' % exc)
    elif action == 'pause':
        st = coord.pause('paused_by_owner')
        if ctx.idle_scheduler is not None:
            ctx.idle_scheduler.stop()
        ctx.term.good('Inquiry paused (%s).' % st['display_state'])
    elif action == 'resume':
        try:
            st = coord.resume()
            if ctx.idle_scheduler is not None:
                ctx.idle_scheduler.start()
            ctx.term.good('Inquiry resumed (%s).' % st['display_state'])
        except Exception as exc:
            ctx.term.bad('Cannot resume inquiry: %s' % exc)
    elif action in ('off', 'stop', 'disable'):
        revoke = arg.lower() == 'revoke'
        st = coord.stop('stopped_by_owner', revoke_scope=revoke)
        if ctx.idle_scheduler is not None:
            ctx.idle_scheduler.stop()
        ctx.term.good('Inquiry stopped (%s).' % st['display_state'])
    elif action == 'list':
        threads = cog.inquiry_store.list_threads(include_terminal=(arg.lower() == 'all'))
        if not threads:
            ctx.term.say('No inquiry threads recorded.')
            return
        for t in threads:
            ctx.term.say('  %s  [%-9s] rev=%d  %s' % (t['thread_id'], t['status'], t['revision'], (t['question'] or '')[:80]))
    elif action == 'inspect':
        if not arg:
            ctx.term.say('Usage: /inquiry inspect THREAD_ID')
            return
        info = cog.inquiry_store.inspect_thread(arg)
        if not info:
            ctx.term.bad('No active inquiry thread %s.' % arg)
            return
        _rows(ctx, [
            ('thread', '%s (rev %d, %s)' % (info['thread_id'], info['revision'], info['status'])),
            ('question', info['question'] or ''),
            ('reason', info['selected_reason'] or ''),
            ('next step', info.get('next_step') or 'none'),
            ('uncertainty', info.get('uncertainty') or 'none'),
            ('checkpoint', info.get('last_checkpoint_at_utc') or 'none'),
            ('entries', str(len(info['entries']))),
        ])
        for e in info['entries']:
            ctx.term.say('    - [%s] (%s/%s) %s' % (e['entry_id'], e['kind'], e['claim_status'], e['text'][:120]))
    elif action == 'park':
        if not arg:
            ctx.term.say('Usage: /inquiry park THREAD_ID')
            return
        try:
            th = cog.inquiry_store.park_thread(arg, 'parked_by_owner')
            ctx.term.good('Parked thread %s (rev %d).' % (th['thread_id'], th['revision']))
        except Exception as exc:
            ctx.term.bad('Could not park %s: %s' % (arg, exc))
    elif action in ('forget', 'discard'):
        if not arg:
            ctx.term.say('Usage: /inquiry forget ID   (thread_id, entry_id, or source_id)')
            return
        before = learning.forgotten(cog.inquiry_store)
        removed = cog.forget_source(arg)
        ctx.term.good('Withdrew %s and %d dependent record(s).' % (arg, len(removed)))
        blocked = len(learning.forgotten(cog.inquiry_store) - before)
        if blocked:
            ctx.term.hint('  This blocks %d possible lesson%s: Genome will not find %s again in this project.' % (blocked, *(('', 'it') if blocked == 1 else ('s', 'them'))))
    else:
        ctx.term.say('Usage: /inquiry [status|on [ALLOWANCE_ID]|pause|resume|off|list|inspect ID|park ID|forget ID]')


def tools(ctx, rest):
    write_tools = {'write_file', 'edit_file'}
    mode = ctx.session.tools.mode
    for spec in ctx.session.specs:
        name = spec['name']
        asks_now = (
            (name in write_tools and mode == 'ask')
            or ((name in ('run_command', 'web_fetch') or name.startswith('mcp__')) and mode in ('ask', 'edits'))
        )
        ctx.term.say('  %s %s%s' % (ctx.term.style.paint('%-14s' % name, 'bold'), ctx.term.style.paint(spec['description'][:80], 'dim'),
                                    ctx.term.style.paint('  asks first', 'warn') if asks_now else ''))


def _custom_folders(ctx):
    folders = [ctx.project / '.genome' / 'commands', ctx.store.directory / 'commands']
    if ctx.library is not None and ctx.library.root:
        folders.append(ctx.library.root / 'commands')
    return folders


def custom(ctx):
    """{name: {'description', 'body', 'path'}}. Project > user > owner library > enabled plugins."""
    found = {}
    for folder in _custom_folders(ctx):
        for path in (p for p in library_module._children(folder) if p.suffix == '.md' and library_module._is(p, 'file')) if library_module._is(folder, 'dir') else ():
            try:
                fields, body = library_module.front_matter(path.read_text(encoding='utf-8', errors='replace'))
            except OSError:
                continue
            found.setdefault(path.stem.lower(), {'description': fields.get('description', ''), 'body': body, 'path': path})
    plugin_cmds = getattr(ctx.library, 'commands', None)
    if isinstance(plugin_cmds, dict):
        for name, entry in plugin_cmds.items():
            found.setdefault(name.lower(), entry)
    return found


def sync_extensions(ctx):
    """Reload ExtensionRegistry and refresh Session catalog, plugin MCP configs, and plugin hooks."""
    lib = ctx.library
    if lib is not None and hasattr(lib, 'reload'):
        lib.reload()
    if hasattr(ctx.session, 'refresh_catalog'):
        ctx.session.refresh_catalog()
    if ctx.mcp_registry is not None and lib is not None and hasattr(lib, 'plugin_mcp_configs'):
        ctx.mcp_registry.set_plugin_configs(lib.plugin_mcp_configs)
        ctx.session.sync_mcp_tools()
    if ctx.hooks is not None and lib is not None and hasattr(lib, 'plugin_hook_specs'):
        ctx.hooks.set_plugin_hooks(lib.plugin_hook_specs)
    if ctx.sidecar is not None and hasattr(ctx.sidecar, 'bump_revisions'):
        ctx.sidecar.bump_revisions(catalog=True)


def _split_scope_flag(arguments, default_scope='project'):
    scope = default_scope
    rest = []
    for tok in arguments:
        if tok == '--user':
            scope = 'user'
        elif tok == '--project':
            scope = 'project'
        else:
            rest.append(tok)
    return scope, rest


def _resolve_skill_entry(lib, name, include_disabled=False):
    if lib is None:
        return None
    if hasattr(lib, 'resolve_skill'):
        return lib.resolve_skill(name, include_disabled=include_disabled)
    return lib.skills.get(name)


def skill_invoke(ctx, rest):
    """Load one skill into history (`/skill NAME`) or run it inline with a task (`/skill NAME TASK`)."""
    name, _, prompt = rest.strip().partition(' ')
    prompt = prompt.strip()
    if not name:
        ctx.term.say('Usage: /skill NAME [TASK]')
        return
    text = ctx.library.skill_text(name) if ctx.library is not None else 'REFUSED: no library loaded'
    if text.startswith('REFUSED'):
        ctx.term.bad(text[9:])
        return
    if not prompt:
        ctx.session.history.append({'role': 'user', 'origin': 'library', 'text': 'Use this skill for what I ask next.\n\n[Skill: %s]\n%s' % (name, text)})
        ctx.term.good('Skill %s loaded into this conversation.' % name)
        return
    combined = 'Use this skill for the task below.\n\n[Skill: %s]\n%s\n\nTask: %s' % (name, text, prompt)
    ctx.run_turn(combined, owner_input=prompt, context_complete=False)


def invoke_skills_inline(ctx, line, *, reserved=()):
    """Resolve leading `/skill`, `/plugin:skill`, or `$skill` tokens (up to 5 chained) and execute or load them."""
    lib = ctx.library
    if not lib:
        return False
    tokens = line.strip().split()
    if not tokens:
        return False
    matched = []
    seen_keys = set()
    consumed = 0
    for idx, tok in enumerate(tokens[:5]):
        if not tok.startswith(('/', '$')) or len(tok) < 2:
            break
        if tok.startswith('/') and tok in reserved:
            break
        cand = tok[1:]
        entry = _resolve_skill_entry(lib, cand, include_disabled=False)
        if entry is None:
            break
        key = entry.get('qualified_name') or entry['name']
        if key not in seen_keys:
            seen_keys.add(key)
            matched.append((cand, entry))
        consumed = idx + 1
    if not matched:
        return False
    # Reconstruct trailing prompt preserving inner whitespace
    remaining = line.strip()
    for tok in tokens[:consumed]:
        remaining = remaining[len(tok):].lstrip()
    blocks = []
    for cand, _ in matched:
        body = lib.skill_text(cand)
        if body.startswith('REFUSED'):
            ctx.term.bad(body[9:])
            return True
        blocks.append('[Skill: %s]\n%s' % (cand, body))
    joined = '\n\n'.join(blocks)
    names = ', '.join(cand for cand, _ in matched)
    if not remaining:
        ctx.session.history.append({'role': 'user', 'origin': 'library', 'text': 'Use these skills for what I ask next.\n\n' + joined})
        ctx.term.good('Loaded skill%s: %s.' % ('' if len(matched) == 1 else 's', names))
        return True
    ctx.run_turn('Use the skill instructions below for this task.\n\n%s\n\nTask: %s' % (joined, remaining), owner_input=remaining, context_complete=False)
    return True


def skills_cmd(ctx, rest):
    """Manage 4-tier skills: list, inspect, enable, disable, reload, install, link, uninstall."""
    lib = ctx.library
    parts = rest.strip().split()
    action = parts[0].lower() if parts else 'list'
    args = parts[1:] if parts else []

    if action in ('list', '--all', '--disabled', '--plugin') or not parts:
        flags = parts if action.startswith('--') else args
        show_all = '--all' in flags
        only_disabled = '--disabled' in flags
        plugin_filter = None
        if '--plugin' in flags:
            pidx = flags.index('--plugin')
            if pidx + 1 < len(flags):
                plugin_filter = flags[pidx + 1]
        pool = getattr(lib, 'all_skills', lib.skills) if (lib is not None and (show_all or only_disabled)) else (lib.skills if lib is not None else {})
        items = list(pool.values())
        if only_disabled:
            items = [i for i in items if not i.get('enabled', True)]
        if plugin_filter:
            items = [i for i in items if i.get('plugin') == plugin_filter]
        if not items:
            ctx.term.say('No skills found%s.' % (' in %s' % lib.root if (lib is not None and lib.root) else ' (no library folder)'))
            return
        for item in sorted(items, key=lambda e: e['name']):
            meta_bits = []
            if item.get('tier'):
                meta_bits.append(item['tier'])
            if item.get('approx_tokens'):
                meta_bits.append('~%dtok' % item['approx_tokens'])
            if not item.get('enabled', True):
                meta_bits.append('disabled')
            suffix = (' [%s]' % ', '.join(meta_bits)) if meta_bits else ''
            desc = ' '.join((item.get('description') or '').split())[:90]
            ctx.term.say('  %s  %s%s' % (ctx.term.style.paint('%-34s' % item['name'], 'bold'), ctx.term.style.paint(desc, 'dim'), ctx.term.style.paint(suffix, 'dim') if suffix else ''))
        return

    if action == 'inspect':
        if not args:
            ctx.term.say('Usage: /skills inspect NAME')
            return
        entry = _resolve_skill_entry(lib, args[0], include_disabled=True)
        if not entry:
            ctx.term.bad('No skill named %s.' % args[0])
            return
        files = lib.skill_files(entry) if hasattr(lib, 'skill_files') else []
        rows = [
            ('name', entry['name']),
            ('qualified', entry.get('qualified_name', entry['name'])),
            ('tier', entry.get('tier', 'library')),
            ('status', 'enabled' if entry.get('enabled', True) else 'disabled'),
            ('plugin', entry.get('plugin') or 'none'),
            ('tokens', '~%d' % entry.get('approx_tokens', 0)),
            ('path', str(entry.get('path') or 'builtin')),
            ('files', ', '.join(files) if files else 'SKILL.md only'),
            ('description', ' '.join((entry.get('description') or 'none').split())[:200]),
        ]
        if entry.get('warnings'):
            rows.append(('warnings', '; '.join(entry['warnings'])))
        _rows(ctx, rows)
        return

    if action == 'reload':
        sync_extensions(ctx)
        count = len(lib.skills) if lib else 0
        ctx.term.good('Reloaded extensions (%d active skill%s).' % (count, '' if count == 1 else 's'))
        return

    if not isinstance(lib, extensions_module.ExtensionRegistry):
        ctx.term.bad('This session uses a read-only static library; /skills %s requires ExtensionRegistry.' % action)
        return

    if action in ('enable', 'disable'):
        scope, rem = _split_scope_flag(args, default_scope='project')
        if not rem:
            ctx.term.say('Usage: /skills %s NAME [--project|--user]' % action)
            return
        try:
            lib.set_skill_enabled(rem[0], action == 'enable', scope=scope)
            sync_extensions(ctx)
            ctx.term.good('%s skill %s (%s scope).' % ('Enabled' if action == 'enable' else 'Disabled', rem[0], scope))
        except extensions_module.ExtensionError as exc:
            ctx.term.bad(str(exc))
    elif action == 'install':
        scope, rem = _split_scope_flag(args, default_scope='user')
        if not rem:
            ctx.term.say('Usage: /skills install PATH_OR_GIT_URL [--user|--project]')
            return
        try:
            entry = lib.install_skill(' '.join(rem), scope=scope)
            sync_extensions(ctx)
            ctx.term.good('Installed skill %s (%s scope).' % (entry['name'], scope))
        except extensions_module.ExtensionError as exc:
            ctx.term.bad(str(exc))
    elif action == 'link':
        scope, rem = _split_scope_flag(args, default_scope='project')
        if not rem:
            ctx.term.say('Usage: /skills link LOCAL_DIR [--project|--user]')
            return
        try:
            entry = lib.link_skill(' '.join(rem), scope=scope)
            sync_extensions(ctx)
            ctx.term.good('Linked skill %s (%s scope).' % (entry['name'], scope))
        except extensions_module.ExtensionError as exc:
            ctx.term.bad(str(exc))
    elif action == 'uninstall':
        scope, rem = _split_scope_flag(args, default_scope=None)
        if not rem:
            ctx.term.say('Usage: /skills uninstall NAME [--user|--project]')
            return
        try:
            lib.uninstall_skill(rem[0], scope=scope)
            sync_extensions(ctx)
            ctx.term.good('Uninstalled skill %s.' % rem[0])
        except extensions_module.ExtensionError as exc:
            ctx.term.bad(str(exc))
    else:
        ctx.term.say('Usage: /skills [list [--all|--disabled|--plugin NAME]|inspect NAME|enable NAME|disable NAME|reload|install SRC|link PATH|uninstall NAME]')


def plugins_cmd(ctx, rest):
    """Manage plugins: list, inspect, install, uninstall, enable, disable, update, reload, marketplace."""
    lib = ctx.library
    parts = rest.strip().split()
    action = parts[0].lower() if parts else 'list'
    args = parts[1:] if parts else []

    if action == 'list' or not parts:
        plugins = lib.plugins if lib is not None else []
        if not plugins:
            ctx.term.say('No plugins are listed in your library.')
            return
        has_legacy = False
        for plugin in plugins:
            if not plugin.get('managed'):
                has_legacy = True
                (ctx.term.good if plugin['present'] else ctx.term.bad)(
                    '%s  %s' % (plugin['name'], 'skills and agents loaded' if plugin['present']
                                else 'listed, but its folder %s is missing' % plugin['path'])
                )
            else:
                state = 'enabled' if plugin.get('enabled') else 'disabled'
                counts = '%ds/%da/%dc/%dmcp/%dh' % (
                    len(plugin.get('skills', ())), len(plugin.get('agents', ())), len(plugin.get('commands', ())),
                    len(plugin.get('mcp_servers', ())), len(plugin.get('hooks', ())),
                )
                msg = '%s v%s [%s, %s] (%s)' % (plugin['name'], plugin.get('version', '0.0.0'), plugin.get('scope', 'user'), state, counts)
                (ctx.term.good if plugin.get('present') and plugin.get('enabled') else ctx.term.bad)(msg)
        if has_legacy:
            ctx.term.hint('Genome loads the skills and agents inside a plugin. It does not run plugin code or hooks.')
        else:
            ctx.term.hint('Bundled plugin MCP servers stay disconnected (/mcp connect) and hooks stay disabled (/hooks enable) until opted in.')
        return

    if action == 'inspect':
        if not args:
            ctx.term.say('Usage: /plugins inspect NAME')
            return
        found = next((p for p in (lib.plugins if lib is not None else []) if p['name'] == args[0]), None)
        if not found:
            ctx.term.bad('No plugin named %s.' % args[0])
            return
        _rows(ctx, [
            ('name', '%s v%s' % (found['name'], found.get('version', '0.0.0'))),
            ('scope', '%s (%s)' % (found.get('scope', 'library'), 'enabled' if found.get('enabled', found.get('present')) else 'disabled')),
            ('path', str(found.get('path') or '')),
            ('source', str(found.get('source') or 'library')),
            ('skills', ', '.join(found.get('skills', ())) or 'none'),
            ('agents', ', '.join(found.get('agents', ())) or 'none'),
            ('commands', ', '.join(found.get('commands', ())) or 'none'),
            ('mcp', ', '.join(found.get('mcp_servers', ())) or 'none'),
            ('hooks', ', '.join(found.get('hooks', ())) or 'none'),
        ])
        return

    if action == 'reload':
        sync_extensions(ctx)
        ctx.term.good('Reloaded plugins (%d listed).' % (len(lib.plugins) if lib is not None else 0))
        return

    if not isinstance(lib, extensions_module.ExtensionRegistry):
        ctx.term.bad('This session uses a read-only static library; /plugins %s requires ExtensionRegistry.' % action)
        return

    if action == 'install':
        auto_yes = '--yes' in args or '-y' in args
        cleaned = [a for a in args if a not in ('--yes', '-y')]
        scope, rem = _split_scope_flag(cleaned, default_scope='user')
        if not rem:
            ctx.term.say('Usage: /plugins install PATH_OR_GIT_URL [--user|--project] [--yes]')
            return
        src = ' '.join(rem)

        def _confirm(preview):
            ctx.term.say(extensions_module.format_manifest_preview(preview, src, preview['destination']))
            if auto_yes:
                return True
            ans = ctx.term.prompt('Install this plugin? [y/N]: ').strip().lower()
            return ans in ('y', 'yes')

        try:
            installed = lib.install_plugin(src, scope=scope, confirm_fn=_confirm)
        except extensions_module.ExtensionError as exc:
            ctx.term.bad(str(exc))
            return
        if installed is None:
            ctx.term.hint('Plugin install cancelled.')
            return
        sync_extensions(ctx)
        ctx.term.good('Installed plugin %s (v%s, %s scope).' % (installed['name'], installed.get('version', '0.0.0'), scope))
    elif action == 'uninstall':
        scope, rem = _split_scope_flag(args, default_scope=None)
        if not rem:
            ctx.term.say('Usage: /plugins uninstall NAME [--user|--project]')
            return
        try:
            lib.uninstall_plugin(rem[0], scope=scope)
            sync_extensions(ctx)
            ctx.term.good('Uninstalled plugin %s.' % rem[0])
        except extensions_module.ExtensionError as exc:
            ctx.term.bad(str(exc))
    elif action in ('enable', 'disable'):
        if not args:
            ctx.term.say('Usage: /plugins %s NAME' % action)
            return
        try:
            lib.set_plugin_enabled(args[0], action == 'enable')
            sync_extensions(ctx)
            ctx.term.good('%s plugin %s.' % ('Enabled' if action == 'enable' else 'Disabled', args[0]))
        except extensions_module.ExtensionError as exc:
            ctx.term.bad(str(exc))
    elif action == 'update':
        auto_yes = '--yes' in args or '-y' in args
        rem = [a for a in args if a not in ('--yes', '-y')]
        target = None if (not rem or rem[0] == '--all') else rem[0]

        def _exec_signature(mcp_map, hook_list):
            mcp_sig = sorted((k, tuple(v.command), tuple(v.env), v.cwd, v.timeout) for k, v in (mcp_map or {}).items())
            hook_sig = sorted((h.id, h.event, tuple(h.command), h.matcher, h.timeout) for h in (hook_list or ()))
            return (mcp_sig, hook_sig)

        def _confirm_update(preview):
            pname = preview['name']
            prev_mcp = {k: v for k, v in getattr(lib, 'plugin_mcp_configs', {}).items() if k.startswith(pname + ':')}
            prev_hooks = [h for h in getattr(lib, 'plugin_hook_specs', ()) if h.id.startswith(pname + ':')]
            prev_sig = _exec_signature(prev_mcp, prev_hooks)
            next_sig = _exec_signature(preview.get('mcp_configs'), preview.get('hook_specs'))
            if prev_sig != next_sig and not auto_yes:
                ctx.term.say(extensions_module.format_manifest_preview(preview, preview.get('source', ''), preview['destination']))
                ans = ctx.term.prompt('Executable declarations changed. Apply update? [y/N]: ').strip().lower()
                return ans in ('y', 'yes')
            return True

        try:
            res = lib.update_plugin(target, confirm_fn=_confirm_update)
            sync_extensions(ctx)
            if isinstance(res, list):
                ctx.term.good('Updated %d managed plugin%s.' % (len(res), '' if len(res) == 1 else 's'))
            elif res:
                ctx.term.good('Updated plugin %s (v%s).' % (res['name'], res.get('version', '0.0.0')))
            else:
                ctx.term.hint('Plugin update cancelled.')
        except extensions_module.ExtensionError as exc:
            ctx.term.bad(str(exc))
    elif action == 'marketplace':
        sub = args[0].lower() if args else 'list'
        margs = args[1:] if args else []
        if sub == 'list':
            mps = lib.marketplace_list()
            if not mps:
                ctx.term.say('No marketplaces configured. Use /plugins marketplace add NAME SOURCE.')
                return
            for mname, meta in sorted(mps.items()):
                ctx.term.say('  %s  %s (%s)' % (ctx.term.style.paint('%-18s' % mname, 'bold'), meta.get('source', ''), meta.get('type', 'local')))
        elif sub == 'add' and len(margs) >= 2:
            try:
                lib.marketplace_add(margs[0], ' '.join(margs[1:]))
                ctx.term.good('Added marketplace %s.' % margs[0])
            except extensions_module.ExtensionError as exc:
                ctx.term.bad(str(exc))
        elif sub == 'remove' and margs:
            ok = lib.marketplace_remove(margs[0])
            (ctx.term.good if ok else ctx.term.bad)('Removed marketplace %s.' % margs[0] if ok else 'Unknown marketplace %s.' % margs[0])
        elif sub == 'browse':
            try:
                entries = lib.marketplace_browse(margs[0] if margs else None)
            except extensions_module.ExtensionError as exc:
                ctx.term.bad(str(exc))
                return
            if not entries:
                ctx.term.say('No plugins found in configured marketplaces.')
                return
            for e in entries:
                ctx.term.say('  %s [%s]  %s' % (ctx.term.style.paint('%-22s' % e['name'], 'bold'), e['marketplace'], ctx.term.style.paint(e['description'][:70], 'dim')))
        else:
            ctx.term.say('Usage: /plugins marketplace [list|add NAME SOURCE|remove NAME|browse [NAME]]')
    else:
        ctx.term.say('Usage: /plugins [list|inspect NAME|install SRC|uninstall NAME|enable NAME|disable NAME|update [NAME|--all]|reload|marketplace ...]')


def commands(ctx, rest):
    parts = rest.strip().split()
    action = parts[0].lower() if parts else 'list'
    arg = parts[1].lower() if len(parts) > 1 else ''
    found = custom(ctx)
    if action == 'inspect':
        if not arg or arg not in found:
            ctx.term.bad('No custom command named %s.' % (arg or '(missing)'))
            return
        entry = found[arg]
        _rows(ctx, [
            ('command', '/' + arg),
            ('description', entry.get('description') or 'none'),
            ('path', str(entry.get('path') or '')),
            ('plugin', entry.get('plugin') or 'none'),
        ])
        ctx.term.say(entry['body'].strip()[:2000])
        return
    if action == 'reload':
        sync_extensions(ctx)
        found = custom(ctx)
        ctx.term.good('Reloaded custom commands (%d found).' % len(found))
        return
    if not found:
        ctx.term.say('No custom commands yet. Put NAME.md in one of these folders and /NAME runs its text as a prompt ($ARGUMENTS or $1..$9):')
    for name, entry in sorted(found.items()):
        ctx.term.say('  %s %s' % (ctx.term.style.paint('/%-20s' % name, 'bold'), ctx.term.style.paint(entry['description'] or ' '.join(entry['body'].split())[:70], 'dim')))
    for folder in _custom_folders(ctx):
        ctx.term.hint('  ' + str(folder))


def _split_shell_words(text: str) -> list[str]:
    if not text:
        return []
    try:
        tokens = shlex.split(text, posix=(sys.platform != 'win32'))
    except ValueError:
        tokens = text.split()
    if sys.platform == 'win32':
        tokens = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in '"\'' else t for t in tokens]
    return tokens


_CMD_PLACEHOLDER_RE = re.compile(r'\$ARGUMENTS|\$([1-9])(?!\d)')


def _substitute_command_args(body: str, rest: str) -> str:
    positional = _split_shell_words(rest)
    found = [False]

    def _replace(match):
        found[0] = True
        idx_str = match.group(1)
        if idx_str is None:
            return rest
        idx = int(idx_str) - 1
        return positional[idx] if idx < len(positional) else ''

    rendered = _CMD_PLACEHOLDER_RE.sub(_replace, body)
    if not found[0] and rest:
        rendered = rendered + '\n\n' + rest
    return rendered


def run_custom(ctx, name, rest):
    entry = custom(ctx).get(name.lower())
    if not entry:
        return False
    body = entry['body'].strip()
    ctx.run_turn(_substitute_command_args(body, rest), owner_input=rest, context_complete=False)
    return True


def about(ctx, rest):
    _rows(ctx, [('genome', '%s (%s)' % (VERSION, REVISION)), ('python', platform.python_version()), ('system', '%s %s' % (platform.system(), platform.release())),
                ('terminal', 'styled' if ctx.term.fancy else 'plain text')])


def debug(ctx, rest):
    timing = ctx.session.timing
    t = ctx.session.tools
    containment = (
        'PathConfiner + ContainedProcessRunner (gen=%d; containment/cleanup, not a kernel sandbox)' % getattr(t, 'session_generation', 1)
        if getattr(t, '_confiner', None) is not None else 'basic'
    )
    _rows(ctx, [('sign-in file', str(ctx.store.path)), ('project data', str(ctx.project / '.genome')), ('sessions', '%d saved' % len(ctx.shelf.all())),
                ('library', str(ctx.library.root) if ctx.library is not None and ctx.library.root else 'none'),
                ('containment', containment),
                ('web_fetch', 'enabled (session)' if getattr(ctx.session, 'web_tool_enabled', False) else 'off'),
                ('timing', '%d write error%s this session' % (timing.errors, '' if timing.errors == 1 else 's') if timing else 'off'),
                ('executable', sys.executable), ('last error', ctx.last_error or 'none')])


def mcp_cmd(ctx, rest):
    """Manage configured MCP stdio servers and discovered tools."""
    reg = ctx.mcp_registry
    if reg is None:
        ctx.term.bad('MCP registry is not attached to this session.')
        return
    action, _, arg = rest.strip().partition(' ')
    action, arg = action.lower(), arg.strip()
    if action in ('', 'status'):
        ctx.term.say(reg.format_status())
    elif action == 'reload':
        reg.reload()
        ctx.session.sync_mcp_tools()
        ctx.term.good('Reloaded MCP config (%d server(s)).' % len(reg.server_names()))
    elif action == 'connect':
        if arg:
            cfg = reg.configs.get(arg)
            from . import cli
            if cfg is not None and cfg.is_project and cfg.enabled and cli.typed_by_owner(ctx.term):          # approves this definition as it stands
                if not cli.plain_mcp(cfg):
                    ctx.term.bad(cli.hidden_mcp_note(cfg))
                    return
                cli.approve_mcp(ctx.store, ctx.project, cfg)
                ctx.term.hint('Approved for this project: %s' % cli.mcp_command(cfg))
            try:
                discovered = reg.connect(arg)
                ctx.session.sync_mcp_tools()
                ctx.term.good('Connected MCP server %s (%d tool(s)).' % (arg, len(discovered)))
            except Exception as exc:
                ctx.term.bad('Could not connect MCP server %s: %s' % (arg, exc))
        else:
            outcomes = reg.connect_all()
            ctx.session.sync_mcp_tools()
            if not outcomes:
                ctx.term.say('No enabled MCP servers configured in .genome/mcp.json.')
                return
            for name, status_msg in sorted(outcomes.items()):
                (ctx.term.good if status_msg.startswith('connected') else ctx.term.bad)('%s: %s' % (name, status_msg))
    elif action == 'disconnect':
        if not arg:
            reg.close_all()
            ctx.session.sync_mcp_tools()
            ctx.term.good('Disconnected all MCP servers.')
        else:
            reg.disconnect(arg)
            ctx.session.sync_mcp_tools()
            ctx.term.good('Disconnected MCP server %s.' % arg)
    elif action == 'tools':
        specs = reg.tool_specs()
        if not specs:
            ctx.term.say('No MCP tools currently connected. Use /mcp connect.')
            return
        for sp in specs:
            ctx.term.say('  %s  %s' % (ctx.term.style.paint('%-28s' % sp['name'], 'bold'), ctx.term.style.paint((sp.get('description') or '')[:80], 'dim')))
    else:
        ctx.term.say('Usage: /mcp [status|reload|connect [NAME]|disconnect [NAME]|tools]')


def hooks_cmd(ctx, rest):
    """Inspect and control project lifecycle hooks (.genome/hooks.json)."""
    reg = ctx.hooks
    if reg is None:
        ctx.term.bad('Hook registry is not attached to this session.')
        return
    action, _, arg = rest.strip().partition(' ')
    action, arg = action.lower(), arg.strip()
    if action in ('', 'status', 'list'):
        ctx.term.say(reg.format_status())
    elif action == 'reload':
        ok = reg.load()
        (ctx.term.good if ok else ctx.term.bad)('Reloaded hooks (%d active).' % len(reg.list_hooks()) if ok else 'Hook config errors: ' + '; '.join(reg.config_errors))
    elif action == 'pause':
        reg.pause()
        ctx.term.good('Lifecycle hooks paused.')
    elif action == 'resume':
        reg.resume()
        ctx.term.good('Lifecycle hooks resumed.')
    elif action == 'enable' and arg:
        ok = reg.enable(arg)
        (ctx.term.good if ok else ctx.term.bad)('Enabled hook %s.' % arg if ok else 'Unknown hook %s.' % arg)
    elif action == 'disable' and arg:
        ok = reg.disable(arg)
        (ctx.term.good if ok else ctx.term.bad)('Disabled hook %s.' % arg if ok else 'Unknown hook %s.' % arg)
    else:
        ctx.term.say('Usage: /hooks [status|reload|pause|resume|enable ID|disable ID]')


def schedule_cmd(ctx, rest):
    """Manage in-session one-shot and recurring cron tasks."""
    sched = ctx.task_scheduler
    if sched is None:
        ctx.term.bad('Task scheduler is not attached to this session.')
        return
    action, _, arg = rest.strip().partition(' ')
    action, arg = action.lower(), arg.strip()
    if action in ('', 'list', 'status'):
        ctx.term.say(sched.format_status())
    elif action == 'once':
        delay_s, _, prompt = arg.partition(' ')
        try:
            delay = float(delay_s)
        except ValueError:
            ctx.term.say('Usage: /schedule once SECONDS PROMPT')
            return
        if not prompt.strip():
            ctx.term.say('Usage: /schedule once SECONDS PROMPT')
            return
        try:
            task = sched.add_once(prompt.strip(), delay)
            ctx.term.good('Scheduled one-shot task %s in %.1fs.' % (task.id, delay))
        except Exception as exc:
            ctx.term.bad('Could not schedule task: %s' % exc)
    elif action == 'cron':
        parts = arg.split(None, 5)
        if len(parts) < 6:
            ctx.term.say('Usage: /schedule cron MIN HOUR DOM MON DOW PROMPT')
            return
        expr, prompt = ' '.join(parts[:5]), parts[5].strip()
        try:
            task = sched.add_cron(prompt, expr)
            ctx.term.good('Scheduled cron task %s (%s).' % (task.id, expr))
        except Exception as exc:
            ctx.term.bad('Could not schedule cron task: %s' % exc)
    elif action == 'pause' and arg:
        ok = sched.pause(arg)
        (ctx.term.good if ok else ctx.term.bad)('Paused task %s.' % arg if ok else 'Unknown task %s.' % arg)
    elif action == 'resume' and arg:
        ok = sched.resume(arg)
        (ctx.term.good if ok else ctx.term.bad)('Resumed task %s.' % arg if ok else 'Unknown task %s.' % arg)
    elif action in ('cancel', 'delete', 'remove') and arg:
        ok = sched.cancel(arg)
        (ctx.term.good if ok else ctx.term.bad)('Cancelled task %s.' % arg if ok else 'Unknown task %s.' % arg)
    elif action == 'run':
        sched.tick()
        fired = sched.drain_ready()
        if not fired:
            ctx.term.say('No scheduled tasks are due right now.')
            return
        for item in fired:
            ctx.term.hint('  running scheduled task %s: %s' % (item.task_id, item.prompt[:80]))
            ctx.run_turn(item.prompt, owner_input=False, context_complete=False)
    else:
        ctx.term.say('Usage: /schedule [list|once SECONDS PROMPT|cron MIN HOUR DOM MON DOW PROMPT|pause ID|resume ID|cancel ID|run]')


def jev_cmd(ctx, rest):
    """Inspect or configure the optional JEV bounded-decision sidecar (default off)."""
    sidecar = ctx.sidecar
    if sidecar is None:
        ctx.term.bad('JEV sidecar is not attached to this session.')
        return
    from .jev_sidecar import SIDE_MODES, read_dotenv_key
    transport = getattr(sidecar, 'transport', None)
    action, _, arg = rest.strip().partition(' ')
    action, arg = action.lower(), arg.strip()
    if action in ('', 'status'):
        snap = sidecar.budget.snapshot()
        has_key = bool((ctx.store.load().get('typesafe') or {}).get('api_key'))
        live_enabled = bool(getattr(transport, 'allow_live', False))
        _rows(ctx, [
            ('mode', '%s%s' % (sidecar.mode, ' (killed)' if sidecar.killed else '')),
            ('live', 'enabled' if live_enabled else 'blocked (use /jev live on)'),
            ('model', sidecar.model),
            ('key', 'saved in store (typesafe)' if has_key else 'not configured'),
            ('records', str(len(sidecar.records()))),
            ('budget', '%d tokens used / %d reserved' % (snap['used_tokens'], snap['reserved_tokens'])),
            ('diagnostic', sidecar.diagnostic or 'ok'),
        ])
    elif action == 'mode':
        mode = arg.lower()
        if mode not in SIDE_MODES:
            ctx.term.bad('Unknown JEV mode %r. Choose: %s' % (arg, ', '.join(sorted(SIDE_MODES))))
            return
        try:
            sidecar.set_mode(mode)
            ctx.term.good('JEV sidecar mode set to %s.' % sidecar.mode)
        except Exception as exc:
            ctx.term.bad('Could not change JEV mode: %s' % exc)
    elif action == 'live':
        val = arg.lower()
        if val not in ('on', 'off'):
            ctx.term.say('Usage: /jev live on|off')
            return
        if transport is None or not hasattr(transport, 'set_allow_live'):
            ctx.term.bad('Current JEV transport does not support toggling live dispatch.')
            return
        if val == 'on':
            if sidecar.killed:
                ctx.term.bad('Sidecar was disabled by kill switch; start a new session to re-enable.')
                return
            has_key = bool((ctx.store.load().get('typesafe') or {}).get('api_key'))
            if not has_key:
                ctx.term.bad('No TypeSafe API key saved. Run /jev key or /jev key import first.')
                return
            transport.set_allow_live(True)
            ctx.term.good('Live TypeSafe dispatch enabled for this session (mode=%s).' % sidecar.mode)
        else:
            transport.set_allow_live(False)
            sidecar.invalidate('live_disabled')
            ctx.term.good('Live TypeSafe dispatch disabled.')
    elif action == 'key':
        sub, _, rest_arg = arg.partition(' ')
        if sub.lower() == 'clear':
            saved = ctx.store.load()
            saved.pop('typesafe', None)
            ctx.store.save(saved)
            if transport is not None and hasattr(transport, 'set_allow_live'):
                transport.set_allow_live(False)
            ctx.term.good('Removed saved TypeSafe API key.')
            return
        if sub.lower() == 'import':
            source_path = (ctx.project / (rest_arg.strip() or '.env.local')).resolve()
            imported = read_dotenv_key(source_path, 'TYPESAFE_API_KEY')
            if not imported:
                ctx.term.bad('No TYPESAFE_API_KEY found in %s.' % source_path.name)
                return
            ctx.store.update(typesafe={'api_key': imported})
            ctx.term.good('Imported TYPESAFE_API_KEY from %s into protected Genome store.' % source_path.name)
            return
        key = arg or ctx.term.secret('TypeSafe API key (hidden): ').strip()
        if not key:
            ctx.term.bad('No API key entered.')
            return
        ctx.store.update(typesafe={'api_key': key})
        ctx.term.good('Saved dedicated TypeSafe API key.')
    elif action == 'kill':
        sidecar.kill_switch('owner_kill_switch')
        ctx.term.good('JEV sidecar kill switch engaged (mode=off, live=off).')
    else:
        ctx.term.say('Usage: /jev [status|mode off|shadow|advisory|bounded|live on|off|key [import [FILE]|clear]|kill]')


def verify_cmd(ctx, rest):
    """Run substantive host-owned verifiers and built-in domain packs."""
    from .verifiers import default_pack_registry
    registry = default_pack_registry()
    action, _, arg = rest.strip().partition(' ')
    action, arg = action.lower(), arg.strip()
    if action in ('', 'packs', 'list'):
        for pack in registry.list_packs():
            ctx.term.say('  %s  %s  (%s)' % (
                ctx.term.style.paint('%-22s' % pack.pack_id, 'bold'),
                pack.version,
                ctx.term.style.paint(pack.description, 'dim'),
            ))
        ctx.term.hint('  Run: /verify pack PACK_ID [path1 path2 ...]')
    elif action == 'pack':
        parts = arg.split()
        if not parts:
            ctx.term.say('Usage: /verify pack PACK_ID [path1 path2 ...]')
            return
        pack_id, targets = parts[0], parts[1:]
        verifier_kwargs = {}
        if pack_id == 'python-module-pack':
            if not targets:
                targets = sorted(
                    p.relative_to(ctx.project).as_posix()
                    for p in ctx.project.rglob('*.py')
                    if '.git' not in p.parts and '.genome' not in p.parts and '__pycache__' not in p.parts
                )[:50]
            verifier_kwargs['target_files'] = tuple(targets)
        elif pack_id == 'docs-integrity-pack':
            if not targets:
                targets = sorted(
                    p.relative_to(ctx.project).as_posix()
                    for p in ctx.project.rglob('*.md')
                    if '.git' not in p.parts and '.genome' not in p.parts
                )[:50]
            verifier_kwargs['markdown_files'] = tuple(targets)
        try:
            receipt = registry.verify_with_pack(
                pack_id,
                ctx.project,
                host_allowed_tools=tuple(s['name'] for s in ctx.session.specs),
                host_allowed_roots=(ctx.project,) + tuple(ctx.session.tools.roots),
                **verifier_kwargs,
            )
        except Exception as exc:
            ctx.term.bad('Verification failed to run: %s' % exc)
            return
        (ctx.term.good if receipt.passed else ctx.term.bad)(
            'Pack %s %s (%d checked, %d failed, digest=%s)' % (
                pack_id, 'PASSED' if receipt.passed else 'FAILED',
                len(receipt.checked_items), len(receipt.failed_items), receipt.receipt_digest[:12],
            )
        )
        for item in receipt.failed_items[:10]:
            ctx.term.bad('  - ' + item)
        ctx.term.hint('  Unverified: ' + ', '.join(receipt.unverified_claims))
        ctx.session.history.append({'role': 'user', 'origin': 'harness', 'text': 'I ran /verify pack %s: %s (%d checked, %d failed).%s\nNot verified by this pack: %s' % (
            pack_id, 'PASSED' if receipt.passed else 'FAILED', len(receipt.checked_items), len(receipt.failed_items),
            ''.join('\n- ' + item for item in receipt.failed_items[:20]), ', '.join(receipt.unverified_claims) or 'nothing listed')})
    else:
        ctx.term.say('Usage: /verify [packs|pack PACK_ID [path ...]]')


# ---- /test board
def model_started(term):
    """True, with a note, for a Genome that a command in a session started: the model could have typed what it reads.
    Used for live runs, where piped input is fine; applying a lesson needs a real keyboard as well."""
    if os.environ.get(RUN_MARKER):
        term.bad('Type this yourself in a Genome terminal. Nothing was done.')
        return True
    return False


def owner_yes(term, question):
    """The owner's yes or no at the prompt; only 'y' or 'yes' goes ahead."""
    try:
        answer = term.prompt(question)
    except (EOFError, KeyboardInterrupt):
        term.say()
        answer = ''
    if answer.strip().lower() in ('y', 'yes'):
        return True
    term.hint('Nothing was done.')
    return False


BOARD_USAGE = ('Usage: /test board fixture                  practice run with canned answers, offline\n'
               '       /test board live [CALLS [TOKENS]]    score the signed-in model; you may change the limits\n'
               '       /test board lesson ID fixture        practice test of one lesson from /memory lessons, offline\n'
               '       /test board lesson ID live [CALLS [TOKENS]]   test that lesson with the signed-in model; uses one decision')


def _review(cog, row, report, path):
    """The decision as a review row on the lesson: a record for the owner, never evidence. Best effort."""
    decision, fixture = report['decision'], report['contract']['origin'] == 'fixture'
    try:
        cog.inquiry_store.record_review_assessment(
            artifact_id=row['entry_id'], artifact_version=1, artifact_digest=row['payload_digest'], target_ref=report['pair_id'], scope_id=learning.SCOPE,
            reviewer_id='scoreboard', reviewer_model=report['contract']['model'], reviewer_config=report['decision_key'], correlation_group='scoreboard',
            input_snapshot_digest=scoreboard._hash(path.read_bytes()), method='lesson_pair', verdict=decision['decision'],
            findings=['%d better, %d worse' % (decision['better'], decision['worse'])],
            limitations='practice run, not evidence' if fixture else 'one live pair, kept as a record; proof is read from the kept result')
    except Exception:
        pass


def lesson_pair(term, store, words, connect, cog, learned=''):
    """/test board lesson ID fixture|live: the held-out tasks with and without one lesson. The row only says which lesson.
    connect() is only called for a live test, never from a command the model runs."""
    from . import cli
    mode, numbers = (words[1] if len(words) > 1 else ''), words[2:]
    if len(words) < 2 or mode not in ('fixture', 'live') or len(numbers) > (2 if mode == 'live' else 0) or not all(re.fullmatch('[0-9]{1,9}', n) for n in numbers):
        term.say(BOARD_USAGE)
        return 2
    if cog is None:
        term.bad('Lessons are kept per project. Start Genome in that project, then type /test board lesson ID.')
        return 1
    if mode == 'live' and model_started(term):
        return 1
    try:
        row, reason = learning.trial(cog.inquiry_store, cog.scope, words[0], cog.inquiry_store._utc(), cog.file_resolver)
    except Exception as error:
        term.bad('Could not read the lessons: %s' % cli.shown(error))
        return 1
    if row is None:
        term.bad(reason)
        return 1
    try:
        text, tasks = scoreboard.lesson_text(row), scoreboard.load_tasks()
        limits = scoreboard.limits(*([int(n) for n in numbers] + [scoreboard.PAIR_CALLS, scoreboard.PAIR_TOKENS][len(numbers):]))
        if mode == 'fixture':
            provider = scoreboard.Canned(tasks)
        else:
            provider = connect()
            found = scoreboard.decided(text, store, provider)
            if found is not None:          # one decision per text: a lesson found again keeps it, without a new run
                _review(cog, row, found, store.directory / 'scoreboard' / (found['pair_id'] + '.json'))
                term.say('This lesson already has a decision for this model, effort and these tasks (%s). It is not tested again.'
                         % tested(store, provider, row))
                return 0
            held = sum(task['split'] == 'held_out' for task in tasks)
            price = estimate_cost(provider.model, 0, limits[1])
            term.say('Lesson test: %d held-out tasks, each with and without this lesson, with %s, %s.' % (held, provider.label, provider.model))
            term.say('Lesson: %s' % cli.shown(text))
            term.say('At most {:,} model calls and {:,} tokens. A full test could need up to {:,} calls; if a limit is reached first, it ends incomplete, '
                     'with no decision. The reply in progress can go past the token limit.'.format(*limits, 2 * held * scoreboard.MAX_STEPS * scoreboard.MAX_CHECK_ROUNDS))
            term.say('Price: about $%.2f at list price if every token of the limit were a reply token.' % price['total_usd'] if price['known'] else 'Price unknown.')
            term.say('A lesson is kept if it fixes tasks or gets them right with fewer tokens.')
            term.say('Starting it uses one of the decisions this task set allows, even if it ends early.')
            term.say('Code the model writes will run on this computer under a guard. The guard is not a sandbox.')
        standing = self_change.note([one for one in _loaded(learned) if one != text])          # the notes that load now, minus this lesson
        report, path = scoreboard.run_pair(provider, store, row, standing_text=standing, calls=limits[0], tokens=limits[1], on_progress=lambda task: term.say(
            '%-22s without %s, with %s' % (task['id'], task['without']['status'], task['with']['status'])))
    except scoreboard.Refused as error:
        term.bad(str(error))
        return 1
    decision, fixture = report['decision'], report['contract']['origin'] == 'fixture'
    if fixture:
        term.hint('Practice run with canned answers, not evidence. This says nothing about the model or the lesson.')
    counts = '%d better, %d worse' % (decision['better'], decision['worse']) if decision else ''
    if decision is None:
        term.bad('Incomplete, no decision: %s.%s' % (', '.join(cli.shown(r) for r in report['reasons']).replace('_', ' '), '' if fixture else ' This used one decision.'))
    elif fixture:
        term.say('Fixture: %s on %d held-out tasks.' % (counts, len(report['tasks'])))
    else:
        term.say({'supported': 'Kept with %s: %s.' % (cli.shown(report['contract']['model']), counts),
                  'rejected': 'Dropped: no measured benefit (%s).' % counts,
                  'uncertain': 'Could not be shown on these tasks: too few tasks were fixed or done with fewer tokens (%s).' % counts}[decision['decision']])
    unrecorded = decision is not None and not fixture and not report.get('recorded')
    if unrecorded:
        term.bad('Result kept but not recorded, so it does not count. Genome could not write its settings file.')
    elif decision:
        _review(cog, row, report, path)
    term.say('Report saved: %s' % path)
    return 0 if decision and not unrecorded else 1


def board(term, store, rest, connect, cognition=None, learned=''):
    """connect() gives the provider; it is only called for a live board, never from a command the model runs. learned is the learned note that loads now:
    the board runs with it. Returns an exit code."""
    from . import cli
    if rest.split()[:1] == ['lesson']:
        return lesson_pair(term, store, rest.split()[1:], connect, cognition, learned)
    words, directory = rest.split(), store.directory / 'scoreboard'
    mode, numbers = (words[0] if words else ''), words[1:]
    if mode not in ('fixture', 'live') or len(numbers) > (2 if mode == 'live' else 0) or not all(re.fullmatch('[0-9]{1,9}', n) for n in numbers):
        term.say(BOARD_USAGE)
        for run in scoreboard.runs(directory)[-5:]:
            term.say('  board-%s  %s' % (run['run_id'], run.get('status')))
        return 2
    try:
        tasks = scoreboard.load_tasks()
        limits = scoreboard.limits(*(int(n) for n in numbers))
        if mode == 'fixture':
            provider = scoreboard.Canned(tasks)
        else:
            if model_started(term):
                return 1
            provider = connect()
            price = estimate_cost(provider.model, 0, limits[1])
            term.say('Scoreboard: %d tasks with %s, %s.' % (len(tasks), provider.label, provider.model))
            term.say('At most {:,} model calls and {:,} tokens. A full board could need up to {:,} calls; if a limit is reached first, the run stops early, '
                     'with no score. The reply in progress can go past the token limit.'.format(*limits, len(tasks) * scoreboard.MAX_STEPS * scoreboard.MAX_CHECK_ROUNDS))
            term.say('Price: about $%.2f at list price if every token of the limit were a reply token.' % price['total_usd'] if price['known'] else 'Price unknown.')
            term.say('Code the model writes will run on this computer under a guard. The guard is not a sandbox.')
        report, path = scoreboard.run_board(provider, directory, calls=limits[0], tokens=limits[1], standing_text=learned, on_progress=lambda result: (
            term.good if result['status'] == 'pass' else term.bad)('%-22s %s' % (result['id'], result['status'].upper())))
    except scoreboard.Refused as error:
        term.bad(str(error))
        return 1
    fixture = report['contract']['origin'] == 'fixture'
    if fixture:
        term.hint('Practice run with canned answers. This says nothing about the model.')
    if report['score'] is None:
        term.bad('Incomplete, no score: %s' % ', '.join(cli.shown(r) for r in report['reasons']).replace('_', ' '))
    else:
        term.say('%s%d of %d passed (practice %d, held out %d).' % ('Fixture: ' if fixture else '', sum(report['score'].values()), len(tasks), report['score']['practice'], report['score']['held_out']))
        if report['regressions']:
            term.bad('Passed in run %s, not now: %s' % (report['baseline_run_id'], ', '.join(report['regressions'])))
        for text in _loaded(learned) if not fixture else ():
            try:
                found = _since(directory, _loaded(learned), text)
            except Exception as error:
                term.bad('Could not read the board results: %s' % cli.shown(error))
                break
            if found is not None and found['worse']:
                term.bad(_worse(found, self_change.key_of(next(kind for kind, one in learning.GENERAL.items() if one == text))))
    term.say('Report saved: %s' % path)
    return 0 if report['score'] is not None and sum(report['score'].values()) == len(tasks) else 1


# ---- Wave 2 daily-driver commands: /context, /cost, /effort, /doctor, /commit, /worktree, /pr, /web, /copy, /paste, /editor, /sessions
MODEL_RATES = {
    'gpt-5': (1.25, 10.0),
    'gpt-4.1': (2.0, 8.0),
    'gpt-4.1-mini': (0.40, 1.60),
    'gpt-4o': (2.50, 10.0),
    'gpt-4o-mini': (0.15, 0.60),
    'o3-mini': (1.10, 4.40),
    'o3': (2.00, 8.00),
    'o4-mini': (1.10, 4.40),
    'claude-opus-4': (15.0, 75.0),
    'claude-sonnet-4': (3.0, 15.0),
    'claude-haiku-4': (0.80, 4.0),
    'claude-3-7-sonnet': (3.0, 15.0),
    'claude-3-5-sonnet': (3.0, 15.0),
    'claude-3-5-haiku': (0.80, 4.0),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int, *, overrides: dict | None = None) -> dict:
    """Return a transparent local cost estimate dict (`known`, `input_usd`, `output_usd`, `total_usd`, `rates`)."""
    table = dict(MODEL_RATES)
    if isinstance(overrides, dict):
        for k, v in overrides.items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                table[str(k)] = (float(v[0]), float(v[1]))
    m = str(model or '').lower()
    matched_key = None
    for prefix in sorted(table, key=len, reverse=True):
        if m == prefix.lower() or m.startswith(prefix.lower()):
            matched_key = prefix
            break
    if matched_key is None:
        return {'known': False, 'model': model, 'input_usd': None, 'output_usd': None, 'total_usd': None, 'rates': None}
    in_rate, out_rate = table[matched_key]
    in_usd = (max(0, int(input_tokens)) / 1_000_000.0) * in_rate
    out_usd = (max(0, int(output_tokens)) / 1_000_000.0) * out_rate
    return {
        'known': True,
        'model': model,
        'matched': matched_key,
        'rates': (in_rate, out_rate),
        'input_usd': in_usd,
        'output_usd': out_usd,
        'total_usd': in_usd + out_usd,
    }


def _approx_tok(text: str) -> int:
    return (len(text) + 3) // 4 if text else 0


def context_cmd(ctx, rest):
    """Inspect active prompt & context composition (estimated tokens + last provider input count)."""
    session = ctx.session
    base_inst = getattr(session, '_base_instructions', session.instructions)
    catalog_txt = ctx.library.catalog() if ctx.library else ''
    notes_proj = session.notes.get('project', '')
    notes_other = '\n\n'.join(v for k, v in sorted(session.notes.items()) if k != 'project' and v)
    recalled = getattr(session, '_recalled', '') or ''
    mcp_specs = [s for s in session.specs if str(s.get('name', '')).startswith('mcp__')]
    mcp_chars = len(json.dumps(mcp_specs)) if mcp_specs else 0
    core_specs = [s for s in session.specs if not str(s.get('name', '')).startswith('mcp__')]
    core_chars = len(json.dumps(core_specs)) if core_specs else 0

    user_chars = sum(len(str(i.get('text', ''))) for i in session.history if i.get('role') == 'user')
    ast_chars = sum(len(str(i.get('text', ''))) + len(json.dumps(i.get('calls') or [])) for i in session.history if i.get('role') == 'assistant')
    tool_chars = sum(len(str(i.get('output', ''))) for i in session.history if i.get('role') == 'tool')

    total_est = (
        _approx_tok(base_inst) + _approx_tok(notes_proj) + _approx_tok(notes_other)
        + _approx_tok(catalog_txt) + (core_chars // 4) + (mcp_chars // 4)
        + _approx_tok(recalled) + ((user_chars + ast_chars + tool_chars) // 4)
    )
    ctx.term.title('Context breakdown (estimated tokens, ~4 chars/token)')
    _rows(ctx, [
        ('base prompt', '~%d tok (%d chars)' % (_approx_tok(base_inst), len(base_inst))),
        ('AGENTS.md', '~%d tok (%d chars)' % (_approx_tok(notes_proj), len(notes_proj))),
        ('other notes', '~%d tok (%d chars)' % (_approx_tok(notes_other), len(notes_other))),
        ('catalog', '~%d tok (%d skills, %d agents)' % (
            _approx_tok(catalog_txt),
            len(ctx.library.skills) if ctx.library else 0,
            len(ctx.library.agents) if ctx.library else 0,
        )),
        ('tools', '~%d tok (%d core, %d MCP)' % ((core_chars + mcp_chars) // 4, len(core_specs), len(mcp_specs))),
        ('recalled', '~%d tok' % _approx_tok(recalled)),
        ('history', '~%d tok (%d msgs: user ~%d, asst ~%d, tool ~%d)' % (
            (user_chars + ast_chars + tool_chars) // 4, len(session.history),
            user_chars // 4, ast_chars // 4, tool_chars // 4,
        )),
        ('est total', '~%d tok' % total_est),
        ('last actual', '{:,} input tokens (provider-reported)'.format(session.last_input) if session.last_input else 'not reported yet'),
    ])
    if ctx.library and ctx.library.skills:
        top = sorted(ctx.library.skills.values(), key=lambda s: s.get('approx_tokens', 0), reverse=True)[:3]
        if any(s.get('approx_tokens') for s in top):
            ctx.term.hint('  Largest enabled skills (body loaded on demand): ' + ', '.join('%s (~%dtok)' % (s['name'], s.get('approx_tokens', 0)) for s in top))


def cost_cmd(ctx, rest):
    """Display local USD cost estimate for this session from provider-reported token counts."""
    usage = ctx.session.usage
    model = str(ctx.session.provider.model or '')
    est = estimate_cost(model, usage['input'], usage['output'], overrides=ctx.config.get('model_rates'))
    rows = [
        ('model', '%s (%s)' % (model or 'none', ctx.session.provider.label)),
        ('tokens', 'in {:,}   out {:,}   total {:,}'.format(usage['input'], usage['output'], usage['input'] + usage['output'])),
    ]
    if est['known']:
        rows.append(('rates', '$%.2f / 1M in, $%.2f / 1M out (matched %s)' % (est['rates'][0], est['rates'][1], est['matched'])))
        rows.append(('estimate', '$%.4f USD (in $%.4f, out $%.4f) — Local estimate' % (est['total_usd'], est['input_usd'], est['output_usd'])))
    else:
        rows.append(('estimate', 'unknown pricing for %r — Local estimate unavailable (add model_rates in .genome/config.json)' % model))
    _rows(ctx, rows)
    if usage['unreported']:
        ctx.term.hint('  %d request%s did not report token counts, so this estimate is a floor.' % (usage['unreported'], '' if usage['unreported'] == 1 else 's'))
    ctx.term.hint('  Local estimate only; does not query OpenAI or Anthropic billing APIs.')


def effort_cmd(ctx, rest):
    """Inspect or change reasoning effort level (`default`, `low`, `medium`, `high`, `max`)."""
    arg = rest.strip().lower()
    levels = providers_module.EFFORT_LEVELS
    if not arg:
        current = getattr(ctx.session.provider, 'effort', 'default')
        for lvl in levels:
            ctx.term.say('  %s%s' % (ctx.term.style.paint('%-8s' % lvl, 'bold'), ctx.term.style.paint('   (current)', 'accent') if lvl == current else ''))
        return
    if arg not in levels:
        ctx.term.bad('Unknown effort %r. Choose one of: %s' % (arg, ', '.join(levels)))
        return
    ctx.session.fixture_cancel()
    ctx.session.provider.effort = arg
    saved = ctx.settings()
    if arg == 'default':
        saved.pop('effort', None)
    else:
        saved['effort'] = arg
    ctx.store.update(settings=saved)
    ctx.term.good('Effort set to %s.' % arg)


def doctor_report(project: Path, store, *, library=None, mcp_registry=None, hooks=None, policy=None) -> list[dict]:
    """Run deterministic offline health checks (zero network calls, zero secret values)."""
    checks = []
    py_ok = sys.version_info >= (3, 10)
    checks.append({'name': 'Python', 'status': 'OK' if py_ok else 'FAIL', 'detail': '%s (%s)' % (platform.python_version(), sys.executable)})
    checks.append({'name': 'git', 'status': 'OK' if shutil.which('git') else 'WARN', 'detail': shutil.which('git') or 'not found on PATH'})
    checks.append({'name': 'gh CLI', 'status': 'OK' if shutil.which('gh') else 'WARN', 'detail': shutil.which('gh') or 'not installed (needed only for /pr)'})

    # Masked credentials check (never reveal key or token text)
    try:
        saved = store.load()
        configured = []
        if saved.get('openai'):
            configured.append('openai:' + ('api_key' if saved['openai'].get('api_key') else 'oauth'))
        if (saved.get('anthropic') or {}).get('api_key'):
            configured.append('anthropic:api_key')
        if (saved.get('typesafe') or {}).get('api_key'):
            configured.append('typesafe:api_key')
        checks.append({
            'name': 'Credentials',
            'status': 'OK' if configured else 'WARN',
            'detail': ('saved: ' + ', '.join(configured)) if configured else 'no provider credentials saved yet (run `genome login`)',
        })
    except Exception as exc:
        checks.append({'name': 'Credentials', 'status': 'FAIL', 'detail': 'could not open store: %s' % type(exc).__name__})

    # SQLite health checks
    gdir = Path(project) / '.genome'
    for db_name in ('timing.sqlite', 'memory.sqlite', 'inquiry.sqlite', 'grants.sqlite'):
        db_path = gdir / db_name
        if not db_path.is_file():
            continue
        try:
            conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True, timeout=1.0)
            try:
                res = conn.execute('PRAGMA quick_check').fetchone()
                ok = bool(res and res[0] == 'ok')
                checks.append({'name': db_name, 'status': 'OK' if ok else 'FAIL', 'detail': str(res[0] if res else 'unknown')})
            finally:
                conn.close()
        except sqlite3.Error as exc:
            checks.append({'name': db_name, 'status': 'WARN', 'detail': 'could not inspect (%s)' % exc})

    # Config errors across MCP, hooks, permissions, extensions
    if mcp_registry is not None:
        errs = getattr(mcp_registry, 'config_errors', ())
        checks.append({'name': 'MCP config', 'status': 'FAIL' if errs else 'OK', 'detail': '; '.join(errs) if errs else ('%d server(s) configured' % len(mcp_registry.configs))})
    if hooks is not None:
        errs = getattr(hooks, 'config_errors', ())
        checks.append({'name': 'Hooks config', 'status': 'FAIL' if errs else 'OK', 'detail': '; '.join(errs) if errs else ('%d hook(s), %s' % (len(hooks.list_hooks()), 'active' if hooks.enabled else 'paused'))})
    if policy is not None:
        errs = getattr(policy, 'config_errors', ())
        checks.append({'name': 'Permissions', 'status': 'WARN' if errs else 'OK', 'detail': '; '.join(errs) if errs else ('%d deny rule(s) active' % len(policy.all_denies()))})
    if library is not None:
        diags = list(getattr(library, 'diagnostics', ()))
        missing_plugins = [p['name'] for p in getattr(library, 'plugins', ()) if not p.get('present')]
        if missing_plugins and not any(d.get('kind') == 'missing_plugin' for d in diags):
            diags.append({'kind': 'missing_plugin', 'message': 'missing plugin folder(s): ' + ', '.join(missing_plugins)})
        checks.append({
            'name': 'Extensions',
            'status': 'WARN' if diags else 'OK',
            'detail': ('; '.join(d.get('message', str(d)) for d in diags[:5])) if diags else ('%d skills, %d agents, %d plugins' % (len(library.skills), len(library.agents), len(library.plugins))),
        })
    return checks


def doctor_cmd(ctx, rest):
    """Run offline Genome environment & configuration health checks."""
    checks = doctor_report(ctx.project, ctx.store, library=ctx.library, mcp_registry=ctx.mcp_registry, hooks=ctx.hooks, policy=ctx.policy)
    ctx.term.title('Genome doctor')
    for item in checks:
        tag = item['status']
        line = '%-14s [%s]  %s' % (item['name'], tag, item['detail'])
        if tag == 'OK':
            ctx.term.good(line)
        elif tag == 'FAIL':
            ctx.term.bad(line)
        else:
            ctx.term.say('  ' + ctx.term.style.paint('! ' + line, 'warn'))


def commit_cmd(ctx, rest):
    """Inspect changes, optionally draft a commit message, confirm with owner, and run `git commit`."""
    if ctx.session.tools.mode == 'readonly':
        ctx.term.bad('Refused: this session is read-only right now.')
        return
    try:
        st = git_workflow.status_short(ctx.project)
        if not st:
            ctx.term.say('Nothing to commit: working tree is clean.')
            return
        has_staged, diff_text = git_workflow.diff_for_commit(ctx.project)
    except git_workflow.GitWorkflowError as exc:
        ctx.term.bad(str(exc))
        return

    message = rest.strip()
    if not message:
        if not diff_text.strip():
            ctx.term.say('Only untracked files are present; stage them with `git add` or supply `/commit MESSAGE`.')
            return
        ctx.term.hint('  Drafting commit message from diff...')
        draft_prompt = (
            'Write a single concise imperative git commit subject line (max 72 chars, no quotes, no markdown) '
            'summarizing this diff:\n\n' + diff_text[:12000]
        )
        draft = ctx.session.draft_text(draft_prompt, route='commit')
        message = (draft.splitlines()[0].strip().strip('`"\'') if draft else '')
        if not message:
            ctx.term.bad('Could not draft a commit message. Supply one directly: /commit MESSAGE')
            return

    ctx.term.say(st)
    ctx.term.say('  Message: ' + ctx.term.style.paint(message, 'bold'))
    if not has_staged:
        ctx.term.hint('  No staged changes; tracked modified files will be staged (`git add -u`).')
    ans = ctx.term.prompt('Proceed with git commit? [y/N]: ').strip().lower()
    if ans not in ('y', 'yes'):
        ctx.term.hint('Commit cancelled.')
        return
    try:
        out = git_workflow.git_commit(ctx.project, message, stage_all_tracked=not has_staged)
    except git_workflow.GitWorkflowError as exc:
        ctx.term.bad(str(exc))
        return
    ctx.term.good('Committed: ' + out.splitlines()[0])


def worktree_cmd(ctx, rest):
    """Manage isolated git worktrees: list, new BRANCH [PATH], remove PATH [--force]."""
    parts = _split_shell_words(rest.strip())
    action = parts[0].lower() if parts else 'list'
    args = parts[1:] if parts else []
    try:
        if action == 'list':
            ctx.term.say(git_workflow.worktree_list(ctx.project) or '(no worktrees)')
        elif action in ('new', 'add'):
            if ctx.session.tools.mode == 'readonly':
                ctx.term.bad('Refused: this session is read-only right now.')
                return
            if not args:
                ctx.term.say('Usage: /worktree new BRANCH [PATH]')
                return
            dest = git_workflow.worktree_add(ctx.project, args[0], args[1] if len(args) > 1 else None)
            ctx.term.good('Worktree created at %s (branch %s).' % (dest, args[0]))
            ctx.term.hint('  Tip: /add-dir %s lets this session read/edit files there.' % dest)
        elif action in ('remove', 'rm', 'delete'):
            if ctx.session.tools.mode == 'readonly':
                ctx.term.bad('Refused: this session is read-only right now.')
                return
            force = '--force' in args or '-f' in args
            rem = [a for a in args if a not in ('--force', '-f')]
            if not rem:
                ctx.term.say('Usage: /worktree remove PATH [--force]')
                return
            ans = ctx.term.prompt('Remove worktree %s? [y/N]: ' % rem[0]).strip().lower()
            if ans not in ('y', 'yes'):
                ctx.term.hint('Worktree removal cancelled.')
                return
            git_workflow.worktree_remove(ctx.project, rem[0], force=force)
            ctx.term.good('Worktree removed: %s' % rem[0])
        else:
            ctx.term.say('Usage: /worktree [list|new BRANCH [PATH]|remove PATH [--force]]')
    except git_workflow.GitWorkflowError as exc:
        ctx.term.bad(str(exc))


def pr_cmd(ctx, rest):
    """Inspect or create GitHub pull requests via `gh` CLI (`status`, `view`, `create [TITLE]`)."""
    parts = rest.strip().split(None, 1)
    action = parts[0].lower() if parts else 'status'
    arg = parts[1].strip() if len(parts) > 1 else ''
    try:
        if action == 'status':
            ctx.term.say(git_workflow.pr_status(ctx.project) or '(no pull requests)')
        elif action == 'view':
            ctx.term.say(git_workflow.pr_view(ctx.project) or '(no pull request for current branch)')
        elif action == 'create':
            if ctx.session.tools.mode == 'readonly':
                ctx.term.bad('Refused: this session is read-only right now.')
                return
            git_workflow.ensure_git(ctx.project)
            git_workflow.ensure_gh()
            diff_text = git_workflow.diff_for_pr(ctx.project)
            title = arg
            if not title:
                draft = ctx.session.draft_text('Write a short pull request title (<= 72 chars) for this change:\n\n' + diff_text[:8000], route='pr')
                title = (draft.splitlines()[0].strip().strip('`"\'') if draft else 'Update')
            body = ctx.session.draft_text('Write a concise 3-bullet PR summary for:\n\nTitle: %s\n\n%s' % (title, diff_text[:8000]), route='pr') or title
            ctx.term.say('  Title: ' + ctx.term.style.paint(title, 'bold'))
            ctx.term.say('  Body:\n' + body[:600])
            ans = ctx.term.prompt('Create pull request via `gh pr create`? [y/N]: ').strip().lower()
            if ans not in ('y', 'yes'):
                ctx.term.hint('PR creation cancelled.')
                return
            out = git_workflow.pr_create(ctx.project, title, body)
            ctx.term.good('PR created: ' + out)
        else:
            ctx.term.say('Usage: /pr [status|view|create [TITLE]]')
    except git_workflow.GitWorkflowError as exc:
        ctx.term.bad(str(exc))


def web_cmd(ctx, rest):
    """Fetch a public HTTP/HTTPS URL with SSRF protection, or toggle opt-in model tool (`/web tool on|off|status`)."""
    url, _, question = rest.strip().partition(' ')
    question = question.strip()
    if not url:
        ctx.term.say('Usage: /web URL [QUESTION]  |  /web tool [on|off|status]')
        return
    if url.lower() == 'tool':
        sub = question.lower() or 'status'
        if sub == 'status':
            on = bool(getattr(ctx.session, 'web_tool_enabled', False))
            ctx.term.say('Model web_fetch tool: %s (opt-in per session; resets to off on /new, /resume, /fork).' % ('on' if on else 'off'))
            return
        if sub in ('on', 'enable'):
            ctx.session.set_web_tool(True)
            ctx.term.good('Model web_fetch tool enabled for this session (approval-gated, SSRF-guarded, refused in readonly).')
            return
        if sub in ('off', 'disable'):
            ctx.session.set_web_tool(False)
            ctx.term.good('Model web_fetch tool disabled (off).')
            return
        ctx.term.say('Usage: /web tool [on|off|status]')
        return
    ctx.term.hint('  Fetching %s ...' % url)
    try:
        res = web_fetch.fetch_url(url)
    except web_fetch.WebFetchError as exc:
        ctx.term.bad(str(exc))
        return
    framed = web_fetch.format_untrusted_web_result(res)
    if not question:
        ctx.session.history.append({'role': 'user', 'origin': 'harness', 'text': framed})
        ctx.term.good('Fetched %s (%d bytes, %d chars) and added to conversation context.' % (res['url'], res['bytes'], len(res['text'])))
        return
    ctx.run_turn(framed + '\n\nOwner question about the external content above:\n' + question, owner_input=question, context_complete=False)


def tasks_cmd(ctx, rest):
    """Manage read-only background specialist agent tasks (`/tasks` / `/jobs`)."""
    mgr = ctx.task_manager
    if mgr is None:
        ctx.term.bad('Background task manager is not attached to this session.')
        return
    parts = rest.strip().split(None, 2)
    action = parts[0].lower() if parts else 'list'

    if action == 'list':
        items = mgr.list()
        if not items:
            ctx.term.say('No background tasks. Launch one with /agent --bg NAME TASK or /tasks start NAME TASK.')
            return
        for t in items:
            coll = ' collected' if t.collected else ''
            ctx.term.say('  %s  %-10s  %-18s  %5.1fs%s  %s' % (
                ctx.term.style.paint(t.task_id, 'bold'), t.status, t.agent_name[:18], t.elapsed_seconds(), coll, t.prompt[:60],
            ))
    elif action == 'start':
        if len(parts) < 3 or not parts[2].strip():
            ctx.term.say('Usage: /tasks start AGENT_NAME TASK')
            return
        try:
            bg = mgr.submit(parts[1], parts[2].strip())
            ctx.term.good('Started background task %s (%s, readonly). Use /tasks list or /tasks wait.' % (bg.task_id, bg.agent_name))
        except ValueError as exc:
            ctx.term.bad(str(exc))
    elif action in ('inspect', 'output'):
        if len(parts) < 2:
            ctx.term.say('Usage: /tasks inspect TASK_ID')
            return
        t = mgr.get(parts[1])
        if t is None:
            ctx.term.bad('No background task named %s.' % parts[1])
            return
        _rows(ctx, [
            ('task', '%s (%s)' % (t.task_id, t.status)),
            ('agent', t.agent_name),
            ('elapsed', '%.1fs' % t.elapsed_seconds()),
            ('tokens', 'in %d, out %d (%d requests, %d tool calls)' % (t.usage['input'], t.usage['output'], t.usage['requests'], t.usage['tool_calls'])),
            ('collected', 'yes' if t.collected else 'no'),
        ])
        if t.error:
            ctx.term.bad('Error: ' + t.error)
        elif t.report:
            ctx.term.say(t.report)
        else:
            ctx.term.hint('  Task is still running.')
    elif action == 'wait':
        tid = parts[1] if len(parts) > 1 else None
        done = mgr.wait(tid)
        if not done:
            ctx.term.say('No background tasks to wait for.')
            return
        collected = mgr.collect(tid)
        for t in (collected or done):
            (ctx.term.good if t.status == 'completed' else ctx.term.bad)('Task %s (%s): %s' % (t.task_id, t.agent_name, t.status))
            if t.report:
                ctx.term.say(t.report)
            elif t.error:
                ctx.term.bad(t.error)
    elif action == 'collect':
        tid = parts[1] if len(parts) > 1 else None
        collected = mgr.collect(tid)
        if not collected:
            ctx.term.say('No finished background tasks ready to collect.')
            return
        for t in collected:
            ctx.term.good('Collected task %s (%s) into conversation history.' % (t.task_id, t.agent_name))
    elif action == 'cancel':
        tid = None if (len(parts) < 2 or parts[1].lower() == 'all') else parts[1]
        count = mgr.cancel(tid)
        ctx.term.good('Cancelled %d background task%s.' % (count, '' if count == 1 else 's'))
    elif action == 'clear':
        removed = mgr.clear()
        ctx.term.good('Cleared %d finished background task%s.' % (removed, '' if removed == 1 else 's'))
    else:
        ctx.term.say('Usage: /tasks [list|start AGENT TASK|inspect ID|wait [ID]|collect [ID]|cancel [ID|all]|clear]')


def stop_cmd(ctx, rest):
    """Immediately stop active work, cancel background tasks, and durably revoke active session generation."""
    receipt = ctx.session.tools.stop('owner_stop') if hasattr(ctx.session.tools, 'stop') else None
    cancelled = ctx.task_manager.cancel(None) if ctx.task_manager is not None else 0
    dur = 'durable' if (receipt is not None and receipt.durable) else 'in-memory'
    gen = getattr(ctx.session.tools, 'session_generation', 1)
    ctx.term.good('Stopped (session generation %d revoked, %s; %d background task%s cancelled).' % (gen, dur, cancelled, '' if cancelled == 1 else 's'))
    ctx.term.hint('  Your next prompt starts a fresh session generation.')


def _clipboard_write(text: str) -> bool:
    if sys.platform == 'win32':
        if shutil.which('clip'):
            # UTF-16 WITH BOM (`utf-16`) so Windows clip.exe recognizes Unicode rather than NUL-truncated ANSI
            done = subprocess.run(['clip'], input=text.encode('utf-16'), shell=False, capture_output=True, timeout=10)
            return done.returncode == 0
        return False
    if sys.platform == 'darwin' and shutil.which('pbcopy'):
        return subprocess.run(['pbcopy'], input=text.encode('utf-8'), shell=False, capture_output=True, timeout=10).returncode == 0
    for cmd in (['xclip', '-selection', 'clipboard'], ['xsel', '--clipboard', '--input']):
        if shutil.which(cmd[0]):
            return subprocess.run(cmd, input=text.encode('utf-8'), shell=False, capture_output=True, timeout=10).returncode == 0
    return False


def _clipboard_read() -> str | None:
    if sys.platform == 'win32' and shutil.which('powershell'):
        done = subprocess.run(['powershell', '-NoProfile', '-Command', 'Get-Clipboard -Raw'], shell=False, capture_output=True, timeout=10)
        return done.stdout.decode('utf-8', errors='replace') if done.returncode == 0 else None
    if sys.platform == 'darwin' and shutil.which('pbpaste'):
        done = subprocess.run(['pbpaste'], shell=False, capture_output=True, timeout=10)
        return done.stdout.decode('utf-8', errors='replace') if done.returncode == 0 else None
    for cmd in (['xclip', '-selection', 'clipboard', '-o'], ['xsel', '--clipboard', '--output']):
        if shutil.which(cmd[0]):
            done = subprocess.run(cmd, shell=False, capture_output=True, timeout=10)
            return done.stdout.decode('utf-8', errors='replace') if done.returncode == 0 else None
    return None


def _launch_editor(initial: str = '') -> str | None:
    editor = os.environ.get('VISUAL') or os.environ.get('EDITOR') or ('notepad.exe' if sys.platform == 'win32' else 'vi')
    argv = _split_shell_words(editor)
    if not argv:
        return None
    fd, tmp_name = tempfile.mkstemp(prefix='genome-prompt-', suffix='.md')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(initial)
        done = subprocess.run(argv + [str(tmp_path)], shell=False)
        if done.returncode != 0:
            return None
        return tmp_path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def copy_cmd(ctx, rest):
    """Copy the last (or Nth-from-last) assistant reply to the system clipboard."""
    replies = [i['text'] for i in ctx.session.history if i.get('role') == 'assistant' and i.get('text')]
    if not replies:
        ctx.term.say('No assistant reply to copy yet.')
        return
    idx = 1
    if rest.strip():
        if not rest.strip().isdigit() or not 1 <= int(rest.strip()) <= len(replies):
            ctx.term.say('Usage: /copy [N]   (1 to %d)' % len(replies))
            return
        idx = int(rest.strip())
    text = replies[-idx]
    if _clipboard_write(text):
        ctx.term.good('Copied reply (%d characters) to clipboard.' % len(text))
    else:
        ctx.term.bad('Clipboard tool not available on this system.')


def paste_cmd(ctx, rest):
    """Read text from the system clipboard and send it as the next turn."""
    text = _clipboard_read()
    if text is None or not text.strip():
        ctx.term.bad('Clipboard is empty or clipboard tool is unavailable.')
        return
    cleaned = text.strip()
    ctx.term.hint('  Pasted %d characters (%d line%s).' % (len(cleaned), cleaned.count('\n') + 1, '' if cleaned.count('\n') == 0 else 's'))
    ctx.run_turn(cleaned, owner_input=cleaned, context_complete=True)


def editor_cmd(ctx, rest):
    """Open `$VISUAL`/`$EDITOR` to compose a multi-line prompt and send it."""
    edited = _launch_editor(rest)
    if edited is None or not edited.strip():
        ctx.term.hint('Editor closed with empty prompt; nothing sent.')
        return
    cleaned = edited.strip()
    ctx.run_turn(cleaned, owner_input=cleaned, context_complete=True)


def sessions_cmd(ctx, rest):
    """Manage saved sessions in `.genome/sessions/`: list, search QUERY, delete ID, prune N."""
    action, _, arg = rest.strip().partition(' ')
    action, arg = (action.lower() or 'list'), arg.strip()
    all_items = ctx.shelf.all()

    if action == 'list':
        if not all_items:
            ctx.term.say('No saved sessions in this folder.')
            return
        for entry in all_items[:20]:
            mark = '  (current)' if entry['id'] == ctx.sid else ''
            label = entry['name'] or entry['first'] or '(empty)'
            ctx.term.say('  %s  %-38s  %d turns, %s%s' % (
                ctx.term.style.paint(entry['id'], 'bold'), label[:38], entry['turns'], _age(entry['updated']), mark
            ))
    elif action == 'search':
        if not arg:
            ctx.term.say('Usage: /sessions search QUERY')
            return
        q = arg.lower()
        hits = []
        for entry in all_items:
            rec = ctx.shelf.load(entry['id']) or {}
            haystack = (entry['name'] + ' ' + entry['first'] + ' ' + ' '.join(str(m.get('text', '')) for m in rec.get('history', []) if m.get('role') == 'user')).lower()
            if q in haystack:
                hits.append(entry)
        if not hits:
            ctx.term.say('No saved sessions matched %r.' % arg)
            return
        for entry in hits[:20]:
            ctx.term.say('  %s  %s (%d turns, %s)' % (ctx.term.style.paint(entry['id'], 'bold'), entry['name'] or entry['first'], entry['turns'], _age(entry['updated'])))
    elif action == 'delete':
        if not arg:
            ctx.term.say('Usage: /sessions delete SESSION_ID')
            return
        if arg == ctx.sid:
            ctx.term.bad('Cannot delete the active session; run /new first.')
            return
        ok = ctx.shelf.delete(arg)
        (ctx.term.good if ok else ctx.term.bad)('Deleted session %s.' % arg if ok else 'No saved session %s.' % arg)
    elif action == 'prune':
        if not arg.isdigit():
            ctx.term.say('Usage: /sessions prune KEEP_COUNT')
            return
        keep = int(arg)
        removed = 0
        for entry in all_items[keep:]:
            if entry['id'] != ctx.sid and ctx.shelf.delete(entry['id']):
                removed += 1
        ctx.term.good('Pruned %d old session%s (kept newest %d).' % (removed, '' if removed == 1 else 's', keep))
    else:
        ctx.term.say('Usage: /sessions [list|search QUERY|delete ID|prune KEEP_N]')


COMMANDS = {'/resume': resume, '/new': new, '/fork': fork, '/rename': rename, '/chat': chat, '/export': export,
            '/compact': compact, '/compress': compact, '/add-dir': add_dir, '/directory': add_dir, '/dir': add_dir,
            '/status': status, '/permissions': permissions, '/config': config, '/settings': config,
            '/personality': personality, '/output-style': personality, '/theme': theme,
            '/diff': diff, '/rewind': rewind, '/undo': undo, '/restore': restore,
            '/plan': plan, '/todos': todos, '/side': side, '/memory': memory, '/inquiry': inquiry,
            '/mcp': mcp_cmd, '/hooks': hooks_cmd, '/schedule': schedule_cmd, '/jev': jev_cmd, '/verify': verify_cmd,
            '/context': context_cmd, '/cost': cost_cmd, '/effort': effort_cmd, '/doctor': doctor_cmd,
            '/commit': commit_cmd, '/worktree': worktree_cmd, '/pr': pr_cmd, '/web': web_cmd,
            '/tasks': tasks_cmd, '/jobs': tasks_cmd, '/stop': stop_cmd,
            '/copy': copy_cmd, '/paste': paste_cmd, '/editor': editor_cmd, '/sessions': sessions_cmd,
            '/tools': tools, '/commands': commands, '/about': about, '/debug': debug}

# Commands other tools have that Genome leaves to the owner's own library, so there is one way to do each job.
POINTERS = {
    '/review': '/skill supervisor  or  /agent codebase-supervisor TASK',
    '/security-review': '/agent penetration-scout TASK  or  /agent secret-hygiene TASK',
    '/init': '/skill source-command-session-start  or  /agent session-memory-writer TASK',
    '/loop': '/skill loop-wizard, /skill gauntlet or /skill ratchet',
    '/prd': '/skill create-prd TASK',
    '/wiki': '/skill create-codebase-wiki  or  /agent wiki-sync TASK',
    '/audit': '/skill beta-readiness-audit  or  /skill ada-audit',
    '/tdd': '/agent test-author TASK  or  /agent test-gap-analyst TASK',
}

HELP = '''
Conversation
  /resume          pick up an earlier session        /new    start fresh (the old one is saved)
  /fork            branch this conversation          /rename NAME
  /sessions [list|search Q|delete ID|prune N]        manage saved sessions
  /chat save NAME | resume NAME | list | delete NAME   keep a conversation under a name
  /export [FILE]   write the conversation to a Markdown file
  /compact [FOCUS] shrink a long conversation into a summary
  /side QUESTION   quick answer that is not added to the conversation
  /copy [N]        copy last reply to clipboard      /paste  send clipboard text    /editor  compose in $EDITOR
Files, git and web
  @name            attach a file to your message     !command   run a command yourself
  /add-dir PATH    let Genome work in another folder too
  /diff            what has changed                  /undo      take back the last turn
  /rewind [N]      go back to before turn N          /restore   put files back, keep the conversation
  /commit [MSG]    draft/confirm git commit          /worktree [list|new BRANCH|remove PATH]
  /pr [status|view|create [TITLE]]                   GitHub PR workflow via gh CLI
  /web URL [Q]     fetch public URL (SSRF-guarded)   /web tool [on|off|status] opt-in model fetch
Work
  /plan TASK       read-only: propose a plan, change nothing
  /goal edit TEXT | resume | clear     (ctrl+c pauses a running goal)
  /tasks [list|start|inspect|wait|collect|cancel|clear] (alias /jobs)  read-only background agents
  /stop            immediately cancel background work & durably revoke current session generation
  /todos           the model's to-do list
  /verify [packs|pack ID [paths...]]   run substantive domain-pack verifiers
  /schedule [list|once|cron|pause|resume|cancel|run]   in-session task scheduler
Setup & diagnostics
  /status          provider, model, folder, permissions, context size
  /context         estimated token breakdown of active prompt & history
  /cost            local USD cost estimate from reported session tokens
  /effort [default|low|medium|high|max]              reasoning effort level
  /doctor          offline health check (auth, DBs, MCP, hooks, plugins, skills)
  /permissions [ask|edits|auto|readonly|allow RULE|deny RULE|rules|clear]
  /config          settings and how to change them
  /personality [default|concise|teach]               /theme [default|amber|violet|mono]
  /memory | /memory add|reload|notate|journal|abstract|dream|recall   project notes & cognitive memory
  /memory lessons  possible lessons found in finished work   /memory learning [on|off]   automatic learning
  /memory propose|apply ID   use a tested lesson in this project (asks you first)   /memory undo KEY   /memory changes
  /inquiry [status|on|pause|resume|off|list|inspect|park|forget]      autonomous idle inquiry controls
  /mcp [status|reload|connect|disconnect|tools]      MCP stdio servers and tools
  /hooks [status|reload|pause|resume|enable|disable] project lifecycle hooks (.genome/hooks.json)
  /jev [status|mode|live|key|kill]                   optional JEV bounded-decision sidecar
  /tools           what the model can use            /commands [list|reload|inspect NAME]
  /about           version                           /debug     where things are stored'''
