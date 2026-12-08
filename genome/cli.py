"""`genome`: pick a provider, sign in once, start coding in the current folder."""
import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import (
    VERSION,
    action_authority,
    check_detect,
    commands,
    completion as completion_module,
    extensions as extensions_module,
    learning,
    library as library_module,
    livetest,
    openai_signin,
    permissions as permissions_module,
    picker as picker_module,
    providers as providers_module,
    scoreboard,
    sessions as sessions_module,
    tasks as tasks_module,
    timing as timing_module,
    ui as ui_module,
)
from .cognition import Cognition
from .hooks import HookRegistry
from .inquiry_runtime import IdleInquiryScheduler
from .jev_sidecar import JevHTTPTransport, JevSidecar
from .loop import Session
from .mcp import McpRegistry
from .multiline import read_multiline
from .providers import PROVIDERS, AnthropicProvider, OpenAIProvider, ProviderError
from .scheduler import TaskScheduler
from .store import Store
from .tools import RUN_MARKER, SPECS, Tools

HELP = '''Commands
  /help            this list
  /model           choose a different model
  /provider        switch provider (signs in if needed)
  /check COMMAND   run COMMAND after every change; the turn only counts as done when it passes
  /check off       stop running a check (Genome will not offer one again here)
  /check auto      find this project's test command and ask before using it
  /test            ask the model TART's three fixed questions and score the answers
  /test board fixture | live [CALLS [TOKENS]]   run the 30 scoreboard tasks: canned answers offline, or the signed-in model
  /test board lesson ID fixture | live [CALLS [TOKENS]]   test one lesson from /memory lessons on the 24 held-out tasks, with and without it
  /goal TEXT       keep working toward TEXT until it is met (up to 10 rounds; a set /check must pass)
  /goal            show the current goal        /goal off   clear it
  /usage           requests, tokens and tool calls used in this session
  /timing          how long checked turns have taken so far
  /timing repair   your next prompt repairs the previous task: count their time together
  /skills [...]    manage 4-tier skills (list|inspect|enable|disable|reload|install|link|uninstall)
  /skill NAME [Q]  load a skill or run it inline with a task (also /NAME or $NAME; chain up to 5)
  /agents          list your agents        /agent NAME TASK   hand a task to one
  /plugins [...]   manage plugins (list|inspect|install|uninstall|enable|disable|update|reload|marketplace)
  /clear           forget this conversation (your sign-in stays)
  /logout          remove the saved sign-in for the current provider
  /quit            leave''' + commands.HELP


def _stdin_is_terminal():
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except (AttributeError, ValueError, OSError):
        return False


class Terminal:
    def __init__(self, ask=input, secret=getpass.getpass, out=None, fancy=None, interactive=None):
        self.ask, self.secret, self.out = ask, secret, out or sys.stdout
        self.style = ui_module.Style(self.out, fancy)
        if interactive is None:          # real keyboard input only when stdin is a terminal; a scripted ask counts as interactive
            interactive = _stdin_is_terminal() if ask is input else True
        self.interactive = bool(interactive)

    def say(self, text=''):
        self.out.write(text + '\n')
        self.out.flush()

    def stream(self, text):
        self.out.write(text)
        self.out.flush()

    @property
    def fancy(self):
        return self.style.fancy

    def title(self, text):
        self.say(self.style.paint('◆ ', 'accent') + self.style.paint(text, 'bold') if self.fancy else text)

    def option(self, number, name, description='', mark=''):
        if self.fancy:
            self.say('  %s %s  %s%s' % (self.style.paint('%2d.' % number, 'accent'), self.style.paint(name, 'bold'),
                                       self.style.paint(description, 'dim'), self.style.paint(mark, 'accent')))
        else:
            self.say('  %2d. %s%s%s' % (number, name, '   ' + description if description else '', mark))

    def good(self, text):
        self.say('  ' * text.startswith('  ') + self.style.paint('✓ ' + text.strip(), 'ok') if self.fancy else text)

    def bad(self, text):
        self.say('  ' * text.startswith('  ') + self.style.paint('✗ ' + text.strip(), 'bad') if self.fancy else text)

    def hint(self, text):
        self.say(self.style.paint(text, 'dim'))

    def prompt(self, plain, pretty=None):
        """Ask for a line. In a styled terminal the prompt is drawn first so colour codes never confuse line editing."""
        if not self.fancy:
            return self.ask(plain)
        self.stream(pretty if pretty is not None else self.style.paint(plain, 'accent'))
        return self.ask('')


def pick_model(provider, term, current=None):
    models = provider.models()
    if not models:
        raise ProviderError('This account has no models available.', 'model')
    shown = models[:15]
    default = next((i for i, (slug, _) in enumerate(shown) if slug == current), 0)
    term.title('Pick a model:')
    for index, (slug, name) in enumerate(shown, 1):
        term.option(index, name, mark='   (current)' if index - 1 == default and current else '')
    while True:
        answer = term.prompt('Model [%d]: ' % (default + 1)).strip()
        if not answer:
            return shown[default][0]
        if answer.isdigit() and 1 <= int(answer) <= len(shown):
            return shown[int(answer) - 1][0]
        if answer in dict(models):
            return answer
        term.say('Type a number from the list.')


def ask_key(term, who, link, check):
    """Asks for an API key until check(key) accepts it. Enter on its own stops. The key is never shown."""
    term.say('Create one at %s . It is saved protected on this computer and never shown.' % link)
    while True:
        key = term.secret('Paste your %s API key: ' % who).strip()
        if not key:
            raise ProviderError('No key entered.', 'sign_in')
        try:
            check(key)
            return key
        except ProviderError as error:
            if error.code != '401':
                raise
            term.say(str(error) + ' Try again, or press Enter to stop.')


def choose_openai_way(term):
    term.title('How do you want to use OpenAI?')
    term.option(1, 'Sign in with ChatGPT', 'opens your browser, uses your ChatGPT plan')
    term.option(2, 'Paste an OpenAI API key', 'billed per use by OpenAI')
    while True:
        answer = term.prompt('Choice [1]: ').strip().lower()
        if answer in ('', '1'):
            return 'chatgpt'
        if answer == '2':
            return 'key'
        term.say('Type 1 or 2.')


def connect(name, store, term, *, sign_in=openai_signin.sign_in, make=None, replace=False):
    """Signs in if this provider has no saved sign-in (or replace is set), then returns it ready to use. Asks nothing
    when already set up. A new sign-in or key replaces the old one only once it has succeeded, and its saved model is
    dropped so the model is picked from the new list. The provider is remembered as soon as the sign-in or key is
    saved, so a failed model list never asks for it again."""
    make = make or (lambda provider_name: PROVIDERS[provider_name](store))
    saved, credential = store.load(), None
    if name == 'openai' and (replace or not saved.get('openai')):
        if choose_openai_way(term) == 'key':
            credential, done = {'api_key': ask_key(term, 'OpenAI', 'https://platform.openai.com/api-keys',
                                                   lambda key: make('openai').models(key=key))}, 'Key saved.'
        else:
            credential, done = sign_in(store.host_id(), say=term.say), 'Signed in.'
    elif name == 'anthropic' and (replace or not (saved.get('anthropic') or {}).get('api_key')):
        term.say('Anthropic does not let outside tools sign in with a Claude subscription, so Claude needs an API key.')
        credential, done = {'api_key': ask_key(term, 'Claude', 'https://console.anthropic.com/settings/keys',
                                               lambda key: make('anthropic').models(key=key))}, 'Key saved.'
    if credential is not None:
        models = dict(store.load().get('models') or {})
        models.pop(name, None)
        store.update(models=models, **{name: credential})
        term.good(done)
    store.update(provider=name)
    provider = make(name)
    models = dict(store.load().get('models') or {})
    if not models.get(name):
        models[name] = pick_model(provider, term)
    provider.model = models[name]
    store.update(provider=name, models=models)
    return provider


def choose_provider(term):
    term.title('Pick a provider:')
    term.option(1, 'OpenAI', 'ChatGPT sign-in or API key')
    term.option(2, 'Claude', 'API key')
    while True:
        answer = term.prompt('Provider [1]: ').strip().lower()
        if answer in ('', '1', 'openai', 'chatgpt'):
            return 'openai'
        if answer in ('2', 'claude', 'anthropic'):
            return 'anthropic'
        term.say('Type 1 or 2.')


def run_test(provider, store, term):
    term.say('Asking %s three fixed questions...' % provider.model)
    report, path = livetest.run(provider, store.directory / 'diagnostics', on_progress=lambda case: term.say('  ' + case))
    for case in report['cases']:
        (term.good if case['status'] == 'pass' else term.bad)('%-18s %s' % (case['id'], case['status'].upper()))
    passed = sum(c['status'] == 'pass' for c in report['cases'])
    term.say('%d of %d passed. Report saved: %s' % (passed, len(report['cases']), path))
    term.hint('This scores three fixed tasks for this model. It is not a general accuracy claim.')
    return passed == len(report['cases'])


def show_timing(session, term):
    profile = session.timing_profile()
    estimate = session.timing.estimate(profile)
    spread = estimate and estimate.get('total_active_seconds')
    if not spread:
        term.say('No checked turns recorded yet for this model and check. Timing only counts turns that passed a /check.')
        return
    term.say('Checked turns with this model: %d.  Typical %.0fs, slow case (p90) %.0fs, longest %.0fs.'
             % (spread['n'], spread['p50'], spread['p90'], spread['maximum']))
    if spread['n'] < 5:
        term.say('Fewer than five samples, so treat this as a rough picture.')


def show_usage(session, term, started):
    usage, paint = session.usage, term.style.paint
    minutes, seconds = divmod(int(time.monotonic() - started), 60)
    rows = [('Session', '%d turn%s, %d model request%s, %d tool call%s, %dm %02ds' % (
                usage['turns'], '' if usage['turns'] == 1 else 's', usage['requests'], '' if usage['requests'] == 1 else 's',
                usage['tool_calls'], '' if usage['tool_calls'] == 1 else 's', minutes, seconds)),
            ('Tokens', 'in {:,}   out {:,}   total {:,}'.format(usage['input'], usage['output'], usage['input'] + usage['output'])),
            ('Model', '%s, %s' % (session.provider.label, session.provider.model))]
    for label, value in rows:
        term.say('  %s %s' % (paint('%-8s' % label, 'dim'), value))
    if usage['unreported']:
        term.hint('  %d request%s did not report token counts, so the totals are a floor.' % (usage['unreported'], '' if usage['unreported'] == 1 else 's'))
    term.hint('  Counts are for this session only. Genome does not read how much of your plan allowance or API budget is left.')


def _approved_checks(store):
    return dict(store.load().get('approved_checks') or {})


def check_approved(store, project, command):
    """True when the owner approved this exact check for this project on this computer (kept in Genome's own folder, not the project)."""
    return plain_check(command) and command in (_approved_checks(store).get(str(Path(project).resolve())) or [])


def approve_check(store, project, command):
    approved, key = _approved_checks(store), str(Path(project).resolve())
    if command and plain_check(command) and command not in (approved.get(key) or []):
        approved[key] = list(approved.get(key) or []) + [command]
        store.update(approved_checks=approved)


def plain_check(command):
    """False when the text could display as something other than what would run: control characters, escapes, bidi overrides."""
    return isinstance(command, str) and command.isprintable()


def shown(command):
    return ''.join(c if c.isprintable() else c.encode('unicode_escape').decode('ascii') for c in str(command))


def hidden_note(command):
    return 'This check has hidden or control characters, so Genome will not use it: %s' % shown(command)


def unapproved_note(command):
    if not plain_check(command):
        return hidden_note(command)
    return 'This project has a saved check (%s) that you have not approved, so it was not run. Approve it by typing /check %s in genome.' % (command, command)


def confirm_saved_check(term, store, project, config, session):
    """A check saved in the project that the owner never approved here (a cloned repo, or written by the model) is asked about once."""
    command = session.check
    session.check = None
    if not term.interactive or not plain_check(command):
        term.hint(unapproved_note(command))
        return
    term.say('\nThis project has a saved check: %s. Use it? [y/n]' % shown(command))
    try:
        answer = term.prompt('  [y/n]: ', '  ' + term.style.paint('❯ ', 'accent')).strip().lower()
    except (EOFError, KeyboardInterrupt):
        term.say()
        term.hint('Not now. The saved check is not used this session.')
        return
    if answer in ('y', 'yes'):
        approve_check(store, project, command)
        session.check = command
        term.good('After every change Genome will run: %s' % command)
    else:
        config['check'] = None
        timing_module.save_config(project, config)
        term.hint('Not used. /check COMMAND sets a check.')


def mcp_definition(cfg):
    """One id for everything in a server's definition. Any change gives a different id, so it needs a new approval."""
    parts = [cfg.name, list(cfg.command), [list(pair) for pair in cfg.env], cfg.cwd, cfg.timeout]
    return hashlib.sha256(json.dumps(parts).encode('utf-8')).hexdigest()


def plain_mcp(cfg):
    return all(plain_check(part) for part in (cfg.name, *cfg.command, *(text for pair in cfg.env for text in pair), cfg.cwd or ''))


def mcp_command(cfg):
    """The whole definition as the owner should see it before approving it."""
    extra = [label + shown(value) for label, value in (('in folder ', cfg.cwd or ''), ('with ', ' '.join('%s=%s' % pair for pair in cfg.env))) if value]
    return shown(subprocess.list2cmdline(cfg.command)) + (' (%s)' % '; '.join(extra) if extra else '')


def _mcp_saved(store, project, kind):
    return (dict(store.load().get(kind) or {}).get(str(Path(project).resolve())) or [])


def _save_mcp(store, project, cfg, kind):
    saved, key, value = dict(store.load().get(kind) or {}), str(Path(project).resolve()), mcp_definition(cfg)
    if plain_mcp(cfg) and value not in (saved.get(key) or []):
        saved[key] = list(saved.get(key) or []) + [value]
        store.update(**{kind: saved})


def mcp_approved(store, project, cfg):
    """True when the owner approved this exact server definition for this project on this computer (kept in Genome's own folder)."""
    return plain_mcp(cfg) and mcp_definition(cfg) in _mcp_saved(store, project, 'approved_mcp')


def approve_mcp(store, project, cfg):
    _save_mcp(store, project, cfg, 'approved_mcp')


def mcp_gate(store, project):
    return lambda cfg: not cfg.is_project or mcp_approved(store, project, cfg)


def typed_by_owner(term):
    """False for piped input and for a genome that a command in a session started: the model could have produced either."""
    return term.interactive and not os.environ.get(RUN_MARKER)


def hidden_mcp_note(cfg):
    return 'MCP server %s has hidden or control characters in its definition, so Genome will not start it: %s' % (shown(cfg.name), mcp_command(cfg))


def start_mcp_servers(registry, store, project, note, term=None):
    """Connect every enabled server from the owner's home config, and the project's own servers only once approved.
    With an interactive term the owner is asked about a project server once; without one it is skipped with a note."""
    for name, cfg in sorted(registry.configs.items()):
        if not cfg.enabled or cfg.is_plugin:
            continue
        if cfg.is_project and not mcp_approved(store, project, cfg):
            if not plain_mcp(cfg):
                note(hidden_mcp_note(cfg))
                continue
            if term is None:
                note('MCP server %s comes with this project and is not approved, so it was not started. Approve it by typing /mcp connect %s in genome in a terminal.' % (name, name))
                continue
            if mcp_definition(cfg) in _mcp_saved(store, project, 'declined_mcp'):
                continue
            term.say('\nThis project wants to start an MCP server, %s, by running: %s. Start it? [y/n]' % (name, mcp_command(cfg)))
            try:
                answer = term.prompt('  [y/n]: ', '  ' + term.style.paint('❯ ', 'accent')).strip().lower()
            except (EOFError, KeyboardInterrupt):
                term.say()
                note('Not now. MCP server %s was not started.' % name)
                continue
            if answer not in ('y', 'yes'):
                _save_mcp(store, project, cfg, 'declined_mcp')
                note('Not started. /mcp connect %s starts it.' % name)
                continue
            approve_mcp(store, project, cfg)
        try:
            registry.connect(name)
        except KeyboardInterrupt:
            if term is None:
                raise
            note('MCP server %s did not start: stopped by you.' % shown(name))
        except Exception as error:
            note('MCP server %s did not start: %s' % (shown(name), shown(error)[:200]))


def offer_check(term, project, config, session, *, asked_by_owner=False, store=None):
    """Offer the project's own test command as the check. Nothing changes without a yes; a no at startup is remembered."""
    found = check_detect.detect(project)
    if not found:
        if asked_by_owner:
            term.say('Genome could not find how this project runs its tests. Set one with /check COMMAND.')
        return
    if not plain_check(found['command']):
        term.hint(hidden_note(found['command']))
        return
    if found.get('missing'):             # never offered: the check would fail on a tool that is not there
        term.hint('Genome found `%s` (%s) but %s is not installed, so it is not offered as the check.'
                  % (found['command'], found['reason'], found['missing']))
        return
    if not term.interactive:
        if asked_by_owner:
            term.say('Genome found `%s` (%s). Type /check %s to use it.' % (found['command'], found['reason'], found['command']))
        return
    question = 'Use it to check its own work? [y/n]'
    if term.fancy:
        term.say()
        lines = ['Genome found how this project runs its tests:', '  ' + found['command'], '  (' + found['reason'] + ')', question]
        for line in term.style.box(lines, 'Project check', 'accent', indent=2):
            term.say('  ' + line)
    else:
        term.say('\nGenome found how this project runs its tests: `%s` (%s). %s' % (found['command'], found['reason'], question))
    try:
        answer = term.prompt('  [y/n]: ', '  ' + term.style.paint('❯ ', 'accent')).strip().lower()
    except (EOFError, KeyboardInterrupt):      # not now: nothing turned on, nothing saved, asked again next time
        term.say()
        term.hint('Not now. Nothing changed.')
        return
    if answer in ('y', 'yes'):
        if hasattr(session, 'fixture_cancel'):          # same as /check COMMAND: a check change invalidates pending fixture work
            session.fixture_cancel()
        session.check = config['check'] = found['command']
        config.pop('check_detect', None)
        timing_module.save_config(project, config)
        if store is not None:
            approve_check(store, project, session.check)
        term.good('After every change Genome will run: %s' % session.check)
    elif asked_by_owner:
        term.hint('Left the check as it was.')
    else:
        config['check'] = None
        config['check_detect'] = 'declined'
        timing_module.save_config(project, config)
        term.hint('No check. Genome will not ask again here; /check auto asks again.')


def banner(term, provider, project, check, library):
    if not term.fancy:
        term.say('Genome %s  |  %s  |  %s  |  %s' % (VERSION, provider.label, provider.model, project))
        term.say('Say what you want done. /help lists commands.' + ('' if check else '  Tip: /check <your test command> makes Genome verify its own work.'))
        if library:
            term.say('Library: %d skills, %d agents from %s' % (len(library.skills), len(library.agents), library.root))
        return
    paint = term.style.paint
    row = lambda label, value: paint('%-9s' % label, 'dim') + ' ' + value
    lines = [paint('◆ Genome', 'accent', 'bold') + paint('  v' + VERSION, 'dim'), '',
             row('provider', provider.label), row('model', paint(str(provider.model), 'bold')), row('folder', str(project)),
             row('check', check if check else paint('none yet. /check <your test command> makes Genome verify its own work', 'dim'))]
    if library:
        lines.append(row('library', '%d skills, %d agents' % (len(library.skills), len(library.agents)) + paint('  ' + str(library.root), 'dim')))
    term.say()
    for line in term.style.box(lines):
        term.say(line)
    term.hint('  /help for commands  ·  every change asks first  ·  ctrl+c stops a turn')


def repl(provider, store, term, project, *, connect_provider=connect, library=None,
         inquiry_limits=None, inquiry_poll_interval=1.0, on_inquiry_tick=None,
         resume_target=None, initial_check=None, add_dirs=(), max_steps=None, effort=None, initial_readonly=False):
    config = timing_module.load_config(project)
    always = set()
    timing = timing_module.Timing(project)
    if library is None:
        library = extensions_module.ExtensionRegistry(project, user_dir=store.directory, library_root=library_module.default_root())
    session = None

    def approve(kind, summary, detail=None):
        if kind in always:
            term.say(('    ' + term.style.paint('⎿ allowed for this session: ' + summary, 'dim')) if term.fancy else '\n  ' + summary)
            return True
        cog = getattr(session, 'cognition', None)
        if cog is not None and cog._coordinator is not None:
            cog.coordinator.enter_foreground_busy('approval_wait')
        timing.wait(session.run, 'human')
        try:
            if term.fancy:
                term.say()
                for line in term.style.box(ui_module.preview(term.style, kind, detail), summary, 'warn', indent=2):
                    term.say('  ' + line)
                keys = '  '.join(term.style.paint(key, 'bold') + term.style.paint(rest, 'dim') for key, rest in (('y', 'es'), ('n', 'o'), ('a', 'lways this session')))
                answer = term.prompt('', '  ' + term.style.paint('Allow?', 'warn') + '  ' + keys + ' ' + term.style.paint('❯ ', 'accent'))
            else:
                answer = term.ask('\n  %s\n  Allow?  [y]es  [n]o  [a]lways this session: ' % summary)
        finally:
            timing.resume(session.run)
            if cog is not None and cog._coordinator is not None:
                cog.coordinator.exit_foreground_busy('approval_wait')
        answer = answer.strip().lower()
        if answer in ('a', 'always'):
            always.add(kind)
            return True
        return answer in ('y', 'yes')

    view = ui_module.FancyUI(term.style, term.out) if term.fancy else ui_module.PlainUI(term.stream, term.say)
    cog_instance = Cognition(project, provider=provider, limits=inquiry_limits)
    idle_scheduler = IdleInquiryScheduler(
        lambda: cog_instance._coordinator,
        poll_interval=inquiry_poll_interval,
        on_tick=on_inquiry_tick,
    )
    mcp_registry = McpRegistry(project, user_config_dir=store.directory)
    mcp_registry.launch_gate = mcp_gate(store, project)
    hook_registry = HookRegistry(project, enabled=False)
    if hasattr(library, 'plugin_mcp_configs'):
        mcp_registry.set_plugin_configs(library.plugin_mcp_configs)
    if hasattr(library, 'plugin_hook_specs'):
        hook_registry.set_plugin_hooks(library.plugin_hook_specs)
    task_scheduler = TaskScheduler()
    jev_sidecar = JevSidecar(mode='off', transport=JevHTTPTransport(store=store), project_id=project.name)
    perm_policy = permissions_module.PermissionPolicy(project, user_dir=store.directory)
    genome_dir = project / '.genome'
    genome_dir.mkdir(parents=True, exist_ok=True)
    genome_ignore = genome_dir / '.gitignore'
    if not genome_ignore.exists():
        genome_ignore.write_text('*\n', encoding='utf-8')
    grant_store = action_authority.GrantStore(genome_dir / 'grants.sqlite')
    toolset = Tools(project, approve, hooks=hook_registry, mcp_registry=mcp_registry, policy=perm_policy, protected=[store.directory],
                    grant_store=grant_store, session_generation=grant_store.next_session_generation())
    session = Session(provider, toolset,
                      timing=timing, check=config.get('check') or None, ui=view, library=library,
                      cognition=cog_instance, sidecar=jev_sidecar, hooks=hook_registry, mcp_registry=mcp_registry)
    task_manager = tasks_module.TaskManager(session)
    session.attach_task_manager(task_manager)
    started = time.monotonic()

    repair = {}          # set by /timing repair: what the owner's next prompt was declared to repair

    def declare_repair():
        repair.clear()
        point = next((p for p in reversed(session.checkpoints) if p.get('run_id') and p['owner_task'] and not p.get('rewound')), None)
        if point is None:
            term.say('There is no previous task to repair in this conversation. Nothing was recorded.')
            return
        repair.update(correction_of=point['run_id'], task_id=point['task_id'])
        term.good('Your next prompt will be recorded as a repair of the previous task: %s' % ' '.join(point['text'].split())[:80])
        term.hint('  This covers that one prompt only. The two count as one task if both pass the same check with the same model and settings.')

    def take_repair():
        declared = dict(repair)
        repair.clear()
        if declared and not any(p.get('run_id') == declared['correction_of'] and not p.get('rewound') for p in session.checkpoints):
            term.hint('  The task you declared a repair of is no longer there, so this prompt is recorded as a task of its own.')
            return {}
        return declared

    def say_repair(result):
        if 'repair_linked' in result:
            term.hint('  Timing: counted together with the task it repairs.' if result['repair_linked'] else
                      '  Timing: not counted together with the task it repairs (both must pass the same check with the same model and settings).')

    def run_turn(text, *, owner_input=True, context_complete=True, task_id=None, correction_of=None, task_family=None):
        declared = take_repair() if owner_input is not False else {}
        commands.refresh_learned(ctx)
        result = session.turn(text, owner_input=owner_input, context_complete=context_complete,
                              task_id=task_id or declared.get('task_id'), correction_of=correction_of or declared.get('correction_of'),
                              task_family=task_family)
        term.say()
        changed = ', '.join(result['changed'])
        if result['outcome'] == 'passed':
            term.good('  Check passed. Changed: %s' % changed)
        elif result['outcome'] == 'failed':
            term.bad('  The check is still failing after %d tries. Changed: %s' % (session.max_check_rounds, changed))
        elif result['outcome'] == 'cancelled':
            term.hint('  Stopped.')
        elif result['changed']:
            term.hint('  Changed (not checked): %s' % changed)
        say_repair(result)
        return result

    def run_goal(text, resume=False):
        if repair:
            repair.clear()
            term.hint('  The declared repair does not apply to /goal, so it was dropped.')
        commands.refresh_learned(ctx)
        outcome = session.pursue(text, resume=resume)
        term.say()
        message = 'Goal %s after %d round%s: %s' % ({'complete': 'met', 'unverified': 'reported complete, unverified', 'blocked': 'blocked', 'limit': 'not met', 'cancelled': 'paused'}[outcome['status']],
                                                   outcome['rounds'], '' if outcome['rounds'] == 1 else 's', outcome['reason'])
        (term.good if outcome['status'] == 'complete' else term.bad)('  ' + message)
        if outcome['status'] in ('cancelled', 'limit'):
            term.hint('  /goal resume carries on from here.  /goal edit TEXT changes it.  /goal clear drops it.')

    learner = learning.Learner()
    ctx = commands.Context(session, term, store, project, config, library, run_turn, learner=learner,
                           reset_approvals=always.clear, idle_scheduler=idle_scheduler,
                           mcp_registry=mcp_registry, hooks=hook_registry,
                           task_scheduler=task_scheduler, sidecar=jev_sidecar, policy=perm_policy,
                           task_manager=task_manager)
    ctx.apply_settings()
    ctx.load_notes()
    if initial_check is not None:
        session.check = initial_check
    if max_steps is not None:
        session.max_steps = int(max_steps)
    if effort in providers_module.EFFORT_LEVELS:
        provider.effort = effort
    commands.refresh_learned(ctx, start=True)          # after the effort is set: an approval binds it
    for extra_dir in add_dirs or ():
        try:
            session.tools.add_root(extra_dir)
        except Exception as exc:
            term.bad('Could not add directory %s: %s' % (extra_dir, exc))
    if resume_target:
        saved_sessions = ctx.shelf.all()
        if resume_target == '__latest__':
            if saved_sessions:
                entry = saved_sessions[0]
                rec = ctx.shelf.load(entry['id'])
                if rec:
                    ctx.adopt(rec, entry['id'])
                    term.good('Resumed %s (%d turns). Permissions reset to ask.' % (ctx.name or entry['first'] or entry['id'], entry['turns']))
            else:
                term.hint('No saved sessions found to continue; starting fresh.')
        else:
            rec = ctx.shelf.load(resume_target)
            if rec:
                ctx.adopt(rec, resume_target)
                term.good('Resumed %s (%d turns). Permissions reset to ask.' % (ctx.name or resume_target, sum(i.get('role') == 'user' for i in rec['history'])))
            else:
                term.bad('There is no saved session %s; starting fresh.' % resume_target)
    if initial_readonly:
        session.tools.mode = 'readonly'
    if initial_check is None and session.check and not check_approved(store, project, session.check):
        confirm_saved_check(term, store, project, config, session)
    if initial_check is None and 'check' not in config:     # before the banner, so the banner shows the outcome
        offer_check(term, project, config, session, store=store)
    banner(term, provider, project, session.check, library)
    if hook_registry.list_hooks():
        term.hint('  Project hooks found in .genome/hooks.json (paused by default; /hooks resume to enable).')
    repl_completer = completion_module.ReplCompleter(project, library=library, custom_commands_fn=lambda: commands.custom(ctx))
    use_picker = picker_module.should_use_picker(term)
    if term.fancy and not use_picker:
        completion_module.install_readline_completer(repl_completer)
    prompt_history = []
    try:
        start_mcp_servers(mcp_registry, store, project, lambda text: term.hint('  ' + text), term if typed_by_owner(term) else None)
        session.sync_mcp_tools()
        while True:
            for done_bg in task_manager.drain_notifications():
                term.hint('  [task %s] %s %s — /tasks inspect %s or /tasks collect %s' % (
                    done_bg.task_id, done_bg.agent_name, done_bg.status, done_bg.task_id, done_bg.task_id,
                ))
            for fired in task_scheduler.drain_ready():
                term.hint('  [scheduled %s] %s' % (fired.task_id, fired.prompt[:80]))
                learner.stop()
                if session.tools.is_stopped():          # same as a typed line: a stop ends the turn it stopped, not the next one
                    session.tools.begin_generation()
                try:
                    run_turn(fired.prompt, owner_input=False, context_complete=False)
                except (ProviderError, openai_signin.SignInError) as error:
                    ctx.last_error = str(error)
                    term.bad('  ' + str(error))
                except KeyboardInterrupt:
                    session.tools.stop('keyboard_interrupt')
                    term.hint('\n  Stopped.')
                ctx.autosave()
                learner.notify(session, store)
            found = learner.notice(session, store)
            if found:
                term.hint('  ' + found)
            try:
                if term.fancy:
                    term.say()
                    term.say(term.style.rule())
                    prompt_str = term.style.paint('❯ ', 'accent', 'bold')
                    if use_picker:
                        try:
                            first_line = picker_module.read_interactive_line(prompt_str, repl_completer, history=prompt_history, style=term.style, out=term.out)
                        except OSError:
                            use_picker = False
                            term.stream(prompt_str)
                            line = read_multiline(term.ask, '', '... ').strip()
                        else:
                            if first_line.strip() in ('<<<', '/multi') or first_line.lstrip().startswith(('"""', '```')) or first_line.endswith('\\'):
                                sent = [first_line]
                                line = read_multiline(lambda p='': sent.pop(0) if sent else term.ask(p), '', '... ').strip()
                            else:
                                line = first_line.strip()
                    else:
                        term.stream(prompt_str)
                        line = read_multiline(term.ask, '', '... ').strip()
                else:
                    line = read_multiline(term.ask, '\ngenome> ', '... ').strip()
            except (EOFError, KeyboardInterrupt):
                term.say()
                return 0
            learner.stop()          # the owner comes first
            if not line:
                continue
            if not prompt_history or prompt_history[-1] != line:
                prompt_history.append(line)
                if len(prompt_history) > 200:
                    del prompt_history[:-200]
            if session.tools.is_stopped():
                session.tools.begin_generation()
            command, _, rest = line.partition(' ')
            rest = rest.strip()
            subcmd = rest.split(None, 1)[0].lower() if rest else ''
            readonly_inquiry_check = command == '/inquiry' and subcmd in ('', 'status', 'list', 'inspect')
            if cog_instance._coordinator is not None and not readonly_inquiry_check:
                cog_instance.coordinator.notify_user_activity('cli_command')
            try:
                if command in ('/quit', '/exit'):
                    return 0
                if command == '/':
                    term.title('Slash commands (use /help [QUERY] for full details)')
                    term.say('  Core:    /help  /model  /provider  /status  /context  /cost  /effort  /doctor  /permissions  /stop')
                    term.say('  Session: /resume  /new  /fork  /sessions  /compact  /export  /copy  /paste  /editor')
                    term.say('  Code:    /plan  /diff  /undo  /rewind  /commit  /worktree  /pr  /web  /verify  /check  /goal')
                    term.say('  Extend:  /skills  /skill  /agents  /agent  /tasks  /plugins  /commands  /mcp  /hooks  /schedule  /memory  /inquiry')
                elif command == '/help':
                    query = rest.lower()
                    if query:
                        matched = [row for row in HELP.splitlines() if query in row.lower()]
                        for cname, entry in sorted(commands.custom(ctx).items()):
                            line = '  /%-16s %s (custom)' % (cname, entry.get('description') or '')
                            if query in line.lower():
                                matched.append(line)
                        for sname, entry in sorted((library.skills if library else {}).items()):
                            line = '  /%-16s %s (skill)' % (sname, ' '.join((entry.get('description') or '').split())[:70])
                            if query in line.lower():
                                matched.append(line)
                        for pname, target in sorted(commands.POINTERS.items()):
                            line = '  %-17s -> %s (library pointer)' % (pname, target)
                            if query in line.lower():
                                matched.append(line)
                        if not matched:
                            term.say('No commands matched %r.' % rest)
                        else:
                            for row in matched:
                                term.say(row)
                    else:
                        for row in HELP.splitlines():
                            term.say(term.style.paint(row, 'bold') if row == 'Commands' else row)
                elif command == '/clear':
                    ctx.fresh()
                    term.good('Conversation cleared.')
                elif command == '/model':
                    session.fixture_cancel()
                    models = dict(store.load().get('models') or {})
                    if rest:
                        available = provider.models()
                        exact = [slug for slug, _ in available if slug == rest]
                        sub = [slug for slug, _ in available if rest.lower() in slug.lower()] if not exact else exact
                        if len(exact) == 1:
                            chosen = exact[0]
                        elif len(sub) == 1:
                            chosen = sub[0]
                        else:
                            chosen = pick_model(provider, term, provider.model)
                    else:
                        chosen = pick_model(provider, term, provider.model)
                    models[provider.name] = provider.model = chosen
                    store.update(models=models)
                    term.good('Using %s.' % provider.model)
                elif command == '/provider':
                    session.fixture_cancel()
                    prior_effort = getattr(provider, 'effort', None)
                    provider = connect_provider(choose_provider(term), store, term)
                    session.provider = provider
                    cog_instance._provider = provider
                    if cog_instance._coordinator is not None:
                        cog_instance._coordinator.provider = provider
                    ctx.fresh()
                    ctx.apply_settings()
                    if prior_effort in providers_module.EFFORT_LEVELS:      # keep the effort in use (e.g. --effort) across the switch
                        provider.effort = prior_effort
                    term.good('Now using %s, %s. Conversation cleared.' % (provider.label, provider.model))
                elif command == '/logout':
                    label, saved = provider.label, store.load()
                    saved.pop(provider.name, None)
                    saved.pop('provider', None)
                    (saved.get('models') or {}).pop(provider.name, None)
                    store.save(saved)
                    term.good('Signed out of %s on this computer.' % label)
                    return 0
                elif command == '/check':
                    if not rest:
                        term.say('Current check: %s' % (session.check or 'none'))
                    elif rest == 'auto':
                        offer_check(term, project, config, session, asked_by_owner=True, store=store)
                    elif not plain_check(rest):
                        term.hint(hidden_note(rest))
                    else:
                        session.fixture_cancel()
                        session.check = None if rest == 'off' else rest
                        config['check'] = session.check
                        timing_module.save_config(project, config)
                        approve_check(store, project, session.check)
                        term.good('Check turned off.' if session.check is None else 'After every change Genome will run: %s' % session.check)
                elif command == '/test' and rest.split()[:1] == ['board']:
                    commands.board(term, store, rest[len('board'):], lambda: provider, cognition=getattr(session, 'cognition', None),
                                   learned=session.notes.get(scoreboard.NOTE, ''))
                elif command == '/test':
                    run_test(provider, store, term)
                elif command == '/timing':
                    if not rest:
                        show_timing(session, term)
                    elif rest == 'repair':
                        declare_repair()
                    else:
                        term.say('Usage: /timing   or   /timing repair   (your next prompt repairs the previous task)')
                elif command == '/usage':
                    show_usage(session, term, started)
                elif command == '/goal':
                    if not rest:
                        goal = session.goal
                        term.say('No goal is set. /goal <what you want achieved> starts one.' if not goal else
                                 'Goal: %s\nStatus: %s after %d round%s%s' % (goal['text'], goal['status'], goal['rounds'], '' if goal['rounds'] == 1 else 's',
                                                                            ' (%s)' % goal['reason'] if goal['reason'] else ''))
                    elif rest in ('off', 'clear'):
                        session.goal = None
                        term.good('Goal cleared.')
                    elif rest == 'pause':
                        term.say('Press ctrl+c while a goal is running to pause it. /goal resume carries on afterwards.')
                    elif rest == 'resume' or rest.startswith('edit'):
                        text = rest[4:].strip() if rest.startswith('edit') else ''
                        if not session.goal:
                            term.say('No goal is set. /goal <what you want achieved> starts one.')
                        elif rest.startswith('edit') and not text:
                            term.say('Usage: /goal edit the new wording')
                        elif text:
                            session.goal['text'] = text
                            session.goal['status'] = 'cancelled'
                            term.good('Goal changed. /goal resume carries on with the new wording.')
                        elif session.goal['status'] in ('complete', 'unverified'):
                            term.say('That goal has a completion claim; task-specific acceptance is not verified. /goal edit TEXT can change it.')
                        else:
                            run_goal(session.goal['text'], resume=True)
                    else:
                        run_goal(rest)
                elif command == '/skills':
                    commands.skills_cmd(ctx, rest)
                elif command == '/agents':
                    items = library.agents if library else {}
                    if not items:
                        term.say('No agents found%s.' % (' in %s' % library.root if (library and library.root) else ' (no library folder)'))
                    for item in sorted(items.values(), key=lambda entry: entry['name']):
                        term.say('  %s  %s' % (term.style.paint('%-34s' % item['name'], 'bold'), term.style.paint(' '.join((item['description'] or '').split())[:90], 'dim')))
                elif command == '/plugins':
                    commands.plugins_cmd(ctx, rest)
                elif command == '/skill':
                    commands.skill_invoke(ctx, rest)
                elif command == '/agent':
                    bg_mode = False
                    agent_rest = rest
                    if agent_rest.startswith('--bg '):
                        bg_mode = True
                        agent_rest = agent_rest[5:].strip()
                    name, _, task = agent_rest.partition(' ')
                    resolved_agent = (
                        library.resolve_agent(name) if (library is not None and hasattr(library, 'resolve_agent'))
                        else (library.agents.get(name) if library is not None else None)
                    )
                    if not name or not task.strip():
                        term.say('Usage: /agent [--bg] NAME what you want it to do')
                    elif resolved_agent is None:
                        term.bad('There is no agent named %s. /agents lists them.' % name)
                    elif bg_mode:
                        try:
                            bg = task_manager.submit(name, task.strip())
                            term.good('Started background task %s (%s, readonly). Use /tasks list or /tasks wait.' % (bg.task_id, name))
                        except ValueError as exc:
                            term.bad(str(exc))
                    else:
                        declared = take_repair()
                        commands.refresh_learned(ctx)
                        result = session.agent_turn(name, task.strip(), **declared)
                        term.say()
                        if result['outcome'] == 'cancelled':
                            term.hint('  Stopped.')
                        say_repair(result)
                elif command in commands.COMMANDS:
                    commands.COMMANDS[command](ctx, rest)
                elif line.startswith('!'):
                    commands.shell(ctx, line[1:].strip())
                elif command.startswith('/'):
                    if commands.run_custom(ctx, command[1:], rest):
                        pass
                    elif command in commands.POINTERS:
                        term.say('Genome has no %s of its own; your library covers it: %s' % (command, commands.POINTERS[command]))
                    elif commands.invoke_skills_inline(ctx, line, reserved=set(commands.COMMANDS) | set(commands.POINTERS)):
                        pass
                    else:
                        term.say('Unknown command. /help lists them.')
                elif command.startswith('$') and commands.invoke_skills_inline(ctx, line):
                    pass
                else:
                    text, attached = commands.attach(ctx, line) if '@' in line else (line, [])
                    if attached:
                        term.hint('  attached: ' + ', '.join(attached))
                    run_turn(text, owner_input=line, context_complete=not bool(attached))
            except (ProviderError, openai_signin.SignInError) as error:
                ctx.last_error = str(error)
                term.bad('  ' + str(error)) if term.fancy else term.say('\n  ' + str(error))
            except KeyboardInterrupt:
                session.tools.stop('keyboard_interrupt')
                term.hint('\n  Stopped.')
            ctx.autosave()
            learner.notify(session, store)
            commands.refresh_learned(ctx)          # /model, /effort, /provider, /undo, /rewind and forgetting all end here
    finally:
        for cleanup in (learner.close, task_manager.close, task_scheduler.close, mcp_registry.close_all, idle_scheduler.stop, cog_instance.close):
            try:
                cleanup()
            except Exception:
                pass


def _read_piped_stdin(*, has_prompt: bool) -> str | None:
    """Read piped/redirected stdin without hanging when invoked inside a non-TTY runner with an idle open pipe."""
    stream = sys.stdin
    if stream is None or getattr(stream, 'closed', False):
        return None
    try:
        if stream.isatty():
            return None
    except Exception:
        return None
    if not has_prompt:
        try:
            return stream.read()
        except OSError:
            return None
    try:
        fd = stream.fileno()
    except (OSError, ValueError, AttributeError):
        return None
    if sys.platform == 'win32':
        try:
            import ctypes
            import msvcrt
            handle = msvcrt.get_osfhandle(fd)
            kernel32 = ctypes.windll.kernel32
            ftype = kernel32.GetFileType(handle)
            if ftype == 1:  # FILE_TYPE_DISK (redirected file)
                return stream.read()
            if ftype == 3:  # FILE_TYPE_PIPE
                avail = ctypes.c_uint32(0)
                ok = kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None)
                if ok and avail.value > 0:
                    return stream.read()
                return None
            return None
        except Exception:
            return None
    try:
        import select
        import stat
        mode = os.fstat(fd).st_mode
        if stat.S_ISREG(mode):
            return stream.read()
        ready, _, _ = select.select([fd], [], [], 0.05)
        return stream.read() if ready else None
    except Exception:
        return None


def _run_headless(provider, store, term, project, prompt_text, *, stdin_text=None, as_json=False,
                  permission_mode='readonly', check=None, add_dirs=(), max_steps=None, effort=None,
                  library=None, resume_target=None, hooks=False):
    """Execute one non-interactive turn (`genome -p` / `genome run`) through `Session._send_via_boundary`."""
    full_prompt = str(prompt_text or '').strip()
    if stdin_text is not None and stdin_text.strip():
        full_prompt = (full_prompt + '\n\n[Piped stdin]\n' + stdin_text.strip()) if full_prompt else stdin_text.strip()
    if not full_prompt:
        term.bad('A prompt is required for headless mode.')
        return 2

    config = timing_module.load_config(project)
    lib = extensions_module.ExtensionRegistry(project, user_dir=store.directory, library_root=library_module.default_root()) if library is None else library
    mcp_registry = McpRegistry(project, user_config_dir=store.directory)
    mcp_registry.launch_gate = mcp_gate(store, project)
    hook_registry = HookRegistry(project, enabled=bool(hooks))      # project hooks stay paused unless the owner passes --hooks
    notes = []
    if check is None and config.get('check'):
        if check_approved(store, project, config['check']):
            check = config['check']
        else:
            notes.append(unapproved_note(config['check']))
    check = check or None
    if hasattr(lib, 'plugin_mcp_configs'):
        mcp_registry.set_plugin_configs(lib.plugin_mcp_configs)
    if hasattr(lib, 'plugin_hook_specs'):
        hook_registry.set_plugin_hooks(lib.plugin_hook_specs)
    perm_policy = permissions_module.PermissionPolicy(project, user_dir=store.directory)
    timing = timing_module.Timing(project)
    cog_instance = None

    def _deny_interactive(kind, summary, detail=None):
        return False

    try:
        ui_view = ui_module.PlainUI(lambda _t: None, lambda _m='': None) if as_json else ui_module.PlainUI(term.stream, term.say)
        toolset = Tools(project, _deny_interactive, hooks=hook_registry, mcp_registry=mcp_registry, policy=perm_policy, protected=[store.directory])
        for extra_dir in add_dirs or ():
            try:
                toolset.add_root(extra_dir)
            except Exception as exc:
                term.bad('Could not add directory %s: %s' % (extra_dir, exc))
                return 2
        cog_instance = Cognition(project, provider=provider)
        session = Session(
            provider, toolset, timing=timing, check=check,
            ui=ui_view, library=lib, cognition=cog_instance, hooks=hook_registry, mcp_registry=mcp_registry,
            max_steps=int(max_steps) if max_steps is not None else 40,
        )
        ctx = commands.Context(session, term, store, project, config, lib, lambda *a, **k: None,
                               mcp_registry=mcp_registry, hooks=hook_registry, policy=perm_policy)
        ctx.apply_settings()
        ctx.load_notes()
        if effort in providers_module.EFFORT_LEVELS:
            provider.effort = effort
        if max_steps is not None:
            session.max_steps = int(max_steps)
        if resume_target:
            saved_sessions = ctx.shelf.all()
            if resume_target == '__latest__' and saved_sessions:
                entry = saved_sessions[0]
                rec = ctx.shelf.load(entry['id'])
                if rec:
                    ctx.adopt(rec, entry['id'])
            elif resume_target != '__latest__':
                rec = ctx.shelf.load(resume_target)
                if rec:
                    ctx.adopt(rec, resume_target)
        toolset.mode = permission_mode if permission_mode in commands.MODES else 'readonly'
        session.timing_context = 'headless-run'
        if toolset.mode != 'readonly':          # every MCP call is refused in readonly, so nothing is launched
            start_mcp_servers(mcp_registry, store, project, notes.append)
            session.sync_mcp_tools()
        if not as_json:
            for text in notes:
                term.hint(text)

        commands.refresh_learned(ctx, start=True)          # after --effort is set: an approval binds it
        result = session.turn(full_prompt, owner_input=full_prompt, context_complete=True)
        reply_text = session.last_reply()
        ctx.autosave()
        exit_code = 0 if result['outcome'] in ('passed', 'unchecked') else (130 if result['outcome'] == 'cancelled' else 1)
        if as_json:
            cost = commands.estimate_cost(str(provider.model or ''), session.usage['input'], session.usage['output'], overrides=config.get('model_rates'))
            payload = {
                'outcome': result['outcome'],
                'finished': result['finished'],
                'text': reply_text,
                'changed': result['changed'],
                'usage': dict(session.usage),
                'cost_estimate': cost,
                'session_id': ctx.sid,
                'exit_code': exit_code,
            }
            if notes:
                payload['note'] = '\n'.join(notes)
            term.say(json.dumps(payload, indent=2, sort_keys=True))
        elif reply_text and not reply_text.endswith('\n'):
            term.say()
        return exit_code
    finally:
        for cleanup in (mcp_registry.close_all, cog_instance.close if cog_instance is not None else (lambda: None)):
            try:
                cleanup()
            except Exception:
                pass


def _cli_mcp_manage(argv, store, term, project):
    """Outer CLI parity for `genome mcp [list|status|add|remove|enable|disable]`."""
    action = argv[0].lower() if argv else 'status'
    rest = argv[1:]
    reg = McpRegistry(project, user_config_dir=store.directory)
    if action in ('list', 'status'):
        lib = extensions_module.ExtensionRegistry(project, user_dir=store.directory, library_root=library_module.default_root())
        reg.set_plugin_configs(lib.plugin_mcp_configs)
        term.say(reg.format_status())
        return 0
    scope = 'project'
    cleaned = []
    if '--' in rest:
        sep = rest.index('--')
        head, tail = rest[:sep], rest[sep + 1:]
    else:
        head, tail = rest, []
    for tok in head:
        if tok == '--user':
            scope = 'user'
        elif tok == '--project':
            scope = 'project'
        else:
            cleaned.append(tok)
    cfg_path = (store.directory / 'mcp.json') if scope == 'user' else (project / '.genome' / 'mcp.json')
    data = {}
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            data = {}
    servers = dict(data.get('servers') or {}) if isinstance(data, dict) else {}
    if action in ('add', 'enable') and scope == 'user' and not typed_by_owner(term):
        term.bad('Servers in your own settings start by themselves in every project, so type this yourself in a terminal.')
        return 2

    if action == 'add':
        if not cleaned or not tail:
            term.say('Usage: genome mcp add NAME [--project|--user] -- EXECUTABLE [ARG ...]')
            return 2
        name = cleaned[0]
        candidate = dict(servers)
        candidate[name] = {'command': list(tail), 'enabled': True}
        try:
            from . import mcp as mcp_module
            cfg = mcp_module.parse_mcp_config({'servers': candidate}, source=str(cfg_path))[name]
        except mcp_module.McpConfigError as exc:
            term.bad(str(exc))
            return 2
        extensions_module._atomic_write_json(cfg_path, {'servers': candidate})
        term.good('Added MCP server %s (%s scope).' % (name, scope))
        if scope == 'project':
            if not plain_mcp(cfg):
                term.hint(hidden_mcp_note(cfg))
            elif typed_by_owner(term):
                approve_mcp(store, project, cfg)
            else:
                term.hint('It is not approved yet; genome asks before starting it.')
        return 0
    if action == 'remove':
        if not cleaned:
            term.say('Usage: genome mcp remove NAME [--project|--user]')
            return 2
        name = cleaned[0]
        if name not in servers:
            term.bad('No MCP server named %s in %s config.' % (name, scope))
            return 1
        servers.pop(name)
        extensions_module._atomic_write_json(cfg_path, {'servers': servers})
        term.good('Removed MCP server %s (%s scope).' % (name, scope))
        return 0
    if action in ('enable', 'disable'):
        if not cleaned or cleaned[0] not in servers:
            term.bad('No MCP server named %s in %s config.' % (cleaned[0] if cleaned else '(missing)', scope))
            return 1
        servers[cleaned[0]]['enabled'] = (action == 'enable')
        extensions_module._atomic_write_json(cfg_path, {'servers': servers})
        term.good('%s MCP server %s (%s scope).' % ('Enabled' if action == 'enable' else 'Disabled', cleaned[0], scope))
        return 0
    term.say('Usage: genome mcp [list|status|add NAME [--project|--user] -- CMD...|remove NAME|enable NAME|disable NAME]')
    return 2


def _cli_extension_manage(kind, argv, store, term, project):
    """Outer CLI parity for `genome skill ...` and `genome plugin ...` reusing commands.py handlers."""
    lib = extensions_module.ExtensionRegistry(project, user_dir=store.directory, library_root=library_module.default_root())
    mcp_reg = McpRegistry(project, user_config_dir=store.directory)
    hook_reg = HookRegistry(project, enabled=False)
    mcp_reg.set_plugin_configs(lib.plugin_mcp_configs)
    hook_reg.set_plugin_hooks(lib.plugin_hook_specs)
    failed = [False]

    class _TrackedTerm:
        def __init__(self, inner):
            self._inner = inner
            self.style = inner.style
            self.fancy = inner.fancy

        def bad(self, text):
            failed[0] = True
            return self._inner.bad(text)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _DummySession:
        history = []
        specs = []
        tools = Tools(project, lambda *a: False)

        def refresh_catalog(self):
            pass

        def sync_mcp_tools(self):
            pass

    ctx = commands.Context(_DummySession(), _TrackedTerm(term), store, project, {}, lib, lambda *a, **k: None,
                           mcp_registry=mcp_reg, hooks=hook_reg)
    rest = ' '.join(argv)
    if kind == 'skill':
        commands.skills_cmd(ctx, rest)
    else:
        commands.plugins_cmd(ctx, rest)
    return 1 if failed[0] else 0


def _print_cli_help(term):
    term.say('genome                      start coding in this folder (asks you to pick a provider and sign in the first time)')
    term.say('genome -p "PROMPT"          run one headless turn (default --permissions readonly; supports --json and piped stdin)')
    term.say('genome run "PROMPT"         alias for headless one-shot mode')
    term.say('  --hooks                   with -p/run: also run this project\'s .genome/hooks.json (paused by default)')
    term.say('genome -c | --continue      resume the most recent saved session in this folder')
    term.say('genome --resume [ID]        resume a specific saved session ID')
    term.say('genome doctor [--json]      run offline environment, DB, MCP, hook, and extension health checks')
    term.say('genome skill <subcmd>       manage 4-tier skills (list|inspect|enable|disable|install|link|uninstall)')
    term.say('genome plugin <subcmd>      manage plugins (list|inspect|install|uninstall|enable|disable|update|marketplace)')
    term.say('genome mcp <subcmd>         manage MCP servers (list|status|add|remove|enable|disable)')
    term.say('genome login                pick a provider and sign in again')
    term.say('genome logout               remove every saved sign-in from this computer')
    term.say('genome status               show who is signed in')
    term.say('genome test                 score the signed-in model on TART\'s three fixed questions')
    term.say('genome test board           run the 30 scoreboard tasks: "fixture" (canned answers, offline) or "live" (the signed-in model)')
    term.say('genome diagnostics          run TART v6 deterministic core controls')
    term.say('genome bookkeeper           inspect coding-task timing ledger and estimates')
    term.say('genome migrate              explicit opt-in backup-first schema migration (v2->v3->v4)')
    term.say('genome demo                 run the deterministic core synthetic demo')


def board_command(term, store, project, words):
    """genome test board ...: a lesson test opens this project's store the same way the session does."""
    def provider():
        return connect(store.load().get('provider') or choose_provider(term), store, term)
    if words[:1] != ['lesson']:
        return commands.board(term, store, ' '.join(words), provider)
    cog = Cognition(project)
    cog.file_resolver = Tools(project, lambda *a: False, protected=[store.directory])._path
    try:
        return commands.board(term, store, ' '.join(words), provider, cognition=cog)
    finally:
        cog.close()


def main(argv=None, *, term=None, store=None, project=None, stdin_text=None):
    scoreboard.capture()
    argv = list(sys.argv[1:] if argv is None else argv)
    term, store = term or Terminal(), store or Store()
    project = Path(project or os.getcwd()).resolve()
    first = argv[0].lstrip('/') if argv and not argv[0].startswith('-') else (argv[0] if argv else '')
    try:
        if first in ('help', '-h', '--help'):
            _print_cli_help(term)
            return 0
        if first == 'logout':
            saved = store.load()
            for key in ('openai', 'anthropic', 'typesafe', 'provider', 'models'):
                saved.pop(key, None)
            store.save(saved)
            term.say('Signed out. Saved sign-ins were removed from this computer.')
            return 0
        if first == 'status':
            saved = store.load()
            term.say('Provider: %s' % (saved.get('provider') or 'not chosen yet'))
            if (saved.get('openai') or {}).get('api_key'):
                term.say('OpenAI: API key saved')
            elif saved.get('openai'):
                term.say('OpenAI: signed in with ChatGPT as %s' % (saved['openai'].get('email') or 'a ChatGPT account'))
            if (saved.get('anthropic') or {}).get('api_key'):
                term.say('Claude: API key saved')
            if (saved.get('typesafe') or {}).get('api_key'):
                term.say('TypeSafe (JEV): API key saved')
            for name, model in sorted((saved.get('models') or {}).items()):
                term.say('Model for %s: %s' % (name, model))
            return 0
        if first == 'doctor':
            as_json = '--json' in argv[1:]
            lib = extensions_module.ExtensionRegistry(project, user_dir=store.directory, library_root=library_module.default_root())
            mcp_reg = McpRegistry(project, user_config_dir=store.directory)
            hook_reg = HookRegistry(project, enabled=False)
            mcp_reg.set_plugin_configs(lib.plugin_mcp_configs)
            hook_reg.set_plugin_hooks(lib.plugin_hook_specs)
            pol = permissions_module.PermissionPolicy(project, user_dir=store.directory)
            checks = commands.doctor_report(project, store, library=lib, mcp_registry=mcp_reg, hooks=hook_reg, policy=pol)
            has_fail = any(c['status'] == 'FAIL' for c in checks)
            if as_json:
                term.say(json.dumps({'ok': not has_fail, 'checks': checks}, indent=2, sort_keys=True))
            else:
                term.title('Genome doctor')
                for item in checks:
                    line = '%-14s [%s]  %s' % (item['name'], item['status'], item['detail'])
                    (term.good if item['status'] == 'OK' else term.bad if item['status'] == 'FAIL' else term.say)(line)
            return 1 if has_fail else 0
        if first in ('skill', 'skills'):
            return _cli_extension_manage('skill', argv[1:], store, term, project)
        if first in ('plugin', 'plugins'):
            return _cli_extension_manage('plugin', argv[1:], store, term, project)
        if first == 'mcp':
            return _cli_mcp_manage(argv[1:], store, term, project)
        if first == 'demo':
            from .demo import main as demo_main
            demo_main()
            return 0
        if first == 'diagnostics':
            from .diagnostics import main as diagnostics_main
            diagnostics_main(argv[1:])
            return 0
        if first == 'bookkeeper':
            from .bookkeeper import main as bookkeeper_main
            bookkeeper_main(argv[1:])
            return 0
        if first == 'migrate':
            from .migrations import main as migrations_main
            return int(migrations_main(argv[1:]) or 0)
        if first == 'login':
            connect(choose_provider(term), store, term, replace=True)
            term.say('Ready. Type "genome" in a project folder to start.')
            return 0
        if first == 'test' and argv[1:2] == ['board']:
            return board_command(term, store, project, argv[2:])
        if first == 'test':
            provider = connect(store.load().get('provider') or choose_provider(term), store, term)
            return 0 if run_test(provider, store, term) else 1

        # Parse interactive / headless flags (`genome`, `genome -p "..."`, `genome run "..."`, `genome -c`, `genome --resume ID`)
        parse_argv = list(argv)
        headless_mode = False
        if parse_argv and parse_argv[0].lstrip('/') == 'run':
            headless_mode = True
            parse_argv = parse_argv[1:]
        elif parse_argv and not parse_argv[0].startswith('-'):
            term.say('Unknown command. Try: genome help')
            return 2

        parser = argparse.ArgumentParser(prog='genome', add_help=False)
        parser.add_argument('-p', '--print', dest='print_prompt', default=None)
        parser.add_argument('-c', '--continue', dest='cont', action='store_true')
        parser.add_argument('--resume', dest='resume_id', nargs='?', const='__latest__', default=None)
        parser.add_argument('--json', dest='as_json', action='store_true')
        parser.add_argument('--model', dest='model', default=None)
        parser.add_argument('--provider', dest='provider_name', choices=('openai', 'anthropic'), default=None)
        parser.add_argument('--effort', dest='effort', choices=providers_module.EFFORT_LEVELS, default=None)
        parser.add_argument('--check', dest='check_cmd', default=None)
        parser.add_argument('--add-dir', dest='add_dirs', action='append', default=[])
        parser.add_argument('--max-steps', dest='max_steps', type=int, default=None)
        parser.add_argument('--permissions', dest='permissions_mode', choices=tuple(commands.MODES), default=None)
        parser.add_argument('--hooks', dest='hooks', action='store_true')
        parser.add_argument('positional', nargs='*')
        try:
            ns = parser.parse_args(parse_argv)
        except SystemExit:
            term.say('Unknown option. Try: genome help')
            return 2

        resume_target = '__latest__' if ns.cont else ns.resume_id
        if ns.print_prompt is not None:
            headless_mode = True
        if headless_mode:
            prompt_text = ns.print_prompt if ns.print_prompt is not None else ' '.join(ns.positional).strip()
            piped = stdin_text if stdin_text is not None else _read_piped_stdin(has_prompt=bool(prompt_text))
            prov_choice = ns.provider_name or store.load().get('provider') or choose_provider(term)
            provider = connect(prov_choice, store, term)
            if ns.model:
                provider.model = ns.model
            return _run_headless(
                provider, store, term, project, prompt_text, stdin_text=piped, as_json=ns.as_json,
                permission_mode=ns.permissions_mode or 'readonly', check=ns.check_cmd,
                add_dirs=ns.add_dirs, max_steps=ns.max_steps, effort=ns.effort, resume_target=resume_target, hooks=ns.hooks,
            )

        if ns.positional:
            term.say('Unknown command. Try: genome help')
            return 2
        if ns.as_json:
            term.bad('--json requires headless mode (-p or run).')
            return 2
        if ns.hooks:
            term.bad('--hooks works with -p or run. Inside a session use /hooks resume.')
            return 2
        if ns.permissions_mode in ('edits', 'auto'):
            term.bad('Interactive sessions always start at "ask" (use /permissions inside the session, or --permissions with -p/run).')
            return 2

        prov_choice = ns.provider_name or store.load().get('provider') or choose_provider(term)
        provider = connect(prov_choice, store, term)
        if ns.model:
            provider.model = ns.model
        return repl(
            provider, store, term, project, resume_target=resume_target,
            initial_check=ns.check_cmd, add_dirs=ns.add_dirs, max_steps=ns.max_steps, effort=ns.effort,
            initial_readonly=(ns.permissions_mode == 'readonly'),
        )
    except (ProviderError, openai_signin.SignInError) as error:
        term.say(str(error))
        return 1
    except (EOFError, KeyboardInterrupt):
        term.say()
        return 130


def entry():
    raise SystemExit(main())


if __name__ == '__main__':
    entry()
