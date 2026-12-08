"""Isolated pre-import configuration probes; optional root supports frozen replay."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
import types
import builtins
import sqlite3

ROOT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
mode = sys.argv[1]
active = False
capture_checked = None


def report_hook(data):
    if active and type(data) is dict and set(data) == {'assertions', 'checks', 'binding'}:
        frame = inspect.currentframe().f_back
        while frame:
            if frame.f_code.co_name == '_source_report':
                raise RuntimeError('fictional pre-import decoder report')
            frame = frame.f_back
    return data


def in_selection_report():
    names = set()
    frame = inspect.currentframe().f_back
    while frame:
        names.add(frame.f_code.co_name)
        frame = frame.f_back
    return '_source_report' in names and 'select_relevant_recall' in names


if mode.startswith('captured-'):
    field = {'captured-hook': 'object_hook', 'captured-pairs': 'object_pairs_hook',
             'captured-int': 'parse_int', 'captured-float': 'parse_float',
             'captured-constant': 'parse_constant', 'captured-strict': 'strict'}.get(mode)
    if mode == 'captured-factory':
        original_scanner = json.scanner.c_make_scanner
        class DelegatingScanner:
            def __init__(self, decoder):
                self.delegate = original_scanner(decoder)
            def __getattr__(self, name):
                return getattr(self.delegate, name)
            def __call__(self, *args):
                if in_selection_report():
                    raise RuntimeError('fictional captured scanner factory')
                return self.delegate(*args)
        json.scanner.make_scanner = json.scanner.c_make_scanner = DelegatingScanner
        decoder = json.JSONDecoder()
        capture_checked = type(decoder.scan_once) is json.scanner.c_make_scanner and original_scanner is not json.scanner.c_make_scanner
    elif field == 'strict':
        decoder = json.JSONDecoder(strict=False)
        decoder.strict = True
        capture_checked = decoder.scan_once.strict is False and decoder.strict is True
    else:
        stock = {'object_hook': None, 'object_pairs_hook': None, 'parse_int': int,
                 'parse_float': float, 'parse_constant': json.decoder._CONSTANTS.__getitem__}[field]
        convert = {'object_hook': lambda value: value, 'object_pairs_hook': dict,
                   'parse_int': int, 'parse_float': float,
                   'parse_constant': json.decoder._CONSTANTS.__getitem__}[field]
        def captured(value):
            if in_selection_report():
                raise RuntimeError('fictional ' + mode)
            return convert(value)
        decoder = json.JSONDecoder(**{field: captured})
        setattr(decoder, field, stock)
        capture_checked = getattr(decoder.scan_once, field) is captured and getattr(decoder, field) == stock
    json._default_decoder = decoder


if mode == 'decoder-hook':
    json._default_decoder = json.JSONDecoder(object_hook=report_hook)
elif mode == 'decoder-parser':
    json._default_decoder = json.JSONDecoder(parse_int=lambda value: int(value))
elif mode == 'decoder-strict':
    json._default_decoder = json.JSONDecoder(strict=False)
elif mode == 'decoder-defaults':
    original_space = json.decoder.WHITESPACE.match
    def space(value, index=0):
        if active:
            frame = inspect.currentframe().f_back
            while frame:
                if frame.f_code.co_name == '_source_report':
                    raise RuntimeError('fictional pre-import decoder default')
                frame = frame.f_back
        return original_space(value, index)
    json.JSONDecoder.decode.__defaults__ = (space,)
elif mode == 'encoder-defaults':
    json.JSONEncoder.encode.__defaults__ = ({'unsupported': 'mutable default'},)
elif mode == 'builtin-shadow':
    original_all = builtins.all
    def all_shadow(values):
        if active:
            frame = inspect.currentframe().f_back
            while frame:
                if frame.f_code.co_name == '_source_report':
                    raise RuntimeError('fictional pre-import builtin report')
                frame = frame.f_back
        return original_all(values)
    builtins.all = all_shadow
elif mode == 'encoder-factory':
    original_factory = json.encoder.c_make_encoder
    def factory(*args, **kwargs):
        delegate = original_factory(*args, **kwargs)
        def project(value, level):
            if active and type(value) is dict and 'basis' in value and 'independent_correctness' in value:
                raise RuntimeError('fictional pre-import encoder factory')
            return delegate(value, level)
        return project
    json.encoder.c_make_encoder = factory

# Import only the dependency before Engine, without running package __init__.
if mode in ('encoder-instance', 'encoder-settings', 'windows', 'windows-unknown-shape', 'dimensions', 'private-reader', 'private-constructor', 'freshness-parse', 'policy-codec', 'score-wrapper', 'policy-descriptor'):
    package = types.ModuleType('genome')
    package.__path__ = [str(ROOT / 'genome')]
    sys.modules['genome'] = package
    from genome import _json_serialization, policy
    if mode == 'policy-descriptor':
        class UnknownParser:
            def __get__(self, instance, owner):
                raise RuntimeError('fictional unknown parser binding')
        policy.Freshness.parse = UnknownParser()
    elif mode == 'freshness-parse':
        original_parse = policy.Freshness.parse
        def parse(cls, data, now):
            if active:
                frame = inspect.currentframe().f_back
                while frame:
                    if frame.f_code.co_name == '_expand':
                        raise RuntimeError('fictional pre-import freshness parse')
                    frame = frame.f_back
            return original_parse(data, now)
        policy.Freshness.parse = classmethod(parse)
    elif mode == 'policy-codec':
        original_codec = policy._encode_strict
        policy._encode_strict = lambda value: original_codec(value)
    elif mode == 'score-wrapper':
        from genome import recall_policy
        original_score = recall_policy.score
        recall_policy.score = lambda *args, **kwargs: original_score(*args, **kwargs)
    elif mode == 'private-reader':
        from genome import recall_view
        original = recall_view._Rows.fetchone
        def fetchone(rows):
            if active:
                frame = inspect.currentframe().f_back
                while frame:
                    if frame.f_code.co_name == '_source_report':
                        raise RuntimeError('fictional pre-import reader report')
                    frame = frame.f_back
            return original(rows)
        recall_view._Rows.fetchone = fetchone
    elif mode == 'private-constructor':
        try:
            from genome import recall_context
        except ImportError:
            pass  # The frozen eager baseline has no J constructor at all.
        else:
            def construct(cls, *args, **kwargs):
                if active: raise RuntimeError('fictional pre-import context constructor')
                return object.__new__(cls)
            recall_context.ValidationContext.__new__ = staticmethod(construct)
    elif mode == 'encoder-instance':
        original = _json_serialization._PERMISSIVE.encode
        def encode(value):
            if active and type(value) is dict and 'basis' in value and 'independent_correctness' in value:
                raise RuntimeError('fictional pre-import encoder report')
            return original(value)
        _json_serialization._PERMISSIVE.encode = encode
    elif mode == 'encoder-settings':
        _json_serialization._PERMISSIVE.ensure_ascii = False
    elif mode == 'windows':
        policy.WINDOWS['stable'] += 1
    elif mode == 'windows-unknown-shape':
        policy.WINDOWS[1] = 900
    else:
        policy.DIMENSIONS['grounding'] = ('unassessed', 'fictional-other-positive')

from genome.engine import Engine
from genome.contracts import QuerySpec
assert Path(sys.modules['genome.engine'].__file__).resolve().parent.parent == ROOT
with tempfile.TemporaryDirectory() as temp:
    with Engine(Path(temp) / 'fictional.sqlite', mode='subject-aware') as engine:
        if mode != 'policy-descriptor':
            source = engine.add_subject_source(value='irrelevant fictional source', owner='Ada', scope='work',
                episode='one', subject='Ada', speaker='Ada', origin='direct', quote_speaker=None,
                evidence={'grounding': 'source-supported'} if mode == 'builtin-shadow' else None)
            task = engine.request(request='fictional', owner='Ada', scope='work', sources=[source])
            engine.publish(engine.dispatch(task)); engine.pump()
            if mode == 'captured-float':
                # A finite binding revision 1.0 remains reference-equal to revision1;
                # its first view-local evidence decode occurs in the report.
                db = sqlite3.connect(engine.path)
                try:
                    evidence = json.loads(db.execute('SELECT evidence FROM sources WHERE id=?', (source,)).fetchone()[0])
                    evidence['binding']['revision'] = 1.0
                    db.execute('UPDATE sources SET evidence=? WHERE id=?', (json.dumps(evidence), source)); db.commit()
                finally:
                    db.close()
        active = True
        try:
            from genome import recall_context
            qualified = recall_context._STOCK.qualified
            optimized = recall_context.enter(engine, 'Ada', 'work') is not None
        except ImportError:
            qualified = False
            optimized = False
        try:
            packet = engine.select_relevant_recall(owner='Ada', scope='work', context={}, query=QuerySpec('needle'))
            result = {'kind': 'value', 'entries': list(packet.entries)}
        except Exception as error:
            result = {'kind': 'error', 'type': type(error).__name__, 'message': str(error)}
        print(json.dumps({'qualified': qualified, 'optimized': optimized, 'capture_checked': capture_checked, 'result': result}))
