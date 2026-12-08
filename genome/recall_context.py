"""Private current-call structural witnesses, never permission or stored memory."""
import builtins
import dis
from dataclasses import dataclass
import hashlib
import json
import math
import sys
import types
from pathlib import Path

from . import policy, recall_policy, recall_view, _json_serialization, _review_bindings
from ._review_bindings import freeze as _frozen, class_resolution, global_reads, global_values, seal_readers, seal_definition


class RecallContextChanged(RuntimeError):
    """Abort the operation; deliberately not the source-filtering Stale type."""


@dataclass(frozen=True)
class DeferredReport:
    source: str


def signature(row):
    native = _review_bindings._direct_constraints.native_signature(row)
    return _signature_reference(row) if native is None else native


def _signature_reference(row):
    result = []
    for value in row:
        result.extend((type(value), value.hex() if type(value) is float else value))
    return tuple(result)


def _reserve():
    limit = sys.getrecursionlimit()
    if limit < 512:
        return False
    depth = 0
    frame = sys._getframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back
    return limit - depth >= 256


def _stdlib_function(function, module, name):
    if not (type(function) is types.FunctionType and function.__module__ == module.__name__ and
            function.__qualname__ == name and
            Path(function.__code__.co_filename).resolve() == Path(module.__file__).resolve()):
        return False
    defaults = {'JSONEncoder.iterencode': (False,), 'JSONDecoder.raw_decode': (0,)}
    keywords = {
        'loads': dict(cls=None, object_hook=None, parse_float=None, parse_int=None,
                      parse_constant=None, object_pairs_hook=None),
        'JSONEncoder.__init__': dict(skipkeys=False, ensure_ascii=True, check_circular=True,
            allow_nan=True, sort_keys=False, indent=None, separators=None, default=None),
        'JSONDecoder.__init__': dict(object_hook=None, parse_float=None, parse_int=None,
            parse_constant=None, strict=True, object_pairs_hook=None),
    }
    if name == 'JSONDecoder.decode':
        positional = function.__defaults__
        if (type(positional) is not tuple or len(positional) != 1 or
                type(json.decoder.WHITESPACE) is not type(recall_policy._SEPARATORS) or
                json.decoder.WHITESPACE.pattern != r'[ \t\n\r]*' or json.decoder.WHITESPACE.flags != 120 or
                type(positional[0]) is not type(json.decoder.WHITESPACE.match) or
                positional[0].__self__ is not json.decoder.WHITESPACE or positional[0].__name__ != 'match'):
            return False
    elif _frozen(function.__defaults__) != _frozen(defaults.get(name)):
        return False
    return _frozen(function.__kwdefaults__) == _frozen(keywords.get(name))


def _known_startup():
    """Qualify literal stock semantics BEFORE learning current binding descriptors."""
    if not _review_bindings._direct_constraints.known_startup(): return False
    if (_review_bindings._COMPILER_DEFINITION is None or
            _review_bindings.compiler_definition() != _review_bindings._COMPILER_DEFINITION):
        return False
    if any(module._DEFINITION is None for module in (sys.modules[__name__], recall_view, policy, recall_policy, _json_serialization)):
        return False
    for name in ('type', 'isinstance', 'str', 'int', 'float', 'bool', 'list', 'dict',
                 'tuple', 'set', 'frozenset', 'len', 'sorted', 'all', 'any', 'getattr'):
        value = getattr(builtins, name)
        if (type(value) not in (type, types.BuiltinFunctionType) or
                value.__module__ != 'builtins' or value.__name__ != name):
            return False
    factory = json.encoder.c_make_encoder
    if (type(factory) is not type or factory.__module__ != '_json' or factory.__name__ != 'Encoder' or
            type(factory.__new__) is types.FunctionType):
        return False
    if (definition() != _DEFINITION or recall_view.definition() != recall_view._DEFINITION or
            policy.definition() != policy._DEFINITION or recall_policy.definition() != recall_policy._DEFINITION or
            _json_serialization.definition() != _json_serialization._DEFINITION or
            type(policy.WINDOWS) is not dict or policy.WINDOWS != {'stable': 2592000, 'changing': 86400, 'volatile': 900} or
            any(type(value) is not int for value in policy.WINDOWS.values()) or
            type(policy.DIMENSIONS) is not dict or
            any(type(key) is not str or type(options) is not tuple or
                any(type(item) is not str for item in options) for key, options in policy.DIMENSIONS.items()) or
            tuple(policy.DIMENSIONS.items()) != (
                ('grounding', ('unassessed', 'source-supported')),
                ('checklist', ('unassessed', 'complete')),
                ('owner_acceptance', ('unrecorded', 'accepted')))):
        return False
    if (json.JSONDecoder is not json.decoder.JSONDecoder or json.JSONEncoder is not json.encoder.JSONEncoder or
            not _stdlib_function(json.loads, json, 'loads')):
        return False
    for cls, module, names in ((json.JSONDecoder, json.decoder, ('__init__', 'decode', 'raw_decode')),
                               (json.JSONEncoder, json.encoder, ('__init__', 'encode', 'iterencode', 'default'))):
        for name in names:
            if not _stdlib_function(getattr(cls, name), module, cls.__name__ + '.' + name):
                return False
    decoder = json._default_decoder
    scanner_factory = json.scanner.c_make_scanner
    if (type(scanner_factory) is not type or scanner_factory.__module__ != '_json' or
            scanner_factory.__name__ != 'Scanner' or json.scanner.make_scanner is not scanner_factory or
            type(scanner_factory.__new__) is not types.BuiltinFunctionType or
            type(scanner_factory.__call__) is not types.WrapperDescriptorType):
        return False
    if (type(decoder) is not json.JSONDecoder or decoder.object_hook is not None or
            decoder.object_pairs_hook is not None or decoder.parse_int is not int or
            decoder.parse_float is not float or decoder.strict is not True or
            any(name in vars(decoder) for name in ('decode', 'raw_decode')) or
            json.scanner.c_make_scanner is None or type(decoder.scan_once) is not json.scanner.c_make_scanner or
            decoder.parse_object is not json.decoder.JSONObject or decoder.parse_array is not json.decoder.JSONArray or
            decoder.parse_string is not json.decoder.scanstring or
            decoder.parse_constant != json.decoder._CONSTANTS.__getitem__):
        return False
    # C scanner captures these values at construction; decoder attributes can
    # subsequently change without changing the parser actually used by loads.
    missing = object()
    for name, expected in (('object_hook', None), ('object_pairs_hook', None),
                           ('parse_int', int), ('parse_float', float),
                           ('parse_constant', decoder.parse_constant), ('strict', True)):
        captured = getattr(decoder.scan_once, name, missing)
        if captured is not expected or captured is not getattr(decoder, name):
            return False
    constants = json.decoder._CONSTANTS
    if (set(constants) != {'NaN', 'Infinity', '-Infinity'} or
            any(type(value) is not float for value in constants.values()) or
            not math.isnan(constants['NaN']) or constants['Infinity'] != float('inf') or
            constants['-Infinity'] != -float('inf')):
        return False
    for encoder, allow in ((_json_serialization._PERMISSIVE, True), (_json_serialization._STRICT, False)):
        if type(encoder) is not json.JSONEncoder or any(name in vars(encoder) for name in ('encode', 'iterencode', 'default')):
            return False
        for name, expected in (('skipkeys', False), ('ensure_ascii', True), ('check_circular', True),
                               ('allow_nan', allow), ('sort_keys', True), ('indent', None),
                               ('item_separator', ','), ('key_separator', ':')):
            actual = getattr(encoder, name)
            if type(actual) is not type(expected) or actual != expected:
                return False
    return True


class _Stock:
    METHODS = ('_transaction', '_validate_metadata', '_expire', '_connect', '_decode_refs',
               '_uses', '_context', '_valid_supports', '_expand', '_source_report',
               '_relevant_entries', '_render_recall')
    POLICY = ('timestamp', 'validate_evidence', 'check_receipt', 'digest', 'canonical')

    def __init__(self, engine):
        self.engine = engine
        self.module = sys.modules[engine.__module__]
        self.qualified = False
        self.reads = []
        self.expected = None
        self.windows = None
        self.dimensions = None
        self.compiled = None
        self.window_check = None
        self.dimension_check = None

    def items(self):
        items = [getattr(self.engine, name) for name in self.METHODS]
        items += [getattr(self.module, name) for name in ('encode', 'timestamp', 'validate_evidence',
                  'digest', 'Freshness', 'Assertions', 'ScopedRecallRows', 'query_tokens', 'score',
                  'json', 'DIMENSIONS', 'recall_view', 'recall_context', '_encode_permissive',
                  'hashlib', 'sqlite3', 'Engine', 'bounded_text', 'bounded_count', 'check_receipt',
                  'new_evidence', 'literal_receipt')]
        items += [getattr(policy, name) for name in (*self.POLICY, '_encode_strict', 'bounded_text')]
        items += [policy.Freshness, policy.Assertions,
                  policy.Freshness.__init__, policy.Freshness.parse, policy.Freshness.require_current_use,
                  policy.Assertions.__init__, policy.Assertions.parse,
                  recall_view.json, recall_view.json.loads,
                  recall_view.ScopedRecallRows, recall_view.ScopedRecallRows.__new__,
                  recall_view.ScopedRecallRows.__getattribute__, recall_view.ScopedRecallRows.__init__,
                  recall_view.ScopedRecallRows.execute, recall_view.ScopedRecallRows.loads,
                  recall_view._Rows, recall_view._Rows.__new__, recall_view._Rows.__getattribute__,
                  recall_view._Rows.__init__, recall_view._Rows.fetchone, recall_view._Rows.fetchall,
                  recall_policy.tokens, recall_policy.query_tokens, recall_policy.score,
                  recall_policy._SEPARATORS, recall_policy.unicodedata.normalize,
                  json.loads, json.JSONDecoder, json.JSONDecoder.__init__,
                  json.JSONDecoder.decode, json.JSONDecoder.raw_decode,
                  json.scanner.make_scanner, json.scanner.c_make_scanner,
                  json.scanner.c_make_scanner.__new__, json.scanner.c_make_scanner.__call__,
                  json.scanner.c_make_scanner.__getattribute__,
                  json.JSONEncoder, json.JSONEncoder.__init__, json.JSONEncoder.encode,
                  json.JSONEncoder.iterencode, json.JSONEncoder.default,
                  json.encoder.c_make_encoder, json.encoder._make_iterencode,
                  json.encoder.encode_basestring_ascii,
                  _json_serialization._encode_permissive, _json_serialization._encode_strict,
                  hashlib.sha256, math.isfinite, sys.getrecursionlimit, sys._getframe]
        items += [policy.json, policy.hashlib, policy.math, policy.math.isfinite, _json_serialization.json,
                  self.module.sqlite3.connect, self.module.sqlite3.Row,
                  self.engine.__getattribute__, self.engine.__new__, self.engine.__init__,
                  policy.Freshness.__new__, policy.Freshness.__getattribute__,
                  policy.Assertions.__new__, policy.Assertions.__getattribute__,
                  ValidationContext, ValidationContext.__new__, ValidationContext.__getattribute__,
                  ValidationContext.__init__, ValidationContext.guard, ValidationContext.dynamic_guard,
                  ValidationContext.add_refs, ValidationContext.add_source, ValidationContext.capture,
                  ValidationContext.prepare_freshness, ValidationContext.parse_freshness, ValidationContext.report,
                  DeferredReport, DeferredReport.__new__, DeferredReport.__getattribute__,
                  DeferredReport.__init__, enter, signature, _signature_reference, _reserve, _frozen, class_resolution,
                  recall_view.definition, policy.definition, recall_policy.definition, _json_serialization.definition,
                  _Stock.live_values, _review_bindings.compiler_definition, _review_bindings._compiler_items]
        for cls, fields in ((policy.Freshness, ('semantics', 'volatility', 'observed_at', 'deadline')),
                            (policy.Assertions, ('grounding', 'checklist', 'owner_acceptance'))):
            items.append(tuple((name, cls.__dict__.get(name)) for name in fields))
        for name in ('type', 'isinstance', 'str', 'int', 'float', 'bool', 'list', 'dict',
                     'tuple', 'set', 'frozenset', 'len', 'sorted', 'all', 'any', 'getattr'):
            items.append(getattr(builtins, name))
        decoder = json._default_decoder
        items += [decoder, type(decoder), decoder.decode, decoder.raw_decode, decoder.scan_once,
                  decoder.parse_int, decoder.parse_float, decoder.parse_constant,
                  decoder.object_hook, decoder.object_pairs_hook, decoder.strict,
                  decoder.parse_object, decoder.parse_array, decoder.parse_string]
        for name in ('parse_int', 'parse_float', 'parse_constant', 'object_hook', 'object_pairs_hook', 'strict'):
            if hasattr(decoder.scan_once, name):
                items.append(getattr(decoder.scan_once, name))
        for encoder in (_json_serialization._PERMISSIVE, _json_serialization._STRICT):
            items += [encoder, type(encoder), encoder.encode, encoder.iterencode, encoder.default]
            items.append(tuple(getattr(encoder, name) for name in ('skipkeys', 'ensure_ascii',
                         'check_circular', 'allow_nan', 'sort_keys', 'indent', 'item_separator', 'key_separator')))
        items += [policy.WINDOWS, policy.DIMENSIONS]
        return items

    def describe(self):
        return (tuple(_frozen(item) for item in self.items()), recall_view.definition(), definition(),
                policy.definition(), recall_policy.definition(), _json_serialization.definition(),
                tuple(class_resolution(cls) for cls in (self.engine, policy.Freshness, policy.Assertions,
                                                        json.JSONEncoder, json.JSONDecoder)))

    def live_values(self):
        """The same descriptor roots, without rebuilding any frozen token."""
        values = self.items()
        components = (
            (recall_view, recall_view._items, (recall_view.ScopedRecallRows, recall_view._Rows)),
            (self.module.recall_context, _private_items, (ValidationContext, DeferredReport)),
            (policy, policy._items, (policy.Assertions, policy.Freshness)),
            (recall_policy, recall_policy._items, ()),
            (_json_serialization, _json_serialization._items, ()),
            (_review_bindings, _review_bindings._compiler_items, ()),
            (_review_bindings._direct_constraints, _review_bindings._direct_constraints._items,
             (_review_bindings._direct_constraints.DirectPredicate,)),
        )
        classes = []
        for module, items, local_classes in components:
            values.append(items())  # Original module-definition freeze has depth zero here.
            reads = module._COMPILER_READS if module is _review_bindings else module._GLOBAL_READS
            if reads is None: raise ValueError('Unsupported program readers')
            for namespace, name in reads:
                values.append(namespace[name] if name in namespace else vars(builtins).get(name))
            classes.extend(local_classes)
        classes.extend((self.engine, policy.Freshness, policy.Assertions, json.JSONEncoder, json.JSONDecoder))
        for cls in classes:
            namespace = vars(cls)
            for name in ('__new__', '__getattribute__', '__init__'):
                values.extend((name in namespace, namespace.get(name), getattr(cls, name)))
        for namespace, name, expected in self.reads:
            values.append(namespace[name] if name in namespace else vars(builtins).get(name))
        return values

    def seal(self):
        try:
            if not _known_startup():
                return
            self.windows = _frozen(policy.WINDOWS)
            self.dimensions = _frozen(policy.DIMENSIONS)
            seen = set()
            def read_code(code, namespace):
                for instruction in dis.get_instructions(code):
                    if instruction.opname == 'LOAD_GLOBAL' and instruction.argval not in ('_STOCK', '_DEFINITION', '_GLOBAL_READS', '_COMPILER_READS', '_COMPILER_DEFINITION'):
                        key = (id(namespace), instruction.argval)
                        if key not in seen:
                            seen.add(key)
                            name = instruction.argval
                            value = namespace[name] if name in namespace else vars(builtins).get(name)
                            if name in vars(builtins) and name in namespace and value is not vars(builtins)[name]:
                                raise ValueError('Non-stock builtin shadow')
                            self.reads.append((namespace, name, _frozen(value)))
                for constant in code.co_consts:
                    if type(constant) is types.CodeType:
                        read_code(constant, namespace)
            visited = set()
            def read_function(value):
                if isinstance(value, types.MethodType): value = value.__func__
                if type(value) is not types.FunctionType or id(value) in visited: return
                visited.add(id(value))
                read_code(value.__code__, value.__globals__)
                for cell in value.__closure__ or ():
                    read_function(cell.cell_contents)
            for item in self.items():
                read_function(item)
            self.expected = self.describe()
            self.compiled = _review_bindings.CompiledChecks(self.live_values())
            self.window_check = _review_bindings.compile_matcher(policy.WINDOWS, self.windows)
            self.dimension_check = _review_bindings.compile_matcher(policy.DIMENSIONS, self.dimensions)
            self.qualified = True
        except Exception:
            self.reads.clear()  # Introspection failure declines optimization, not the reference operation.

    def matches(self, engine):
        if not self.qualified:
            return False
        try:
            if type(engine) is not self.engine or any(name in vars(engine) for name in self.METHODS):
                return False
            report = self.engine._source_report
            if type(report) is not types.FunctionType:
                return False
            defaults = report.__defaults__
            if type(defaults) is not tuple or len(defaults) != 1 or defaults[0] is not None:
                return False
            return self.compiled.matches(self.live_values()) and _reserve()
        except Exception:
            return False  # Eager reference code retains its own original exception behavior.


_STOCK = None


def bind_stock(engine):
    global _STOCK
    _STOCK = _Stock(engine)
    _STOCK.seal()


def enter(engine, owner, scope):
    try:
        if _STOCK is None or not _STOCK.matches(engine):
            return None
        return ValidationContext(owner, scope)
    except RecursionError:
        return None


class ValidationContext:
    def __init__(self, owner, scope):
        self.owner, self.scope = owner, scope
        self.limit = sys.getrecursionlimit()
        self.refs = {}
        self.freshness = {}
        self.sources = {}
        self.attribution = {}
        self.supports = {}

    def guard(self, engine):
        if sys.getrecursionlimit() != self.limit or not _STOCK.matches(engine):
            raise RecallContextChanged()

    def dynamic_guard(self):
        if (not _STOCK.window_check.equivalent(policy.WINDOWS) or
                not _STOCK.dimension_check.equivalent(policy.DIMENSIONS)):
            raise RecallContextChanged()

    def add_refs(self, raw, refs):
        if type(raw) is str:
            self.refs[raw] = refs

    def add_source(self, row, freshness, observed, parents, evidence):
        self.add_refs(row['parents'], parents)
        if row['owner'] != self.owner or row['scope'] != self.scope:
            return
        if type(row['freshness']) is str:
            self.freshness[row['freshness']] = (freshness, observed)
        complete = (not parents and type(evidence) is dict and
                    set(evidence) == {'assertions', 'checks', 'binding'} and
                    type(evidence['assertions']) is dict and set(evidence['assertions']) == set(policy.DIMENSIONS) and
                    all(type(evidence['assertions'][key]) is str and evidence['assertions'][key] in options
                        for key, options in policy.DIMENSIONS.items()) and
                    type(evidence['checks']) is list and type(row['id']) is str and len(row['id']) == 32 and
                    type(row['revision']) is int and 1 <= row['revision'] <= 2 ** 63 - 1)
        # JSON input is stock-hook-free; metadata validates receipt contents and bounds.
        self.sources[row['id']] = (signature(row), complete)

    def capture(self, db):
        for row in db.execute('SELECT * FROM subject_attribution').fetchall():
            if row['source_id'] in self.sources:
                self.attribution[row['source_id']] = signature(row)
        for row in db.execute('SELECT * FROM supports').fetchall():
            self.supports[(row['memory_id'], row['cluster'])] = signature(row)

    def prepare_freshness(self, raw, loads):
        fact = self.freshness.get(raw) if type(raw) is str else None
        # Reference argument evaluation decodes a miss BEFORE reading the clock.
        return (fact, None) if fact is not None else (None, loads(raw))

    def parse_freshness(self, prepared, now):
        # The caller reads now BEFORE this policy check, just like the reference parser.
        self.dynamic_guard()
        fact, raw = prepared
        if fact is None:
            return policy.Freshness.parse(raw, now)
        policy.timestamp(fact[1], 'observed_at', now=now)
        return fact[0]

    def report(self, view, source, support, attribution):
        self.dynamic_guard()
        fact = self.sources.get(source['id'])
        if (fact is None or fact[0] != view.source_signatures[source['id']] or
                self.supports.get((support['memory_id'], support['cluster'])) != view.support_signatures[(support['memory_id'], support['cluster'])] or
                self.attribution.get(source['id']) != view.attribution_signatures.get(source['id'])):
            raise RecallContextChanged()
        return DeferredReport(source['id']) if fact[1] else None


def _private_items():
    return (ValidationContext, ValidationContext.__new__, ValidationContext.__getattribute__,
                    ValidationContext.__init__, ValidationContext.guard, ValidationContext.dynamic_guard,
                    ValidationContext.add_refs, ValidationContext.add_source, ValidationContext.capture,
                    ValidationContext.prepare_freshness, ValidationContext.parse_freshness, ValidationContext.report,
                    _signature_reference, signature, _Stock.live_values, _review_bindings.compiler_definition,
                    _review_bindings._compiler_items, _review_bindings,
                    DeferredReport, DeferredReport.__new__, DeferredReport.__getattribute__, DeferredReport.__init__)


_GLOBAL_READS = seal_readers(_private_items)


def definition():
    if _GLOBAL_READS is None:
        return None
    return _frozen(_private_items()), class_resolution(ValidationContext), class_resolution(DeferredReport), global_values(_GLOBAL_READS)


_DEFINITION = seal_definition(definition)
