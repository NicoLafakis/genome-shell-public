"""Reusable fixed serializer configuration, with no data or encoding-state cache."""
import json
from ._review_bindings import freeze, global_reads, global_values, seal_readers, seal_definition

_PERMISSIVE = json.JSONEncoder(sort_keys=True, separators=(',', ':'), allow_nan=True)
_STRICT = json.JSONEncoder(sort_keys=True, separators=(',', ':'), allow_nan=False)


def _encode_permissive(value):
    # Retain the wrapper depth of the previous json.dumps call.
    return _PERMISSIVE.encode(value)


def _encode_strict(value):
    return _STRICT.encode(value)


def _items():
    settings = ('skipkeys', 'ensure_ascii', 'check_circular', 'allow_nan', 'sort_keys',
                'indent', 'item_separator', 'key_separator')
    return (json, _encode_permissive, _encode_strict,
                   tuple((encoder, type(encoder), encoder.encode, encoder.iterencode, encoder.default,
                          tuple(getattr(encoder, name) for name in settings))
                         for encoder in (_PERMISSIVE, _STRICT)))


_GLOBAL_READS = seal_readers(_items)


def definition():
    if _GLOBAL_READS is None:
        return None
    return freeze(_items()), global_values(_GLOBAL_READS)


_DEFINITION = seal_definition(definition)
