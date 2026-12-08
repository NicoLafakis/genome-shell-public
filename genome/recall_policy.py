"""Fixed lexical policy over already admitted values; no corpus statistics."""
import unicodedata
import re
from .contracts import Invalid
from ._review_bindings import freeze, global_reads, global_values, seal_readers, seal_definition

POLICY = 'lexical-v1'
_SEPARATORS = re.compile(r'[\W_]+')


def tokens(text):
    normalized = unicodedata.normalize('NFKC', unicodedata.normalize('NFKC', text).casefold())
    return normalized, tuple(run for run in _SEPARATORS.split(normalized) if run)


def query_tokens(text, policy):
    if type(text) is not str or not 1 <= len(text) <= 4096 or type(policy) is not str or policy != POLICY:
        raise Invalid('Invalid recall query')
    normalized, runs = tokens(text)
    if not runs or len(normalized) > 8192 or len(runs) > 64 or any(len(t) > 64 for t in runs):
        raise Invalid('Recall query exceeds token bounds')
    return runs


def score(query, value, *, _unique_query=None):
    _, words = tokens(value)
    unique = frozenset(query) if _unique_query is None else _unique_query
    overlap = len(unique.intersection(words))
    phrase = len(query) >= 2 and any(words[i:i + len(query)] == query for i in range(len(words) - len(query) + 1))
    return overlap + 4 * int(phrase), {'unique_token_matches': overlap, 'full_phrase_match': phrase}


def _items():
    return (POLICY, tokens, query_tokens, score, _SEPARATORS,
            _SEPARATORS.pattern, _SEPARATORS.flags, unicodedata, unicodedata.normalize)


_GLOBAL_READS = seal_readers(_items)


def definition():
    if _GLOBAL_READS is None:
        return None
    return freeze(_items()), global_values(_GLOBAL_READS)


_DEFINITION = seal_definition(definition)
