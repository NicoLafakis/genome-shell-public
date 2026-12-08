"""Fixed lexical-v1 equivalence for tokenizer and query preparation changes."""
import unicodedata
import unittest
from genome import recall_policy as policy
from genome.contracts import Invalid


def reference_tokens(text):
    normalized = unicodedata.normalize('NFKC', unicodedata.normalize('NFKC', text).casefold())
    return normalized, tuple(''.join(c if c.isalnum() else ' ' for c in normalized).split())


def reference_score(query, value):
    words = reference_tokens(value)[1]
    overlap = len(set(query).intersection(words))
    phrase = len(query) >= 2 and any(words[i:i + len(query)] == query for i in range(len(words) - len(query) + 1))
    return overlap + 4 * int(phrase), dict(unique_token_matches=overlap, full_phrase_match=phrase)


class LexicalPolicyEquivalence(unittest.TestCase):
    def test_fixed_regex_matches_isalnum_for_every_unicode_codepoint(self):
        self.assertEqual(policy._SEPARATORS.pattern, r'[\W_]+')
        for codepoint in range(0x110000):
            character = chr(codepoint)
            self.assertEqual(policy._SEPARATORS.fullmatch(character) is None,
                             character.isalnum(), hex(codepoint))

    def test_concatenated_boundaries_and_normalization_are_exact(self):
        atoms = ('A', 'z', '_', ' ', '\t', '-', '\x00', '\u00b2', '\u00bd', '\u2167',
                 '\u0301', '\u00e9', '\uff21', '\u00df', '\ud800', '\udfff', '\U0001f642')
        for left in atoms:
            for right in atoms:
                text = left + right + left
                self.assertEqual(policy.tokens(text), reference_tokens(text), ascii(text))

    def test_prepared_query_preserves_order_duplicates_and_exact_score(self):
        queries = (('red', 'blue'), ('red', 'red'), ('red',), ('caf\u00e9',), ('a', 'b', 'a'))
        values = ('red blue', 'red separated blue', 'RED_RED', '\uff32\uff25\uff24 BLUE',
                  'caf\u00e9', 'a b a b', 'a a b', 'unrelated', 'red blue red blue')
        for query in queries:
            unique = frozenset(query)
            for value in values:
                expected = reference_score(query, value)
                self.assertEqual(policy.score(query, value), expected)
                self.assertEqual(policy.score(query, value, _unique_query=unique), expected)

    def test_query_bounds_and_zero_token_rejection_stay_fixed(self):
        for text in ('_', '\ud800', 'a ' * 65, 'a' * 65, '\ufdfa' * 4096):
            with self.assertRaises(Invalid):
                policy.query_tokens(text, 'lexical-v1')
        self.assertEqual(policy.query_tokens('a ' * 64, 'lexical-v1'), ('a',) * 64)
        self.assertEqual(policy.query_tokens('a' * 64, 'lexical-v1'), ('a' * 64,))
