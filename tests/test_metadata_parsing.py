"""Pure parsing reuse must leave every metadata/admission guard in place."""
from collections import Counter
import json
import unittest
from unittest.mock import patch
import test_relevant_recall as base
from genome.engine import Engine, encode
from genome.contracts import Invalid


class MetadataParsing(unittest.TestCase):
    setUp = base.RelevantRecall.setUp
    tearDown = base.RelevantRecall.tearDown

    def sources(self):
        import time
        now = time.time()
        return [self.e.add_subject_source(value='fictional ' + str(i), owner='Ada', scope='work', episode=str(i),
                subject='Ada', speaker='Ada', origin='direct', quote_speaker=None, observed_at=now) for i in range(2)]

    def test_only_source_parse_results_reused_within_one_metadata_call(self):
        self.sources()
        with self.e._transaction() as db:
            rows = db.execute('SELECT * FROM sources').fetchall()
            original = json.loads
            with patch('genome.engine.json.loads', wraps=original) as loads:
                self.e._validate_metadata(db)
                counts = Counter(call.args[0] for call in loads.call_args_list)
                for key in ('freshness', 'parents', 'uses'):
                    self.assertEqual(counts[rows[0][key]], 1, key)
                for row in rows:
                    self.assertEqual(counts[row['evidence']], 1)
                self.e._validate_metadata(db)
                counts = Counter(call.args[0] for call in loads.call_args_list)
                for key in ('freshness', 'parents', 'uses'):
                    self.assertEqual(counts[rows[0][key]], 2, key)

    def test_validator_and_clock_order_still_runs_for_every_source(self):
        self.sources()
        from genome.policy import Freshness
        import genome.engine as module
        with self.e._transaction() as db:
            events = []
            clock = module.time.time
            freshness = Freshness.parse
            refs = Engine._decode_refs
            evidence = module.validate_evidence
            def recorded(name, function):
                def wrapper(*args, **kwargs):
                    events.append(name)
                    return function(*args, **kwargs)
                return wrapper
            with patch('genome.engine.time.time', side_effect=recorded('clock', clock)), \
                 patch.object(Freshness, 'parse', side_effect=recorded('freshness', freshness)), \
                 patch.object(Engine, '_decode_refs', side_effect=recorded('refs', refs)), \
                 patch('genome.engine.validate_evidence', side_effect=recorded('evidence', evidence)):
                self.e._validate_metadata(db)
            self.assertEqual(events, ['clock', 'freshness', 'refs', 'evidence'] * 2)

    def test_shared_evidence_never_bypasses_source_revision_content_binding(self):
        first, second = self.sources()
        with self.e._transaction() as db:
            rows = {row['id']: row for row in db.execute('SELECT * FROM sources')}
            original = rows[second]['evidence']
            db.execute('UPDATE sources SET evidence=? WHERE id=?', (rows[first]['evidence'], second))
            for _ in range(2):
                with self.assertRaises(Invalid):
                    self.e._validate_metadata(db)
            db.execute('UPDATE sources SET evidence=? WHERE id=?', (original, second))
            self.e._validate_metadata(db)
            for field, value in (('source', first), ('revision', 999), ('digest', '0' * 64)):
                forged = json.loads(original)
                forged['binding'][field] = value
                db.execute('UPDATE sources SET evidence=? WHERE id=?', (encode(forged), second))
                with self.assertRaises(Invalid):
                    self.e._validate_metadata(db)
                db.execute('UPDATE sources SET evidence=? WHERE id=?', (original, second))
            self.e._validate_metadata(db)
            original_parents = rows[second]['parents']
            db.execute('UPDATE sources SET parents=? WHERE id=?', ('not-json', second))
            for _ in range(2):
                with self.assertRaises(Invalid):
                    self.e._validate_metadata(db)
            db.execute('UPDATE sources SET parents=? WHERE id=?', (original_parents, second))
            self.e._validate_metadata(db)

    def test_non_string_json_input_uses_normal_decoder_each_time(self):
        self.sources()
        with self.e._transaction() as db:
            raw = db.execute('SELECT freshness FROM sources LIMIT 1').fetchone()[0].encode()
            db.execute('UPDATE sources SET freshness=?', (raw,))
            original = json.loads
            with patch('genome.engine.json.loads', wraps=original) as loads:
                self.e._validate_metadata(db)
            self.assertEqual(sum(call.args[0] == raw for call in loads.call_args_list), 2)


def reference_refs(value, loads=json.loads):
    try:
        rows = loads(value)
        if not isinstance(rows, list) or len(rows) > 16:
            raise Invalid('Malformed support source closure')
        result = []
        for row in rows:
            if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                    or len(row[0]) != 32 or type(row[1]) is not int or row[1] < 1):
                raise Invalid('Malformed source revision')
            uses = Engine._uses(row[2])
            if list(uses) != row[2]:
                raise Invalid('Noncanonical source uses')
            result.append((row[0], row[1], uses))
        if len({x[0] for x in result}) != len(result):
            raise Invalid('Duplicate source lineage')
        return tuple(result)
    except (ValueError, TypeError, KeyError) as exc:
        raise Invalid('Malformed source closure JSON') from exc


class RefParsingEquivalence(unittest.TestCase):
    def test_empty_single_multiple_duplicate_and_malformed_rows(self):
        good = ['a' * 32, 1, ['recall', 'reflect', 'result']]
        values = [None, {}, (), [], [good], [good, ['b' * 32, 2, []]], [good, good],
                  [good, ['a' * 32, 2, []]], [good] * 17, [1], [['x', 1, []]],
                  [['a' * 32, True, []]], [['a' * 32, 0, []]],
                  [['a' * 32, 1, ['result', 'recall']]], [['a' * 32, 1, ['invalid']]],
                  [['a' * 32, 1, ['recall', 'recall']]]]
        class UnhashableString(str):
            __hash__ = None
        values.append([[UnhashableString('a' * 32), 1, []]])
        def outcome(function):
            try:
                return ('value', function())
            except Exception as error:
                cause = error.__cause__
                return ('error', type(error), str(error), type(cause), str(cause))
        for value in values:
            loads = lambda unused: value
            self.assertEqual(outcome(lambda: Engine._decode_refs('', _loads=loads)),
                             outcome(lambda: reference_refs('', loads)))
