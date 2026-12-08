"""Portable fictional R2 contracts; independent of external evaluation artifacts."""
from contextlib import closing
from dataclasses import FrozenInstanceError, replace
import hashlib
import importlib
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from genome import contracts
from genome.contracts import Invalid, Stale, Unavailable, QuerySpec
from genome.engine import Engine, encode

NOW = 1900000000.0
POLICY = 'explicit-relations-v1'
ROOT_FIELDS = ('format', 'owner', 'scope', 'context', 'fence', 'policy', 'query_text',
               'query_digest', 'limit', 'entries', 'paths', 'incomplete')
PATH_FIELDS = ('seed_claim', 'seed_score', 'seed_supports', 'edge_type', 'source_endpoint', 'target_endpoint', 'neighbor_claim')


class RecallGraph(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = patch('genome.engine.time.time', return_value=NOW); self.clock.start()
        self.e = Engine(Path(self.tmp.name)/'fictional.sqlite', mode='subject-aware')
        self.count = 0

    def tearDown(self):
        self.e.close(); self.clock.stop(); self.tmp.cleanup()

    def learn(self, value, **extra):
        self.count += 1
        args = dict(owner='Ada', scope='work', episode=str(self.count), subject='Ada', speaker='Ada',
                    origin='direct', quote_speaker=None, semantics='historical', observed_at=NOW)
        args.update(extra)
        sid = self.e.add_subject_source(value=value, **args)
        task = self.e.request(request='fictional graph', owner=args['owner'], scope=args['scope'], sources=[sid])
        self.e.publish(self.e.dispatch(task)); self.e.pump()
        with closing(sqlite3.connect(self.e.path)) as db:
            claim = db.execute('SELECT id FROM memory WHERE value=? AND owner=? AND scope=?',
                (value, args['owner'], args['scope'])).fetchone()
        return sid, None if claim is None else claim[0]

    def select(self, text='cobalt', **extra):
        args = dict(owner='Ada', scope='work', context={}, query=QuerySpec(text, policy=POLICY))
        args.update(extra)
        return self.e.select_relevant_recall(**args)

    def linked(self, **seed_extra):
        a, ca = self.learn('Prefer cobalt ceramics', **seed_extra)
        a2, _ = self.learn('Prefer cobalt ceramics')
        b, cb = self.learn('Prefer amber pottery', contradiction=a)
        b2, _ = self.learn('Prefer amber pottery')
        c, cc = self.learn('Prefer indigo glass', supersedes=b)
        return (a, a2, b, b2, c), (ca, cb, cc)

    def test_G01_one_projected_hop_reverse_direction_and_no_chaining(self):
        sources, claims = self.linked()
        packet = self.select()
        self.assertIs(type(packet), contracts.RelatedRecall)
        self.assertEqual([entry[0] for entry in packet.entries], list(claims[:2]))
        self.assertIsNone(packet.paths[0])
        path = packet.paths[1]
        self.assertEqual(path.seed_claim, ('claim', 'Ada', 'work', claims[0]))
        self.assertEqual(path.neighbor_claim, ('claim', 'Ada', 'work', claims[1]))
        self.assertEqual(path.source_endpoint, ('source', 'Ada', 'work', sources[2], 1))
        self.assertEqual(path.target_endpoint, ('source', 'Ada', 'work', sources[0], 1))
        self.assertEqual(path.edge_type, 'contradiction')
        self.assertEqual(path.seed_supports, packet.entries[0][1])
        delivered = self.e.deliver_relevant_recall(packet)
        self.assertEqual(delivered[1]['retrieval'], dict(policy=POLICY, score=1, reason='explicit-related',
            path=dict(seed_claim_id=claims[0], edge_type='contradiction', source_id=sources[2], source_revision=1,
                      target_id=sources[0], target_revision=1), incomplete=False))
        self.assertNotIn(claims[2], [entry[0] for entry in packet.entries])
        reverse = self.select('amber')
        self.assertEqual(reverse.entries[0][0], claims[1])
        self.assertEqual(set(entry[0] for entry in reverse.entries[1:]), {claims[0], claims[2]})
        self.assertEqual(self.select('missing').entries, ())
        lexical = self.e.select_relevant_recall(owner='Ada', scope='work', context={}, query=QuerySpec('cobalt'))
        self.assertIs(type(lexical), contracts.RelevantRecall)
        self.assertEqual([row[0] for row in lexical.entries], [claims[0]])
        with self.assertRaises(Invalid):
            self.e.deliver_relevant_recall(replace(lexical, policy=POLICY))

    def test_G02_auxiliary_root_lifecycle_and_fresh_alternative_support(self):
        for operation in ('forget', 'restrict', 'correct', 'expire'):
            with self.subTest(operation=operation):
                # A separate fresh fixture per mutation preserves independent expectations.
                self.e.close()
                self.e = Engine(Path(self.tmp.name)/(operation+'.sqlite'), mode='subject-aware')
                sources, claims = self.linked(**({'expiry': NOW+50} if operation == 'expire' else {}))
                old = self.select()
                if operation == 'forget': self.e.forget(sources[0])
                elif operation == 'restrict': self.e.restrict(sources[0], ('result', 'reflect'))
                elif operation == 'correct':
                    self.e.correct_subject_source(sources[0], 'Prefer cobalt repaired', subject='Ada', speaker='Ada', origin='direct', quote_speaker=None)
                clock = NOW+51 if operation == 'expire' else NOW
                with patch('genome.engine.time.time', return_value=clock):
                    with self.assertRaises(Stale): self.e.deliver_relevant_recall(old)
                    fresh = self.select()
                    self.assertEqual([entry[0] for entry in fresh.entries], [claims[0]])
                    self.assertEqual(len(fresh.entries[0][1]), 1)
                    self.e.deliver_relevant_recall(fresh)

    def test_path_only_change_stales_even_with_identical_entries_and_fence(self):
        sources, _ = self.linked()
        old = self.select(); fence = self.e.fence
        with closing(sqlite3.connect(self.e.path)) as db:
            db.execute('UPDATE sources SET contradiction=? WHERE id=?', (sources[1]+':1', sources[2])); db.commit()
        fresh = self.select()
        self.assertEqual(old.entries, fresh.entries)
        self.assertNotEqual(old.paths, fresh.paths)
        self.assertEqual(self.e.fence, fence)
        with self.assertRaises(Stale): self.e.deliver_relevant_recall(old)
        self.e.deliver_relevant_recall(fresh)
        self.e.close(); self.e = Engine(self.e.path, mode='subject-aware')
        with self.assertRaises(Stale): self.e.deliver_relevant_recall(fresh)

    def test_excluded_malformed_links_do_not_influence_packet_but_admitted_fail_closed(self):
        sources, _ = self.linked()
        excluded, _ = self.learn('Prefer excluded cobalt', conditions={'room': 'private'})
        denied, _ = self.learn('Prefer denied cobalt', uses=('result', 'reflect'))
        other, _ = self.learn('Prefer other cobalt', scope='other')
        packet = self.select(); delivered = self.e.deliver_relevant_recall(packet)
        with closing(sqlite3.connect(self.e.path)) as db:
            for sid in (excluded, denied, other): db.execute('UPDATE sources SET contradiction=? WHERE id=?', ('not-a-link', sid))
            db.commit()
        self.assertEqual(self.select(), packet)
        self.assertEqual(self.e.deliver_relevant_recall(packet), delivered)
        with closing(sqlite3.connect(self.e.path)) as db:
            db.execute('UPDATE sources SET contradiction=? WHERE id=?', ('not-a-link', sources[2])); db.commit()
        with self.assertRaises(Unavailable): self.select()
        with self.assertRaises(Unavailable): self.e.deliver_relevant_recall(packet)

    def test_related_classes_required_fields_identity_and_native_immutability(self):
        for name, fields in (('RelatedRecall', ROOT_FIELDS), ('RelatedPath', PATH_FIELDS)):
            cls = getattr(contracts, name)
            values = {field: object() for field in fields}
            value = cls(**values)
            self.assertEqual(set(vars(value)), set(fields))
            for field, item in values.items(): self.assertIs(getattr(value, field), item)
            for field in fields:
                reduced = dict(values); reduced.pop(field)
                with self.assertRaises(Invalid): cls(**reduced)
            with self.assertRaises(Invalid): cls(**values, unexpected=1)
            with self.assertRaises(FrozenInstanceError): setattr(value, fields[0], 1)

    def test_full_support_parser_and_path_coherence_preflight_before_transaction(self):
        self.linked(); packet = self.select()
        def forged(**changes):
            value = object.__new__(type(packet))
            for key, item in {**vars(packet), **changes}.items(): object.__setattr__(value, key, item)
            return value
        path = packet.paths[1]
        badpath = replace(path, seed_score=2)
        badreport = list(packet.entries[1][1][0]); badreport[4] = 'not-json'
        badentries = list(packet.entries); badentries[1] = (badentries[1][0], (tuple(badreport),), 1)
        badseed = list(packet.entries[0][1][0]); badseed[4] = 'not-json'
        seedentries = list(packet.entries); seedentries[0] = (seedentries[0][0], (tuple(badseed),), 1)
        seedpath = replace(path, seed_supports=seedentries[0][1])
        for value in (forged(unexpected=1), forged(paths=(None, badpath)), forged(entries=tuple(badentries)),
                      forged(entries=tuple(seedentries), paths=(None, seedpath)), forged(incomplete=1), forged(paths=()),
                      forged(context=[]), forged(entries=tuple(reversed(packet.entries)), paths=tuple(reversed(packet.paths)))):
            with self.subTest(value=repr(value)), patch.object(self.e, '_transaction', side_effect=AssertionError('entered transaction')):
                with self.assertRaises(Invalid): self.e.deliver_relevant_recall(value)
        with patch.object(self.e, '_transaction', side_effect=AssertionError('entered transaction')):
            with self.assertRaises(Invalid): self.select(query=QuerySpec('!!!', policy=POLICY))
            with self.assertRaises(Invalid): self.select(limit=True)

    def test_G03_private_phase_caps_cycles_and_dedup(self):
        graph = importlib.import_module('genome.recall_graph')
        def inputs(size, all_direct=False, dense=False):
            eligible, links = [], []
            for i in range(size):
                sid = f'{i+1:032x}'; cid = hashlib.sha256(str(i).encode()).hexdigest()
                support = ((sid, 1, 'cluster', '[]', '{}', 'f'*32),)
                eligible.append((cid, support, 'needle '+str(i) if all_direct or i==0 else 'other '+str(i)))
                prior = f'{i:032x}:1' if dense and i else None
                root = f'{1:032x}:1' if i and (not dense or i>1) else None
                links.append((sid, 1, prior, root))
            return tuple(eligible), tuple(links)
        claims, links = inputs(40)
        union = graph.rank_related(eligible=claims, links=links, runs=('needle',), owner='Ada', scope='work', limit=5)
        self.assertEqual((len(union.retained_seed_ids), len(union.retained_edges), len(union.ordered_candidate_ids)), (1,39,40))
        self.assertTrue(union.incomplete)
        self.assertEqual(len(union.selected_entries), 5)
        claims, _ = inputs(40, all_direct=True)
        direct = graph.rank_related(eligible=claims, links=(), runs=('needle',), owner='Ada', scope='work', limit=5)
        self.assertEqual((len(direct.retained_seed_ids), len(direct.retained_edges), len(direct.ordered_candidate_ids)), (32,0,32))
        self.assertTrue(direct.incomplete)
        claims, links = inputs(70, dense=True)
        edges = graph.rank_related(eligible=claims, links=links, runs=('needle',), owner='Ada', scope='work', limit=5)
        expected = sorted((sid,rev,kind,*target.rsplit(':',1)) for sid,rev,sup,con in links
                          for kind,target in (('supersedes',sup),('contradiction',con)) if target)
        expected = tuple((sid,rev,kind,target,int(target_rev)) for sid,rev,kind,target,target_rev in expected[:64])
        self.assertEqual(edges.retained_edges, expected)
        self.assertTrue(edges.incomplete)
        self.assertEqual(len({entry[0] for entry in edges.selected_entries}), len(edges.selected_entries))

    def test_ordinary_owner_scope_string_subclasses_roundtrip_with_neighbor(self):
        class Text(str): pass
        self.linked()
        expected = self.e.deliver_relevant_recall(self.select())
        for owner, scope in ((Text('Ada'), 'work'), ('Ada', Text('work')), (Text('Ada'), Text('work'))):
            with self.subTest(owner_type=type(owner).__name__, scope_type=type(scope).__name__):
                packet = self.select(owner=owner, scope=scope)
                self.assertTrue(any(path is not None for path in packet.paths))
                self.assertEqual((packet.owner, packet.scope), (owner, scope))
                self.assertEqual(self.e.deliver_relevant_recall(packet), expected)
