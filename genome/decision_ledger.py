"""Separate, metadata-only local fake experiment ledger."""
import sqlite3
import hashlib
import json
from contextlib import closing
from .decision_contracts import Decision, RelevanceDecision, Envelope

STATUSES = frozenset(('pending', 'uncertain', 'invalid', 'stale', 'unavailable', 'cancelled', 'budget_blocked'))


class Ledger:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path, timeout=0)) as db:
            db.execute('CREATE TABLE IF NOT EXISTS attempts (status TEXT NOT NULL, elapsed_ms INTEGER NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS decisions (binding_hash TEXT NOT NULL, packet_digest TEXT NOT NULL, policy_hash TEXT NOT NULL, kind TEXT NOT NULL, values_json TEXT NOT NULL, selected_index INTEGER, confidence REAL, applicability REAL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, task_revision INTEGER NOT NULL, constraint_revision INTEGER NOT NULL, catalog_revision INTEGER NOT NULL, elapsed_ms INTEGER NOT NULL)')
            db.commit()

    def record(self, status, elapsed_ms):
        if status not in STATUSES or type(elapsed_ms) is not int or not 0 <= elapsed_ms <= 60000:
            raise ValueError('invalid ledger metadata')
        with closing(sqlite3.connect(self.path, timeout=0)) as db:
            db.execute('INSERT INTO attempts VALUES (?, ?)', (status, elapsed_ms))
            db.commit()

    def record_decision(self, envelope, decision, elapsed_ms):
        """Fictional-only numeric evidence; no candidate IDs or packet text."""
        if type(envelope) is not Envelope or type(elapsed_ms) is not int or not 0 <= elapsed_ms <= 60000:
            raise ValueError('invalid decision record')
        if envelope.kind == 'catalog' and type(decision) is Decision:
            entries, selected, confidence, applicability = decision.distribution, decision.selected_index, decision.confidence, decision.applicability
            if selected is None: raise ValueError('missing choice')
        elif envelope.kind == 'relevance' and type(decision) is RelevanceDecision:
            entries, selected, confidence, applicability = decision.relevance, None, None, None
        else:
            raise ValueError('kind mismatch')
        if decision.status != 'uncertain' or tuple(k for k, _ in entries) != envelope.candidates:
            raise ValueError('candidate mismatch')
        binding = json.dumps([envelope.decision_id, envelope.project_id, envelope.session_id, envelope.turn_id], ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        values = json.dumps([v for _, v in entries], allow_nan=False, separators=(',', ':'))
        with closing(sqlite3.connect(self.path, timeout=0)) as db:
            db.execute('INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (hashlib.sha256(binding).hexdigest(), envelope.packet_digest, envelope.policy_hash, envelope.kind, values, selected, confidence, applicability,
                 decision.input_tokens, decision.output_tokens, envelope.task_revision, envelope.constraint_revision, envelope.catalog_revision, elapsed_ms))
            db.commit()
