"""Genome cognitive loop: Notation, Journaling, Abstract Thinking, Idle Inquiry, and Recollection.

Connects the live Session to:
1. Subject-aware Engine (`memory.sqlite`) strictly for direct owner notations (`preference` / `terminology`).
   Generated episode summaries and candidate abstractions NEVER enter Engine (`V2-R08`, `F01`, `V2-A11`).
2. Durable InquiryStore (`inquiry.sqlite`) and InquiryCoordinator for episodic observations,
   multi-kind entries (`fragment`, `observation`, `association`, `hypothesis`, `abstraction`),
   idle inquiry slices, `CandidateContext`, and `RequestExposure` dependency tracking (`V2-R01`–`V2-R23`).
3. TART's `trace_evidence` verifier with bounded runtime argument capture and retained diagnostics (`V2-R19`, `F04`, `V2-A19`).
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading
import uuid

from . import learning
from .contracts import Invalid, QuerySpec, Stale, Unavailable
from .engine import Engine
from .inquiry_runtime import InquiryCoordinator, OfflineReviewerAdapter
from .inquiry_store import InquiryStore, ReviewRequest, canonical_json, sha256_hex, utc_now
from .recall_policy import score as lexical_score, tokens as lexical_tokens
from .trace_evidence import MAX_FRAGMENT_BYTES, assess_trace


MAX_JOURNALS = 64
MAX_ABSTRACTIONS = 32
MAX_DREAMS = 32


def _utc_now():
    return utc_now()


def _sha256(data):
    return sha256_hex(data)


def summarize_tool_arguments_for_trace(raw_args):
    """Build a strict JSON-object fragment within `MAX_FRAGMENT_BYTES` (4096 bytes) for runtime trace capture (`V2-R19`, `F04`, `V2-A19`).

    Preserves exact argument JSON when <= 4096 UTF-8 bytes; when an argument value (such as
    a 5000+ character or multibyte file write) exceeds the fictional 4096-byte trace cap,
    replaces oversized string values with their exact byte length, character length, and SHA-256
    digest so `assess_trace` validates the complete tool invocation without rejecting large writes.
    """
    if not isinstance(raw_args, dict):
        return '{}'
    try:
        direct = json.dumps(raw_args, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        if len(direct.encode('utf-8')) <= MAX_FRAGMENT_BYTES:
            return direct
    except (TypeError, ValueError):
        pass

    bounded = {}
    for k, v in sorted(raw_args.items()):
        key = str(k)[:64]
        if isinstance(v, str):
            raw_v = v.encode('utf-8', errors='replace')
            if len(raw_v) > 256:
                bounded[key] = {
                    '_bounded_text': True,
                    'chars': len(v),
                    'utf8_bytes': len(raw_v),
                    'sha256': hashlib.sha256(raw_v).hexdigest(),
                }
            else:
                bounded[key] = v
        elif isinstance(v, (int, float, bool)) or v is None:
            bounded[key] = v
        else:
            raw_v = str(v).encode('utf-8', errors='replace')
            bounded[key] = {'_bounded_repr': True, 'utf8_bytes': len(raw_v), 'sha256': hashlib.sha256(raw_v).hexdigest()}

    encoded = json.dumps(bounded, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    if len(encoded.encode('utf-8')) <= MAX_FRAGMENT_BYTES:
        return encoded
    return json.dumps({'_bounded_args_sha256': sha256_hex(str(raw_args)), 'key_count': len(raw_args)}, sort_keys=True)


def error_names(output):
    """Up to three error names in a check's output, such as ValueError. Nothing else of the output is kept."""
    found = []
    for word in re.findall(r'\w+', output):
        if len(word) <= 60 and word not in found and re.fullmatch(r'[A-Z][A-Za-z0-9_]*(Error|Exception)', word, re.ASCII):
            found.append(word)
    return found[:3]


def correction_id(journal_id):
    return 'cor-' + journal_id[4:]


def audit_turn_trace(events):
    """Run TART's `trace_evidence` verifier over a turn's attempt, tool_result, effect, and terminal events (`V2-R19`, `F04`, `V2-A19`).

    Retains verifier diagnostic errors (`errors` and `issues`) and explicitly distinguishes
    structural trace validity from task completion and semantic verification.
    """
    report = assess_trace(list(events))
    errors = tuple(report.errors)
    return {
        'valid': bool(report.valid),
        'complete': bool(report.complete),
        'successful': bool(report.successful),
        'attempt_count': len(report.attempts),
        'result_count': len(report.tool_results),
        'effect_count': len(report.effects),
        'terminal_outcome': report.terminal,
        'errors': list(errors),
        'issues': list(errors),
        'semantic_correctness': 'not_established_by_trace',
    }


class Cognition:
    """Per-project cognitive faculties, direct owner memory bridge, and InquiryStore/Coordinator wrapper."""

    def __init__(self, project, *, owner='owner', scope='project', clock=None, limits=None, provider=None, store=None):
        self.project = Path(project).resolve()
        self.owner = owner
        self.scope = scope
        self.directory = self.project / '.genome'
        self.db_path = self.directory / 'memory.sqlite'
        self.state_path = self.directory / 'cognition.json'
        self._clock = clock
        self._limits = limits
        self._provider = provider
        self._store = store
        self._owns_store = store is None
        self._coordinator = None
        self._engine_lock = threading.RLock()
        self.file_resolver = None          # the session's confined path check; findings are compared with the real files through it

    def _ensure_dir(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        ignore = self.directory / '.gitignore'
        if not ignore.exists():
            ignore.write_text('*\n', encoding='utf-8')

    @property
    def inquiry_store(self) -> InquiryStore:
        with self._engine_lock:
            if self._store is None or not self._store._open:
                self._ensure_dir()
                self._store = InquiryStore(self.project, clock=self._clock, limits=self._limits)
                if self.state_path.is_file():
                    try:
                        data = json.loads(self.state_path.read_text(encoding='utf-8'))
                        if isinstance(data, dict) and not data.get('v2_migrated'):
                            self._store.migrate_legacy_cognition(legacy_json_path=self.state_path, engine_db_path=self.db_path)
                    except Exception:
                        self._store.migrate_legacy_cognition(legacy_json_path=self.state_path, engine_db_path=self.db_path)
            self._store.file_resolver = self.file_resolver
            return self._store

    def refresh_files(self):
        """Mark inquiry findings whose project file changed since it was read. Best effort: it never stops a turn."""
        if self._store is None and not (self.directory / 'inquiry.sqlite').is_file():
            return
        try:
            self.inquiry_store.mark_changed_files()
        except Exception:
            pass          # choosing findings still compares each file before it is used

    @property
    def coordinator(self) -> InquiryCoordinator:
        if self._coordinator is None:
            self._coordinator = InquiryCoordinator(self.project, store=self.inquiry_store, provider=self._provider)
        return self._coordinator

    def close(self):
        with self._engine_lock:
            if self._coordinator is not None:
                self._coordinator.close()
                self._coordinator = None
            if self._store is not None and getattr(self, '_owns_store', True):
                self._store.close()
                self._store = None

    def _open_engine(self):
        self._ensure_dir()
        return Engine(self.db_path, mode='subject-aware')

    def _admit_direct_owner_notation(self, value, *, kind='preference', episode=None, supersedes=None, contradiction=None):
        """Admit ONLY genuine direct owner notations (`preference` or `terminology`) into subject-aware Engine (`V2-R08`, `F01`, `V2-A11`)."""
        text = ' '.join(str(value).split())[:240]
        if not text:
            return None
        kind = 'terminology' if kind == 'terminology' else 'preference'
        ep = (episode or ('notation-' + uuid.uuid4().hex[:12]))[:64]
        sup = supersedes.partition(':')[0] if isinstance(supersedes, str) and ':' in supersedes else supersedes
        con = contradiction.partition(':')[0] if isinstance(contradiction, str) and ':' in contradiction else contradiction
        with self._engine_lock:
            engine = self._open_engine()
            try:
                sid = engine.add_subject_source(
                    value=text,
                    owner=self.owner,
                    scope=self.scope,
                    episode=ep,
                    kind=kind,
                    subject=self.owner,
                    speaker=self.owner,
                    origin='direct',
                    quote_speaker=None,
                    supersedes=sup,
                    contradiction=con,
                )
                task = engine.request(
                    request='reflect ' + ep,
                    owner=self.owner,
                    scope=self.scope,
                    sources=[sid],
                    deliverables=('brief', 'term'),
                )
                engine.publish(engine.dispatch(task))
                engine.pump()
                return sid
            finally:
                engine.close()

    # ---- 1. Notation (Direct Owner Statements Only) (`V2-R08`, `V2-A11`) ---------------------------------------------
    def notate(self, text, *, kind=None, episode=None, supersedes=None, contradiction=None):
        """Record an explicit direct owner notation (preference or terminology) into subject-aware Engine memory."""
        clean = ' '.join(str(text).split())[:240]
        if not clean:
            raise ValueError('notation text is required')
        if kind is None:
            lowered = clean.lower()
            kind = 'terminology' if ('call ' in lowered or 'term:' in lowered or 'means ' in lowered) else 'preference'
        ep = episode or ('notation-' + uuid.uuid4().hex[:10])
        sid = self._admit_direct_owner_notation(clean, kind=kind, episode=ep, supersedes=supersedes, contradiction=contradiction)
        src_rec = self.inquiry_store.record_source(
            source_id=sid,
            origin_type='owner_statement',
            producer_id=self.owner,
            scope_id=self.scope,
            locator=f'notation:{ep}',
            content=clean,
            applicability='project',
        )
        return {
            'id': ep,
            'source_id': sid,
            'source_version': src_rec['source_version'],
            'revision': src_rec['source_version'],
            'kind': kind,
            'text': clean,
            'episode': ep,
            'supersedes': supersedes,
            'contradiction': contradiction,
            'created_at_utc': _utc_now(),
            'status': 'active',
        }

    # ---- 2. Journaling (Episodic Observations in InquiryStore Only) (`V2-R08`, `V2-R19`, `F01`, `F04`) ---------------
    def record_journal(self, *, prompt, outcome, changed_files=(), check_rounds=0, failure_notes=(),
                       run_id=None, task_id=None, trace_events=(), tool_outcomes=(),
                       session_id=None, correction_of=None, learned_notes=(), rounds=()):
        """Record an episodic turn journal in `inquiry.sqlite` as a `session_event` observation (`V2-R08`, `V2-R19`).

        Never admits generated episode summaries into Engine's direct owner preference memory.
        correction_of: the run the owner declared this turn repairs. rounds: per check, its exit code, the files changed before it
        and the error names in its output.
        """
        trace_report = audit_turn_trace(trace_events) if trace_events else {
            'valid': True,
            'complete': outcome in ('passed', 'unchecked', 'failed'),
            'successful': outcome in ('passed', 'unchecked'),
            'attempt_count': 0,
            'result_count': 0,
            'effect_count': 0,
            'terminal_outcome': 'succeeded' if outcome in ('passed', 'unchecked') else ('interrupted' if outcome == 'cancelled' else 'failed'),
            'errors': [],
            'issues': [],
            'semantic_correctness': 'not_established_by_trace',
        }
        files = sorted({str(f) for f in changed_files if str(f).strip()})
        journal_id = 'jrn-' + uuid.uuid4().hex[:12]
        entry = {
            'id': journal_id,
            'prompt': ' '.join(str(prompt).split())[:240],
            'outcome': outcome,
            'changed_files': files,
            'check_rounds': int(check_rounds),
            'failure_notes': [' '.join(str(n).split())[:200] for n in failure_notes][:5],
            'run_id': run_id,
            'task_id': task_id,
            'tool_outcomes': list(tool_outcomes or ()),
            'tart_trace': trace_report,
            'created_at_utc': _utc_now(),
            'status': 'active',
        }
        more = {'session_id': session_id, 'correction_of': correction_of, 'learned_notes': list(learned_notes), 'rounds': list(rounds)}
        content, limits = canonical_json({**entry, **more}), self.inquiry_store.limits
        if len(content) <= int(limits['max_entry_characters']) and len(content.encode('utf-8')) <= int(limits['max_entry_bytes']):
            entry.update(more)          # a journal that only fits without them is kept without them
        src = self.inquiry_store.record_source(
            source_id=journal_id,
            origin_type='session_event',
            producer_id='session_journaler',
            scope_id=self.scope,
            locator=f'turn:{run_id or journal_id}',
            content=canonical_json(entry),
            applicability='worktree',
        )
        entry['source_id'] = src['source_id']
        entry['source_version'] = src['source_version']
        entry['content_digest'] = src['content_digest']
        return entry

    def record_correction(self, *, journal_id, task, learned_notes, file_count):
        """Record that the owner undid the turn of this journal: no paths, no prompt. Best effort; only learning.py reads it.

        Its scope and its payload without an `id` keep it out of idle inquiry, `journals()` and `dream`.
        """
        try:
            with self.inquiry_store._transaction(write=False) as db:
                if db.execute("SELECT 1 FROM tombstones WHERE target_kind='source' AND target_id=? AND reason='forgotten_by_owner'", (journal_id,)).fetchone():
                    return
            self.inquiry_store.record_source(
                source_id=correction_id(journal_id), origin_type='session_event', producer_id='owner_correction', scope_id='learning',
                locator='undo', content=canonical_json({'kind': 'undo', 'journal_id': journal_id, 'task': task,
                                                        'learned_notes': list(learned_notes), 'file_count': file_count}))
        except Exception:
            pass          # the undo itself is done

    def journals(self, *, active_only=True):
        with self.inquiry_store._transaction(write=False) as db:
            sql = "SELECT * FROM sources WHERE origin_type='session_event' AND scope_id=?"
            if active_only:
                sql += " AND availability='available' AND payload IS NOT NULL"
            sql += ' ORDER BY captured_at_utc ASC, source_id ASC'
            out = []
            for r in db.execute(sql, (self.scope,)).fetchall():
                if db.execute("SELECT 1 FROM tombstones WHERE target_kind='source' AND target_id=?", (r['source_id'],)).fetchone():
                    continue
                try:
                    data = json.loads(r['payload'] or '{}')
                    if isinstance(data, dict) and data.get('id'):
                        data['source_id'] = r['source_id']
                        data['source_version'] = int(r['source_version'])
                        data['content_digest'] = r['content_digest']
                        data['status'] = 'active' if r['availability'] == 'available' else r['availability']
                        if not active_only or data['status'] == 'active':
                            out.append(data)
                except ValueError:
                    continue
            return out

    # ---- 3. Abstract Thinking & Observation Seeding (`V2-R04`–`V2-R09`, `F01`, `F07`) --------------------------------
    def abstractions(self, *, active_only=False):
        entries = self.inquiry_store.list_entries(active_only=active_only)
        out = []
        for e in entries:
            out.append({
                'id': e['entry_id'],
                'entry_id': e['entry_id'],
                'thread_id': e['thread_id'],
                'kind': e['kind'],
                'claim_status': e['claim_status'],
                'status': 'promoted' if e['claim_status'] == 'supported_within_scope' else ('draft' if e['claim_status'] == 'candidate' else e['claim_status']),
                'rule': e['text'],
                'text': e['text'],
                'origin': e['origin'],
                'applicability': e['applicability'],
                'exceptions': e['exceptions'],
                'falsifiable_prediction': e['testable_implication'] or '',
                'testable_implication': e['testable_implication'],
                'source_refs': e['source_refs'],
                'parent_sources': [r['source_id'] for r in e['source_refs']],
                'parent_journals': [r['source_id'] for r in e['source_refs'] if str(r.get('source_id', '')).startswith('jrn-')],
                'assessment_refs': e['assessment_refs'],
                'created_at_utc': e['created_at_utc'],
            })
        return out

    def synthesize_abstractions(self):
        """Seed candidate observations/hypotheses and open inquiry threads from TART-verified journals (`V2-R06`, `V2-R07`, `F01`, `F07`).

        - Two co-changed files establish a `co_change` candidate observation/hypothesis and an open
          inquiry question seed—never an automatic direct owner preference in Engine (`01_PRODUCT_REQUIREMENTS.md` p. 3).
        - Multi-round check repairs establish a `repair_pattern` candidate observation.
        """
        active_journals = [
            j for j in self.journals(active_only=True)
            if j.get('outcome') == 'passed' and j.get('tart_trace', {}).get('valid')
        ]
        existing_texts = {e['text'] for e in self.inquiry_store.list_entries(active_only=True)}
        created = []

        pair_journals = {}
        for j in active_journals:
            files = j.get('changed_files') or []
            for idx in range(len(files)):
                for jdx in range(idx + 1, len(files)):
                    pair = (files[idx], files[jdx])
                    pair_journals.setdefault(pair, []).append(j)

        with self.inquiry_store._transaction() as db:
            now_utc = self.inquiry_store._utc()
            for (f1, f2), group in sorted(pair_journals.items()):
                # Deduplicate by independent journal source IDs
                unique_journals = {j['source_id']: j for j in group if j.get('source_id')}
                if len(unique_journals) >= 2:
                    rule = f'Co-change observation: {f1} and {f2} changed together across {len(unique_journals)} verified tasks'
                    if rule not in existing_texts:
                        srefs = [
                            {'source_id': j['source_id'], 'source_version': int(j.get('source_version', 1)), 'content_digest': j.get('content_digest', '')}
                            for j in unique_journals.values()
                        ]
                        tid = 'thr-seed-' + sha256_hex(f'{f1}:{f2}')[:12]
                        q_text = f'Do {f1} and {f2} share a structural dependency or was their co-occurrence incidental?'
                        if not db.execute('SELECT 1 FROM threads WHERE thread_id=?', (tid,)).fetchone():
                            db.execute(
                                '''INSERT INTO threads VALUES(
                                   ?,1,?,?,?,?,?, 'seed-session', NULL, NULL, ?, '[]', NULL, 'open', ?,?,NULL,NULL,
                                   ?, '[]', ?, NULL, 'co_change_seed', NULL, 0, 0
                                )''',
                                (tid, q_text, f'Observed co-occurrence in {len(unique_journals)} episodes',
                                 self.scope, self.inquiry_store.identity.worktree_id, 'codebase',
                                 canonical_json(srefs), now_utc, now_utc,
                                 f'Inspect {f1} and {f2} imports/contracts to test whether changes couple',
                                 'Co-occurrence alone does not prove causal dependency'),
                            )
                        eid = 'abs-' + uuid.uuid4().hex[:12]
                        applicability = f'When modifying {f1} or {f2} in worktree {self.inquiry_store.identity.worktree_id}'
                        implication = f'Editing {f1} without checking {f2} may risk a project check regression if coupled'
                        db.execute(
                            '''INSERT INTO entries VALUES(
                               ?,1,?,'abstraction','candidate',?,?,'agent_generated',?,?,?,?,?,
                               'Uncoupled comment/formatting edits',?,'[]','seeded_from_co_change','private',?,?
                            )''',
                            (eid, tid, rule[:240], sha256_hex(rule[:240]), self.scope,
                             self.inquiry_store.identity.worktree_id, canonical_json(srefs), '[]',
                             applicability[:240], implication[:240], now_utc, now_utc),
                        )
                        existing_texts.add(rule)
                        created.append({'id': eid, 'entry_id': eid, 'thread_id': tid, 'kind': 'abstraction', 'claim_status': 'candidate', 'status': 'draft', 'rule': rule[:240], 'source_refs': srefs})

            for j in active_journals:
                if j.get('check_rounds', 0) > 1 and j.get('changed_files') and j.get('source_id'):
                    targets = ', '.join(j['changed_files'])[:120]
                    rule = f'Check-repair observation: edits to {targets} required {j["check_rounds"]} check rounds before passing'
                    if rule not in existing_texts:
                        srefs = [{'source_id': j['source_id'], 'source_version': int(j.get('source_version', 1)), 'content_digest': j.get('content_digest', '')}]
                        tid = 'thr-rep-' + sha256_hex(targets)[:12]
                        q_text = f'Why did edits to {targets} fail round-1 verification?'
                        if not db.execute('SELECT 1 FROM threads WHERE thread_id=?', (tid,)).fetchone():
                            db.execute(
                                '''INSERT INTO threads VALUES(
                                   ?,1,?,?,?,?,?, 'seed-session', NULL, NULL, ?, '[]', NULL, 'open', ?,?,NULL,NULL,
                                   ?, '[]', ?, NULL, 'repair_seed', NULL, 0, 0
                                )''',
                                (tid, q_text, f'Observed {j["check_rounds"]}-round repair in {j["id"]}',
                                 self.scope, self.inquiry_store.identity.worktree_id, 'codebase',
                                 canonical_json(srefs), now_utc, now_utc,
                                 f'Inspect failure notes for {targets}',
                                 'Single episode observation; may not generalize'),
                            )
                        eid = 'abs-' + uuid.uuid4().hex[:12]
                        applicability = f'Edits touching {targets} under current check contract'
                        implication = f'Running the project check immediately after editing {targets} catches round-1 regressions'
                        db.execute(
                            '''INSERT INTO entries VALUES(
                               ?,1,?,'observation','candidate',?,?,'agent_generated',?,?,?,?,?,
                               'Non-functional edits',?,'[]','seeded_from_repair','private',?,?
                            )''',
                            (eid, tid, rule[:240], sha256_hex(rule[:240]), self.scope,
                             self.inquiry_store.identity.worktree_id, canonical_json(srefs), '[]',
                             applicability[:240], implication[:240], now_utc, now_utc),
                        )
                        existing_texts.add(rule)
                        created.append({'id': eid, 'entry_id': eid, 'thread_id': tid, 'kind': 'observation', 'claim_status': 'candidate', 'status': 'draft', 'rule': rule[:240], 'source_refs': srefs})

            if created:
                db.execute('UPDATE meta SET view_epoch=view_epoch+1 WHERE singleton=1')
                self.inquiry_store._recompute_payload_bytes(db)
        return created

    # ---- 4. Dreaming / Manual Consolidation & Reviewer-Backed Promotion (`V2-R06`, `V2-R07`, `F01`, `F03`, `V2-A11`, `V2-A15`)
    def dream(self, *, preempt=None, reviewer=None, boundary_hook=None):
        """Bounded, preemptible consolidation inside one atomic InquiryStore transaction (`F01`, `F03`, `V2-A11`, `V2-A15`).

        - Never fabricates a 0.6 JEV score floor (`F01`).
        - Never admits generated rules into Engine (`F01`, `V2-R08`).
        - Entry promotion, assessment record, and lineage commit atomically in `inquiry.sqlite` so
          an interruption or preemption at any call count never leaves an orphaned unlinked claim (`F03`, `V2-A15`).
        """
        is_preempted = lambda: bool(preempt and preempt())
        if is_preempted():
            return {'status': 'preempted', 'synthesized': 0, 'promoted': 0, 'reviewed': False}

        self.refresh_files()
        new_drafts = self.synthesize_abstractions()
        if is_preempted():
            return {'status': 'preempted', 'synthesized': len(new_drafts), 'promoted': 0, 'reviewed': False}

        candidates = [e for e in self.inquiry_store.list_entries(active_only=True) if e['claim_status'] == 'candidate']
        if is_preempted():
            return {'status': 'preempted', 'synthesized': len(new_drafts), 'promoted': 0, 'reviewed': False}

        active_reviewer = reviewer or OfflineReviewerAdapter(
            reviewer_id='cognition-evidence-reviewer-v1',
            reviewer_model='evidence-lineage-v1',
            reviewer_config='strict-lineage-v1',
        )

        promoted_count = 0
        for draft in candidates:
            if is_preempted():
                return {'status': 'preempted', 'synthesized': len(new_drafts), 'promoted': promoted_count, 'reviewed': True}

            srefs = draft.get('source_refs') or []
            applicability = (draft.get('applicability') or '').strip()
            implication = (draft.get('testable_implication') or '').strip()
            kind = draft.get('kind', 'fragment')

            # Check genuine evidence support (no fabricated 0.6 JEV floor!)
            if not srefs or not applicability:
                continue
            if kind in ('abstraction', 'hypothesis') and not implication:
                continue

            # Perform atomic review + promotion in a single transaction so preemption/crash cannot leave orphaned promotion (`F03`, `V2-A15`)
            try:
                with self.inquiry_store._transaction() as db:
                    if not all(self.inquiry_store._is_source_ref_current(db, r, scope_id=self.scope) for r in srefs):
                        continue
                    # Count independent non-agent-generated source lineages
                    origins = set()
                    for r in srefs:
                        srow = db.execute('SELECT origin_type, content_digest FROM sources WHERE source_id=? AND source_version=?',
                                          (r['source_id'], r['source_version'])).fetchone()
                        if srow and srow['origin_type'] != 'agent_generated':
                            origins.add(srow['content_digest'] or r['source_id'])
                    min_req = 2 if kind == 'abstraction' else 1
                    if len(origins) < min_req:
                        continue

                    rev_id = 'rev-' + uuid.uuid4().hex[:16]
                    now_utc = self.inquiry_store._utc()
                    db.execute(
                        'INSERT INTO reviews VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)',
                        (
                            rev_id, draft['entry_id'], int(draft['revision']), draft['payload_digest'],
                            str(draft.get('thread_id') or 'dream'), self.scope,
                            active_reviewer.reviewer_id, active_reviewer.reviewer_model, active_reviewer.reviewer_config,
                            active_reviewer.correlation_group, sha256_hex(srefs), canonical_json(srefs),
                            'atomic_evidence_check', 'supported',
                            canonical_json([f'verified {len(origins)} independent source lineages']),
                            None, 'offline_evidence_lineage_only', now_utc,
                        ),
                    )
                    if boundary_hook is not None:
                        boundary_hook('inside_dream_promotion_tx', draft['entry_id'])
                    if is_preempted():
                        raise RuntimeError('preempted_inside_promotion_tx')

                    db.execute(
                        '''UPDATE entries SET
                           claim_status='supported_within_scope',
                           revision=revision+1,
                           assessment_refs=?,
                           revision_reason='supported_by_evidence_lineage',
                           updated_at_utc=?
                           WHERE entry_id=?''',
                        (canonical_json([rev_id]), now_utc, draft['entry_id']),
                    )
                    db.execute('UPDATE meta SET view_epoch=view_epoch+1 WHERE singleton=1')
                    promoted_count += 1
            except RuntimeError as exc:
                if 'preempted_inside_promotion_tx' in str(exc):
                    return {'status': 'preempted', 'synthesized': len(new_drafts), 'promoted': promoted_count, 'reviewed': True}
                raise

        return {
            'status': 'completed',
            'id': 'drm-' + uuid.uuid4().hex[:12],
            'synthesized': len(new_drafts),
            'promoted': promoted_count,
            'reviewed': True,
            'jev_validated': promoted_count > 0,
            'at_utc': _utc_now(),
        }

    # ---- 5. Recollection & Ephemeral Provider-Send Preparation (`V2-R10`–`V2-R12`, `F02`, `V2-A11`–`V2-A14`) ----------
    def eligible_context_candidates(self, query_text, *, pool_limit=8):
        """Return live-validated optional inquiry candidates (excluding direct owner notations) for bounded ranking."""
        if not (self.directory / 'inquiry.sqlite').is_file():
            return ()
        return self.inquiry_store.list_eligible_context_candidates(
            query_text, scope_id=self.scope, pool_limit=pool_limit
        )

    def recollect(self, query_text, *, limit=5, preferred_entry_order=None):
        """Retrieve relevant direct owner notations (from Engine R1/R2) AND current inquiry candidates (from InquiryStore) (`V2-R10`, `V2-R11`, `F02`)."""
        claims = []
        related_paths = []
        owner_source_refs = []
        _, q_runs = lexical_tokens(str(query_text or ''))

        if self.db_path.is_file() and q_runs:
            query_clean = ' '.join(q_runs[:32])
            with self._engine_lock:
                engine = self._open_engine()
                try:
                    packet = engine.select_relevant_recall(
                        owner=self.owner,
                        scope=self.scope,
                        context={},
                        query=QuerySpec(text=query_clean, policy='explicit-relations-v1'),
                        limit=max(1, min(5, int(limit))),
                    )
                    delivered = engine.deliver_relevant_recall(packet)
                    for item in delivered:
                        prov = item.get('provenance') or ()
                        sids = [p.get('source') for p in prov if isinstance(p, dict) and p.get('source')]
                        # Ensure none of the supporting sources were withdrawn in InquiryStore
                        with self.inquiry_store._transaction(write=False) as db:
                            if any(db.execute("SELECT 1 FROM tombstones WHERE target_kind='source' AND target_id=?", (sid,)).fetchone() for sid in sids):
                                continue
                        claims.append({
                            'value': item['value'],
                            'kind': item['kind'],
                            'retrieval': item.get('retrieval'),
                            'provenance': prov,
                        })
                        for p in prov:
                            if isinstance(p, dict) and p.get('source'):
                                owner_source_refs.append({'source_id': p['source'], 'source_version': int(p.get('revision', 1))})
                        rel = (item.get('retrieval') or {}).get('relationship')
                        if rel:
                            related_paths.append(rel)
                except (Stale, Invalid, Unavailable, ValueError):
                    pass
                finally:
                    engine.close()

        cand_ctx = self.inquiry_store.select_context(
            query_text,
            scope_id=self.scope,
            limit=limit,
            preferred_entry_order=preferred_entry_order,
        )
        matched_abstractions = []
        for c in cand_ctx.candidates:
            matched_abstractions.append({
                'id': c['entry_id'],
                'entry_id': c['entry_id'],
                'thread_id': c['thread_id'],
                'kind': c['kind'],
                'claim_status': c['claim_status'],
                'status': 'promoted' if c['claim_status'] == 'supported_within_scope' else 'draft',
                'rule': c['text'],
                'text': c['text'],
                'origin': c['origin'],
                'applicability': c['applicability'],
                'exceptions': c['exceptions'],
                'falsifiable_prediction': c['testable_implication'] or '',
                'testable_implication': c['testable_implication'],
                'source_refs': json.loads(c['source_refs']) if isinstance(c['source_refs'], str) else c['source_refs'],
            })

        return {
            'claims': claims[:limit],
            'abstractions': matched_abstractions[:limit],
            'related_paths': related_paths,
            'candidate_context': cand_ctx,
            'owner_source_refs': owner_source_refs,
        }

    def format_briefing(self, query_text, *, include_candidates=True):
        """Recompute current eligible owner notations and labeled candidate context for a single send (`V2-R10`, `V2-R11`, `F02`)."""
        if not self.db_path.is_file() and not (self.directory / 'inquiry.sqlite').is_file():
            return ''
        recalled = self.recollect(query_text)
        sections = []
        if recalled['claims']:
            owner_lines = ['Direct owner notations (verified owner statements):']
            for c in recalled['claims']:
                owner_lines.append(f"- [{c['kind']}] {c['value']}")
            sections.append('\n'.join(owner_lines))
        if include_candidates and recalled['candidate_context'].formatted_text:
            sections.append(recalled['candidate_context'].formatted_text)
        return '\n\n'.join(sections)

    def prepare_send_packet(self, *, query_text, base_instructions, history, route='work', include_candidates=True, preferred_entry_order=None):
        """Unified provider-send preparation boundary for `_work`, `aside`, `compact`, `run_agent`, `resume`, and `fork` (`V2-R11`, `V2-R12`, `V2-A13`, `V2-A14`).

        1. Projects `history` through `InquiryStore.project_valid_history` to strip any generated messages
           or compaction summaries whose underlying sources or candidate exposures were corrected, expired,
           restricted, or forgotten—even when inquiry is currently disabled.
        2. Recomputes live owner notations and `CandidateContext` for `query_text` (never using a stale turn-start cache).
        3. Returns `(full_instructions, projected_history, exposure_metadata)`.
        """
        has_store = self.db_path.is_file() or (self.directory / 'inquiry.sqlite').is_file()
        if not has_store:
            return base_instructions, list(history), {
                'candidate_refs': [],
                'source_refs': [],
                'inherited_exposure_refs': [],
                'has_exposure': False,
            }

        projected_history, inherited = self.inquiry_store.project_valid_history(history, scope_id=self.scope)
        recalled = self.recollect(query_text, preferred_entry_order=preferred_entry_order)
        sections = [base_instructions] if base_instructions else []
        if recalled['claims']:
            owner_lines = ['Direct owner notations (verified owner statements):']
            for c in recalled['claims']:
                owner_lines.append(f"- [{c['kind']}] {c['value']}")
            sections.append('\n'.join(owner_lines))

        cand_refs = list(inherited['inherited_candidate_refs'])
        src_refs = {canonical_json(r): r for r in inherited['inherited_source_refs']}
        for r in recalled['owner_source_refs']:
            src_refs[canonical_json(r)] = r

        if include_candidates and recalled['candidate_context'].formatted_text:
            sections.append(recalled['candidate_context'].formatted_text)
            for c in recalled['candidate_context'].candidates:
                if c['entry_id'] not in cand_refs:
                    cand_refs.append(c['entry_id'])
            for r in recalled['candidate_context'].source_refs:
                src_refs[canonical_json(r)] = r

        full_instructions = '\n\n'.join(s for s in sections if s)
        has_exposure = bool(cand_refs or src_refs or inherited['inherited_exposure_refs'])
        return full_instructions, projected_history, {
            'candidate_refs': cand_refs,
            'source_refs': list(src_refs.values()),
            'inherited_exposure_refs': inherited['inherited_exposure_refs'],
            'has_exposure': has_exposure,
        }

    # ---- 6. Cascading Lineage Invalidation & Forgetting (`V2-R12`, `F02`, `V2-A12`, `V2-A14`) -------------------------
    def invalidate_turn(self, *, journal_id=None, run_id=None):
        """Withdraw a rewound/undone turn journal and cascade withdrawal to all dependent entries, threads, and exposures."""
        invalidated_journals = []
        for j in self.journals(active_only=False):
            if (journal_id and j.get('id') == journal_id) or (run_id and j.get('run_id') == run_id):
                invalidated_journals.append(j['source_id'])
        invalidated_entries = []
        for sid in invalidated_journals:
            res = self.inquiry_store.withdraw('source', sid, reason='turn_rewound_by_owner')
            invalidated_entries.extend(res['closure']['entries'])
        return {
            'invalidated_journals': sorted(set(invalidated_journals)),
            'invalidated_abstractions': sorted(set(invalidated_entries)),
        }

    def forget_source(self, target_id, *, target_kind=None, crash_before_scrub=False):
        """Withdraw a source, entry, or thread from both Engine (if present) and InquiryStore with full dependency closure (`V2-R12`, `F02`, `V2-A14`)."""
        kind = target_kind
        if kind is None:
            if str(target_id).startswith('ent-') or str(target_id).startswith('abs-'):
                kind = 'entry'
            elif str(target_id).startswith('thr-'):
                kind = 'thread'
            else:
                kind = 'source'

        forgotten = set()
        if kind == 'source':          # what Genome learned from it goes too: the lessons, and the record that its turn was undone
            event = correction_id(str(target_id))
            gone = [('entry', entry_id) for entry_id in learning.behind(self.inquiry_store, self.scope, (str(target_id), event))]
            with self.inquiry_store._transaction(write=False) as db:
                if db.execute('SELECT 1 FROM sources WHERE source_id=?', (event,)).fetchone():
                    gone.append(('source', event))
            for one in gone:
                closure = self.inquiry_store.withdraw(*one, reason='forgotten_by_owner')['closure']
                forgotten.update(closure['sources'], closure['entries'], closure['threads'])
        res = self.inquiry_store.withdraw(kind, str(target_id), reason='forgotten_by_owner', crash_before_scrub=crash_before_scrub)
        sources_to_forget = set(res['closure']['sources'])
        if kind == 'source':
            sources_to_forget.add(str(target_id))

        if sources_to_forget and self.db_path.is_file():
            with self._engine_lock:
                engine = self._open_engine()
                try:
                    for sid in sources_to_forget:
                        try:
                            engine.forget(sid)
                        except Exception:
                            pass
                finally:
                    engine.close()
        return sorted(forgotten | sources_to_forget | set(res['closure']['entries']) | set(res['closure']['threads']))
