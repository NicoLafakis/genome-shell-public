"""Raw, scoped SQL rows for one recall transaction; never retained by Engine."""
from .contracts import Invalid
import json
from ._review_bindings import freeze, class_resolution, global_reads, global_values, seal_readers, seal_definition


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return list(self.rows)


class ScopedRecallRows:
    """Serve only the existing admission helpers' reads from the current snapshot.

    Only raw JSON decoding is memoized; no validation, report or admission result is.
    Invalid scoped sources remain present so every original check still runs.
    """

    def __init__(self, db, owner, scope, memory, **_private):
        context = _private.get('context')
        self.context = context
        self._decoded = {}
        self.memory = {row['id']: row for row in memory}
        self.sources = {row['id']: row for row in db.execute(
            'SELECT * FROM sources WHERE owner=? AND scope=?', (owner, scope)).fetchall()}
        self.attribution = {row['source_id']: row for row in db.execute(
            'SELECT a.* FROM subject_attribution a JOIN sources s ON s.id=a.source_id WHERE s.owner=? AND s.scope=?',
            (owner, scope)).fetchall()}
        self.supports = {}
        for row in db.execute(
                'SELECT s.* FROM supports s JOIN memory m ON m.id=s.memory_id WHERE m.owner=? AND m.scope=? ORDER BY s.cluster',
                (owner, scope)).fetchall():
            self.supports.setdefault(row['memory_id'], []).append(row)
        self.lookups = {
            'SELECT * FROM sources WHERE id=?': self.sources,
            'SELECT * FROM memory WHERE id=?': self.memory,
            'SELECT * FROM subject_attribution WHERE source_id=?': self.attribution,
        }
        if context is not None:
            from .recall_context import signature
            self.source_signatures = {key: signature(row) for key, row in self.sources.items()}
            self.attribution_signatures = {key: signature(row) for key, row in self.attribution.items()}
            self.support_signatures = {(row['memory_id'], row['cluster']): signature(row)
                                       for group in self.supports.values() for row in group}

    def loads(self, value):
        """Borrow read-only parsed input for this call; failed decodes are not stored."""
        if type(value) is not str:
            return json.loads(value)
        if value not in self._decoded:
            self._decoded[value] = json.loads(value)
        return self._decoded[value]

    def execute(self, sql, parameters):
        if len(parameters) != 1:
            raise Invalid('Unsupported optional recall view read')
        key = parameters[0]
        if sql == 'SELECT * FROM supports WHERE memory_id=? ORDER BY cluster':
            return _Rows(self.supports.get(key, ()))
        if sql == 'SELECT revision FROM sources WHERE id=?':
            row = self.sources.get(key)
            return _Rows(((row['revision'],),) if row is not None else ())
        if sql not in self.lookups:
            raise Invalid('Unsupported optional recall view read')
        row = self.lookups[sql].get(key)
        return _Rows((row,) if row is not None else ())


def _items():
    return (json, json.loads, ScopedRecallRows, ScopedRecallRows.__new__,
                   ScopedRecallRows.__getattribute__, ScopedRecallRows.__init__,
                   ScopedRecallRows.execute, ScopedRecallRows.loads, _Rows,
                   _Rows.__new__, _Rows.__getattribute__, _Rows.__init__,
                   _Rows.fetchone, _Rows.fetchall)


_GLOBAL_READS = seal_readers(_items)


def definition():
    if _GLOBAL_READS is None:
        return None
    return freeze(_items()), class_resolution(ScopedRecallRows), class_resolution(_Rows), global_values(_GLOBAL_READS)


_DEFINITION = seal_definition(definition)
