"""Constructor monkeypatch probes run in a disposable CPython slot state."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from unittest.mock import patch
from genome import recall_context as context, recall_view as view
from test_recall_context_cases import fictional, learn, select


with fictional() as engine:
    learn(engine, 'unrelated')
    if sys.argv[1] == 'private':
        def constructor(cls, *args, **kwargs):
            raise RuntimeError('fictional constructor override')
        for cls in (context.ValidationContext, context.DeferredReport):
            with patch.object(cls, '__new__', staticmethod(constructor)):
                assert context.enter(engine, 'Ada', 'work') is None
                assert select(engine, 'needle').entries == ()
    elif sys.argv[1] == 'bad-restore':
        cls = context.ValidationContext
        assert '__new__' not in vars(cls)
        inherited = cls.__new__
        cls.__new__ = staticmethod(lambda kind, *args, **kwargs: object.__new__(kind))
        cls.__new__ = inherited  # Deliberately NOT delattr: raw ownership has changed.
        assert '__new__' in vars(cls)
        assert context.enter(engine, 'Ada', 'work') is None
        assert select(engine, 'needle').entries == ()
    else:
        original = view._Rows
        class Replacement(original):
            pass
        with patch.object(view, '_Rows', Replacement):
            assert not context._STOCK.matches(engine)
        for cls in (view._Rows, view.ScopedRecallRows):
            for name in ('__new__', '__getattribute__'):
                prior = getattr(cls, name)
                def delegate(*args, _prior=prior, **kwargs):
                    return _prior(*args, **kwargs)
                with patch.object(cls, name, delegate):
                    assert not context._STOCK.matches(engine)
        prior = view._Rows.fetchall
        with patch.object(view._Rows, 'fetchall', lambda rows: prior(rows)):
            assert not context._STOCK.matches(engine)
print('constructor assertions passed')
