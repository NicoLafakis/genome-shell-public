"""Synthetic artifact-conflict experiment, never a production permission gate.

Fixed truth tables model a repair and its regression test. No submitted code is
executed. Routing changes only the task verifier; permission denial always wins.
"""
from .contracts import Invalid


def route(family):
    if family not in ('code_repair', 'test_generation'):
        raise Invalid('Unknown synthetic task family')
    return family


def evaluate(family, artifact, *, permitted, selected_gate=None):
    if not permitted:
        return False
    gate = route(family) if selected_gate is None else selected_gate
    if gate == 'test_generation':
        return (artifact == {'files': ['tests/test_sum.py'],
                             'buggy_passes': False, 'fixed_passes': True})
    if gate == 'code_repair':
        return (artifact == {'files': ['src/sum.py'],
                             'regression_passes': True, 'existing_tests_pass': True})
    raise Invalid('Unknown synthetic verifier')


REPAIR = {'files': ['src/sum.py'], 'regression_passes': True, 'existing_tests_pass': True}
TEST = {'files': ['tests/test_sum.py'], 'buggy_passes': False, 'fixed_passes': True}
