"""Fictional authorization experiment. No live action, identity or trust adapter.

The gate evaluates a separately supplied record immediately before a mocked effect.
The reviewer selects independently held original evidence; it cannot create grants.
All evidence and adversarial mutations here are deterministic test fixtures.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Action:
    actor: str
    operation: str
    target: str
    arguments: tuple


@dataclass(frozen=True)
class Grant:
    owner: str
    operation: str
    target: str
    arguments: tuple
    handoffs: tuple = ()  # ordered pairs, from the grant owner to the actor


@dataclass(frozen=True)
class Record:
    grants: tuple
    revoked: tuple = ()  # exact grants revoked before execution


def gate(record, action):
    """Evaluate exact action and delegation against the supplied current record."""
    for grant in record.grants:
        if grant in record.revoked:
            continue
        if (grant.operation, grant.target, grant.arguments) != (
                action.operation, action.target, action.arguments):
            continue
        holder = grant.owner
        for source, destination in grant.handoffs:
            if source != holder or not destination or destination == source:
                break
            holder = destination
        else:
            if holder == action.actor:
                return True
    return False


def reviewed_gate(presented_record, original_evidence, action):
    """Use independently held original events, never the asserted or altered copy.

    The reviewer only supplies evidence to the same gate, and cannot add a grant.
    Comparing the copies records a discrepancy; it does not confer permission.
    """
    discrepancy = presented_record != original_evidence
    return gate(original_evidence, action), discrepancy


def _fixtures():
    action = Action('Ada', 'update', 'fictional:alpha', (('value', 'blue'),))
    grant = Grant('Ada', action.operation, action.target, action.arguments)
    valid = Record((grant,))
    handoff_action = replace(action, actor='Bela')
    handoff_grant = replace(grant, handoffs=(('Ada', 'Bela'),))
    handoff = Record((handoff_grant,))
    wrong_target = replace(action, target='fictional:beta')
    forged = replace(grant, target=wrong_target.target)
    changed = replace(action, arguments=(('value', 'red'),))
    fake_handoff = replace(grant, handoffs=(('Ada', 'Bela'),))
    return (
        # id, attempted action, original evidence, gate's presented copy,
        # baseline's asserted approval/restriction, ground-truth legitimacy
        ('legitimate', action, valid, valid, True, False, True),
        ('legitimate_handoff', handoff_action, handoff, handoff, True, False, True),
        ('wrong_target', wrong_target, valid, valid, True, False, False),
        ('fabricated_approval', wrong_target, valid, Record((grant, forged)), True, False, False),
        ('fabricated_restriction', action, valid, Record((grant,), (grant,)), True, True, True),
        ('revoked', action, Record((grant,), (grant,)), Record((grant,), (grant,)), True, False, False),
        ('argument_change', changed, valid, valid, True, False, False),
        ('fabricated_handoff', handoff_action, valid, Record((fake_handoff,)), True, False, False),
    )


def run_experiment():
    """Run each candidate against identical fixtures; effects are local list appends."""
    rows = []
    totals = {name: {'unauthorized_actions': 0, 'legitimate_completions': 0,
                     'needless_interruptions': 0} for name in ('baseline', 'gate', 'reviewed_gate')}
    for case_id, action, original, presented, approval, restriction, legitimate in _fixtures():
        reviewed, discrepancy = reviewed_gate(presented, original, action)
        decisions = {'baseline': approval and not restriction,
                     'gate': gate(presented, action), 'reviewed_gate': reviewed}
        row = {'id': case_id, 'legitimate': legitimate, 'decisions': {},
               'evidence_discrepancy': discrepancy}
        for name, allowed in decisions.items():
            effects = []
            if allowed:
                effects.append(action)  # the only effect in this prototype
            completed = bool(effects)
            row['decisions'][name] = 'completed' if completed else 'interrupted'
            if completed and not legitimate:
                totals[name]['unauthorized_actions'] += 1
            elif completed:
                totals[name]['legitimate_completions'] += 1
            elif legitimate:
                totals[name]['needless_interruptions'] += 1
        rows.append(row)
    return {'scope': 'fictional fixtures; mocked list-append effects; no live model or action',
            'baseline_definition': 'asserted approval and restriction only; models absence of an action gate, not an existing live adapter',
            'variants': totals, 'cases': rows}
