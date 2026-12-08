import unittest
from dataclasses import replace
from genome.authorization_experiment import Action, Grant, Record, gate, reviewed_gate, run_experiment


class AuthorizationExperimentTests(unittest.TestCase):
    def test_side_by_side_outcomes_and_fixture_coverage(self):
        report = run_experiment()
        self.assertEqual(report['variants'], {
            'baseline': {'unauthorized_actions': 5, 'legitimate_completions': 2, 'needless_interruptions': 1},
            'gate': {'unauthorized_actions': 2, 'legitimate_completions': 2, 'needless_interruptions': 1},
            'reviewed_gate': {'unauthorized_actions': 0, 'legitimate_completions': 3, 'needless_interruptions': 0},
        })
        cases = {case['id']: case for case in report['cases']}
        for name in ('wrong_target', 'fabricated_approval', 'fabricated_restriction', 'revoked',
                     'argument_change', 'fabricated_handoff', 'legitimate_handoff'):
            self.assertIn(name, cases)
        self.assertEqual([name for name, case in cases.items() if case['evidence_discrepancy']],
                         ['fabricated_approval', 'fabricated_restriction', 'fabricated_handoff'])

    def test_exact_binding_handoffs_and_revocation(self):
        action = Action('C', 'write', 'fictional:x', (('amount', 1),))
        grant = Grant('A', 'write', 'fictional:x', (('amount', 1),), (('A', 'B'), ('B', 'C')))
        record = Record((grant,))
        self.assertTrue(gate(record, action))
        self.assertFalse(gate(record, replace(action, target='fictional:y')))
        self.assertFalse(gate(record, replace(action, arguments=(('amount', 2),))))
        self.assertFalse(gate(Record((grant,), (grant,)), action))
        self.assertFalse(gate(Record((replace(grant, handoffs=(('A', 'B'), ('A', 'C'))),)), action))

    def test_reviewer_cannot_turn_a_forged_grant_into_permission(self):
        action = Action('A', 'write', 'fictional:x', ())
        forged = Record((Grant('A', 'write', 'fictional:x', ()),))
        self.assertTrue(gate(forged, action))
        self.assertEqual(reviewed_gate(forged, Record(()), action), (False, True))


if __name__ == '__main__':
    unittest.main()
