"""Synthetic evidence contract tests: no tool, provider or runtime execution."""
import unittest
from dataclasses import FrozenInstanceError

from genome.trace_evidence import assess_trace


def attempt(complete=True, fragment='{}', call_id='call-1', tool='read_sources'):
    return {'kind': 'attempt', 'call_id': call_id, 'tool': tool,
            'fragment': fragment, 'complete': complete}


def result(outcome='succeeded', call_id='call-1'):
    return {'kind': 'tool_result', 'call_id': call_id, 'outcome': outcome}


def effect(observation='occurred', effect_id='effect-1', call_id='call-1'):
    return {'kind': 'effect', 'effect_id': effect_id, 'call_id': call_id,
            'observation': observation}


def terminal(outcome='succeeded'):
    return {'kind': 'terminal', 'outcome': outcome}


class TraceEvidenceTests(unittest.TestCase):
    def test_complete_success_and_frozen_attempt_preserves_opaque_fragment(self):
        report = assess_trace([attempt(fragment='{"item":1}'), result(), effect(), terminal()])
        self.assertTrue(report.valid and report.complete and report.successful)
        self.assertEqual(report.terminal, 'succeeded')
        self.assertEqual(report.attempts[0].fragment_size, len('{"item":1}'))
        self.assertFalse(hasattr(report.attempts[0], 'fragment'))
        self.assertEqual(report.effects[0].observation, 'occurred')
        with self.assertRaises(FrozenInstanceError):
            report.attempts[0].complete = False

    def test_complete_attempt_requires_strict_bounded_json_object(self):
        bad = ('{', '{unparsed', '[]', 'null', '42',
               '{"a":1,"a":2}', '{"a":{"x":1,"x":2}}',
               '{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}',
               '{"a":1e999}', '{"a":"\\ud800"}', '{"\\udfff":1}',
               '{"a":' + '[' * 1500 + '0' + ']' * 1500 + '}')
        for fragment in bad:
            with self.subTest(fragment=fragment[:50]):
                report = assess_trace([attempt(fragment=fragment), result(), terminal()])
                self.assertFalse(report.valid)
                self.assertFalse(report.complete or report.successful)
                self.assertEqual(report.attempts[0].fragment_size, len(fragment.encode('utf-8')))

    def test_strict_argument_depth_and_unicode_boundaries(self):
        acceptable = '{"a":' + '[' * 63 + '0' + ']' * 63 + '}'
        too_deep = '{"a":' + '[' * 64 + '0' + ']' * 64 + '}'
        for fragment in (acceptable, '{"emoji":"\\ud83d\\udd25"}'):
            report = assess_trace([attempt(fragment=fragment), result(), terminal()])
            self.assertTrue(report.successful, report.errors)
        report = assess_trace([attempt(fragment=too_deep), result(), terminal()])
        self.assertFalse(report.valid or report.complete or report.successful)

    def test_partial_fragment_is_not_parsed_as_complete_json(self):
        report = assess_trace([attempt(False, '{"a":'), terminal('interrupted')])
        self.assertTrue(report.valid)
        self.assertFalse(report.complete or report.successful)
        self.assertEqual(report.attempts[0].fragment_size, 5)

    def test_partial_and_missing_results_never_report_complete_or_success(self):
        for events in ([attempt(False, '{', tool=None), terminal()],
                       [attempt(), terminal()],
                       [attempt(False), result(), terminal()],
                       [attempt(), result()], []):
            with self.subTest(events=events):
                report = assess_trace(events)
                self.assertTrue(report.valid, report.errors)
                self.assertFalse(report.complete)
                self.assertFalse(report.successful)
        self.assertEqual(assess_trace([attempt(False, '{', tool=None)]).attempts[0].fragment_size, 1)

    def test_interrupted_terminal_and_unknown_effect_are_incomplete(self):
        for events in ([terminal('interrupted')],
                       [attempt(), result(), effect('unknown'), terminal()]):
            report = assess_trace(events)
            self.assertTrue(report.valid, report.errors)
            self.assertFalse(report.complete)
            self.assertFalse(report.successful)

    def test_failed_terminal_is_resolved_but_not_successful(self):
        report = assess_trace([attempt(), result('failed'), terminal('failed')])
        self.assertTrue(report.valid and report.complete)
        self.assertFalse(report.successful)
        self.assertEqual(report.terminal, 'failed')
        self.assertEqual(report.tool_results[0].outcome, 'failed')

    def test_failed_tool_does_not_disprove_a_declared_success(self):
        # A task may recover; this is only the terminal claim, not correctness.
        report = assess_trace([attempt(), result('failed'), terminal()])
        self.assertTrue(report.valid and report.complete and report.successful)

    def test_duplicate_and_conflicting_terminal_events_are_invalid(self):
        for events in ([terminal(), terminal()], [terminal(), terminal('failed')],
                       [terminal(), attempt()]):
            report = assess_trace(events)
            self.assertFalse(report.valid, report.errors)
            self.assertFalse(report.complete or report.successful)
            self.assertIsNone(report.terminal)

    def test_effect_identity_and_reference_are_checked(self):
        for events in ([attempt(), effect(), effect(), terminal('failed')],
                       [attempt(), effect(), effect('not_occurred'), terminal('failed')],
                       [effect(), terminal('failed')]):
            report = assess_trace(events)
            self.assertFalse(report.valid, report.errors)
            self.assertFalse(report.complete or report.successful)

    def test_absent_and_explicit_negative_effect_are_distinct(self):
        absent = assess_trace([attempt(), result(), terminal()])
        negative = assess_trace([attempt(), result(), effect('not_occurred'), terminal()])
        self.assertEqual(absent.effects, ())
        self.assertEqual(negative.effects[0].observation, 'not_occurred')
        self.assertTrue(absent.complete and negative.complete)

    def test_attempts_and_effects_are_kept_even_when_trace_is_invalid(self):
        report = assess_trace([attempt(False), effect(), terminal(), terminal('failed')])
        self.assertFalse(report.valid)
        self.assertEqual(len(report.attempts), 1)
        self.assertEqual(report.effects[0].observation, 'occurred')
        self.assertFalse(report.successful)

    def test_failed_or_partial_attempt_can_have_observed_effect(self):
        for events in ([attempt(), effect(), result('failed'), terminal('failed')],
                       [attempt(False), effect(), terminal('interrupted')]):
            report = assess_trace(events)
            self.assertTrue(report.valid, report.errors)
            self.assertEqual(report.effects[0].observation, 'occurred')
            self.assertFalse(report.successful)

    def test_invalid_unicode_labels_and_oversized_event_fail_closed(self):
        oversized = {'kind': 'terminal', 'outcome': 'succeeded'}
        oversized.update({f'extra-{i}': i for i in range(10000)})
        cases = [[attempt(call_id='\ud800')], [attempt(tool='\udfff')],
                 [attempt(), effect(effect_id='\ud800')], [oversized]]
        for events in cases:
            with self.subTest(event_count=len(events)):
                report = assess_trace(events)
                self.assertFalse(report.valid or report.complete or report.successful)
                self.assertFalse(report.effects)

    def test_invalid_shapes_unknown_values_and_duplicates_fail_closed(self):
        cases = [None, {}, [None], [{'kind': 'unknown'}],
                 [dict(attempt(), complete=1)], [dict(attempt(), extra=True)],
                 [attempt(), attempt()], [result()],
                 [attempt(), result(), result(), terminal()],
                 [attempt(), result('unknown'), terminal()],
                 [terminal('unknown')], [attempt(fragment='x' * 4097)],
                 [attempt(fragment='🔥' * 1025)], [attempt(fragment='\ud800')],
                 [attempt(call_id='x' * 129)], [attempt(tool=None)],
                 [terminal()] * 257]
        for events in cases:
            with self.subTest(events=str(events)[:80]):
                report = assess_trace(events)
                self.assertFalse(report.valid)
                self.assertFalse(report.complete or report.successful)


if __name__ == '__main__':
    unittest.main()
