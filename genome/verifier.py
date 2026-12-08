"""G5 worker and separately bounded G6 deterministic fixture verifier."""
from .contracts import Invalid, bounded_text


def fixture_outputs(request, deliverables, source_values):
    """Two known fictional deliverables; no model reviewer or execution."""
    bounded_text(request)
    if len(source_values) > 16 or len(deliverables) > 16:
        raise Invalid('Fixture work budget exceeded')
    known = {
        'brief': 'Fixture brief: ' + request,
        'term': ' | '.join(source_values) if source_values else 'No terminology supplied',
    }
    if not deliverables or any(key not in known for key in deliverables):
        raise Invalid('Unknown deterministic fixture criterion')
    outputs = {key: known[key] for key in deliverables}
    if any(len(value) > 4096 for value in outputs.values()):
        raise Invalid('Fixture output budget exceeded')
    return outputs


def verify(request, deliverables, source_values, outputs):
    """Separately recompute exact fixture criteria; no independent factual judgment."""
    if not isinstance(outputs, dict) or len(outputs) > 16:
        raise Invalid('Missing/malformed deliverables')
    if outputs != fixture_outputs(request, deliverables, source_values):
        raise Invalid('Exact fixture-contract verification failed')
