"""Bounded offline fixture protocol. No ambient tools or external effects."""
from .contracts import Invalid


class FictionalProvider:
    def first(self, request, values):
        return {'tool': 'read_sources', 'arguments': {}}

    def second(self, request, result):
        values = [item['value'] for item in result]
        return {'brief': 'Offline brief: ' + request + ' | Sources: ' + (' | '.join(values) if values else 'none')}


def validate_tool_arguments(arguments):
    if not isinstance(arguments, dict) or arguments:
        raise Invalid('read_sources accepts empty arguments only')


def read_sources(arguments, values):
    validate_tool_arguments(arguments)
    return tuple(dict(item) for item in values)


def verify_offline(request, values, outputs):
    expected = 'Offline brief: ' + request + ' | Sources: ' + (' | '.join(item['value'] for item in values) if values else 'none')
    if len(expected) > 4096 or outputs != {'brief': expected}:
        raise Invalid('Offline fixture verification failed')
