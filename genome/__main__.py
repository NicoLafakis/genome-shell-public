import sys

from .demo import main

if __name__ == '__main__':
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == 'demo':
        main()
    elif sys.argv[1] in ('diagnostics', '/diagnostics'):
        from .diagnostics import main as diagnostics_main
        diagnostics_main(sys.argv[2:])
    elif sys.argv[1] == 'bookkeeper':
        from .bookkeeper import main as bookkeeper_main
        bookkeeper_main(sys.argv[2:])
    elif sys.argv[1] == 'migrate':
        from .migrations import main as migrations_main
        raise SystemExit(migrations_main(sys.argv[2:]))
    elif sys.argv[1] == 'cli':
        from .cli import main as cli_main
        raise SystemExit(cli_main(sys.argv[2:]))
    elif (
        sys.argv[1].startswith('-')
        or sys.argv[1].lstrip('/') in ('login', 'logout', 'status', 'test', 'help', 'run', 'doctor', 'skill', 'skills', 'plugin', 'plugins', 'mcp')
    ):
        from .cli import main as cli_main
        raise SystemExit(cli_main(sys.argv[1:]))
    else:
        raise SystemExit('Usage: python -m genome [demo|cli|run|doctor|skill|plugin|mcp|login|logout|status|test|help|diagnostics|/diagnostics|bookkeeper|migrate]')
