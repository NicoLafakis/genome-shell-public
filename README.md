# Genome Shell

Genome is a Python coding-agent harness and a deterministic core for experimenting with local, evidence-backed memory. The core uses SQLite and ships with an offline demo. The interactive harness is optional and should only be used in a project you trust.

## Try it offline

Use Python 3.10 or later. From the repository root:

```sh
python -B -S -m genome
python -B -S -m genome cli --help
python -B -S -m unittest discover -s tests -q
```

The demo uses fictional data and a temporary SQLite database. It exercises reflection, scoped recall, correction, forgetting, and restart. The CLI help and demo need no API keys, sign-in, or network access.

## Install the CLI

In a Python virtual environment, run `python -m pip install .`, then `genome --help`. Installing the package may require downloading build dependencies. Live provider use is separate and requires your own provider setup. Review the permissions before enabling shell tools, hooks, or third-party integrations. Treat Genome as an experimental local tool rather than an isolation boundary for untrusted code.

## Explore the code

- `genome/demo.py` walks through the offline core.
- `genome/contracts.py` defines the core data contracts.
- `genome/loop.py` and `genome/tools.py` handle the interactive turn and tools.
- `tests/` contains local tests and fictional fixtures.

## License

[MIT](LICENSE).
