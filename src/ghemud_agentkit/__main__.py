"""``python -m ghemud_agentkit`` entry point — equivalent to the ``ghemud_agentkit`` CLI."""

from ghemud_agentkit.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
