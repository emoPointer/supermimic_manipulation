"""Dispatch the installed CLI from the selected Python interpreter.

Run `python -m clab.cli eval policy --help` for evaluation inputs and outputs.
Each subcommand owns its simulation settings, units and coordinate frames.
"""

from clab.cli import main

if __name__ == "__main__":
    main()
