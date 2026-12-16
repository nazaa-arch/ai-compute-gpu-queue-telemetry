"""Module entrypoint for `python -m ai_compute_telemetry`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
