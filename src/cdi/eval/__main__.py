"""Allow ``python -m cdi.eval`` to behave like ``uv run eval``."""

from __future__ import annotations

import sys

from cdi.eval.cli import main

if __name__ == "__main__":
    sys.exit(main())
