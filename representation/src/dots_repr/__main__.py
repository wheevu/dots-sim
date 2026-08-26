"""Console entry point for the dots-repr package.

Invoke as `python -m dots_repr` (package importable from representation/src)
or via the `dots-repr` script installed by pyproject.
"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
