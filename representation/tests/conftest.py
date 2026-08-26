import os
import sys

# Make the `dots_repr` package importable when running pytest from the repo root
# without an installed distribution. The sibling data layer (`dots_data`) is not
# required by these tests: they build in-memory batches and a local schema.
_SRC = os.path.join(os.path.dirname(__file__), "..", "src")
_SRC = os.path.abspath(_SRC)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
