"""The capture tests import their helpers (capture_harness, capture_solve, ...) as top-level modules; the suite collects
test/ with an import mode that does not put a test's own directory on sys.path, so put it there."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
