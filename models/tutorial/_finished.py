"""Importing this module makes the helper modules in models/finished importable."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parents[1] / "finished"))
