"""Multi-commodity transportation, the version that selects arcs with a tuplelist (mctransp_tuplelist.py)."""

import _finished  # noqa: F401
from _mctransp import transport


def solve():
    return {name: transport(name) for name in ("inst1", "inst2")}


if __name__ == "__main__":
    print(solve())
