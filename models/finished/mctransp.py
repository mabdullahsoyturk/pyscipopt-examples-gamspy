"""Multi-commodity transportation, three data sets (mctransp.py)."""

from _mctransp import transport


def solve():
    return {name: transport(name) for name in ("inst1", "inst2", "inst3")}


if __name__ == "__main__":
    print(solve())
