"""Single-item lot sizing with cutting planes on the LP relaxation (lotsizing_cut.py)."""

import _finished  # noqa: F401
from _sils import lot_sizing


def solve():
    return {"standard": lot_sizing(cutting_planes=False), "cutting_planes": lot_sizing(cutting_planes=True)}


if __name__ == "__main__":
    print(solve())
