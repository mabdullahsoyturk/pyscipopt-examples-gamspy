"""Bin packing, Martello and Toth model with the number of bins from first fit decreasing (bpp.py).

The SOS1 constraints over the bins of an item are part of the variable type: x is a SOS1
variable with upper bound 1. Together with the assignment constraints this makes x binary.
"""

import json
from pathlib import Path

from _bpp import first_fit_decreasing, solve_bin_packing

DATA = json.loads((Path(__file__).parents[2] / "data" / "bpp.json").read_text())


def solve():
    items, capacity = DATA["items"], DATA["bin_size"]
    objective, bins = solve_bin_packing(items, capacity)
    return {"ffd_bins": len(first_fit_decreasing(items, capacity)), "objective": objective, "bins": bins}


if __name__ == "__main__":
    print(solve())
