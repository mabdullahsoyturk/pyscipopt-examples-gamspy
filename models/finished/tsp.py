"""Travelling salesman problem, 200 random points, with subtour elimination cuts (tsp.py).

Cuts are added to the LP relaxation until the solution is connected, then to the integer model.
"""

import json
from pathlib import Path

from _tsp import distances, solve_tsp

DATA = json.loads((Path(__file__).parents[2] / "data" / "tsp.json").read_text())


def solve():
    return solve_tsp(distances(DATA["x"], DATA["y"]), relax_first=True)


if __name__ == "__main__":
    print(solve())
