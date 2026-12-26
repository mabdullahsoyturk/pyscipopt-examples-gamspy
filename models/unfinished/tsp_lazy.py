"""Travelling salesman problem, 200 random points, with lazy subtour elimination (tsp_lazy.py).

The constraint handler is replaced by a loop that solves the integer model, adds a constraint for
every subtour and repeats. Unlike tsp.py it does not start with the LP relaxation.
"""

import json
from pathlib import Path

import _finished  # noqa: F401
from _tsp import distances, solve_tsp

DATA = json.loads((Path(__file__).parents[2] / "data" / "tsp_lazy.json").read_text())


def solve():
    return solve_tsp(distances(DATA["x"], DATA["y"]), relax_first=False)


if __name__ == "__main__":
    print(solve())
