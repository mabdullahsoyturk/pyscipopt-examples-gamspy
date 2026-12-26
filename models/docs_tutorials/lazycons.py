"""Travelling salesman problem with random costs and lazy subtour elimination (docs/tutorials/lazycons.rst).

The degree constraints printed in the tutorial leave out the edges to node 0. The corrected version
is solved here, with 100 nodes instead of 300. The constraint handler becomes a loop.
"""

import json
from pathlib import Path

import _finished  # noqa: F401
from _tsp import solve_tsp

DATA = json.loads((Path(__file__).parents[2] / "data" / "lazycons.json").read_text())


def solve():
    costs = {(f"n{i}", f"n{i + 1 + k}"): v for i, row in enumerate(DATA["c"]) for k, v in enumerate(row)}
    return solve_tsp(costs, relax_first=False)


if __name__ == "__main__":
    print(solve())
