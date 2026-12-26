"""Vehicle routing with 14 customers and 3 vehicles, lazy capacity and subtour cuts (vrp_lazy.py).

The constraint handler is replaced by a loop: solve, add the violated cuts, repeat. Upstream uses 18
customers, a size SCIP did not solve in 5000 s. In the upstream handler conscheck tests the incumbent
and not the solution it is given; the reference was computed with this corrected.
"""

from _vrp import solve_vrp


def solve():
    return solve_vrp("vrp_lazy")


if __name__ == "__main__":
    print(solve())
