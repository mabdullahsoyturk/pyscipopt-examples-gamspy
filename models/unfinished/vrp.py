"""Vehicle routing with 4 customers and 3 vehicles, cuts added until the solution is feasible (vrp.py)."""

from _vrp import solve_vrp


def solve():
    return solve_vrp("vrp")


if __name__ == "__main__":
    print(solve())
