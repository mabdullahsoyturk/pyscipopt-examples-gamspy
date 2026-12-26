"""AND, OR and XOR constraints (tutorial/logical.py).

SCIP has constraint types for them; here they are written as linear constraints.
"""

import _finished  # noqa: F401
from _logic import logical


def solve():
    return logical()


if __name__ == "__main__":
    print(solve())
