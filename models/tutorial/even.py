"""Even or odd: remainder of an integer modulo 2 as a MIP (tutorial/even.py).

Values that are not integers are reported as -1 without solving a model, as upstream.
"""

import _finished  # noqa: F401
from _parity import parity

VALUES = [0, 1, 1.5, "helloworld", 20, 25, -101, -15.0, -10, -(2**31), -(2**31), "2**31-1", 2**31 - 1, 2**63 - 1]


def solve():
    return {"parity": parity(VALUES)}


if __name__ == "__main__":
    print(solve())
