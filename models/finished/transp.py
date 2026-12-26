"""Transportation problem, two data sets (transp.py)."""

from _transp import INSTANCE_1, INSTANCE_2, transport


def solve():
    return {"inst1": transport(*INSTANCE_1), "inst2": transport(*INSTANCE_2)}


if __name__ == "__main__":
    print(solve())
