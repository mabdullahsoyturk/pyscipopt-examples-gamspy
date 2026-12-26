"""Transportation problem, the script version without functions (transp_nofn.py)."""

from _transp import INSTANCE_1, transport


def solve():
    return {"objective": transport(*INSTANCE_1)}


if __name__ == "__main__":
    print(solve())
