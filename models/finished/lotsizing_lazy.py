"""Single-item lot sizing, standard model and cutting planes (lotsizing_lazy.py).

The constraint handler that adds violated (l,S) inequalities is replaced by a loop that solves
the LP relaxation, adds all violated inequalities and repeats.
"""

from _sils import lot_sizing


def solve():
    return {"standard": lot_sizing(cutting_planes=False), "cutting_planes": lot_sizing(cutting_planes=True)}


if __name__ == "__main__":
    print(solve())
