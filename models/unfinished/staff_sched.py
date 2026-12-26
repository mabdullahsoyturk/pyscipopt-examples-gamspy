"""Staff scheduling with minimum cost (staff_sched.py).

Both data sets of the script are infeasible: they require 49 and 42 shifts, the staff can work 40.
Upstream also requires for every shift that a person works no other shift on that day; this follows
from the assignment constraint and is left out.
"""

import gamspy as gp
from _staff import staff_model


def schedule(name):
    m, i, t, j, work, b, x, cost = staff_model(name)
    cover = gp.Equation(m, "cover", domain=[t, j])
    cover[t, work[j]] = gp.Sum(i, x[i, t, j]) >= b[t, j]
    model = gp.Model(m, "staff", equations=m.getEquations(), problem="MIP", sense="min", objective=cost)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    if model.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleGlobal):
        return "infeasible"
    assert model.status == gp.ModelStatus.OptimalGlobal
    return "optimal"


def solve():
    return {"status": {name: schedule(name) for name in ("make_data_trick", "make_data")}}


if __name__ == "__main__":
    print(solve())
