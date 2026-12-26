"""Capacitated facility location (flp.py)."""

import gamspy as gp
from _flp import CAPACITY, COST_RECORDS, DEMAND, FIXED_COST


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(DEMAND), description="customers")
    j = gp.Set(m, "j", records=list(CAPACITY), description="facilities")
    d = gp.Parameter(m, "d", domain=i, records=list(DEMAND.items()))
    cap = gp.Parameter(m, "cap", domain=j, records=list(CAPACITY.items()))
    f = gp.Parameter(m, "f", domain=j, records=list(FIXED_COST.items()))
    c = gp.Parameter(m, "c", domain=[i, j], records=COST_RECORDS)
    x = gp.Variable(m, "x", domain=[i, j], type="positive")
    y = gp.Variable(m, "y", domain=j, type="binary")
    demand = gp.Equation(m, "demand", domain=i)
    demand[i] = gp.Sum(j, x[i, j]) == d[i]
    capacity = gp.Equation(m, "capacity", domain=j)
    capacity[j] = gp.Sum(i, x[i, j]) <= cap[j] * y[j]
    strong = gp.Equation(m, "strong", domain=[i, j])
    strong[i, j] = x[i, j] <= d[i] * y[j]
    objective = gp.Sum(j, f[j] * y[j]) + gp.Sum((i, j), c[i, j] * x[i, j])
    model = gp.Model(m, "flp", equations=m.getEquations(), problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "facilities": [int(k) for k, v in y.toDict().items() if v > 0.5],
        "flow": {k: v for k, v in x.toDict().items() if v > 1e-6},
    }


if __name__ == "__main__":
    print(solve())
