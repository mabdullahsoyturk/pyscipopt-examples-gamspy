"""Safety stock allocation in a serial system, concave cost with SOS2 variables (ssa.py)."""

import json
from pathlib import Path

import gamspy as gp
from _piecewise import convex_comb_sos

DATA = json.loads((Path(__file__).parents[2] / "data" / "ssa.json").read_text())


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(sum(DATA["T"]))], description="breakpoints")
    i = gp.Set(m, "i", records=[f"i{n + 1}" for n in range(len(DATA["T"]))], description="stages")
    h = gp.Parameter(m, "h", domain=i, records=[(f"i{n + 1}", v) for n, v in enumerate(DATA["h"])])
    T = gp.Parameter(m, "T", domain=i, records=[(f"i{n + 1}", v) for n, v in enumerate(DATA["T"])])
    point = gp.Set(m, "point", domain=[i, k])
    point[i, k] = True
    a = gp.Parameter(m, "a", domain=[i, k])
    b = gp.Parameter(m, "b", domain=[i, k])
    a[i, k] = gp.Ord(k) - 1
    b[i, k] = DATA["sigma"] * DATA["z"] * gp.math.sqrt(gp.Ord(k) - 1)
    X, Y = convex_comb_sos(m, i, k, point, a, b)  # net replenishment time and cost
    L = gp.Variable(m, "L", domain=i, type="positive", description="service time")
    L.up["i1"] = 0
    replenish = gp.Equation(m, "replenish", domain=i)
    replenish[i] = X[i] + L[i] == T[i] + L[i.lead(1)]  # the service time after the last stage is 0
    model = gp.Model(m, "ssa", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(i, h[i] * Y[i]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "replenishment_time": X.toDict()}


if __name__ == "__main__":
    print(solve())
