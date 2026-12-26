"""Graph partitioning: linear, two quadratic and a second-order cone formulation (gpp.py).

SCIP needs a linear objective; here the quadratic functions are minimised directly.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "gpp.json").read_text())


def partition(formulation):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, DATA["nodes"] + 1))
    j = gp.Alias(m, "j", i)
    edge = gp.Set(m, "edge", domain=[i, j], records=DATA["edges"])
    x = gp.Variable(m, "x", domain=i, type="binary", description="node is in the first half")
    halves = gp.Equation(m, "halves", definition=gp.Sum(i, x[i]) == DATA["nodes"] / 2)
    assert halves is not None
    if formulation == "gpp":
        y = gp.Variable(m, "y", domain=[i, j], type="binary", description="edge is cut")
        forward = gp.Equation(m, "forward", domain=[i, j])
        forward[edge[i, j]] = x[i] - x[j] <= y[i, j]
        backward = gp.Equation(m, "backward", domain=[i, j])
        backward[edge[i, j]] = x[j] - x[i] <= y[i, j]
        objective = gp.Sum(edge[i, j], y[i, j])
    elif formulation == "gpp_qo":
        objective = gp.Sum(edge[i, j], x[i] * (1 - x[j]) + x[j] * (1 - x[i]))
    elif formulation == "gpp_qo_ps":
        objective = gp.Sum(edge[i, j], gp.math.sqr(x[i] - x[j]))
    else:
        s = gp.Variable(m, "s", domain=[i, j], type="positive")
        z = gp.Variable(m, "z", domain=[i, j], type="positive")
        same = gp.Equation(m, "same", domain=[i, j])
        same[edge[i, j]] = gp.math.sqr(x[i] + x[j] - 1) <= s[i, j]
        cut = gp.Equation(m, "cut", domain=[i, j])
        cut[edge[i, j]] = gp.math.sqr(x[j] - x[i]) <= z[i, j]
        either = gp.Equation(m, "either", domain=[i, j])
        either[edge[i, j]] = s[i, j] + z[i, j] == 1
        objective = gp.Sum(edge[i, j], z[i, j])
    problem = "MIP" if formulation == "gpp" else "MIQCP"
    model = gp.Model(m, formulation, equations=m.getEquations(), problem=problem, sense="min", objective=objective)
    model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return model.objective_value


def solve():
    return {name: partition(name) for name in ("gpp", "gpp_qo", "gpp_qo_ps", "gpp_soco")}


if __name__ == "__main__":
    print(solve())
