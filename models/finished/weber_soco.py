"""Weber problem with second-order cone constraints, single and multiple source versions (weber_soco.py).

As upstream, the multiple source model is solved for one facility and gives the same location.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "weber_soco.json").read_text())


def customers(m):
    i = gp.Set(m, "i", records=[f"i{n + 1}" for n in range(len(DATA["x"]))], description="customers")
    parameters = (gp.Parameter(m, f"{key}pos", domain=i, records=list(zip(i.toList(), DATA[key]))) for key in "xyw")
    return i, *parameters


def single():
    m = gp.Container()
    i, xpos, ypos, w = customers(m)
    X, Y = gp.Variable(m, "X"), gp.Variable(m, "Y")
    z = gp.Variable(m, "z", domain=i, type="positive", description="distance")
    dx, dy = gp.Variable(m, "dx", domain=i), gp.Variable(m, "dy", domain=i)
    x_offset = gp.Equation(m, "x_offset", domain=i)
    x_offset[i] = dx[i] == xpos[i] - X
    y_offset = gp.Equation(m, "y_offset", domain=i)
    y_offset[i] = dy[i] == ypos[i] - Y
    cone = gp.Equation(m, "cone", domain=i)
    cone[i] = gp.math.sqr(dx[i]) + gp.math.sqr(dy[i]) <= gp.math.sqr(z[i])
    objective = gp.Sum(i, w[i] * z[i])
    model = gp.Model(m, "weber", equations=m.getEquations(), problem="QCP", sense="min", objective=objective)
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
    return model.objective_value, (X.toValue(), Y.toValue())


def multiple(facilities):
    xs, ys = DATA["x"], DATA["y"]
    big_m = max((a - c) ** 2 + (b - d) ** 2 for a, b in zip(xs, ys) for c, d in zip(xs, ys))
    m = gp.Container()
    i, xpos, ypos, w = customers(m)
    j = gp.Set(m, "j", records=[f"j{n + 1}" for n in range(facilities)], description="facilities")
    X, Y = gp.Variable(m, "X", domain=j), gp.Variable(m, "Y", domain=j)
    v = gp.Variable(m, "v", domain=[i, j], type="positive", description="distance")
    u = gp.Variable(m, "u", domain=[i, j], type="binary", description="customer uses facility")
    paid = gp.Variable(m, "paid", domain=[i, j], type="positive", description="distance if used")
    dx, dy = gp.Variable(m, "dx", domain=[i, j]), gp.Variable(m, "dy", domain=[i, j])
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(j, u[i, j]) == 1
    x_offset = gp.Equation(m, "x_offset", domain=[i, j])
    x_offset[i, j] = dx[i, j] == xpos[i] - X[j]
    y_offset = gp.Equation(m, "y_offset", domain=[i, j])
    y_offset[i, j] = dy[i, j] == ypos[i] - Y[j]
    cone = gp.Equation(m, "cone", domain=[i, j])
    cone[i, j] = gp.math.sqr(dx[i, j]) + gp.math.sqr(dy[i, j]) <= gp.math.sqr(v[i, j])
    used = gp.Equation(m, "used", domain=[i, j])
    used[i, j] = paid[i, j] >= v[i, j] - big_m * (1 - u[i, j])
    objective = gp.Sum((i, j), w[i] * paid[i, j])
    model = gp.Model(m, "weber_ms", equations=m.getEquations(), problem="MIQCP", sense="min", objective=objective)
    model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0), solver_options={"barqcpepcomp": 1e-10})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return model.objective_value


def solve():
    objective, position = single()
    return {"single": objective, "position": position, "multiple": multiple(1)}


if __name__ == "__main__":
    print(solve())
