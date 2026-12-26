"""k-center problem as a min-max model (kcenter.py)."""

import gamspy as gp
from _kcenter import instance


def solve():
    m, i, j, c, k, _ = instance("kcenter")
    z = gp.Variable(m, "z", type="positive", description="largest distance")
    x = gp.Variable(m, "x", domain=[i, j], type="binary")
    y = gp.Variable(m, "y", domain=j, type="binary")
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(j, x[i, j]) == 1
    strong = gp.Equation(m, "strong", domain=[i, j])
    strong[i, j] = x[i, j] <= y[j]
    farthest = gp.Equation(m, "farthest", domain=[i, j])
    farthest[i, j] = c[i, j] * x[i, j] <= z
    facilities = gp.Equation(m, "facilities", definition=gp.Sum(j, y[j]) == k)
    equations = [assign, strong, farthest, facilities]
    model = gp.Model(m, "kcenter", equations=equations, problem="MIP", sense="min", objective=z)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "facilities": [int(n) for n, v in y.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
