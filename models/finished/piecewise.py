"""Six formulations of a piecewise-linear function in a small model (piecewise.py).

The upstream script labels one run "disaggregated convex combination, logarithmic number of
variables" but calls the non-logarithmic function there. All six functions are solved here.
"""

import gamspy as gp
from _piecewise import FORMULATIONS

A = [-10, 10, 15, 25, 30, 35, 40, 45, 50, 55, 60, 70]
B = [-20, -20, 15, -21, 0, 50, 18, 0, 15, 24, 10, 15]


def run(formulation):
    m = gp.Container()
    j = gp.Set(m, "j", records=["f"], description="functions")
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(len(A))], description="breakpoints")
    point = gp.Set(m, "point", domain=[j, k])
    point[j, k] = True
    a = gp.Parameter(m, "a", domain=[j, k], records=[("f", f"k{n}", v) for n, v in enumerate(A)])
    b = gp.Parameter(m, "b", domain=[j, k], records=[("f", f"k{n}", v) for n, v in enumerate(B)])
    X, Y = formulation(m, j, k, point, a, b)
    u = gp.Variable(m, "u", type="positive")
    first = gp.Equation(m, "first", domain=j)
    first[j] = 3 * X[j] + 4 * Y[j] <= 250
    second = gp.Equation(m, "second", domain=j)
    second[j] = 7 * X[j] - 2 * Y[j] + 3 * u == 170
    model = gp.Model(
        m,
        "piecewise",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum(j, 2 * X[j] + 15 * Y[j]) + 5 * u,
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "X": X.toDict()["f"], "Y": Y.toDict()["f"], "u": u.toValue()}


def solve():
    return {name: run(formulation) for name, formulation in FORMULATIONS.items()}


if __name__ == "__main__":
    print(solve())
