"""Nonlinear objective and nonlinear constraints (docs/tutorials/expressions.rst).

The constraint examples have no objective. They are solved as feasibility problems with SCIP. The
last one is infeasible: y = sin(x) is at most 1, but cos(y) <= 0.5 with y >= 0 needs y >= 1.047.
"""

import gamspy as gp
from gamspy.math import cos, exp, log, sin, sqr, sqrt


def objective():
    m = gp.Container()
    x, y, z = (gp.Variable(m, name, type="integer") for name in "xyz")
    equations = [
        gp.Equation(m, "cons_1", definition=x + y >= 5),
        gp.Equation(m, "cons_2", definition=x + 1.3 * y <= 10),
        gp.Equation(m, "cons_3", definition=z >= sqr(x) + y),
    ]
    model = gp.Model(m, "expressions", equations=equations, problem="MIQCP", sense="min", objective=1 * z)
    model.solve(solver="SCIP", options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def constraints(name, x, y, z):
    if name == "poly":
        return [(3 * x**2 + y**3 * z**2 + sqr(2 * x + 3 * z)) / (2 * x * z) <= x * y * z]
    if name == "sqrt":
        return [sqrt(x) <= y]
    if name == "abs":
        return [gp.math.abs(x) <= y + 5]
    if name == "exp":
        return [1 / (1 + exp(-x)) == y, log(x) <= z]
    return [sin(x) == y, cos(y) <= 0.5]


def feasible(name):
    m = gp.Container()
    x, y, z = (gp.Variable(m, label, type="free" if (name, label) == ("abs", "x") else "positive") for label in "xyz")
    x.l, y.l, z.l = 1, 1, 1
    definitions = constraints(name, x, y, z)
    equations = [gp.Equation(m, f"cons_{n}", definition=body) for n, body in enumerate(definitions)]
    problem = "DNLP" if name == "abs" else "NLP"
    model = gp.Model(m, "constraint", equations=equations, problem=problem, sense="feasibility")
    model.solve(solver="SCIP")
    if model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution):
        return False
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal, gp.ModelStatus.Feasible)
    return True


def solve():
    return {"objective": objective(), "feasible": {n: feasible(n) for n in ("poly", "sqrt", "abs", "exp", "sin")}}


if __name__ == "__main__":
    print(solve())
