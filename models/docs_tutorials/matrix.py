"""Matrix variables and constraints, a feasibility problem without meaning (docs/tutorials/matrix.rst)."""

import gamspy as gp
from gamspy.math import dim, exp, sin, sqrt


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", domain=dim((2, 2)), type="binary")
    y = gp.Variable(m, "y", domain=dim((2, 2)), type="positive")
    z = gp.Variable(m, "z", type="positive")
    y.up[...] = 5
    z.up = 7
    definitions = [x + y <= z, exp(x) + sin(sqrt(y)) == z + y, y <= x @ y, x @ y <= x]
    equations = []
    for n, body in enumerate(definitions):
        equation = gp.Equation(m, f"cons_{n}", domain=dim((2, 2)))
        equation[...] = body
        equations.append(equation)
    equations.append(gp.Equation(m, "total", definition=gp.Sum(x.domain, x[x.domain]) <= 2))
    model = gp.Model(m, "matrix", equations=equations, problem="MINLP", sense="feasibility")
    model.solve(solver="SCIP")
    feasible = (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer, gp.ModelStatus.Feasible)
    return {"feasible": model.status in feasible, "z": z.toValue()}


if __name__ == "__main__":
    print(solve())
