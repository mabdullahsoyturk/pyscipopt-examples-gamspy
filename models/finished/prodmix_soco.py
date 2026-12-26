"""Robust product mix with second-order cone constraints (prodmix_soco.py)."""

import gamspy as gp

CONTENT = {1: [0.25, 0.15, 0.2], 2: [0.3, 0.3, 0.1], 3: [0.15, 0.65, 0.05], 4: [0.1, 0.05, 0.8]}
PRICE = {1: 5, 2: 6, 3: 8, 4: 20}
NEEDED = {"c1": 0.2, "c2": 0.3, "c3": 0.2}
EPSILON = 0.01


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(PRICE), description="materials")
    k = gp.Set(m, "k", records=list(NEEDED), description="components")
    p = gp.Parameter(m, "p", domain=i, records=list(PRICE.items()))
    need = gp.Parameter(m, "need", domain=k, records=list(NEEDED.items()))
    records = [(material, c, v) for material, row in CONTENT.items() for c, v in zip(NEEDED, row)]
    a = gp.Parameter(m, "a", domain=[i, k], records=records)
    x = gp.Variable(m, "x", domain=i, type="positive")
    rhs = gp.Variable(m, "rhs", domain=k, type="positive")
    mix = gp.Equation(m, "mix", definition=gp.Sum(i, x[i]) == 1)
    slack = gp.Equation(m, "slack", domain=k)
    slack[k] = rhs[k] == -need[k] + gp.Sum(i, a[i, k] * x[i])
    cone = gp.Equation(m, "cone", domain=k)
    cone[k] = gp.Sum(i, gp.math.sqr(EPSILON * x[i])) <= gp.math.sqr(rhs[k])
    model = gp.Model(
        m, "prodmix", equations=[mix, slack, cone], problem="QCP", sense="min", objective=gp.Sum(i, p[i] * x[i])
    )
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-11})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
    return {"objective": model.objective_value, "x": x.toDict()}


if __name__ == "__main__":
    print(solve())
