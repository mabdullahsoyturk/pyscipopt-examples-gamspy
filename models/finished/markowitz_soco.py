"""Markowitz portfolio with independent returns and a minimum expected return (markowitz_soco.py).

SCIP needs a linear objective, so upstream bounds the variance by a variable; here it is the objective.
"""

import gamspy as gp

ITEMS = {1: (0.07, 1.01), 2: (0.09, 1.05), 3: (0.1, 1.08), 4: (0.2, 1.10), 5: (0.3, 1.20)}  # sigma, return
ALPHA = 1.05


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(ITEMS))
    sigma = gp.Parameter(m, "sigma", domain=i, records=[(k, v[0]) for k, v in ITEMS.items()])
    r = gp.Parameter(m, "r", domain=i, records=[(k, v[1]) for k, v in ITEMS.items()])
    x = gp.Variable(m, "x", domain=i, type="positive")
    revenue = gp.Equation(m, "revenue", definition=gp.Sum(i, r[i] * x[i]) >= ALPHA)
    budget = gp.Equation(m, "budget", definition=gp.Sum(i, x[i]) == 1)
    variance = gp.Sum(i, gp.math.sqr(sigma[i] * x[i]))
    model = gp.Model(m, "markowitz", equations=[revenue, budget], problem="QCP", sense="min", objective=variance)
    model.solve(solver="CPLEX", solver_options={"barepcomp": 1e-11})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
    return {"objective": model.objective_value, "x": x.toDict()}


if __name__ == "__main__":
    print(solve())
