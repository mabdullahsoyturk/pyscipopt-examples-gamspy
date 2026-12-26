"""Portfolio with a chance constraint on the loss, as a second-order cone program (portfolio_soco.py).

For beta = 0.01 no portfolio satisfies the constraint, also upstream.
"""

import math

import gamspy as gp

ITEMS = {1: (0.07, 1.01), 2: (0.09, 1.05), 3: (0.1, 1.08), 4: (0.2, 1.10), 5: (0.3, 1.20)}  # sigma, return
ALPHA = 0.95


def phi_inv(p):
    """Inverse of the normal distribution function, Abramowitz and Stegun, formula 26.2.23."""
    t = math.sqrt(-2.0 * math.log(min(p, 1 - p)))
    numerator = (0.010328 * t + 0.802853) * t + 2.515517
    z = t - numerator / (((0.001308 * t + 0.189269) * t + 1.432788) * t + 1.0)
    return -z if p < 0.5 else z


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(ITEMS))
    sigma = gp.Parameter(m, "sigma", domain=i, records=[(k, v[0]) for k, v in ITEMS.items()])
    r = gp.Parameter(m, "r", domain=i, records=[(k, v[1]) for k, v in ITEMS.items()])
    quantile = gp.Parameter(m, "quantile")
    x = gp.Variable(m, "x", domain=i, type="positive")
    rho = gp.Variable(m, "rho", type="positive", description="expected return")
    deviation = gp.Variable(m, "deviation", type="positive", description="largest standard deviation allowed")
    revenue = gp.Equation(m, "revenue", definition=rho == gp.Sum(i, r[i] * x[i]))
    budget = gp.Equation(m, "budget", definition=gp.Sum(i, x[i]) == 1)
    allowed = gp.Equation(m, "allowed", definition=deviation == (ALPHA - rho) / quantile)
    cone = gp.Equation(m, "cone")
    cone[...] = gp.Sum(i, gp.math.sqr(sigma[i] * x[i])) <= gp.math.sqr(deviation)
    equations = [revenue, budget, allowed, cone]
    model = gp.Model(m, "portfolio", equations=equations, problem="QCP", sense="max", objective=rho)
    results = {}
    for beta in (0.1, 0.05, 0.02, 0.01):
        quantile[...] = phi_inv(beta)
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-11})
        if model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.InfeasibleNoSolution):
            results[str(beta)] = "infeasible"
        else:
            assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), model.status
            results[str(beta)] = model.objective_value
    return {"objective": results}


if __name__ == "__main__":
    print(solve())
