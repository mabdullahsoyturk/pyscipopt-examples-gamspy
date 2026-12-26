"""k-center problem by bisection on the covering distance (kcenter_binary_search.py).

For a given distance the model minimises the number of uncovered customers. The returned upper
bound is within 1e-4 of the optimal distance. Upstream never accepts a solution because it
compares the method getStatus, not its result, with "optimal".
"""

import gamspy as gp
from _kcenter import instance

DELTA = 1e-4


def solve():
    m, i, j, c, k, upper = instance("kcenter_binary_search")
    near = gp.Set(m, "near", domain=[i, j], description="pairs within the trial distance")
    z = gp.Variable(m, "z", domain=i, type="binary", description="uncovered")
    x = gp.Variable(m, "x", domain=[i, j], type="binary")
    y = gp.Variable(m, "y", domain=j, type="binary")
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(j.where[near[i, j]], x[i, j]) + z[i] == 1
    strong = gp.Equation(m, "strong", domain=[i, j])
    strong[near[i, j]] = x[i, j] <= y[j]
    facilities = gp.Equation(m, "facilities", definition=gp.Sum(j, y[j]) == k)
    equations = [assign, strong, facilities]
    model = gp.Model(m, "kcover", equations=equations, problem="MIP", sense="min", objective=gp.Sum(i, z[i]))
    lower, chosen = 0, []
    while upper - lower > DELTA:
        theta = (upper + lower) / 2
        near[i, j] = c[i, j] <= theta
        model.solve(options=gp.Options(relative_optimality_gap=0, cutoff=0.1))
        if model.status == gp.ModelStatus.OptimalGlobal:
            upper = theta
            chosen = [int(n) for n, v in y.toDict().items() if v > 0.5]
        else:
            assert model.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleGlobal), model.status
            lower = theta
    return {"upper_bound": upper, "facilities": chosen}


if __name__ == "__main__":
    print(solve())
