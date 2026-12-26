"""Capacitated facility location by Benders decomposition (flp-benders.py).

SCIP runs the decomposition internally. Here the loop is explicit: the master chooses the
facilities, the transport LP with the facilities fixed returns an optimality cut, and if the open
capacity is too small, the LP that minimises unserved demand returns a feasibility cut.
"""

import gamspy as gp
from _flp import CAPACITY, COST_RECORDS, DEMAND, FIXED_COST


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(DEMAND), description="customers")
    j = gp.Set(m, "j", records=list(CAPACITY), description="facilities")
    d = gp.Parameter(m, "d", domain=i, records=list(DEMAND.items()))
    cap = gp.Parameter(m, "cap", domain=j, records=list(CAPACITY.items()))
    f = gp.Parameter(m, "f", domain=j, records=list(FIXED_COST.items()))
    c = gp.Parameter(m, "c", domain=[i, j], records=COST_RECORDS)

    # subproblem: transport with the facilities fixed at ybar; `unserved` is only free in phase 1
    ybar = gp.Parameter(m, "ybar", domain=j)
    x = gp.Variable(m, "x", domain=[i, j], type="positive")
    unserved = gp.Variable(m, "unserved", domain=i, type="positive")
    demand = gp.Equation(m, "demand", domain=i)
    demand[i] = gp.Sum(j, x[i, j]) + unserved[i] == d[i]
    capacity = gp.Equation(m, "capacity", domain=j)
    capacity[j] = gp.Sum(i, x[i, j]) <= cap[j] * ybar[j]
    strong = gp.Equation(m, "strong", domain=[i, j])
    strong[i, j] = x[i, j] <= d[i] * ybar[j]
    sub = [demand, capacity, strong]
    phase1 = gp.Model(m, "phase1", equations=sub, problem="LP", sense="min", objective=gp.Sum(i, unserved[i]))
    transport = gp.Sum((i, j), c[i, j] * x[i, j])
    phase2 = gp.Model(m, "phase2", equations=sub, problem="LP", sense="min", objective=transport)

    # master problem with the cuts constant + sum_j slope_j y_j <= theta (or <= 0)
    n = gp.Set(m, "n", records=[f"n{k}" for k in range(20)], description="cuts")
    active = gp.Set(m, "active", domain=n)
    optimality = gp.Parameter(m, "optimality", domain=n, description="1 for optimality cuts")
    constant = gp.Parameter(m, "constant", domain=n)
    slope = gp.Parameter(m, "slope", domain=[n, j])
    y = gp.Variable(m, "y", domain=j, type="binary")
    theta = gp.Variable(m, "theta", type="positive")
    cut = gp.Equation(m, "cut", domain=n)
    cut[n].where[active[n]] = constant[n] + gp.Sum(j, slope[n, j] * y[j]) <= optimality[n] * theta
    total = gp.Sum(j, f[j] * y[j]) + theta
    master = gp.Model(m, "master", equations=[cut], problem="MIP", sense="min", objective=total)

    upper = float("inf")
    for label in n.toList():
        master.solve(options=gp.Options(relative_optimality_gap=0))
        assert master.status == gp.ModelStatus.OptimalGlobal
        lower = master.objective_value
        if upper - lower <= 1e-6 * abs(lower):
            break
        ybar[j] = gp.math.Round(y.l[j])
        unserved.up[i] = gp.SpecialValues.POSINF
        phase1.solve()
        feasible = phase1.objective_value <= 1e-6
        if feasible:
            unserved.up[i] = 0
            phase2.solve()
            assert phase2.status == gp.ModelStatus.OptimalGlobal
            opened = [int(k) for k, v in ybar.toDict().items() if v > 0.5]
            cost = sum(FIXED_COST[k] for k in opened) + phase2.objective_value
            if cost < upper:
                upper, facilities = cost, opened
        active[label] = True
        optimality[label] = int(feasible)
        constant[label] = gp.Sum(i, d[i] * demand.m[i])
        slope[label, j] = cap[j] * capacity.m[j] + gp.Sum(i, d[i] * strong.m[i, j])
    else:
        raise RuntimeError("no convergence")
    return {"objective": upper, "lower_bound": lower, "facilities": facilities}


if __name__ == "__main__":
    print(solve())
