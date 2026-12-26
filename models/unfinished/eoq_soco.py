"""Multi-item capacitated economic order quantity as a second-order cone program (eoq_soco.py)."""

import gamspy as gp

ITEMS = {1: (300, 10, 10, 20), 2: (300, 10, 30, 40), 3: (300, 10, 50, 10)}  # F, h, d, w
W = 2000


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(ITEMS), description="items")
    F, h, d, w = (
        gp.Parameter(m, name, domain=i, records=[(item, row[n]) for item, row in ITEMS.items()])
        for n, name in enumerate(["F", "h", "d", "w"])
    )
    T = gp.Variable(m, "T", domain=i, type="positive", description="cycle time")
    c = gp.Variable(m, "c", domain=i, type="positive", description="ordering cost per time")
    cone = gp.Equation(m, "cone", domain=i)
    cone[i] = F[i] <= c[i] * T[i]
    capacity = gp.Equation(m, "capacity", definition=gp.Sum(i, w[i] * d[i] * T[i]) <= W)
    objective = gp.Sum(i, c[i] + h[i] * d[i] * T[i] * 0.5)
    model = gp.Model(m, "eoq", equations=[cone, capacity], problem="QCP", sense="min", objective=objective)
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-11})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal)
    return {"objective": model.objective_value, "cycle_time": T.toDict()}


if __name__ == "__main__":
    print(solve())
