"""Multi-item capacitated economic order quantity, piecewise-linear convex combination (eoq_en.py)."""

import gamspy as gp

ITEMS = {1: (300, 10, 10, 20), 2: (300, 10, 30, 40), 3: (300, 10, 50, 10)}  # F, h, d, w
W = 2000
A0, AK, K = 0.1, 10, 1000


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(K)], description="breakpoints")
    i = gp.Set(m, "i", records=list(ITEMS), description="items")
    F, h, d, w = (
        gp.Parameter(m, name, domain=i, records=[(item, row[n]) for item, row in ITEMS.items()])
        for n, name in enumerate(["F", "h", "d", "w"])
    )
    a = gp.Parameter(m, "a", domain=k, description="cycle time at breakpoint k")
    b = gp.Parameter(m, "b", domain=[i, k], description="cost at breakpoint k")
    a[k] = A0 + (AK - A0) / K * (gp.Ord(k) - 1)
    b[i, k] = F[i] / a[k] + h[i] * d[i] * a[k] / 2
    x = gp.Variable(m, "x", domain=i, type="positive", description="cycle time")
    c = gp.Variable(m, "c", domain=i, type="positive", description="cost")
    lam = gp.Variable(m, "lam", domain=[i, k], type="positive")
    lam.up[i, k] = 1
    convex = gp.Equation(m, "convex", domain=i)
    convex[i] = gp.Sum(k, lam[i, k]) == 1
    time = gp.Equation(m, "time", domain=i)
    time[i] = gp.Sum(k, a[k] * lam[i, k]) == x[i]
    cost = gp.Equation(m, "cost", domain=i)
    cost[i] = gp.Sum(k, b[i, k] * lam[i, k]) == c[i]
    capacity = gp.Equation(m, "capacity", definition=gp.Sum(i, w[i] * d[i] * x[i]) <= W)
    model = gp.Model(
        m, "eoq", equations=[convex, time, cost, capacity], problem="LP", sense="min", objective=gp.Sum(i, c[i])
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "cycle_time": x.toDict()}


if __name__ == "__main__":
    print(solve())
