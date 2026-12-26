"""Single-item lot sizing: standard MIP and (l,S) cutting planes on the LP relaxation."""

import gamspy as gp

DATA = {1: (3, 1, 5, 1), 2: (3, 1, 7, 1), 3: (3, 3, 3, 1), 4: (3, 3, 6, 1), 5: (3, 3, 4, 1)}  # f, c, d, h
MAX_CUTS = 100


def lot_sizing(cutting_planes):
    m = gp.Container()
    t = gp.Set(m, "t", records=list(DATA), description="periods")
    f, c, d, h = (
        gp.Parameter(m, name, domain=t, records=[(period, row[n]) for period, row in DATA.items()])
        for n, name in enumerate(["f", "c", "d", "h"])
    )
    big_m = sum(row[2] for row in DATA.values())
    y = gp.Variable(m, "y", domain=t, type="binary", description="set-up")
    x = gp.Variable(m, "x", domain=t, type="positive", description="production")
    inventory = gp.Variable(m, "inventory", domain=t, type="positive")
    x.up[t] = big_m
    setup = gp.Equation(m, "setup", domain=t)
    setup[t] = x[t] <= big_m * y[t]
    flow = gp.Equation(m, "flow", domain=t)
    flow[t] = inventory[t.lag(1)] + x[t] == inventory[t] + d[t]
    objective = gp.Sum(t, f[t] * y[t] + c[t] * x[t] + h[t] * inventory[t])
    if not cutting_planes:
        model = gp.Model(m, "sils", equations=[setup, flow], problem="MIP", sense="min", objective=objective)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value

    n = gp.Set(m, "n", records=[f"n{k}" for k in range(MAX_CUTS)], description="cuts")
    production = gp.Parameter(m, "production", domain=[n, t], description="1 for periods in L")
    cover = gp.Parameter(m, "cover", domain=[n, t], description="demand D(t,l) for periods in S")
    rhs = gp.Parameter(m, "rhs", domain=n)
    cut = gp.Equation(m, "cut", domain=n)
    cut[n].where[rhs[n]] = gp.Sum(t, production[n, t] * x[t] + cover[n, t] * y[t]) >= rhs[n]
    model = gp.Model(m, "sils_cut", equations=[setup, flow, cut], problem="RMIP", sense="min", objective=objective)
    labels = iter(n.toList())
    while True:
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        xl, yl = ({int(k): v for k, v in var.toDict().items()} for var in (x, y))
        found = False
        for last in DATA:
            demand = {s: sum(DATA[r][2] for r in range(s, last + 1)) for s in range(1, last + 1)}
            S = [s for s in demand if demand[s] * yl[s] < xl[s]]
            if sum(demand[s] * yl[s] if s in S else xl[s] for s in demand) < demand[1] - 1e-6:
                label = next(labels)
                for s in demand:
                    if s in S:
                        cover[label, str(s)] = demand[s]
                    else:
                        production[label, str(s)] = 1
                rhs[label] = demand[1]
                found = True
        if not found:
            return model.objective_value
