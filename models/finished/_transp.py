"""Transportation model."""

import gamspy as gp


def transport(demand, capacity, cost):
    """`cost` holds one row per customer with the unit cost from each facility."""
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"c{n + 1}" for n in range(len(demand))], description="customers")
    j = gp.Set(m, "j", records=[f"f{n + 1}" for n in range(len(capacity))], description="facilities")
    d = gp.Parameter(m, "d", domain=i, records=list(zip(i.toList(), demand)))
    cap = gp.Parameter(m, "cap", domain=j, records=list(zip(j.toList(), capacity)))
    records = [(f"c{a + 1}", f"f{b + 1}", v) for a, row in enumerate(cost) for b, v in enumerate(row)]
    c = gp.Parameter(m, "c", domain=[i, j], records=records)
    x = gp.Variable(m, "x", domain=[i, j], type="positive")
    meet = gp.Equation(m, "meet", domain=i)
    meet[i] = gp.Sum(j, x[i, j]) == d[i]
    limit = gp.Equation(m, "limit", domain=j)
    limit[j] = gp.Sum(i, x[i, j]) <= cap[j]
    objective = gp.Sum((i, j), c[i, j] * x[i, j])
    model = gp.Model(m, "transport", equations=[meet, limit], problem="LP", sense="min", objective=objective)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


INSTANCE_1 = [80, 270, 250, 160, 180], [500, 500, 500], [[4, 6, 9], [5, 4, 7], [6, 3, 4], [8, 5, 3], [10, 8, 4]]
INSTANCE_2 = [45, 20, 30, 30], [35, 50, 40], [[8, 9, 14], [6, 12, 9], [10, 13, 16], [9, 7, 5]]
