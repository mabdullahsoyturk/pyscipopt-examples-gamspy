"""Multi-commodity transportation: data sets and model."""

import gamspy as gp

COST = {1: [4, 6, 9], 2: [5, 4, 7], 3: [6, 3, 4], 4: [8, 5, 3], 5: [10, 8, 4]}
PRODUCE = {1: [2, 4], 2: [1, 2, 3], 3: [2, 3, 4]}
WEIGHT = {1: 5, 2: 2, 3: 3, 4: 4}
INSTANCES = {  # demand per customer and commodity, capacity, products of each plant, weights, cost
    "inst1": (
        {1: [80, 85, 300, 6], 2: [270, 160, 400, 7], 3: [250, 130, 350, 4], 4: [160, 60, 200, 3], 5: [180, 40, 150, 5]},
        [3000, 3000, 3000],
        PRODUCE,
        WEIGHT,
        COST,
    ),
    "inst2": (
        {1: [45], 2: [20], 3: [30], 4: [30]},
        [35, 50, 40],
        {1: [1], 2: [1], 3: [1]},
        {1: 1},
        {1: [8, 9, 14], 2: [6, 12, 9], 3: [10, 13, 16], 4: [9, 7, 5]},
    ),
    "inst3": (
        {1: [40, 30, 10], 2: [70, 100, 100], 3: [0, 0, 250], 4: [60, 100, 0], 5: [180, 0, 0]},
        [500, 500, 500],
        PRODUCE,
        WEIGHT,
        COST,
    ),
}


def transport(instance):
    demand, capacity, produce, weight, cost = INSTANCES[instance]
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"c{n}" for n in demand], description="customers")
    j = gp.Set(m, "j", records=[f"f{n}" for n in produce], description="facilities")
    k = gp.Set(m, "k", records=[f"k{n}" for n in weight], description="commodities")
    made = gp.Set(m, "made", domain=[j, k], records=[(f"f{a}", f"k{b}") for a, bs in produce.items() for b in bs])
    records = [(f"c{a}", f"k{n + 1}", v) for a, row in demand.items() for n, v in enumerate(row)]
    d = gp.Parameter(m, "d", domain=[i, k], records=records)
    cap = gp.Parameter(m, "cap", domain=j, records=[(f"f{n + 1}", v) for n, v in enumerate(capacity)])
    w = gp.Parameter(m, "w", domain=k, records=[(f"k{n}", v) for n, v in weight.items()])
    records = [(f"c{a}", f"f{n + 1}", v) for a, row in cost.items() for n, v in enumerate(row)]
    c = gp.Parameter(m, "c", domain=[i, j], records=records)
    ordered = gp.Set(m, "ordered", domain=k, records=[f"k{n + 1}" for n in range(len(demand[1]))])
    x = gp.Variable(m, "x", domain=[i, j, k], type="positive")
    meet = gp.Equation(m, "meet", domain=[i, k])
    meet[i, ordered[k]] = gp.Sum(j.where[made[j, k]], x[i, j, k]) == d[i, k]
    limit = gp.Equation(m, "limit", domain=j)
    limit[j] = gp.Sum(gp.Domain(i, k).where[made[j, k]], x[i, j, k]) <= cap[j]
    objective = gp.Sum(gp.Domain(i, j, k).where[made[j, k]], w[k] * c[i, j] * x[i, j, k])
    model = gp.Model(m, "mctransp", equations=[meet, limit], problem="LP", sense="min", objective=objective)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value
