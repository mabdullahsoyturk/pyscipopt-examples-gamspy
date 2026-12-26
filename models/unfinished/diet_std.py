"""Diet problem with integer dishes and tight nutrient limits (diet_std.py).

The instance is infeasible, also upstream, where the script reports this.
"""

import gamspy as gp

NUTRIENTS = {  # minimum and maximum intake
    "Cal": (2000, 3000),
    "Carbo": (300, 375),
    "Protein": (50, 60),
    "VitA": (500, 750),
    "VitC": (85, 100),
    "Calc": (660, 900),
    "Iron": (6.0, 7.5),
}
FOODS = {  # cost and composition
    "CQPounder": (360, [556, 39, 30, 147, 10, 221, 2.4]),
    "Big Mac": (320, [556, 46, 26, 97, 9, 142, 2.4]),
    "FFilet": (270, [356, 42, 14, 28, 1, 76, 0.7]),
    "Chicken": (290, [431, 45, 20, 9, 2, 37, 0.9]),
    "Fries": (190, [249, 30, 3, 0, 5, 7, 0.6]),
    "Milk": (170, [138, 10, 7, 80, 2, 227, 0]),
    "VegJuice": (100, [69, 17, 1, 750, 2, 18, 0]),
}


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=list(FOODS), description="foods")
    i = gp.Set(m, "i", records=list(NUTRIENTS), description="nutrients")
    c = gp.Parameter(m, "c", domain=j, records=[(food, cost) for food, (cost, _) in FOODS.items()])
    content = [(food, n, v) for food, (_, row) in FOODS.items() for n, v in zip(NUTRIENTS, row)]
    d = gp.Parameter(m, "d", domain=[j, i], records=content)
    a = gp.Parameter(m, "a", domain=i, records=[(n, v[0]) for n, v in NUTRIENTS.items()])
    b = gp.Parameter(m, "b", domain=i, records=[(n, v[1]) for n, v in NUTRIENTS.items()])
    x = gp.Variable(m, "x", domain=j, type="integer")
    z = gp.Variable(m, "z", domain=i, description="intake")
    z.lo[i], z.up[i] = a[i], b[i]
    nutrition = gp.Equation(m, "nutrition", domain=i)
    nutrition[i] = gp.Sum(j, d[j, i] * x[j]) == z[i]
    model = gp.Model(m, "diet", equations=[nutrition], problem="MIP", sense="min", objective=gp.Sum(j, c[j] * x[j]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    if model.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleGlobal):
        return {"status": "infeasible"}
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"status": "optimal", "objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
