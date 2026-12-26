"""Modern diet: as many different dishes as possible within nutrient limits (diet.py)."""

import gamspy as gp

NUTRIENTS = ["Cal", "Carbo", "Protein", "VitA", "VitC", "Calc", "Iron"]
MINIMUM = [2000, 350, 55, 100, 100, 100, 100]
FOODS = {  # cost and composition
    "QPounder": (1.84, [510, 34, 28, 15, 6, 30, 20]),
    "McLean": (2.19, [370, 35, 24, 15, 10, 20, 20]),
    "Big Mac": (1.84, [500, 42, 25, 6, 2, 25, 20]),
    "FFilet": (1.44, [370, 38, 14, 2, 0, 15, 10]),
    "Chicken": (2.29, [400, 42, 31, 8, 15, 15, 8]),
    "Fries": (0.77, [220, 26, 3, 0, 15, 0, 2]),
    "McMuffin": (1.29, [345, 27, 15, 4, 0, 20, 15]),
    "1% LFMilk": (0.60, [110, 12, 9, 10, 4, 30, 0]),
    "OrgJuice": (0.72, [80, 20, 1, 2, 120, 2, 2]),
}


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=list(FOODS), description="foods")
    i = gp.Set(m, "i", records=NUTRIENTS, description="nutrients")
    c = gp.Parameter(m, "c", domain=j, records=[(food, cost) for food, (cost, _) in FOODS.items()])
    content = [(food, n, v) for food, (_, row) in FOODS.items() for n, v in zip(NUTRIENTS, row)]
    d = gp.Parameter(m, "d", domain=[j, i], records=content)
    a = gp.Parameter(m, "a", domain=i, records=list(zip(NUTRIENTS, MINIMUM)))
    x = gp.Variable(m, "x", domain=j, type="integer", description="number of dishes")
    y = gp.Variable(m, "y", domain=j, type="binary", description="food is eaten")
    z = gp.Variable(m, "z", domain=i, description="intake")
    v = gp.Variable(m, "v", type="positive", description="amount spent")
    z.lo[i] = a[i]
    z.up["Carbo"] = 375
    nutrition = gp.Equation(m, "nutrition", domain=i)
    nutrition[i] = gp.Sum(j, d[j, i] * x[j]) == z[i]
    spent = gp.Equation(m, "spent", definition=gp.Sum(j, c[j] * x[j]) == v)
    eat = gp.Equation(m, "eat", domain=j)
    eat[j] = y[j] <= x[j]
    model = gp.Model(
        m, "diet", equations=[nutrition, spent, eat], problem="MIP", sense="max", objective=gp.Sum(j, y[j])
    )
    dishes = {}
    for limit in [None, 3500, 3000, 2500]:
        z.up["Cal"] = gp.SpecialValues.POSINF if limit is None else limit
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        dishes[str(limit)] = model.objective_value
    return {"dishes": dishes}


if __name__ == "__main__":
    print(solve())
