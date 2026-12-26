"""Wine blending LP with dual values (lo_wines.py)."""

import gamspy as gp

INVENTORY = {"Alfrocheiro": 60, "Baga": 60, "Castelao": 30}
PROFIT = {"Dry": 15, "Medium": 18, "Sweet": 30}
USE = {"Alfrocheiro": [2, 1, 1], "Baga": [1, 2, 1], "Castelao": [0, 0, 1]}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(INVENTORY), description="grapes")
    j = gp.Set(m, "j", records=list(PROFIT), description="blends")
    stock = gp.Parameter(m, "stock", domain=i, records=list(INVENTORY.items()))
    profit = gp.Parameter(m, "profit", domain=j, records=list(PROFIT.items()))
    records = [(grape, blend, v) for grape, row in USE.items() for blend, v in zip(PROFIT, row)]
    use = gp.Parameter(m, "use", domain=[i, j], records=records)
    x = gp.Variable(m, "x", domain=j, type="positive")
    limit = gp.Equation(m, "limit", domain=i)
    limit[i] = gp.Sum(j, use[i, j] * x[j]) <= stock[i]
    model = gp.Model(m, "wines", equations=[limit], problem="LP", sense="max", objective=gp.Sum(j, profit[j] * x[j]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    dual = dict(zip(limit.records["i"], limit.records["marginal"]))
    return {"objective": model.objective_value, "x": x.toDict(), "dual": dual}


if __name__ == "__main__":
    print(solve())
