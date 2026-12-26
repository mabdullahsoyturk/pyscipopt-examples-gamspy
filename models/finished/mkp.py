"""Multi-constrained knapsack (mkp.py)."""

import gamspy as gp

VALUE = {1: 16, 2: 19, 3: 23, 4: 28}
WEIGHT = {"d1": [2, 3, 4, 5], "d2": [3000, 3500, 5100, 7200]}
CAPACITY = {"d1": 7, "d2": 10000}


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(CAPACITY), description="dimensions")
    j = gp.Set(m, "j", records=list(VALUE), description="items")
    v = gp.Parameter(m, "v", domain=j, records=list(VALUE.items()))
    a = gp.Parameter(
        m, "a", domain=[i, j], records=[(d, k, w) for d, row in WEIGHT.items() for k, w in zip(VALUE, row)]
    )
    b = gp.Parameter(m, "b", domain=i, records=list(CAPACITY.items()))
    x = gp.Variable(m, "x", domain=j, type="binary")
    capacity = gp.Equation(m, "capacity", domain=i)
    capacity[i] = gp.Sum(j, a[i, j] * x[j]) <= b[i]
    model = gp.Model(m, "mkp", equations=[capacity], problem="MIP", sense="max", objective=gp.Sum(j, v[j] * x[j]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "items": [int(k) for k, u in x.toDict().items() if u > 0.5]}


if __name__ == "__main__":
    print(solve())
