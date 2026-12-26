"""Cutting stock by column generation, Gilmore and Gomory (cutstock.py).

The final integer program uses the generated patterns only, so in general it is a heuristic. In
both examples its value equals the rounded-up LP bound and is therefore optimal. The comparison
with the bin packing model at the end of the upstream script is not repeated.
"""

import gamspy as gp

EXAMPLES = {  # widths, quantities, roll width
    "example1": ([20, 45, 50, 55, 75], [48, 35, 24, 10, 8], 110),
    "example2": ([2, 3, 4, 5, 6, 7, 8], [4, 2, 6, 6, 2, 2, 2], 9),
}
MAX_PATTERNS = 100


def cutting_stock(widths, quantities, roll):
    m = gp.Container()
    p = gp.Set(m, "p", records=[f"p{n}" for n in range(MAX_PATTERNS)], description="patterns")
    i = gp.Set(m, "i", records=[f"i{n}" for n in range(len(widths))], description="items")
    w = gp.Parameter(m, "w", domain=i, records=list(zip(i.toList(), widths)))
    q = gp.Parameter(m, "q", domain=i, records=list(zip(i.toList(), quantities)))
    known = gp.Set(m, "known", domain=p)
    known[p] = gp.Ord(p) <= gp.Card(i)
    count = gp.Parameter(m, "count", domain=[p, i], description="items of width i in pattern p")
    count[p, i].where[gp.Ord(p) == gp.Ord(i)] = gp.math.floor(roll / w[i])

    x = gp.Variable(m, "x", domain=p, type="integer")
    order = gp.Equation(m, "order", domain=i)
    order[i] = gp.Sum(known[p], count[p, i] * x[p]) >= q[i]
    rolls = gp.Sum(known[p], x[p])
    relaxed = gp.Model(m, "relaxed", equations=[order], problem="RMIP", sense="min", objective=rolls)
    integer = gp.Model(m, "integer_master", equations=[order], problem="MIP", sense="min", objective=rolls)

    y = gp.Variable(m, "y", domain=i, type="integer")
    y.up[i] = q[i]
    dual = gp.Parameter(m, "dual", domain=i)
    width = gp.Equation(m, "width", definition=gp.Sum(i, w[i] * y[i]) <= roll)
    value = gp.Sum(i, dual[i] * y[i])
    knapsack = gp.Model(m, "knapsack", equations=[width], problem="MIP", sense="max", objective=value)

    exact = gp.Options(relative_optimality_gap=0)
    for label in p.toList()[len(widths) :]:
        relaxed.solve()
        assert relaxed.status == gp.ModelStatus.OptimalGlobal
        dual[i] = order.m[i]
        knapsack.solve(options=exact)
        assert knapsack.status == gp.ModelStatus.OptimalGlobal
        if knapsack.objective_value < 1 + 1e-6:
            break
        count[label, i] = gp.math.Round(y.l[i])
        known[label] = True
    else:
        raise RuntimeError("too many patterns")
    lp_objective = relaxed.objective_value
    integer.solve(options=exact)
    assert integer.status == gp.ModelStatus.OptimalGlobal
    return {"lp_objective": lp_objective, "rolls": round(integer.objective_value)}


def solve():
    return {name: cutting_stock(*data) for name, data in EXAMPLES.items()}


if __name__ == "__main__":
    print(solve())
