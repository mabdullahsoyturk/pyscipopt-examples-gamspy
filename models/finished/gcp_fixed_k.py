"""Graph colouring by bisection on the number of colours (gcp_fixed_k.py).

For a fixed number of colours the model minimises the number of edges with equal ends. As
upstream, solutions with one or more such edges are cut off by an objective limit of 0.1.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "gcp_fixed_k.json").read_text())


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, DATA["nodes"] + 1), description="nodes")
    j = gp.Alias(m, "j", i)
    edge = gp.Set(m, "edge", domain=[i, j], records=DATA["edges"])
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(DATA["nodes"])], description="colours")
    allowed = gp.Set(m, "allowed", domain=k)
    x = gp.Variable(m, "x", domain=[i, k], type="binary")
    z = gp.Variable(m, "z", domain=[i, j], type="binary", description="edge with equal colours")
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(allowed[k], x[i, k]) == 1
    bad_edge = gp.Equation(m, "bad_edge", domain=[i, j, k])
    bad_edge[edge[i, j], allowed[k]] = x[i, k] + x[j, k] <= 1 + z[i, j]
    objective = gp.Sum(edge[i, j], z[i, j])
    model = gp.Model(m, "gcp", equations=[assign, bad_edge], problem="MIP", sense="min", objective=objective)
    lower, upper, coloring = 0, DATA["nodes"], {}
    while upper - lower > 1:
        colors = (upper + lower) // 2
        allowed[k] = gp.Ord(k) <= colors
        model.solve(options=gp.Options(relative_optimality_gap=0, cutoff=0.1))
        if model.status == gp.ModelStatus.OptimalGlobal:
            upper = colors
            coloring = {int(n): int(c[1:]) for (n, c), v in x.toDict().items() if v > 0.5}
        else:
            assert model.status in (gp.ModelStatus.IntegerInfeasible, gp.ModelStatus.InfeasibleGlobal), model.status
            lower = colors
    return {"colors": upper, "coloring": coloring}


if __name__ == "__main__":
    print(solve())
