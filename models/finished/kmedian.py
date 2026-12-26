"""k-median problem: 200 random points, 20 facilities (kmedian.py)."""

import json
import math
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "kmedian.json").read_text())


def solve():
    points = list(enumerate(zip(DATA["x"], DATA["y"])))
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(points)), description="customers")
    j = gp.Alias(m, "j", i)
    distances = [(a, b, math.dist(p, q)) for a, p in points for b, q in points]
    c = gp.Parameter(m, "c", domain=[i, j], records=distances)
    x = gp.Variable(m, "x", domain=[i, j], type="binary")
    y = gp.Variable(m, "y", domain=j, type="binary")
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(j, x[i, j]) == 1
    strong = gp.Equation(m, "strong", domain=[i, j])
    strong[i, j] = x[i, j] <= y[j]
    facilities = gp.Equation(m, "facilities", definition=gp.Sum(j, y[j]) == DATA["k"])
    model = gp.Model(
        m,
        "kmedian",
        equations=[assign, strong, facilities],
        problem="MIP",
        sense="min",
        objective=gp.Sum((i, j), c[i, j] * x[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "facilities": [int(k) for k, v in y.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
