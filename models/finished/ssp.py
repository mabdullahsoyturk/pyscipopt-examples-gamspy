"""Maximum stable set in a random graph (ssp.py)."""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "ssp.json").read_text())


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, DATA["nodes"] + 1))
    j = gp.Alias(m, "j", i)
    edge = gp.Set(m, "edge", domain=[i, j], records=DATA["edges"])
    x = gp.Variable(m, "x", domain=i, type="binary")
    conflict = gp.Equation(m, "conflict", domain=[i, j])
    conflict[edge[i, j]] = x[i] + x[j] <= 1
    model = gp.Model(m, "ssp", equations=[conflict], problem="MIP", sense="max", objective=gp.Sum(i, x[i]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "stable_set": [int(k) for k, v in x.toDict().items() if v > 0.5]}


if __name__ == "__main__":
    print(solve())
