"""Capacitated vehicle routing with degree constraints and cuts added in a loop."""

import json
import math
from pathlib import Path

import _finished  # noqa: F401
import gamspy as gp
from _tsp import components

MAX_CUTS = 1000


def solve_vrp(name):
    """Node 1 is the depot."""
    data = json.loads((Path(__file__).parents[2] / "data" / f"{name}.json").read_text())
    nodes = [str(n + 1) for n in range(data["n"])]
    demand = dict(zip(nodes, data["q"]))
    m = gp.Container()
    i = gp.Set(m, "i", records=nodes)
    j = gp.Alias(m, "j", i)
    edge = gp.Set(m, "edge", domain=[i, j], records=[row[:2] for row in data["c"]])
    c = gp.Parameter(m, "c", domain=[i, j], records=data["c"])
    x = gp.Variable(m, "x", domain=[i, j], type="integer")
    x.up[i, j] = 1
    x.up["1", j] = 2  # a vehicle may visit a single customer
    depot = gp.Equation(m, "depot")
    depot[...] = gp.Sum(j.where[edge["1", j]], x["1", j]) == 2 * data["vehicles"]
    degree = gp.Equation(m, "degree", domain=i)
    neighbours = gp.Sum(j.where[edge[i, j]], x[i, j]) + gp.Sum(j.where[edge[j, i]], x[j, i])
    degree[i].where[gp.Ord(i) > 1] = neighbours == 2
    s = gp.Set(m, "s", records=[f"s{n}" for n in range(MAX_CUTS)], description="cuts")
    inside = gp.Set(m, "inside", domain=[s, i], description="customers of a cut")
    limit = gp.Parameter(m, "limit", domain=s)
    cut = gp.Equation(m, "cut", domain=s)
    pairs = gp.Domain(i, j).where[inside[s, i] & inside[s, j] & edge[i, j]]
    cut[s].where[limit[s]] = gp.Sum(pairs, x[i, j]) <= limit[s]
    objective = gp.Sum(edge[i, j], c[i, j] * x[i, j])
    model = gp.Model(m, "vrp", equations=[depot, degree, cut], problem="MIP", sense="min", objective=objective)
    cuts = []
    while True:
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        used = [e for e, v in x.toDict().items() if v > 0.5]
        edges = [e for e in used if e[0] != "1"]
        new = []
        for group in components(nodes[1:], edges):
            vehicles = math.ceil(sum(demand[v] for v in group) / data["Q"])
            size = sum(a in group for a, _ in edges)
            if len(group) >= 3 and (size >= len(group) or vehicles > 1):
                new.append((group, len(group) - vehicles))
        if not new:
            return {"objective": model.objective_value, "cuts": len(cuts), "edges": used}
        cuts += new
        inside.setRecords([(f"s{n}", v) for n, (group, _) in enumerate(cuts) for v in group])
        limit.setRecords([(f"s{n}", bound) for n, (_, bound) in enumerate(cuts)])
