"""Travelling salesman problem with cuts from maximum flows, 50 random points (tsp_flow.py).

After every solve the maximum flow from node 1 to each other node is computed, with the solution as
capacities. The flow problems of all sinks are independent and are solved as one LP; upstream solves
them one by one. If a flow is below 2, the duals of the flow conservation constraints give a minimum
cut and the constraint that at least two edges cross it is added. The master starts as an LP and
becomes an integer program when no cut is found. Upstream reads a TSPLIB file; the points used here
come from the generator in the script.
"""

import json
from pathlib import Path

import _finished  # noqa: F401
import gamspy as gp
from _tsp import distances

DATA = json.loads((Path(__file__).parents[2] / "data" / "tsp_flow.json").read_text())
MAX_CUTS = 200
EPS = 1e-6


def solve():
    costs = distances(DATA["x"], DATA["y"])
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, len(DATA["x"]) + 1))
    j = gp.Alias(m, "j", i)
    edge = gp.Set(m, "edge", domain=[i, j], records=list(costs))
    c = gp.Parameter(m, "c", domain=[i, j], records=[(*pair, v) for pair, v in costs.items()])
    x = gp.Variable(m, "x", domain=[i, j], type="binary")
    degree = gp.Equation(m, "degree", domain=i)
    degree[i] = gp.Sum(j.where[edge[i, j]], x[i, j]) + gp.Sum(j.where[edge[j, i]], x[j, i]) == 2
    s = gp.Set(m, "s", records=[f"s{n}" for n in range(MAX_CUTS)], description="cuts")
    active = gp.Set(m, "active", domain=s)
    crossing = gp.Set(m, "crossing", domain=[s, i, j], description="edges that cross a cut")
    cut = gp.Equation(m, "cut", domain=s)
    cut[active[s]] = gp.Sum(crossing[s, i, j], x[i, j]) >= 2
    masters = [
        gp.Model(
            m,
            f"master_{kind}",
            equations=[degree, cut],
            problem=kind,
            sense="min",
            objective=gp.Sum(edge[i, j], c[i, j] * x[i, j]),
        )
        for kind in ("RMIP", "MIP")
    ]

    k = gp.Alias(m, "k", i)
    sink = gp.Set(m, "sink", domain=k)
    sink[k] = gp.Ord(k) > 1
    capacity = gp.Parameter(m, "capacity", domain=[i, j])
    flow = gp.Variable(m, "flow", domain=[k, i, j])
    conserve = gp.Equation(m, "conserve", domain=[k, i])
    inner = (gp.Ord(i) > 1) & ~i.sameAs(k)
    outflow = gp.Sum(j.where[capacity[i, j]], flow[k, i, j]) - gp.Sum(j.where[capacity[j, i]], flow[k, j, i])
    conserve[sink[k], i].where[inner] = outflow == 0
    value = gp.Parameter(m, "value", domain=k)
    objective = gp.Sum(gp.Domain(sink[k], j).where[capacity["1", j]], flow[k, "1", j])
    maxflow = gp.Model(m, "maxflow", equations=[conserve], problem="LP", sense="max", objective=objective)

    labels, crossed = iter(s.toList()), []
    for master in masters:
        while True:
            master.solve(options=gp.Options(relative_optimality_gap=0))
            assert master.status == gp.ModelStatus.OptimalGlobal
            capacity[i, j] = x.l[i, j].where[edge[i, j] & (x.l[i, j] > EPS)]
            flow.lo[k, i, j] = -capacity[i, j]
            flow.up[k, i, j] = capacity[i, j]
            maxflow.solve()
            assert maxflow.status == gp.ModelStatus.OptimalGlobal
            value[k] = gp.Sum(j.where[capacity["1", j]], flow.l[k, "1", j])
            flows = value.toDict()
            short = [n for n in i.toList()[1:] if flows.get(n, 0) < 2 - EPS]
            if not short:
                break
            dual = conserve.records
            dual = dual[(dual["k"] == short[0]) & (dual["marginal"] <= -1 + EPS)]
            side = {"1", *dual["i"]}
            label = next(labels)
            active[label] = True
            crossed += [(label, a, b) for a, b in costs if (a in side) != (b in side)]
            crossing.setRecords(crossed)
    return {
        "objective": master.objective_value,
        "cuts": len({label for label, *_ in crossed}),
        "edges": [e for e, v in x.toDict().items() if v > EPS],
    }


if __name__ == "__main__":
    print(solve())
