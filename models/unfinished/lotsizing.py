"""Multi-item lot sizing: standard model with (l,S) cuts and facility location model (lotsizing.py).

Upstream adds violated (l,S) inequalities in a callback (written for Gurobi). Here they are added to
the LP relaxation in a loop before the integer program is solved. The instance with 15 periods and
6 products comes from the generator in the script.
"""

import json
from collections import defaultdict
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "lotsizing.json").read_text())
PERIODS = len(DATA["M"])
MAX_CUTS = 3000


def instance():
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, PERIODS + 1)], description="periods")
    p = gp.Set(m, "p", records=[f"p{n}" for n in sorted({row[1] for row in DATA["table"]})], description="products")
    columns = {
        name: gp.Parameter(m, name, domain=[t, p], records=[(f"t{r[0]}", f"p{r[1]}", r[n]) for r in DATA["table"]])
        for n, name in enumerate(DATA["columns"])
        if n >= 2
    }
    cap = gp.Parameter(m, "cap", domain=t, records=list(zip(t.toList(), DATA["M"])), description="capacity")
    y = gp.Variable(m, "y", domain=[t, p], type="binary", description="set-up")
    return m, t, p, *(columns[name] for name in "fgcdh"), cap, y


def violated_cuts(production, setup):
    """Members of the (l,S) inequalities violated by the solution: label -> (periods in L, D by period in S, rhs)."""
    d = defaultdict(dict)
    for period, product, _, _, _, demand, _ in DATA["table"]:
        d[f"p{product}"][period] = demand
    for product, demand in d.items():
        for last in range(1, PERIODS + 1):
            D = {s: sum(demand[r] for r in range(s, last + 1)) for s in range(1, last + 1)}
            in_s = {f"t{s}": D[s] for s in D if D[s] * setup[f"t{s}", product] < production[f"t{s}", product]}
            in_l = [f"t{s}" for s in D if f"t{s}" not in in_s]
            lhs = sum(production[s, product] for s in in_l) + sum(v * setup[s, product] for s, v in in_s.items())
            if lhs < D[1] - 1e-4:
                yield product, in_l, in_s, D[1]


def standard():
    m, t, p, f, g, c, d, h, cap, y = instance()
    x = gp.Variable(m, "x", domain=[t, p], type="positive", description="production")
    inventory = gp.Variable(m, "inventory", domain=[t, p], type="positive")
    capacity = gp.Equation(m, "capacity", domain=t)
    capacity[t] = gp.Sum(p, g[t, p] * y[t, p] + x[t, p]) <= cap[t]
    flow = gp.Equation(m, "flow", domain=[t, p])
    flow[t, p] = inventory[t.lag(1), p] + x[t, p] == inventory[t, p] + d[t, p]
    setup = gp.Equation(m, "setup", domain=[t, p])
    setup[t, p] = x[t, p] <= (cap[t] - g[t, p]) * y[t, p]
    tighten = gp.Equation(m, "tighten", domain=[t, p])
    tighten[t, p] = x[t, p] <= d[t, p] * y[t, p] + inventory[t, p]
    s = gp.Set(m, "s", records=[f"s{n}" for n in range(MAX_CUTS)], description="cuts")
    in_l = gp.Set(m, "in_l", domain=[s, t, p])
    in_s = gp.Parameter(m, "in_s", domain=[s, t, p])
    rhs = gp.Parameter(m, "rhs", domain=s)
    cut = gp.Equation(m, "cut", domain=s)
    cut[s].where[rhs[s]] = gp.Sum(in_l[s, t, p], x[t, p]) + gp.Sum((t, p), in_s[s, t, p] * y[t, p]) >= rhs[s]
    objective = gp.Sum((t, p), f[t, p] * y[t, p] + c[t, p] * x[t, p] + h[t, p] * inventory[t, p])
    equations = [capacity, flow, setup, tighten, cut]
    relaxed = gp.Model(m, "relaxed", equations=equations, problem="RMIP", sense="min", objective=objective)
    cuts = []
    while True:
        relaxed.solve()
        assert relaxed.status == gp.ModelStatus.OptimalGlobal
        new = list(violated_cuts(x.toDict(), y.toDict()))
        if not new:
            break
        cuts += new
        named = [(f"s{n}", *data) for n, data in enumerate(cuts)]
        in_l.setRecords([(label, period, product) for label, product, periods, _, _ in named for period in periods])
        in_s.setRecords([(label, k, product, v) for label, product, _, cover, _ in named for k, v in cover.items()])
        rhs.setRecords([(label, total) for label, *_, total in named])
    model = gp.Model(m, "mils", equations=equations, problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def facility_location():
    m, t, p, f, g, c, d, h, cap, y = instance()
    s, r = gp.Alias(m, "s", t), gp.Alias(m, "r", t)
    X = gp.Variable(m, "X", domain=[s, t, p], type="positive", description="production in s for demand in t")
    later = gp.Ord(s) <= gp.Ord(t)
    unit = gp.Parameter(m, "unit", domain=[s, t, p], description="variable plus holding cost")
    held = (gp.Ord(r) >= gp.Ord(s)) & (gp.Ord(r) < gp.Ord(t))
    unit[s, t, p].where[later] = c[s, p] + gp.Sum(r.where[held], h[r, p])
    capacity = gp.Equation(m, "capacity", domain=s)
    capacity[s] = gp.Sum(gp.Domain(t, p).where[later], X[s, t, p]) + gp.Sum(p, g[s, p] * y[s, p]) <= cap[s]
    demand = gp.Equation(m, "demand", domain=[t, p])
    demand[t, p] = gp.Sum(s.where[later], X[s, t, p]) == d[t, p]
    connect = gp.Equation(m, "connect", domain=[s, t, p])
    connect[s, t, p].where[later] = X[s, t, p] <= d[t, p] * y[s, p]
    objective = gp.Sum((t, p), f[t, p] * y[t, p]) + gp.Sum(gp.Domain(s, t, p).where[later], unit[s, t, p] * X[s, t, p])
    equations = [capacity, demand, connect]
    model = gp.Model(m, "mils_fl", equations=equations, problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {"standard": standard(), "facility_location": facility_location()}


if __name__ == "__main__":
    print(solve())
