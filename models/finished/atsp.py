"""Asymmetric travelling salesman problem: MTZ, lifted MTZ, single- and multi-commodity flow (atsp.py)."""

import gamspy as gp

COST = [
    [0, 1989, 102, 102, 103],
    [104, 0, 11, 104, 108],
    [107, 108, 0, 19, 102],
    [109, 102, 107, 0, 15],
    [13, 103, 104, 101, 0],
]


def assignment():
    """Assignment part shared by all formulations."""
    m = gp.Container()
    nodes = [str(k + 1) for k in range(len(COST))]
    i = gp.Set(m, "i", records=nodes)
    j = gp.Alias(m, "j", i)
    arc = gp.Set(m, "arc", domain=[i, j], records=[(a, b) for a in nodes for b in nodes if a != b])
    records = [(a, b, COST[r][s]) for r, a in enumerate(nodes) for s, b in enumerate(nodes)]
    c = gp.Parameter(m, "c", domain=[i, j], records=records)
    x = gp.Variable(m, "x", domain=[i, j], type="binary")
    leave = gp.Equation(m, "leave", domain=i)
    leave[i] = gp.Sum(j.where[arc[i, j]], x[i, j]) == 1
    enter = gp.Equation(m, "enter", domain=i)
    enter[i] = gp.Sum(j.where[arc[j, i]], x[j, i]) == 1
    return m, i, j, arc, x, gp.Sum(arc[i, j], c[i, j] * x[i, j])


def optimum(m, objective):
    model = gp.Model(m, "atsp", equations=m.getEquations(), problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def mtz(lifted=False):
    m, i, j, arc, x, objective = assignment()
    n = len(COST)
    u = gp.Variable(m, "u", domain=i, type="positive")
    u.up[i] = n - 1
    order = gp.Equation(m, "order", domain=[i, j])
    inner = arc[i, j] & (gp.Ord(j) > 1)
    if not lifted:
        order[i, j].where[inner] = u[i] - u[j] + (n - 1) * x[i, j] <= n - 2
        return optimum(m, objective)
    order[i, j].where[inner] = u[i] - u[j] + (n - 1) * x[i, j] + (n - 3) * x[j, i] <= n - 2
    lower = gp.Equation(m, "lower", domain=i)
    lower[i].where[gp.Ord(i) > 1] = -x["1", i] - u[i] + (n - 3) * x[i, "1"] <= -2
    upper = gp.Equation(m, "upper", domain=i)
    upper[i].where[gp.Ord(i) > 1] = -x[i, "1"] + u[i] + (n - 3) * x["1", i] <= n - 2
    return optimum(m, objective)


def scf():
    m, i, j, arc, x, objective = assignment()
    n = len(COST)
    cap = gp.Parameter(m, "cap", domain=i, description="capacity of the arcs leaving i")
    cap[i] = n - 2
    cap["1"] = n - 1
    f = gp.Variable(m, "f", domain=[i, j], type="positive")
    f.up[i, j] = cap[i]
    out = gp.Equation(m, "out")
    out[...] = gp.Sum(j.where[arc["1", j]], f["1", j]) == n - 1
    balance = gp.Equation(m, "balance", domain=i)
    inflow, outflow = gp.Sum(j.where[arc[j, i]], f[j, i]), gp.Sum(j.where[arc[i, j]], f[i, j])
    balance[i].where[gp.Ord(i) > 1] = inflow - outflow == 1
    link = gp.Equation(m, "link", domain=[i, j])
    link[i, j].where[arc[i, j] & (gp.Ord(j) > 1)] = f[i, j] <= cap[i] * x[i, j]
    return optimum(m, objective)


def mcf():
    m, i, j, arc, x, objective = assignment()
    k = gp.Alias(m, "k", i)
    used = gp.Set(m, "used", domain=[i, j, k], description="commodity k may use arc (i,j)")
    used[i, j, k] = arc[i, j] & (gp.Ord(j) > 1) & (gp.Ord(k) > 1) & ~i.sameAs(k)
    f = gp.Variable(m, "f", domain=[i, j, k], type="positive")
    f.up[i, j, k] = 1
    out = gp.Equation(m, "out", domain=k)
    out[k].where[gp.Ord(k) > 1] = gp.Sum(i.where[used["1", i, k]], f["1", i, k]) == 1
    into = gp.Equation(m, "into", domain=k)
    into[k].where[gp.Ord(k) > 1] = gp.Sum(i.where[used[i, k, k]], f[i, k, k]) == 1
    balance = gp.Equation(m, "balance", domain=[i, k])
    inflow, outflow = gp.Sum(j.where[used[j, i, k]], f[j, i, k]), gp.Sum(j.where[used[i, j, k]], f[i, j, k])
    balance[i, k].where[(gp.Ord(k) > 1) & (gp.Ord(i) > 1) & ~i.sameAs(k)] = inflow == outflow
    link = gp.Equation(m, "link", domain=[i, j, k])
    link[i, j, k].where[used[i, j, k]] = f[i, j, k] <= x[i, j]
    return optimum(m, objective)


def solve():
    return {"mtz": mtz(), "mtz_strong": mtz(lifted=True), "scf": scf(), "mcf": mcf()}


if __name__ == "__main__":
    print(solve())
