"""Symmetric travelling salesman problem with subtour elimination constraints added in a loop."""

import math

import gamspy as gp

MAX_CUTS = 400


def components(nodes, edges):
    """Connected components of a graph."""
    parent = {v: v for v in nodes}

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b in edges:
        parent[root(a)] = root(b)
    groups = {}
    for v in nodes:
        groups.setdefault(root(v), []).append(v)
    return list(groups.values())


def distances(xs, ys):
    """Euclidean distances between points, for a < b."""
    points = [(str(n + 1), p) for n, p in enumerate(zip(xs, ys))]
    return {(a, b): math.dist(p, q) for n, (a, p) in enumerate(points) for b, q in points[n + 1 :]}


def solve_tsp(costs, relax_first):
    """Shortest tour for `costs[a, b]`, a before b. With `relax_first` cuts are added to the LP relaxation first."""
    nodes = list(dict.fromkeys(v for pair in costs for v in pair))
    m = gp.Container()
    i = gp.Set(m, "i", records=nodes)
    j = gp.Alias(m, "j", i)
    edge = gp.Set(m, "edge", domain=[i, j])
    edge[i, j] = gp.Ord(i) < gp.Ord(j)
    c = gp.Parameter(m, "c", domain=[i, j], records=[(*pair, v) for pair, v in costs.items()])
    x = gp.Variable(m, "x", domain=[i, j], type="binary")
    degree = gp.Equation(m, "degree", domain=i)
    degree[i] = gp.Sum(j.where[edge[i, j]], x[i, j]) + gp.Sum(j.where[edge[j, i]], x[j, i]) == 2
    s = gp.Set(m, "s", records=[f"s{n}" for n in range(MAX_CUTS)], description="cuts")
    inside = gp.Set(m, "inside", domain=[s, i], description="node set of a cut")
    size = gp.Parameter(m, "size", domain=s)
    subtour = gp.Equation(m, "subtour", domain=s)
    subtour[s].where[size[s]] = (
        gp.Sum(gp.Domain(i, j).where[inside[s, i] & inside[s, j] & edge[i, j]], x[i, j]) <= size[s] - 1
    )
    objective = gp.Sum(edge[i, j], c[i, j] * x[i, j])
    models = [
        gp.Model(m, f"tsp_{kind}", equations=[degree, subtour], problem=kind, sense="min", objective=objective)
        for kind in (["RMIP", "MIP"] if relax_first else ["MIP"])
    ]
    cuts = []
    for model in models:
        while True:
            model.solve(options=gp.Options(relative_optimality_gap=0))
            assert model.status == gp.ModelStatus.OptimalGlobal
            chosen = [e for e, v in x.toDict().items() if v > 1e-6]
            groups = components(nodes, chosen)
            if len(groups) == 1:
                break
            cuts += groups
            inside.setRecords([(f"s{n}", v) for n, group in enumerate(cuts) for v in group])
            size.setRecords([(f"s{n}", len(group)) for n, group in enumerate(cuts)])
    return {"objective": model.objective_value, "cuts": len(cuts), "edges": chosen}
