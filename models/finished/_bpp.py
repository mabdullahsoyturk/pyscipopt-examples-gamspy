"""Bin packing model of Martello and Toth."""

import gamspy as gp


def first_fit_decreasing(sizes, capacity):
    remaining, bins = [], []
    for size in sorted(sizes, reverse=True):
        for k, free in enumerate(remaining):
            if free >= size:
                remaining[k] -= size
                bins[k].append(size)
                break
        else:
            remaining.append(capacity - size)
            bins.append([size])
    return bins


def solve_bin_packing(sizes, capacity):
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{n}" for n in range(len(sizes))], description="items")
    bins = first_fit_decreasing(sizes, capacity)
    j = gp.Set(m, "j", records=[f"j{n}" for n in range(len(bins))], description="bins")
    s = gp.Parameter(m, "s", domain=i, records=[(f"i{n}", size) for n, size in enumerate(sizes)])
    x = gp.Variable(m, "x", domain=[i, j], type="sos1")
    x.up[i, j] = 1
    y = gp.Variable(m, "y", domain=j, type="binary")
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(j, x[i, j]) == 1
    capac = gp.Equation(m, "capac", domain=j)
    capac[j] = gp.Sum(i, s[i] * x[i, j]) <= capacity * y[j]
    strong = gp.Equation(m, "strong", domain=[i, j])
    strong[i, j] = x[i, j] <= y[j]
    tie_break = gp.Equation(m, "tie_break", domain=j)
    tie_break[j].where[~j.last] = y[j] >= y[j.lead(1)]
    model = gp.Model(m, "bpp", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(j, y[j]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    packed = {}
    for (item, bin_), value in x.toDict().items():
        if value > 0.5:
            packed.setdefault(bin_, []).append(sizes[int(item[1:])])
    return model.objective_value, sorted(sorted(b) for b in packed.values())
