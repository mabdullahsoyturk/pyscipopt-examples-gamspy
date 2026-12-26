"""Facility location with square-root costs: data and piecewise-linear model."""

import json
from pathlib import Path

import _finished  # noqa: F401
import gamspy as gp
from _piecewise import FORMULATIONS, convex_comb_dis


class Instance:
    """Sets and parameters of an instance in a new container."""

    def __init__(self, name, intervals):
        data = json.loads((Path(__file__).parents[2] / "data" / f"{name}.json").read_text())
        self.m = m = gp.Container()
        self.k = gp.Set(m, "k", records=[f"k{n}" for n in range(intervals + 1)], description="breakpoints")
        self.i = i = gp.Set(m, "i", records=[f"c{n}" for n, _ in data["d"]], description="customers")
        self.j = j = gp.Set(m, "j", records=[f"f{n}" for n, _ in data["M"]], description="facilities")
        self.d = gp.Parameter(m, "d", domain=i, records=[(f"c{n}", v) for n, v in data["d"]])
        self.cap = gp.Parameter(m, "cap", domain=j, records=[(f"f{n}", v) for n, v in data["M"]])
        self.f = gp.Parameter(m, "f", domain=j, records=[(f"f{n}", v) for n, v in data["f"]])
        self.c = gp.Parameter(m, "c", domain=[i, j], records=[(f"c{a}", f"f{b}", v) for a, b, v in data["c"]])


def piecewise_model(name, intervals, formulation, strong=False):
    """Cost f sqrt(X) of the volume X of a facility, interpolated between equidistant points."""
    data = Instance(name, intervals)
    m, i, j, k, d, c = data.m, data.i, data.j, data.k, data.d, data.c
    point = gp.Set(m, "point", domain=[j, k])
    point[j, k] = True
    a = gp.Parameter(m, "a", domain=[j, k])
    b = gp.Parameter(m, "b", domain=[j, k])
    a[j, k] = data.cap[j] * (gp.Ord(k) - 1) / intervals
    b[j, k] = data.f[j] * gp.math.sqrt(a[j, k])
    x = gp.Variable(m, "x", domain=[i, j], type="positive")

    def strengthen(segment, z):
        link = gp.Equation(m, "link", domain=[i, j])
        link[i, j] = x[i, j] <= gp.Sum(k.where[segment[j, k]], gp.math.Min(d[i], a[j, k.lead(1)]) * z[j, k])

    if strong:
        volume, cost = convex_comb_dis(m, j, k, point, a, b, strong=strengthen)
    else:
        volume, cost = FORMULATIONS[formulation](m, j, k, point, a, b)
    demand = gp.Equation(m, "demand", domain=i)
    demand[i] = gp.Sum(j, x[i, j]) == d[i]
    total = gp.Equation(m, "total", domain=j)
    total[j] = gp.Sum(i, x[i, j]) == volume[j]
    objective = gp.Sum(j, cost[j]) + gp.Sum((i, j), c[i, j] * x[i, j])
    model = gp.Model(m, "flp_nonlinear", equations=m.getEquations(), problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value
