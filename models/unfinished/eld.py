"""Economic load dispatch with valve-point loading, piecewise-linear lower approximation (eld.py).

The 13-unit system with 100 breakpoints between valve points, for the two demands named in the
script. The upstream functions eld_complete and eld_another write the same model. The 40-unit
data set cannot be used upstream (eld40 returns an undefined name) and is left out.
"""

import math

import _finished  # noqa: F401
import gamspy as gp
from _piecewise import convex_comb_sos

UNITS = {  # a, b, c, e, f, minimum and maximum power
    1: (550, 8.1, 0.00028, 300, 0.035, 0, 680),
    2: (309, 8.1, 0.00056, 200, 0.042, 0, 360),
    3: (307, 8.1, 0.00056, 200, 0.042, 0, 360),
    **{u: (240, 7.74, 0.00324, 150, 0.063, 60, 180) for u in range(4, 10)},
    10: (126, 8.6, 0.00284, 100, 0.084, 40, 120),
    11: (126, 8.6, 0.00284, 100, 0.084, 40, 120),
    12: (126, 8.6, 0.00284, 100, 0.084, 55, 120),
    13: (126, 8.6, 0.00284, 100, 0.084, 55, 120),
}
BREAKPOINTS = 100


def fuel_cost(unit, p):
    a, b, c, e, f, p_min, _ = UNITS[unit]
    return a + b * p + c * p * p + abs(e * math.sin(f * (p_min - p)))


def breakpoints(unit):
    """Valve points and equidistant points between them."""
    *_, f, p_min, p_max = UNITS[unit]
    step = math.pi / f
    powers = []
    for n in range(math.ceil((p_max - p_min) / step)):
        powers += [p for s in range(BREAKPOINTS) if (p := p_min + n * step + s * step / BREAKPOINTS) < p_max]
    return [(p, fuel_cost(unit, p)) for p in [*powers, p_max]]


def solve():
    curves = {f"u{unit}": breakpoints(unit) for unit in UNITS}
    m = gp.Container()
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(max(map(len, curves.values())))], description="breakpoints")
    u = gp.Set(m, "u", records=list(curves), description="units")
    rows = [(unit, f"k{n}", p, cost) for unit, curve in curves.items() for n, (p, cost) in enumerate(curve)]
    point = gp.Set(m, "point", domain=[u, k], records=[row[:2] for row in rows])
    a = gp.Parameter(m, "a", domain=[u, k], records=[row[:3] for row in rows])
    b = gp.Parameter(m, "b", domain=[u, k], records=[(*row[:2], row[3]) for row in rows])
    power, fuel = convex_comb_sos(m, u, k, point, a, b)
    d = gp.Parameter(m, "d", description="demand")
    demand = gp.Equation(m, "demand", definition=gp.Sum(u, power[u]) == d)
    assert demand is not None
    model = gp.Model(m, "eld", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(u, fuel[u]))
    results = {"lower_bound": {}, "upper_bound": {}}
    for load in (1800, 2520):
        d[...] = load
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status == gp.ModelStatus.OptimalGlobal
        results["lower_bound"][str(load)] = model.objective_value
        results["upper_bound"][str(load)] = sum(fuel_cost(int(n[1:]), p) for n, p in power.toDict().items())
    return results


if __name__ == "__main__":
    print(solve())
