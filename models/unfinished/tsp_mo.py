"""Travelling salesman problem with two objectives, cost and time (tsp_mo.py).

Three strategies on the lifted MTZ model with 20 nodes: minimum cost for a series of time limits,
minimum weighted squared distance to the ideal point, and weighted sums with a recursive choice of
the weights. Upstream also collects the intermediate solutions of the solver, which depend on its
path; only optimal solutions are kept here.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "tsp_mo.json").read_text())
COST, TIME = ({(str(i), str(j)): v for i, j, v in DATA[name]} for name in "ct")
SEGMENTS = 6
EPS = 1e-7


class BiobjectiveTsp:
    def __init__(self):
        n = DATA["n"]
        self.m = m = gp.Container()
        i = gp.Set(m, "i", records=range(1, n + 1))
        j = gp.Alias(m, "j", i)
        arc = gp.Set(m, "arc", domain=[i, j])
        arc[i, j] = ~i.sameAs(j)
        c = gp.Parameter(m, "c", domain=[i, j], records=DATA["c"])
        t = gp.Parameter(m, "t", domain=[i, j], records=DATA["t"])
        self.x = x = gp.Variable(m, "x", domain=[i, j], type="binary")
        u = gp.Variable(m, "u", domain=i, type="positive")
        u.up[i] = n - 1
        self.cost = gp.Variable(m, "cost", type="positive")
        self.time = gp.Variable(m, "time", type="positive")
        leave = gp.Equation(m, "leave", domain=i)
        leave[i] = gp.Sum(j.where[arc[i, j]], x[i, j]) == 1
        enter = gp.Equation(m, "enter", domain=i)
        enter[i] = gp.Sum(j.where[arc[j, i]], x[j, i]) == 1
        order = gp.Equation(m, "order", domain=[i, j])
        potential = u[i] - u[j] + (n - 1) * x[i, j] + (n - 3) * x[j, i]
        order[i, j].where[arc[i, j] & (gp.Ord(j) > 1)] = potential <= n - 2
        lower = gp.Equation(m, "lower", domain=i)
        lower[i].where[gp.Ord(i) > 1] = -x["1", i] - u[i] + (n - 3) * x[i, "1"] <= -2
        upper = gp.Equation(m, "upper", domain=i)
        upper[i].where[gp.Ord(i) > 1] = -x[i, "1"] + u[i] + (n - 3) * x["1", i] <= n - 2
        total_time = gp.Equation(m, "total_time")
        total_time[...] = self.time == gp.Sum(arc[i, j], t[i, j] * x[i, j])
        total_cost = gp.Equation(m, "total_cost")
        total_cost[...] = self.cost == gp.Sum(arc[i, j], c[i, j] * x[i, j])
        self.equations = m.getEquations()
        self.models = 0

    def minimize(self, objective, problem="MIP"):
        """Return time and cost of the optimal tour."""
        self.models += 1
        name = f"tsp_{self.models}"
        model = gp.Model(self.m, name, equations=self.equations, problem=problem, sense="min", objective=objective)
        model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0, absolute_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal or (problem == "MIQCP" and model.status.value == 8)
        arcs = [pair for pair, v in self.x.toDict().items() if v > 0.5]
        return sum(TIME[pair] for pair in arcs), sum(COST[pair] for pair in arcs)


def segmentation(tsp, fastest, cheapest):
    """Minimum cost for equidistant time limits."""
    costs = []
    for n in range(SEGMENTS + 1):
        tsp.time.up = cheapest[0] - (cheapest[0] - fastest[0]) / SEGMENTS * n + EPS
        costs.append(tsp.minimize(1 * tsp.cost)[1])
    tsp.time.up = float("inf")
    return costs


def ideal_point(tsp, fastest, cheapest):
    """Minimum distance to the point with minimum time and minimum cost."""
    points = []
    for n in range(SEGMENTS + 1):
        weight = n / SEGMENTS
        distance = weight * gp.math.sqr(tsp.time - fastest[0]) + (1 - weight) * gp.math.sqr(tsp.cost - cheapest[1])
        points.append(list(tsp.minimize(distance, problem="MIQCP")))
    return points


def scalarization(tsp, fastest, cheapest):
    """All tours that are optimal for some weighted sum of the objectives."""
    front = [fastest, cheapest]

    def explore(left, right):
        alpha = (left[1] - right[1]) / (right[0] - left[0])
        point = tsp.minimize(tsp.cost + alpha * tsp.time)
        if any(abs(point[0] - time) < EPS and abs(point[1] - cost) < EPS for time, cost in front):
            return
        front.append(point)
        explore(left, point)
        explore(point, right)

    explore(fastest, cheapest)
    return [list(point) for point in sorted(front)]


def solve():
    tsp = BiobjectiveTsp()
    fastest, cheapest = tsp.minimize(1 * tsp.time), tsp.minimize(1 * tsp.cost)
    tsp.cost.up = cheapest[1] + EPS  # the reversed tour has the same cost, take the faster one
    cheapest = tsp.minimize(1 * tsp.time)
    tsp.cost.up = float("inf")
    points = ideal_point(tsp, fastest, cheapest)
    return {
        "minimum_time": fastest[0],
        "minimum_cost": cheapest[1],
        "segmentation_costs": segmentation(tsp, fastest, cheapest),
        "ideal_point_weight_0_cost": points[0][1],
        "ideal_point": points[1:],
        "scalarization_front": scalarization(tsp, fastest, cheapest),
    }


if __name__ == "__main__":
    print(solve())
