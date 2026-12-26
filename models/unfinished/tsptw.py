"""Asymmetric travelling salesman problem with time windows, three MTZ-type models (tsptw.py).

Solved for the 5-node example of the script and a random instance with 10 nodes from its generator.
"""

import json
from pathlib import Path

import gamspy as gp

RANDOM = json.loads((Path(__file__).parents[2] / "data" / "tsptw.json").read_text())
EXAMPLE = {
    "n": 5,
    "c": [(i, j, 9 if j == i % 5 + 1 else 10) for i in range(1, 6) for j in range(1, 6) if i != j],
    "e": [0, 0, 0, 0, 0],
    "l": [100, 100, 10, 100, 100],
}


def tour(data, formulation):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, data["n"] + 1))
    j, k = gp.Alias(m, "j", i), gp.Alias(m, "k", i)
    arc = gp.Set(m, "arc", domain=[i, j])
    arc[i, j] = ~i.sameAs(j)
    c = gp.Parameter(m, "c", domain=[i, j], records=data["c"])
    e = gp.Parameter(m, "e", domain=i, records=list(zip(i.toList(), data["e"])), description="earliest visit")
    late = gp.Parameter(m, "late", domain=i, records=list(zip(i.toList(), data["l"])), description="latest visit")
    x = gp.Variable(m, "x", domain=[i, j], type="binary")
    leave = gp.Equation(m, "leave", domain=i)
    leave[i] = gp.Sum(j.where[arc[i, j]], x[i, j]) == 1
    enter = gp.Equation(m, "enter", domain=i)
    enter[i] = gp.Sum(j.where[arc[j, i]], x[j, i]) == 1
    inner = arc[i, j] & (gp.Ord(j) > 1)

    if formulation == "tsptw2":
        u = gp.Variable(m, "u", domain=[i, j], type="positive", description="start of the trip on arc (i,j)")
        relate = gp.Equation(m, "relate", domain=j)
        arrival = gp.Sum(i.where[arc[i, j]], u[i, j] + c[i, j] * x[i, j])
        relate[j].where[gp.Ord(j) > 1] = arrival - gp.Sum(k.where[arc[j, k]], u[j, k]) <= 0
        lower = gp.Equation(m, "lower", domain=[i, j])
        lower[arc[i, j]] = e[i] * x[i, j] <= u[i, j]
        upper = gp.Equation(m, "upper", domain=[i, j])
        upper[arc[i, j]] = u[i, j] <= late[i] * x[i, j]
    else:
        u = gp.Variable(m, "u", domain=i, description="time of the visit")
        u.lo[i], u.up[i] = e[i], late[i]
        big_m = gp.math.Max(late[i] + c[i, j] - e[j], 0)
        order = gp.Equation(m, "order", domain=[i, j])
        if formulation == "mtztw":
            order[i, j].where[inner] = u[i] - u[j] + big_m * x[i, j] <= big_m - c[i, j]
        else:
            back = gp.math.Max(late[i] + gp.math.Min(-c[j, i], e[j] - e[i]) - e[j], 0)
            order[i, j].where[inner] = u[i] + c[i, j] - big_m * (1 - x[i, j]) + back * x[j, i] <= u[j]
            lower = gp.Equation(m, "lower", domain=i)
            lift = gp.Sum(j.where[arc[j, i]], gp.math.Max(e[j] + c[j, i] - e[i], 0) * x[j, i])
            lower[i].where[gp.Ord(i) > 1] = e[i] + lift <= u[i]
            upper = gp.Equation(m, "upper", domain=i)
            lift = gp.Sum(j.where[inner], gp.math.Max(late[i] - late[j] + c[i, j], 0) * x[i, j])
            upper[i].where[gp.Ord(i) > 1] = u[i] <= late[i] - lift
    objective = gp.Sum(arc[i, j], c[i, j] * x[i, j])
    model = gp.Model(m, "tsptw", equations=m.getEquations(), problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    formulations = ("mtztw", "mtz2tw", "tsptw2")
    return {name: {f: tour(data, f) for f in formulations} for name, data in (("example", EXAMPLE), ("random", RANDOM))}


if __name__ == "__main__":
    print(solve())
