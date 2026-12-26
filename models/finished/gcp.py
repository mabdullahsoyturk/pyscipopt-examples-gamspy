"""Graph colouring: basic model, ordered colours, ordered colours with SOS1 (gcp.py).

In the SOS1 version x is a SOS1 variable over the colours of a node with upper bound 1, which
the assignment constraints make binary. The timing experiment at the end of the script is left out.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "gcp.json").read_text())
COLORS = 10


def color(low=False, sos=False):
    m = gp.Container()
    i = gp.Set(m, "i", records=range(1, DATA["nodes"] + 1), description="nodes")
    j = gp.Alias(m, "j", i)
    edge = gp.Set(m, "edge", domain=[i, j], records=DATA["edges"])
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(COLORS)], description="colours")
    x = gp.Variable(m, "x", domain=[i, k], type="sos1" if sos else "binary")
    x.up[i, k] = 1
    y = gp.Variable(m, "y", domain=k, type="binary")
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(k, x[i, k]) == 1
    different = gp.Equation(m, "different", domain=[i, j, k])
    different[edge[i, j], k] = x[i, k] + x[j, k] <= y[k]
    if low or sos:
        ordered = gp.Equation(m, "ordered", domain=k)
        ordered[k].where[~k.last] = y[k] >= y[k.lead(1)]
    model = gp.Model(m, "gcp", equations=m.getEquations(), problem="MIP", sense="min", objective=gp.Sum(k, y[k]))
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {"gcp": color(), "gcp_low": color(low=True), "gcp_sos": color(sos=True)}


if __name__ == "__main__":
    print(solve())
