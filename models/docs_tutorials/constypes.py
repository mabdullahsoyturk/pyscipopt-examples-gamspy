"""Linear, bilinear, SOS1 and indicator constraints on three binaries (docs/tutorials/constypes.rst).

The SOS1 constraint uses copies of the variables of type sos1. The indicator constraint
z = 1 -> x + y <= 1 is written with a big M of 1.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    v = gp.Set(m, "v", records=["x", "y", "z"])
    b = gp.Variable(m, "b", domain=v, type="binary")
    copy = gp.Variable(m, "copy", domain=v, type="sos1")
    linear = gp.Equation(m, "linear", definition=gp.Sum(v, b[v]) == 1)
    bilinear = gp.Equation(m, "bilinear", definition=b["x"] * b["y"] + b["z"] == 1)
    link = gp.Equation(m, "link", domain=v)
    link[v] = copy[v] == b[v]
    indicator = gp.Equation(m, "indicator", definition=b["x"] + b["y"] <= 1 + (1 - b["z"]))
    equations = [linear, bilinear, link, indicator]
    model = gp.Model(m, "constypes", equations=equations, problem="MIQCP", sense="feasibility")
    model.solve(solver="SCIP")
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {name: round(b.toDict()[name]) for name in "xyz"}


if __name__ == "__main__":
    print(solve())
