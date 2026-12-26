"""Irreducible infeasible subsystem of a small binary model (docs/tutorials/iis.rst).

SCIP's IIS finder is replaced by a deletion filter: a constraint is dropped if the remaining ones
are still infeasible. The set {c2, c4} chosen by the custom finder of the tutorial is checked too.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    x1, x2, x3 = (gp.Variable(m, name, type="binary") for name in ("x1", "x2", "x3"))
    constraints = {
        "c1": gp.Equation(m, "c1", definition=x1 + x2 == 1),
        "c2": gp.Equation(m, "c2", definition=x2 + x3 == 1),
        "c3": gp.Equation(m, "c3", definition=x1 + x3 == 1),
        "c4": gp.Equation(m, "c4", definition=x1 + x2 + x3 <= 0),
    }

    def infeasible(names):
        name = "sub_" + "_".join(names)
        model = gp.Model(m, name, equations=[constraints[c] for c in names], problem="MIP", sense="feasibility")
        model.solve()
        if model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer):
            return False
        expected = (
            gp.ModelStatus.IntegerInfeasible,
            gp.ModelStatus.InfeasibleGlobal,
            gp.ModelStatus.InfeasibleNoSolution,
        )
        assert model.status in expected, model.status
        return True

    assert infeasible(list(constraints))
    iis = list(constraints)
    for name in constraints:
        rest = [c for c in iis if c != name]
        if infeasible(rest):
            iis = rest
    custom = ["c2", "c4"]
    assert infeasible(custom) and not infeasible(["c2"]) and not infeasible(["c4"])
    return {"status": "infeasible", "iis": iis, "iis_size": len(iis), "custom_iis": custom}


if __name__ == "__main__":
    print(solve())
