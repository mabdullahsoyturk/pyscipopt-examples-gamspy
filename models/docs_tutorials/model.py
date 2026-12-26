"""Small linear program (docs/tutorials/model.rst)."""

import gamspy as gp


def solve():
    m = gp.Container()
    x, y, z = (gp.Variable(m, name, type="positive") for name in "xyz")
    equations = [
        gp.Equation(m, "cons_1", definition=x + y <= 5),
        gp.Equation(m, "cons_2", definition=x + z >= 3),
        gp.Equation(m, "cons_3", definition=y + z == 4),
    ]
    model = gp.Model(m, "small", equations=equations, problem="LP", sense="min", objective=2 * x + 3 * y - 5 * z)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toValue(), "y": y.toValue(), "z": z.toValue()}


if __name__ == "__main__":
    print(solve())
