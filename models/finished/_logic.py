"""AND, OR and XOR constraints on three binaries, linearised."""

import gamspy as gp


def and_or(kind, fixed, sense):
    """Optimise the resultant r of x AND y AND z (or OR) with x fixed."""
    m = gp.Container()
    v = gp.Set(m, "v", records=["x", "y", "z"])
    b = gp.Variable(m, "b", domain=v, type="binary")
    r = gp.Variable(m, "r", type="binary")
    single = gp.Equation(m, "single", domain=v)
    joint = gp.Equation(m, "joint")
    if kind == "and":
        single[v] = r <= b[v]
        joint[...] = r >= gp.Sum(v, b[v]) - gp.Card(v) + 1
    else:
        single[v] = r >= b[v]
        joint[...] = r <= gp.Sum(v, b[v])
    b.fx["x"] = fixed
    model = gp.Model(m, "and_or", equations=[single, joint], problem="MIP", sense=sense, objective=r)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return round(r.toValue())


def xor(fixed, resultant=None):
    """x + y + z + r = 2 n. With `resultant` given it is fixed, otherwise r is maximised."""
    m = gp.Container()
    v = gp.Set(m, "v", records=["x", "y", "z"])
    b = gp.Variable(m, "b", domain=v, type="binary")
    r = gp.Variable(m, "r", type="binary")
    n = gp.Variable(m, "n", type="integer")
    parity = gp.Equation(m, "parity", definition=r + gp.Sum(v, b[v]) == 2 * n)
    b.fx["x"] = fixed
    if resultant is not None:
        r.fx[...] = resultant
    model = gp.Model(m, "exclusive_or", equations=[parity], problem="MIP", sense="max", objective=r)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return round(r.toValue()), round(sum(b.toDict().values()))


def logical():
    return {
        "and": and_or("and", 1, "min"),
        "or": and_or("or", 0, "max"),
        "xor_parity": xor(1, resultant=1)[1] % 2,
        "xor_resultant": xor(0)[0],
    }
