"""Parity of a number as a small integer program."""

import gamspy as gp


def parity(numbers):
    """Return 0 (even), 1 (odd) or -1 (not an integer) for each value."""
    m = gp.Container()
    number = gp.Parameter(m, "number")
    x = gp.Variable(m, "x", type="integer")
    n = gp.Variable(m, "n", type="integer")
    s = gp.Variable(m, "s", type="binary")
    x.lo[...] = n.lo[...] = gp.SpecialValues.NEGINF
    x.up[...] = n.up[...] = gp.SpecialValues.POSINF
    fix = gp.Equation(m, "fix", definition=x == number)
    remainder = gp.Equation(m, "remainder", definition=s == x - 2 * n)
    model = gp.Model(m, "parity", equations=[fix, remainder], problem="MIP", sense="min", objective=s)
    result = []
    for value in numbers:
        if isinstance(value, str) or value != round(value):
            result.append(-1)
            continue
        number[...] = value
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        result.append(round(s.toValue()))
    return result
