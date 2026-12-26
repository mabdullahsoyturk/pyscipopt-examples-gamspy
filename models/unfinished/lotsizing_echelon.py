"""Multi-item, multi-stage lot sizing: standard and echelon stock models (lotsizing_echelon.py).

The echelon model needs rho[i,j], the units of item i in one unit of item j over all production
paths. The upstream function calc_rho finds it only for final products and for items at most two
levels below them. For the 10-item data set the echelon model is then too optimistic (207.5) and
the comparison at the end of the upstream script fails. "mils_echelon" uses rho as upstream computes
it, "mils_echelon_full_rho" uses (I - phi)^-1 - I and agrees with the standard model.
"""

import gamspy as gp
import numpy as np

PERIODS = 5
SETUP_COST, SETUP_TIME, UNIT_COST, HOLDING, MAX_PRODUCTION = 10, 1, 2, 0.5, 24
INSTANCES = {  # items, capacity per period, units of i in a unit of its parent j; 5 units of the last item at the end
    "make_data": (5, 15, {(1, 3): 2, (2, 3): 3, (2, 4): 1.5, (3, 5): 0.5, (4, 5): 3}),
    "make_data_10": (
        10,
        25,
        {
            (1, 2): 1,
            (2, 5): 2,
            (3, 4): 3,
            (4, 5): 1,
            (5, 6): 1,
            (6, 10): 0.5,
            (3, 7): 1,
            (7, 8): 1.5,
            (8, 9): 3,
            (9, 10): 1,
        },
    ),
}


def upstream_rho(phi):
    """The recursion of the upstream functions calc_rho and sum_phi."""
    pred = {j: {i for i, k in phi if k == j} for pair in phi for j in pair}
    rho = {}

    def add(k):
        for j in pred[k]:
            if (j, k) in rho:
                continue
            rho[j, k] = phi[j, k]
            add(j)
            for i in pred[j]:
                rho[i, k] = rho.get((i, k), 0) + rho[i, j] * phi[j, k]

    for final in pred.keys() - {i for i, _ in phi}:
        add(final)
    return rho


def full_rho(phi, items):
    matrix = np.zeros((items, items))
    for (i, j), units in phi.items():
        matrix[i - 1, j - 1] = units
    rho = np.linalg.inv(np.eye(items) - matrix) - np.eye(items)
    return {(i + 1, j + 1): v for (i, j), v in np.ndenumerate(rho) if v > 1e-9}


def lot_sizing(name, rho=None):
    """Standard model, or the echelon model if rho is given."""
    items, capacity, units = INSTANCES[name]
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, PERIODS + 1)], description="periods")
    p = gp.Set(m, "p", records=[f"p{n}" for n in range(1, items + 1)], description="items")
    q = gp.Alias(m, "q", p)
    d = gp.Parameter(m, "d", domain=[t, p], records=[(f"t{PERIODS}", f"p{items}", 5)], description="demand")
    phi = gp.Parameter(m, "phi", domain=[p, q], records=[(f"p{i}", f"p{j}", v) for (i, j), v in units.items()])
    y = gp.Variable(m, "y", domain=[t, p], type="binary")
    x = gp.Variable(m, "x", domain=[t, p], type="positive")
    stock = gp.Variable(m, "stock", domain=[t, p], type="positive", description="(echelon) inventory")
    setup = gp.Equation(m, "setup", domain=[t, p])
    setup[t, p] = x[t, p] <= MAX_PRODUCTION * y[t, p]
    resource = gp.Equation(m, "resource", domain=t)
    resource[t] = gp.Sum(p, x[t, p] + SETUP_TIME * y[t, p]) <= capacity
    flow = gp.Equation(m, "flow", domain=[t, p])
    holding = gp.Parameter(m, "holding", domain=p)
    if rho is None:
        holding[p] = HOLDING
        flow[t, p] = stock[t.lag(1), p] + x[t, p] == gp.Sum(q, phi[p, q] * x[t, q]) + stock[t, p] + d[t, p]
    else:
        content = gp.Parameter(
            m, "content", domain=[p, q], records=[(f"p{i}", f"p{j}", v) for (i, j), v in rho.items()]
        )
        holding[p] = HOLDING - gp.Sum(q, HOLDING * phi[q, p])
        flow[t, p] = stock[t.lag(1), p] + x[t, p] == stock[t, p] + d[t, p] + gp.Sum(q, content[p, q] * d[t, q])
        echelon = gp.Equation(m, "echelon", domain=[t, p])
        echelon[t, p] = stock[t, p] >= gp.Sum(q, phi[p, q] * stock[t, q])
    objective = gp.Sum((t, p), SETUP_COST * y[t, p] + UNIT_COST * x[t, p] + holding[p] * stock[t, p])
    model = gp.Model(m, "mils", equations=m.getEquations(), problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {
        name: {
            "mils_standard": lot_sizing(name),
            "mils_echelon": lot_sizing(name, upstream_rho(phi)),
            "mils_echelon_full_rho": lot_sizing(name, full_rho(phi, items)),
        }
        for name, (items, _, phi) in INSTANCES.items()
    }


if __name__ == "__main__":
    print(solve())
