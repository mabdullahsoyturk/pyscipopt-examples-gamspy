"""Staff scheduling with two objectives, cost and number of uncovered shifts (staff_sched_mo.py).

Cost is minimised for every limit on the uncovered shifts between the two single-objective optima.
"""

import gamspy as gp
from _staff import staff_model


def solve():
    m, i, t, j, work, b, x, cost = staff_model("make_data_trick")
    y = gp.Variable(m, "y", domain=[t, j], type="positive", description="uncovered shifts")
    uncovered = gp.Variable(m, "uncovered", type="positive")
    total = gp.Equation(m, "total", definition=uncovered >= gp.Sum((t, work[j]), y[t, j]))
    assert total is not None
    cover = gp.Equation(m, "cover", domain=[t, j])
    cover[t, work[j]] = gp.Sum(i, x[i, t, j]) >= b[t, j] - y[t, j]
    equations = m.getEquations()
    exact = gp.Options(relative_optimality_gap=0)
    cheapest = gp.Model(m, "cheapest", equations=equations, problem="MIP", sense="min", objective=cost)
    covered = gp.Model(m, "covered", equations=equations, problem="MIP", sense="min", objective=1 * uncovered)
    covered.solve(options=exact)
    assert covered.status == gp.ModelStatus.OptimalGlobal
    fewest = covered.objective_value
    cheapest.solve(options=exact)
    assert cheapest.status == gp.ModelStatus.OptimalGlobal
    minimum_cost, curve = cheapest.objective_value, {}
    for limit in range(41, round(fewest), -1):
        uncovered.up = limit
        cheapest.solve(options=exact)
        assert cheapest.status == gp.ModelStatus.OptimalGlobal
        curve[str(limit)] = cheapest.objective_value
    return {"minimum_cost": minimum_cost, "minimum_uncovered": fewest, "cost_by_limit": curve}


if __name__ == "__main__":
    print(solve())
