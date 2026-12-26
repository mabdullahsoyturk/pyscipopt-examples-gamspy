"""Assignment of employees to shifts with categorical availability data (categorical_data.py)."""

import gamspy as gp

SHIFTS = ["Morning", "Afternoon", "Night"]
AVAILABILITY = {"Alice": ["Morning", "Afternoon"], "Bob": ["Afternoon", "Night"], "Charlie": ["Morning", "Night"]}
COST = {"Alice": [2, 4, 1], "Bob": [3, 2, 7], "Charlie": [3, 3, 3]}


def solve():
    m = gp.Container()
    e = gp.Set(m, "e", records=list(COST), description="employees")
    s = gp.Set(m, "s", records=SHIFTS, description="shifts")
    pairs = [(employee, shift) for employee, shifts in AVAILABILITY.items() for shift in shifts]
    available = gp.Set(m, "available", domain=[e, s], records=pairs)
    records = [(employee, shift, value) for employee in COST for shift, value in zip(SHIFTS, COST[employee])]
    cost = gp.Parameter(m, "cost", domain=[e, s], records=records)
    x = gp.Variable(m, "x", domain=[e, s], type="binary")
    x.fx[e, s].where[~available[e, s]] = 0
    cover = gp.Equation(m, "cover", domain=s)
    cover[s] = gp.Sum(e, x[e, s]) == 1
    work = gp.Equation(m, "work", domain=e)
    work[e] = gp.Sum(s, x[e, s]) == 1
    objective = gp.Sum((e, s), cost[e, s] * x[e, s])
    model = gp.Model(m, "shifts", equations=[cover, work], problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "assignment": dict(k for k, v in x.toDict().items() if v > 0.5)}


if __name__ == "__main__":
    print(solve())
