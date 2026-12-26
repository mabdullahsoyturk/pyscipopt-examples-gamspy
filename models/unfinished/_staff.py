"""Staff scheduling: data and the constraints shared by both models."""

import gamspy as gp

BASE_COST = {1: 8000, 2: 9000, 3: 10000, 4: 11000, 5: 12000, 6: 13000, 7: 14000, 8: 15000}
WORKING_DAYS = 5
REQUIRED = {  # staff needed for shifts 1, 2, 3 on each day
    "make_data": [(2, 3, 1), (2, 3, 1), (2, 2, 1), (1, 1, 1), (3, 3, 1), (4, 4, 2), (5, 5, 2)],
    "make_data_trick": [(2, 2, 2)] * 7,
}


def staff_model(name):
    """Return container, sets, data, assignment variables and the cost expression."""
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{n}" for n in BASE_COST], description="staff")
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, 8)], description="days")
    j = gp.Set(m, "j", records=["rest", "s1", "s2", "s3"], description="shifts")
    work = gp.Set(m, "work", domain=j, records=["s1", "s2", "s3"])
    keep = gp.Set(m, "keep", domain=j, records=["s2", "s3"], description="shifts worked on consecutive days")
    base = gp.Parameter(m, "base", domain=i, records=[(f"i{n}", v) for n, v in BASE_COST.items()])
    c = gp.Parameter(m, "c", domain=[i, t, j])
    c[i, t, work[j]] = base[i]
    c[i, t, "s3"] = 2 * base[i]
    c[i, t, j].where[gp.Ord(t) >= gp.Card(t) - 1] = 1.5 * c[i, t, j]
    records = [(f"t{d + 1}", f"s{s + 1}", v) for d, row in enumerate(REQUIRED[name]) for s, v in enumerate(row)]
    b = gp.Parameter(m, "b", domain=[t, j], records=records, description="staff required")
    x = gp.Variable(m, "x", domain=[i, t, j], type="binary")
    days = gp.Equation(m, "days", domain=i)
    days[i] = gp.Sum((t, work[j]), x[i, t, j]) == WORKING_DAYS
    assign = gp.Equation(m, "assign", domain=[i, t])
    assign[i, t] = gp.Sum(j, x[i, t, j]) == 1
    same = gp.Equation(m, "same", domain=[i, t, j])
    same[i, t, keep[j]].where[~t.first & ~t.last] = x[i, t.lag(1), j] + x[i, t.lead(1), j] >= x[i, t, j]
    return m, i, t, j, work, b, x, gp.Sum((i, t, work[j]), c[i, t, j] * x[i, t, j])
