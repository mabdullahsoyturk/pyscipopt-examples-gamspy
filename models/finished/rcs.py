"""Resource constrained scheduling with a time-indexed model (rcs.py).

Upstream writes the resource limits only for periods 1..T-p+1 with p the processing time of the
last job, because a loop variable is reused. That changes the optimum of the second data set. Both
versions are solved: "upstream" with the limits as written and "all_periods" with all of them.
"""

import gamspy as gp

INSTANCES = {  # processing times, precedences, usage by resource and job, limits by resource (constant over time)
    "make_1r": (
        {1: 1, 2: 3, 3: 2, 4: 2},
        [(1, 2), (1, 3), (2, 4)],
        {"r1": {1: [2], 2: [2, 1, 1], 3: [1, 1], 4: [1, 2]}},
        {"r1": [2, 2, 1, 2, 2, 2]},
    ),
    "make_2r": (
        {1: 2, 2: 2, 3: 3, 4: 2, 5: 5},
        [(1, 2), (1, 3), (2, 4)],
        {
            "r1": {1: [2, 2], 2: [1, 1], 3: [1, 1, 1], 4: [1, 1], 5: [0, 0, 1, 0, 0]},
            "r2": {1: [1, 0], 2: [1, 1], 3: [0, 0, 0], 4: [1, 2], 5: [1, 2, 1, 1, 1]},
        },
        {"r1": [2] * 6, "r2": [2] * 6},
    ),
}
PERIODS = 6


def schedule(instance, all_periods):
    times, precedences, usage, limits = INSTANCES[instance]
    m = gp.Container()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, PERIODS + 1)], description="periods")
    u = gp.Alias(m, "u", t)
    lag = gp.Alias(m, "lag", t)
    j = gp.Set(m, "j", records=[f"j{n}" for n in times], description="jobs")
    k = gp.Alias(m, "k", j)
    r = gp.Set(m, "r", records=list(usage), description="resources")
    before = gp.Set(m, "before", domain=[j, k], records=[(f"j{a}", f"j{b}") for a, b in precedences])
    p = gp.Parameter(m, "p", domain=j, records=[(f"j{n}", v) for n, v in times.items()])
    records = [
        (f"j{n}", res, f"t{s + 1}", v)
        for res, jobs in usage.items()
        for n, row in jobs.items()
        for s, v in enumerate(row)
    ]
    a = gp.Parameter(m, "a", domain=[j, r, lag], records=records, description="usage in the lag-th period of a job")
    records = [(res, f"t{n + 1}", v) for res, row in limits.items() for n, v in enumerate(row)]
    limit = gp.Parameter(m, "limit", domain=[r, t], records=records)
    can_start = gp.Set(m, "can_start", domain=[j, t])
    can_start[j, t] = gp.Ord(t) <= PERIODS - p[j] + 1
    limited = gp.Set(m, "limited", domain=t, description="periods with a resource constraint")
    limited[t] = gp.Ord(t) <= (PERIODS if all_periods else PERIODS - list(times.values())[-1] + 1)

    x = gp.Variable(m, "x", domain=[j, t], type="binary", description="job starts in period t")
    s = gp.Variable(m, "s", domain=j, type="positive", description="start time")
    run = gp.Equation(m, "run", domain=j)
    run[j] = gp.Sum(t.where[can_start[j, t]], x[j, t]) == 1
    start = gp.Equation(m, "start", domain=j)
    start[j] = gp.Sum(t.where[can_start[j, t]], (gp.Ord(t) - 1) * x[j, t]) == s[j]
    resource = gp.Equation(m, "resource", domain=[r, t])
    running = can_start[j, u] & (gp.Ord(lag) == gp.Ord(t) - gp.Ord(u) + 1)
    resource[r, limited[t]] = gp.Sum(gp.Domain(j, u, lag).where[running], a[j, r, lag] * x[j, u]) <= limit[r, t]
    precedence = gp.Equation(m, "precedence", domain=[j, k])
    precedence[before[j, k]] = s[k] - s[j] >= p[j]
    completion = gp.Sum(can_start[j, t], (gp.Ord(t) - 1 + p[j]) * x[j, t])
    model = gp.Model(m, "rcs", equations=m.getEquations(), problem="MIP", sense="min", objective=completion)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {
        name: {"upstream": schedule(name, all_periods=False), "all_periods": schedule(name, all_periods=True)}
        for name in INSTANCES
    }


if __name__ == "__main__":
    print(solve())
