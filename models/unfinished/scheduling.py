"""Single-machine scheduling: four approaches for one example with six jobs (scheduling.py).

- linear_ordering: total weighted tardiness, without release dates.
- time_index and disjunctive: total weighted completion time with release dates r. The disjunctive
  value includes the constant sum w p. The time-indexed model as written lets a job start in period
  r, that is at time r - 1, so its optimum 77 is below the true optimum 89 of the disjunctive model.
- cutting_plane: LP in the completion times whose solutions define sequences, a heuristic. The first
  constraint is meant for the sum over all jobs but upstream writes it for the last job only, so the
  LP values are not lower bounds. The constraint is kept as written.
"""

import gamspy as gp

JOBS = {1: (1, 4, 0, 3), 2: (4, 0, 0, 1), 3: (2, 2, 0, 2), 4: (3, 4, 0, 3), 5: (1, 1, 0, 1), 6: (4, 5, 0, 2)}  # p r d w
HORIZON = max(job[1] for job in JOBS.values()) + sum(job[0] for job in JOBS.values())


def instance():
    m = gp.Container()
    j = gp.Set(m, "j", records=[f"j{n}" for n in JOBS], description="jobs")
    columns = (
        gp.Parameter(m, name, domain=j, records=[(f"j{n}", job[k]) for n, job in JOBS.items()])
        for k, name in enumerate("prdw")
    )
    return m, j, gp.Alias(m, "k", j), *columns


def optimum(m, problem, objective):
    model = gp.Model(m, "scheduling", equations=m.getEquations(), problem=problem, sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def linear_ordering():
    m, j, k, p, _, d, w = instance()
    ell = gp.Alias(m, "ell", j)
    T = gp.Variable(m, "T", domain=j, type="positive", description="tardiness")
    x = gp.Variable(m, "x", domain=[j, k], type="binary", description="j before k")
    tardiness = gp.Equation(m, "tardiness", domain=j)
    tardiness[j] = gp.Sum(k.where[~k.sameAs(j)], p[k] * x[k, j]) - T[j] <= d[j] - p[j]
    either = gp.Equation(m, "either", domain=[j, k])
    either[j, k].where[gp.Ord(j) < gp.Ord(k)] = x[j, k] + x[k, j] == 1
    triangle = gp.Equation(m, "triangle", domain=[j, k, ell])
    ordered = (gp.Ord(j) < gp.Ord(k)) & (gp.Ord(k) < gp.Ord(ell))
    triangle[j, k, ell].where[ordered] = x[j, k] + x[k, ell] + x[ell, j] <= 2
    return optimum(m, "MIP", gp.Sum(j, w[j] * T[j]))


def time_index():
    m, j, k, p, r, _, w = instance()
    t = gp.Set(m, "t", records=[f"t{n}" for n in range(1, HORIZON + 1)], description="periods")
    s = gp.Alias(m, "s", t)
    can_start = gp.Set(m, "can_start", domain=[j, t])
    can_start[j, t] = (gp.Ord(t) >= r[j]) & (gp.Ord(t) <= HORIZON - p[j] + 1)
    x = gp.Variable(m, "x", domain=[j, t], type="binary", description="job starts in period t")
    run = gp.Equation(m, "run", domain=j)
    run[j] = gp.Sum(t.where[can_start[j, t]], x[j, t]) == 1
    machine = gp.Equation(m, "machine", domain=t)
    running = can_start[j, s] & (gp.Ord(s) <= gp.Ord(t)) & (gp.Ord(s) >= gp.Ord(t) - p[j] + 1)
    machine[t] = gp.Sum(gp.Domain(j, s).where[running], x[j, s]) <= 1
    return optimum(m, "MIP", gp.Sum(can_start[j, t], w[j] * (gp.Ord(t) - 1 + p[j]) * x[j, t]))


def disjunctive():
    m, j, k, p, r, _, w = instance()
    s = gp.Variable(m, "s", domain=j, type="positive", description="start time")
    s.lo[j] = r[j]
    x = gp.Variable(m, "x", domain=[j, k], type="binary", description="j before k")
    bound = gp.Equation(m, "bound", domain=[j, k])
    bound[j, k].where[~j.sameAs(k)] = s[j] - s[k] + HORIZON * x[j, k] <= HORIZON - p[j]
    either = gp.Equation(m, "either", domain=[j, k])
    either[j, k].where[gp.Ord(j) < gp.Ord(k)] = x[j, k] + x[k, j] == 1
    return optimum(m, "MIP", gp.Sum(j, w[j] * s[j])) + sum(job[0] * job[3] for job in JOBS.values())


def weighted_completion(sequence):
    time = total = 0
    for n in sequence:
        p, r, _, w = JOBS[n]
        time = max(r, time) + p
        total += w * time
    return total


def cutting_plane():
    m, j, _, p, r, _, w = instance()
    n = gp.Set(m, "n", records=[f"n{k}" for k in range(50)], description="constraints")
    member = gp.Set(m, "member", domain=[n, j])
    rhs = gp.Parameter(m, "rhs", domain=n)
    C = gp.Variable(m, "C", domain=j, description="completion time")
    C.lo[j] = r[j] + p[j]
    cut = gp.Equation(m, "cut", domain=n)
    cut[n].where[rhs[n]] = gp.Sum(member[n, j], C[j] * p[j]) >= rhs[n]
    model = gp.Model(m, "cuts", equations=[cut], problem="LP", sense="min", objective=gp.Sum(j, w[j] * C[j]))

    def half_sum(jobs):
        times = [JOBS[job][0] for job in jobs]
        return sum(v * v for v in times) / 2 + sum(times) ** 2 / 2

    subsets, bounds, best = [(["j6"], half_sum(JOBS))], [], float("inf")
    while True:
        member.setRecords([(f"n{k}", job) for k, (jobs, _) in enumerate(subsets) for job in jobs])
        rhs.setRecords([(f"n{k}", value) for k, (_, value) in enumerate(subsets)])
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        bounds.append(model.objective_value)
        solution = sorted((round(time, 9), int(job[1:])) for job, time in C.toDict().items())
        best = min(best, weighted_completion([job for _, job in solution]))
        prefix, elapsed, violation = [], 0, 0
        for time, job in solution:
            p_j = JOBS[job][0]
            delta = p_j**2 + (elapsed + p_j) ** 2 - elapsed**2 - 2 * p_j * time
            if violation > 0 and delta <= 0:
                break
            violation += delta / 2
            elapsed += p_j
            prefix.append(job)
        else:
            return best, bounds
        subsets.append(([f"j{job}" for job in prefix], half_sum(prefix)))


def solve():
    heuristic, bounds = cutting_plane()
    return {
        "linear_ordering": linear_ordering(),
        "time_index": time_index(),
        "disjunctive": disjunctive(),
        "cutting_plane_heuristic": heuristic,
        "cutting_plane_bounds": bounds,
    }


if __name__ == "__main__":
    print(solve())
