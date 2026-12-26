"""Permutation flow shop with position variables, minimum makespan (pfs.py).

Upstream solves a random instance with 15 jobs and 10 machines, which SCIP does not close in
reasonable time. The random instance used here has 8 jobs and 5 machines and is drawn with the
upstream generator and seed. The 3 x 3 example of the script is solved as well.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).parents[2] / "data" / "pfs.json").read_text())
EXAMPLE = [(i + 1, j + 1, t) for j, row in enumerate([[2, 3, 1], [4, 2, 3], [1, 4, 1]]) for i, t in enumerate(row)]


def flow_shop(jobs, machines, times):
    """`times` holds (machine, job, processing time)."""
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"m{n}" for n in range(1, machines + 1)], description="machines")
    j = gp.Set(m, "j", records=[f"j{n}" for n in range(1, jobs + 1)], description="jobs")
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(1, jobs + 1)], description="positions")
    p = gp.Parameter(m, "p", domain=[i, j], records=[(f"m{a}", f"j{b}", t) for a, b, t in times])
    x = gp.Variable(m, "x", domain=[j, k], type="binary")
    start = gp.Variable(m, "start", domain=[i, k], type="positive")
    finish = gp.Variable(m, "finish", domain=[i, k], type="positive")
    assign_job = gp.Equation(m, "assign_job", domain=j)
    assign_job[j] = gp.Sum(k, x[j, k]) == 1
    assign_position = gp.Equation(m, "assign_position", domain=k)
    assign_position[k] = gp.Sum(j, x[j, k]) == 1
    next_position = gp.Equation(m, "next_position", domain=[i, k])
    next_position[i, k].where[~k.last] = finish[i, k] <= start[i, k.lead(1)]
    next_machine = gp.Equation(m, "next_machine", domain=[i, k])
    next_machine[i, k].where[~i.last] = finish[i, k] <= start[i.lead(1), k]
    process = gp.Equation(m, "process", domain=[i, k])
    process[i, k] = start[i, k] + gp.Sum(j, p[i, j] * x[j, k]) <= finish[i, k]
    makespan = gp.Sum(gp.Domain(i, k).where[i.last & k.last], finish[i, k])
    model = gp.Model(m, "pfs", equations=m.getEquations(), problem="MIP", sense="min", objective=makespan)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    order = sorted((int(b[1:]), int(a[1:])) for (a, b), v in x.toDict().items() if v > 0.5)
    return model.objective_value, [job for _, job in order]


def solve():
    objective, sequence = flow_shop(DATA["jobs"], DATA["machines"], DATA["p"])
    return {"example": flow_shop(3, 3, EXAMPLE)[0], "objective": objective, "sequence": sequence}


if __name__ == "__main__":
    print(solve())
