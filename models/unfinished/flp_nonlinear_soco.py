"""Facility location with concave costs: SOS2 approximation and second-order cones (flp_nonlinear_soco.py).

The cone model serves every customer from one facility, so its optimum is not comparable with that
of the SOS2 model, which allows split deliveries.
"""

import gamspy as gp
from _flp_nonlinear import Instance, piecewise_model


def cone_model():
    data = Instance("flp_nonlinear_soco", 1)
    m, i, j, d, c, f = data.m, data.i, data.j, data.d, data.c, data.f
    x = gp.Variable(m, "x", domain=[i, j], type="binary")
    volume = gp.Variable(m, "volume", domain=j, type="positive")
    volume.up[j] = data.cap[j]
    u = gp.Variable(m, "u", domain=j, type="positive", description="f sqrt(volume)")
    demand = gp.Equation(m, "demand", domain=i)
    demand[i] = gp.Sum(j, x[i, j]) == 1
    capacity = gp.Equation(m, "capacity", domain=j)
    capacity[j] = gp.Sum(i, d[i] * x[i, j]) == volume[j]
    cone = gp.Equation(m, "cone", domain=j)
    cone[j] = gp.Sum(i, gp.math.sqr(f[j]) * d[i] * gp.math.sqr(x[i, j])) <= gp.math.sqr(u[j])
    objective = gp.Sum(j, u[j]) + gp.Sum((i, j), c[i, j] * d[i] * x[i, j])
    equations = [demand, capacity, cone]
    model = gp.Model(m, "flp_soco", equations=equations, problem="MIQCP", sense="min", objective=objective)
    model.solve(solver="CPLEX", options=gp.Options(relative_optimality_gap=0), solver_options={"barqcpepcomp": 1e-10})
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return model.objective_value


def solve():
    return {"sos": piecewise_model("flp_nonlinear_soco", 100, "convex_comb_sos"), "soco": cone_model()}


if __name__ == "__main__":
    print(solve())
