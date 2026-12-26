"""Reference runs for examples/unfinished and the models in docs/tutorials."""

import contextlib
import io
import random

import numpy as np
import pyscipopt
from run_reference import (
    REVENUE,
    SIGMA,
    UNFINISHED,
    case,
    eoq_data,
    freeze,
    graph,
    load,
    optimum,
    tight,
    triples,
    tsp_instance,
)


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


# -------------------------------------------------------------- examples/unfinished


@case("unfinished/cutstock", f"{UNFINISHED}/cutstock.py")
def _():
    module = load(f"{UNFINISHED}/cutstock.py")
    results = {}
    for k in (1, 2):
        w, q, B = getattr(module, f"CuttingStockExample{k}")()
        rolls = module.solveCuttingStock(w, q, B)
        results[f"example{k}"] = {"lp_objective": module.lp_objective, "rolls": len(rolls)}
    return results


@case(
    "unfinished/diet_std",
    f"{UNFINISHED}/diet_std.py",
    note="The instance is infeasible.",
)
def _():
    module = load(f"{UNFINISHED}/diet_std.py")
    m = module.diet(*module.make_inst())
    m.optimize()
    return {"status": m.getStatus()}


@case("unfinished/eld", f"{UNFINISHED}/eld.py")
def _():
    module = load(f"{UNFINISHED}/eld.py")
    U, a, b, c, e, f, lo, up = module.eld13()
    brk = {u: module.lower_brkpts(a[u], b[u], c[u], e[u], f[u], lo[u], up[u], 100) for u in U}
    results = {}
    for name in ("eld_complete",):
        for d in (1800, 2520):
            m = getattr(module, name)(U, lo, up, d, brk)
            results[str(d)] = optimum(m)
    return {"lower_bound": results}


@case("unfinished/eoq_soco", f"{UNFINISHED}/eoq_soco.py")
def _():
    module = load(f"{UNFINISHED}/eoq_soco.py")
    return {"objective": optimum(module.eoq_soco([1, 2, 3], *eoq_data(), 2000))}


def flp_nonlinear_data(module, name, same):
    random.seed(1)
    I, J, d, M, f, c, x, y = module.make_data(25, 5, same)
    data = {"seed": 1, "d": triples({(k,): v for k, v in d.items()}), "M": triples({(k,): v for k, v in M.items()})}
    freeze(name, data | {"f": triples({(k,): v for k, v in f.items()}), "c": triples(c)})
    return I, J, d, M, f, c


@case("unfinished/flp_nonlinear", f"{UNFINISHED}/flp_nonlinear.py")
def _():
    module = load(f"{UNFINISHED}/flp_nonlinear.py")
    data = flp_nonlinear_data(module, "flp_nonlinear", False)
    names = ["mselect", "cc_dis_strong", "cc_dis", "cc_dis_log", "cc_agg", "cc_agg_log", "sos"]
    return {name: optimum(getattr(module, f"flp_nonlinear_{name}")(*data, 4)) for name in names}


@case("unfinished/flp_nonlinear_soco", f"{UNFINISHED}/flp_nonlinear_soco.py")
def _():
    piecewise = load(f"{UNFINISHED}/flp_nonlinear.py")
    module = load(f"{UNFINISHED}/flp_nonlinear_soco.py")
    data = flp_nonlinear_data(piecewise, "flp_nonlinear_soco", True)
    return {
        "sos": optimum(piecewise.flp_nonlinear_sos(*data, 100)),
        "soco": optimum(tight(module.flp_nonlinear_soco(*data))),
    }


@case("unfinished/gpp", f"{UNFINISHED}/gpp.py")
def _():
    module = load(f"{UNFINISHED}/gpp.py")
    V, E = graph("gpp", module, 4, 0.5, 1)
    return {name: optimum(getattr(module, name)(V, E)) for name in ("gpp", "gpp_qo", "gpp_qo_ps", "gpp_soco")}


@case("unfinished/kcenter", f"{UNFINISHED}/kcenter.py")
def _():
    module = load(f"{UNFINISHED}/kcenter.py")
    random.seed(67)
    I, J, c, x, y = module.make_data(100, 100)
    freeze("kcenter", {"seed": 67, "x": x, "y": y, "k": 10})
    return {"objective": optimum(module.kcenter(I, J, c, 10))}


@case("unfinished/kcenter_binary_search", f"{UNFINISHED}/kcenter_binary_search.py")
def _():
    module = load(f"{UNFINISHED}/kcenter_binary_search.py")
    random.seed(67)
    I, J, c, x, y = module.make_data(200, 200)
    freeze("kcenter_binary_search", {"seed": 67, "x": x, "y": y, "k": 20})
    return {"upper_bound": module.solve_kcenter(I, J, c, 20, 1e-4)[2]}


@case("unfinished/lotsizing", f"{UNFINISHED}/lotsizing.py")
def _():
    module = load(f"{UNFINISHED}/lotsizing.py")
    random.seed(1)
    P, f, g, c, d, h, M = module.trigeiro(15, 6, 0.75)
    table = [[t, p, f[t, p], g[t, p], c[t, p], d[t, p], h[t, p]] for t, p in f]
    freeze(
        "lotsizing", {"seed": 1, "columns": ["t", "p", "f", "g", "c", "d", "h"], "table": table, "M": list(M.values())}
    )
    data = 15, P, f, g, c, d, h, M
    return {"standard": optimum(module.mils(*data)[0]), "facility_location": optimum(module.mils_fl(*data))}


@case("unfinished/lotsizing_cut", f"{UNFINISHED}/lotsizing_cut.py")
def _():
    module = load(f"{UNFINISHED}/lotsizing_cut.py")
    data = module.mk_example()
    return {"standard": optimum(module.sils(*data)), "cutting_planes": module.sils_cut(*data)}


@case(
    "unfinished/lotsizing_echelon",
    f"{UNFINISHED}/lotsizing_echelon.py",
    note="calc_rho misses items more than two levels below the final product, so mils_echelon (207.5) disagrees with mils_standard (328.75) on make_data_10. mils_echelon_full_rho is the upstream model with rho = (I - phi)^-1 - I.",
)
def _():
    module = load(f"{UNFINISHED}/lotsizing_echelon.py")
    results = {}
    for name in ("make_data", "make_data_10"):
        data = getattr(module, name)()
        results[name] = {key: optimum(getattr(module, key)(*data)) for key in ("mils_standard", "mils_echelon")}
        results[name]["mils_echelon_full_rho"] = optimum(with_full_rho(module, data))
    return results


def with_full_rho(module, data):
    """Echelon model with rho = (I - phi)^-1 - I in place of the incomplete calc_rho."""
    original, items = module.calc_rho, data[2]

    def full_rho(phi):
        matrix = np.zeros((len(items),) * 2)
        for (i, j), units in phi.items():
            matrix[i - 1, j - 1] = units
        rho = np.linalg.inv(np.eye(len(items)) - matrix) - np.eye(len(items))
        return {(i, j): rho[i - 1, j - 1] for i in items for j in items if rho[i - 1, j - 1] > 1e-9}

    module.calc_rho = full_rho
    try:
        return module.mils_echelon(*data)
    finally:
        module.calc_rho = original


@case("unfinished/mctransp_tuplelist", f"{UNFINISHED}/mctransp_tuplelist.py")
def _():
    module = load(f"{UNFINISHED}/mctransp_tuplelist.py")
    return {f"inst{k}": optimum(module.mctransp(*getattr(module, f"make_inst{k}")())) for k in (1, 2)}


@case("unfinished/portfolio_soco", f"{UNFINISHED}/portfolio_soco.py")
def _():
    module = load(f"{UNFINISHED}/portfolio_soco.py")
    results = {}
    for beta in (0.1, 0.05, 0.02, 0.01):
        m = tight(module.p_portfolio(list(SIGMA), SIGMA, REVENUE, 0.95, beta))
        m.optimize()
        results[str(beta)] = m.getObjVal() if m.getStatus() == "optimal" else m.getStatus()
    return {"objective": results}


@case(
    "unfinished/scheduling",
    f"{UNFINISHED}/scheduling.py",
    note="Models as written upstream. The time-indexed model lets jobs start one period before their release date (77, true optimum 89), and the first cutting plane covers only the last job, so the LP values are not lower bounds.",
)
def _():
    module = load(f"{UNFINISHED}/scheduling.py")
    J, p, r, d, w = module.example(5)
    constant = sum(w[j] * p[j] for j in J)
    _, heuristic, _ = module.scheduling_cutting_plane(J, p, r, w)
    return {
        "linear_ordering": optimum(module.scheduling_linear_ordering(J, p, d, w)),
        # the upstream script adds sum w p here although this objective already contains it
        "time_index": optimum(module.scheduling_time_index(J, p, r, w)),
        "disjunctive": optimum(module.scheduling_disjunctive(J, p, r, w)) + constant,
        "cutting_plane_heuristic": heuristic,
        "cutting_plane_bounds": module.bounds,
    }


@case(
    "unfinished/staff_sched",
    f"{UNFINISHED}/staff_sched.py",
    note="Both instances are infeasible: 42 and 49 shifts are required, 40 are available.",
)
def _():
    module = load(f"{UNFINISHED}/staff_sched.py")
    results = {}
    for name in ("make_data_trick", "make_data"):
        m = module.staff(*getattr(module, name)())
        m.optimize()
        results[name] = m.getStatus()
    return {"status": results}


@case("unfinished/staff_sched_mo", f"{UNFINISHED}/staff_sched_mo.py")
def _():
    data = load(f"{UNFINISHED}/staff_sched.py").make_data_trick()
    module = load(f"{UNFINISHED}/staff_sched_mo.py")
    cand = module.solve_segment(*data)
    return {
        "minimum_cost": cand[0][1],
        "minimum_uncovered": cand[1][0],
        "cost_by_limit": {str(u): v for u, v in module.curve.items()},
    }


@case("unfinished/tsp_flow", f"{UNFINISHED}/tsp_flow.py")
def _():
    module = load(f"{UNFINISHED}/tsp_flow.py")
    V, c = tsp_instance(module, "tsp_flow", 50, 1)
    return {"objective": quiet(module.solve_tsp, V, c)[0]}


@case("unfinished/tsp_lazy", f"{UNFINISHED}/tsp_lazy.py")
def _():
    module = load(f"{UNFINISHED}/tsp_lazy.py")
    random.seed(1)
    V, c, x, y = module.make_data(200)
    freeze("tsp_lazy", {"seed": 1, "x": list(x.values()), "y": list(y.values())})
    return {"objective": quiet(module.solve_tsp, V, c)[0]}


@case(
    "unfinished/tsp_mo",
    f"{UNFINISHED}/tsp_mo.py",
    note="Costs are symmetric and times are not, so a tour and its reverse have equal cost. With weight 0 on the time "
    "only the cost of the ideal point model is therefore compared.",
)
def _():
    load("examples/finished/atsp.py")
    load(f"{UNFINISHED}/pareto_front.py")
    module = load(f"{UNFINISHED}/tsp_mo.py")
    base_model = module.base_model
    module.base_model = lambda *args: tight(base_model(*args))  # the ideal point models are quadratic
    random.seed(7)
    n = 20
    c, t, _, _ = module.make_data(n)
    freeze("tsp_mo", {"seed": 7, "n": n, "c": triples(c), "t": triples(t)})
    segment = module.solve_segment_time(n, c, t, 6)
    ideal = module.solve_ideal(n, c, t, 6)
    # The front holds the same tour several times with differences in the last digits, and a reversed
    # tour with the same cost that is slower.
    points = sorted({tuple(round(v, 9) for v in point) for point in module.solve_scalarization(n, c, t)})
    scalar = [p for p in points if not any(q != p and q[0] <= p[0] + 1e-8 and q[1] <= p[1] + 1e-8 for q in points)]
    return {
        "minimum_time": segment[0][0],
        "minimum_cost": segment[1][1],
        "segmentation_costs": [cost for _, cost in segment[2:]],
        "ideal_point_weight_0_cost": ideal[2][1],
        "ideal_point": [list(point) for point in ideal[3:]],
        "scalarization_front": [list(point) for point in scalar],
    }


@case("unfinished/tsptw", f"{UNFINISHED}/tsptw.py")
def _():
    module = load(f"{UNFINISHED}/tsptw.py")
    n = 5
    c = {(i, j): 0 if i == j else 9 if j == i % n + 1 else 10 for i in range(1, n + 1) for j in range(1, n + 1)}
    e, latest = dict.fromkeys(range(1, 6), 0), {1: 100, 2: 100, 3: 10, 4: 100, 5: 100}
    results = {"example": {k: optimum(getattr(module, k)(n, c, e, latest)) for k in ("mtztw", "mtz2tw", "tsptw2")}}
    random.seed(1)
    n = 10
    c, x, y, e, latest = module.make_data(n, 10)
    freeze("tsptw", {"seed": 1, "n": n, "c": triples(c), "e": list(e.values()), "l": list(latest.values())})
    results["random"] = {k: optimum(getattr(module, k)(n, c, e, latest)) for k in ("mtztw", "mtz2tw", "tsptw2")}
    return results


def vrp_instance(module, name, n):
    random.seed(1)
    V, c, q, Q = module.make_data(n)
    freeze(name, {"seed": 1, "n": n, "vehicles": 3, "Q": Q, "q": list(q.values()), "c": triples(c)})
    return V, c, 3, q, Q


@case("unfinished/vrp", f"{UNFINISHED}/vrp.py")
def _():
    module = load(f"{UNFINISHED}/vrp.py")
    return {"objective": quiet(module.solve_vrp, *vrp_instance(module, "vrp", 5))[0]}


@case(
    "unfinished/vrp_lazy",
    f"{UNFINISHED}/vrp_lazy.py",
    note="15 nodes instead of 19: SCIP did not finish the upstream size within 5000 s.",
)
def _():
    module = load(f"{UNFINISHED}/vrp_lazy.py")
    data = vrp_instance(module, "vrp_lazy", 15)
    module.V, _, _, module.q, module.Q = data  # the handler reads globals of the script
    m, handler = module.vrp(*data)
    m.setBoolParam("misc/allowstrongdualreds", 0)
    options = {"sepapriority": 0, "enfopriority": 1, "chckpriority": 1, "sepafreq": -1, "propfreq": -1}
    options |= {"eagerfreq": -1, "maxprerounds": 0, "delaysepa": False, "delayprop": False, "needscons": False}
    timing = {"presoltiming": pyscipopt.SCIP_PRESOLTIMING.FAST, "proptiming": pyscipopt.SCIP_PROPTIMING.BEFORELP}
    m.includeConshdlr(handler, "VRP", "VRP constraint handler", **options, **timing)
    return {"objective": quiet(optimum, m)}
