"""Run the original PySCIPOpt examples and record their results in oracle/expected.json.

    python oracle/run_reference.py <checkout of scipopt/PySCIPOpt> [case ...]

The upstream functions are imported from the checkout and called with the data of the
upstream `__main__` block. Files that do not run as they are (mostly those in
examples/unfinished, which still contain gurobipy calls) are patched in memory; every
patch is listed in PATCHES. Random instances are drawn with the upstream generator and the
seed given here and are stored in data/, from where the GAMSPy models read them.
"""

import contextlib
import importlib.util
import io
import json
import random
import runpy
import sys
import time
from pathlib import Path

import pyscipopt

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM, ARGUMENTS = Path(sys.argv[1]).resolve(), sys.argv[2:]
FINISHED, UNFINISHED = "examples/finished", "examples/unfinished"
sys.path.insert(0, str(UPSTREAM / FINISHED))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from upstream_patches import PATCHES  # noqa: E402

CASES = {}  # model file: (source, function, extra fields)


def case(model, source, **extra):
    def register(function):
        CASES[f"models/{model}.py"] = (source, function, extra)
        return function

    return register


def load(rel, more=()):
    """Import an upstream file after applying the patches listed for it (and `more`)."""
    path = UPSTREAM / rel
    text = path.read_text()
    for old, new in [*PATCHES.get(rel, []), *more]:
        assert old in text, f"{rel}: patch does not apply: {old!r}"
        text = text.replace(old, new)
    name = path.stem.replace("-", "_")
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(text, str(path), "exec"), module.__dict__)
    return module


def freeze(name, data):
    """Store an instance in data/, or check that the stored one is identical."""
    path = ROOT / "data" / f"{name}.json"
    text = json.dumps(data, separators=(",", ":")) + "\n"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(text), f"{path} differs from the regenerated instance"
    else:
        path.write_text(text)


def optimum(model, status="optimal"):
    model.hideOutput()
    model.optimize()
    assert model.getStatus() == status, model.getStatus()
    return model.getObjVal() if status == "optimal" else None


class RecordingModel(pyscipopt.Model):
    """Silent model that keeps every solved instance, for scripts without functions."""

    solved = []

    def optimize(self):
        self.hideOutput()
        super().optimize()
        self.solved.append(self)


pyscipopt.Model = RecordingModel  # seen by every upstream file loaded below


def run_script(rel):
    """Run an upstream script as __main__; return its globals, solved models and output."""
    RecordingModel.solved = []
    sys.argv = [rel]  # some scripts take an instance from the command line
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        scope = runpy.run_path(str(UPSTREAM / rel), run_name="__main__")
    return scope, RecordingModel.solved, out.getvalue()


def triples(values):
    return [[*key, value] for key, value in values.items()]


# ---------------------------------------------------------------- examples/tutorial


@case("tutorial/even", "examples/tutorial/even.py")
def _():
    module = load("examples/tutorial/even.py")
    module.fmtlen = 12
    return {"parity": [int(module.parity(value)) for value in module.example_values]}


@case("tutorial/logical", "examples/tutorial/logical.py", note="only the resultants are unique")
def _():
    solved = run_script("examples/tutorial/logical.py")[1]
    return logical_results(solved)


def logical_results(solved):
    values = [{v.name: round(m.getVal(v)) for v in m.getVars()} for m in solved]
    return {
        "and": values[0]["r"],
        "or": values[1]["r"],
        "xor_parity": sum(values[2][k] for k in "xyz") % 2,
        "xor_resultant": values[3]["r"],
    }


@case("tutorial/puzzle", "examples/tutorial/puzzle.py")
def _():
    scope = run_script("examples/tutorial/puzzle.py")[0]
    m = scope["model"]
    names = {"octopuses": "x", "turtles": "y", "cranes": "z"}
    return {"objective": m.getObjVal(), **{k: m.getVal(scope[v]) for k, v in names.items()}}


# ---------------------------------------------------------------- examples/finished


@case("finished/atsp", f"{FINISHED}/atsp.py")
def _():
    module = load(f"{FINISHED}/atsp.py")
    c = {(1, 2): 1989, (1, 3): 102, (1, 4): 102, (1, 5): 103, (2, 1): 104, (2, 3): 11, (2, 4): 104, (2, 5): 108}
    c |= {(3, 1): 107, (3, 2): 108, (3, 4): 19, (3, 5): 102, (4, 1): 109, (4, 2): 102, (4, 3): 107, (4, 5): 15}
    c |= {(5, 1): 13, (5, 2): 103, (5, 3): 104, (5, 4): 101}
    return {name: optimum(getattr(module, name)(5, c)) for name in ("mtz", "mtz_strong", "scf", "mcf")}


@case("finished/bpp", f"{FINISHED}/bpp.py")
def _():
    module = load(f"{FINISHED}/bpp.py")
    random.seed(256)
    s, B = module.DiscreteUniform()
    freeze("bpp", {"seed": 256, "bin_size": B, "items": s})
    return {"ffd_bins": len(module.FFD(s, B)), "objective": optimum(module.bpp(s, B))}


@case("finished/categorical_data", f"{FINISHED}/categorical_data.py")
def _():
    m = run_script(f"{FINISHED}/categorical_data.py")[1][0]
    return {"objective": m.getObjVal()}


@case("finished/diet", f"{FINISHED}/diet.py")
def _():
    module = load(f"{FINISHED}/diet.py")
    F, N, a, b, c, d = module.make_inst()
    results = {}
    for limit in [None, 3500, 3000, 2500]:
        b["Cal"] = limit
        results[str(limit)] = optimum(module.diet(F, N, a, b, c, d))
    return {"dishes": results}


@case("finished/eoq_en", f"{FINISHED}/eoq_en.py")
def _():
    module = load(f"{FINISHED}/eoq_en.py")
    m = module.eoq([1, 2, 3], *eoq_data(), 2000, 0.1, 10, 1000)
    return {"objective": optimum(m)}


def eoq_data():
    I = [1, 2, 3]
    return dict.fromkeys(I, 300), dict.fromkeys(I, 10), {1: 10, 2: 30, 3: 50}, {1: 20, 2: 40, 3: 10}


@case("finished/even", f"{FINISHED}/even.py")
def _():
    out = run_script(f"{FINISHED}/even.py")[2]
    words = [line.split(" is ")[1].split()[0] for line in out.splitlines()]
    return {"parity": [{"even": 0, "odd": 1, "neither": -1}[word] for word in words]}


@case("finished/flp", f"{FINISHED}/flp.py")
def _():
    module = load(f"{FINISHED}/flp.py")
    m = module.flp(*module.make_data())
    objective = optimum(m)
    return {"objective": objective, "facilities": [j for j, y in m.data[1].items() if m.getVal(y) > 0.5]}


@case("finished/flp_benders", f"{FINISHED}/flp-benders.py")
def _():
    module = load(f"{FINISHED}/flp-benders.py")
    master, sub = module.flp(*module.make_data())
    master.setPresolve(pyscipopt.SCIP_PARAMSETTING.OFF)
    master.setBoolParam("misc/allowstrongdualreds", False)
    master.setBoolParam("benders/copybenders", False)
    master.initBendersDefault(sub)
    objective = optimum(master)
    facilities = [j for j, y in master.data.items() if master.getVal(y) > 0.5]
    return {"objective": objective, "facilities": facilities}


def graph(name, module, n, prob, seed):
    random.seed(seed)
    V, E = module.make_data(n, prob)
    freeze(name, {"seed": seed, "nodes": len(V), "edges": [list(e) for e in E]})
    return V, E


@case("finished/gcp", f"{FINISHED}/gcp.py")
def _():
    module = load(f"{FINISHED}/gcp.py")
    V, E = graph("gcp", module, 20, 0.5, 1)
    return {name: optimum(getattr(module, name)(V, E, 10)) for name in ("gcp", "gcp_low", "gcp_sos")}


@case("finished/gcp_fixed_k", f"{FINISHED}/gcp_fixed_k.py")
def _():
    module = load(f"{FINISHED}/gcp_fixed_k.py")
    V, E = graph("gcp_fixed_k", module, 75, 0.25, 1)
    return {"colors": module.solve_gcp(V, E)[0]}


@case("finished/kmedian", f"{FINISHED}/kmedian.py")
def _():
    module = load(f"{FINISHED}/kmedian.py")
    random.seed(67)
    I, J, c, x, y = module.make_data(200, 200)
    freeze("kmedian", {"seed": 67, "x": x, "y": y, "k": 20})
    return {"objective": optimum(module.kmedian(I, J, c, 20))}


@case("finished/logical", f"{FINISHED}/logical.py", note="only the resultants are unique")
def _():
    return logical_results(run_script(f"{FINISHED}/logical.py")[1])


@case("finished/lotsizing_lazy", f"{FINISHED}/lotsizing_lazy.py")
def _():
    module = load(f"{FINISHED}/lotsizing_lazy.py")
    data = module.mk_example()
    return {
        "standard": optimum(module.sils(*data)),
        "cutting_planes": optimum(module.sils_cut(*data, module.Conshdlr_sils())),
    }


@case(
    "finished/lo_wines",
    f"{FINISHED}/lo_wines.py",
    note="SCIP reports the duals of the equivalent minimisation, so their sign is changed here. It treats the "
    "single-variable constraint on Castelao as a bound and shows its dual as the reduced cost of Sweet.",
)
def _():
    scope = run_script(f"{FINISHED}/lo_wines.py")[0]
    m = scope["model"]
    return {
        "objective": m.getObjVal(),
        "x": {j: m.getVal(v) for j, v in scope["x"].items()},
        "dual": {i: -m.getDualsolLinear(scope["c"][i]) for i in ("Alfrocheiro", "Baga")}
        | {"Castelao": m.getVarRedcost(scope["x"]["Sweet"])},
    }


SIGMA, REVENUE = {1: 0.07, 2: 0.09, 3: 0.1, 4: 0.2, 5: 0.3}, {1: 1.01, 2: 1.05, 3: 1.08, 4: 1.10, 5: 1.20}


@case("finished/markowitz_soco", f"{FINISHED}/markowitz_soco.py")
def _():
    module = load(f"{FINISHED}/markowitz_soco.py")
    return {"objective": optimum(tight(module.markowitz(list(SIGMA), SIGMA, REVENUE, 1.05)))}


def tight(model):
    """Tighten the feasibility tolerance of SCIP for models with nonlinear constraints."""
    model.setRealParam("numerics/feastol", 1e-9)
    return model


@case("finished/mctransp", f"{FINISHED}/mctransp.py")
def _():
    module = load(f"{FINISHED}/mctransp.py")
    return {f"inst{k}": optimum(module.mctransp(*getattr(module, f"make_inst{k}")())) for k in (1, 2, 3)}


@case("finished/mkp", f"{FINISHED}/mkp.py")
def _():
    module = load(f"{FINISHED}/mkp.py")
    return {"objective": optimum(module.mkp(*module.example()))}


@case(
    "finished/pfs",
    f"{FINISHED}/pfs.py",
    note="8 jobs and 5 machines instead of 15 and 10: SCIP did not finish the upstream size in reasonable time.",
)
def _():
    module = load(f"{FINISHED}/pfs.py")
    results = {"example": optimum(module.permutation_flow_shop(3, 3, module.example()))}
    random.seed(1)
    n, m = 8, 5
    p = module.make_data(n, m)
    freeze("pfs", {"seed": 1, "jobs": n, "machines": m, "p": triples(p)})
    return results | {"objective": optimum(module.permutation_flow_shop(n, m, p))}


POINTS = [-10, 10, 15, 25, 30, 35, 40, 45, 50, 55, 60, 70], [-20, -20, 15, -21, 0, 50, 18, 0, 15, 24, 10, 15]


@case("finished/piecewise", f"{FINISHED}/piecewise.py")
def _():
    module = load(f"{FINISHED}/piecewise.py")
    names = ["mult_selection", "convex_comb_sos", "convex_comb_dis", "convex_comb_dis_log"]
    results = {}
    for name in [*names, "convex_comb_agg", "convex_comb_agg_log"]:
        m = pyscipopt.Model(name)
        X, Y = getattr(module, name)(m, *POINTS)[:2]
        u = m.addVar(vtype="C", name="u")
        m.addCons(3 * X + 4 * Y <= 250, "A")
        m.addCons(7 * X - 2 * Y + 3 * u == 170, "B")
        m.setObjective(2 * X + 15 * Y + 5 * u, "maximize")
        results[name] = {"objective": optimum(m), "X": m.getVal(X), "Y": m.getVal(Y), "u": m.getVal(u)}
    return results


@case("finished/prodmix_soco", f"{FINISHED}/prodmix_soco.py")
def _():
    module = load(f"{FINISHED}/prodmix_soco.py")
    return {"objective": optimum(tight(module.prodmix(*module.make_data())))}


@case(
    "finished/rcs",
    f"{FINISHED}/rcs.py",
    note="Upstream reuses a loop variable, so the resource limits hold only up to period T-p+1 of the last job (`upstream`). `all_periods` is the same code with the range corrected.",
)
def _():
    results = {}
    limits = (
        "    for t in range(1, T - p[j] + 2):\n        for r in R:",
        "    for t in range(1, T + 1):\n        for r in R:",
    )
    for key, patch in (("upstream", []), ("all_periods", [limits])):
        module = load(f"{FINISHED}/rcs.py", patch)
        for name in ("make_1r", "make_2r"):
            m = module.rcs(*getattr(module, name)())
            m.optimize()
            results.setdefault(name, {})[key] = m.getObjVal() if m.getStatus() == "optimal" else m.getStatus()
    return results


@case("finished/ssa", f"{FINISHED}/ssa.py")
def _():
    module = load(f"{FINISHED}/ssa.py")
    random.seed(1)
    z, sigma, h, T, K, n = module.make_data()
    freeze("ssa", {"seed": 1, "z": z, "sigma": sigma, "h": [h[i] for i in range(1, n + 1)], "T": list(T.values())})
    return {"objective": optimum(module.ssa(n, h, K, lambda i, k: sigma * z * module.math.sqrt(k), T))}


@case("finished/ssp", f"{FINISHED}/ssp.py")
def _():
    module = load(f"{FINISHED}/ssp.py")
    return {"objective": optimum(module.ssp(*graph("ssp", module, 100, 0.5, 1)))}


@case("finished/sudoku", f"{FINISHED}/sudoku.py")
def _():
    sol = run_script(f"{FINISHED}/sudoku.py")[0]["sol"]
    return {"grid": [[sol[i, j] for j in range(9)] for i in range(9)]}


@case("finished/transp", f"{FINISHED}/transp.py")
def _():
    module = load(f"{FINISHED}/transp.py")
    results = {}
    for name in ("make_inst1", "make_inst2"):
        m = module.transp(*getattr(module, name)())
        results[name[5:]] = m.getObjVal()
    return results


@case("finished/transp_nofn", f"{FINISHED}/transp_nofn.py")
def _():
    return {"objective": run_script(f"{FINISHED}/transp_nofn.py")[0]["model"].getObjVal()}


@case("finished/tsp", f"{FINISHED}/tsp.py")
def _():
    module = load(f"{FINISHED}/tsp.py")
    V, c = tsp_instance(module, "tsp", 200, 1)
    with contextlib.redirect_stdout(io.StringIO()):
        return {"objective": module.solve_tsp(V, c)[0]}


def tsp_instance(module, name, n, seed):
    lazy = load(f"{UNFINISHED}/tsp_lazy.py")  # same generator, but it also returns the coordinates
    random.seed(seed)
    V, c, x, y = lazy.make_data(n)
    random.seed(seed)
    assert module.make_data(n)[1] == c
    freeze(name, {"seed": seed, "x": list(x.values()), "y": list(y.values())})
    return V, c


@case("finished/weber_soco", f"{FINISHED}/weber_soco.py")
def _():
    module = load(f"{FINISHED}/weber_soco.py")
    random.seed(3)
    I, J, x, y, w = module.make_data(7, 1)
    freeze("weber_soco", {"seed": 3, **{k: list(v.values()) for k, v in {"x": x, "y": y, "w": w}.items()}})
    single = optimum(module.weber(I, x, y, w))
    return {"single": single, "multiple": optimum(module.weber_MS(I, J, x, y, w))}


# ------------------------------------------------------------------------- driver


def main():
    import reference_docs  # noqa: F401  registers the remaining cases
    import reference_unfinished  # noqa: F401

    wanted = ARGUMENTS
    path = ROOT / "oracle" / "expected.json"
    for model, (source, function, extra) in CASES.items():
        if wanted and not any(w in model for w in wanted):
            continue
        start = time.time()
        try:
            results = function()
        except Exception as error:
            print(f"{model}: FAILED {type(error).__name__}: {error}", flush=True)
            continue
        expected = json.loads(path.read_text()) if path.exists() else {}
        expected[model] = {"source": source, "kind": "executed", **extra, "expected": results}
        print(f"{model} ({time.time() - start:.1f} s): {str(results)[:300]}", flush=True)
        path.write_text(json.dumps(dict(sorted(expected.items())), indent=1) + "\n")


if __name__ == "__main__":
    sys.modules["run_reference"] = sys.modules["__main__"]
    main()
