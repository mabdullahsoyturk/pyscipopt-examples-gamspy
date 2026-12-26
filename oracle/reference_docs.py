"""Reference runs for the models in docs/tutorials. The code blocks of the .rst files are executed."""

import contextlib
import io

import numpy as np
import pyscipopt
from run_reference import UPSTREAM, case, freeze

DOCS = "docs/tutorials"


def blocks(name):
    """Return the Python code blocks of an .rst file, dedented."""
    lines = (UPSTREAM / DOCS / f"{name}.rst").read_text().splitlines()
    found = []
    for n, line in enumerate(lines):
        if line.strip() != ".. code-block:: python":
            continue
        body = []
        for text in lines[n + 1 :]:
            if text.strip() and not text.startswith(" "):
                break
            body.append(text)
        indent = min((len(b) - len(b.lstrip()) for b in body if b.strip()), default=0)
        found.append("\n".join(b[indent:] for b in body))
    return found


def execute(code, **scope):
    """Execute code with a new model called `scip`; returns the namespace."""
    scope = {"scip": pyscipopt.Model(), "quicksum": pyscipopt.quicksum, **scope}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code, scope)
    return scope


def find(name, text):
    return next(block for block in blocks(name) if text in block)


@case("docs_tutorials/constypes", f"{DOCS}/constypes.rst")
def _():
    scope = execute(find("constypes", "linear_cons =") + "\n" + find("constypes", "addConsSOS1"))
    scope["scip"].optimize()
    return {name: round(scope["scip"].getVal(scope[name])) for name in "xyz"}


@case("docs_tutorials/expressions", f"{DOCS}/expressions.rst", note="blocks without objective: feasibility only")
def _():
    scope = execute(find("expressions", "This will be our replacement objective variable"))
    scope["scip"].optimize()
    feasible = {}
    for name in ("poly_cons", "sqrt_cons", "abs_cons", "exp_cons", "sin_cons"):
        code = find("expressions", name).replace('name="log_cons)', 'name="log_cons")')  # missing quote upstream
        m = execute(code)["scip"]
        m.optimize()
        feasible[name.removesuffix("_cons")] = m.getStatus() == "optimal"
    return {"objective": scope["scip"].getObjVal(), "feasible": feasible}


@case(
    "docs_tutorials/iis",
    f"{DOCS}/iis.rst",
    note="The IIS is not unique. The size is compared, and that the {c2, c4} of the custom finder is one.",
)
def _():
    code = find("iis", "class SimpleIISFinder")
    model = "\n".join(line for line in find("iis", "Create and include the custom IIS finder").splitlines())
    automatic = "\n".join(line for line in model.splitlines() if "print" not in line)
    start = automatic.index("# Create and include the custom IIS finder")
    end = automatic.index("# Solve to verify infeasibility")
    default = execute(automatic[:start] + automatic[end:], Model=pyscipopt.Model)
    custom = execute(code + "\n" + model, Model=pyscipopt.Model)
    return {
        "status": default["model"].getStatus(),
        "iis_size": default["iis"].getSubscip().getNConss(),
        "custom_iis": sorted(c.name for c in custom["iis"].getSubscip().getConss()),
    }


@case(
    "docs_tutorials/lazycons",
    f"{DOCS}/lazycons.rst",
    note="100 nodes instead of 300. The degree constraints as printed skip node 0 (range(i-1, 0, -1)), so the result "
    "(118.7151 for this instance) is not a tour and depends on the order of the cuts. The reference is the printed "
    "code with range(i-1, -1, -1).",
)
def _():
    np.random.seed(1)
    code = "\n".join(blocks("lazycons")[1:]).replace("n = 300", "n = 100")
    assert "range(i-1, 0, -1)" in code
    code = code.replace("range(i-1, 0, -1)", "range(i-1, -1, -1)").replace('print("Constraint added!")', "pass")
    scope = execute(code, Conshdlr=pyscipopt.Conshdlr, SCIP_RESULT=pyscipopt.SCIP_RESULT)
    freeze("lazycons", {"seed": 1, "n": 100, "c": [list(scope["c"][i].values()) for i in range(99)]})
    scope["scip"].optimize()
    assert scope["scip"].getStatus() == "optimal"
    return {"objective": scope["scip"].getObjVal()}


@case("docs_tutorials/matrix", f"{DOCS}/matrix.rst", note="no objective: feasibility only")
def _():
    m = execute(find("matrix", "y <= x @ y"), exp=pyscipopt.exp, sin=pyscipopt.sin, sqrt=pyscipopt.sqrt)["scip"]
    m.optimize()
    return {"feasible": m.getStatus() == "optimal"}


@case("docs_tutorials/model", f"{DOCS}/model.rst")
def _():
    scope = execute(find("model", "2 * x + 3 * y - 5 * z"), Model=pyscipopt.Model)
    m = scope["scip"]
    return {"objective": m.getObjVal(), **{name: m.getVal(scope[name]) for name in "xyz"}}
