"""Replacements that make the upstream files run with the current PySCIPOpt.

{file: [(old text, new text), ...]}. They change API calls only, unless a comment says otherwise.
"""

FREE = "model.freeTransform()\n"

HANDLER = [  # signatures of the constraint handler callbacks
    ("checklprows, printreason):", "checklprows, printreason, completely):"),
    (
        "def conslock(self, constraint, nlockspos, nlocksneg):",
        "def conslock(self, constraint, locktype, nlockspos, nlocksneg):",
    ),
]

PATCHES = {
    "examples/unfinished/cutstock.py": [
        # The master is built again as an LP with all patterns instead of master.relax() and Column().
        (
            "        relax = master.relax()\n        relax.optimize()\n"
            "        pi = [relax.getDualsolLinear(c) for c in relax.getConss()] # keep dual variables\n",
            "        relax = Model('relaxed master')\n        relax.setPresolve(SCIP_PARAMSETTING.OFF)\n"
            "        relax.setHeuristics(SCIP_PARAMSETTING.OFF)\n        relax.disablePropagation()\n"
            "        xr = [relax.addVar(name='x%s' % k) for k in range(K)]\n"
            # SCIP turns constraints with one variable into bounds and loses their duals, hence the slacks
            "        slack = [relax.addVar(name='s%s' % i) for i in range(m)]\n"
            "        cons = [relax.addCons(quicksum(t[k][i]*xr[k] for k in range(K) if t[k][i] > 0)"
            " - slack[i] == q[i]) for i in range(m)]\n"
            "        relax.setObjective(quicksum(xr), 'minimize')\n        relax.hideOutput()\n        relax.optimize()\n"
            "        pi = [relax.getDualsolLinear(c) for c in cons]\n        global lp_objective\n"
            "        lp_objective = relax.getObjVal()\n",
        ),
        ("int(y[i].X+0.5)", "int(knapsack.getVal(y[i])+0.5)"),
        (
            "        col = Column()\n        for i in range(m):\n            if t[K][i] > 0:\n"
            "                col.addTerms(t[K][i], orders[i])\n"
            '        x[K] = master.addVar(obj=1, vtype="I", name="x(%s)"%K, column=col)\n',
            '        x[K] = master.addVar(obj=1, vtype="I", name="x(%s)"%K)\n        for i in range(m):\n'
            "            if t[K][i] > 0:\n                master.addConsCoeff(orders[i], x[K], t[K][i])\n",
        ),
        ("int(x[k].X + .5)", "int(master.getVal(x[k]) + .5)"),
        ("from pyscipopt import Model, quicksum", "from pyscipopt import Model, quicksum, SCIP_PARAMSETTING"),
    ],
    "examples/unfinished/flp_nonlinear.py": [("        X[j].ub = M[j]\n", "")],  # redundant, set in piecewise.py
    "examples/unfinished/flp_nonlinear_soco.py": [("model.addQConstr(", "model.addCons(")],
    "examples/unfinished/gpp.py": [  # SCIP needs a linear objective
        (
            'model.setObjective(quicksum(x[i]*(1-x[j]) + x[j]*(1-x[i]) for (i,j) in E), "minimize")',
            "z = model.addVar(name='z')\n    model.addCons(quicksum(x[i]*(1-x[j]) + x[j]*(1-x[i]) for (i,j) in E) <= z)\n"
            "    model.setObjective(z, 'minimize')",
        ),
        (
            'model.setObjective(quicksum((x[i] - x[j]) * (x[i] - x[j]) for (i,j) in E), "minimize")',
            "z = model.addVar(name='z')\n    model.addCons(quicksum((x[i] - x[j]) * (x[i] - x[j]) for (i,j) in E) <= z)\n"
            "    model.setObjective(z, 'minimize')",
        ),
    ],
    "examples/unfinished/kcenter_binary_search.py": [
        ('        # print "\\n\\ncurrent theta:", theta\n', "        " + FREE),
        ('model.getStatus == "optimal"', 'model.getStatus() == "optimal"'),  # never true upstream
        ("    return facilities,edges\n", "    return facilities,edges,UB\n"),
    ],
    "examples/unfinished/lotsizing_cut.py": [
        ('y[t].vtype = "C"', 'model.chgVarType(y[t], "C")'),
        (
            "        for ell in Ts:\n            lhs = 0\n",
            "        ysol = {t: model.getVal(y[t]) for t in Ts}\n        xsol = {t: model.getVal(x[t]) for t in Ts}\n"
            "        objective = model.getObjVal()\n        model.freeTransform()\n"
            "        for ell in Ts:\n            lhs = 0\n",
        ),
        ("yt = model.getVal(y[t])", "yt = ysol[t]"),
        ("xt = model.getVal(x[t])", "xt = xsol[t]"),
        (
            "            if lhs < D[1,ell]:",
            "            if lhs < D[1,ell] - EPS:",
        ),  # EPS is defined but not used upstream
        ("    model.data = y,x,I\n    return model\n\n\ndef mk_example", "    return objective\n\n\ndef mk_example"),
    ],
    "examples/unfinished/lotsizing.py": [('    model.write("tmp.lp")\n', "")],
    "examples/unfinished/mctransp_tuplelist.py": [
        (
            "from pyscipopt import Model\n",
            "from pyscipopt import Model\n\n\nclass tuplelist(list):\n    def select(self, *pattern):\n"
            "        return [t for t in self if all(p == '*' or p == e for p, e in zip(pattern, t))]\n",
        ),
    ],
    "examples/unfinished/scheduling.py": [
        (
            "        model.optimize()\n        sol = sorted(",
            "        model.optimize()\n        bounds.append(model.getObjVal())\n        sol = sorted(",
        ),
        ("        S,S_ = [],[]\n", "        " + FREE + "        S,S_ = [],[]\n"),
        ('    bestobj = float("inf")\n', '    global bounds\n    bounds = []\n    bestobj = float("inf")\n'),
    ],
    "examples/unfinished/staff_sched_mo.py": [
        (
            '    model.setObjective(obj,"minimize")\n\n    model.optimize()\n',
            '    model.freeTransform()\n    model.setObjective(obj,"minimize")\n\n    model.optimize()\n',
        ),
        # Keep the optimal solution only: the other ones depend on the path of the solver.
        ("sols = model.getSols()\n", "sols = model.getSols()[:1]\n"),
        (
            "(model.getVal(var=U,solution=sol),model.getVal(var=C,solution=sol))",
            "(model.getSolVal(sol,U),model.getSolVal(sol,C))",
        ),
        (
            '        UConstr.setAttr("RHS",u_lim)\n        optimize(model,cand,C)\n',
            "        model.freeTransform()\n        model.chgRhs(UConstr,u_lim)\n        optimize(model,cand,C)\n"
            "        curve[u_lim] = cand[-1][1]\n",
        ),
        ("    max_u = max(ulist)\n", "    max_u = max(ulist)\n    global curve\n    curve = {}\n"),
        ("    UConstr = model.addCons(", "    model.freeTransform()\n    UConstr = model.addCons("),
        ('        print("limiting u to",u_lim)\n', ""),
    ],
    "examples/unfinished/tsp_flow.py": [
        (
            "            mflow.optimize()\n",
            "            mflow.setPresolve(SCIP_PARAMSETTING.OFF)\n            mflow.setHeuristics(SCIP_PARAMSETTING.OFF)\n"
            "            mflow.disablePropagation()\n            mflow.optimize()\n",
        ),
        ("from pyscipopt import Model, quicksum", "from pyscipopt import Model, quicksum, SCIP_PARAMSETTING"),
        ("mflow.ObjVal", "mflow.getObjVal()"),
        ("cons[i].Pi <= -1+EPS", "abs(mflow.getDualsolLinear(cons[i])) >= 1-EPS"),
        (
            "        main.addCons(\n            quicksum(x[i,j] for i in CutA",
            "        main.freeTransform()\n        main.addCons(\n            quicksum(x[i,j] for i in CutA",
        ),
        (
            "    def isMIP(x):\n        for var in x:\n            if var.vtype ==",
            "    def isMIP():\n        for var in x.values():\n            if var.vtype() ==",
        ),
        (
            "            for (i,j) in x:     # all",
            "            main.freeTransform()\n            for (i,j) in x:     # all",
        ),
    ],
    "examples/unfinished/tsp_lazy.py": HANDLER,
    "examples/unfinished/tsp_mo.py": [
        ("from pyscipopt import quicksum\n", "from pareto_front import pareto_front\nfrom pyscipopt import quicksum\n"),
        # Keep the optimal solution only: the other ones depend on the path of the solver.
        ("solutions = model.getSols()\n", "solutions = model.getSols()[:1]\n"),
        ("(model.getSolVal(T, sol), model.getSolVal(C))", "(model.getSolVal(sol, T), model.getSolVal(sol, C))"),
        ("    return status\n", "    global last\n    last = cand[-1]\n    model.freeTransform()\n    return status\n"),
        ("C1 = model.getVal(C)\n    T1 = model.getVal(T)", "T1, C1 = last"),
        ("C2 = model.getVal(C)\n    T2 = model.getVal(T)", "T2, C2 = last"),
        ("CM = model.getVal(C)\n        TM = model.getVal(T)", "TM, CM = last"),
    ],
    "examples/unfinished/vrp_lazy.py": [
        *HANDLER,
        # conscheck has to test the solution it is given, not the incumbent.
        ("def addCuts(self, checkonly):", "def addCuts(self, checkonly, sol=None):"),
        ("self.model.getVal(x[i, j]) > .5", "self.model.getSolVal(sol, x[i, j]) > .5"),
        ("self.addCuts(checkonly = True)", "self.addCuts(checkonly = True, sol = solution)"),
    ],
}
