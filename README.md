# PySCIPOpt examples in GAMSPy

GAMSPy translations of the models in `examples/tutorial`, `examples/finished`,
`examples/unfinished` and `docs/tutorials` of
[PySCIPOpt](https://github.com/scipopt/PySCIPOpt). Most of the examples were
written by Joao Pedro Pedroso, Mikio Kubo and co-authors for their book on
mathematical optimization with Python.

Translated from `scipopt/PySCIPOpt` at commit
`678ac4d3d66809c3b264171859bcff083f55f2ca`. This is an independent adaptation,
not affiliated with the PySCIPOpt authors.

## Usage

```sh
uv sync
uv run gamspy install solver scip --use-uv
uv run python models/finished/diet.py   # run one model
uv run pytest -n 4                      # compare every model with its reference value
```

Most models use CPLEX, which comes with GAMSPy; the nonlinear examples from the
documentation use SCIP, which the second command installs. Many instances are larger
than the size limits of the demo license, so a full or academic GAMSPy license
is needed to run everything.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares
them with `oracle/expected.json`. All values in that file come from running the
original PySCIPOpt code:

```sh
uv run --group oracle python oracle/run_reference.py <checkout of scipopt/PySCIPOpt>
```

The scripts in `examples/unfinished` still contain calls of gurobipy and do not
run as they are. The changes that were needed are listed in
`oracle/upstream_patches.py`. Where a model has several optimal solutions, only
the objective is compared.

Scripts that draw random data were run once with a fixed seed and the instances
are stored in `data/`. Three instances are smaller than upstream: `pfs` (8 x 5) and
`vrp_lazy` (15 nodes), where SCIP did not finish the original size in reasonable time,
and `lazycons` (100 nodes).

Constraint handlers and callbacks that add cuts are replaced by loops that solve,
add violated cuts and solve again.

## Remarks on the originals

- `finished/rcs.py`: the resource constraints cover only part of the periods because
  a loop variable is reused. Both versions are solved.
- `finished/piecewise.py`: the run labelled as logarithmic disaggregated model calls
  the non-logarithmic function.
- `unfinished/lotsizing_echelon.py`: `calc_rho` misses items more than two levels below
  the final product, so the echelon model is wrong for the second data set (207.5
  instead of 328.75). Both versions are solved.
- `unfinished/scheduling.py`: the time-indexed model lets jobs start one period before
  their release date, the script adds the constant sum of w p to an objective that
  already contains it, and the first constraint of the cutting plane heuristic covers
  only the last job.
- `unfinished/staff_sched.py` and `unfinished/diet_std.py`: the instances are infeasible.
- `unfinished/kcenter_binary_search.py`: `model.getStatus == "optimal"` lacks the
  parentheses and is never true.
- `unfinished/vrp_lazy.py`: `conscheck` tests the incumbent, not the given solution.
- `unfinished/eld.py`: `eld40` returns an undefined name.
- `docs/tutorials/lazycons.rst`: the degree constraints leave out the edges to node 0.
- `docs/tutorials/expressions.rst`: the example with sine and cosine is infeasible for
  the default lower bound 0, and a quotation mark is missing in the one with `log`.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [docs_tutorials/constypes](models/docs_tutorials/constypes.py) | Linear, bilinear, SOS1 and indicator constraints on three binaries (docs/tutorials/constypes.rst). | `docs/tutorials/constypes.rst` | executed |
| [docs_tutorials/expressions](models/docs_tutorials/expressions.py) | Nonlinear objective and nonlinear constraints (docs/tutorials/expressions.rst). | `docs/tutorials/expressions.rst` | executed |
| [docs_tutorials/iis](models/docs_tutorials/iis.py) | Irreducible infeasible subsystem of a small binary model (docs/tutorials/iis.rst). | `docs/tutorials/iis.rst` | executed |
| [docs_tutorials/lazycons](models/docs_tutorials/lazycons.py) | Travelling salesman problem with random costs and lazy subtour elimination (docs/tutorials/lazycons.rst). | `docs/tutorials/lazycons.rst` | executed |
| [docs_tutorials/matrix](models/docs_tutorials/matrix.py) | Matrix variables and constraints, a feasibility problem without meaning (docs/tutorials/matrix.rst). | `docs/tutorials/matrix.rst` | executed |
| [docs_tutorials/model](models/docs_tutorials/model.py) | Small linear program (docs/tutorials/model.rst). | `docs/tutorials/model.rst` | executed |
| [finished/atsp](models/finished/atsp.py) | Asymmetric travelling salesman problem: MTZ, lifted MTZ, single- and multi-commodity flow (atsp.py). | `examples/finished/atsp.py` | executed |
| [finished/bpp](models/finished/bpp.py) | Bin packing, Martello and Toth model with the number of bins from first fit decreasing (bpp.py). | `examples/finished/bpp.py` | executed |
| [finished/categorical_data](models/finished/categorical_data.py) | Assignment of employees to shifts with categorical availability data (categorical_data.py). | `examples/finished/categorical_data.py` | executed |
| [finished/diet](models/finished/diet.py) | Modern diet: as many different dishes as possible within nutrient limits (diet.py). | `examples/finished/diet.py` | executed |
| [finished/eoq_en](models/finished/eoq_en.py) | Multi-item capacitated economic order quantity, piecewise-linear convex combination (eoq_en.py). | `examples/finished/eoq_en.py` | executed |
| [finished/even](models/finished/even.py) | Even or odd: remainder of an integer modulo 2 as a MIP (finished/even.py). | `examples/finished/even.py` | executed |
| [finished/flp](models/finished/flp.py) | Capacitated facility location (flp.py). | `examples/finished/flp.py` | executed |
| [finished/flp_benders](models/finished/flp_benders.py) | Capacitated facility location by Benders decomposition (flp-benders.py). | `examples/finished/flp-benders.py` | executed |
| [finished/gcp](models/finished/gcp.py) | Graph colouring: basic model, ordered colours, ordered colours with SOS1 (gcp.py). | `examples/finished/gcp.py` | executed |
| [finished/gcp_fixed_k](models/finished/gcp_fixed_k.py) | Graph colouring by bisection on the number of colours (gcp_fixed_k.py). | `examples/finished/gcp_fixed_k.py` | executed |
| [finished/kmedian](models/finished/kmedian.py) | k-median problem: 200 random points, 20 facilities (kmedian.py). | `examples/finished/kmedian.py` | executed |
| [finished/lo_wines](models/finished/lo_wines.py) | Wine blending LP with dual values (lo_wines.py). | `examples/finished/lo_wines.py` | executed |
| [finished/logical](models/finished/logical.py) | AND, OR and XOR constraints (finished/logical.py). | `examples/finished/logical.py` | executed |
| [finished/lotsizing_lazy](models/finished/lotsizing_lazy.py) | Single-item lot sizing, standard model and cutting planes (lotsizing_lazy.py). | `examples/finished/lotsizing_lazy.py` | executed |
| [finished/markowitz_soco](models/finished/markowitz_soco.py) | Markowitz portfolio with independent returns and a minimum expected return (markowitz_soco.py). | `examples/finished/markowitz_soco.py` | executed |
| [finished/mctransp](models/finished/mctransp.py) | Multi-commodity transportation, three data sets (mctransp.py). | `examples/finished/mctransp.py` | executed |
| [finished/mkp](models/finished/mkp.py) | Multi-constrained knapsack (mkp.py). | `examples/finished/mkp.py` | executed |
| [finished/pfs](models/finished/pfs.py) | Permutation flow shop with position variables, minimum makespan (pfs.py). | `examples/finished/pfs.py` | executed |
| [finished/piecewise](models/finished/piecewise.py) | Six formulations of a piecewise-linear function in a small model (piecewise.py). | `examples/finished/piecewise.py` | executed |
| [finished/prodmix_soco](models/finished/prodmix_soco.py) | Robust product mix with second-order cone constraints (prodmix_soco.py). | `examples/finished/prodmix_soco.py` | executed |
| [finished/rcs](models/finished/rcs.py) | Resource constrained scheduling with a time-indexed model (rcs.py). | `examples/finished/rcs.py` | executed |
| [finished/ssa](models/finished/ssa.py) | Safety stock allocation in a serial system, concave cost with SOS2 variables (ssa.py). | `examples/finished/ssa.py` | executed |
| [finished/ssp](models/finished/ssp.py) | Maximum stable set in a random graph (ssp.py). | `examples/finished/ssp.py` | executed |
| [finished/sudoku](models/finished/sudoku.py) | Sudoku as a binary program (sudoku.py). | `examples/finished/sudoku.py` | executed |
| [finished/transp](models/finished/transp.py) | Transportation problem, two data sets (transp.py). | `examples/finished/transp.py` | executed |
| [finished/transp_nofn](models/finished/transp_nofn.py) | Transportation problem, the script version without functions (transp_nofn.py). | `examples/finished/transp_nofn.py` | executed |
| [finished/tsp](models/finished/tsp.py) | Travelling salesman problem, 200 random points, with subtour elimination cuts (tsp.py). | `examples/finished/tsp.py` | executed |
| [finished/weber_soco](models/finished/weber_soco.py) | Weber problem with second-order cone constraints, single and multiple source versions (weber_soco.py). | `examples/finished/weber_soco.py` | executed |
| [tutorial/even](models/tutorial/even.py) | Even or odd: remainder of an integer modulo 2 as a MIP (tutorial/even.py). | `examples/tutorial/even.py` | executed |
| [tutorial/logical](models/tutorial/logical.py) | AND, OR and XOR constraints (tutorial/logical.py). | `examples/tutorial/logical.py` | executed |
| [tutorial/puzzle](models/tutorial/puzzle.py) | Octopuses, turtles and cranes: fewest octopuses and turtles for 32 heads and 80 legs (puzzle.py). | `examples/tutorial/puzzle.py` | executed |
| [unfinished/cutstock](models/unfinished/cutstock.py) | Cutting stock by column generation, Gilmore and Gomory (cutstock.py). | `examples/unfinished/cutstock.py` | executed |
| [unfinished/diet_std](models/unfinished/diet_std.py) | Diet problem with integer dishes and tight nutrient limits (diet_std.py). | `examples/unfinished/diet_std.py` | executed |
| [unfinished/eld](models/unfinished/eld.py) | Economic load dispatch with valve-point loading, piecewise-linear lower approximation (eld.py). | `examples/unfinished/eld.py` | executed |
| [unfinished/eoq_soco](models/unfinished/eoq_soco.py) | Multi-item capacitated economic order quantity as a second-order cone program (eoq_soco.py). | `examples/unfinished/eoq_soco.py` | executed |
| [unfinished/flp_nonlinear](models/unfinished/flp_nonlinear.py) | Facility location with concave costs, seven piecewise-linear formulations (flp_nonlinear.py). | `examples/unfinished/flp_nonlinear.py` | executed |
| [unfinished/flp_nonlinear_soco](models/unfinished/flp_nonlinear_soco.py) | Facility location with concave costs: SOS2 approximation and second-order cones (flp_nonlinear_soco.py). | `examples/unfinished/flp_nonlinear_soco.py` | executed |
| [unfinished/gpp](models/unfinished/gpp.py) | Graph partitioning: linear, two quadratic and a second-order cone formulation (gpp.py). | `examples/unfinished/gpp.py` | executed |
| [unfinished/kcenter](models/unfinished/kcenter.py) | k-center problem as a min-max model (kcenter.py). | `examples/unfinished/kcenter.py` | executed |
| [unfinished/kcenter_binary_search](models/unfinished/kcenter_binary_search.py) | k-center problem by bisection on the covering distance (kcenter_binary_search.py). | `examples/unfinished/kcenter_binary_search.py` | executed |
| [unfinished/lotsizing](models/unfinished/lotsizing.py) | Multi-item lot sizing: standard model with (l,S) cuts and facility location model (lotsizing.py). | `examples/unfinished/lotsizing.py` | executed |
| [unfinished/lotsizing_cut](models/unfinished/lotsizing_cut.py) | Single-item lot sizing with cutting planes on the LP relaxation (lotsizing_cut.py). | `examples/unfinished/lotsizing_cut.py` | executed |
| [unfinished/lotsizing_echelon](models/unfinished/lotsizing_echelon.py) | Multi-item, multi-stage lot sizing: standard and echelon stock models (lotsizing_echelon.py). | `examples/unfinished/lotsizing_echelon.py` | executed |
| [unfinished/mctransp_tuplelist](models/unfinished/mctransp_tuplelist.py) | Multi-commodity transportation, the version that selects arcs with a tuplelist (mctransp_tuplelist.py). | `examples/unfinished/mctransp_tuplelist.py` | executed |
| [unfinished/portfolio_soco](models/unfinished/portfolio_soco.py) | Portfolio with a chance constraint on the loss, as a second-order cone program (portfolio_soco.py). | `examples/unfinished/portfolio_soco.py` | executed |
| [unfinished/scheduling](models/unfinished/scheduling.py) | Single-machine scheduling: four approaches for one example with six jobs (scheduling.py). | `examples/unfinished/scheduling.py` | executed |
| [unfinished/staff_sched](models/unfinished/staff_sched.py) | Staff scheduling with minimum cost (staff_sched.py). | `examples/unfinished/staff_sched.py` | executed |
| [unfinished/staff_sched_mo](models/unfinished/staff_sched_mo.py) | Staff scheduling with two objectives, cost and number of uncovered shifts (staff_sched_mo.py). | `examples/unfinished/staff_sched_mo.py` | executed |
| [unfinished/tsp_flow](models/unfinished/tsp_flow.py) | Travelling salesman problem with cuts from maximum flows, 50 random points (tsp_flow.py). | `examples/unfinished/tsp_flow.py` | executed |
| [unfinished/tsp_lazy](models/unfinished/tsp_lazy.py) | Travelling salesman problem, 200 random points, with lazy subtour elimination (tsp_lazy.py). | `examples/unfinished/tsp_lazy.py` | executed |
| [unfinished/tsp_mo](models/unfinished/tsp_mo.py) | Travelling salesman problem with two objectives, cost and time (tsp_mo.py). | `examples/unfinished/tsp_mo.py` | executed |
| [unfinished/tsptw](models/unfinished/tsptw.py) | Asymmetric travelling salesman problem with time windows, three MTZ-type models (tsptw.py). | `examples/unfinished/tsptw.py` | executed |
| [unfinished/vrp](models/unfinished/vrp.py) | Vehicle routing with 4 customers and 3 vehicles, cuts added until the solution is feasible (vrp.py). | `examples/unfinished/vrp.py` | executed |
| [unfinished/vrp_lazy](models/unfinished/vrp_lazy.py) | Vehicle routing with 14 customers and 3 vehicles, lazy capacity and subtour cuts (vrp_lazy.py). | `examples/unfinished/vrp_lazy.py` | executed |

## Not translated

- `examples/finished/nodesel_hybridestim.py`, `presol_shiftbound.py` and
  `plot_primal_dual_evolution.py`: demonstrations of SCIP plugins and of a plotting recipe.
- `examples/finished/read_tsplib.py`, `examples/unfinished/read_tsplib.py` and
  `examples/unfinished/pareto_front.py`: helper modules without a model.
- `docs/tutorials`: `branchrule`, `cutselector`, `eventhandler`, `heuristic`, `logfile`,
  `nodeselector`, `presolver`, `readwrite`, `scipdex`, `separator` and `vartypes` describe
  plugins and API calls and contain no complete optimization model.
- The timing experiment at the end of `examples/finished/gcp.py`, the 40-unit data of
  `eld.py` and the larger random instances listed in `lotsizing.py`.

## License

MIT, as the original. The copyright notice of PySCIPOpt is kept in [LICENSE](LICENSE).
