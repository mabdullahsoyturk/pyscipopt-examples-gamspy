"""Facility location with concave costs, seven piecewise-linear formulations (flp_nonlinear.py)."""

from _flp_nonlinear import piecewise_model

NAMES = {
    "mselect": "mult_selection",
    "cc_dis": "convex_comb_dis",
    "cc_dis_log": "convex_comb_dis_log",
    "cc_agg": "convex_comb_agg",
    "cc_agg_log": "convex_comb_agg_log",
    "sos": "convex_comb_sos",
}
INTERVALS = 4


def solve():
    results = {name: piecewise_model("flp_nonlinear", INTERVALS, f) for name, f in NAMES.items()}
    results["cc_dis_strong"] = piecewise_model("flp_nonlinear", INTERVALS, "convex_comb_dis", strong=True)
    return results


if __name__ == "__main__":
    print(solve())
