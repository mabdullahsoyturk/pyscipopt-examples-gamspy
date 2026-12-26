"""Formulations of piecewise-linear functions, one function per element of a set j.

Each formulation gets the container, the set j of functions, the set k of breakpoints, the set
point[j,k] of existing breakpoints and their coordinates a[j,k] (increasing) and b[j,k]. It adds
its constraints and returns variables X[j] and Y[j] with Y = f(X).
"""

import math

import gamspy as gp


def gray(n):
    return n ^ (n // 2)


def coordinates(m, j, k, point, a):
    """X, Y and the set of segments [k, k+1]."""
    X = gp.Variable(m, "X_value", domain=j)
    Y = gp.Variable(m, "Y_value", domain=j)
    X.lo[j] = gp.Smin(point[j, k], a[j, k])
    X.up[j] = gp.Smax(point[j, k], a[j, k])
    segment = gp.Set(m, "segment", domain=[j, k])
    segment[j, k] = point[j, k] & point[j, k.lead(1)]
    return X, Y, segment


def weights(m, j, k, point, name="w"):
    """Weights in [0, 1]."""
    w = gp.Variable(m, name, domain=[j, k], type="positive")
    w.up[j, k] = 1
    return w


def combination(m, j, k, point, a, b, X, Y, w):
    """X and Y as convex combination of the breakpoints with weights w."""
    abscissa = gp.Equation(m, "abscissa", domain=j)
    abscissa[j] = X[j] == gp.Sum(k.where[point[j, k]], a[j, k] * w[j, k])
    ordinate = gp.Equation(m, "ordinate", domain=j)
    ordinate[j] = Y[j] == gp.Sum(k.where[point[j, k]], b[j, k] * w[j, k])
    convexity = gp.Equation(m, "convexity", domain=j)
    convexity[j] = gp.Sum(k.where[point[j, k]], w[j, k]) == 1


def segment_combination(m, j, k, segment, a, b, X, Y, left, right):
    """The same with separate weights for the left and right end of every segment."""
    abscissa = gp.Equation(m, "abscissa", domain=j)
    abscissa[j] = X[j] == gp.Sum(k.where[segment[j, k]], a[j, k] * left[j, k] + a[j, k.lead(1)] * right[j, k])
    ordinate = gp.Equation(m, "ordinate", domain=j)
    ordinate[j] = Y[j] == gp.Sum(k.where[segment[j, k]], b[j, k] * left[j, k] + b[j, k.lead(1)] * right[j, k])


def select_one(m, j, k, segment):
    """Binary z[j,k] that selects one segment."""
    z = gp.Variable(m, "z", domain=[j, k], type="binary")
    select = gp.Equation(m, "select", domain=j)
    select[j] = gp.Sum(k.where[segment[j, k]], z[j, k]) == 1
    return z


def mult_selection(m, j, k, point, a, b):
    X, Y, segment = coordinates(m, j, k, point, a)
    z = select_one(m, j, k, segment)
    w = gp.Variable(m, "w", domain=[j, k])
    slope = gp.Parameter(m, "slope", domain=[j, k])
    slope[segment[j, k]] = (b[j, k.lead(1)] - b[j, k]) / (a[j, k.lead(1)] - a[j, k])
    lower = gp.Equation(m, "lower", domain=[j, k])
    lower[segment[j, k]] = w[j, k] >= a[j, k] * z[j, k]
    upper = gp.Equation(m, "upper", domain=[j, k])
    upper[segment[j, k]] = w[j, k] <= a[j, k.lead(1)] * z[j, k]
    abscissa = gp.Equation(m, "abscissa", domain=j)
    abscissa[j] = X[j] == gp.Sum(k.where[segment[j, k]], w[j, k])
    ordinate = gp.Equation(m, "ordinate", domain=j)
    ordinate[j] = Y[j] == gp.Sum(
        k.where[segment[j, k]], (b[j, k] - slope[j, k] * a[j, k]) * z[j, k] + slope[j, k] * w[j, k]
    )
    return X, Y


def convex_comb_sos(m, j, k, point, a, b):
    X, Y, _ = coordinates(m, j, k, point, a)
    w = gp.Variable(m, "w", domain=[j, k], type="sos2")
    w.up[j, k] = 1
    combination(m, j, k, point, a, b, X, Y, w)
    return X, Y


def convex_comb_dis(m, j, k, point, a, b, strong=None):
    X, Y, segment = coordinates(m, j, k, point, a)
    z = select_one(m, j, k, segment)
    left, right = weights(m, j, k, point, "left"), weights(m, j, k, point, "right")
    segment_combination(m, j, k, segment, a, b, X, Y, left, right)
    selected = gp.Equation(m, "selected", domain=[j, k])
    selected[segment[j, k]] = left[j, k] + right[j, k] == z[j, k]
    if strong is not None:
        strong(segment, z)
    return X, Y


def bits(m, k, code):
    """Set of the bits needed for the segments and `is_one[k, bit]` for the given code."""
    n_segments = len(k) - 1
    n_bits = math.ceil(math.log2(n_segments))
    bit = gp.Set(m, "bit", records=[f"bit{n}" for n in range(n_bits)])
    records = [(label, f"bit{n}") for p, label in enumerate(k.toList()[:-1]) for n in range(n_bits) if code(p) >> n & 1]
    return bit, gp.Set(m, "is_one", domain=[k, bit], records=records)


def convex_comb_dis_log(m, j, k, point, a, b):
    """Needs the same breakpoints k for every j."""
    X, Y, segment = coordinates(m, j, k, point, a)
    left, right = weights(m, j, k, point, "left"), weights(m, j, k, point, "right")
    segment_combination(m, j, k, segment, a, b, X, Y, left, right)
    convexity = gp.Equation(m, "convexity", domain=j)
    convexity[j] = gp.Sum(k.where[segment[j, k]], left[j, k] + right[j, k]) == 1
    bit, is_one = bits(m, k, lambda n: n)
    g = gp.Variable(m, "g", domain=[j, bit], type="binary")
    ones = gp.Equation(m, "ones", domain=[j, bit])
    ones[j, bit] = gp.Sum(k.where[segment[j, k] & is_one[k, bit]], left[j, k] + right[j, k]) <= g[j, bit]
    zeros = gp.Equation(m, "zeros", domain=[j, bit])
    zeros[j, bit] = gp.Sum(k.where[segment[j, k] & ~is_one[k, bit]], left[j, k] + right[j, k]) <= 1 - g[j, bit]
    return X, Y


def convex_comb_agg(m, j, k, point, a, b):
    X, Y, segment = coordinates(m, j, k, point, a)
    z = select_one(m, j, k, segment)
    w = weights(m, j, k, point)
    combination(m, j, k, point, a, b, X, Y, w)
    adjacent = gp.Equation(m, "adjacent", domain=[j, k])
    adjacent[point[j, k]] = w[j, k] <= z[j, k.lag(1)] + z[j, k].where[segment[j, k]]
    return X, Y


def convex_comb_agg_log(m, j, k, point, a, b):
    """Gray code: a breakpoint gets positive weight only if both adjacent segments agree in a bit."""
    X, Y, segment = coordinates(m, j, k, point, a)
    w = weights(m, j, k, point)
    combination(m, j, k, point, a, b, X, Y, w)
    bit, is_one = bits(m, k, gray)
    g = gp.Variable(m, "g", domain=[j, bit], type="binary")
    all_ones = gp.Set(m, "all_ones", domain=[k, bit], description="1 in all adjacent segments")
    all_zeros = gp.Set(m, "all_zeros", domain=[k, bit], description="0 in all adjacent segments")
    all_ones[k, bit] = (is_one[k, bit] | k.last) & (is_one[k.lag(1), bit] | k.first)
    all_zeros[k, bit] = (~is_one[k, bit] | k.last) & (~is_one[k.lag(1), bit] | k.first)
    ones = gp.Equation(m, "ones", domain=[j, bit])
    ones[j, bit] = gp.Sum(k.where[all_ones[k, bit]], w[j, k]) <= g[j, bit]
    zeros = gp.Equation(m, "zeros", domain=[j, bit])
    zeros[j, bit] = gp.Sum(k.where[all_zeros[k, bit]], w[j, k]) <= 1 - g[j, bit]
    return X, Y


FORMULATIONS = {
    f.__name__: f
    for f in (
        mult_selection,
        convex_comb_sos,
        convex_comb_dis,
        convex_comb_dis_log,
        convex_comb_agg,
        convex_comb_agg_log,
    )
}
