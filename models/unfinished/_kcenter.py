"""Instance of the k-center problems."""

import json
import math
from pathlib import Path

import gamspy as gp


def instance(name):
    """Container with customers i, facilities j and distances c; also the number of facilities."""
    data = json.loads((Path(__file__).parents[2] / "data" / f"{name}.json").read_text())
    points = list(enumerate(zip(data["x"], data["y"])))
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(points)), description="customers")
    j = gp.Alias(m, "j", i)
    distances = [(a, b, math.dist(p, q)) for a, p in points for b, q in points]
    c = gp.Parameter(m, "c", domain=[i, j], records=distances)
    return m, i, j, c, data["k"], max(d for *_, d in distances)
