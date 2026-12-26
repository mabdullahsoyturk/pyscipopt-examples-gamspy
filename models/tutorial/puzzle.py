"""Octopuses, turtles and cranes: fewest octopuses and turtles for 32 heads and 80 legs (puzzle.py)."""

import gamspy as gp


def solve():
    m = gp.Container()
    a = gp.Set(m, "a", records=["octopuses", "turtles", "cranes"], description="animals")
    legs = gp.Parameter(m, "legs", domain=a, records=[("octopuses", 8), ("turtles", 4), ("cranes", 2)])
    x = gp.Variable(m, "x", domain=a, type="integer")
    heads = gp.Equation(m, "heads", definition=gp.Sum(a, x[a]) == 32)
    total_legs = gp.Equation(m, "total_legs", definition=gp.Sum(a, legs[a] * x[a]) == 80)
    objective = x["octopuses"] + x["turtles"]
    model = gp.Model(m, "puzzle", equations=[heads, total_legs], problem="MIP", sense="min", objective=objective)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, **x.toDict()}


if __name__ == "__main__":
    print(solve())
