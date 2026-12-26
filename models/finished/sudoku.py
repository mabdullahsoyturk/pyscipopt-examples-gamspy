"""Sudoku as a binary program (sudoku.py)."""

import gamspy as gp

GRID = """
53..7....
6..195...
.98....6.
8...6...3
4..8.3..1
7...2...6
.6....28.
...419..5
....8..79
""".split()


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(1, 10))
    r, c, k = (gp.Alias(m, name, n) for name in "rck")
    block = gp.Set(m, "block", records=[f"b{p}" for p in range(9)])
    cells = [(f"b{p // 3 * 3 + q // 3}", p + 1, q + 1) for p in range(9) for q in range(9)]
    in_block = gp.Set(m, "in_block", domain=[block, r, c], records=cells)
    x = gp.Variable(m, "x", domain=[r, c, k], type="binary")
    given = [(p + 1, q + 1, int(v)) for p, row in enumerate(GRID) for q, v in enumerate(row) if v != "."]
    fixed = gp.Set(m, "fixed", domain=[r, c, k], records=given)
    x.fx[fixed[r, c, k]] = 1
    cell = gp.Equation(m, "cell", domain=[r, c])
    cell[r, c] = gp.Sum(k, x[r, c, k]) == 1
    row = gp.Equation(m, "row", domain=[r, k])
    row[r, k] = gp.Sum(c, x[r, c, k]) == 1
    column = gp.Equation(m, "column", domain=[c, k])
    column[c, k] = gp.Sum(r, x[r, c, k]) == 1
    square = gp.Equation(m, "square", domain=[block, k])
    square[block, k] = gp.Sum(in_block[block, r, c], x[r, c, k]) == 1
    model = gp.Model(m, "sudoku", equations=m.getEquations(), problem="MIP", sense="feasibility")
    model.solve()
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    values = {(int(p), int(q)): int(v) for (p, q, v), level in x.toDict().items() if level > 0.5}
    return {"grid": [[values[p, q] for q in range(1, 10)] for p in range(1, 10)]}


if __name__ == "__main__":
    print(solve())
