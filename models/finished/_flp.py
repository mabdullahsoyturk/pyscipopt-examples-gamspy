"""Data of the capacitated facility location example."""

DEMAND = {1: 80, 2: 270, 3: 250, 4: 160, 5: 180}
CAPACITY = {1: 500, 2: 500, 3: 500}
FIXED_COST = {1: 1000, 2: 1000, 3: 1000}
COST = {1: [4, 6, 9], 2: [5, 4, 7], 3: [6, 3, 4], 4: [8, 5, 3], 5: [10, 8, 4]}  # customer: cost from each facility
COST_RECORDS = [(i, j, value) for i, row in COST.items() for j, value in zip(CAPACITY, row)]
