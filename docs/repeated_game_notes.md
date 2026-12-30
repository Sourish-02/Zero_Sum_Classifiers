# Notes: the repeated game

## 1. Setup

- `M[i, j] = y_i * h_j(x_i)`: +1 if stump `j` is correct on example `i`, else -1.
- `p`: weights on stumps (the vote). `q`: weights on examples.
- Margin of example `i`: `(Mp)_i`. We want the smallest margin to be as large as possible.

## 2. The algorithm

Start with uniform `q`. In each of `T` rounds:

1. Choose the stump `j` that maximises `sum_i q_i M_ij`.
2. Update `q_i <- q_i * exp(-eta * M_ij)`.
3. Renormalise `q` so it sums to 1.

At the end, `p_j` = (number of times stump `j` was chosen) / `T`.

The score in step 1 equals `1 - 2 * weighted error`, so it picks the stump with the lowest weighted error. Step 2 lowers the weight of correct examples and raises the weight of mistakes.

## 3. `repeated_game.py`

| Part | What it does |
|---|---|
| `GameResult` | Holds `p`, `q`, `choices`, `min_margins` |
| `best_stump(M, q)` | Picks the best stump; ties go to the lowest index |
| `play(M, eta, T)` | Runs the game |
| `gap_bound(m, eta, T)` | Worst-case distance below the optimum |

The code stores logarithms of the weights to avoid underflow. Stumps are numbered from 0 in `choices`.

## 4. The 3x3 example

`M` has -1 on the diagonal and +1 elsewhere.

- The stumps are chosen in the cycle 1, 2, 3, 1, 2, 3, ...
- The vote approaches `p = (1/3, 1/3, 1/3)`.
- The optimum is 1/3: the three margins of any vote add to 1, so the smallest cannot exceed 1/3.

| T | Min margin |
|---|---|
| 10 | 0.200000 |
| 100 | 0.320000 |
| 1000 | 0.332000 |
| 10000 | 0.333200 |

## 5. Guarantee

`min margin >= gamma* - ln(m) / (eta * T) - eta / 2`

Here `gamma*` is the LP optimum and `m` is the number of examples. For a known `T`, `eta = sqrt(2 ln m / T)` gives the best bound.

## 6. `compare.py`

It solves the 3x3 matrix two ways:

- `solve_margin_lp(M)` from `lp_solver.py` gives the exact optimum.
- `play(M, eta=0.1, T=1000)` gives the repeated game's approximation.

Run it from the project folder:

```
python3 src/compare.py
```

Expected output:

```
LP optimum:           0.333333
Repeated game margin: 0.332000
```

The difference is `4 / (3T)`, about 0.001333 at `T = 1000`. It applies when `T` leaves remainder 1 on division by 3. If `T` is a multiple of 3, the game reaches 1/3.

It needs NumPy and SciPy, and `lp_solver.py` in the same `src/` folder.
