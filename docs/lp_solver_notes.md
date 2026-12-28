# LP Solver Implementation & Verification

**File:** `lp_solver.py`

## 1. Problem Formulation

We have a game matrix M of size m × n, with m training examples and n weak classifiers (stumps). Each entry is M[i,j] = yᵢ · hⱼ(xᵢ), which is −1 or +1. We want a convex combination p of the stumps that maximizes the minimum margin γ:

```
maximize    γ
subject to  Mp ≥ γ·1
            p₁ + p₂ + ... + pₙ = 1
            p ≥ 0,  γ any real number
```

## 2. Conversion to `scipy.optimize.linprog`

`linprog` (with the `highs` solver) solves minimization problems of the form:

```
minimize    cᵀx
subject to  A_ub x ≤ b_ub
            A_eq x = b_eq
            l ≤ x ≤ u
```

The decision variable is a single vector x = [p₁, ..., pₙ, γ]ᵀ of length n+1.

- Objective: minimize −γ, so c = [0, ..., 0, −1]ᵀ.
- Inequality constraints: rewrite Mp ≥ γ·1 as −Mp + γ·1 ≤ 0, so A_ub = [−M | 1] and b_ub = 0.
- Equality constraint: A_eq = [1, ..., 1, 0] and b_eq = 1, so p is a probability distribution.
- Bounds: each pⱼ is in [0, ∞) and γ is in (−∞, ∞), written `(None, None)`. SciPy's default bound is [0, ∞), so we have to change it for γ.

### Dual Extraction
HiGHS returns the shadow prices of the inequality constraints in `res.ineqlin.marginals`. Flipping their sign gives the optimal dual distribution q\* over the training examples, so we don't need to solve a second LP.

## 3. Verification & Test Suite Results

We tested the solver on five small matrices. Rows of M are separated by semicolons.

| Example | M | γ\* | p\* | q\* | Margins Mp\* |
|:--|:--|:-:|:--|:--|:--|
| M1: symmetric | [−1 1 1; 1 −1 1; 1 1 −1] | 1/3 | (1/3, 1/3, 1/3) | (1/3, 1/3, 1/3) | (1/3, 1/3, 1/3) |
| M2: one perfect stump | [1 −1; 1 1; 1 −1] | 1 | (1, 0) | (0, 1, 0) | (1, 1, 1) |
| M3: contradictory rows | [1 −1; −1 1; 1 1] | 0 | (0.5, 0.5) | (0.5, 0.5, 0) | (0, 0, 1) |
| M4: dominated stump | [1 −1 −1; −1 1 −1] | 0 | (0.5, 0.5, 0) | (0.5, 0.5) | (0, 0) |
| M5: negative margin | [−1 −1 1; −1 1 −1; 1 −1 −1] | −1/3 | (1/3, 1/3, 1/3) | (1/3, 1/3, 1/3) | (−1/3, −1/3, −1/3) |

### What the results show

**M1: the solver agrees with pen and paper.** We get γ\* = 1/3 with equal weight on all three stumps and all three examples. Each stump is wrong on a different example, so there is no reason to prefer any of them.

**M2: one stump is enough.** The first stump gets every example right (margin 1). Its column is all ones, so every q gives it edge 1. The q\* printed by the solver is just one of many optimal answers.

**M3: the easy example is ignored.** The first two rows pull in opposite directions, so the best we can do on both is 0. The third row already has margin 1, so it gets dual weight 0 (complementary slackness).

**M4: a useless stump gets nothing.** The third stump is wrong on both examples, so any weight on it would only lower the margin.

**M5: the margin can be negative.** Here γ\* = −1/3: no mix of these stumps classifies all examples correctly. With SciPy's default bound γ ≥ 0, this problem would be reported as infeasible.
