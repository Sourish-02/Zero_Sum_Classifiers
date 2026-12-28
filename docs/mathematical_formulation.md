# Mathematical Formulation & Minimax Interpretation

**Solver:** `lp_solver.py` (see `lp_solver_notes.md` for the implementation and tests)

## 1. Setup

We have m training examples (xᵢ, yᵢ) with labels yᵢ = −1 or +1, and n weak classifiers (stumps) hⱼ that predict −1 or +1. The game matrix M has size m × n, with entries M[i,j] = yᵢ · hⱼ(xᵢ). An entry is +1 if stump j is correct on example i, and −1 if it is wrong.

| Symbol | Meaning |
|:--|:--|
| p = [p₁, ..., pₙ]ᵀ | Weights on the stumps: p ≥ 0 and p₁ + ... + pₙ = 1 |
| q = [q₁, ..., qₘ]ᵀ | Weights on the examples: q ≥ 0 and q₁ + ... + qₘ = 1 |
| (Mp)ᵢ | **Margin** of example i: positive exactly when the weighted vote gets it right |
| (Mᵀq)ⱼ | **Edge** of stump j: its weighted accuracy minus its weighted error under q |
| γ | Lower bound on every margin (primal variable) |
| v | Upper bound on every edge (dual variable) |

A star marks an optimal value: γ\*, p\*, q\*, v\*.

## 2. The Maximin Objective

We judge a vote p by its worst example, and we want the vote whose worst example is best:

```
γ* = max over p of ( min over i of (Mp)ᵢ )
```

This answers the main question of the project. Some vote is correct on every training example exactly when γ\* > 0.

## 3. The Primal LP

The minimum of several margins is not a linear function of p, so we cannot give it to an LP solver directly. Instead we add a variable γ that must stay below every margin, and push it up. For a fixed p, γ stops at the smallest entry of Mp, which is the worst margin. Maximizing over p and γ together therefore solves the maximin problem:

```
maximize    γ
subject to  Mp ≥ γ·1
            p₁ + p₂ + ... + pₙ = 1
            p ≥ 0,  γ any real number
```

This is the problem solved in `lp_solver.py`. We leave γ free because the best minimum margin can be negative.

## 4. The Dual LP

The dual has one variable qᵢ ≥ 0 for each margin constraint of the primal, and one free variable v for the constraint p₁ + ... + pₙ = 1:

```
minimize    v
subject to  Mᵀq ≤ v·1
            q₁ + q₂ + ... + qₘ = 1
            q ≥ 0,  v any real number
```

The dual variables q form a probability distribution over the training examples. This is the q\* that the solver reads from `res.ineqlin.marginals`.

### What v does
For a fixed q, v must stay above every edge. Minimizing pushes v down until it stops at the **largest** entry of Mᵀq, not the smallest, since going lower would break the constraint for the largest one. The dual is therefore a minimax problem:

```
v* = min over q of ( max over j of (Mᵀq)ⱼ )
```

| | Variable | Direction | Stops at |
|:--|:-:|:--|:--|
| Primal | γ | pushed up | smallest margin in Mp |
| Dual | v | pushed down | largest edge in Mᵀq |

### Why the two values agree
For any feasible p, γ and feasible q, v, **weak duality** gives

```
γ ≤ qᵀMp ≤ v
```

The first step holds because qᵀMp is an average of margins, which are all at least γ. The second holds because it is also an average of edges, which are all at most v.

The primal is feasible (any p with γ = −1) and bounded (no margin is above 1), so **strong duality** for LPs gives γ\* = v\*. This has two useful consequences:

- **Optimality check:** if some p and q satisfy min (Mp)ᵢ = max (Mᵀq)ⱼ, then both are optimal.
- **Complementary slackness:** q\* puts weight only on examples whose margin equals γ\*, and p\* puts weight only on stumps whose edge equals γ\*.

## 5. The Minimax Interpretation

The two LPs describe the two sides of one zero-sum game with payoff qᵀMp. One player receives the payoff and the other pays it.

| | Stump player | Example player |
|:--|:--|:--|
| Chooses | p, weights on the columns of M | q, weights on the rows of M |
| Wants | a large payoff, so high margins | a small payoff, so low edges |
| Best reply | a stump with the largest edge (Mᵀq)ⱼ | an example with the smallest margin (Mp)ᵢ |
| Solves | the primal LP | the dual LP |
| Guarantees | at least γ\*, whatever q is | at most γ\*, whatever p is |

Strong duality is then the minimax theorem for this game:

```
max over p of ( min over q of qᵀMp )  =  min over q of ( max over p of qᵀMp )  =  γ*
```

The inner minimum over q is the same as the minimum over single examples in Section 2, because an average of margins is never below the smallest one. The same argument works for p and the largest edge.

### Connection to boosting
By the minimax theorem, these two statements are equivalent for any γ:

- For every weighting q of the examples, some stump has edge at least γ.
- One fixed vote p has margin at least γ on every example.

An edge of γ means a weighted error of 1/2 − γ/2. So if some stump always does slightly better than chance, however the examples are weighted, then a single vote of stumps gets every training example right.

## 6. Verification by Hand

### M1: the 3 × 3 example
M1 = [−1 1 1; 1 −1 1; 1 1 −1], so stump j is wrong only on example j.

**The uniform vote gives 1/3.** With p = (1/3, 1/3, 1/3), every margin is (−1 + 1 + 1)/3 = 1/3. Each stump makes an error, but the vote makes none.

**No other vote does better.** Row i has −1 in position i and +1 elsewhere, and the weights sum to 1, so

```
(Mp)ᵢ = (1 − pᵢ) − pᵢ = 1 − 2pᵢ
```

The worst margin is 1 − 2·max pᵢ. Three weights that sum to 1 have a maximum of at least 1/3, so the worst margin is at most 1/3. We reach 1/3 only when all three weights are equal, so p\* = (1/3, 1/3, 1/3) is the only optimal vote.

**The dual agrees.** M1 is symmetric, so in the same way (Mᵀq)ⱼ = 1 − 2qⱼ, and the largest edge is 1 − 2·min qⱼ. This is smallest when q\* = (1/3, 1/3, 1/3), where every edge is 1/3. Both sides give γ\* = v\* = 1/3, which matches the solver.

**Neither player wants to move.** If the stump player puts more than 1/3 on stump j, the example player answers with example j and the payoff falls below 1/3. If the example player puts less than 1/3 on example j, the stump player answers with stump j and the payoff rises above 1/3.

### The other test matrices
The optimality check from Section 4 also confirms the solver's values for M2 to M5. In each row the smallest margin equals the largest edge.

| Example | Margins Mp\* | Edges Mᵀq\* | γ\* = v\* |
|:--|:--|:--|:-:|
| M2: one perfect stump | (1, 1, 1) | (1, 1) | 1 |
| M3: contradictory rows | (0, 0, 1) | (0, 0) | 0 |
| M4: dominated stump | (0, 0) | (0, 0, −1) | 0 |
| M5: negative margin | (−1/3, −1/3, −1/3) | (−1/3, −1/3, −1/3) | −1/3 |

M3 and M4 also show complementary slackness. In M3 the third example has margin 1, above γ\* = 0, so q\* gives it no weight. In M4 the third stump has edge −1, below γ\* = 0, so p\* gives it no weight.
