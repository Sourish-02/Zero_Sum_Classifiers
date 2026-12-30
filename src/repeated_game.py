"""Repeated zero-sum game for boosting (Project 07).

M[i, j] = y_i * h_j(x_i): +1 if stump j is correct on example i, else -1.
The example player holds weights q over rows. The stump player answers
with the column that does best against q.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class GameResult:
    p: np.ndarray            # final vote: selection frequency of each stump
    q: np.ndarray            # example weights after the last update
    choices: np.ndarray      # stump chosen in each round, shape (T,)
    min_margins: np.ndarray  # min_i (M p_t)_i after each round t, shape (T,)


def best_stump(M, q, tol=1e-12):
    """Return j maximising sum_i q_i M_ij (ties go to the lowest index)."""
    edges = q @ M
    # The tolerance stops rounding noise from deciding exact ties.
    return int(np.flatnonzero(edges >= edges.max() - tol)[0])


def play(M, eta, T):
    """Play T rounds with a fixed learning rate eta > 0."""
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or M.size == 0:
        raise ValueError("M must be a non-empty 2-D array")
    if eta <= 0 or T < 1:
        raise ValueError("need eta > 0 and T >= 1")

    m, n = M.shape
    q = np.full(m, 1.0 / m)
    log_q = np.zeros(m)              # logs avoid underflow for large T
    counts = np.zeros(n)
    margin_sum = np.zeros(m)         # running sum of chosen columns
    choices = np.empty(T, dtype=int)
    min_margins = np.empty(T)

    for t in range(T):
        j = best_stump(M, q)
        choices[t] = j
        counts[j] += 1
        margin_sum += M[:, j]
        min_margins[t] = margin_sum.min() / (t + 1)

        # q_i <- q_i * exp(-eta * M_ij), then renormalise
        log_q -= eta * M[:, j]
        log_q -= log_q.max()
        q = np.exp(log_q)
        q /= q.sum()

    return GameResult(counts / T, q, choices, min_margins)


def gap_bound(m, eta, T):
    """Guarantee: min_i (M p)_i >= game value - gap_bound."""
    return np.log(m) / (eta * T) + eta / 2


if __name__ == "__main__":
    M = np.ones((3, 3)) - 2 * np.eye(3)
    value = 1 / 3  # exact optimum for this matrix

    first = play(M, eta=0.1, T=6)
    print("First six stumps (1-based):", first.choices + 1)

    print("\n  eta      T   min margin        gap      bound")
    for eta in (0.5, 0.1, 0.01):
        for T in (10, 100, 1000, 10000):
            r = play(M, eta, T)
            margin = r.min_margins[-1]
            gap = value - margin
            bound = gap_bound(3, eta, T)
            assert np.isclose(margin, (M @ r.p).min())
            assert -1e-12 <= gap <= bound + 1e-12
            print(f"{eta:5} {T:6} {margin:12.6f} {gap:10.6f} {bound:10.6f}")

    r = play(M, eta=0.1, T=10000)
    print("\nFinal vote p:", r.p.round(4))
    print("All checks passed.")
