import numpy as np
from scipy.optimize import linprog


def solve_margin_lp(M: np.ndarray) -> dict:
    M = np.asarray(M,dtype=float)
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        raise ValueError("M must be a non-empty 2D array of shape (m,n).")
    m,n = M.shape

    # Decision vector x = [p1, ..., pn, gamma]^T
    # p = [p1, ..., pn]^T
    # 1(m) = [1,1,...m times ,...,1]^T
    # 0(m) = [0,0...m times,...,0]^T

    c = np.zeros(n+1)
    c[-1] = -1.0  # maximize gamma (c^Tx = -gamma )

    # Inequality: -M*p + gamma*1(m) <= 0(m)
    Aiq = np.hstack([-M,np.ones((m,1))])
    biq = np.zeros(m)

    # Equality: sum(p) = 1 (0 coefficient on gamma)
    Aeq = np.ones((1,n+1))
    Aeq[0,-1] = 0.0
    beq = np.array([1.0])

    # Bounds: pj >= 0, gamma belongs to Real Number Set
    bounds = [(0.0, None)] * n + [(None, None)]

    res = linprog(c,A_ub=Aiq,b_ub=biq,A_eq=Aeq,b_eq=beq,bounds=bounds,method="highs")

    if not res.success:
        raise RuntimeError(f"LP solver failed: {res.message}")

    optimal_p = res.x[:n]
    optimal_gamma = float(res.x[-1])

    # Extract dual optimal example distribution q from inequality marginals
    optimal_q = -res.ineqlin.marginals
    optimal_q = np.clip(optimal_q,0.0,None)
    if optimal_q.sum() > 0:
        optimal_q /= optimal_q.sum()

    # Results
    return {"gamma": optimal_gamma,"p": optimal_p,"q": optimal_q,"margins": M@optimal_p,"success": res.success}


if __name__ == "__main__":
    # Example 1
    M1 = np.array([[-1,1,1],[1,-1,1],[1,1,-1]])

    # Example 2
    M2 = np.array([[1,-1],[1,1],[1,-1]])

    # Example 3
    M3 = np.array([[1,-1],[-1,1],[1,1]])

    # Example 4
    M4 = np.array([[1,-1,-1],[-1,1,-1]])

    # Example 5
    M5 = np.array([[-1,-1,1],[-1,1,-1],[1,-1,-1]])

    examples = [("Example 1 ->",M1),("Example 2->",M2),("Example 3->",M3),("Example 4->",M4),("Example 5->",M5)]

    for name,M in examples:
        out = solve_margin_lp(M)
        print(f"  gamma*  = {round(out['gamma'], 6) + 0.0:.6f}")
        print(f"  p*      = {np.round(out['p'], 4) + 0.0}")
        print(f"  q*      = {np.round(out['q'], 4) + 0.0}")
        print(f"  margins = {np.round(out['margins'], 4) + 0.0}\n")
