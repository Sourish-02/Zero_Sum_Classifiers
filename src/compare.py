"""Compare the LP optimum with the repeated game on the 3x3 matrix."""
import numpy as np

from lp_solver import solve_margin_lp
from repeated_game import play

M = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
lp = solve_margin_lp(M)
game = play(M, eta=0.1, T=1000)

print(f"LP optimum:           {lp['gamma']:.6f}")
print(f"Repeated game margin: {game.min_margins[-1]:.6f}")
