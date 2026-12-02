import numpy as np
from scipy.optimize import minimize

def cut_values(n, edges):
    """Cut size for every one of the 2^n bitstrings."""
    z = np.arange(2**n)
    bits = (z[:, None] >> np.arange(n)) & 1      # shape (2^n, n)
    cuts = np.zeros(2**n)
    for i, j in edges:
        cuts += bits[:, i] != bits[:, j]
    return cuts

def expectation(gamma, beta, n, cuts):
    """F(gamma, beta) for depth-1 QAOA."""
    psi = np.full(2**n, 2**(-n / 2), dtype=complex)   # |+>^n
    psi = psi * np.exp(-1j * gamma * cuts)            # cost layer (diagonal)
    psi = psi.reshape([2] * n)
    c, s = np.cos(beta), -1j * np.sin(beta)
    for k in range(n):                                # mixer: e^{-i beta X} on each qubit
        psi = c * psi + s * np.flip(psi, axis=k)
    probs = np.abs(psi.reshape(-1)) ** 2
    return float(probs @ cuts)

def best_angles(n, edges, grid=20):
    """Coarse grid search, then local refinement."""
    cuts = cut_values(n, edges)
    f = lambda x: -expectation(x[0], x[1], n, cuts)
    gammas = np.linspace(0, np.pi, grid, endpoint=False)
    betas = np.linspace(0, np.pi / 2, grid, endpoint=False)
    start = min(((g, b) for g in gammas for b in betas), key=f)
    res = minimize(f, start, method="L-BFGS-B",
                   bounds=[(0, np.pi), (0, np.pi / 2)])
    gamma, beta = res.x
    return float(gamma), float(beta), float(-res.fun), float(cuts.max())