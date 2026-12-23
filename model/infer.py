import numpy as np

# The same GNN as model/gnn.py, rewritten in plain numpy for the server.
W = np.load("model/weights.npz")
BASE_GAMMA, BASE_BETA = float(W["base_gamma"]), float(W["base_beta"])


def linear(x, name):
    return x @ W[name + ".weight"].T + W[name + ".bias"]


def predict_angles(n, edges):
    A = np.zeros((n, n))                       # adjacency matrix
    for i, j in edges:
        A[i, j] += 1
        A[j, i] += 1
    deg = A.sum(axis=1)
    x = np.stack([deg / 10, deg / (n - 1), np.full(n, n / 10)], axis=1)
    for k in range(3):                         # 3 GIN layers: MLP(x + sum of neighbours)
        h = x + A @ x
        h = np.maximum(linear(h, f"convs.{k}.nn.0"), 0)
        x = np.maximum(linear(h, f"convs.{k}.nn.2"), 0)
    g = np.concatenate([x.mean(axis=0), x.max(axis=0)])   # mean + max pooling
    g = np.maximum(linear(g, "head.0"), 0)
    gamma, beta = linear(g, "head.2")
    return float(gamma), float(beta)