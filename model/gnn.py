import math
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool


def graph_to_data(n, edges, gamma=None, beta=None):
    """Turn an edge list into a PyTorch Geometric graph."""
    deg = torch.zeros(n)
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    # node features: degree, degree relative to the max possible, graph size
    x = torch.stack([deg / 10, deg / (n - 1), torch.full((n,), n / 10)], dim=1)
    if edges:
        e = torch.tensor(edges, dtype=torch.long).t()
        edge_index = torch.cat([e, e.flip(0)], dim=1)   # both directions
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)
    if gamma is not None:
        data.y = torch.tensor([[gamma, beta]], dtype=torch.float)
    return data


def canonical(gamma, beta):
    """Map mirrored optima (beta > pi/4) onto the standard branch."""
    if beta > math.pi / 4:
        return math.pi - gamma, math.pi / 2 - beta
    return gamma, beta


class AngleGNN(nn.Module):
    def __init__(self, hidden=64, layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        dim = 3
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINConv(mlp))
            dim = hidden
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs:
            x = torch.relu(conv(x, edge_index))
        g = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.head(g)