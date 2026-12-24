"""Step 2 of the GAT: the neural part.   (Graph building is in p2p/graph.py.)

WHAT THIS FILE DOES
    input   X          (110, 6)   what every node knows about itself
            edge_index (2, 218)   who is connected to whom
            edge_attr  (218, 2)   cable length and resistance
    output  H          (110, 16)  a new 16-number summary of every node,
                                  mixed from its neighbours with attention

HOW THE MARL AGENTS USE IT  (this is the agreed interface)
    Agent i takes its own row:  H[house_ids[i]]  and joins it with its own readings.
    Nothing else from this file is needed by the agents.

The file has two versions of the same idea:
    HandWrittenGATLayer   every step visible, for teaching
    GATEncoder            PyTorch Geometric's GATConv, for the project

Class picture: each student asks the friends sitting next to them for notes,
decides how much to trust each friend (attention), then writes a new summary.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv

from p2p.graph import GridGraph, node_features


# ---------------------------------------------------------------------------
# 1. Make the numbers friendly for a neural network
# ---------------------------------------------------------------------------
# Solar is about 1 (kW) but cable length is about 100 (m). A network learns badly
# when columns have very different sizes, so we divide each column by its largest
# absolute value. Every column then lies between -1 and 1.

def column_scale(values: np.ndarray) -> np.ndarray:
    """The number to divide each column by (largest absolute value, never 0)."""
    s = np.abs(values).max(axis=0)
    s[s == 0] = 1.0
    return s


def feature_scale(sc, g: GridGraph, every: int = 48) -> np.ndarray:
    """Scale for X, taken from many time steps (every 48th step = one per day).

    One fixed scale for ALL time steps, so the same kW always gives the same number.
    """
    steps = range(0, sc.pv_kw.shape[0], every)
    return column_scale(np.concatenate([node_features(sc, g, t) for t in steps]))


def to_tensors(g: GridGraph, x: np.ndarray, x_scale: np.ndarray, e_scale: np.ndarray):
    """numpy -> scaled torch tensors, ready for the encoder."""
    return (
        torch.tensor(x / x_scale, dtype=torch.float32),
        torch.tensor(g.edge_index, dtype=torch.long),
        torch.tensor(g.edge_attr / e_scale, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# 2. The attention layer written by hand
# ---------------------------------------------------------------------------

def adjacency_matrix(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """(N, N) True/False table. adj[i, j] = True means "i listens to j".

    Every node also listens to itself (the diagonal).
    """
    adj = torch.zeros(num_nodes, num_nodes, dtype=torch.bool)
    adj[edge_index[1], edge_index[0]] = True      # message goes from edge_index[0] to edge_index[1]
    adj |= torch.eye(num_nodes, dtype=torch.bool)
    return adj


class HandWrittenGATLayer(nn.Module):
    """One attention layer, one head, every step on its own line."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)      # step 1 weights (learned)
        self.a_dst = nn.Parameter(torch.randn(out_dim) * 0.1)  # step 2 weights (learned)
        self.a_src = nn.Parameter(torch.randn(out_dim) * 0.1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        # Step 1. Everyone rewrites their note in a common format.
        wh = self.W(x)                                        # (N, out_dim)

        # Step 2. Score: "how useful is friend j's note for me, i?"
        #         The paper uses a . [Wh_i, Wh_j]; splitting a in two gives the same number.
        score_i = wh @ self.a_dst                             # (N,)  part that depends on me
        score_j = wh @ self.a_src                             # (N,)  part that depends on the friend
        e = F.leaky_relu(score_i[:, None] + score_j[None, :], negative_slope=0.2)   # (N, N)

        # Step 3. Only neighbours count: hide everyone else, then softmax.
        #         Softmax turns each row of scores into shares that add up to 1.
        e = e.masked_fill(~adj, float("-inf"))
        alpha = torch.softmax(e, dim=1)                       # (N, N) attention

        # Step 4. New note = notes of neighbours, weighted by attention.
        return alpha @ wh, alpha


# ---------------------------------------------------------------------------
# 3. The encoder we use in the project
# ---------------------------------------------------------------------------

class GATEncoder(nn.Module):
    """Several GAT layers in a row. Layer k lets news travel one more cable.

    Starting values (to be tuned by experiments, not final):
        hidden_dim=16, heads=4  -> 4 heads x 4 numbers = 16 numbers per node
        num_layers=3            -> from the reach table: 2 layers leave 15 of 55 houses
                                   hearing nobody, 4 layers reach everybody
    edge_dim=2 lets attention see the cable length and resistance.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 16, heads: int = 4,
                 num_layers: int = 3, edge_dim: int = 2):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must split evenly over the heads"
        per_head = hidden_dim // heads
        layers, d = [], in_dim
        for _ in range(num_layers):
            layers.append(GATConv(d, per_head, heads=heads, edge_dim=edge_dim))
            d = per_head * heads            # the heads are joined side by side
        self.layers = nn.ModuleList(layers)

    def forward(self, x, edge_index, edge_attr):
        for layer in self.layers:
            x = F.elu(layer(x, edge_index, edge_attr))
        return x                            # (N, hidden_dim)
