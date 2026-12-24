"""Run the neural part once and look inside.    python -m p2p.gat_demo

The network is NOT trained, so its weights are random. This shows the
shapes and the attention mechanism working, not good decisions.
"""

from dataclasses import replace

import numpy as np
import torch

from p2p.config import Param, load_config
from p2p.gat import (GATEncoder, HandWrittenGATLayer, adjacency_matrix, column_scale,
                     feature_scale, to_tensors)
from p2p.graph import build_graph, neighbour_lists, node_features
from p2p.scenario import load_scenario


def main():
    torch.manual_seed(0)
    cfg = load_config()
    cfg = replace(cfg, scenario=replace(cfg.scenario, n_houses=Param(55, "SCENARIO")))
    sc = load_scenario(cfg)
    g = build_graph(sc)

    # Input: the sunniest time step, scaled.
    t = sc.pv_kw.argmax() // sc.pv_kw.shape[1]
    x, edge_index, edge_attr = to_tensors(
        g, node_features(sc, g, t), feature_scale(sc, g), column_scale(g.edge_attr))
    print(f"INPUT   X {tuple(x.shape)}   edge_index {tuple(edge_index.shape)}   edge_attr {tuple(edge_attr.shape)}")
    print(f"        all values between {x.min():.2f} and {x.max():.2f} after scaling")

    # --- The layer written by hand -------------------------------------
    layer = HandWrittenGATLayer(in_dim=x.shape[1], out_dim=8)
    adj = adjacency_matrix(edge_index, g.num_nodes)
    out, alpha = layer(x, adj)
    node = neighbour_lists(g)[g.house_ids[0]][0]            # the junction next to the first house
    listens_to = torch.nonzero(adj[node]).flatten().tolist()
    print(f"\nHAND-WRITTEN LAYER   output {tuple(out.shape)}")
    print(f"Node {node} ({g.node_type[node]}) listens to nodes {listens_to} (itself included)")
    for j in listens_to:
        print(f"   attention to node {j:3d} ({g.node_type[j]:13s}) = {alpha[node, j]:.2f}")
    print(f"   the shares add up to {alpha[node].sum():.2f}")
    print("   (random weights, so the shares are not meaningful yet; training changes them)")

    # --- The encoder used in the project --------------------------------
    enc = GATEncoder(in_dim=x.shape[1], hidden_dim=16, heads=4, num_layers=3)
    h = enc(x, edge_index, edge_attr)
    print(f"\nENCODER (3 layers, 4 heads)   output H {tuple(h.shape)}  = 16 numbers for each of the 110 nodes")
    agent_rows = h[torch.tensor(g.house_ids)]
    print(f"Rows used by the 55 house agents: {tuple(agent_rows.shape)}")
    print(f"First house's summary: {agent_rows[0].detach().numpy().round(2)}")
    print(f"Learnable numbers in the encoder: {sum(p.numel() for p in enc.parameters())}")

    # --- Attention inside the real GATConv, layer 1 ----------------------
    _, (ei, att) = enc.layers[0](x, edge_index, edge_attr, return_attention_weights=True)
    rows = (ei[1] == node).nonzero().flatten()
    print(f"\nLAYER-1 ATTENTION of node {node} (average of the 4 heads)")
    for k in rows.tolist():
        print(f"   from node {int(ei[0, k]):3d} = {att[k].mean():.2f}")


if __name__ == "__main__":
    main()
