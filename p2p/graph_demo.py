"""Look at the graph we built.   Run:  python -m p2p.graph_demo

    python -m p2p.graph_demo                 # the default scenario (10 houses)
    python -m p2p.graph_demo --houses 55     # the whole feeder
    python -m p2p.graph_demo --plot          # also save graph.png
"""

import argparse
from dataclasses import replace

from p2p.config import Param, load_config
from p2p.graph import (EDGE_FEATURE_NAMES, FEATURE_NAMES, build_graph, houses_in_reach,
                       neighbour_lists, node_features, to_pyg)
from p2p.scenario import load_scenario


def plot(sc, g, path="graph.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = sc.nodes["x"].to_numpy(), sc.nodes["y"].to_numpy()

    # Draw cables
    for a, b in g.edge_index.T[: g.edge_index.shape[1] // 2]:
        plt.plot(
            [x[a], x[b]],
            [y[a], y[b]],
            color="lightgrey",
            zorder=1
        )

    # Draw nodes using different colours
    colour = {
        "house": "tab:blue",
        "junction": "grey",
        "substation_lv": "black"
    }

    for kind, c in colour.items():
        m = g.node_type == kind
        plt.scatter(
            x[m], y[m],
            c=c,
            label=kind,
            zorder=2
        )

    # Display node ID numbers
    for i in range(len(sc.nodes)):
        plt.text(
            x[i], y[i],
            str(i),
            fontsize=6,
            color="red",
            zorder=3
        )

    plt.legend()
    plt.axis("off")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--houses", type=int, help="number of houses (default: from config)")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    if args.houses:
        cfg = replace(cfg, scenario=replace(cfg.scenario, n_houses=Param(args.houses, "SCENARIO")))
    sc = load_scenario(cfg)
    g = build_graph(sc)

    print(f"Nodes: {g.num_nodes}   Cables: {g.edge_index.shape[1] // 2}   Houses: {len(g.house_ids)}")
    print(f"edge_index shape {g.edge_index.shape}  (every cable listed in both directions)")
    print(f"edge_attr  shape {g.edge_attr.shape}  columns: {EDGE_FEATURE_NAMES}")

    x = node_features(sc, g, t=sc.pv_kw.argmax() // sc.pv_kw.shape[1])  # the sunniest step
    print(f"\nX shape {x.shape}  columns: {FEATURE_NAMES}")

    h = g.house_ids[0]
    print(f"\nFirst house is node {h}; it is directly connected to nodes {neighbour_lists(g)[h]}")
    print(f"Its row of X: {x[h].round(2)}")

    h = g.house_ids[0]
    neighbours = neighbour_lists(g)[h]

    for n in neighbours:
        print(f"Neighbour node: {n}")
        print(f"Node type: {g.node_type[n]}")
        print(f"Node features: {x[n].round(2)}")

    print("\nHow many OTHER houses can one house hear after K GAT layers? (average)")
    for k in (1, 2, 3, 4, 5):
        reach = houses_in_reach(g, k)
        print(f"  K={k}:  average {reach.mean():.1f}   houses that hear nobody: {(reach == 0).sum()}")

    try:
        print("\nPyTorch Geometric object:", to_pyg(g, x))
    except ImportError:
        print("\n(torch_geometric not installed yet; that is fine for this step)")

    if args.plot:
        plot(sc, g)


if __name__ == "__main__":
    main()
