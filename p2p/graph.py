"""Step 1 of the GAT: turn the feeder into a graph.  (No neural network here.)

A GAT needs three things, and this file builds exactly those three:

    edge_index   WHO is connected to whom      (the cables)
    edge_attr    facts about each connection   (cable length, resistance)
    X            facts about each node         (what each house is doing now)

Class picture: edge_index is the seating plan (who sits next to whom),
and X is the note each student holds at this moment.

Everything is plain numpy, so it can be read line by line.
`to_pyg` at the bottom converts the result for PyTorch Geometric later.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from p2p.config import NetworkConfig
from p2p.scenario import Scenario

# One column of X per name, in this order.
FEATURE_NAMES = ["pv_kw", "load_kw", "net_kw", "is_house", "is_junction", "is_transformer"]
# One column of edge_attr per name, in this order.
EDGE_FEATURE_NAMES = ["length_m", "loop_ohm"]


@dataclass(frozen=True)
class GridGraph:
    """The fixed part of the graph. It does not change from step to step."""

    num_nodes: int
    edge_index: np.ndarray   # (2, 2E) int. Column k means "node edge_index[0,k] -> node edge_index[1,k]"
    edge_attr: np.ndarray    # (2E, 2) float, same column order as edge_index
    house_ids: np.ndarray    # (n_houses,) graph node id of each house, in agent order
    node_type: np.ndarray    # (N,) "substation_lv" | "house" | "junction"


def build_graph(sc: Scenario, net: NetworkConfig) -> GridGraph:
    """Scenario -> GridGraph. Reads only the feeder part of the scenario."""

    # 1. Who is connected to whom.
    #    sc.edge_index already lists every cable in BOTH directions,
    #    because a cable carries power (and information) both ways.
    edge_index = sc.edge_index

    # 2. Facts about each cable. We give each direction the same facts,
    #    in the same order as edge_index: first all a->b, then all b->a.
    #      length_m   how long the cable is
    #      loop_ohm   resistance of the whole loop = 2 x R1 (power goes out AND back)
    #    Cable current limits are NOT used here: they belong to the safety layer.
    one_way = np.stack(
        [
            sc.edges["length_m"].to_numpy(float),
            net.loop_resistance_factor.value * sc.edges["r1_ohm"].to_numpy(float),
        ],
        axis=1,
    )                                               # (E, 2)
    edge_attr = np.concatenate([one_way, one_way])  # (2E, 2)

    return GridGraph(
        num_nodes=len(sc.nodes),
        edge_index=edge_index,
        edge_attr=edge_attr,
        house_ids=sc.house_local_ids,
        node_type=sc.nodes["node_type"].to_numpy(),
    )


def node_features(sc: Scenario, g: GridGraph, t: int) -> np.ndarray:
    """The matrix X at time step t, shape (N, 6). One row per node.

    Only houses produce and consume, so junction and transformer rows have
    zero power. All power numbers are REAL Ausgrid data (kW).
    Battery, SoC and voltage come later, from the environment.
    """
    x = np.zeros((g.num_nodes, len(FEATURE_NAMES)))

    pv = sc.pv_kw[t]        # (n_houses,)
    load = sc.load_kw[t]    # (n_houses,)
    x[g.house_ids, 0] = pv
    x[g.house_ids, 1] = load
    x[g.house_ids, 2] = pv - load        # > 0 surplus, < 0 deficit (README convention)

    # "What kind of node am I?" as 0/1 flags.
    x[:, 3] = g.node_type == "house"
    x[:, 4] = g.node_type == "junction"
    x[:, 5] = g.node_type == "substation_lv"
    return x


def column_scale(values: np.ndarray) -> np.ndarray:
    """The number to divide each column by (largest absolute value, never 0)."""
    s = np.abs(values).max(axis=0)
    s[s == 0] = 1.0
    return s


def feature_scale(net: NetworkConfig) -> np.ndarray:
    """Number to divide each column of X by, so all columns lie between -1 and 1.

    Power columns: the house converter rating (12 kW). A house can never move
    more than this, so scaled power stays inside -1..1. The 0/1 flags stay as they are.
    """
    power = {"pv_kw", "load_kw", "net_kw"}
    return np.array([net.house_converter_kw.value if n in power else 1.0 for n in FEATURE_NAMES])


def neighbour_lists(g: GridGraph) -> list:
    """For each node, the list of nodes it is directly connected to."""
    nbrs = [[] for _ in range(g.num_nodes)]
    for a, b in g.edge_index.T:
        nbrs[a].append(int(b))
    return nbrs


def hop_distances(g: GridGraph) -> np.ndarray:
    """(N, N) matrix: how many cables lie between every pair of nodes.

    Done by walking outwards one step at a time (breadth-first search).
    """
    nbrs = neighbour_lists(g)
    dist = np.full((g.num_nodes, g.num_nodes), -1, dtype=int)
    for start in range(g.num_nodes):
        dist[start, start] = 0
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in nbrs[u]:
                if dist[start, v] < 0:
                    dist[start, v] = dist[start, u] + 1
                    queue.append(v)
    return dist


def houses_in_reach(g: GridGraph, num_layers: int) -> np.ndarray:
    """For each house: how many OTHER houses can it hear with `num_layers` GAT layers?

    One GAT layer lets information travel one cable. So K layers reach
    every node at most K cables away.
    """
    d = hop_distances(g)[np.ix_(g.house_ids, g.house_ids)]   # house-to-house only
    return ((d > 0) & (d <= num_layers)).sum(axis=1)


def to_pyg(g: GridGraph, x: np.ndarray):
    """Pack the graph for PyTorch Geometric (needs torch and torch_geometric)."""
    import torch
    from torch_geometric.data import Data

    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=torch.tensor(g.edge_index, dtype=torch.long),
        edge_attr=torch.tensor(g.edge_attr, dtype=torch.float32),
    )
