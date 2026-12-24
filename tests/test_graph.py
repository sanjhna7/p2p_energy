import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from p2p.config import Param, load_config
from p2p.graph import (FEATURE_NAMES, build_graph, column_scale, feature_scale,
                       hop_distances, houses_in_reach, neighbour_lists, node_features)
from p2p.scenario import Scenario, load_scenario


NET = load_config().network


def toy_scenario(line_codes=None):
    """T(0) - J1(1) - J2(2) - J3(3);  houses on J1, J2 and two on J3."""
    types = ["substation_lv", "junction", "junction", "junction", "house", "house", "house", "house"]
    nodes = pd.DataFrame({"local_id": range(8), "node_id": range(8), "node_type": types})
    cables = [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5), (3, 6), (3, 7)]
    edges = pd.DataFrame({
        "from_local": [a for a, _ in cables], "to_local": [b for _, b in cables],
        "length_m": np.arange(1, 8) * 10.0, "r1_ohm": np.arange(1, 8) * 0.1,
        # cable 1 (0-1) is made of two pieces: the weaker one, 2c_16 = 91 A, decides
        "line_codes": line_codes or ["4c_.1;2c_16"] + ["4c_.06"] * 6,
    })
    houses = pd.DataFrame({"node_id": [4, 5, 6, 7]})
    pv = np.array([[2.0, 0.0, 1.0, 0.0]])
    load = np.array([[0.5, 1.0, 0.5, 3.0]])
    return Scenario(timestamps=pd.date_range("2011-01-01", periods=1, freq="30min"), dt_hours=0.5,
                    houses=houses, load_kw=load, pv_kw=pv, nodes=nodes, edges=edges)


class ToyGraphTest(unittest.TestCase):
    def setUp(self):
        self.sc = toy_scenario()
        self.g = build_graph(self.sc, NET)

    def test_shapes_and_both_directions(self):
        self.assertEqual(self.g.edge_index.shape, (2, 14))
        self.assertEqual(self.g.edge_attr.shape, (14, 2))
        pairs = set(map(tuple, self.g.edge_index.T))
        for a, b in list(pairs):
            self.assertIn((b, a), pairs)

    def test_edge_attr_follows_edge_index(self):
        # cable (1,4) is the 4th cable: length 40 m, both directions
        k = [i for i, (a, b) in enumerate(self.g.edge_index.T) if (a, b) == (4, 1)][0]
        self.assertEqual(self.g.edge_attr[k, 0], 40.0)

    def test_loop_resistance_is_twice_r1(self):
        k = [i for i, (a, b) in enumerate(self.g.edge_index.T) if (a, b) == (1, 4)][0]
        self.assertAlmostEqual(self.g.edge_attr[k, 1], 2 * 0.4)    # r1 of the 4th cable is 0.4

    def test_feature_scale_uses_house_converter_rating(self):
        scale = dict(zip(FEATURE_NAMES, feature_scale(NET)))
        self.assertEqual(scale["pv_kw"], 12.0)
        self.assertEqual(scale["net_kw"], 12.0)
        self.assertEqual(scale["is_house"], 1.0)

    def test_column_scale(self):
        a = np.array([[1.0, 0.0], [-4.0, 0.0]])
        np.testing.assert_allclose(column_scale(a), [4.0, 1.0])   # zero column left alone

    def test_node_features(self):
        x = node_features(self.sc, self.g, t=0)
        self.assertEqual(x.shape, (8, 6))
        np.testing.assert_allclose(x[4:, 2], [1.5, -1.0, 0.5, -3.0])   # net = pv - load
        np.testing.assert_allclose(x[:4, :3], 0.0)                     # no power at non-houses
        np.testing.assert_allclose(x[:, 3:].sum(axis=1), 1.0)          # exactly one type flag

    def test_neighbours(self):
        self.assertEqual(sorted(neighbour_lists(self.g)[3]), [2, 6, 7])

    def test_hops_and_reach(self):
        d = hop_distances(self.g)
        self.assertEqual(d[4, 5], 3)    # house on J1 to house on J2: 3 cables
        self.assertEqual(d[6, 7], 2)    # two houses on the same junction: 2 cables
        np.testing.assert_array_equal(houses_in_reach(self.g, 2), [0, 0, 1, 1])
        np.testing.assert_array_equal(houses_in_reach(self.g, 3), [1, 3, 2, 2])


CFG = load_config()
HAVE_DATA = (CFG.processed_dir / "houses_timeseries.csv.gz").exists()


def real_scenario(n_houses):
    cfg = replace(CFG, scenario=replace(CFG.scenario, n_houses=Param(n_houses, "SCENARIO"), days=Param(1, "SCENARIO")))
    return load_scenario(cfg)


@unittest.skipUnless(HAVE_DATA, "run `python -m data_pipeline.build` first")
class RealFeederTest(unittest.TestCase):
    def test_default_scenario_graph(self):
        """The 10-house case the team note was written for."""
        sc = load_scenario(replace(CFG, scenario=replace(CFG.scenario, days=Param(1, "SCENARIO"))))
        g = build_graph(sc, CFG.network)
        self.assertEqual(len(g.house_ids), 10)
        self.assertEqual(g.edge_attr.shape, (g.edge_index.shape[1], 2))
        self.assertTrue((g.edge_attr > 0).all())                # lengths and resistances
        self.assertTrue((hop_distances(g) >= 0).all())          # one connected network
        self.assertEqual(node_features(sc, g, 0).shape, (g.num_nodes, 6))

    def test_whole_feeder_graph(self):
        sc = real_scenario(55)
        g = build_graph(sc, CFG.network)
        self.assertEqual(g.num_nodes, 110)
        self.assertEqual(g.edge_index.shape, (2, 218))
        self.assertEqual(len(g.house_ids), 55)
        self.assertTrue((hop_distances(g) >= 0).all())
        self.assertEqual(node_features(sc, g, 0).shape, (110, 6))


if __name__ == "__main__":
    unittest.main()
