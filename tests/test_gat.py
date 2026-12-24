import unittest

import numpy as np

try:
    import torch
    import torch_geometric  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    from p2p.gat import GATEncoder, HandWrittenGATLayer, adjacency_matrix, column_scale

# A tiny network:  0 - 1 - 2   and   1 - 3
EDGES = torch.tensor([[0, 1, 1, 2, 1, 3], [1, 0, 2, 1, 3, 1]]) if HAVE_TORCH else None


@unittest.skipUnless(HAVE_TORCH, "install torch and torch_geometric first")
class GatTest(unittest.TestCase):
    def test_adjacency(self):
        adj = adjacency_matrix(EDGES, 4)
        self.assertTrue(torch.equal(adj, adj.T))             # cables work both ways
        self.assertTrue(adj.diagonal().all())                # everyone listens to themselves
        self.assertFalse(adj[0, 2])                          # 0 and 2 are not neighbours

    def test_attention_rows_add_to_one_and_ignore_strangers(self):
        torch.manual_seed(0)
        adj = adjacency_matrix(EDGES, 4)
        out, alpha = HandWrittenGATLayer(5, 3)(torch.randn(4, 5), adj)
        self.assertEqual(out.shape, (4, 3))
        torch.testing.assert_close(alpha.sum(dim=1), torch.ones(4))
        self.assertTrue((alpha[~adj] == 0).all())            # strangers get zero attention

    def test_encoder_shape_and_layers(self):
        enc = GATEncoder(in_dim=6, hidden_dim=16, heads=4, num_layers=3, edge_dim=2)
        h = enc(torch.randn(4, 6), EDGES, torch.randn(6, 2))
        self.assertEqual(h.shape, (4, 16))
        self.assertEqual(len(enc.layers), 3)

    def test_column_scale(self):
        a = np.array([[1.0, 0.0], [-4.0, 0.0]])
        np.testing.assert_allclose(column_scale(a), [4.0, 1.0])   # zero column left alone


if __name__ == "__main__":
    unittest.main()
