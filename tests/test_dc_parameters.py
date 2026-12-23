import unittest

import numpy as np

from dc_testing.parameters.audit import limit, solve


class ParameterTests(unittest.TestCase):
    def test_mixed_rating(self):
        self.assertEqual(limit("2c_16;4c_.06"), 91)
        self.assertEqual(limit("4c_.06;2c_16"), 91)
        with self.assertRaises(KeyError):
            limit("2c_16;unknown")

    def test_shared_path_with_bidirectional_flows(self):
        # Two houses on one common trunk and two individual service lines.
        paths = np.array([[1, 1, 0], [1, 0, 1]])
        resistance = np.array([0.1, 0.2, 0.3])
        currents = np.array([[2.0, 3.0, -1.0], [-2.0, -3.0, 1.0]])
        voltages = 380 - (currents * resistance) @ paths.T
        power = -voltages * currents[:, 1:] / 1000
        v, i, grid, loss = solve(power, paths, resistance, 380)
        np.testing.assert_allclose(v, voltages, atol=1e-8, rtol=0)
        np.testing.assert_allclose(i, currents, atol=1e-8, rtol=0)
        np.testing.assert_allclose(grid, [0.76, -0.76])
        np.testing.assert_allclose(loss, [0.0025, 0.0025])
