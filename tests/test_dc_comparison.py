import unittest
from dc_testing.validation import hand

class Comparison(unittest.TestCase):
    def test_appendix(self):
        self.assertEqual(len(hand()),14)

    def test_real_networks(self):
        from dc_testing.validation import scenario, impedance, newton, pf, np, dc
        for n in (10,55):
            _, s = scenario(n)
            net = pf.DCNetwork.from_scenario(s,380.)
            z = impedance(net)
            for p in [np.zeros(n),s.net_power_kw[0],s.net_power_kw[24]]:
                f = pf.solve(net,p)
                np.testing.assert_allclose(f.v_node,newton(net,z,p),atol=1e-5,rtol=0)
                if not p.any():
                    self.assertEqual(f.loss_kw,0)
                    self.assertFalse(f.i_edge.any())

    def test_limits(self):
        from dc_testing.validation import flags, dc, np
        c = dc.load_cases()['4']
        for j, values in enumerate([(330,0,0,0),(380,51,0,0),(380,0,0,-6),
                                    (380,0,-11,0),(380,50,10,5)]):
            v,i,g,p = values
            a = np.array([p])
            checks = flags(np.array([v]),np.array([i]),g,a,a,c,50)
            self.assertEqual([bool(x) for x in checks],[j==k for k in range(4)])

    def test_production_safety(self):
        from dc_testing.validation import np, pf
        from p2p import safety
        limits = safety.Limits(342,418,50,10)
        for v,i,g,ok,expected in [(380,50,10,True,[]),(341,0,0,True,['undervoltage']),
            (419,0,0,True,['overvoltage']),(380,-51,0,True,['overcurrent']),
            (380,0,-11,True,['grid_overload']),(380,0,0,False,['no_convergence'])]:
            flow = pf.FlowResult(np.array([v]),np.array([i]),0,g,ok,1)
            self.assertEqual(safety.violations(flow,limits),expected)

    def test_presets(self):
        from dc_testing.validation import np, pf, dc, convert
        from tests.test_powerflow import _line
        from dataclasses import replace
        for c in dc.load_cases().values():
            for p in [-.05,.05]:
                q = convert(np.array([p]),c.efficiency)
                self.assertGreater(p-q[0],0)
                f = pf.solve(replace(_line([.0575]),v_slack=c.bus),q)
                g = dc.solve(c.bus,{'B':('GRID',.115,'branch')},['B'],{'B':q[0]})
                self.assertTrue(f.converged)
                self.assertAlmostEqual(f.v_node[1],g[0]['B'],places=5)
                self.assertAlmostEqual(f.i_edge[0],g[1]['B'],places=5)
                self.assertAlmostEqual(f.loss_kw*1000,g[2]['B'],places=5)
                self.assertAlmostEqual(f.grid_kw,g[3],places=5)

    def test_chain(self):
        from dc_testing.validation import np, pf, dc, impedance, newton
        from dataclasses import replace
        from tests.test_powerflow import _line
        net = replace(_line([.0575,.0575]),house_nodes=np.array([1,2]),v_slack=48.)
        # Predict exact node voltages using 2 A on first edge and 1 A on second.
        v = np.array([48.,47.77,47.655])
        p = -v[1:]/1000
        f = pf.solve(net,p)
        g = dc.solve(48.,{'A':('GRID',.115,'branch'),'B':('A',.115,'branch')},
                     ['A','B'],dict(zip('AB',p)))
        np.testing.assert_allclose(f.v_node,v,atol=1e-7)
        np.testing.assert_allclose(newton(net,impedance(net),p),v)
        np.testing.assert_allclose([g[0]['A'],g[0]['B']],v[1:])
        np.testing.assert_allclose(f.i_edge,[2,1])
        self.assertAlmostEqual(f.loss_kw*1000,.575)
