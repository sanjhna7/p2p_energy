from pathlib import Path
from dataclasses import replace
import math
import numpy as np
import pandas as pd
from p2p import powerflow as pf
from . import dc_test as dc

HERE = Path(__file__).parent

def hand():
    rows = []
    for name in ('input.csv','input_48V.csv'):
        _, edges, powers, refs = next(dc.csv_data(HERE/name))
        bus = 380.0 if name == 'input.csv' else 48.0
        r = edges['B'][1]
        assert r == .115 and powers == {'B':-3}
        net = pf.DCNetwork(np.array([-1,0]), np.array([-1,0]), np.array([r]),
                           np.arange(2), np.array([1]), bus)
        for w in [3000,0,1.01*bus**2/(4*r)]:
            f = pf.solve(net, [-w/1000])
            g = dc.solve(bus, edges, ['B'], {'B':-w/1000})
            if w > bus**2/(4*r):
                assert not f.converged and np.isnan(f.v_node).all() and g is None
                rows.append(dict(bus=bus, draw_W=w, quantity='collapse', expected=True, repository=True, tester=True))
                continue
            v = (bus+math.sqrt(bus**2-4*r*w))/2
            for k, x, a, b in zip('VAW',[v,w/v,r*(w/v)**2],
                                  [f.v_node[1],f.i_edge[0],1000*f.loss_kw],g[:3]):
                y = b['B']
                assert format(abs(a),'.4g') == format(x,'.4g') == format(abs(y),'.4g'), (bus,k,a,x,y)
                ref = refs['B',k] if w else x
                assert max(abs(a-ref),abs(y-ref)) <= max(1e-6,.001*ref)
                rows.append(dict(bus=bus,draw_W=w,quantity=k,expected=x,guide=ref,
                                 repository=a,tester=y,repo_error=a-x,tester_error=y-x))
    return pd.DataFrame(rows)

from p2p.config import load_config
from p2p.scenario import load_scenario

def scenario(n, annual=False):
    c = load_config()
    s = c.scenario
    if annual:
        s = replace(s, start=replace(s.start,value='2010-07-01'),days=replace(s.days,value=365))
    cfg = replace(c,scenario=replace(s,n_houses=replace(s.n_houses,value=n)))
    sc = load_scenario(cfg)
    assert sc.net_power_kw.shape == (s.days.value*48,n) and sc.dt_hours == .5
    return cfg, sc

def impedance(net):
    # Independent nodal formulation: invert reduced conductance via a linear solve.
    a = np.eye(len(net.parent))[1:]
    a[np.arange(len(a)),net.parent[1:]] = -1
    b = a[:,1:]
    G = (b.T/net.r_loop_ohm[net.parent_edge[1:]]) @ b
    return np.linalg.solve(G,np.eye(len(b))[:,net.house_nodes-1])

def newton(net,z,p):
    h = net.house_nodes-1
    v = np.full(len(h),float(net.v_slack))
    for _ in range(40):
        u = net.v_slack + z @ (1000*p/v)
        if np.max(abs(v-u[h])) < 1e-9 and u.min()>0:
            return np.r_[net.v_slack,u]
        v -= np.linalg.solve(np.eye(len(h))+z[h]*(1000*p/v**2),v-u[h])
    raise ArithmeticError('Newton failed')

def convert(p,eta):
    return np.where(p>=0,p*eta,p/eta)

def flags(v,i,grid,p,q,c,limits):
    return ((v<c.low)|(v>c.high), abs(i)>limits+1e-9,
            np.maximum(abs(p),abs(q))>c.house_kW+1e-9, abs(grid)>c.grid_kW+1e-9)
