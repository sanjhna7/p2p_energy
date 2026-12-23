"""Replay all annual case 1 snapshots with the standalone implementation."""
import sys
from .validation import *

def replay(out,n):
    cfg,s = scenario(n,True)
    c = dc.load_cases()['1']
    ids = ['GRID'] + s.nodes.node_id.astype(str).tolist()[1:]
    edges = {ids[e.to_local]:(ids[e.from_local],2*e.r1_ohm,'branch') for e in s.edges.itertuples()}
    order = dc.order_edges(edges)
    houses = [ids[j] for j in s.house_local_ids]
    results = []
    for row in convert(s.net_power_kw,c.efficiency):
        result = dc.solve(c.bus,edges,order,dict(zip(houses,row.tolist())))
        results.append(result is not None)
    d = pd.read_csv(out/f'year_{n}_low_voltage_1.csv',index_col=0)
    assert pd.DatetimeIndex(d.index).equals(s.timestamps)
    d['tester_ok'] = results
    d[['ok','tester_ok']].to_csv(out/f'case1_check_{n}.csv')
    print(pd.crosstab(d.ok,d.tester_ok))

if __name__=='__main__':
    for n in [10,55]:
        replay(Path(sys.argv[1]),n)
