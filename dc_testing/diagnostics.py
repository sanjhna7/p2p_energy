import sys
from .validation import *

out = Path(sys.argv[1])
rows = []
for n in [10,55]:
    cfg,s = scenario(n,True)
    d = pd.read_csv(out/f'case1_check_{n}.csv',index_col=0)
    net = pf.DCNetwork.from_scenario(s,48.)
    for j in np.flatnonzero(d.ok!=d.tester_ok):
        q = convert(s.net_power_kw[j],.95)
        f = pf.solve(net,q)
        g = pf.solve(net,q,1e-10,1000)
        rows.append(dict(houses=n,time=s.timestamps[j],default_iterations=f.iterations,
                         matched_ok=g.converged,matched_iterations=g.iterations,min_V=min(g.v_node)))
pd.DataFrame(rows).to_csv(out/'iteration_diagnostics.csv',index=False)
print(pd.DataFrame(rows).groupby('houses').agg({'matched_ok':'sum','matched_iterations':['min','max']}))
raw = cfg.processed_dir.parents[1]/'raw/ieee_european_lv/European_LV_CSV/LineCodes.csv'
codes = pd.read_csv(raw,skiprows=1)
full = pd.read_csv(cfg.processed_dir/'edges_full.csv')
codes['loop_proxy_ohm_km'] = 2*codes.R1
codes['original_segments'] = codes.Name.map(full.line_code.value_counts()).fillna(0)
codes['reduced_single_code_edges'] = codes.Name.map(s.edges.line_codes.value_counts()).fillna(0)
codes.to_csv(out/'cable_inventory.csv',index=False)
print(codes[['Name','reduced_single_code_edges']])
