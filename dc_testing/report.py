"""Audit and summarize an existing comparison directory."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

out=Path(sys.argv[1])
d=pd.read_csv(out/'solver_comparison.csv')
keys=['houses','case','mode']
assert len(d)==17472 and not d.duplicated(keys+['timestamp']).any()
assert d.groupby(keys).size().eq(672).all()
fields=['voltage','current','converter','grid']
d['breach']=d[fields].eq(True).any(axis=1)
d['failed']=d.status.eq('both_failed')
d['disagree']=d.status.eq('disagree')
d['matches']=d.status.eq('match')
d['review']=d.status.eq('review')
d['valid']=d.repo_ok & d.tester_ok
assert d.loc[d.valid,'limits_agree'].eq(True).all()
for col in fields:
    d[col]=d[col].eq(True).astype(int)
    v=pd.read_csv(out/f'{col}_violations.csv')
    assert len(v.drop_duplicates(keys+['timestamp']))==d[col].sum()
d['converter_valid_W']=d.converter_W.where(d.valid)
s=d.groupby(keys).agg(steps=('timestamp','size'),**{x:(x,'sum') for x in ['matches','review','failed','disagree','breach',*fields,'blocked']},
    max_error_V=('max_V_error','max'),max_error_A=('max_A_error','max'),newton_error_V=('newton_V_error','max'),
    cable_kWh=('cable_W',lambda x:x.sum()/2000),converter_kWh=('converter_valid_W',lambda x:x.sum()/2000))
s.to_csv(out/'parameter_summary.csv')
print(s[['matches','breach',*fields]].to_string())
cli=pd.read_csv(next(out.glob('dc_results_*/summary.csv')),dtype={'case':str})
j=d[(d.houses==10)&(d['mode']=='converted')].merge(cli,left_on=['case','timestamp'],right_on=['case','step'],validate='1:1')
assert len(j)==3360 and (j.tester_ok==j.status_y.ne('DID NOT CONVERGE')).all()
ok=j[j.valid]
assert ok.status_y.eq('LIMIT EXCEEDED').equals(ok.breach)
for x,y in [('tester_W','cable_W_y'),('tester_grid_kW','grid_import_kw'),('converter_W','house_converter_W')]:
    np.testing.assert_allclose(ok[x],ok[y],atol=1e-7)
annual=pd.concat([pd.read_csv(out/f'annual_{n}.csv') for n in (10,55)])
assert len(annual)==12 and annual.steps.eq(17520).all()
annual['coverage_pct']=(1-annual.failed/annual.steps)*100
annual['converged_violations']=annual.violations-annual.failed
annual.to_csv(out/'annual_summary.csv',index=False)
print(annual[['houses','case','failed','violations','loss_pct','max_balance_W']])
for typ in ['node','cable']:
    total=0
    for z in pd.read_csv(out/f'{typ}_comparison.csv',chunksize=50000):
        total+=len(z)
        if typ=='node':
            assert z.diff_V.abs().max()<.0001
        else:
            assert (z.repo_A-z.tester_A).abs().max()<.001 and (z.repo_W-z.tester_W).abs().max()<.01
    count=len(pd.read_csv(out/('I5_nodes.csv' if typ=='node' else 'I5_edges.csv')))
    assert total==count*d[d.houses==10].valid.sum()+(110 if typ=='node' else 109)*d[d.houses==55].valid.sum()
    print(typ,total)
