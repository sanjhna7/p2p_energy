"""Annual idle battery check and one-variable sensitivity cases."""
import sys
from .validation import *

def annual(n,out):
    cfg,s = scenario(n,True)
    p = s.net_power_kw
    cases = dc.load_cases()
    rows = []
    # Reference without conversion plus case 5 and one-factor changes from supplied extrema.
    for name,c in [('control',dc.Case(380.,260,400,np.inf,np.inf,1,np.inf,800)),
                   ('5',cases['5']),('low_voltage_1',cases['1']),
                   ('low_eta',cases['5']._replace(efficiency=.85)),
                   ('high_eta',cases['5']._replace(efficiency=.96)),
                   ('low_bus_only',cases['5']._replace(bus=48.,low=45.6,high=50.4))]:
        net = pf.DCNetwork.from_scenario(s,c.bus)
        limits = np.where(np.isin(s.edges.to_local,s.house_local_ids),c.branch_A,c.trunk_A)
        root = s.edges.from_local.to_numpy()==0
        q = convert(p,c.efficiency)
        values = []
        for a,b in zip(p,q):
            f = pf.solve(net,b)
            if not f.converged:
                values.append([False,True]+[np.nan]*8)
                continue
            v,i = f.v_node,f.i_edge
            checks = flags(v,i,f.grid_kw,a,b,c,limits)
            err = c.bus*i[root].sum()+1000*(b.sum()-f.loss_kw)
            sent = max(f.grid_kw,0)+np.maximum(a,0).sum()
            values.append([True,any(np.any(x) for x in checks),v.min(),v.max(),abs(i).max(),
                           (abs(i)/limits).max(),f.loss_kw,(a-b).sum(),sent,err])
        df = pd.DataFrame(values,index=s.timestamps,columns='ok violation min_V max_V peak_A max_util cable_kW converter_kW sent_kW balance_W'.split())
        df.to_csv(out/f'year_{n}_{name}.csv',float_format='%.10g')
        loss = df.cable_kW.sum()+df.converter_kW.sum()
        rows.append(dict(houses=n,case=name,bus=c.bus,eta=c.efficiency,low=c.low,high=c.high,
                         steps=len(df),failed=(~df.ok).sum(),violations=df.violation.sum(),
                         min_V=df.min_V.min(),max_V=df.max_V.max(),peak_A=df.peak_A.max(),
                         max_util=df.max_util.max() if np.isfinite(c.branch_A) else None,
                         overcurrent=(df.max_util>1).sum(),sent_kWh=df.sent_kW.sum()/2,
                         cable_kWh=df.cable_kW.sum()/2,converter_kWh=df.converter_kW.sum()/2,
                         loss_pct=100*loss/df.sent_kW.sum() if df.sent_kW.sum() else None,
                         max_balance_W=df.balance_W.abs().max()))
        pd.DataFrame(rows).to_csv(out/f'annual_{n}.csv',index=False)
        print(n,name,rows[-1]['failed'],flush=True)

if __name__ == '__main__':
    annual(int(sys.argv[1]),Path(sys.argv[2]))
