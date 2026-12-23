"""Matched feeder comparisons. Run as a module with a fresh output directory."""
import sys, hashlib, subprocess, json, csv
from contextlib import ExitStack
from p2p import baselines, safety
from .validation import *

def writer(stack,out,name,header):
    w = csv.writer(stack.enter_context((out/(name+'.csv')).open('x',newline='')))
    w.writerow(('houses case mode timestamp '+header).split())
    return w.writerow

def compare(out):
    hand().to_csv(out/'hand_calculations.csv',index=False)
    rows = []
    cases = dc.load_cases()
    control = dc.Case(380.,260,400,np.inf,np.inf,1,np.inf,800)
    with ExitStack() as stack:
        node = writer(stack,out,'node_comparison','node repo_V tester_V diff_V')
        line = writer(stack,out,'cable_comparison','edge parent child repo_A tester_A repo_W tester_W limit_A')
        violations = {k:writer(stack,out,k+'_violations','id repo tester limit') for k in ['voltage','current','converter','grid']}
        for n in [10,55]:
            cfg,s = scenario(n)
            ids = s.nodes.node_id.astype(str).tolist()
            ids[0] = dc.ROOT
            houses = [ids[j] for j in s.house_local_ids]
            cables = list(s.edges.itertuples())
            edges = {ids[e.to_local]:(ids[e.from_local],2*e.r1_ohm,'branch' if ids[e.to_local] in houses else 'trunk') for e in cables}
            order = dc.order_edges(edges)
            child = list(edges)
            assert len(child)==len(ids)-1 and len(set(houses))==n
            root = s.edges.from_local.to_numpy()==0
            p0 = s.net_power_kw
            if n==10:
                s.edges.assign(loop_ohm=2*s.edges.r1_ohm).to_csv(out/'I5_edges.csv',index=False)
                s.nodes.to_csv(out/'I5_nodes.csv',index=False)
                t = s.timestamps.hour
                sums = p0.sum(axis=1)
                pick = [np.argmax(np.where((t>=11)&(t<14),sums,-np.inf)),
                        np.argmin(np.where((t>=18)&(t<22),sums,np.inf))]
                assert sums[pick[0]]>0>sums[pick[1]]
                pd.DataFrame(p0[pick],index=s.timestamps[pick],columns=houses).to_csv(out/'I5_node_injections_kW.csv')
            runs = [(k,m,c,p0,None) for k,c in cases.items() for m in ['bus','converted']]
            for policy in baselines.POLICIES:
                log = baselines.run(policy,s,cfg)
                runs.append(('control',policy,control,log['residual_kw'],log))
            for k,m,c,series,log in runs:
                net = pf.DCNetwork.from_scenario(s,c.bus)
                z = impedance(net)
                limits = np.array([c.branch_A if edges[x][2]=='branch' else c.trunk_A for x in child])
                for j,(stamp,p) in enumerate(zip(s.timestamps,series)):
                    key = [n,k,m,stamp]
                    q = convert(p,c.efficiency) if m=='converted' else p
                    f = pf.solve(net,q)
                    g = dc.solve(c.bus,edges,order,dict(zip(houses,q.tolist())))
                    r = dict(houses=n,case=k,mode=m,timestamp=stamp,repo_ok=f.converged,tester_ok=g is not None,
                             iterations=f.iterations,converter_W=1000*(p-q).sum(),status='both_failed',
                             blocked=bool(log['blocked'][j]) if log else False)
                    rows.append(r)
                    if log:
                        assert f.converged==log['converged'][j]
                        if f.converged:
                            assert abs(f.grid_kw-log['grid_kw'][j])<1e-9
                    if not f.converged or g is None:
                        if f.converged != (g is not None):
                            r.update(status='disagree',tight_repo_ok=pf.solve(net,q,1e-10,1000).converged)
                        continue
                    v,i = f.v_node,f.i_edge
                    u = np.array([g[0][x] for x in ids])
                    a = np.array([g[1][x] for x in child])
                    b = np.array([g[2][x] for x in child])
                    w = i*i*net.r_loop_ohm
                    dv,di = abs(v-u),abs(i-a)
                    err = c.bus*i[root].sum()+1000*q.sum()-w.sum()
                    new = abs(newton(net,z,q)-v).max()
                    checks = flags(v,i,f.grid_kw,p,q,c,limits)
                    other = flags(u,a,g[3],p,q,c,limits)
                    for kind,x,y,labels,values,refs,lim in zip(violations,checks,other,
                         [ids,child,houses,['GRID']],[v,i,np.maximum(abs(p),abs(q)),[f.grid_kw]],
                         [u,a,np.maximum(abs(p),abs(q)),[g[3]]],
                         [np.where(v<c.low,c.low,c.high),limits,[c.house_kW]*n,[c.grid_kW]]):
                        for h in np.flatnonzero(x|y):
                            violations[kind](key+[labels[h],values[h],refs[h],lim[h]])
                    same = all(np.array_equal(x,y) for x,y in zip(checks,other))
                    native = safety.violations(f,safety.Limits(c.low,c.high,c.branch_A if c.branch_A==c.trunk_A and k!='control' else None,c.grid_kW))
                    ok = (dv.max()<1e-4 and new<1e-4 and di.max()<.001 and abs(w-b).max()<.01
                          and abs(w.sum()-b.sum())<.1 and abs(f.grid_kw-g[3])*1000<.1 and abs(err)<.1
                          and (dv<=np.maximum(1e-6,.001*abs(u))).all() and (di<=np.maximum(1e-6,.001*abs(a))).all())
                    r.update(status='match' if ok else 'review',max_V_error=dv.max(),max_A_error=di.max(),
                             newton_V_error=new,cable_W=w.sum(),tester_W=b.sum(),grid_kW=f.grid_kw,tester_grid_kW=g[3],
                             balance_W=err,tester_balance_W=1000*(g[3]+q.sum())-b.sum(),min_V=v.min(),max_V=v.max(),
                             peak_A=abs(i).max(),limits_agree=same,native='|'.join(native),
                             voltage=checks[0].any(),current=checks[1].any(),converter=checks[2].any(),grid=checks[3])
                    for h,x in enumerate(ids):
                        node(key+[x,v[h],u[h],v[h]-u[h]])
                    for h,x in enumerate(child):
                        line(key+[cables[h].edge_id,edges[x][0],x,i[h],a[h],w[h],b[h],limits[h]])
                print(n,k,m,flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/'solver_comparison.csv',index=False)
    keys = ['houses','case','mode','timestamp']
    for name,cols in [('energy_balance','balance_W tester_balance_W'),('loss_comparison','cable_W tester_W converter_W'),
                      ('convergence_report','repo_ok tester_ok iterations status')]:
        df[keys+cols.split()].to_csv(out/(name+'.csv'),index=False)
    for col in ['voltage','current','converter','grid']:
        df[col] = df[col].eq(True).astype(int)
    summary = df.groupby(keys[:3]).agg(steps=('status','size'),matches=('status',lambda x:(x=='match').sum()),
        failed=('status',lambda x:(x=='both_failed').sum()),max_V=('max_V_error','max'),max_A=('max_A_error','max'),
        newton_V=('newton_V_error','max'),voltage_steps=('voltage','sum'),current_steps=('current','sum'),
        converter_steps=('converter','sum'),grid_steps=('grid','sum'),blocked=('blocked','sum'))
    summary.to_csv(out/'parameter_summary.csv')
    files = [*HERE.glob('*.py'),*HERE.glob('*.csv'),cfg.path,*cfg.processed_dir.glob('*'),*Path('p2p').glob('*.py')]
    meta = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,
                numpy=np.__version__,pandas=pd.__version__,sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in files if x.is_file()})
    (out/'run_manifest.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__':
    compare(Path(sys.argv[1]))
