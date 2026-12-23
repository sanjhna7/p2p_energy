"""Validate multi-year demand and independently check radial DC power flow."""
from pathlib import Path
import numpy as np
import pandas as pd
from dc_testing.validation import scenario
from p2p import powerflow as pf
from p2p import battery

raw = Path(__file__).resolve().parents[2] / "data" / "raw"
ratings = (
    pd.read_csv(Path(__file__).with_name("cable_ratings.csv")).set_index("code").limit_A.to_dict()
)


def limit(codes):
    return min(ratings[c] for c in codes.split(";"))


def read_year(s, y):
    f = raw / "ausgrid_solar_home" / f"Solar home {y}-{y+1}.csv"
    ids = s.houses.ausgrid_customer_id
    d = pd.read_csv(f, skiprows=1, keep_default_na=False, low_memory=False)
    d.columns = d.columns.str.strip()
    d = d[d.Customer.isin(ids)].copy()
    d["date"] = pd.to_datetime(d.date, dayfirst=True, format="mixed")
    days = pd.date_range(f"{y}-07-01", f"{y+1}-06-30")
    d["cat"] = d["Consumption Category"].str.strip()
    assert not d.duplicated(["Customer", "cat", "date"]).any()
    bad = d["Row Quality"].str.strip().eq("NA") if "Row Quality" in d else np.zeros(len(d), bool)
    cols = [c for c in d if ":" in c]
    assert len(cols) == 48 and cols[0] == "0:30" and cols[-1] == "0:00"
    arr = []
    for i in ids:
        h = d[d.Customer == i]

        def get(k):
            z = h[h.cat == k].set_index("date").sort_index()
            if k == "CL" and z.empty:
                return np.zeros(len(days) * 48)
            assert z.index.equals(days), (i, k, len(z))
            return z[cols].to_numpy(float).ravel() * 2

        arr.append(get("GG") - get("GC") - get("CL"))
    p = np.stack(arr, axis=1)
    assert np.isfinite(p).all()
    if y == 2010:
        np.testing.assert_allclose(p, s.net_power_kw, atol=1e-10)
    clean = np.repeat(~days.isin(d.loc[bad, "date"]), 48)
    print(f"{y}: {len(ids)} homes, {len(p)} intervals, {bad.sum()} flagged rows", flush=True)
    return p, clean, pd.date_range(days[0], periods=len(p), freq="30min")


def feeder(s):
    folder = raw / "ieee_european_lv/European_LV_CSV"
    lines = pd.read_csv(folder / "Lines.csv", skiprows=1).set_index("Bus2")
    codes = pd.read_csv(folder / "LineCodes.csv", skiprows=1).set_index("Name")
    assert lines.index.is_unique and lines.Units.eq("m").all() and codes.Units.eq("km").all()
    r = []
    for e in s.edges.itertuples():
        v = e.to_source_bus
        parts = []
        while v != e.from_source_bus:
            if len(parts) >= e.n_segments:
                raise ValueError(f"Invalid path for edge {e.edge_id}")
            a = lines.loc[v]
            parts.append(a)
            v = a.Bus1
        assert set(a.LineCode for a in parts) == set(e.line_codes.split(";"))
        assert len(parts) == e.n_segments
        r.append(2 * sum(a.Length * codes.loc[a.LineCode, "R1"] / 1000 for a in parts))
    np.testing.assert_allclose(r, 2 * s.edges.r1_ohm, atol=1e-12)
    paths = np.zeros((len(s.houses), len(r)))
    for j, node in enumerate(s.house_local_ids):
        while node:
            (k,) = np.flatnonzero(s.edges.to_local == node)
            paths[j, k] = 1
            node = s.edges.from_local.iloc[k]
    return paths, np.array(r), s.edges.line_codes.map(limit).to_numpy()


def self_use(p, c):
    spec = battery.BatterySpec.from_config(c.battery)
    soc = np.full(p.shape[1], c.battery.initial_soc.value)
    out = []
    for a in p:
        b = battery.step(spec, soc, -a, 0.5)
        soc = b.soc
        out.append(a + b.power_kw)
    return np.array(out)


def curve(p, size, reverse=False):
    # Eq 8 and Table A2. Interpret charge as house import by default.
    x = abs(p) / size
    return np.where(
        (p < 0) ^ reverse,
        (0.9887 * x * x + 4.8e-7 * x - 3.1e-9) / (x * x + 0.0021 * x + 1.78e-5),
        (0.9876 * x * x + 4.2e-6 * x - 4.6e-10) / (x * x + 0.0028 * x + 2.07e-5),
    )


def solve(q, path, r, bus):
    # Each row is an interval. Path overlap gives common loop impedance.
    z = (path * r) @ path.T
    v = np.full_like(q, float(bus))
    for _ in range(100):
        u = bus + (1000 * q / v) @ z
        assert np.isfinite(u).all() and u.min() > 0
        if abs(u - v).max() < 1e-9:
            break
        v = u
    else:
        raise ArithmeticError("unresolved interval")
    amps = (-1000 * q / u) @ path
    grid = bus * (-q / u).sum(axis=1)
    cable = (amps**2) @ r / 1000
    np.testing.assert_allclose(grid + q.sum(1), cable, atol=1e-9, rtol=0)
    return u, amps, grid, cable


def run(out):
    results = []
    edges = []
    events = []
    curves = []
    comparisons = []
    for n in [10, 55]:
        c, s = scenario(n, True)
        path, r, limits = feeder(s)
        for y in [2010, 2011, 2012] if n == 10 else [2010]:
            p, clean, t = read_year(s, y)
            for mode, a in [("idle", p), ("working", self_use(p, c))]:
                if mode == "idle" and n == 10:
                    for size in [10, 12]:
                        for rev in [False, True]:
                            eff = curve(p, size, rev)
                            mask = (p != 0) & (abs(p) <= size)
                            assert (eff[mask] > 0).all()
                            curves.append(
                                dict(
                                    year=y,
                                    size=size,
                                    reverse=rev,
                                    nonzero_in_range=mask.sum(),
                                    below20pct=(abs(p) < size * 0.2).mean(),
                                    mean=eff[mask].mean(),
                                    weighted=np.average(eff[mask], weights=abs(p[mask])),
                                    tiny=((abs(p) < 0.01) & mask).sum(),
                                    over=(abs(p) > size).sum(),
                                )
                            )
                cases = [(380.0, e, 1.0) for e in [0.94, 0.95, 0.96, 0.98]]
                if n == 10:
                    cases.extend([(v, 0.96, 1.0) for v in [320.0, 350.0, 360.0, 375.0, 400.0]])
                    cases.extend([(380.0, e, 1.2) for e in [0.94, 0.95, 0.96]])
                for bus, eta, factor in cases:
                    q = np.where(a >= 0, a * eta, a / eta)
                    u, i, g, l = solve(q, path, r * factor, bus)
                    h = np.maximum(abs(q), abs(a)).max(axis=1)
                    voltage = (u.min(1) < bus * 0.95) | (u.max(1) > bus * 1.05)
                    current = (abs(i) > limits + 1e-9).any(1)
                    tag = dict(n=n, year=y, mode=mode, bus=bus, eta=eta, R_factor=factor)
                    for hr, gr in (
                        [(10, 30), (11, 35), (12, 35), (12, 40)]
                        if n == 10
                        else [(15, 800), (10, 800), (15, 30)]
                    ):
                        house = h > hr + 1e-9
                        grid = abs(g) > gr + 1e-9
                        anybad = voltage | current | house | grid
                        results.append(
                            dict(
                                **tag,
                                house_kW=hr,
                                grid_kW=gr,
                                steps=len(p),
                                clean=clean.sum(),
                                vmin=u.min(),
                                vmax=u.max(),
                                peak_house=h.max(),
                                peak_grid=abs(g).max(),
                                peak_A=abs(i).max(),
                                util=(abs(i) / limits).max(),
                                cable_kWh=l.sum() / 2,
                                converter_kWh=(a - q).sum() / 2,
                                voltage=voltage.sum(),
                                current=current.sum(),
                                house=house.sum(),
                                grid=grid.sum(),
                                breaches=anybad.sum(),
                                clean_breaches=(anybad & clean).sum(),
                            )
                        )
                        if n == 10 and hr == 10 and bus == 380 and factor == 1:
                            for j in np.flatnonzero(anybad):
                                events.append(
                                    dict(
                                        **tag,
                                        time=t[j],
                                        unflagged_day=clean[j],
                                        house=h[j],
                                        grid=g[j],
                                        minV=u[j].min(),
                                        maxV=u[j].max(),
                                    )
                                )
                    if bus != 380 or factor != 1:
                        continue
                    for k, e in enumerate(s.edges.itertuples()):
                        edges.append(
                            dict(
                                **tag,
                                edge=e.edge_id,
                                codes=e.line_codes,
                                limit=limits[k],
                                peak=abs(i[:, k]).max(),
                                overloads=(abs(i[:, k]) > limits[k]).sum(),
                            )
                        )
                    net = pf.DCNetwork.from_scenario(s, bus)
                    # Include extrema as well as regularly spaced points.
                    idx = np.unique(
                        np.r_[
                            0 : len(p) : 101,
                            h.argmax(),
                            abs(g).argmax(),
                            u.min(1).argmin(),
                            u.max(1).argmax(),
                        ]
                    )
                    err = []
                    for j in idx:
                        b = pf.solve(net, q[j])
                        assert b.converged
                        err.append(
                            [
                                max(abs(b.v_house(net) - u[j])),
                                max(abs(b.i_edge - i[j])),
                                abs(b.grid_kw - g[j]),
                                abs(b.loss_kw - l[j]),
                            ]
                        )
                    dv, di, dg, dl = np.max(err, axis=0)
                    assert dv < 1e-4 and di < 0.001 and max(dg, dl) < 0.0001
                    comparisons.append(dict(**tag, checked=len(idx), dv=dv, di=di, dg=dg, dl=dl))
    for name, rows in [
        ("results", results),
        ("edges", edges),
        ("events", events),
        ("curves", curves),
        ("crosscheck", comparisons),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
