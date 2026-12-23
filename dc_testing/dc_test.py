"""DC feeder tester, Python 3.10+. Run python dc_test.py --help.
No project imports except in --project mode. All powers in kW unless labelled.
Source: DC Network Parameters and 5 Test Iterations, page 2 (scenario
assumptions, not verified equipment specifications). Guide Tasks 3 and 4.
"""
import argparse
import csv
import math
import sys
from pathlib import Path
from collections import namedtuple, Counter
from datetime import datetime

Case = namedtuple("Case", "bus low high branch_A trunk_A efficiency house_kW grid_kW")
PARAMETERS = Path(__file__).resolve().with_name("pdf_parameters.csv")
FIELDS = ("bus_V", "min_V", "max_V", "branch_A", "trunk_A",
          "house_efficiency", "house_rating_kW", "grid_rating_kW")
LOOP_FACTOR = 2.0  # provisional two-wire AC R1 proxy, project mode only
ROOT = "GRID"

def number(x):
    value = float(x)
    if not math.isfinite(value):
        raise ValueError("Non-finite input")
    return value

def load_cases():
    presets = {}
    with PARAMETERS.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        headers = reader.fieldnames or []
        missing = {"case", *FIELDS} - set(headers)
        if missing:
            raise ValueError(f"{PARAMETERS.name} missing columns: {', '.join(sorted(missing))}")
        if len(headers) != len(set(headers)):
            raise ValueError("Duplicate column in pdf_parameters.csv")
        for row in reader:
            where = f"{PARAMETERS.name} line {reader.line_num}"
            if None in row:
                raise ValueError(f"{where}: extra values. Quote notes containing commas.")
            key = (row["case"] or "").strip()
            if not key or key.lower() == "all" or key in presets:
                raise ValueError(f"{where}: use a unique case ID other than 'all' (got {key!r})")
            values = []
            for field in FIELDS:
                try:
                    values.append(number(row[field]))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{where}: enter a number for {field}") from exc
            c = Case(*values)
            if not 0 < c.low <= c.bus <= c.high:
                raise ValueError(f"{where}: require 0 < min_V <= bus_V <= max_V")
            if not 0 < c.efficiency <= 1:
                raise ValueError(f"{where}: use a decimal efficiency such as 0.95")
            if min(c.branch_A, c.trunk_A, c.house_kW, c.grid_kW) <= 0:
                raise ValueError(f"{where}: current and power ratings must be positive")
            presets[key] = c
    if not presets:
        raise ValueError("No cases in pdf_parameters.csv")
    return presets

def order_edges(edges):
    # child -> (parent, DC loop ohms, cable category or explicit amp limit)
    seen = {ROOT}
    order = []
    while len(order) < len(edges):
        batch = [n for n in edges if n not in seen and edges[n][0] in seen]
        if not batch:
            raise ValueError("Disconnected or cyclic network. Use GRID as the root.")
        order.extend(batch)
        seen.update(batch)
    if not order or any(e[1] < 0 for e in edges.values()):
        raise ValueError("Supply at least one line and nonnegative loop resistances.")
    return order

def solve(bus, edges, order, injection):
    """Constant-power backward/forward sweep. Positive line amps point downstream."""
    v = dict.fromkeys([ROOT] + order, bus)
    for _ in range(1000):
        amps = {n: -1000 * injection.get(n, 0) / v[n] for n in v}
        for n in reversed(order):
            amps[edges[n][0]] += amps[n]
        updated = {ROOT: bus}
        for n in order:
            parent, r, _ = edges[n]
            updated[n] = updated[parent] - r * amps[n]
            if not math.isfinite(updated[n]) or updated[n] <= 0:
                return None
        if max(abs(updated[n]-v[n]) for n in order) < 1e-10:
            losses = {n: amps[n]**2 * edges[n][1] for n in order}
            grid = bus * amps[ROOT] / 1000
            if abs(grid + sum(injection.values()) - sum(losses.values())/1000) < 1e-7:
                return updated, amps, losses, grid
            return None
        v = updated
    return None

def checks():
    edges = {"B": (ROOT, .115, "branch")}
    for bus in (380, 48):
        for watts in (3000, 0, bus**2 / (.115*4) * 1.01):
            result = solve(bus, edges, ["B"], {"B": -watts/1000})
            disc = bus**2 - 4*.115*watts
            if disc < 0:
                if result is not None:
                    raise ArithmeticError("Overload test failed")
                print(bus, "V overload correctly rejected")
                continue
            v = (bus + math.sqrt(disc))/2
            i = watts/v
            if result is None:
                raise ArithmeticError("Hand case did not converge")
            for name, expected, actual in zip(("V","A","W"), (v,i,i*i*.115),
                                              (x["B"] for x in result[:3])):
                print(f"{bus} V {watts} W | {name} expected {expected:.7g}  model {actual:.7g}")
                if not math.isclose(expected, actual, rel_tol=1e-7, abs_tol=1e-8):
                    raise ArithmeticError("Hand comparison failed")

def project_data(folder):
    sys.path.insert(0, str(folder.resolve()))
    from p2p.config import load_config
    from p2p.scenario import load_scenario
    cfg = load_config(folder / "config" / "p2p.yaml")
    s = load_scenario(cfg)
    ids = dict(zip(s.nodes.local_id, s.nodes.node_id.astype(str)))
    ids[0] = ROOT
    houses = [ids[i] for i in s.house_local_ids]
    edges = {}
    for e in s.edges.itertuples():
        n = ids[e.to_local]
        edges[n] = (ids[e.from_local], LOOP_FACTOR*number(e.r1_ohm),
                    "branch" if n in houses else "trunk")
    if len(edges) != len(ids)-1 or not set(houses) <= set(edges):
        raise ValueError("Unexpected project tree")
    print("Using", cfg.path, len(houses), "houses. PV minus load, no battery dispatch.")
    for stamp, row in zip(s.timestamps, s.net_power_kw):
        yield str(stamp), edges, dict(zip(houses, map(number,row))), {}

def csv_data(path):
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            stamp = row["step"].strip()
            edges, powers, refs = groups.setdefault(stamp, ({},{},{}))
            n = row["node"].strip()
            if not stamp or not n or n == ROOT or n in edges:
                raise ValueError("Each step needs unique nonempty nodes other than GRID")
            kind = row["cable"].strip().lower()
            if kind not in ("branch","trunk") and number(kind) <= 0:
                raise ValueError("Invalid amp limit")
            edges[n] = (row["parent"].strip(), number(row["loop_ohm"]), kind)
            if row["net_kw"].strip():
                powers[n] = number(row["net_kw"])
            for key in ("V","A","W"):
                if row.get("ref_"+key):
                    refs[n,key] = number(row["ref_"+key])
    for stamp, data in groups.items():
        yield stamp, *data

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--check", action="store_true", help="Guide appendix, idle and overload tests")
    src.add_argument("--project", type=Path, help="Path to phase_1_cleaned project root")
    src.add_argument("--csv", type=Path, help="One row per non-grid node per step")
    parser.add_argument("--case", default="all", help="Case ID in pdf_parameters.csv (default: all)")
    parser.add_argument("--bus-side", action="store_true", help="Already converted powers, skip house losses")
    args = parser.parse_args()
    if args.check:
        checks()
        return
    if args.project and args.bus_side:
        parser.error("Project powers are house-side")
    presets = load_cases()
    if args.case != "all" and args.case not in presets:
        parser.error("Available cases: " + ", ".join(presets) + " or all")
    cases = list(presets) if args.case=="all" else [args.case]
    print("Parameters:", PARAMETERS, "Selected cases:", ", ".join(cases))
    data = project_data(args.project) if args.project else csv_data(args.csv)
    out = Path("dc_results_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    counts = Counter()
    print("Results:", out.resolve())
    print("Scenario limits only. Grid-side conversion losses excluded.")
    with (out/"summary.csv").open("w", newline="") as a, (out/"lines.csv").open("w", newline="") as b:
        summary, lines = csv.writer(a), csv.writer(b)
        summary.writerow("step case bus_V status grid_import_kw cable_W house_converter_W min_V max_V peak_A balance_error_W violations reference_check".split())
        lines.writerow("step case parent node loop_ohm limit_A voltage_V current_A loss_W ref_V ref_A ref_W diff_V_pct diff_A_pct diff_W_pct".split())
        for step, edges, powers, refs in data:
            order = order_edges(edges)
            if refs and len(cases)>1:
                raise ValueError("Use --case with one matching preset for measured readings")
            for key in cases:
                c = presets[key]
                eta = 1 if args.bus_side else c.efficiency
                inj = {n: p*eta if p>=0 else p/eta for n,p in powers.items()}
                conv = 1000*(sum(powers.values())-sum(inj.values()))
                result = solve(c.bus, edges, order, inj)
                if result is None:
                    summary.writerow([step,key,c.bus,"DID NOT CONVERGE"]+[""]*8+["NOT CHECKED"])
                    counts[key,"did not converge"] += 1
                    continue
                v, amps, loss, grid = result
                flags = [n+":converter" for n,p in powers.items()
                         if max(abs(p),abs(inj[n]))>c.house_kW+1e-9]
                if abs(grid)>c.grid_kW+1e-9:
                    flags.append("grid rating")
                compare = "NO REFERENCES" if not refs else "SUPPLIED VALUES PASS"
                for n in order:
                    parent,r,kind = edges[n]
                    limit = c.branch_A if kind=="branch" else c.trunk_A if kind=="trunk" else number(kind)
                    if abs(amps[n])>limit+1e-9:
                        flags.append(n+":current")
                    if not c.low<=v[n]<=c.high:
                        flags.append(n+":voltage")
                    actual = (v[n],amps[n],loss[n])
                    expected = [refs.get((n,k)) for k in "VAW"]
                    diff = []
                    for x,y in zip(actual,expected):
                        diff.append("" if y is None else 100*abs(x-y)/abs(y) if y else "zero ref")
                        if y is not None and abs(x-y)>max(.001*abs(y),1e-6):
                            compare = "MISMATCH"
                    lines.writerow([step,key,parent,n,r,limit,*actual,*expected,*diff])
                status = "LIMIT EXCEEDED" if flags else "WITHIN MODELED LIMITS"
                counts[key,status,compare] += 1
                residual = 1000*(grid+sum(powers.values()))-sum(loss.values())-conv
                summary.writerow([step,key,c.bus,status,grid,sum(loss.values()),
                                  "" if args.bus_side else conv,min(v.values()),max(v.values()),
                                  max(abs(amps[n]) for n in order),residual," | ".join(flags),compare])
    if not counts:
        raise ValueError("No input steps")
    for label,count in sorted(counts.items()):
        print("Case", *label, "-",count,"step(s)")

if __name__ == "__main__":
    try:
        main()
    except (csv.Error, ValueError, KeyError, OSError, ImportError, ArithmeticError, TypeError, AttributeError) as exc:
        sys.exit(f"Stopped. Ignore any partial output. {type(exc).__name__}: {exc}")
