"""Fixed 380 V nominal band, variable slack. Summaries by operating mode."""
import numpy as np
import pandas as pd
from dc_testing.validation import scenario
from .audit import feeder, read_year, solve, self_use


def run(out):
    c, s = scenario(10, True)
    path, r, limits = feeder(s)
    rows = []
    for y in range(2010, 2013):
        p, clean, t = read_year(s, y)
        for label, a in [("idle", p), ("working", self_use(p, c))]:
            for eta in [0.94, 0.95, 0.96, 0.98]:
                q = np.where(a >= 0, a * eta, a / eta)
                for k in [1.0, 1.2]:
                    for bus in [380, 381, 382, 385]:
                        u, i, g, l = solve(q, path, r * k, bus)
                        v = (u.min(1) < 361) | (u.max(1) > 399)
                        h = np.maximum(abs(q), abs(a)).max(1) > 12
                        m = (abs(i) > limits).any(1)
                        rows.append(
                            dict(
                                year=y,
                                mode=label,
                                eta=eta,
                                R_factor=k,
                                setpoint=bus,
                                vmin=u.min(),
                                vmax=u.max(),
                                max_grid=abs(g).max(),
                                max_util=(abs(i) / limits).max(),
                                cable_kWh=l.sum() / 2,
                                voltage=v.sum(),
                                over35=(abs(g) > 35).sum(),
                                fail35=(v | h | m | (abs(g) > 35)).sum(),
                                fail40=(v | h | m | (abs(g) > 40)).sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(out / "robustness.csv", index=False)
