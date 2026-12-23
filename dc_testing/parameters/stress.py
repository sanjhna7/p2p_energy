import numpy as np
import pandas as pd
from dc_testing.validation import scenario
from .audit import feeder, read_year, solve, self_use
from p2p import battery, baselines


def run(out):
    c, s = scenario(10, True)
    path, r, limits = feeder(s)
    log = baselines.run("battery_only", s, c)
    np.testing.assert_allclose(log["residual_kw"], self_use(s.net_power_kw, c), atol=1e-10)
    assert not log["blocked"].any()
    print("battery_only annual match")
    # Each request starts from 50% charge, independent of previous intervals.
    rows = []
    for y in range(2010, 2013):
        p, clean, t = read_year(s, y)
        for label, act in [("all_charge", -3.3), ("all_discharge", 3.3)]:
            step = battery.step(
                battery.BatterySpec.from_config(c.battery), np.full(10, 0.5), np.full(10, act), 0.5
            )
            np.testing.assert_allclose(step.power_kw, act)
            a = p + step.power_kw
            q = np.where(a >= 0, a * 0.95, a / 0.95)
            for bus in [380.0, 382.0, 385.0]:
                u, i, g, l = solve(q, path, r, bus)
                rows.append(
                    dict(
                        bus=bus,
                        year=y,
                        action=label,
                        steps=len(a),
                        minV=u.min(),
                        maxV=u.max(),
                        max_house=abs(a).max(),
                        max_bus=abs(q).max(),
                        peak_grid=abs(g).max(),
                        peak_util=(abs(i) / limits).max(),
                        over35=(abs(g) > 35).sum(),
                        over40=(abs(g) > 40).sum(),
                        over12=(np.maximum(abs(a), abs(q)).max(1) > 12).sum(),
                        voltage=((u.min(1) < 361) | (u.max(1) > 399)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(out / "stress.csv", index=False)
