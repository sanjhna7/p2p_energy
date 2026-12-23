"""Regression checks for the fixed cohort and the original annual table."""
import pandas as pd
import numpy as np


def run(out):
    r = pd.read_csv(out / "results.csv")
    pdf = r.query("year==2010 and n==10 and house_kW==10 and eta!=.95 and R_factor==1 and bus==380")
    assert len(pdf) == 6 and not pdf.breaches.any()
    assert pdf.util.max() < 0.44
    assert pdf.cable_kWh.round().tolist() == [755, 726, 700, 616, 591, 567]
    assert pdf.converter_kWh.round().tolist() == [4436, 2904, 1427, 3564, 2329, 1142]
    np.testing.assert_allclose(
        pdf[["vmin", "vmax", "peak_house", "peak_grid"]],
        [
            [365.5, 384.7, 9.9, 28.9],
            [365.8, 384.8, 9.7, 28.2],
            [366.1, 384.9, 9.5, 27.6],
            [366.7, 384, 9.9, 26.1],
            [367, 384.1, 9.7, 25.5],
            [367.3, 384.2, 9.5, 25],
        ],
        atol=0.05,
        rtol=0,
    )
    assert r.query(
        "n==55 and mode=='idle' and house_kW==15 and grid_kW==800 and eta!=.95"
    ).breaches.tolist() == [1921, 1795, 1683]
    assert r.query(
        "n==10 and bus==380 and house_kW==10 and R_factor==1 and eta==.96"
    ).breaches.tolist() == [0, 0, 2, 2, 6, 1]
    assert not r.query(
        "n==10 and bus==380 and house_kW==12 and grid_kW==35 and R_factor==1"
    ).breaches.any()
    assert pd.read_csv(out / "events.csv").unflagged_day.all()
    z = pd.read_csv(out / "robustness.csv")
    assert len(z) == 192 and not z.query("setpoint==382").fail40.any()
    reference = r.query("n==10 and bus==380 and house_kW==12 and grid_kW==35 and R_factor==1")
    assert len(reference) == 24 and reference.steps.sum() == 52608 * 8
    stress = pd.read_csv(out / "stress.csv")
    assert len(stress) == 18 and stress.peak_grid.max() > 73
