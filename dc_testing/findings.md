# DC network comparison | 23 December 2026

**Decision for Gayathri:** The existing floating-point solver passed the matched numerical comparisons. Keep parameter selection and physical sign-off open. The 48 V runs have large gaps. No preset met every provisional limit throughout the 14 days.

## Matched trials, 1–14 January 2011

For each network we ran 672 half-hours for five presets with and without house conversion, then replayed three baseline policies. Both solvers used identical signed injections and two-wire loop resistance. The external tester used its own sweep. A third implementation solved the reduced conductance equations with Newton iteration on house voltages.

Of 17,472 comparisons, 15,403 produced two solutions, all within tolerance. Both sweeps failed on 2,068 snapshots. On 6 January at 09:00 the 10-house converted Case 1 needed 498 iterations at the tester tolerance. The standard repository run stopped at 100. A failed solve cannot establish voltage compliance or prove physical collapse.

| Largest absolute difference on paired solutions | Value |
|---|---:|
| Repository vs tester, node voltage | 0.00000499 V |
| Repository vs Newton, node voltage | 0.00000499 V |
| Cable current | 0.00002452 A |
| Grid power | 0.001083 W |
| Total cable loss | 0.001083 W |
| Repository root power balance residual | 0.0002701 W |

### House conversion enabled, batteries idle

Breach counts are distinct intervals with at least one provisional limit exceeded among paired solutions. Each column uses 672 attempted intervals. The standalone tester also solved one additional 10-house Case 1 interval and flagged a breach.

| Preset | 10 homes solved | 10 breach | 55 homes solved | 55 breach | Interpretation |
|---|---:|---:|---:|---:|---|
| 1 | 166 | 166 | 133 | 133 | 48 V and 100 W house rating |
| 2 | 672 | 672 | 672 | 672 | Every interval exceeded a 100 W house rating |
| 3 | 672 | 208 | 672 | 572 | 10 kW grid rating exceeded on 556 full-feeder intervals |
| 4 | 672 | 198 | 672 | 569 | 462 full-feeder intervals exceeded cable limits |
| 5 | 672 | 110 | 672 | 485 | 464 full-feeder overcurrents and 8 voltage breaches |

Case 5 has the fewest breached intervals among fully converged presets. Its grid rating is 800 kW versus 10 kW in Cases 3 and 4. This comparison cannot establish a preferred design. Branch/trunk limits depend on whether an edge ends at a house, not verified cable ratings.

### Closed-loop controls

All three policies converged without a blocked action for both networks. Cable losses in kWh were 24.619 / 199.650 (10 / 55 homes) for grid only and 19.580 / 137.812 for both battery policies. The two battery policies dispatch the same power. Financial matching does not change those injections. No fallback was observed. Production current enforcement is disabled. Do not interpret zero control violations as evidence of cable safety.

## Annual idle battery study, July 2010 through June 2011

| Network | Run | Voltage range V | Peak A | Cable kWh | House converter kWh | Loss / sent | Steps with violations |
|---|---|---:|---:|---:|---:|---:|---:|
| 10 | Control | 366.40–384.97 | 71.24 | 674.55 | 0 | 1.025% | 0 |
| 55 | Control | 337.18–391.65 | 411.24 | 8897.04 | 0 | 2.620% | 0 |
| 10 | Case 5 | 365.50–384.68 | 75.95 | 755.07 | 4435.83 | 7.449% | 2572 |
| 55 | Case 5 | 334.11–390.80 | 440.34 | 10051.80 | 22566.85 | 9.049% | 13648 |

Each row covers 17,520 steps. Sent energy is positive DC grid supply plus positive net house exports, integrated at 0.5 h. Loss includes cables and enabled house conversion. Grid conversion is unknown. The worst Case 5 line loading reached 1.52 and 8.81 times its provisional limit for 10 and 55 homes.

Changing Case 5 efficiency alone from 85% to 96% reduced the modelled loss fraction from 16.99% to 5.31% (10) and 18.60% to 6.91% (55). These endpoints come from the supplied CSV. The 48 V sensitivity preserves Case 5's relative ±5% band, giving 45.6–50.4 V by scaling, solely for sensitivity. Case 1 separately uses its original band. The 380 V upper endpoint is Case 5 itself. All 48 V energy totals are partial. Filter by coverage before comparison.

Annual Case 1 failed on 12,147 and 14,334 intervals respectively with production defaults. The tester solved 16 and 5 additional intervals. All 21 were recovered at 1e-10 V and 1000 iterations (172–776 iterations). This explains the disagreement without changing the production solver. Both failed elsewhere. Root-current balance stayed within 0.00031 W on every solved annual step.

## Guide checklist

| Guide task | Evidence and remaining work |
|---|---|
| 1. Source parameters | Partial. Presets and their caveats preserved. No verified second sources, grid efficiency or replacement of PENDING YAML values. |
| 2. Cable resistance | Partial. Cable inventory checks the 2 × R1 proxy and 67 single-code 2c_16 edges. Material, temperature, mixed segments and datasheet comparison remain open. |
| 3. Power flow | Analytical, idle, overload, annual balance and independent Newton checks completed. Integer slack input can truncate results. Use floating point pending a production fix. |
| 4. Simscape | Pending I-1 through I-5. No matching sensor readings supplied. I5 files contain the feeder and two Python input snapshots only. |
| 5–6. Pairwise losses and neighbour matching | Outside the approved comparison scope. Existing market preserved. |
| 7. Safety | Synthetic boundaries and individual violations tested. Mixed limits and converter checks use the comparison layer. Production lacks these checks. |
| 8. Annual sensitivity | Both sizes completed with provisional endpoints. Published-network benchmarking and source verification remain open. |

The guide's definition of done remains open. No physical validation or handoff approval is claimed.
