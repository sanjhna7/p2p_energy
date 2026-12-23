# Reproduce the DC comparison

Run from the repository root in PowerShell with the configured processed data and a fresh output name. Use normal Python with assertions enabled. The testing copy of Instructions.txt describes the original standalone script. These commands keep reports outside the source tree.

~~~powershell
$py = (Resolve-Path .venv\Scripts\python.exe).Path
$root = $pwd.Path
$out = 'results/dc_testing/review02'
New-Item -ItemType Directory $out -ErrorAction Stop
& $py -m unittest tests.test_dc_comparison
& $py -m unittest discover -s tests -t .
& $py -m dc_testing.compare_dc $out
foreach ($n in 10,55) { & $py -m dc_testing.annual $n $out }
& $py -m dc_testing.replay $out
& $py -m dc_testing.diagnostics $out
Push-Location $out
try { & $py "$root\dc_testing\dc_test.py" --project $root } finally { Pop-Location }
& $py -m dc_testing.report $out
~~~

Stop on any error. Run report last to verify row counts, CLI values and violations, and generate annual_summary.csv and the final parameter_summary.csv. The first review is documented in findings.md and ../WORKLOG.txt. All scripts assume the supplied presets and the current feeder. Annual control values mirror the original YAML, hard-coded for repeatability. The 14-day baseline dispatch uses the live YAML. Recheck alignment after changing configuration.

The independent sweep receives a parent dictionary, while production receives a DCNetwork. Positive injection exports power. Positive current runs to the child. Voltages use V, currents A and per-line losses W. For positive p the bus receives eta times p, otherwise p divided by eta. Both models receive that same vector. Bus mode omits conversion but retains rating checks. The control disables house converter and cable limits. Newton solves v = Vs + Z(P/v) using a reduced conductance matrix and house-node Jacobian. It is run only on joint solutions. Its agreement does not establish infeasibility elsewhere.

Acceptance uses 0.1% for V and A with a 1e-6 floor, plus absolute limits 1e-4 V, 0.001 A, 0.01 W per line, 0.1 W total loss, grid and balance. Hand tests also require four significant figures against the formula. Preset and aggregate energy figures exclude unpaired rows. Annual violations include failed solves. Blank results indicate unavailable measurements. Group detailed violations by timestamp, size, case and mode to count intervals. Current violations identify the downstream node. See cable_comparison.csv for endpoints. Cases with separate branch and trunk limits use the supplemental checker. Never sum the violation categories to count distinct intervals.

## Multi-year parameter validation

Run from the repository root with assertions enabled and a fresh output path.

~~~bash
python -m unittest tests.test_dc_parameters
python -m dc_testing.parameters results/dc_testing/parameters01
~~~

Use the processed MVP data, the original IEEE European LV CSVs and all three
Ausgrid annual files in data/raw/ausgrid_solar_home (2010–11 through 2012–13).
The first year must reproduce the processed house profiles. The script preserves
literal NA quality flags and counts breaches on unflagged days separately.
Each year starts at the configured battery state of charge.

- results.csv compares idle and self-consumption operation, house and grid
  ratings, efficiencies and resistance. Voltage limits are ±5% of each bus.
  Year denotes the July start. The 55-house comparison uses the first year.
- events.csv lists breaches for the original 10/30 kW limits at 380 V.
  edges.csv lists peak loading and crosscheck.csv compares sampled path
  solutions against the repository sweep, including extrema.
- curves.csv applies [Ollas et al., Eq. 8 and Table A2](https://doi.org/10.3390/en16031131)
  at normalized house loading. The weights are absolute house power.
  Zero and above-rating samples are excluded from the efficiency averages.
- robustness.csv holds the 361–399 V band fixed while varying the slack
  setpoint. A 20% increase in resistance is a sensitivity assumption.
- stress.csv applies independent full-power charge and discharge requests
  starting at 50% state of charge each time.

The per-code limits in parameters/cable_ratings.csv are simulation proxies.
See [CP203](https://www.enwl.co.uk/api/securedownload/download?id=112381),
[CP204](https://www.enwl.co.uk/api/securedownload/download?id=108813) and
[Eland BS 5467, p. 5](https://www.elandcables.com/media/3ljpmrxt/bs-5467-copper-conductor-multi-core-swa-pvc-basec-0-6-1kv-cable.pdf).
The lowest current limit applies to a mixed edge. All scenarios are offline
checks and leave the environment and its safety configuration unchanged.
