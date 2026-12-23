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
