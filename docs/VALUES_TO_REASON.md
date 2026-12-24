# Values still to be reasoned (GAT part)

Status of every number the GAT work depends on. **Fixed** means taken from a
source we hold. **Open** means it is a starting guess that needs an experiment
or a justification before it goes into the report.

## Fixed (from the team note, config/p2p.yaml, section `network`)

Source: `Network_Parameter_Fixation.pdf`, 24 Dec 2026 (SHA-256 in the config).
All of these are team experiment choices (SCENARIO), not datasheet facts.

| Value | Used for |
|---|---|
| 12 kW house converter | Scale for the power columns of X (solar, load, net) |
| 380 V, limits 361-399 V | Not in X yet. Planned: (V - 380) / 19 once voltage is added |
| Loop resistance = 2 x R1 | Edge feature `loop_ohm` |
| Current limit per cable code (5 codes) | Not used by the GAT. Kept in the config for the safety layer, which must stop on an unknown cable code |
| 35 kW grid converter | Not used by the GAT yet |
| 95% house efficiency | Not used by the GAT (environment and agents) |

## Open (GAT choices, to be justified or tuned)

| Value | Now | Why it is still open |
|---|---|---|
| Layers | 3 | The reach table shows 2 layers leave 15 of 55 houses hearing nobody and 4 reach everybody. Best depth must be tested on results; too many layers can blur all nodes together |
| Heads / size | 4 heads, 16 numbers per node | Starting guess |
| Activation | ELU between layers, LeakyReLU 0.2 inside attention | 0.2 is the GAT paper's default; ELU is a common choice, not tested here |
| Features in X | solar, load, net, 3 type flags | Battery charge and voltage are missing until the environment provides them |
| Transformer row of X | zeros | Whether it needs grid power as a feature |
| Edge scaling | each column divided by its own largest value | Could use fixed physical limits instead |
| Attention dropout | none | Decide when training exists |
| Cable limits as a GAT feature | not used | The 55-house feeder uses at least one code (4c_.35) that the note does not cover. Could be added later as an edge feature once all limits have sources |
| 12 kW / 35 kW | as in the note | Checked there for 10 houses only. The note's own 55-house run breached limits with placeholder ratings |
| Data years | processed data covers Jul 2010 - Jun 2011 | The note's results use 2010-13 |
