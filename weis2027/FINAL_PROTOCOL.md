# Frozen held-out experiment protocol

Established after exploratory validation, prior to evaluating any held-out
test policy results. This is a fixed analysis plan, not a prospective
registration of the earlier validation work.

## Data and temporal separation

Use the existing chronological dataset 2025-01-01 to 2026-12-26. Training
ends 2025-12-31, validation ends 2026-04-30, and policy evaluation takes place
2026-05-01 to 2026-12-26 (240 days). Do not train on the validation/test
intervals. Freeze the previously selected daily gamma 0.5, one train and
evaluation interaction per day, existing templates, network settings, and
seeds 1–20. Do not select among configurations on the test data.

The primary evaluation is the simulation's normalized EPSS×CVSS defender
cost including reallocation cost. EPSS is part of the modeled loss; it is
not an independent observed loss endpoint. Current cached NVD metadata
are retrospective, EPSS scores are prior-day archives, and the test spans
an EPSS model-version change. Report all version strata as descriptive
sensitivity analyses rather than additional independent datasets.

## Primary contrast

The principal economic estimand is the matched difference in normalized
defender cost (less information, 35 resource units, R2 minus more
information, 20 resource units, R0) for DQN, against the same fixed mixed
opponent, attacker budget 20, 10 fields, failure 0.1, defender switching
cost 0.05, no attacker switching cost, no opponent history. A positive
difference favors information with lower capacity. Report the paired
two-way seed/calendar moving-block bootstrap estimate and 95% interval
(2000 draws, 14-day blocks) whether positive, zero-compatible, or negative.
Do not interpret resource units as dollars or normalized loss as actual
loss. No extrapolation beyond tested capacity levels.

Secondary comparisons: same-budget information contrast; information
and history (R0/R2 and R3/R4); seven defense algorithms; whole budget
curves; robustness to fields, switching costs and failure; matched
fixed learned reference attacker at equal budgets. Keep all cell-level
intervals descriptive and explicitly unadjusted for multiplicity. A
reference attacker can vary with opponent budget during training, hence
capacity contrasts are restricted to the common fixed mixed attacker.

## Prespecified test files

- test_core.json: 320 cases, both 10 and 20 fields, 20/35 defense budgets,
  external field exposure enabled, same core validation design.
- test_capacity.json: 1120 cases, original capacity validation grid.
- test_robustness.json: 2880 cases, original robustness validation grid.
- test_reference.json: 80 cases, equal budgets 20, 10 fields, fixed mixed
  and frozen reference DQN opponents; descriptive opponent sensitivity.
  All other settings equal to core. Reference opponent never learns during
  the test. Its training uses the fixed common R0 setting.

These grids deliberately overlap. Repeated cells are not independent
replications, and 4400 executed cases is not an independent sample size.
Use test_core for the primary estimate, other grids for their designated
secondary analyses.

## Exploratory external outcomes and controls

Use the original immutable KEV snapshot version 2026.12.23
(SHA256 a3f9e35384b410faf0a31248ec922163be10495022af76ba2086c2890a20ca4b),
with 2026-12-23 as the latest observable catalog date. Keep the primary
simulation through Dec 26 but censor the 30-day KEV evaluation horizon
to full windows: score May 1–Nov 24 (208 calendar days). Do not refresh
or select a different snapshot based on outcomes. The KEV endpoint is
future catalog inclusion of previously published recent CVEs; neither
the actual exploitation date nor actual attack loss is known. The
validation roster has only 5 and 6 distinct labeled CVEs for 10 and 20
fields, so KEV is a complementary exploratory outcome, not confirmatory
evidence. Report distinct CVEs, positive days, denominator mass, effect
sizes and conditional 30-day calendar-block bootstrap intervals with
undefined resamples accounted for. A severity-only CVSS exposure control
is also scored on the same eligible dates. Do not combine KEV/CVSS
exposure with the utility switching cost, and report conflicting outcomes.
No outcome labels feed back into the original policy.
