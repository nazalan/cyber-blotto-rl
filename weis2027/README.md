# Dynamic resource allocation: WEIS research extension

This directory is an independent, runnable research implementation extending the
original restricted Colonel Blotto simulation. The historical notebooks and
dataset remain unchanged. The package does not interact with target systems:
it simulates abstract capacity allocation and uses pseudonymous field identities.

The research question is the economic value of additional information,
additional capacity, and long-horizon decision making in a changing risk
landscape. An increase in attacker payoff in a learned-versus-learned match
does not by itself establish any benefit of attacker learning.

## Quick start (Windows PowerShell, Python 3.11 or 3.12)

From the repository root:

```powershell
cd weis2027
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pytest -q
python -m weis_blotto synthetic --output data/synthetic.csv --days 100
python -m weis_blotto run --data data/synthetic.csv --config configs/smoke.json --phase test --output results/smoke
python -m weis_blotto analyze --input results/smoke/daily.csv --output results/smoke/analysis --samples 200
```

On Linux/macOS, substitute `python3.11 -m venv .venv` and
`source .venv/bin/activate`. If PowerShell activation is restricted, use
`.\.venv\Scripts\python.exe` instead of activating the environment.
For CUDA, install the platform-appropriate official PyTorch build and set
`"device": "cuda"` in the configuration; CPU is the reproducible default
and the small models do not require a GPU.

The synthetic fixture is a pipeline diagnostic, never evidence for a paper.
The smoke configuration is also not a valid large-sample experiment.
No external API calls are made by the tests or the synthetic simulation.

## Use the previous repository's data

```powershell
python -m weis_blotto legacy --root ../Dataset/battlefields --output data/legacy.csv
python -m weis_blotto run --data data/legacy.csv --config configs/smoke.json --phase test --output results/legacy --allow-legacy --allow-gaps
```

The previous dataset contains disjoint months and may contain a selection
effect: the already chosen top vendors may depend on EPSS. It is not suitable
for clean information-value inference. The new implementation uses actual
`cvss_sum` rather than a proxy transformed from the full risk value.
The legacy input is diagnostic only and needs explicit flags.
Gaps in its calendar are treated as adjacent decisions, which is not a
realistic temporal model.

## Download a new continuous data collection

The following example covers all of calendar year 2025, including a 30-day
warm-up of vulnerability publications before the start of the decision series.

```powershell
# Optional NVD key (do not commit it):
# $env:NVD_API_KEY = "your-key"
python -m weis_blotto prepare --start 2025-01-01 --end 2025-12-31 --window 30 --top 30 --cache cache --output data/2025.csv
```

For a longer development/test separation, prepare two calendar years up to
the last complete day available:

```powershell
python -m weis_blotto prepare --start 2025-01-01 --end 2026-12-26 --window 30 --top 30 --cache cache --output data/2025_2026.csv
```

Update the end date when more historical archives are available. The program
fails explicitly if the EPSS file for a required date is unavailable.
Allow substantial time and disk space (daily archives are megabytes each);
downloaded NVD pages and compressed EPSS files are cached. Do not delete the
raw cache or the manifest if you need to reproduce a result. A new NVD
collection should use a new cache directory because NVD records change.

Sources:
- NVD CVE API 2.0: https://nvd.nist.gov/developers/vulnerabilities
- Historical EPSS archives: https://www.first.org/epss/data.html
- Archive repository: https://github.com/empiricalsec/epss_scores

### Data construction

For decision date t use CVEs published during [t-window, t), and the EPSS
archive dated t-1 (thus no same-day publication timing assumption).
Parse vendors only from explicitly vulnerable CPE entries. A multi-vendor
CVE contributes 1/k of its severity and risk to each of its k unique
vendors. CVSS is divided by ten. Prefer v3.1, v3.0, v4.0, v2.0; prefer a
Primary metric within a version. This mixed CVSS-version rule is a modeling
choice; a single-version analysis is a useful further sensitivity.
Missing CVSS/vendor metadata is excluded and counted in the manifest.
Missing EPSS is replaced by the median across scored, active CVEs on that
date; daily coverage is reported. The roster is selected using the count
of eligible disclosed CVEs, with deterministic public tie breaking.
Neither EPSS nor CVSS×EPSS affects selection or public ordering. Field
pseudonyms are stable across dates; they are not cryptographically anonymous.

Severity index = sum of fractional CVSS × optional asset weight.
Risk index = sum of fractional CVSS × historical EPSS × asset weight.
The sum is an additive severity-weighted index, **not** the probability that
at least one vulnerability is exploited, a monetary loss, or independent
exploit probabilities. A second aggregation rule divides by fractional CVE
count (mean). It controls the direct disclosure-volume contribution to
values, but the public top-count roster remains the same. Optional
`--criticality profile.csv` accepts columns `vendor,weight` with pre-specified
positive weights; an absent weight defaults to one. Do not tune those
weights after looking at the test results.

```powershell
python -m weis_blotto prepare --start 2025-01-01 --end 2025-12-31 --window 30 --top 30 --aggregation mean --cache cache --output data/2025_mean.csv
```

### Critical limitation: historical NVD information

The live NVD API supplies current metadata for historical CVEs, including
CVSS and CPE information that may have been revised or added after the
decision date. The default `nvd_retrospective` source does not establish
strict point-in-time CVSS/vendor availability. Do not claim a fully
prospective replay. `--conservative` filters out CVEs whose latest modification
is not before the decision date; this creates a biased survivor subset, not
a reconstruction of historical metadata. Compare it as a sensitivity check.

For a true as-of analysis, obtain independently preserved NVD snapshots and
use `--snapshots path/to/snapshots`. Each
`nvd-YYYY-MM-DD.json.gz` file must be a complete archived NVD API-style JSON
object with a `vulnerabilities` array of `{"cve": {...}}` records for the
relevant publication window as of the **end of the preceding UTC day**.
The program rejects later publication/modification timestamps and incomplete
declared page counts. Hashes of these snapshots and EPSS archives are saved.
A filename or timestamp cannot by itself prove archival provenance.
No historical NVD snapshot files are shipped here.

EPSS model versions changed on 2025-03-17 and 2026-06-15. Archive header
metadata is retained and results are stratified by model version. A model
change is not evidence that vulnerability risk itself changed. Independently
check coverage, the composition of the roster, and results within a stable
EPSS version.

## Model

There are N field positions, ordered by publicly observed CVE count and a
stable public identifier. Each player selects one of ten deterministic
allocation templates. Largest-remainder rounding preserves the exact integer
budget and nonnegativity. This is a restricted action game, not a solution of
the entire combinatorial Blotto space.

| Action | Description |
|---|---|
| uniform | Equal weights |
| proportional | Perceived risk or severity |
| sqrt / square | Flattened or concentrated perceived values |
| top1 / top3 / top_half | Equal allocation to the highest perceived value subset |
| history_blend | Blend perceived value and lagged observed allocations; proportional fallback without observation |
| sticky | Retain own previous allocation where possible |
| sticky_value | Blend own previous allocation and current perceived values |

Templates are shared between the learners and both LP benchmarks. The number
and labels never change between regimes; duplicate allocations may arise
from rounding or from the history fallback. Field identity is used internally
to align earlier allocations across a changing roster. Histories are observed
only after simultaneous choices, never within the current decision.

For each field i let v_i be normalized nonnegative raw risk, with sum one.
There is no positive floor (floor = 0); zero-total days are rejected.
Ties favor the defender. The expected gross loss is

```
G = (1-p_f) * sum_i v_i * 1[a_i > d_i].
```

The gross payoffs remain constant-sum. Each player's separately paid
reallocation cost is a fraction of that player's budget moved since the
prior decision, multiplied by lambda_A or lambda_D. Departed fields count
as freed capacity and moving them costs resources. The first decision
has zero switching cost; test history starts cold.

```
C_A = lambda_A * turnover_A
C_D = lambda_D * turnover_D
U_A = G - C_A
U_D = 1 - G - C_D
L_D = G + C_D
```

The **net** payoffs need not sum to one. With separable own-action costs, the
single-stage game is strategically equivalent to the zero-sum matrix
`M = G - C_A + C_D`. Its LP saddle point is **not** a dynamic-game equilibrium.
The full-information LP oracle sees the actual restricted payoff matrix,
including both local candidate sets and switching costs. It is explicitly
privileged in asymmetric regimes. Because histories differ across matchups,
oracle comparisons are conditional stage benchmarks rather than unconditional
dynamic guarantees. The local LP uses only the player's observable value,
own switching cost and hypothetical opponent candidates generated from that
same value, without hidden opponent history. It is an implementable
subjective minimax reference, not a Bayesian Nash equilibrium.

Risk units are dimensionless. A reduction in L_D is the maximum daily
information price that would break even in this normalized model. A budget
contrast reports the reduction per additional budget unit, before explicit
capacity purchase cost. Convert to money only after supplying independently
estimated asset-loss and resource cost parameters. The raw-risk-loss metric
is useful for checking the effect of normalizing each day but is not dollars.

Potential breakthrough is P(any won field), whereas realized breakthrough
requires a successful exploitation draw in the abstract model. The expected
real-breakthrough probability is 1-p_f^k for k won fields (independent
failure model). Default p_f=0.1; this is a modeling parameter, not a real
measured probability.

## Information design

All players observe severity and the public roster. A and D may additionally
observe the risk signal (EPSS-derived perceived value) and previous opposing
allocations. They always know their own previous allocation and budget.
History uses exponential decay 0.8; cold starts use zero history.

| Regime | A: EPSS | D: EPSS | A: history | D: history |
|---|---:|---:|---:|---:|
| R0 | yes | yes | no | no |
| R1 | no | yes | no | yes |
| R2 | yes | no | no | no |
| R3 | yes | yes | no | yes |
| R4 | yes | no | no | yes |
| R5 | no | yes | no | no |
| R6 | no | no | no | no |
| R7 | yes | yes | yes | no |

The primary design is R0/R2/R3/R4 (2×2 defender information experiment),
holding attacker information fixed. For clean information comparisons use
`mixed/dqn`, where the attacker samples from the same fixed template
distribution, or `ref_dqn/dqn`, which uses the same separately trained R0
attacker checkpoint across all four regimes. These isolate differences in
defending policies conditioned on information; they do not prove causal
effects in actual organizations. History may be useful for either player
when permitted; the main action set never changes.

## Learning and evaluation

- Stateless epsilon-greedy bandit (original approach, alpha=0.1).
- Disjoint linear contextual bandit with ridge initialization and LinUCB
  exploration during training.
- Neural contextual learner, the same network and replay as DDQN with
  gamma=0, as an architecture control.
- Dueling Double DQN: two hidden layers, width 64, AdamW lr 0.001, replay
  10,000, batch 64, Huber loss, gradient clipping, target synchronization
  every 100 decision steps, updates every four steps; daily gamma 0.9
  converted to per-interaction discount gamma^(1/interactions-per-day).
  Linear epsilon schedule 0.5 -> 0.05, seeded parameter initialization.
- Fixed uniform/proportional, fixed mixture of templates, local LP, and
  full-information restricted-game LP oracle baselines.

Each role is trained independently in chronological order against a fixed
uniform distribution over templates, avoiding simultaneous learning during
training. The opponent's template mapping may use permitted signals and
history. The opponent does not learn during training. All algorithms use
the same allowed observation, action set, and number of interactions.
This does not make the environment fully observable; DDQN is an approximate
policy under partial observability, not a guaranteed optimal algorithm.

Each learner's observation contains normalized severity, public CVE count,
perceived value, permitted lagged enemy allocations, own previous allocation,
visibility flags, budget ratio, failure and own switching cost. No hidden
EPSS-derived values are passed to a player denied EPSS. The own reward can
still carry indirect information, as in the original model.

The data split is chronological (60% train, 20% validation, 20% test by
default). Training never visits validation/test days. All models are frozen
during primary evaluation: no epsilon exploration, no weight updates.
Uniform random tie breaking and fixed stochastic policies remain randomized.
One evaluation decision per day is the default. Training with more than one
decision per day is simulated feedback under a fixed daily risk vector,
not actual observed attacks; it can introduce a training/deployment cadence
mismatch. Compare training budgets 1/5/20 and consider a matched cadence
sensitivity. All evaluation histories start cold. Expected metrics integrate
the two sampled policies' action probabilities, conditional on their actual
past; sampled allocations update history. Realized outcomes are also saved.

## Experiment protocol

First run validation, then freeze all design and parameter choices before
touching the held-out test period.

```powershell
python -m weis_blotto run --data data/2025.csv --config configs/pilot.json --phase validation --output results/pilot_validation
python -m weis_blotto analyze --input results/pilot_validation/daily.csv --output results/pilot_validation/analysis
```

Then run the primary experiment. The main configuration contains 10 seeds,
four information regimes, three defense budgets (15, 20, 25 versus
attacker budget 20), and two defender switching-cost levels (0 and 0.05).

```powershell
python -m weis_blotto run --data data/2025.csv --config configs/main.json --phase test --output results/main
python -m weis_blotto analyze --input results/main/daily.csv --output results/main/analysis --samples 2000 --block 14
```

Alternatively use the longer dataset with the two-year preset (2025 train,
Jan-Apr 2026 validation, May onward 2026 test):

```powershell
python -m weis_blotto run --data data/2025_2026.csv --config configs/two_years.json --phase validation --output results/two_year_validation
python -m weis_blotto run --data data/2025_2026.csv --config configs/two_years.json --phase test --output results/two_year_test
python -m weis_blotto analyze --input results/two_year_test/daily.csv --output results/two_year_test/analysis --samples 2000 --block 14
```

Additional supported configuration files:

- `sensitivity.json`: learning feedback budget 1/5/20 interactions per day.
- `history.json`: all eight regimes, including attacker history.
- `robustness.json`: field count, failure probability and switching cost
  Cartesian sensitivity grid (large; run pilot first).

Each configuration can be used with the same CLI. To assess learning rate,
epsilon, alpha, per-day gamma, hidden width, or evaluation cadence, copy the
pilot JSON and change one key at a time (all accepted keys and defaults are
in `experiment.py`). Use separate output folders. For a defensible
sensitivity study, predeclare factor levels and report all outcomes, not
only improved instances. Do not tune on test.
Runs save completed per-configuration/per-seed case files atomically and can
resume with the same manifest and command. Runtime depends on date count,
number of seeds, configuration grid, LP solve count, and hardware; do not
start the large robustness grid before measuring the pilot runtime.

## Output files

- `daily.csv`: one record per case, date, seed and policy match with expected
  and realized metrics, net/gross utility, stage gaps, action frequencies,
  reallocation, HHI and policy timing.
- `manifest.json`: configuration, data/code hashes and dependency versions.
- `split_n*.json`: exact train, validation and test dates.
- `cases/`: resumable raw case files plus learner training timings.
- `models/`: optional frozen learner parameters, not optimizer resume states.
- `analysis/summary.csv`: per-configuration estimates and 95% paired
  seed-trajectory / moving calendar-block bootstrap intervals.
- `analysis/cross_policy.csv`: explicit DQN–DQN, DQN–oracle, oracle–DQN,
  and oracle–oracle contrasts as well as controlled learner comparisons.
- `analysis/information_value.csv`: paired normalized cost avoided by EPSS
  and history, their joint value, and interaction contrast; positive
  defender-cost differences mean information is beneficial in that case.
- `analysis/budget_value.csv`: marginal avoided defender cost per additional
  budget unit with the fixed mixed attacker, not a market price.
- `analysis/monthly.csv`, `epss_versions.csv`, `action_frequencies.csv`:
  monthly and model-version results, plus frequency/concentration evidence.
- `analysis/policy_comparison.png`, `temporal_cost.png`: plots of one
  explicitly identified configuration; not pooled across heterogeneous cases.

Bootstrap resampling is paired across conditions, clusters repeated
decisions by date and resamples whole seed trajectories. A moving block
handles short-term dependence. Intervals are conditional on each
configuration and the chosen data period; they are not proof of
generalization to all configurations or organizations. Check sensitivity to
block lengths 7, 14 and 28 where enough dates exist. Report effect sizes
and interval widths; many simultaneous comparisons are exploratory unless
a multiple-testing correction or prespecified contrasts are used. Do not
treat the number of seeds times days times decisions as independent samples.

The stage exploitability gap is a restricted one-stage unilateral deviation
metric (the sum of each player's best-response improvement), not exploitability
in the real world or the full dynamic game.

## Paper checklist

1. Establish data lineage and acknowledge retrospective NVD limitations;
   use independently archived snapshots for a strict as-of claim.
2. Declare primary economic contrasts (defender cost reduction and
   break-even information price) before evaluating held-out dates.
3. Report all four main cross-policy outcomes in absolute units, with
   uncertainty; do not infer advantage solely from learned-versus-learned.
4. Quantify EPSS and history separately using the full defender factorial.
5. Compare DDQN with an equally expressive gamma-zero learner and classical
   baselines. If gamma-zero wins, retain that finding.
6. Include low feedback, action concentration, risk aggregation, EPSS
   version, and switching-cost robustness.
7. Do not describe standard DDQN or LP alone as a new algorithm. The
   possible contribution is the information/capacity/adjustment-cost
   trade-off and a credible matched evaluation.
8. Treat the field risk index, fixed budgets, ties, failure model, public
   roster, and heuristic restriction as assumptions, not operational facts.

## Parallel CPU execution (v1.1)

Pass `--workers N` to the run subcommand. Each process runs an independent
parameter/seed group and evaluates all information regimes in that group
together, preserving the shared reference-attacker checkpoint. No worker
writes another worker's case. A single-process default is retained; start
with four workers on an eight-core shared Linux server and follow applicable
resource limits.

```bash
python -m weis_blotto run --data data/2025_2026.csv --config configs/two_years.json --phase validation --output results/two_year_validation --workers 4
python -m weis_blotto run --data data/2025_2026.csv --config configs/two_years.json --phase test --output results/two_year_test --workers 4
```

Per-case wall time and group-level progress/estimated remaining time are
printed. Native math thread pools are limited to one thread per process.
The multiprocessing implementation uses spawn. The worker count is not
a scientific treatment: it can be changed when resuming the same output,
and is separately recorded in `execution.jsonl`. A directory lock prevents
two simultaneous runs from writing the same result directory. On an
interrupt, complete case CSVs remain intact; repeat the command to resume.
Partially written files are replaced on retry. Do not mix outputs from
different versions of the code; use a new result directory if the scientific
manifest differs.

Use a single worker for a CUDA configuration. Multiple CUDA processes are
deliberately rejected rather than silently competing for one accelerator.
Small neural networks and per-decision LP work may benefit more from CPU
parallelism than from GPU offloading. Timing depends on concurrent load and
worker count; use the same execution conditions for runtime claims.

## Analysis update (v1.1.1)

The EPSS archive header includes both model version and daily score timestamp.
The version summary now groups by the model identifier alone and reports the
number of dates and seeds. The new `information_capacity.csv` table pairs
each lower-budget EPSS-visible policy with the corresponding higher-budget
EPSS-hidden policy, holding the fixed mixed attacker and history condition
constant. A positive difference favors the informed lower-budget defender.
These are normalized model costs, not monetary values.

Recompute just these two tables from previously completed daily results,
without repeating the simulation or all bootstrap summaries:

```bash
python -m weis_blotto analyze --input results/validation/daily.csv --output results/validation/analysis --samples 2000 --block 14 --additions-only
```

Full analysis also generates these tables and now reports bootstrap progress.

Two optional **validation-only** follow-ups use the same 2025 training and
Jan–Apr 2026 validation split as `two_years.json`:

- `validation_followup.json`: at equal budgets, compare 1 vs 10 training
  interactions per day and additional defensive policies against both the
  fixed mixed attacker and the same frozen reference DQN attacker.
- `validation_discount.json`: change the daily discount to 0.5 while
  retaining the fixed mixed opponent; compare with the 0.9 daily-discount
  results in the corresponding follow-up cells. Retain all comparisons,
  even where the simpler baselines prevail. Only the DQN has a nonzero
  discount; neural bandit and classical baselines are controls.

Use new output directories for new configuration/code hashes. These
follow-ups are exploratory validation, not held-out test results. Freeze
the final primary policies and contrasts before the first test replay.

## External outcome audit and evaluation (v1.2.0)

This extension leaves the original EPSS-weighted training objective and frozen
policy decisions unchanged. An opt-in flag, `save_field_exposure`, records the
conditional expected simulated loss probability per pseudonymous field. The
separate offline evaluator joins those probabilities to future CISA KEV
listings, never providing the labels to the training/evaluation policy.

Use the original data file and NVD cache (verified against its preparation
manifest). Download and preserve the official KEV catalog snapshot:

```bash
mkdir -p cache/kev
curl -fL --retry 3 https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json -o cache/kev/known_exploited_vulnerabilities.json
```

On validation only:

```bash
python -m weis_blotto.kev prepare --data data/2025_2026.csv --cache cache --catalog cache/kev/known_exploited_vulnerabilities.json --config configs/validation_kev.json --phase validation --horizon 30 --output results/kev_validation_labels
python -u -m weis_blotto run --data data/2025_2026.csv --config configs/validation_kev.json --phase validation --output results/validation_kev --workers 4
python -u -m weis_blotto.kev score --run results/validation_kev --labels results/kev_validation_labels --output results/validation_kev/external --samples 2000 --block 30
```

First inspect `coverage.json`. The external endpoint is the fractional vendor
count of CVEs in the original previous-30-day publication window that are
listed in KEV on the decision date or over the following 29 days. Only
full-horizon dates within the specified phase are labeled (the 2026 validation
decision cohort ends April 1 to keep outcomes no later than April 30).
The same fixed public roster and original hashed vendors are retained.

The KEV score is the ratio of summed expected exposure-weighted event mass
to summed event mass over calendar dates and seeds, not the unweighted
average of daily normalized KEV scores. Zero-event dates contribute zero
denominator and numerator, and remain in the paired calendar bootstrap.
Undefined scores/intervals are recorded as missing; report coverage and
valid bootstrap counts. Overlapping future horizons can repeatedly count
the same CVE. Thus distinct CVE counts, not daily rows or seeds, indicate
the number of underlying vulnerability identities (not necessarily independent events). The block
bootstrap is conditional on the observed calendar and does not establish
independent real-world exploitation events. Sparse KEV evidence is exploratory.
KEV listing date is not exploitation date, and unlisted CVEs are not known
negatives; retrospective NVD metadata and catalog revisions remain caveats.
No monetary loss or realized attack prevention is measured.

The `cvss` metric is a secondary severity-only exposure control, not an
independent observed outcome. `external_contrasts.csv` reports equal-budget
information contrasts as well as 20 vs 35 capacity contrasts, with positive
differences favoring EPSS visibility. It does not add switching costs to KEV
or CVSS exposure, since their units cannot be identified with the original
normalized utility. Use separate new output directories after the version
change. Do not use the test phase until the primary hypotheses and
configuration are frozen.

## Held-out evaluation protocol (v1.2.1)

See [FINAL_PROTOCOL.md](FINAL_PROTOCOL.md) for the frozen test design and
primary contrast. The held-out simulation still ends December 26. For
the preserved KEV snapshot released December 23, use the new
`--outcome-cutoff 2026-12-23` option so all 30-day outcome horizons end
within the snapshot-supported period. This changes only the offline
labeling cohort, not the policy training split, primary simulation, or
original data. All test configurations are separate files/output folders.
