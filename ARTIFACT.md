# Artifact and reproduction guide

## 1. Scope and provenance

This publication branch preserves the `weis2027/` subtree from development commit `577d4c9dc4eee6937f0ba1dcd0bd27968830acd1`. Its source, protocol and configuration files are unchanged. The older notebooks and datasets outside that subtree belong to the legacy development workflow and are not part of this artifact's working tree.

The numerical summaries were collected from completed experiments. The artifact includes selected manifests, aggregate analysis outputs, figures, a derived daily-data excerpt and the original reviewer and game-theory archives. It is not a complete archive of all intermediate data, checkpoints or logs.

## 2. Experiment design

The frozen protocol covers 725 daily decisions from 2025-01-01 through 2026-12-26:

| Split | Dates (inclusive) | Days |
|---|---|---:|
| Training | 2025-01-01 – 2025-12-31 | 365 |
| Validation | 2026-01-01 – 2026-04-30 | 120 |
| Held-out test | 2026-05-01 – 2026-12-26 | 240 |

The held-out comparison uses 20 seeds, fixed trained policies and cold-start histories. The main comparison uses a mixed attacker (budget 20) and DQN defender, 10 fields, failure parameter 0.1 and reallocation parameters 0 and 0.05. Costs are normalized modeled losses plus reallocation costs, with vulnerability risk constructed using EPSS and CVSS.

The contrast is uninformed-defender cost minus informed-defender cost, with positive values favoring informed defense. The primary comparison is informed budget 20 (R0) against uninformed budget 35 (R2). The equal-budget comparison is secondary. Refer to the [frozen protocol](weis2027/FINAL_PROTOCOL.md) for all specifications and inference procedures.

| Test comparison | Difference | 95% interval |
|---|---:|---|
| R2 budget 35 – R0 budget 20 (primary) | -0.019688 | [-0.056371, 0.006590] |
| R2 budget 20 – R0 budget 20 | 0.149731 | [0.112971, 0.177265] |
| R2 budget 25 – R0 budget 20 | 0.083045 | [0.041533, 0.113790] |

The primary comparison does not establish that EPSS substitutes for the additional budget of 15. Other tested budgets and alternative risk aggregation or hypothetical weights are sensitivity analyses, not a basis for a universal substitution claim.

## 3. Released outputs

All paths in this table are relative to the repository root.

| File | Contents |
|---|---|
| `artifact/results/held_out_test_summaries.zip` | Held-out core, capacity and robustness analysis, manifests, KEV coverage and contrasts |
| `artifact/results/validation_summaries.zip` | Validation summaries and manifests |
| `artifact/results/game_theory_results.tar.gz` | Original stage and double-oracle results, cross-policy and information analyses |
| `weis2027/reviewer_results.tar.gz` | Original reviewer sensitivities and full-policy replay audit |
| `artifact/results/publication_figures_and_tables.zip` | Publication figures, plotting data, scripts and LaTeX tables |
| `artifact/results/primary_daily.csv.gz` | Derived excerpt of the core daily audit: three model conditions, 20 seeds × 240 days each, 14,400 rows; selected columns only |
| `artifact/results/capacity_contrasts.csv` | Validation and test capacity contrasts (selected budgets) |
| `artifact/results/core_audit_summary.txt` | Recorded independent consistency check of the original core audit, including post hoc block-length sensitivities |
| `weis2027/data/2025_2026.csv` | Frozen historical input, 725 days × 30 fields (21,750 rows) |
| `artifact/data/2025_2026.manifest.json` | Frozen data manifest |

The excerpt is not a complete raw simulation log. The included verification script checks the released point estimates and cost identity, but does not recreate the full bootstrap inference or retrain agents. The published intervals are recorded in the supplied summaries.

Check the included files:

```bash
(cd artifact && sha256sum -c SHA256SUMS)
python artifact/verify_primary.py
sha256sum weis2027/reviewer_results.tar.gz
```

Expected SHA-256 of reviewer archive: `6411498868241c64da53eb43e4eb9920ed59b044c2bd90f7e72fe47f3cf70a67`.

## 4. Setup and rerun

The [research source README](weis2027/README.md) contains detailed development commands, including historical workflows; the frozen protocol takes precedence for the paper's comparisons. Follow the root README for the synthetic smoke run.

The recorded held-out core run used Python 3.12.3, NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1 and PyTorch 2.16.0+cu132 (see the archived run manifest). Its original source commit was `b2aab403fff780dba7dc41ed545f3ba6bfad0833`. GPU/runtime and dependency differences can affect exact runs.

### Verify the frozen historical input

The [original CSV](weis2027/data/2025_2026.csv) is already in the location used
by the experiment commands. From the repository root, compare its bytes
with the top-level `sha256` in the [manifest](artifact/data/2025_2026.manifest.json).
This check uses only the Python standard library and runs offline.

```bash
python3 - <<'PYTHON'
import hashlib
import json
from pathlib import Path

path = Path("weis2027/data/2025_2026.csv")
manifest = json.loads(Path("artifact/data/2025_2026.manifest.json").read_text())
actual = hashlib.sha256(path.read_bytes()).hexdigest()
if actual != manifest["sha256"]:
    raise SystemExit(f"SHA-256 mismatch for {path}: {actual}")
print(f"{path} OK ({actual})")
PYTHON
```

Expected SHA-256 is `8380a32f6469a2b0b40840049250a52ee5385edcb53bcf8b13cfbaf318868aa7`.
If verification fails, restore the CSV from the cited commit before proceeding.
After verification, activate the environment described in the root README
and place a copy of the manifest alongside the input for the following commands.

```bash
cd weis2027
cp ../artifact/data/2025_2026.manifest.json data/
```

### Optional rebuild from external sources

The preparation pipeline can create a **new** historical dataset from available sources:

```bash
python -m weis_blotto prepare --start 2025-01-01 --end 2026-12-26 --window 30 --top 30 --cache cache --output data/rebuilt_2025_2026.csv
```

This does not guarantee identity with the original snapshot. Do not overwrite that snapshot.

### Main held-out run

With the original input and environment set up, from `weis2027/`:

```bash
python -u -m weis_blotto run --data data/2025_2026.csv --config configs/test_core.json --phase test --output results/test_core --workers 4
python -u -m weis_blotto analyze --input results/test_core/daily.csv --output results/test_core/analysis --samples 2000 --block 14
```

See the experiment configurations for validation, capacity, robustness and game-information comparisons. Full experiments require substantial compute and the original input.

### Game-theory and reviewer audits

```bash
python -m weis_blotto.game_theory_audit self-test
python -m weis_blotto.game_theory_audit stage --data data/2025_2026.csv --output results/game_stage --workers 4
python -m weis_blotto.game_theory_audit stage --data data/2025_2026.csv --output results/game_double_oracle --stride 7 --double-oracle --workers 4
python -u -m weis_blotto run --data data/2025_2026.csv --config configs/test_game_cross.json --phase test --output results/game_cross --workers 4
python -u reviewer_suite.py run --workers 4
```

The reviewer suite requires the completed cross-policy run's raw daily outputs for its replay component; the aggregate archive alone is not sufficient. The optional conservative NVD subset was attempted but produced no eligible records at the first day of the specified window, so no successful conservative-subset result is reported.

## 5. Interpretation and limitations

- Historical EPSS values do not eliminate retrospective metadata issues: the NVD catalog used in preparation is not a verified point-in-time archive for each individual decision day. The original source caches are not bundled.
- CISA KEV future listing is an external proxy, not a record of compromises in the simulated systems. The released coverage reports 22 of 30 distinct CVEs in the tested coverage set; this does not validate real-world causal effectiveness.
- Restricted policy-game equilibria do not establish equilibria over the full dynamic allocation space. Stage-game double-oracle certificates and conditional replay gaps have different scope. The double-oracle stage audit certified 196 of 210 instances at tolerance; the remaining 14 have intervals rather than a convergence claim.
- The full-policy replay audit evaluates conditional counterfactuals under specified privileged information, not unrestricted equilibrium of the complete dynamic game.
- Changes in risk inputs, modeling assumptions or deployment constraints can change the relative rankings.
- The bundled CSV fixes the historical input for reruns. Without the original source snapshots and complete raw runs, reviewers cannot independently reconstruct every preprocessing step or check every simulated trajectory against the original logs.

## 6. Citation and rights

Use the immutable commit URL of the artifact version cited. No new software license or manuscript authorship declaration is established by this packaging commit. Source data remain subject to their respective providers' terms. For anonymous review, follow the venue's rules and avoid an identifying GitHub permalink.
