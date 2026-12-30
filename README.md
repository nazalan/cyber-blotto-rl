# Dynamic resource allocation in cyber defense

A research artifact for a dynamic Colonel Blotto model of cyber defense with reinforcement learning, finite resource budgets, changing vulnerability risk and partial information.

The repository accompanies research prepared for WEIS 2027. This branch is a standalone publication snapshot of the research code and available analysis outputs; it does not represent an accepted publication.

## Repository contents

| Component | Description |
|---|---|
| [Research code and experiment configurations](weis2027/) | Simulator, allocation policies, DQN, analysis and game-theoretic audits |
| [Frozen experimental protocol](weis2027/FINAL_PROTOCOL.md) | Data splits, hypotheses, test procedure and estimands |
| [Artifact and reproduction guide](ARTIFACT.md) | Setup, commands, provenance, scope and limitations |
| [Held-out test summaries](artifact/results/held_out_test_summaries.zip) | Test results, manifests and analysis tables |
| [Validation summaries](artifact/results/validation_summaries.zip) | Validation experiments and sensitivity analyses |
| [Game-theory results](artifact/results/game_theory_results.tar.gz) | Stage and cross-policy analyses |
| [Reviewer sensitivity results](weis2027/reviewer_results.tar.gz) | Sensitivity experiments and replay audit |
| [Publication figures and tables](artifact/results/publication_figures_and_tables.zip) | Figures, tables and plotting inputs |
| [Frozen historical input](weis2027/data/2025_2026.csv) | 21,750 rows covering 725 days, ready for the supplied configurations |
| [Dataset manifest](artifact/data/2025_2026.manifest.json) | Source provenance and frozen dataset digest |

## Main findings

In the held-out test (May–December 2026), at equal defensive budgets, hiding EPSS information increases the simulated defender cost: the paired mean difference is **0.1497** (95% interval [0.1130, 0.1773]). The pre-specified comparison of informed defense with budget 20 versus uninformed defense with budget 35 produces a difference of **-0.0197** (95% interval [-0.0564, 0.0066]); this does not establish substitution at budget 35. These are simulation results, not estimates of actual attack incidence or monetary losses.

![Validation and held-out cost contrasts by uninformed defensive budget](artifact/figures/fig02_capacity_contrasts.png)

## Quick start

### Verify the release without running simulations

Run these checks from the repository root with Python 3 and GNU sha256sum.
They verify the frozen input, check the archived files and recompute the
held-out point estimates from the released daily excerpt.

```bash
echo "8380a32f6469a2b0b40840049250a52ee5385edcb53bcf8b13cfbaf318868aa7  weis2027/data/2025_2026.csv" | sha256sum -c -
(cd artifact && sha256sum -c SHA256SUMS)
python3 artifact/verify_primary.py
```

The exact historical input is included. The release contains selected results
and omits the original source caches and complete raw simulation logs.
See the [artifact guide](ARTIFACT.md#4-setup-and-rerun) for the manifest check,
historical rerun instructions and runtime limitations.

### Optional synthetic smoke run

From the repository root, using a compatible Python environment:

```bash
cd weis2027
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m weis_blotto synthetic --output data/synthetic.csv --days 100
python -m weis_blotto run --data data/synthetic.csv --config configs/smoke.json --phase test --output results/smoke
python -m weis_blotto analyze --input results/smoke/daily.csv --output results/smoke/analysis --samples 200
```

## Citation

When citing the artifact, use an immutable GitHub commit permalink and cite the accompanying manuscript once its bibliographic details are finalized. For double-anonymous review, follow the venue's anonymization requirements rather than including an author-identifying repository URL.
