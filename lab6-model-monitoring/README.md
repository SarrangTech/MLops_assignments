# Lab 6 - Model Monitoring: Drift Detection and Performance Tracking on a Live Data Stream

A production monitoring system for a classifier, built around the
part of MLOps that starts after deployment: is the data still what
the model was trained on, and is the model still performing? The
project trains a model on the first part of a two-and-a-half-year
electricity market stream, freezes a reference profile of "normal",
then replays the remaining 22,656 records in chronological monthly
batches, scoring every batch for data drift, prediction drift and
performance decay, with explicit alert rules and a retraining
recommendation rule. On this dataset (ELEC2, a benchmark famous for
real concept drift) the monitor watches the model degrade in real
time: 9 of 15 production batches come back CRITICAL and the
retraining rule fires at batch 1.

## Which course lab this implements, and what was changed

The course monitoring lab (Evidently AI, Session 5 lab of the week)
builds a drift report for a toy model: one reference dataset, one
current dataset, one HTML report, no alerting and no follow-through.
This submission keeps the lab's core concept - compare production
data against a reference and quantify drift - and rebuilds
everything around it:

| Course lab element | What this project does instead |
|---|---|
| One static reference-vs-current comparison | A chronological replay of 15 production batches against a frozen reference profile, producing a full monitoring ledger |
| Drift reported by a library call | The drift statistics (PSI on reference decile bins, KS test, categorical PSI) are implemented and unit-tested directly in `src/drift.py`; Evidently is run as an independent cross-check (below) |
| No performance tracking | Every batch is also scored for accuracy, ROC AUC and log loss against its (delayed) labels, and the AUC drop versus the reference window is tracked |
| No thresholds or actions | Documented alert rules (STABLE / WARNING / CRITICAL with reasons per batch) and a retraining rule: two consecutive CRITICAL batches latch a retraining recommendation |
| Report as a one-off notebook artefact | The replay is a CLI (`python -m src.run_monitoring`) that writes a CSV/JSON ledger, a Markdown summary and SVG charts, and runs in CI on every push |

Cross-check: `scripts/evidently_check.py` runs Evidently's data
drift preset on the same reference window versus the final
production batch. Evidently independently reports dataset drift
(5 of 7 columns drifted), agreeing with this project's engine,
which flags 3 of 7 features at PSI >= 0.25 on that batch with
different per-test thresholds. Evidently is an optional dependency
(`requirements-optional.txt`); the pipeline itself does not need it.

## Setup (nothing pre-installed beyond Python)

Requires Python 3.11 or 3.12.

```bash
cd lab6-model-monitoring
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Pinned versions that matter: scikit-learn 1.5.2, pandas 2.2.3,
numpy 1.26.4, scipy 1.14.1, matplotlib 3.9.2, pytest 8.3.4. No
network is needed: the dataset ships in the repo as a pinned
snapshot (`data/electricity.csv`, 45,312 rows, taken from OpenML
'electricity' version 1 on 2026-12-03; its sha256 is recorded in
the model card on every training run). If the snapshot file is
deleted, training falls back to downloading from OpenML.

## Run it

```bash
python -m src.train            # fit, select, build the reference profile
python -m src.run_monitoring   # replay the production stream, write reports/
python -m pytest -q            # 13 tests
```

Optional: `pip install -r requirements-optional.txt` then
`python scripts/evidently_check.py` for the Evidently cross-check.

## What a successful run looks like

Training compares three candidates on the validation window and
selects on ROC AUC (actual output, `sample_output/train.log`):

```
candidate logistic_regression: validation ROC AUC 0.8939
candidate random_forest: validation ROC AUC 0.8034
candidate hist_gradient_boosting: validation ROC AUC 0.8220
selected on validation: logistic_regression
reference window metrics: {'roc_auc': 0.8124, 'accuracy': 0.7271, 'log_loss': 1.1526}
```

The monitoring replay prints one line per batch (actual output,
`sample_output/monitoring.log`) and finishes with
`retraining recommended: True`:

```
batch  0: CRITICAL AUC 0.5819 (drop +0.2305) drifted 43% pred PSI 0.132
batch  1: CRITICAL AUC 0.8144 (drop -0.0020) drifted 71% pred PSI 0.186
...
batch  9: STABLE   AUC 0.8125 (drop -0.0001) drifted 29% pred PSI 0.199
...
batch 14: WARNING  AUC 0.8106 (drop +0.0018) drifted 43% pred PSI 0.678
```

Across the 15 batches: 9 CRITICAL, 5 WARNING, 1 STABLE. The full
ledger, the summary with per-batch alert reasons, and the charts
are in `sample_output/` (ledger CSV/JSON, `summary.md`,
`charts/*.svg`, `evidently_summary.json`, `model_card.json`).

## How it works

```
lab6-model-monitoring/
  data/       electricity.csv (pinned snapshot, 45,312 rows)
  src/
    features.py     the feature contract (7 features, target, and why
                    'date' is the time axis, never a feature)
    data.py         snapshot loading, stable time sort, chronological
                    32/8/10/50 fit/validation/reference/production split
    drift.py        PSI (numeric + categorical), KS test, verdicts
    monitoring.py   reference profile, per-batch evaluation, alert
                    rules, retraining rule
    train.py        candidate comparison, validation selection, refit,
                    reference profile + model card
    run_monitoring.py  the replay CLI: ledger, summary, charts
    charts.py       SVG charts (matplotlib)
  scripts/
    evidently_check.py  optional Evidently cross-check
  tests/      drift statistics, split integrity, monitoring behaviour
  artifacts/  model.joblib + model_card.json (generated, gitignored)
  reports/    monitoring outputs (generated, gitignored)
  sample_output/  captured outputs of a real run
```

Design decisions worth noting:

- **Chronological everything.** The split is never shuffled, and
  model selection uses a validation window inside the training
  period. A monitoring system judged on shuffled data would be
  lying about the future it claims to predict.
- **The reference profile is part of the model artefact.** The
  model card stores the reference decile bins, proportions, a
  1-in-10 reference sample for the KS test, the reference
  prediction distribution and the reference performance, so the
  monitor and the model can never drift out of sync version-wise.
- **Thresholds are stated, not tuned to the result.** PSI bands
  (0.10 / 0.25) are the standard industry rules of thumb; the AUC
  drop floors (0.02 / 0.05) and the two-consecutive-CRITICAL
  retraining rule are declared in `src/monitoring.py` and repeated
  in the model card. On ELEC2 they fire early and often, which is
  the dataset's known behaviour: the price-direction relationship
  genuinely flips regimes (batch 0's AUC of 0.5819 against a
  reference of 0.8124 is the dataset, not a bug - the same engine
  scores the reference window itself as STABLE with zero drop, and
  that is covered by a test).
- **Drift is a finding, not a failure.** The replay exits 0 even
  when batches are CRITICAL; `--fail-on-retraining` exists for
  schedulers that want the retraining recommendation as an exit
  code.

## Tests and CI

13 tests cover the PSI/KS statistics on known distributions, the
chronological split and batching, the reference batch scoring
STABLE, an artificially shifted batch being flagged, and the
retraining rule's latching behaviour. GitHub Actions
(`.github/workflows/lab6-ci.yml` in the repo root) lints with ruff
and runs the tests on Python 3.11 and 3.12, then runs the full
pipeline - train, replay - and asserts the monitor actually
detected drift during the replay, on every push to this folder.
