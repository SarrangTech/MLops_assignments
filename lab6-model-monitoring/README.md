# Lab 6 - Model Monitoring: Drift Detection and Performance Tracking on a Live Data Stream

[![Lab 6 CI](https://github.com/SarrangTech/MLops_assignments/actions/workflows/lab6-ci.yml/badge.svg)](https://github.com/SarrangTech/MLops_assignments/actions/workflows/lab6-ci.yml)

A production monitoring system for a deployed classifier. The system
trains a model on the first half of a two-and-a-half-year electricity
market stream (ELEC2, New South Wales, May 1996 to December 1998),
freezes a reference profile of the data and behaviour the model was
validated on, and then replays the remaining 22,656 records in
chronological batches, scoring every batch on three axes: data drift,
prediction drift, and performance decay. Every score is compared
against stated thresholds, each batch receives a status
(STABLE, WARNING, or CRITICAL) with recorded reasons, and a
retraining rule converts sustained critical behaviour into an
explicit recommendation.

This is the part of the ML lifecycle that begins after deployment,
and on this dataset it is not a formality: the stream contains real
concept drift, the model visibly degrades, and the monitor catches
it batch by batch.

## Results at a glance

| | |
|---|---|
| Model selected | Logistic regression (validation ROC AUC 0.8939, against random forest 0.8034 and gradient boosting 0.8220) |
| Reference window | 4,532 records; ROC AUC 0.8124, accuracy 0.7271 |
| Production replay | 15 chronological batches, 22,656 records |
| Batch outcomes | 9 CRITICAL, 5 WARNING, 1 STABLE |
| Worst batch | Batch 0: ROC AUC 0.5819 (drop 0.2305 against the reference) |
| Production ROC AUC | mean 0.7848, range 0.5819 to 0.9373 |
| Retraining rule | Fires at batch 1 (two consecutive CRITICAL batches) and stays latched |
| Independent cross-check | Evidently AI reports dataset drift on the final batch (5 of 7 columns), agreeing with this system's engine |

## Which course lab this implements, and what was changed

The course monitoring lab (Evidently AI, Session 5 lab of the week)
produces a drift report for a demonstration model: one reference
dataset, one current dataset, one report, no thresholds and no
consequence. This submission keeps the lab's core concept - compare
production data against a reference and quantify the drift - and
rebuilds the work around it to production standard:

| Course lab element | This project |
|---|---|
| One static reference-vs-current comparison | A chronological replay of 15 production batches against a frozen reference profile, producing a complete monitoring ledger |
| Drift numbers from a library call | The drift statistics (PSI on reference decile bins, the Kolmogorov-Smirnov test, categorical PSI) are implemented directly in `src/drift.py` and unit-tested on known distributions |
| No performance tracking | Every batch is scored for accuracy, ROC AUC and log loss against its labels, and the AUC drop against the reference window is tracked as a first-class signal |
| No thresholds, no actions | Documented alert rules with a reason recorded for every alert, and a retraining rule (two consecutive CRITICAL batches) |
| Notebook artefact | A CLI pipeline that runs end to end from a clean checkout, writes a CSV/JSON ledger, a Markdown summary and charts, and is exercised in CI on every push |
| Library treated as the deliverable | Evidently is retained as an independent cross-check (`scripts/evidently_check.py`, optional dependency), so two implementations of drift detection are compared on the same data |

## System overview

```
data/electricity.csv (pinned snapshot, 45,312 rows)
        |
        v
src/data.py      chronological split: fit 32% | validation 8% |
                 reference 10% | production 50%
        |
        v
src/train.py     3 candidates compared on validation -> winner
                 refitted -> reference profile built and stored
                 inside the model card (artifacts/)
        |
        v
src/run_monitoring.py   production window replayed in batches of
                 1,512 records (~31.5 days each)
        |
        v
src/monitoring.py  per batch: PSI + KS per feature, prediction PSI,
                 accuracy / ROC AUC / log loss, AUC drop, status
                 and reasons, retraining rule
        |
        v
reports/         monitoring_ledger.csv / .json, summary.md,
                 charts (performance and drift timelines, worst
                 batch feature PSI)
```

The reference profile is stored inside the model card, versioned
with the model it describes: reference decile bins and proportions
for every numeric feature, category proportions for the day of week,
a 1-in-10 reference sample for the KS test, the reference prediction
distribution, and the reference performance. A monitor and a model
can therefore never be deployed from different generations of the
reference data.

## Setup

Requires Python 3.11 or 3.12. Nothing else needs to be installed or
running.

```bash
cd lab6-model-monitoring
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Pinned versions: scikit-learn 1.5.2, pandas 2.2.3, numpy 1.26.4,
scipy 1.14.1, matplotlib 3.9.2, joblib 1.4.2, pytest 8.3.4.

No network access is required at any point. The dataset is vendored
as a pinned snapshot (`data/electricity.csv`, taken from OpenML
'electricity' version 1 on 2026-12-03); its SHA-256 checksum is
recorded in the model card on every training run so the exact
training data is always identifiable. If the snapshot file is
removed, the loader falls back to downloading the dataset from
OpenML.

## Usage

```bash
python -m src.train              # train, select, build reference profile
python -m src.run_monitoring     # replay the production stream
python -m pytest -q              # 13 tests
```

Optional cross-check (Evidently is not a pipeline dependency):

```bash
pip install -r requirements-optional.txt
python scripts/evidently_check.py
```

For schedulers, `python -m src.run_monitoring --fail-on-retraining`
exits with code 1 when the retraining rule has fired, so the
recommendation can page a human instead of sitting in a report. A
normal replay exits 0 even when batches are CRITICAL: drift is a
finding, not a pipeline failure.

## What a successful run looks like

Training output (full log in `sample_output/train.log`):

```
candidate logistic_regression: validation ROC AUC 0.8939
candidate random_forest: validation ROC AUC 0.8034
candidate hist_gradient_boosting: validation ROC AUC 0.8220
selected on validation: logistic_regression
reference window metrics: {'roc_auc': 0.8124, 'accuracy': 0.7271, 'log_loss': 1.1526}
```

Replay output, one line per batch (full log in
`sample_output/monitoring.log`):

```
batch  0: CRITICAL AUC 0.5819 (drop +0.2305) drifted 43% pred PSI 0.132
batch  1: CRITICAL AUC 0.8144 (drop -0.0020) drifted 71% pred PSI 0.186
...
batch  9: STABLE   AUC 0.8125 (drop -0.0001) drifted 29% pred PSI 0.199
...
batch 14: WARNING  AUC 0.8106 (drop +0.0018) drifted 43% pred PSI 0.678
retraining recommended: True
```

Captured outputs of a complete run are committed under
`sample_output/`: the ledger (CSV and JSON), the summary report,
the three charts, the Evidently summary, and the model card.

## Findings from the replay

The monitor's output on this stream, taken from
`sample_output/monitoring_ledger.json`:

- **The price features drift in every single batch.** `nswprice`
  and `vicprice` exceed the PSI significance threshold in 15 of 15
  batches, `nswdemand` in 12, `vicdemand` in 8, and `transfer` in 5.
  The two calendar features (`day`, `period`) never drift - the
  market changed, the clock did not. The largest KS statistic
  observed is 0.6214.
- **Performance degradation is real but not monotone.** Batch 0
  collapses to ROC AUC 0.5819; the production mean is 0.7848
  against a reference of 0.8124; and batches 10 to 13 score *above*
  the reference (up to 0.9373), a regime that happens to favour the
  model.
- **Drift and degradation are different signals, and the monitor
  keeps them separate.** In batches 2 and 10 to 13 the AUC is at or
  above the reference while prediction PSI is between 0.298 and
  1.322 - the model's outputs moved substantially even though its
  accuracy held. A performance-only monitor would call those
  batches healthy; a drift-only monitor could not say whether the
  drift mattered. Both are reported because operations needs both.
- **The retraining rule fires early and stays fired.** Two
  consecutive CRITICAL batches occur at batch 1, so the
  recommendation latches there and remains on for the rest of the
  replay - which is the correct operational reading of this stream:
  the 1996-97 model is never again the right model for the 1998
  market.

![Performance timeline](sample_output/charts/performance_timeline.svg)

![Drift timeline](sample_output/charts/drift_timeline.svg)

## Alert rules

All thresholds are declared in `src/monitoring.py` and repeated in
the model card. PSI bands are the standard industry rules of thumb
(below 0.10 no meaningful shift, 0.10 to 0.25 moderate, 0.25 and
above significant).

| Signal | WARNING | CRITICAL |
|---|---|---|
| ROC AUC drop vs reference | >= 0.02 | >= 0.05 |
| Share of features with PSI >= 0.25 | >= 30% | >= 50% |
| Prediction PSI | >= 0.25 | (contributes via the other rules) |

A batch's status is the highest level any rule reaches, and every
non-stable batch records the specific reasons in the ledger.
Retraining is recommended after two consecutive CRITICAL batches:
one bad month can be an anomaly, two in a row is a regime change.

**Response procedure when the recommendation fires:** stop promoting
the current model, retrain on a recent window, build a new reference
profile from the retrained model's validation window, run the old
and new models side by side on the next batch, and promote the new
model only if it beats the incumbent on that batch. The ledger is
the audit trail for each of those steps.

## Design decisions

- **Chronological everything.** The split is never shuffled, and
  model selection uses a validation window inside the training
  period. A monitoring system evaluated on shuffled data would be
  claiming knowledge of the future it is meant to predict. The
  source file's rounded date column contains small local
  disorderings, so loading applies a stable sort on the date:
  records sharing a timestamp keep their original relative order
  and the replay's time axis is monotonic.
- **The date is never a feature.** It is the time axis. Feeding it
  to the model would let the model memorise the calendar and would
  mask exactly the drift this system exists to detect.
- **Thresholds are stated, not fitted.** The alert thresholds were
  fixed before the replay was run and are not tuned to the results;
  on this dataset they fire early and often, which is the dataset's
  documented behaviour. The same engine scores the reference window
  itself as STABLE with zero drop, and that control case is covered
  by a test.
- **Statistics implemented, not imported.** PSI and KS are computed
  in `src/drift.py` (91 lines) so every number in the ledger
  can be traced to a formula and tested in isolation, and so the
  pipeline carries no heavy reporting dependency. Evidently's
  independent verdict on the same windows is kept in
  `sample_output/evidently_summary.json` for comparison.

## Assumptions and limitations

- **Labels arrive with a delay.** Performance metrics use each
  batch's true labels, the standard monitoring assumption when
  outcomes are observed after prediction (here, the realised price
  movement). In a deployment where labels never arrive, the drift
  and prediction signals still work; the performance axis would
  need a proxy.
- **The reference is fixed, not sliding.** The profile is the
  training-era window for the model's whole life, which is what
  makes degradation measurable. A sliding reference would adapt to
  drift and hide it. Re-baselining happens at retraining, not
  continuously.
- **PSI depends on binning.** Decile bins from the reference are
  used throughout; a feature whose reference distribution is
  heavily tied can produce fewer effective bins, which the
  implementation handles by deduplicating bin edges.
- **Probability calibration is weak.** The selected model's
  reference log loss (1.1526) is high relative to its AUC: it ranks
  well and calibrates poorly. The monitor tracks log loss per batch
  for this reason; recalibration would be part of the retraining
  response.

## Repository structure

```
lab6-model-monitoring/
  data/         electricity.csv (pinned snapshot, 45,312 rows)
  src/
    features.py       feature contract: 7 features, target, time axis
    data.py           snapshot loading, stable time sort, splits, batching
    drift.py          PSI (numeric and categorical), KS test, verdicts
    monitoring.py     reference profile, batch evaluation, alert rules,
                      retraining rule
    train.py          candidate comparison, selection, refit, model card
    run_monitoring.py replay CLI: ledger, summary, exit-code behaviour
    charts.py         SVG charts (matplotlib)
  scripts/
    evidently_check.py  optional Evidently cross-check
  tests/          13 tests: drift statistics, split integrity,
                  monitoring behaviour, retraining rule
  sample_output/  captured outputs of a complete run (logs, ledger,
                  summary, charts, Evidently summary, model card)
  artifacts/      generated model and model card (gitignored)
  reports/        generated monitoring outputs (gitignored)
```

Approximately 1,150 lines of Python across the source, scripts and
tests.

## Verification

The pipeline was verified at four levels, with identical headline
results at each: a development virtualenv; a clean copy of the
project installed fresh from `requirements.txt`; a fresh clone of
this repository at the final commit; and GitHub Actions. CI
(`.github/workflows/lab6-ci.yml`) lints with ruff, trains and runs
the 13 tests on Python 3.11 and 3.12, and runs the full monitoring
replay with an assertion step that fails the build if the monitor
detects no drift or the retraining rule never fires on this
known-drift stream. A weekly scheduled run repeats the check so a
silent breakage surfaces without waiting for the next push.
