# Monitoring summary

Model: logistic_regression (reference ROC AUC 0.8124, accuracy 0.7271 on 4532 reference rows).

Batches replayed: 15 (22656 production rows).
STABLE: 1 | WARNING: 5 | CRITICAL: 9.
First non-stable batch: 0.
Retraining first recommended at batch: 1.

| batch | status | ROC AUC | AUC drop | drifted share | prediction PSI | retraining |
|---|---|---|---|---|---|---|
| 0 | CRITICAL | 0.5819 | 0.2305 | 0.43 | 0.1316 | no |
| 1 | CRITICAL | 0.8144 | -0.0020 | 0.71 | 0.1858 | YES |
| 2 | CRITICAL | 0.8499 | -0.0375 | 0.71 | 0.2982 | YES |
| 3 | CRITICAL | 0.7780 | 0.0344 | 0.57 | 0.4632 | YES |
| 4 | CRITICAL | 0.7566 | 0.0558 | 0.71 | 0.3348 | YES |
| 5 | CRITICAL | 0.7288 | 0.0836 | 0.71 | 1.8922 | YES |
| 6 | CRITICAL | 0.7247 | 0.0877 | 0.71 | 1.4895 | YES |
| 7 | CRITICAL | 0.6266 | 0.1858 | 0.57 | 0.2356 | YES |
| 8 | CRITICAL | 0.7598 | 0.0526 | 0.43 | 0.2182 | YES |
| 9 | STABLE | 0.8125 | -0.0001 | 0.29 | 0.1993 | YES |
| 10 | WARNING | 0.8645 | -0.0521 | 0.43 | 0.8829 | YES |
| 11 | WARNING | 0.9373 | -0.1249 | 0.29 | 1.3217 | YES |
| 12 | WARNING | 0.8979 | -0.0855 | 0.43 | 0.8238 | YES |
| 13 | WARNING | 0.8291 | -0.0167 | 0.43 | 0.5955 | YES |
| 14 | WARNING | 0.8106 | 0.0018 | 0.43 | 0.6783 | YES |

## Alert reasons

- Batch 0 (CRITICAL):
  - ROC AUC dropped 0.231 from the reference 0.812 (critical at 0.05)
  - 43% of features drifted (warning at 30%): nswdemand, nswprice, vicprice
- Batch 1 (CRITICAL):
  - 71% of features drifted (critical at 50%): nswdemand, nswprice, transfer, vicdemand, vicprice
- Batch 2 (CRITICAL):
  - 71% of features drifted (critical at 50%): nswdemand, nswprice, transfer, vicdemand, vicprice
  - prediction PSI 0.298 (warning at 0.25)
- Batch 3 (CRITICAL):
  - ROC AUC dropped 0.034 from the reference 0.812 (warning at 0.02)
  - 57% of features drifted (critical at 50%): nswdemand, nswprice, vicdemand, vicprice
  - prediction PSI 0.463 (warning at 0.25)
- Batch 4 (CRITICAL):
  - ROC AUC dropped 0.056 from the reference 0.812 (critical at 0.05)
  - 71% of features drifted (critical at 50%): nswdemand, nswprice, transfer, vicdemand, vicprice
  - prediction PSI 0.335 (warning at 0.25)
- Batch 5 (CRITICAL):
  - ROC AUC dropped 0.084 from the reference 0.812 (critical at 0.05)
  - 71% of features drifted (critical at 50%): nswdemand, nswprice, transfer, vicdemand, vicprice
  - prediction PSI 1.892 (warning at 0.25)
- Batch 6 (CRITICAL):
  - ROC AUC dropped 0.088 from the reference 0.812 (critical at 0.05)
  - 71% of features drifted (critical at 50%): nswdemand, nswprice, transfer, vicdemand, vicprice
  - prediction PSI 1.489 (warning at 0.25)
- Batch 7 (CRITICAL):
  - ROC AUC dropped 0.186 from the reference 0.812 (critical at 0.05)
  - 57% of features drifted (critical at 50%): nswdemand, nswprice, vicdemand, vicprice
- Batch 8 (CRITICAL):
  - ROC AUC dropped 0.053 from the reference 0.812 (critical at 0.05)
  - 43% of features drifted (warning at 30%): nswdemand, nswprice, vicprice
- Batch 10 (WARNING):
  - 43% of features drifted (warning at 30%): nswprice, vicdemand, vicprice
  - prediction PSI 0.883 (warning at 0.25)
- Batch 11 (WARNING):
  - prediction PSI 1.322 (warning at 0.25)
- Batch 12 (WARNING):
  - 43% of features drifted (warning at 30%): nswdemand, nswprice, vicprice
  - prediction PSI 0.824 (warning at 0.25)
- Batch 13 (WARNING):
  - 43% of features drifted (warning at 30%): nswdemand, nswprice, vicprice
  - prediction PSI 0.595 (warning at 0.25)
- Batch 14 (WARNING):
  - 43% of features drifted (warning at 30%): nswdemand, nswprice, vicprice
  - prediction PSI 0.678 (warning at 0.25)

Charts: charts/performance_timeline.svg, charts/drift_timeline.svg, charts/worst_batch_psi.svg.
