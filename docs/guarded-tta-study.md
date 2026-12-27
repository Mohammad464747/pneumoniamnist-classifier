# Source-guarded prediction averaging

The second experiment aims to increase pneumonia sensitivity on HWCMC, preserve BDCXR sensitivity and preserve specificity on all three cohorts. The reported external targets use strict observed comparisons with the reference. Meeting a point-estimate target does not establish statistical non-inferiority.

## Source-only selection

Both frozen reference models were scored on the original image and fixed variants. Variants apply gamma changes, mild contrast compression, a one-pixel centered crop, or horizontal reflection. Configurations average auxiliary logits and combine them with each model's original logit. The same 0.50 decision threshold applies to the final score.

Selection used 516 eligible PneumoniaMNIST validation images and four source stress views for each. It evaluated 24 configurations per model. A 1 percentage point source guard applied to clean sensitivity and specificity and to mean stress sensitivity and specificity. Among candidates that passed, priority was the highest worst-view sensitivity, then mean stress balanced accuracy, clean balanced accuracy and the smaller blend. The protocol was frozen before opening the three external cohorts.

- **Logistic regression.** Auxiliary weight 30%, averaged over mirror. The configuration passed the source guard. 13 configurations passed that guard for this model.
- **Small CNN.** Auxiliary weight 15%, averaged over brighten, darken. The configuration passed the source guard. 8 configurations passed that guard for this model.

## Results on the same external inputs

| Cohort | Model | Sensitivity ref. → prior → second | Specificity ref. → prior → second |
| --- | --- | ---: | ---: |
| HWCMC | Logistic regression | 56.60% → 66.27% → 61.33% | 63.81% → 55.61% → 57.05% |
| HWCMC | Small CNN | 44.00% → 58.90% → 44.57% | 68.62% → 66.56% → 68.49% |
| BDCXR | Logistic regression | 84.06% → 71.06% → 88.73% | 38.98% → 41.59% → 28.18% |
| BDCXR | Small CNN | 86.54% → 57.00% → 86.83% | 35.80% → 57.61% → 35.34% |
| NPA | Logistic regression | — | 20.00% → 29.60% → 12.80% |
| NPA | Small CNN | — | 9.60% → 17.60% → 9.60% |

Prior refers to the source-only local-contrast retraining experiment. NPA contributes 125 normal newborn controls. Sensitivity cannot be calculated for that cohort.

| Cohort | Model | Sensitivity change (95% paired CI) | Specificity change (95% paired CI) |
| --- | --- | ---: | ---: |
| HWCMC | Logistic regression | +4.73 pp (+3.83 pp to +5.66 pp) | -6.77 pp (-7.99 pp to -5.63 pp) |
| HWCMC | Small CNN | +0.57 pp (+0.33 pp to +0.84 pp) | -0.13 pp (-0.31 pp to +0.00 pp) |
| BDCXR | Logistic regression | +4.67 pp (+3.79 pp to +5.60 pp) | -10.80 pp (-12.95 pp to -8.64 pp) |
| BDCXR | Small CNN | +0.29 pp (+0.13 pp to +0.55 pp) | -0.45 pp (-0.91 pp to -0.11 pp) |
| NPA | Logistic regression | — | -7.20 pp (-12.80 pp to -2.40 pp) |
| NPA | Small CNN | — | +0.00 pp (+0.00 pp to +0.00 pp) |

## Success criteria

Neither configuration met all three point-estimate targets on the observed cohorts.

| Model | HWCMC sensitivity grew | BDCXR sensitivity preserved | Specificity preserved on all three |
| --- | --- | --- | --- |
| Logistic regression | Yes | Yes | No |
| Small CNN | Yes | Yes | No |

The CNN gained 19 correct pneumonia decisions on HWCMC and seven on BDCXR. It added three false alerts on HWCMC and four on BDCXR. All NPA CNN decisions stayed the same. The logistic configuration gained more sensitivity but lost normal-image specificity in all three cohorts. Neither candidate replaces the browser reference.

Paired intervals use 2,000 image resamples within each class. The external sites were previously characterized and have been reused to evaluate the frozen method. Confirmation requires an untouched cohort, and intervals do not account for patient clustering.

## Reproduce

```bash
python guarded_tta_study.py develop --freeze results/guarded_tta_freeze.json
python guarded_tta_study.py evaluate --freeze docs/evidence/guarded_tta_freeze.json --hwcmc /path/to/HWCMC.rar --bdcxr /path/to/BDCXR.zip --npa /path/to/Normal.rar --output results/guarded_tta_replay.json
```

[Frozen configuration](evidence/guarded_tta_freeze.json) · [Aggregate results](evidence/guarded_tta_results.json) · [Prior transfer experiment](source-contrast-study.md) · [Updated PDF](report.pdf)

The [CNN threshold follow-up](cnn-threshold-study.md) holds its averaging configuration fixed and changes only the validation-selected cutoff.
