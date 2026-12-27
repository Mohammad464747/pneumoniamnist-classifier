# CNN threshold selection with a source specificity guard

The CNN uses the same frozen weights and the same averaged prediction as in the preceding experiment. The averaged prediction combines the original logit with 15% weight on the mean of a brighter and darker view. Only the decision threshold was selected in this experiment.

## Selection on PneumoniaMNIST validation

The eligible source validation set comprised 135 normal and 381 pneumonia images. We searched a fixed 0.001 grid from 0 through 1, maximizing correctly detected pneumonia images under the condition that the number of correctly recognized normal images equal or exceed both the unaveraged reference and the averaged CNN at 0.50. Ties used the lowest threshold. The selected threshold was **0.488**. The rule and inputs were frozen before opening external data.

| Source validation configuration | Sensitivity | Specificity | Correct normal |
| --- | ---: | ---: | ---: |
| Original CNN at 0.50 | 97.11% | 93.33% | 126/135 |
| Averaged CNN at 0.50 | 97.11% | 93.33% | 126/135 |
| Averaged CNN at 0.488 | 97.11% | 93.33% | 126/135 |

## External evaluation on the same three cohorts

| Cohort | Configuration | Sensitivity | Specificity | False alerts |
| --- | --- | ---: | ---: | ---: |
| HWCMC | Original CNN at 0.50 | 44.00% | 68.62% | 719 |
| HWCMC | Averaged CNN at 0.50 | 44.57% | 68.49% | 722 |
| HWCMC | Averaged CNN at 0.488 | 45.05% | 67.79% | 738 |
| BDCXR | Original CNN at 0.50 | 86.54% | 35.80% | 565 |
| BDCXR | Averaged CNN at 0.50 | 86.83% | 35.34% | 569 |
| BDCXR | Averaged CNN at 0.488 | 87.17% | 35.11% | 571 |
| NPA | Original CNN at 0.50 | Unavailable | 9.60% | 113 |
| NPA | Averaged CNN at 0.50 | Unavailable | 9.60% | 113 |
| NPA | Averaged CNN at 0.488 | Unavailable | 8.80% | 114 |

NPA contains 125 normal newborn radiographs, so it supports specificity and false-alert counts only.

| Cohort | Change vs averaged 0.50 in sensitivity (paired 95% CI) | Change in specificity (paired 95% CI) |
| --- | ---: | ---: |
| HWCMC | +0.48 pp (+0.27 pp to +0.72 pp) | -0.70 pp (-1.05 pp to -0.35 pp) |
| BDCXR | +0.34 pp (+0.13 pp to +0.59 pp) | -0.23 pp (-0.57 pp to +0.00 pp) |
| NPA | — | -0.80 pp (-2.40 pp to +0.00 pp) |

The selected threshold did not meet all three observed targets relative to the averaged 0.50 configuration. It also fell short of at least one target relative to the original reference.

The strict external criterion requires increased HWCMC sensitivity, no reduction in BDCXR sensitivity, and no reduction in specificity on any of the three cohorts. The uncertainty intervals use 2,000 paired image-level bootstrap resamples. Reused external cohorts do not provide fresh confirmation, and no external results entered the cutoff search.

## Reproduce

```bash
python cnn_threshold_study.py develop --freeze results/cnn_threshold_freeze.json
python cnn_threshold_study.py evaluate --freeze docs/evidence/cnn_threshold_freeze.json --hwcmc /path/to/HWCMC.rar --bdcxr /path/to/BDCXR.zip --npa /path/to/Normal.rar --output results/cnn_threshold_replay.json
```

[Threshold freeze record](evidence/cnn_threshold_freeze.json) · [Aggregate result JSON](evidence/cnn_threshold_results.json) · [Previous CNN averaging experiment](guarded-tta-study.md) · [Updated PDF](report.pdf)
