# HWCMC sensitivity diagnosis and source-only retraining

The reference system performed differently across cohorts at the same 0.50 cutoff. CNN pneumonia sensitivity was 86.54% in BDCXR and 44.00% in HWCMC. CNN specificity rose from 35.80% to 68.62% in HWCMC, which is consistent with fewer scores clearing the threshold for both classes.

## Why CNN sensitivity fell

| Reference CNN diagnostic | BDCXR | HWCMC |
| --- | ---: | ---: |
| Median pneumonia score | 0.995 | 0.380 |
| Median normal score | 0.821 | 0.203 |
| ROC AUC | 0.692 | 0.589 |
| Bacterial pneumonia sensitivity | 87.07% | 46.57% |
| Viral pneumonia sensitivity | 85.67% | 36.33% |

Scores on pneumonia images fell, and the drop in ROC AUC shows weaker separation independent of the cutoff. Sensitivity also fell within each of the two shared pneumonia subtypes, so the change in subtype mix alone cannot explain the observed shift. Score movement shows where the classifier failed. The images come from different age ranges and sites with distinct acquisition and labeling practices. The aggregate study cannot separate those influences or measure how much detail the 28 × 28 representation discarded in each case. The median within-image pixel standard deviation for pneumonia inputs was 0.180 on HWCMC and 0.223 on BDCXR. This describes an appearance difference and cannot establish causation.

## Source-only candidate

The candidate preprocessing attenuates low-frequency shading by subtracting 75% of a Gaussian-smoothed image (sigma 3 pixels) and 25% of its global mean, scales the residual by a floored per-image standard deviation, then maps it into [0,1]. It is computed separately for each input. Both models used the same architecture as the reference. Training used 4,708 PneumoniaMNIST training examples with the original and two fixed gamma, exposure and crop views. The CNN used the checkpoint with highest balanced accuracy across the original and two distinct perturbed versions of 516 eligible source validation cases. Epoch 12 was selected. There was no tuning, checkpoint selection, calibration or threshold selection on HWCMC, BDCXR or NPA. Candidate and reference thresholds were fixed at 0.50.

| Source validation balanced accuracy | Original before → after | Mean of two stress views before → after |
| --- | ---: | ---: |
| Logistic regression | 93.02% → 92.86% | 88.75% → 90.64% |
| Small CNN | 95.22% → 95.50% | 89.17% → 94.87% |

## External before and after

| Cohort | Model | Sensitivity before → after | Specificity before → after | Balanced accuracy before → after |
| --- | --- | ---: | ---: | ---: |
| HWCMC | Logistic regression | 56.60% → 66.27% | 63.81% → 55.61% | 60.21% → 60.94% |
| HWCMC | Small CNN | 44.00% → 58.90% | 68.62% → 66.56% | 56.31% → 62.73% |
| BDCXR | Logistic regression | 84.06% → 71.06% | 38.98% → 41.59% | 61.52% → 56.32% |
| BDCXR | Small CNN | 86.54% → 57.00% | 35.80% → 57.61% | 61.17% → 57.31% |
| NPA | Logistic regression | — | 20.00% → 29.60% | — |
| NPA | Small CNN | — | 9.60% → 17.60% | — |

NPA contributes 125 normal newborn radiographs, so sensitivity and balanced accuracy are unavailable. HWCMC includes 2,291 normal and 3,341 pneumonia inputs. BDCXR includes 880 normal and 2,377 pneumonia inputs.

| Cohort | Model | Sensitivity change (95% CI) | Specificity change (95% CI) |
| --- | --- | ---: | ---: |
| HWCMC | Logistic regression | +9.67 pp (+8.26 pp to +11.13 pp) | -8.21 pp (-10.04 pp to -6.42 pp) |
| HWCMC | Small CNN | +14.91 pp (+13.26 pp to +16.55 pp) | -2.05 pp (-3.84 pp to -0.31 pp) |
| BDCXR | Logistic regression | -13.00 pp (-14.56 pp to -11.36 pp) | +2.61 pp (-0.34 pp to +5.57 pp) |
| BDCXR | Small CNN | -29.53 pp (-31.55 pp to -27.51 pp) | +21.82 pp (+18.64 pp to +25.00 pp) |
| NPA | Logistic regression | — | +9.60 pp (+2.40 pp to +16.00 pp) |
| NPA | Small CNN | — | +8.00 pp (+1.60 pp to +15.20 pp) |

On HWCMC the CNN's ROC AUC increased from 0.589 to 0.683. Its balanced accuracy rose by 6.43 points (95% paired interval +5.16 to +7.68). The logistic model's HWCMC balanced accuracy change was +0.73 points (95% interval -0.45 to +1.91). Both candidates lost sensitivity and balanced accuracy on BDCXR, even though both yielded fewer false alerts in the NPA normal subset. The experiment combines input normalization with training augmentations and does not isolate their separate effects.

Paired bootstrap estimates use 2,000 resamples of distinct inputs within each true class. They do not include between-patient clustering or training variability. The external cohorts were characterized before this hypothesis was formed and have been reused for evaluation. A further untouched cohort is needed for any confirmation. The browser continues using the published reference weights.

## Reproduce

Train without access to the external archive paths, then run the fixed evaluation. The public package includes the candidate checkpoint and its freeze record.

```bash
python source_contrast_study.py develop --out results/source-contrast
python source_contrast_study.py evaluate --out results/source-contrast --hwcmc /path/to/HWCMC.rar --bdcxr /path/to/BDCXR.zip --npa /path/to/Normal.rar --output results/source-contrast-evaluation.json
```

For exact replay, pass `--out docs/evidence/source_contrast` to the second command to use the packaged freeze and checkpoint. A libarchive-compatible tar is required. Use `--tar bsdtar` if needed.

[Aggregate results](evidence/source_contrast_results.json) · [HWCMC baseline](external-hwcmc.md) · [BDCXR baseline](external-bdcxr.md) · [NPA baseline](external-npa.md) · [Updated PDF](report.pdf)

The [second source-only experiment](guarded-tta-study.md) tests prediction averaging against the original reference and includes a comparison with local-contrast retraining.
