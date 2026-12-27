# Frozen external evaluation on HWCMC

The Hainan Women and Children's Medical Center collection covers children aged 0 to 14 from July 2016 to February 2023. Zenodo distributes this cohort under CC BY 4.0. Its 5,632 PNGs include 2,291 normal, 1,108 bacterial, 1,330 mixed, 603 mycoplasma and 300 viral cases. All four pneumonia subtypes were pooled before inference. [Zenodo release](https://doi.org/10.5281/zenodo.13744272) · [Dataset study](https://doi.org/10.26599/bdma.2025.9020066)

The evaluation includes **2,291 normal and 3,341 pneumonia images** after overlap and duplication checks. Both published reference models used their frozen weights and a 0.50 decision threshold. There was no fitting, cutoff selection or calibration on HWCMC.

## Comparison with BDCXR and NPA

| Model | Cohort | Correct normal | False alerts | Specificity | Pneumonia sensitivity | Balanced accuracy | ROC AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | HWCMC | 1,462/2,291 | 829 | 63.81% | 56.60% | 60.21% | 0.640 |
| Logistic regression | BDCXR | 343/880 | 537 | 38.98% | 84.06% | 61.52% | 0.666 |
| Logistic regression | NPA | 25/125 | 100 | 20.00% | — | — | — |
| Small CNN | HWCMC | 1,572/2,291 | 719 | 68.62% | 44.00% | 56.31% | 0.589 |
| Small CNN | BDCXR | 315/880 | 565 | 35.80% | 86.54% | 61.17% | 0.692 |
| Small CNN | NPA | 12/125 | 113 | 9.60% | — | — | — |

BDCXR is the independent Bangladesh cohort with 880 normal and 2,377 pneumonia radiographs. NPA supplies 125 normal newborn radiographs for the comparison. Its published disease endpoints are respiratory distress and aspiration syndrome, so the NPA row only estimates normal-case performance. [BDCXR report](external-bdcxr.md) · [NPA report](external-npa.md)

- **Logistic regression.** HWCMC specificity 63.81% (95% interval 61.81% to 65.74%). HWCMC minus BDCXR specificity +24.84 points (95% interval +21.00 points to +28.53 points) and sensitivity -27.46 points. The specificity difference versus NPA was +43.81 points.
- **Small CNN.** HWCMC specificity 68.62% (95% interval 66.61% to 70.45%). HWCMC minus BDCXR specificity +32.82 points (95% interval +29.12 points to +36.48 points) and sensitivity -42.54 points. The specificity difference versus NPA was +59.02 points.

## Pneumonia cases at cutoff 0.50

| Model | Correct pneumonia | Missed pneumonia | Bacterial | Mixed | Mycoplasma | Viral |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 1,891/3,341 | 1,450 | 637/1,108 | 864/1,330 | 236/603 | 154/300 |
| Small CNN | 1,470/3,341 | 1,871 | 516/1,108 | 683/1,330 | 162/603 | 109/300 |

The aggregate JSON includes any retained images whose pneumonia subtype labels differed across exact copies. Their positive binary label remains defined.

## Input checks and interpretation

The archive size and MD5 matched Zenodo. The evaluation also records a SHA-256 fingerprint for the archived images and the frozen model weights. The input was stored PNG pixels converted to grayscale, center-cropped to a square, resized to 28 × 28 by bicubic interpolation and divided by 255. The same spatial pipeline was used for BDCXR and NPA.

| Exclusion | Images |
| --- | ---: |
| Unreadable or unsupported PNG | 0 |
| Exact inputs with conflicting binary labels | 0 |
| Exact match with PneumoniaMNIST | 0 |
| Exact match with BDCXR | 0 |
| Exact match with the evaluated NPA subset | 0 |
| Extra exact copies with the same binary label | 0 |

Intervals use 2,000 image-level bootstrap replicates. The comparison can reflect age, acquisition and diagnostic labeling. NPA covers newborns, and NPA and HWCMC originate at the same Hainan institution during overlapping periods. Exact overlap checks establish separation of the evaluated image inputs. The files do not establish patient-level separation, and they cannot rule out near duplicates.

## Reproduction

Download the publisher archives and use a libarchive-compatible tar reader. The public package contains code and aggregate evidence.

```bash
python external_hwcmc.py --archive "/path/to/HWCMC.rar" --bdcxr-archive "/path/to/BDCXR-3257.zip" --npa-archive "/path/to/NPA-Normal.rar" --output results/hwcmc_external_metrics.json
```

Use `--tar bsdtar` on systems where the default tar lacks RAR support.

[Result JSON](evidence/hwcmc_external_metrics.json) · [Updated project report](report.pdf)

See the [source-only transfer follow-up](source-contrast-study.md) for baseline score shifts and the frozen candidate's before-and-after comparison.
