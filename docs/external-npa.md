# Second external validation on normal newborn chest X-rays

The Neonatal Pulmonary Ailment (NPA) study reports 828 healthy controls in its full collection. The public repository's pinned `Normal.rar` subset supplied 125 images. These are bedside chest radiographs from the first 28 days after birth at the Women and Children's Medical Center of Hainan Province, China. The source training images came from Guangzhou, and BDCXR came from Dhaka. [NPA publication](https://doi.org/10.1038/s41598-026-40740-y) · [Pinned public archive](https://github.com/wu-jia-huan/Neonatal-Pulmonary-Ailment-Dataset1/blob/555d1abce21ca5eaefd6205cecbac979b2b44970/dataset/Normal.rar) · [BDCXR protocol](external-bdcxr.md)

## Results

| Model | Site | Normal correctly called normal | False pneumonia alerts | Specificity |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | BDCXR | 343/880 | 537 | 38.98% |
| Logistic regression | NPA | 25/125 | 100 | 20.00% |
| Small CNN | BDCXR | 315/880 | 565 | 35.80% |
| Small CNN | NPA | 12/125 | 113 | 9.60% |

- **Logistic regression.** NPA specificity 95% Wilson interval 13.93% to 27.86%. The NPA minus BDCXR difference was -18.98 pp (image bootstrap interval -26.40 pp to -11.11 pp).
- **Small CNN.** NPA specificity 95% Wilson interval 5.58% to 16.03%. The NPA minus BDCXR difference was -26.20 pp (image bootstrap interval -31.78 pp to -20.05 pp).

The paired CNN minus logistic difference on the same NPA images was -10.40 pp (95% interval -17.60 pp to -4.00 pp).

## Frozen protocol and limits

Both published models used their existing weights and 0.50 cutoffs. The same BDCXR input rules were applied to stored PNG pixels: grayscale conversion, center square crop, bicubic resize to 28 × 28 and division by 255. The original archive was checked against its Git blob hash. The evaluator rebuilt the published BDCXR cohort before checking exact processed pixel overlap against it and all PneumoniaMNIST splits.

**Exclusions.** 0 unreadable or unsupported inputs, 0 exact PneumoniaMNIST overlaps, 0 exact BDCXR overlaps and 0 duplicate inputs within NPA. The overlap check operates at the input image level.

The public subset covers normal newborn radiographs. The positive classes of the full NPA collection concern aspiration syndrome and neonatal respiratory distress syndrome. This analysis therefore estimates specificity and false alerts only. It provides no estimate of pneumonia sensitivity, balanced accuracy or ROC AUC. The public archive is a subset of the study cohort, and the difference from BDCXR can reflect age, acquisition, selection and site. The uncertainty intervals describe image sampling and do not account for patient clustering or model training variability.

The follow-up evaluation includes HWCMC normal and pneumonia images from Hainan and uses the same frozen thresholds. [Three-cohort comparison](external-hwcmc.md)

## Reproduce

Download the pinned NPA `Normal.rar` and the original BDCXR ZIP from their publishers. Run with the project's Python dependencies and a libarchive-compatible tar command (Windows system `tar` or `--tar bsdtar` on Linux).

The project package contains aggregate results. Source radiographs and clinical spreadsheets stay outside the package.

```bash
python external_npa.py --archive "/path/to/Normal.rar" --bdcxr-archive "/path/to/BDCXR-3257.zip" --output results/npa_normal_metrics.json
```

[Aggregate evidence](evidence/npa_normal_metrics.json) · [Updated project report](report.pdf)
