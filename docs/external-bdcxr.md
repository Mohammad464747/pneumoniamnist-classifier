# External evaluation on BDCXR-3257

The two PneumoniaMNIST reference models were evaluated on **3,257 distinct eligible images** in BDCXR-3257 v1. The source is Dr. M R Khan Shishu Hospital & Institute of Child Health, Dhaka, Bangladesh. The source reports ethical clearance REC-FSIT-2025/No: 11928. The original benchmark used a Guangzhou pediatric cohort. Provider and imaging workflows differ. [BDCXR-3257 v1](https://doi.org/10.6084/m9.figshare.32086362.v1) · [PneumoniaMNIST benchmark paper](https://doi.org/10.1038/s41597-022-01721-8)

## Cohort and frozen protocol

The archive contains 880 normal, 1,477 bacterial pneumonia and 900 viral pneumonia JPEGs. We matched all 3,257 folder labels to the released metadata by normalized class and numeric filename index. Separators differ between the filenames and metadata. The shorter abstract counts differ from the actual archive counts. Bacterial and viral images were pooled as Pneumonia. Age and gender were not used for inference.

| Filtering stage | Images |
| --- | ---: |
| Official archive inventory | 3,257 |
| Unreadable or unsupported JPEGs | 0 |
| Images in conflicting binary-label groups | 0 |
| Images in exact model-input overlaps with any PneumoniaMNIST split | 0 |
| Extra copies with the same binary label | 0 |
| Eligible normal images | 880 |
| Eligible pneumonia images | 2,377 |

Models were frozen at the same reference checkpoint and at cutoff **0.50**. The source release has contrast enhancement and manual cropping already applied. The evaluation converted the stored JPEG to grayscale, center-cropped to a square, resized to 28 × 28 with bicubic interpolation and scaled to [0, 1]. No model or threshold was selected using external data. Exact duplicates mean equal inputs after this transform. Each included group contributes one image.

| Model | Balanced accuracy | Sensitivity | Specificity | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 61.52% | 84.06% | 38.98% | 0.666 |
| Small CNN | 61.17% | 86.54% | 35.80% | 0.692 |

The paired CNN-minus-logistic difference in balanced accuracy is **-0.35 percentage points** (95% image-stratified bootstrap interval **-1.78 to +1.12**). The bootstrap uses 2,000 paired resamples, seed 42. The interval includes zero. Both models correctly classify fewer than 40% of normal images at this fixed cutoff. Model-specific intervals, counts and confusion matrices are in the aggregate JSON. Average precision depends on the class mix. Provider-side preprocessing, clinical labeling practices and the case mix may contribute to differences from the original benchmark. No patient identifiers were used, so the confidence intervals and interpretation apply to image groups and do not establish patient-level performance.

## Reproduce locally

Install the project requirements. Obtain the official Figshare version 1 archive and keep it outside the repository. The script enforces the publisher archive checksum and exact frozen model SHA-256, and writes only an aggregate report.

```bash
python external_bdcxr.py --archive /path/to/BDCXR-3257.zip --output results/bdcxr_external_metrics.json
```

[Aggregate results and model fingerprint](evidence/bdcxr_external_metrics.json) · [Frozen protocol](evidence/bdcxr_protocol.md)

Source radiographs and metadata remain outside the public package. The deposited archive includes a hospital agreement addressing noncommercial academic use, attribution and redistribution. The DOI record identifies the release as CC BY 4.0. [Figshare release](https://doi.org/10.6084/m9.figshare.32086362.v1) · [DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.32086362.v1)

## Comparison with normal newborn radiographs

The same frozen 0.50 thresholds were used for a second external comparison on the NPA normal subset. [NPA results](external-npa.md)

The same reference models were also evaluated on both classes in HWCMC. [HWCMC and three-cohort comparison](external-hwcmc.md)
