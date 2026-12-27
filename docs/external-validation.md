# Optional PediCXR DICOM protocol

**Status: ready for a locally authorized cohort.** The evaluator has been exercised with synthetic fixture images and labels. PediCXR itself has not been evaluated. See the [completed BDCXR external evaluation](external-bdcxr.md) for the independent JPEG cohort.

## Cohort and endpoint

The proposed external source is the official held-out PediCXR (VinDr-PCXR) v1.0.0 test partition, acquired at a hospital in Vietnam. The published cohort table reports 89 studies with a pneumonia label and 907 with a no-finding label before exclusions. The paper states that each patient has at most one study. Confirm those properties against the obtained partition and document the exact release, the image counts, and each exclusion. [Dataset paper and label counts](https://pmc.ncbi.nlm.nih.gov/articles/PMC10133237/)

Access requires an account and the applicable data use agreement. Keep authorized DICOM files and labels outside the project checkout. Share aggregate results only if the agreement permits. [PhysioNet access and data use terms](https://physionet.org/content/vindr-pcxr/1.0.0/#files)

The primary endpoint compares an explicit **Pneumonia** label with an explicit **No finding** label. Include positive studies with local imaging findings, and exclude pneumonia cases that also carry another recognized global diagnosis. Exclude a no-finding label accompanied by a positive diagnosis or local finding, missing or nonbinary labels, out-of-endpoint cases, and conflicting duplicate rows. Repeated rows with identical labels count as one image ID. The evaluator also checks the DICOM SOP Instance UID across filenames. Files that share a UID, label and model input count once. If their labels or model inputs differ, the entire UID group is excluded. Missing, invalid, or inconsistent instance UIDs count as unreadable or unsupported. A patient-level independence claim also depends on the dataset release and its documented identity policy.

An optional curated CSV has exactly two columns, `image_id,label`. Accepted labels are `Pneumonia` and `No finding`, or `1` and `0` after explicit curation. Create such a manifest only under the same frozen rules and document all selection counts before viewing model outputs. The program restricts image identifiers to letters, digits, underscores and hyphens, and looks for one matching DICOM in the supplied directory. Missing or unreadable images and ambiguous filenames are counted. The caller confirms that the manifest and images are held out.

## Run after freezing the models

Install the project and external requirements. Train and select the checkpoints and thresholds on PneumoniaMNIST development data, retain that exact model artifact, and record its SHA-256 in the approved external protocol. Use the official test labels file with the directory of authorized test DICOMs. Compressed DICOMs may require a pydicom-compatible decoder for their transfer syntax, depending on the local release.

```bash
python -m pip install -r requirements.txt -r requirements-external.txt
python external_eval.py --labels /path/to/image_labels_test.csv --images /path/to/test --artifact /path/to/frozen-models.npz --expected-artifact-sha256 RECORDED_SHA256 --output /path/to/external-results.json
```

The evaluator records the artifact, labels file and ordered preprocessed cohort SHA-256 values. It checks that the artifact declares a full run on the expected PneumoniaMNIST dataset under a supported reference or development revision. It uses the frozen thresholds from that artifact, checks the supplied SHA-256 before loading the models, and refuses to replace an existing report. The fingerprint option is optional in the CLI. Supply it for the planned frozen validation to verify the artifact matches the record. The output contains aggregate counts and metrics. Keep the JSON beside the model record and publish it only to an approved location.

## Fixed image transform

Decode one grayscale DICOM frame and apply its modality LUT or rescale parameters. Compute the intensity range from the valid, finite pixels while excluding any declared padding. Linearly map to the grayscale range, invert MONOCHROME1 and leave padding black. Fit no parameters across images. Center-crop to the shorter dimension, quantize to 8-bit, resize to 28 × 28 with bicubic interpolation, and divide by 255 to feed the frozen models. The center crop follows the scale convention of the original task. DICOM rendering and intensity normalization can introduce differences relative to previously prepared radiographs. [PneumoniaMNIST source preprocessing](https://www.nature.com/articles/s41597-022-01721-8)

## Report and interpret

Report counts by class, the confusion matrix in Normal/Pneumonia order, balanced accuracy, sensitivity, specificity, ROC-AUC and average precision. Use 2,000 class-stratified bootstrap resamples, seed 42, with the same resamples for both models. Report percentile intervals for sensitivity, specificity and balanced accuracy and a paired interval for the difference in balanced accuracy. The intervals concern sampling from this external cohort. They do not account for training variability, label uncertainty or differences between hospitals.

Use test results to describe transfer of the fixed benchmark models. Any later calibration, checkpoint choice or threshold tuning belongs in a separate development partition and requires a fresh held-out assessment. Report the public PneumoniaMNIST results and the external cohort results with their respective populations and protocols.
