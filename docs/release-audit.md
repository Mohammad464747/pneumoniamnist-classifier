# Release audit

The public package uses the frozen reference models and preserves the benchmark evidence. This audit covers the browser upload workflow, offline training and external evaluation.

| Finding | Correction | Verification |
| --- | --- | --- |
| Browser weights could be exported from an unintended reference | Verify the published checksum, dataset fingerprint, seed and both cutoffs before replacing the generated weights | Artifact tests reject altered cutoffs and reproduce the browser asset byte for byte |
| The optional CNN-specific cutoff bypassed validation | Validate the logistic and CNN cutoffs together, reject nonnumeric values and use the validated cutoffs for terminal inference | Tests reject boolean, string, NaN and out-of-range cutoffs and accept valid distinct cutoffs |
| A thread setting limited PyTorch but could leave BLAS and OpenMP at their defaults | Apply a shared thread-pool limit during training, record detected pool sizes and preserve the normal CPU reference path | An offline smoke run checks the recorded limits. A full run checks both official matrices |
| A conflicting study destination could be discovered after model fitting | Check for an existing destination before fitting and stage the study report and optional candidate together | An occupied path returns a failure before any per-seed output. Earlier training output remains intact when training is repeated |
| Duplicate DICOM identifiers could inflate an external cohort | Count matching copies once, exclude a group when its labels or pixels conflict, and verify the frozen model provenance before scoring | Synthetic DICOM tests cover duplicate IDs, conflicting copies and unproven model artifacts |
| Large or animated uploads could cause excessive decode work or show a different image from the one analyzed | Check dimensions from the file header before decoding and generate the visible preview from the decoded frame | Browser tests cover PNG, JPEG, WebP, EXIF rotation, animation, oversized images, keyboard activation, drag and drop, and the narrow mobile layout |
| The Linux quick-start could pull the default PyTorch distribution and skip validation of diagnostic output | Document the CPU-specific install, add artifact tests to CI, and check generated plots and scores as well as metrics and weights | Local Windows install and tests cover the shipped CLI. CI is configured for Windows and Linux |
| Optimized Python removed assertions in the transfer experiment | Keep explicit checks for frozen model and archive checksums, cohort content and previous baseline confusion matrices | A negative regression runs with `python -O`, and a full replay on BDCXR reproduces the published follow-up |
| The public package carried unused demo assets and repeated verification steps | Remove the old precomputed demo, remove the duplicate CI step, and retain the reference score validation separately | The browser tests generate their own fixtures and load the packaged interface |

## Verification outcome

All 21 automated Python, browser model and synthetic external tests passed on Windows. The full reference run reproduced both official confusion matrices and their six rates. The JavaScript scores match Python within an absolute tolerance of 0.000001 and all decisions match across the 624 official test images. The optimized-Python replay matched the archived follow-up on both official and external data.

## Interpretation and limits

The default reproduces 79.87% balanced accuracy for logistic regression and 81.84% for the CNN on the official test split. The two development variants gained less than one percentage point in mean validation balanced accuracy across five seeds, so the default stayed fixed. The paired uncertainty interval still includes zero.

The independent BDCXR evaluation found 38.98% and 35.80% specificity for logistic regression and the CNN. The independent data used in that study lack patient identifiers for patient-level error analysis. A new transfer study would need a separately held-out site, a predefined endpoint, and checks by class, site and acquisition protocol. The PediCXR adapter has been exercised with synthetic DICOM data. Real PediCXR evaluation requires authorized access. [External results](external-bdcxr.md) · [PediCXR protocol](external-validation.md)

Phone testing used a desktop browser with mobile emulation. Testing on physical devices, screen reader testing and evaluation of arbitrary photo or radiograph inputs remain open. The interface accepts supported image files and explains the intended image type. Robust image quality rejection, calibration and use with clinical inputs would require separate validation. [Performance measurements](performance.md)

The bundled dataset checksum and CC BY 4.0 license match its Zenodo deposit. Code licensing and a hosted GitHub Pages build remain release decisions. [Dataset record](https://zenodo.org/records/10519652)
