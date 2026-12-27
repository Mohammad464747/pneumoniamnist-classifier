# Source-only transfer follow-up

The follow-up compares two predetermined alternatives with the unchanged reference:
source-validation cutoff selection, and percentile normalization with source-only
contrast and crop augmentation. The command for development cannot load either test
split. It writes the checkpoint, thresholds and selections before evaluation.
Scope: one training seed, the official 624-image test and the previously reported
3,257-image BDCXR-3257 cohort. The external comparison is exploratory.

The augmented artifact expects per-image 5th/95th percentile normalization as implemented
in `transfer_study.py`. The browser analyzes uploaded images using the frozen reference
models, and the default trainer reproduces that reference.

From the repository root after installing the main requirements:

```bash
python transfer_study.py develop --data data/pneumoniamnist.npz --model docs/evidence/model.npz --out results/transfer
python transfer_study.py evaluate --data data/pneumoniamnist.npz --model docs/evidence/model.npz --out results/transfer --archive /path/to/BDCXR-3257.zip --previous docs/evidence/bdcxr_external_metrics.json
```

The package includes the exact evaluated weights and freeze record in
`docs/evidence/transfer/`. To replay evaluation with these published weights, copy
`freeze.json` and `augmented_models.npz` to the new output directory and run
the evaluate command. The evaluator expects the pinned external archive.
Only aggregate findings are distributed.

[Updated report](report.pdf) · [Run comparison](evidence/transfer/comparison.json) · [BDCXR source and protocol](external-bdcxr.md)
