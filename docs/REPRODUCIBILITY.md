# Reproducibility Guide

## Environment and data

1. Install the extraction dependencies and a compatible CUDA-enabled
   PyTorch/ZeroI2V environment.
2. Prepare the benchmark dataset and the official split files.
3. Generate or provide a dataset manifest; verify counts, class mapping,
   subject/group integrity and augmentation configuration.
4. Select the official ViT-L/14 Kinetics-400 configuration and checkpoint.
   Record the upstream commit and checkpoint checksum.
5. Run the unit tests, a single-video extraction test and a GPU training
   smoke test before full evaluation.

To reproduce the manuscript's historical runs, use the archived manifests,
augmentation parameters, model revision and checkpoint in place of the
repository defaults.

## Experiment protocol

Use the same dataset manifest and preprocessing for all comparative
configurations. Run independent training with seeds 42, 123 and 2026, using
the specified keyframe budget. Select the best checkpoint using validation
loss and evaluate on the held-out test set.

Retain the extraction diagnostics, resolved training configuration,
checkpoint hashes, model revision, predictions, metrics and hardware
information for each run.

Extraction timing includes decoding and selection, measured before RGB
frame export. The stopping experiments run independent searches rather than
replaying one common fitness history. For a dedicated inference benchmark,
use CUDA synchronization, warm-up and repeated measurements.

## Validation status

| Check | Result |
|---|---|
| Python source compilation | Passed |
| Core unit tests | 15 passed |
| Dependency-specific integration tests | 2 skipped |
| Benchmark-level GPU training and testing | Not rerun |

The local test environment contained neither the OpenCV/scikit-image
dependencies nor the official ZeroI2V checkout, checkpoint and benchmark
datasets. The training integration and video-level tests require the
configured environment described above.

The results table in README reports manuscript values. It is not an output
of these tests. New experiments should be compared against the reported
values using consistent, documented protocols.
