# Implementation Notes

## Release scope

This release provides a unified reference implementation of the AJCM-KS
methodology described in *Adaptive Joint Content-Motion Keyframe Selection
for Human Activity Recognition*. The source consolidates the earlier
dataset-specific notebooks into a common, configurable pipeline.

The archive includes the proposed selector, dataset loaders, sampling baselines,
within-method ablation configurations, and the ZeroI2V recognition integration.
It does not include the implementations of separately cited recognition methods
in the manuscript's comparative table, the original run checkpoints, or archived
experimental output files.

## Keyframe selection

| Component | Configuration |
|---|---|
| Adaptive candidate capacity | P = min(N, max(B, ceil(1 + D))) |
| Analysis resolution | 64 × 64 grayscale |
| Motion threshold | 30 |
| Candidate ranking | Descending motion score; earlier-frame tie resolution |
| Fitness | Visual non-redundancy, content coverage, motion-regime occupancy |
| Default weights | (3/8, 3/8, 1/4) |
| GA population | 30 |
| Tournament | Three-way |
| Crossover probability | 0.8 |
| Mutation | Disabled |
| Stagnation termination | p = 5, tolerance = 0.001 |

The candidate pool and coverage objective follow the manuscript's formulation;
hybrid candidate sampling, motion anchors and replacement mutation from earlier
notebook versions are excluded.

Diversity initialization considers every remaining candidate. Stage-I SSIM is
clipped to [0, 1]; Stage-II uses the cached pairwise SSIM values. Fitness ablation
weights are renormalized over the retained criteria. The default three-way
tournament follows the implementation details in Section 4.3; the variable-size
group description in Section 3.4 is not separately implemented.

Adaptive stopping evaluates the initial population and subsequent generations
until the stagnation criterion is met. The observed maximum of 20 populations
is not imposed as a fixed cap. The fixed-GA experiment evaluates 40 populations,
and the no-GA experiment evaluates only the initial population.

## Dataset and recognition settings

- **UCF101 and UCF101-25:** official Split 1, with the specified 25-class subset
  for ablations. Validation is deterministic and group-aware.
- **UCF11:** seed-42 group-wise partition (18 training-side and 7 test groups).
- **HMDB51:** official Split 1; unused clips are excluded.
- **MSR DailyActivity3D:** configurable 7/3 subject-wise partition and five
  variants per original recording. The default training-side subject IDs are
  1, 2, 3, 4, 5, 7 and 9. The held-out IDs are 6, 8 and 10.

The default MSR partition extends the earlier 5/5 notebook split. The selected
7/3 assignment and augmentation parameters are release settings, not verified
archived experimental settings. Exact archived validation manifests (including
the 1,809/533 UCF101-25 training/validation split) were unavailable. The default
validation generator does not claim to recover those assignments.

Training uses stored chronological rawframes, configurable class counts and
dataset-specific epoch counts. A single test clip passes the B selected frames
directly. Earlier notebook versions used a per-class video-level validation
holdout and three test clips; this release uses explicit group-aware manifests.
The ZeroI2V upstream revision and checkpoint hash are recorded for new runs.

## Experimental verification

The release is a reference implementation rather than an archival snapshot
of the source used to generate the manuscript tables. The historical notebook
exports contain multiple algorithm variants and some incomplete files.

Exact reproduction of the reported values requires the original split
identities, augmentation and recognition configurations, upstream model
revision, Kinetics-400 checkpoint, and archived run outputs. Full benchmark
evaluation has not been completed for this release. The unit-test results are
listed in the [Reproducibility Guide](REPRODUCIBILITY.md).
