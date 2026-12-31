# Adaptive Joint Content-Motion Keyframe Selection (AJCM-KS)

**Human Activity Recognition from RGB Videos**

Sidratul Muntaha, Md Shihab Hossain, Abir Hassan, and Kaushik Deb

This repository provides the reference implementation of **Adaptive Joint
Content-Motion Keyframe Selection (AJCM-KS)** and its integration with the
ZeroI2V recognition model. It includes dataset preparation, adaptive keyframe
selection, genetic optimization, ablation configurations, recognition training,
and evaluation.

The release implements the methodology described in the accompanying manuscript.
Implementation settings and the scope of validation are documented in
[Implementation Notes](docs/PROVENANCE.md) and
[Reproducibility Guide](docs/REPRODUCIBILITY.md).

## Method

1. Convert decoded RGB frames to 64×64 grayscale analysis frames.
2. Compute cumulative structural change using adjacent-frame SSIM clipped to [0,1].
   For a video with N frames, set P = min(N, max(B, ceil(1 + D))).
3. Rank all frames by the number of pixels whose absolute inter-frame intensity
   difference exceeds 30; the first frame receives score 1. Keep the top P, breaking
   ties by earlier frame index, and sort the candidates chronologically.
4. If P ≤ B, retain the candidates directly. Otherwise cache pairwise candidate
   SSIM, normalize motion scores over the **entire** video, and use a genetic
   algorithm to maximize the weighted sum of:
   - **R:** average 1−SSIM between consecutive selected frames;
   - **C:** mean best SSIM between each unselected candidate and the selected set;
   - **M:** fraction of five motion-regime bins represented by selected frames.
5. Return chronological RGB keyframes for ZeroI2V (CLIP ViT-L/14).

Default settings: B=8, weights (3/8, 3/8, 1/4), population 30, 3-way tournament,
order crossover probability 0.8, elitism, no mutation, patience 5 and tolerance
0.001. The adaptive search stops on stagnation; a fixed 40-population mode is
provided as a distinct ablation.

## Repository structure

```
ajcm_ks/
  selector.py            Candidate construction, fitness and genetic optimization
  datasets.py            Official/group/subject-wise split manifests
  experiments.py         Named ablation and baseline settings
  extract.py             Video decoding, RGB frame export, annotations, timing
  metrics.py             Top-1, Macro-F1, Top-5, NLL, confusion matrix
  summarize.py           Measured statistics and multi-seed aggregation
recognition/
  train.py               ZeroI2V config generation, training and testing
  zeroi2v_keyframe_ext.py Sparse rawframe sampler, label packer, metrics, freeze hook
  compatibility.py       Optional upstream compatibility patches
  requirements-zeroi2v.txt
configs/
  experiments.json       Experiment matrix
notebooks/
  kaggle_pipeline.ipynb   Interactive workflow using the same implementation
tests/
  test_reference.py      Core numerical and split validation tests
docs/
  PROVENANCE.md          Implementation settings and release scope
  REPRODUCIBILITY.md     Reproducibility and validation guide
```

## 1. Installation

Use Python 3.10+ and a dedicated environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
```

Extraction does not require a GPU. ZeroI2V training requires a CUDA GPU and
the official code/checkpoint (see Section 4). Do not upload benchmark videos,
generated frames, or model checkpoints to this repository.

## 2. Prepare datasets and fixed split manifests

Supply datasets you are authorized to use. A manifest has columns
`path,label,split,group,variant,video_id`. Paths are relative to the supplied
dataset root; split is train/val/test. A group cannot appear in different splits.

| Dataset | Classes | Manuscript train+val / test | Protocol |
|---|---:|---:|---|
| MSR DailyActivity3D | 16 | 1120 / 480 | 7/3 subjects, five versions per original recording |
| UCF11 | 11 | 1142 / 463 | 18/7 groups |
| UCF101 | 101 | 9537 / 3783 | Official split 1 |
| HMDB51 | 51 | 3570 / 1530 | Official split 1 |
| UCF101-25 | 25 | 2342 / 935 | Specified subset of official split 1 |

Example commands (update paths to match your local dataset layout):

```bash
python -m ajcm_ks.datasets --dataset ucf101 --root data/UCF-101 \
  --split-root data/ucfTrainTestlist --out outputs/ucf101.csv

python -m ajcm_ks.datasets --dataset ucf101-25 --root data/UCF-101 \
  --split-root data/ucfTrainTestlist --out outputs/ucf101-25.csv

python -m ajcm_ks.datasets --dataset hmdb51 --root data/HMDB51 \
  --split-root data/testTrainMulti_7030_splits --out outputs/hmdb51.csv

python -m ajcm_ks.datasets --dataset ucf11 --root data/UCF11 \
  --out outputs/ucf11.csv
```

The default MSR DailyActivity3D configuration uses the following 7/3
cross-subject partition:

- Training and validation: subjects **1, 2, 3, 4, 5, 7, 9**.
- Testing: subjects **6, 8, 10**.

The partition is configurable through `--msr-train-subjects`.

```bash
python -m ajcm_ks.datasets --dataset msr --root data/MSR \
  --out outputs/msr.csv

# Explicit subject configuration:
python -m ajcm_ks.datasets --dataset msr --root data/MSR \
  --msr-train-subjects 1 2 3 4 5 7 9 --out outputs/msr.csv
```

MSR discovery supports the canonical `a##_s##_e##_rgb.avi` naming format and
creates five records per original: original, horizontal flip, two shears, and
salt-and-pepper noise. Augmentation parameters are defined in
`ajcm_ks/extract.py`. Existing augmented datasets can be used with a manifest
of their file paths (`variant=original`), preserving the subject groups.

Validation groups are selected deterministically using split seed 42. A
project-specific manifest may be supplied in place of the generated partition.
The loader checks class counts, train+validation/test sizes and group integrity.
The archived experimental validation assignments and augmentation settings are
not included in this release; see [Implementation Notes](docs/PROVENANCE.md).

### Expected input layouts

- UCF101: `UCF-101/ClassName/v_ClassName_g##_c##.avi`, and official
  `trainlist01.txt`, `testlist01.txt`.
- HMDB51: `HMDB51/class_name/video.avi`, plus official
  `class_name_test_split1.txt` files (tags 1=train, 2=test, 0=unused).
- UCF11: `UCF11/class_name/group_01/video.avi`, group directory names ending in
  numeric IDs 1 through 25.
- MSR: original canonical RGB videos; class labels derive from the action IDs.

## 3. Extract keyframes

Example: UCF101-25 proposed experiment.

```bash
python -m ajcm_ks.extract --root data/UCF-101 --manifest outputs/ucf101-25.csv \
  --out outputs/ucf101-25/ajcm/seed42/b8 --experiment ajcm --budget 8 --seed 42
```

This produces:

- `rawframes/{train,val,test}/CLASS/VIDEO/img_00001.jpg` ... in chronological order;
- `annotations/{train,val,test}.txt` and `class_to_id.json`;
- `diagnostics.jsonl` containing original zero-based selected frame indices,
  adaptive candidate sizes, fitness histories and measured extraction time;
- `manifest.csv` and `complete.json` (written only after successful extraction).

Use a fresh output folder for each configuration. Short videos with fewer than B
decoded frames fail explicitly by default; use `--short-policy pad` only if your
experiment permits repeating chronological frames to meet the recognizer budget.
Those repeats are logged separately and are not reported as distinct keyframes.

### Ablations and baselines

Run each configuration with identical dataset manifests, recognition settings
and requested frame budgets. Only the named factor changes.

| Table | Experiment identifiers |
|---|---|
| 3 — fitness weights | `W1`, `W2`, `W3`, `W4`, `W5`, `W6` |
| 4 — stopping | `stop-3-1e-5`, etc.; p ∈ {3,5,10}, ε ∈ {1e-5,1e-4,1e-3,1e-2,1e-1} |
| 5 — capacity | `pool-17`, `pool-34`, `pool-51`, `pool-68`, `ajcm` |
| 6 — sampling | `uniform`, `random`, `motion`, `ajcm` |
| 7 — fitness components | `fitness-R`, `fitness-C`, `fitness-M`, `fitness-RC`, `fitness-RM`, `fitness-CM`, `fitness-RCM` |
| 8 — search | `no-ga` (initial population only), `ajcm`, `fixed-ga` (40 populations) |
| 9 — keyframe budget | `ajcm` with `--budget 4`, `8`, or `16` |

For example, run fixed pools and baselines across all three manuscript seeds:

```bash
for seed in 42 123 2026; do
  for exp in ajcm pool-17 pool-34 pool-51 pool-68 uniform random motion; do
    python -m ajcm_ks.extract --root data/UCF-101 --manifest outputs/ucf101-25.csv \
      --out "outputs/ucf101-25/$exp/seed$seed/b8" --experiment "$exp" --seed "$seed"
  done
done
```

Diagnostics record the measured extraction results for each run.

## 4. Train and evaluate ZeroI2V

Use the [official ZeroI2V source](https://github.com/MCG-NJU/ZeroI2V) and the
official **CLIP ViT-L/14 Kinetics-400** config/checkpoint. Follow upstream licensing
and installation directions; record the exact Git revision and checkpoint
checksum for each run.

After installing a compatible CUDA-enabled PyTorch, run:

```bash
git clone https://github.com/MCG-NJU/ZeroI2V.git third_party/ZeroI2V
pip install -r recognition/requirements-zeroi2v.txt
pip install --no-deps -e third_party/ZeroI2V
pip install git+https://github.com/openai/CLIP.git
```

If the original fork fails on optional Petrel imports or the old private PyTorch
attention API, compatibility patches are available as an
explicit step (they back up files and reject unfamiliar source patterns):

```bash
python recognition/compatibility.py third_party/ZeroI2V
```

Choose the upstream ViT-L/14 K400 config and checkpoint explicitly. Do not pick a
different architecture or an unrelated pretrained checkpoint. In the shell,
set `BASE_CONFIG` and `K400_CHECKPOINT` to your downloaded local files, then:

```bash
python recognition/train.py --repo third_party/ZeroI2V \
  --base-config "$BASE_CONFIG" --checkpoint "$K400_CHECKPOINT" \
  --frames outputs/ucf101-25/ajcm/seed42/b8 \
  --dataset ucf101-25 --seed 42 --budget 8 --out runs/ucf101-25/ajcm/seed42
```

The runner configures the official recognizer, passes the stored frames in order,
uses batch size 1/gradient accumulation 8/mixed precision, AdamW, adapter LR
1e−4 and classifier LR 5e−4, 0.05 weight decay, two-epoch warmup followed by
cosine decay, classifier-only training for the first two epochs and then
adapter+classifier training. The CLIP parameters stay frozen; the best
validation-loss checkpoint is used for the held-out test split.

Dataset defaults: MSR 40 epochs, UCF11 40, UCF101 and UCF101-25 16, HMDB51 15.
Use the same seed and frame budget used for extraction. The runner saves the
resolved config, manifest and checkpoint hashes, Git revision, predictions and
metrics. `--config-only` builds the config and transfer checkpoint without
running training. Legacy checkpoint loading must only be enabled for a verified
trusted official file using `--trusted-legacy-checkpoint`. Some old checkpoints
may need the original compatible PyTorch/NumPy environment.

For 4/16-frame runs, verify the official checkpoint and temporal parameter shapes
are compatible with that budget; this package does not silently interpolate or
drop mismatched weights.

### Summarize results

```bash
python -m ajcm_ks.summarize extraction outputs/ucf101-25/ajcm/seed42/b8/diagnostics.jsonl

python -m ajcm_ks.metrics runs/ucf101-25/ajcm/seed42/evaluation/predictions.npz

python -m ajcm_ks.summarize aggregate \
  runs/ucf101-25/ajcm/seed42/evaluation/metrics.json \
  runs/ucf101-25/ajcm/seed123/evaluation/metrics.json \
  runs/ucf101-25/ajcm/seed2026/evaluation/metrics.json
```

These commands calculate evaluation metrics, means and sample standard
deviations from the saved outputs.

## Results reported in the manuscript

| Dataset | Manuscript mean Top-1 (%) |
|---|---:|
| MSR DailyActivity3D | 99.58 |
| UCF11 | 99.78 |
| UCF101 | 98.39 |
| HMDB51 | 83.66 |

Source: accompanying manuscript, Table 9. These are the reported experimental
results, not results generated by this repository's validation tests.

## Citation

If using this reference implementation, cite the authors' manuscript. Update
the entry with the verified publication venue, year, and DOI once available.

```bibtex
@unpublished{muntaha_ajcm_ks,
  title  = {Adaptive Joint Content-Motion Keyframe Selection for Human Activity Recognition},
  author = {Muntaha, Sidratul and Hossain, Md Shihab and Hassan, Abir and Deb, Kaushik},
  note   = {Manuscript}
}
```

The downstream recognizer is ZeroI2V; cite its original authors and follow
its license. The dataset licenses and access conditions remain applicable.

## Validation and reproducibility

The test suite covers keyframe selection, genetic search, dataset partitioning,
and metric computation. The release passed 15 of 17 local tests; two
dependency-specific integration tests were skipped. Full benchmark training
and evaluation have not been rerun with this release.

The reference implementation consolidates the manuscript methodology and
earlier notebook code. It is not an archival copy of the original experimental
runs. Experiment-specific configuration and reproducibility requirements are
documented in [Implementation Notes](docs/PROVENANCE.md) and
[Reproducibility Guide](docs/REPRODUCIBILITY.md).

The upstream model and benchmark datasets remain subject to their respective
licenses and access conditions. A repository license has not yet been designated.
