# Reproduction protocol

## Stage one: native-label training, epochs 1–240

This implementation follows the training lineage of the epoch-240 model used to
initialize the experiments. Its recorded run began on November 21, 2024, resumed
from epoch 140 on November 25, and continued past epoch 240. The first stage stops
at 240; the original training schedule had a horizon of 360.

| Setting | Retained behavior |
|---|---|
| Initialization | Random model parameters; no pretrained backbone |
| Tasks | Segmentation for epochs 1–2, detection for 3–4; repeat |
| Supervision | Native annotation only; no teacher, pseudo labels or SAM |
| Input size / batch size | 640 × 640 / 30 |
| Optimizer | Adam, base learning rate 1e-4, betas (0.937, 0.999), weight decay 0 |
| Anchors | Exact nine IDD anchors produced by the original autoanchor run |
| Warm-up | `max(3 * detection_batches, 1000)` steps; active-loader iteration indexing |
| Learning-rate schedule | Cosine horizon 360, minimum multiplier 0.2; historical restart after 140 |
| Validation | Both native tasks after every epoch; no effect on task selection |
| Sample order | Stable dataset order; no DataLoader shuffle; zero workers by default |

The original optimizer did not apply the weight-decay configuration value to Adam.
Its single parameter group also did not use the configured bias-specific warm-up
rate. Both details are retained. Warm-up uses the current task's batch count in
the iteration index, and the detection loader's batch count in the warm-up length.

The historical restart restored Adam's state but omitted the scheduler state.
Consequently, epoch 141 starts at the saved epoch-140 learning rate; epoch 142
uses cosine index 1. With the default base learning rate, the learning rate saved after epoch 240 is
`0.00008571150438746158`. The first-stage implementation reproduces this schedule
even in one uninterrupted invocation. Resuming the cleaned implementation at any
other epoch preserves its schedule instead of introducing another restart.

The original freezing code selected numbered layers: 19–26 during segmentation,
27–35 during detection. These ranges are retained, including the inactive layer
25 parameters. They do not correspond exactly to the architectural head boundaries.
Batch-normalization running statistics continue to update in training mode, as
in the original code. Stage two re-enables all parameters.

The saved optimizer's per-layer update counters and learning rate were inspected
against these behaviors. The original autoanchor output is stored as small numeric
model configuration values; users do not need the historical model file to start.

## Stage two: Preserve While Learning, epochs 241–360

Pass stage one's generated `last.pth` to `pwl-train --initial-weights`. The model,
anchors and Adam moments are restored. The configured base learning rate is
applied after loading Adam, including on resume. The teacher starts as a frozen copy of the
student. Segmentation is the initial task. Native and teacher-generated labels
train both outputs, with SAMEnhancer refining segmentation pseudo labels.

After each epoch, a three-epoch moving average of each validation loss is compared
with its historical minimum. An inactive-task increase beyond the degradation
threshold triggers a task switch and teacher refresh.
The second-stage scheduler uses the global epoch number and a horizon of 360 for
the standard 240 + 120 run; it does not repeat the historical first-stage restart.

## Data and evaluation

Use identical training and validation membership across both stages. Prepare
three disjoint sets: `train` for optimizer updates, `eval` for validation, and
`test` for final held-out evaluation. The test set must not be used to choose
switches or tune settings. Supply the same held-out membership for comparisons.

Training never creates a test loader. `pwl-evaluate` defaults to `--split test`;
`--split validation` explicitly selects the validation set instead. Missing test
data raises an error, rather than falling back to validation. Directory aliases,
nested directories and overlapping relative image identifiers are rejected before
running. This check does not detect duplicates whose identifiers have been changed.
The CLI records actual sample counts, and evaluation labels each task's partition.

First-stage validation reports native predictions. Final evaluation can report
native and SAM-refined segmentation together, alongside detection mAP@0.5 and
mAP@0.5:0.95. SAM postprocessing does not change detection predictions.

## What reproduction means here

The code now runs the entire two-stage procedure without an externally supplied
first-stage model. It reconstructs the observed training schedule, rather than
claiming to regenerate the historical model byte for byte. The historical random
states and scheduler state were not saved, the old run used nondeterministic cuDNN,
and the cleaned data interfaces differ in annotation filtering and mask alignment.
Reusing the calibrated anchors avoids another source of randomness; the cleaned
release defaults to seed 0 and deterministic cuDNN settings.

Short synthetic training, epoch-boundary resume and cross-stage handoff are tested.
A complete 360-epoch IDD retraining is required to measure the resulting metrics;
the repository does not assert that such a retraining has already been performed.
