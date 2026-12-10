# Planar 4.8.8 training data

Our adaptation uses Noah's unchanged native-CZ SI1000 circuits and NVIDIA's
configurable Conv3D model. Native and atomic GPU training use nine inputs with
the `native_measurement_anchors_v1` input layout (channels 0 to 5 plus native
record presence and cycle phase). The compact-anchor local-target path uses
`planar_488_local_targets_v5` with `compact_data_anchors_v2` embedding (eight
inputs including binary `phase_0`/`phase_1` masks) and the
`deferred_round_local` target protocol (Algorithm 2 CSS fault deferral on top
of independent round-local propagation). Existing v4 (`round_local`) and v3
(`trajectory`) protocols remain selectable via `--target-protocol`; a
checkpoint cannot cross label versions or embeddings.
Older v2 checkpoints and tensors are incompatible and are rejected when loading.
This is an adaptation, not a reproduction of NVIDIA's complete training recipe.

## Complete-fault class data

The atomic data path gives one label to a complete physical fault effect.
This keeps the correlated components of that correction together. It uses
Noah's native circuits and the same nine detector/geometry inputs. Our class
labels and output layout are a separate adaptation of NVIDIA's configurable
CNN, rather than its original four-head training targets.

Stim supplies each physical channel outcome's detector and logical-observable
changes through [`noise_response.py`](noise_response.py). Outcomes with equal
complete effects share a class. The class compiler uses those physical
responses directly, so the atomic path needs no round-local target compiler.

For a small CPU example, run this from the repository root:

```python
from training_data.planar_488.atomic_sampling import build_atomic_training_cases

cases = build_atomic_training_cases(distance=3, rounds=1, probability=0.003)
case = cases[0]
batch = case.sample(shots=16, seed=1)
inputs = batch.inputs
labels = batch.labels
correction = case.correction_effect(labels)
residual_detectors = batch.detectors ^ correction.detectors
remaining_logical = batch.logical ^ correction.logical
```

The builder reads bundled source and compiles its physical responses. It needs
no saved datasets or checkpoints. The four cases are X/phase-0, X/phase-1,
Z/phase-0 and Z/phase-1. They share an output channel count and retain every
native flag detector. Explore large CPU data setups in a Slurm CPU allocation.
The GPU training job compiles its own physical setup once inside its allocation.

Inputs have axes `(shot, input_channel, time, row, column)`. Labels have axes
`(shot, valid_class)`. Label column `j` belongs to
`case.valid_class_indices[j]`; its dense CNN output location is
`case.marker_positions[j]`, with coordinates `(channel, time, row, column)`.
The decoder must gather those locations before computing the training loss.
The packed class table retains both detector changes and logical-frame changes.
Logical truth and source codes are for training and evaluation, not inference.

[`atomic_targets.py`](atomic_targets.py) owns whole-effect classes and their
correction map. [`atomic_layout.py`](atomic_layout.py) owns local marker placement
and checks slot consistency across the four cases.
[`atomic_sampling.py`](atomic_sampling.py) combines them with the native physics.
Unsupervised or out-of-field faults remain in the physical inputs for cleanup.
A true class subset can erase whole actual source outcomes; false neural
predictions have no such guarantee. Check final logical outcomes after cleanup,
as well as runtime, when selecting a trained model.

[`gpu_atomic_sampling.py`](gpu_atomic_sampling.py) samples full physical channels
on CUDA and computes the same class-parity labels.
[`atomic_model.py`](atomic_model.py) supports NVIDIA's six-layer `wide_context`
CNN and bottleneck `cascade_rf13` (`PreDecoderModelMemory_Cascade`) backbone,
initializes output biases from exact class priors and computes loss only at
valid markers. [`atomic_layout.py`](atomic_layout.py) supports both the legacy
anchor-local slot order (`local_rank`) and translation-consistent global
template coloring (`colored` / `atomic_template_coloring_v1`), which gives each
relative detector template one output channel across all four memory cases using
the same slot budget. [`jobs/train_atomic.py`](jobs/train_atomic.py) owns fresh
training (`--embedding colored --model-profile cascade_rf13 --bf16`) and exact
checkpoint continuation. Its configuration and independent seed streams live in
[`jobs/atomic_configuration.py`](jobs/atomic_configuration.py). Use the
repository's [atomic Slurm command](../../README.md#complete-fault-class-gpu-training-on-della)
to launch or resume it. `python -m training_data.planar_488.jobs.train_atomic --help`
lists the bounded training options.

[`atomic_inference.py`](atomic_inference.py) also provides
`apply_atomic_complete_only` (`complete_050` in comparison runs), which accepts
the neural correction on a shot only when it clears every residual detector to
zero and leaves partially cleared shots unmodified for classical cleanup.

`--initialize-from` starts a new run from a source atomic checkpoint's averaged
weights. The checksum is recorded in the new configuration. Every physical
response, class lookup, input geometry and marker must agree; only the circuit
hash may change when the noise probability changes. Optimizer momentum and RNG
start from the new recipe. `--resume` restores them from the current run instead.
Fresh runs without initialization retain their original checkpoint identity.

For detector-only inference, use [`atomic_inference.py`](atomic_inference.py)
inside an allocated GPU job:

```python
from training_data.planar_488.atomic_inference import AtomicPredecoder

predecoder = AtomicPredecoder.from_checkpoint(checkpoint_path)
prediction = predecoder.predict_batch(
    detectors, basis="Z", start_phase=0, threshold=0.9,
)
residual_detectors = prediction.residual_detectors
logical_correction = prediction.logical_correction
```

`detectors` has axes `(shot, native_detector)`, including all flag detectors.
Bound each call's shot count to fit GPU memory. Choose its threshold on separate
validation data. A threshold of one abstains. Inference uses
[`gpu_atomic_actions.py`](gpu_atomic_actions.py) for the known input geometry,
valid marker readout and complete correction effects. It allocates no physical
noise generator and accepts no injected fault codes or logical truth.

Pass the residual detectors to cleanup. If cleanup predicts logical value `l`,
the prediction for the original history is `l XOR logical_correction`.
Score that result against the original logical truth and retain cleanup's
reliability flags. Checkpoint loading binds the model to its physical effects,
native input geometry and class-marker order through
[`atomic_identity.py`](atomic_identity.py). The v5 deferred round-local
workers use their own checkpoint and comparison formats.

The [atomic comparison commands](../../README.md#select-and-test-complete-fault-classes)
prepare one shared physical cohort for multiple models, select on validation
logical outcomes and total stage time, then test one frozen choice using a
separate sample role. [`atomic_comparison.py`](atomic_comparison.py) owns the
format and selection contracts. Preparation uses PyTorch; cleanup uses the
separate NVIDIA SDK environment and does not import PyTorch.

`--probability` and `--training-probability` use Noah's SI1000 parameter `p`,
the depolarizing probability after a CZ gate. Reset flips occur with probability
`2p`, premeasurement flips with `5p`, and single-qubit Clifford and ordinary idle
depolarization with `p/10`. Reset and readout moments add independent `2p`
depolarization to every qubit not being reset or measured, including qubits with
concurrent gates. At `p=0.001`, reset flips are therefore `0.002` and measurement
flips are `0.005`. The implementation is Noah's
[`decorate_si1000`](../../third_party/noah/src/vendor/_triangle488/native.py),
matching [Appendix A of his paper](https://arxiv.org/pdf/2609.21376v3#page=14).
[NVIDIA's Section IV](https://arxiv.org/pdf/2607.10058v1#page=9) uses a different
circuit-noise model, so equal `p` values do not imply equal training conditions.

## Read the codebase in this order

1. [`code.py`](code.py) and [`generator.py`](generator.py) define native qubit
   order, CSS algebra, the circuit, and its noiseless measurement reference.
2. [`noise_response.py`](noise_response.py) and [`categorical_noise.py`](categorical_noise.py)
   compile exact physical source effects and correlated Pauli outcomes.
3. **Atomic complete-effect pipeline:** [`atomic_targets.py`](atomic_targets.py),
   [`atomic_layout.py`](atomic_layout.py), [`atomic_sampling.py`](atomic_sampling.py),
   [`gpu_atomic_sampling.py`](gpu_atomic_sampling.py), [`gpu_atomic_actions.py`](gpu_atomic_actions.py),
   [`atomic_model.py`](atomic_model.py), [`atomic_inference.py`](atomic_inference.py),
   [`jobs/train_atomic.py`](jobs/train_atomic.py), [`jobs/prepare_atomic_comparison.py`](jobs/prepare_atomic_comparison.py),
   and [`jobs/compare_atomic.py`](jobs/compare_atomic.py).
4. **Unified 2-component GPU decoder (`3D CNN -> Soft-Prior BP + OSD-CS`):**
   [`soft_handoff.py`](soft_handoff.py), [`triton_bp.py`](triton_bp.py),
   [`fast_osd.py`](fast_osd.py), [`unified_decoder.py`](unified_decoder.py),
   [`fast_inference.py`](fast_inference.py), and [`nvidia_cleanup.py`](nvidia_cleanup.py).
   Collaborators can reproduce our full universal multi-distance workflow in three
   commands without touching `.runtime/`:
   - **Train one universal multi-`d`, multi-`p` model:**
     `python -m training_data.planar_488.jobs.train_atomic --output <ckpt_dir> --model-profile cascade_rf13_ln --distances 7 11 15 --probabilities 0.001 0.002 0.003 0.004 --bf16 --compile`
   - **Evaluate & export `LedgerRecord` JSONs (including zero-shot `d = 19`):**
     `python -m training_data.planar_488.jobs.compare_atomic --mode unified --checkpoint <ckpt_dir>/best.pt --distances 7 11 15 19 --probabilities 0.001 0.002 0.003 0.004 --shots 65536 16384 8192 4096 --split final_test --output <eval_dir>`
     (and optionally `--mode cudaq_reference --output <eval_dir>` in the GPU cleanup venv for matched standalone CUDA-Q `bp10-minllr-jobs-draw4` comparison).
   - **Generate publication PNG + PDF figures:**
     `python -m training_data.planar_488.jobs.plot_results --ledger <eval_dir>/ledger --out <eval_dir>/figures`
5. **v5 deferred round-local pipeline:** [`trajectory.py`](trajectory.py),
   [`targets.py`](targets.py), [`tensors.py`](tensors.py), [`jobs/train.py`](jobs/train.py),
   [`jobs/prepare_comparison.py`](jobs/prepare_comparison.py), and [`jobs/compare.py`](jobs/compare.py).
6. **Shared backbones, ledger, and plotting:** [`model.py`](model.py),
   [`learning.py`](learning.py), [`optimization.py`](optimization.py),
   [`plotting.py`](plotting.py), and [`jobs/plot_results.py`](jobs/plot_results.py).

`jobs/` holds worker entry points and their shared configuration and runtime helpers.
`jobs/atomic_configuration.py` owns atomic run settings and seed streams.
`jobs/configuration.py` serves the v5 and round-local workers.
`jobs/runtime.py` owns allocation checks, provenance, and signal/time handling.
`jobs/check_gpu.py` is the short CUDA check.
`dependencies.py` loads the bundled Noah circuit builder and NVIDIA model from
`third_party/`, and the compatible project-local Tesseract package. BP+LSD uses
`bp_cleanup.py`; both backends retain every native flag detector.
`training_data/reports.py` owns atomic JSON publication and content hashes.

## Older round-local frames, labels, and the opening reference

`Trajectory.frames` uses `(shot, boundary, X/Z, data_qubit)` axes. Boundaries
are captured after each ancilla-reset moment, including its data wait noise.
The final frame is captured before the final data measurement, after closing
rotations and premeasurement noise. This places reset-wait errors at the
boundary whose detector sees them.

The simulator jointly samples physical Pauli channels. Stabilizer randomization
is disabled to choose a fixed frame gauge. `measurement_flips` are noise flips
relative to a noiseless reference, not full physical measurement outcomes.
Hadamard coordinates and accumulated record byproducts are removed from the
physical frames. A second simulator draws the same faults and propagates each
interval's new faults separately. Only this auxiliary simulator's data frame is
cleared after each input-boundary snapshot; physical detector and logical
samples are unchanged. Its corrected contributions define the spatial labels:

```text
e[t] = corrected contribution from the faults in interval t
D[t] = H e[t] XOR m[t] XOR m[t-1]
```

The syndrome and logical class of each contribution must equal those of the
physical frame difference. Directly labeling `F[t] XOR F[t-1]`, as v3 did, can
include stabilizer changes caused by older faults. Local weight reduction
does not always erase this history. The regression in
[`test_round_local_targets.py`](../../tests/test_round_local_targets.py) gives
identical late CNN inputs but different v3 targets, then verifies that v4
removes the conflict. This implements the independent-propagation principle in
[NVIDIA's Algorithm 3, Section III.3](https://arxiv.org/html/2607.10058v1#S3.SS3).
In v5 (`deferred_round_local`), a precomputed single-cycle backward fault table
maps each fired 1- or 2-qubit noise event in round `k` to its canonical end-of-round
`(X, Z)` data error and round-`k` face syndrome, and routes its X and Z CSS
components independently to boundary `k` or `k+1` (choosing whichever yields fewer
temporal residual bits). This ports NVIDIA's Algorithm 2 fault deferral and
Y-error splitting to Noah's alternating-phase 4.8.8 schedule (tested in
[`test_fault_deferral.py`](../../tests/test_fault_deferral.py)) while preserving
all exact detector-reconstruction and logical-class contracts.

X checks detect Z errors and Z checks detect X errors. Full weight-4/8 face
stabilizers reduce spatial labels without changing syndrome or logical class.
Weight reduction precedes lexicographic tie fixing. Exact row-space membership
clears stabilizer-only targets; other cosets use a local heuristic, not an
exhaustive minimum-weight canonicalization.

For the prepared basis, the opening temporal reference follows the known
preparation. For the other basis, it is the first cycle's input-record parity
XOR the corrected input-frame syndrome. This uses that cycle's faults rather
than choosing a reference from future rounds. A single flipped record therefore
does not create a chain of labels in later rounds. The measured final temporal
boundary must independently close to zero.

A temporal head represents the interval between boundaries `t` and `t+1`.
It is supervised when either endpoint is observed, including the opening
interval of the unprepared basis. Masking that opening head would remove a
necessary correction. Temporal heads at the final boundary are excluded.
Spatial components commuting with preparation/readout are excluded at both
endpoints because those corrections affect neither detectors nor the logical
observable. Raw arrays retain them for inspection; loss and inference use the
mask.

Every generated batch verifies the actual masked model heads, not only the
unencoded labels. Their effects reconstruct every face detector and final
logical flip. Flag detectors remain unchanged and are passed to cleanup.
The local-target convention is still an adaptation; equivalence to all of
NVIDIA's delayed-fault and propagation protocols is not claimed.

## Compact tensors

Native data rows are two physical units apart. Compressing that spacing gives
a `d x d` grid, without quarter-unit centers enlarging it. Each face is assigned
to a distinct supporting data site near its center. Flags use distinct nearby
data anchors within each phase. Different channel types may share a site.
At distance 7, 31 data sites occupy a 7x7 grid.

The eight compact-anchor inputs are X/Z events, X/Z geometric presence, flag
events, flag presence, and binary `phase_0`/`phase_1` active data-site masks
for each extraction round (zero on empty grid corners and the final readout
boundary). Face presence is weighted by face weight divided by 8, adapting the
paper's normalized-weight convention to this family. Flag presence is binary.
The four outputs are Z/X spatial differences and X/Z temporal corrections.
`target_mask` broadcasts over shots and excludes padding and undefined targets.

The pilot uses four 3x3x3 convolutions with widths 64,64,64,4, GeLU activation,
and dropout 0.01. Its spatial radius is 4; the worker verifies that it covers
the mapped face supports. Geometry coverage is necessary but does not prove
that every target can be inferred accurately from a local observation window.

## Generate and inspect

The compact-anchor round-local export is available from the project root:

```bash
python -m training_data noah-training \
  --distance 3 --rounds 3 --basis Z --start-phase 0 --shots 32
```

NPZ exports contain inputs, labels, masks, physical boundary frames,
independently propagated spatial contributions, the opening reference, record
flips, spatial/temporal targets, and original detector and logical arrays.
JSON records schema, target protocol, anchors, source hashes, and conventions.
The NumPy/Stim notebook can inspect these without Torch.

[`categorical_noise.py`](categorical_noise.py) samples complete physical channel
outcomes, including all fifteen two-qubit Paulis. For source-level checks,
[`noise_response.py`](noise_response.py) compiles their exact detector and
logical effects directly from the circuit. `compile_noise_responses(circuit)`
returns a table whose `evaluate_codes(source_codes)` method reproduces those
effects by binary parity. This needs no saved simulation cache and does not
define or change the training labels.

[`gpu_noise.py`](gpu_noise.py) provides `GpuNoiseSampler(response_table)` for
CUDA sampling. Its `sample(shots=..., seed=...)` returns full source codes,
detector flips, and logical flips as GPU tensors. Source codes retain each
two-qubit channel's categorical correlation. CPU and GPU random generators have
different streams; shared uniform draws provide the exact comparison between
their channel mappings. This physical sampler does not supply training targets.

Physical response tables use dense storage up to 256 MiB and sparse output
rows above that size. This bounds the large table allocation during multi-case
setup while preserving the same source draws and detector/logical effects.
Sparse storage is a memory tradeoff and can run more slowly. To choose storage
explicitly, pass `response_storage="dense"` or `response_storage="sparse"` to
`GpuNoiseSampler` or `GpuAtomicSampler`. `response_storage_record()` on the
physical sampler reports the selected format and table bytes. Atomic training
and comparison reports record these choices; model and checkpoint semantics
stay the same. CPU response and target compilation still runs during setup.

[`native_corrections.py`](native_corrections.py) defines the nine-input detector
and flag placement (`NATIVE_INPUT_CHANNELS`) used by the atomic complete-effect
pipeline. The earlier four-head native prototype has been removed in favor of
the atomic complete-effect pipeline (above) and the v5 deferred round-local
pipeline (below).

## Train and evaluate older round-local targets in separate jobs

The pipeline is native 4.8.8 detectors, neural pre-decoder, residual detectors,
then the selected cleanup decoder. The pilot launcher below uses Tesseract.
The compact comparison loop also supports BP+LSD and optional NVIDIA GPU
cleanup; see the [project setup guide](../../README.md#deferred-round-local-v5-and-round-local-tools).

```bash
python scripts/submit_planar_pilot.py
```

The submission helper requests GPU training and a CPU evaluation job dependent
on successful training. GPU training requests one MIG GPU for 45 minutes, with
a 25-minute worker budget. Cleanup requests one CPU for 4 hours, with a
235-minute worker budget. Neither job depends on Della's overtime allowance.
QoS and CUDA device assignment remain under Slurm's control.

Training uses fresh batches and distinct calibration, validation, and test seed
ranges. Configuration rejects overlapping ranges. Checkpoints include weights,
optimizer, RNG states, schema, and embedding. Validation chooses the checkpoint
by masked loss and a correction threshold by face density subject to 95%
empirical target precision. Abstention is reported explicitly. This threshold
rule is a heuristic, not a guarantee about logical error rates.

For recipe studies, [`verification/tune_training_study.py`](../../verification/tune_training_study.py)
selects a correction threshold using paired cleanup-validation outcomes and
times, with abstention as a fallback. It reports deadline misses separately
from known logical failures. Pass its completed, checkpoint-bound report to
the evaluation command with `--policy PATH`. Reusing validation shots for
threshold selection does not make them an independent performance test.
The tuner accepts either shared `--thresholds` or repeated
`--threshold-pair SPATIAL TEMPORAL` probability cutoffs, including `1 1` for
abstention. Separate cutoffs follow NVIDIA's distinction between data and
syndrome correction thresholds. They change which predicted corrections are
applied; the detector-to-neural-to-residual-to-cleanup pipeline stays the same.

Every 4,000 steps also publishes the exact current model in
`milestones/step_004000/`, `milestones/step_008000/`, and so on. Each snapshot
contains `best.pt` and its own `report.json`, with a threshold selected from the
same validation data, per-head precision/recall, and residual event counts.
The snapshot is marked `fixed_training_step`; the parent run's `best.pt` still
selects by validation loss. The CPU evaluation script accepts a snapshot
directory as its training-output argument.

Training reports and checkpoints live in `verification/pilot_runs/JOBID/`.
CPU evaluation writes an `evaluation/` subdirectory. It compares cleanup alone
and pre-decoder plus cleanup on the same shots. It checks for stop signals
between paired shots, preserves completed prefixes, and can resume without
resampling or recounting completed shots. For an interrupted evaluation:

```bash
sbatch scripts/evaluate_planar_pilot.sbatch verification/pilot_runs/TRAIN_JOBID --resume
```

Use the same output directory, checkpoint, threshold, and sampling configuration
when resuming. Changing a batch size or seed does not create independent
continuation data. The decoder version and settings are part of the resume
identity. Low-confidence cleanup decodes count as failures; shots are never
silently discarded. Per-head precision/recall and
paired logical outcomes are reported, with per-case Wilson intervals.
New evaluation NPZ files also preserve each shot's cleanup durations for both
pipelines. Unknown historical timings remain NaN when an older prefix resumes.
Case reports separately measure CPU neural inference and correction conversion;
these are not GPU latency measurements. If the selected policy abstains, the
baseline result is reused, so zero extra cleanup time is not a speedup.
[`verification/analyze_paired_evaluation.py`](../../verification/analyze_paired_evaluation.py)
summarizes a completed evaluation with `--evaluation-output PATH`. It separates
face-event and all-detector reduction, includes CPU pre-decoder overhead, and
uses a paired bootstrap within each basis/phase to describe shot uncertainty.
Those intervals do not include hardware variation or model-selection effects.

Tesseract decodes the full native hypergraph DEM, flags included, with Noah's
published search from `data/decoder_configs.json`: beam 20 with climbing, 21
orderings from each of the BFS, coordinate, and index sources, seed 518278944,
and a 1,000,000 queue limit. Runtime depends strongly on the syndrome and CPU;
fewer detection events do not guarantee a faster residual search. The
installed compatible wheel,
[`0.1.1.dev20260822020007`](https://pypi.org/project/tesseract-decoder/0.1.1.dev20260822020007/),
predates Noah's pinned source
[`024db1d3b5b0`](https://github.com/quantumlib/tesseract-decoder/commit/024db1d3b5b038f565c476dd1b51885271f7b0bf).
That revision changed detector-order generation, so matching these search
settings does not reproduce the paper's decoder runs. Residual probabilities
are not learned or reweighted. A small pilot cannot establish decoding
improvement or threshold behavior.

NVIDIA's paper uses Chromobius. This adaptation supports Tesseract and BP+LSD
for the native flagged detector model. Select BP+LSD with `--cleanup bp_lsd`
when evaluating or tuning. Compatibility with stock Chromobius is not provided.

For short CUDA and pipeline verification:

```bash
sbatch scripts/verify_planar_gpu.sbatch
```

That job runs CPU/GPU output/gradient checks, checkpoint reloads, and a
12-step fresh-data smoke run. It is not full training. CPU cleanup is submitted
separately using its completed training directory. Runtime setup, when needed:

```bash
bash scripts/setup_tesseract.sh
```

This installs only the pinned compatible decoder wheel under `.runtime/`.
It does not change the shared Torch environment or require manual `PYTHONPATH`.
