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
[`atomic_identity.py`](atomic_identity.py). The native four-head workers use
their own checkpoint and comparison formats.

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

## Read the native path in this order

1. [`native_sampling.py`](native_sampling.py) combines the physical circuit,
   native action map, and chosen target protocol. `GpuNativeSampler` in
   [`gpu_native_sampling.py`](gpu_native_sampling.py) runs the same stages on CUDA.
2. [`code.py`](code.py) and [`generator.py`](generator.py) define native qubit
   order, CSS algebra, the circuit, and its noiseless measurement reference.
3. [`noise_response.py`](noise_response.py) compiles physical source effects;
   [`native_propagation.py`](native_propagation.py) observes the boundary frames
   used by the complete-source experimental targets.
4. [`native_corrections.py`](native_corrections.py) defines the nine inputs,
   four output channels, inference mask, and full detector/logical corrections.
5. [`whole_fault_targets.py`](whole_fault_targets.py) owns the default labels.
   The [experimental complete-source guide](#experimental-complete-source-round-targets)
   explains the alternative round-target compiler and its separate schema.
6. [`model.py`](model.py), [`learning.py`](learning.py), and
   [`jobs/train_native.py`](jobs/train_native.py) own the CNN, masked loss,
   GPU optimizer steps, and resumable training.
7. [`native_inference.py`](native_inference.py) produces residual detectors;
   [`jobs/prepare_native_comparison.py`](jobs/prepare_native_comparison.py) and
   [`jobs/compare_native.py`](jobs/compare_native.py) select on validation and
   evaluate a frozen choice on fresh trials with GPU cleanup.

`jobs/` holds worker entry points and their shared configuration and runtime helpers.
`jobs/native_configuration.py` owns native run settings and seed streams.
`jobs/configuration.py` serves the older round-local workers.
`jobs/runtime.py` owns allocation checks, provenance, and
signal/time handling. `jobs/check_gpu.py` is the short CUDA check.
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

To inspect the nine-input tensors used by the native trainer:

```bash
python -m training_data native-training \
  --distance 3 --rounds 3 --shots 32 \
  --target-protocol propagated_round_prototype
```

[`native_dataset.py`](native_dataset.py) exports `trainX`, `trainY`, the mask,
categorical source codes, detector/logical arrays, and each head's full effect.
The NPZ also includes residual detectors and logicals after all teacher
corrections. These are target checks, not predictions from a trained model.
The accompanying `.stim` circuit and JSON metadata identify the code, noise,
target schema, channel order, source versions, and file hashes. The default
output is `.runtime/examples/planar_488_native/`. Torch is unnecessary for
this CPU inspection. Run larger data exports inside a Slurm allocation.

The older six-input export is available from the project root:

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
`GpuNoiseSampler` or `GpuNativeSampler`. `response_storage_record()` on the
physical sampler reports the selected format and table bytes. Native training
and comparison reports record these choices; model and checkpoint semantics
stay the same. CPU response and target compilation still runs during setup.

[`native_corrections.py`](native_corrections.py) defines the experimental
`native_measurement_anchors_v1` action basis. Its heads are spatial Z/X
corrections and native X-plus-flag/Z record flips. `NativeCorrectionLayout`
provides nine-input placement, the inference mask, and each valid head's full
detector and logical effect. Record flips can change flags and logical signs.
The last two heads have different semantics from v4 temporal targets, so model
checkpoints must identify the action basis explicitly. This module defines
correction actions; choosing which physical faults to supervise is a separate
target-generation step.

[`whole_fault_targets.py`](whole_fault_targets.py) chooses complete categorical
source outcomes whose detector and logical effects match one native action.
Unmatched faults remain in the input and cleanup residual. Its distinct schema
is `planar_488_whole_fault_targets_v1`.
The experimental [`pauli_factor_targets.py`](pauli_factor_targets.py) also labels
matched parts of a source when no complete-source action matches. For example,
correcting X from a depolarizing Y fault leaves a valid Z outcome at that same
source. A fixed `Y_ERROR` cannot be split this way. Labels combine by parity,
without changing the physical sampler or correction layout. This protocol has
its own schema, `planar_488_pauli_factor_targets_v1`; its learned decoding benefit
must be established separately from physical consistency checks.
Different source histories can produce identical detector and logical effects
while receiving different factor labels. Teacher-label agreement therefore
does not determine decoding quality; compare actual cleanup outcomes as well.

[`native_sampling.py`](native_sampling.py) composes the source-only CPU
reference; [`gpu_native_sampling.py`](gpu_native_sampling.py) keeps physical
sampling, target construction, tensor encoding, and correction effects on CUDA.
The existing v4 worker has different label semantics; native batches use this
explicit API and a model constructed with `input_channels=9`.

```python
from training_data.planar_488.native_sampling import build_native_training_case

case = build_native_training_case(7, 7, "Z", 0, .003)
batch = case.sample(shots=32, seed=27182845001000)
```

Inside a Slurm GPU allocation, create `GpuNativeSampler(case)` and call its
`sample(shots=128, seed=...)` method. Both batch types expose `inputs`, `labels`,
`target_mask`, `source_codes`, `detectors`, `logical`, `schema`, and `embedding`.
Applying all teacher labels reconstructs the remaining physical noise after
eligible sources are removed. It does not require an empty detector stream.
Pass `target_protocol="pauli_factor"` to the case builder to inspect the
experimental labels. Their residual witness can retain an allowed partial
outcome at an original source. The default remains `whole_fault`.

### Experimental complete-source round targets

`target_protocol="propagated_round_prototype"` labels local groups for complete
source faults, including faults that need several spatial and record heads.
It compiles its tables directly from the bundled circuit source. No saved
dataset, private lookup file, test helper, or Torch installation is needed for
the CPU generator. The schema is
`planar_488_propagated_round_targets_prototype_v1`.

Read these files in order:

1. [`native_propagation.py`](native_propagation.py) observes isolated faults
   after reset noise and in fixed Hadamard coordinates. The shared Stim
   compiler still owns fault injection and circuit execution.
2. [`propagated_fault_targets.py`](propagated_fault_targets.py) groups complete
   categorical outcomes by their detector and logical effects. It prefers
   single-head matches, otherwise chooses a local spatial/record group.
3. [`propagated_round_targets.py`](propagated_round_targets.py) combines groups
   by XOR, then reduces each combined spatial frame by stabilizers.
4. [`gpu_round_reduction.py`](gpu_round_reduction.py) applies that same ordered
   reduction on CUDA through `GpuNativeSampler`.

The physical sampler, nine input channels, native correction map, and cleanup
pipeline stay the same. Applying every teacher correction preserves the exact
physical residual, including flags and the logical observable. Applying an
independent subset of heads does not guarantee removal of whole physical
faults. Correct teacher reconstruction is therefore insufficient to claim a
useful learned pre-decoder. Tests check distance-3 memory settings; allocated
source-equivalence checks also cover distance 7.

To generate a small CPU batch:

```python
from training_data.planar_488.native_sampling import build_native_training_case

case = build_native_training_case(
    3, 3, "Z", 0, .001, target_protocol="propagated_round_prototype",
)
batch = case.sample(shots=32, seed=27182855000300)
```

For a compact Della run with 8,388,608 generated training examples:

```bash
sbatch scripts/train_native.sbatch \
  --target-protocol propagated_round_prototype \
  --model-profile compact_context --distance 7 --rounds 7 \
  --training-probability .003 --probability .001 \
  --batch-size 512 --steps 16384 --learning-rate .0001
```

The training batch size is separate from the inference batch size. Record a
`--seed-base` for each experiment and preserve the generated training report.
Evaluate its saved checkpoints with the complete-only and packed-cleanup
options in [the comparison guide](#select-and-test-native-cleanup).

This is an experimental option. It does not change the default target protocol
or establish lower logical error rates. Its checkpoints use a separate schema
and cannot be loaded as whole-fault, Pauli-factor, or six-input checkpoints.

## Prepare native setup

The experimental propagated-round protocol can prepare its deterministic
physical-response and correction tables on a CPU allocation. GPU training
then loads these tables and continues drawing fresh categorical fault samples.

```bash
sbatch scripts/prepare_native_setup.sbatch .runtime/native_setup/d15 \
  --distance 15 --rounds 15 --training-probability .003 --probability .001
```

Wait for preparation to finish before submitting training with matching settings:

```bash
sbatch scripts/train_native.sbatch \
  --target-protocol propagated_round_prototype \
  --distance 15 --rounds 15 --batch-size 64 --steps 16384 --seconds 2300 \
  --training-probability .003 --probability .001 \
  --setup-cache .runtime/native_setup/d15
```

Preparation uses one CPU and 8 GB, with a 45-minute limit. It verifies every
saved array in bounded slices and compares actual sampled tensors after
reloading. Repeating the preparation command reuses verified completed cases.
The loader checks compilation source fingerprints, the rebuilt circuit and
layout, array checksums, source ordering and valid output heads. Missing or
stale cases raise an error; choose a new cache directory after compilation
source changes. Model settings and GPU storage choices are separate from the
compilation fingerprint.

[`native_setup_cache.py`](native_setup_cache.py) owns the cache format and
runtime lookup. Cache files use NumPy arrays and JSON metadata with pickle
disabled. No sampled histories or model weights are stored. Native training
reports record the cache file paths and hashes. Pass the same `--setup-cache`
when resuming a training job. For the comparison script, set
`NATIVE_SETUP_CACHE` to the absolute cache-directory path. The cache currently
supports `propagated_round_prototype`; other target protocols use source setup.

## Train native whole-fault targets

From the repository root, with the CUDA environment prepared, submit:

```bash
sbatch scripts/train_native.sbatch --model-profile compact_context
```

The job samples full physical noise and builds nine-channel inputs and native
correction labels on its allocated GPU. Use `wide_context` for the wider
six-layer model. Run settings and model snapshots are saved under
`.runtime/native/JOB_ID/`. `report.json` records the physical configuration,
independent seed streams, label format, input layout, and loss history.

Use `--target-protocol pauli_factor` on the trainer or
`scripts/submit_native_loop.py` to run the experimental labels through the same
training, validation selection, and final cleanup workflow. Checkpoints and
reports retain the selected protocol; resume discovers it and rejects changes
to its semantics. Existing whole-fault checkpoints retain their original
configuration identity and remain usable.

To resume a stopped run, keep its original output directory:

```bash
sbatch scripts/train_native.sbatch \
    --output .runtime/native/JOB_ID \
    --resume .runtime/native/JOB_ID/latest.pt
```

Resume reads the saved recipe and restores raw weights, averaged inference
weights, optimizer state, and CPU/CUDA randomness. Different training recipes
and older label/layout formats are rejected. An interrupted worker saves
`latest.pt` and returns exit code 75 to indicate that another allocation is
needed. The runtime budget may change between allocations.

Use `python -m training_data.planar_488.jobs.train_native --help` for settings.
Training loss measures prediction of the local targets. Checkpoint and threshold
selection for decoding must use separate validation trials, followed by fresh
final trials. This command does not run cleanup evaluation or establish an
improvement in logical error rate.

## Select and test native cleanup

After `bash scripts/setup_gpu_cleanup.sh`, submit a completed native run:

```bash
sbatch scripts/compare_native.sbatch \
    .runtime/native/TRAIN_JOB_ID .runtime/native_comparisons/my_run
```

The comparison prepares validation predictions, selects the checkpoint and
correction thresholds by actual cleanup outcomes, then generates separate final
trials. All native detectors, including flags, and full logical correction
effects are retained. The default backend is NVIDIA GPU BP with JOBS cleanup.

Large checkpoint and threshold sweeps can need several allocations. Preparation
saves complete physical cases; cleanup saves predictions after each original
64-row backend batch. Exit code 75 means progress was saved and the comparison
needs another allocation. Keep the same source, environments, settings and
explicit output directory, then resume:

```bash
NATIVE_RESUME=1 sbatch scripts/compare_native.sbatch \
    .runtime/native/TRAIN_JOB_ID .runtime/native_comparisons/my_run
```

Only run one writer for that output directory. Resume verifies saved content
hashes and the original request, skips completed work, and publishes a selection
only after every validation condition finishes. Preparation fingerprints our
package and the bundled Noah and NVIDIA source trees, so edits require a new
comparison output. It retains the original global
nonzero packing for the packed preset and physical batch positions for the
ordinary preset. It never infers logical success from zero detectors. Direct
phase commands accept `--resume` and `--seconds`; the launcher shares a
42-minute work budget across phases and leaves three minutes before the job
limit. Work stops at a complete case or cleanup batch boundary.

Resumed cleanup times sum measured batches across allocations. Extra warmups,
integrity checks and progress IO are excluded from that sum. These times
support validation selection; use matched repeated full-cohort measurements
for a runtime improvement claim.

To evaluate whole-shot acceptance with packed GPU cleanup:

```bash
NATIVE_CORRECTION_POLICIES="abstain complete_only_050" \
NATIVE_CLEANUP_PRESET=bp10-minllr-jobs-packed \
NATIVE_INFERENCE_PRECISION=fp16 \
sbatch scripts/compare_native.sbatch .runtime/native/TRAIN_JOB_ID
```

`complete_only_050` thresholds every head at 0.5, then keeps the predicted
action only if all residual detectors, including flags, are zero. Rejection
restores both detector and logical effects. This is an optional inference
rule in our adaptation. Zero detectors do not prove logical success.
[`native_inference.py`](native_inference.py) exposes `apply_native_correction`
without logical truth; `apply_native_policy` adds truth only for scoring.

The packed preset uses the same BP/JOBS settings as `bp10-minllr-jobs`. It
packs nonzero detector rows across batches and restores their original order.
Zero rows reuse the backend's actual logical prediction and reliability flag.
Both cleanup alone and the neural pipeline receive this same optimization.
Packing and parity checks are included in cleanup time. Keep the ordinary
preset when checking its per-shot equivalence on a new decoder configuration.

`NATIVE_CLEANUP_PRESET=bp10-minllr-jobs-draw1-packed` uses one JOBS column
ordering by forwarding `jobs_draws=1` to NVIDIA's GPU repair stage. The plain
`bp10-minllr-jobs-draw1` variant disables packing. The ordinary JOBS presets
retain the SDK's search defaults. Compare logical failures and total time
before selecting the smaller search budget.

`bp10-minllr-osd0` and `bp10-minllr-osd0-packed` combine GPU BP with host
OSD-0 repair. These and `bp60-osd0` use one host worker in this wrapper.
[NVIDIA's API reference](https://nvidia.github.io/cudaq-qec/api/qec/python_api.html)
distinguishes host OSD processing from the GPU JOBS search.

The launcher uses physical chunks and inference batches of 128, independently
of the training batch size. `NATIVE_PHYSICAL_CHUNK_SIZE` and
`NATIVE_INFERENCE_BATCH_SIZE` override them. Validation records these settings;
final preparation rejects changes. Direct preparation commands expose the
corresponding `--chunk-size` and `--inference-batch-size` options. Their
`--policies` filter applies only to validation and always retains bypass.

`NATIVE_INFERENCE_PRECISION=fp16` enables autocast only inside the neural
network. Logits return to FP32 before sigmoid and thresholding; infinite or
NaN half-precision logits abort inference. Physical sampling, geometry encoding
and binary detector/logical corrections keep their existing arithmetic.
The default `fp32` tensor path retains the training report's TF32 setting.
Direct preparation uses `--inference-precision fp16`. Validation records the
mode and final preparation rejects changing it. Because numerical predictions
can change, compare actual logical outcomes as well as total time.

Outputs are saved under `.runtime/native_comparisons/COMPARE_JOB_ID/`:
`selection/comparison.json` freezes the validation choice;
`comparison/comparison.json` reports the paired final outcomes and full pipeline
time. Bypass is eligible. A separate active-neural diagnostic is included when
at least one validation shot is actually changed. A policy that makes no
corrections cannot qualify through timing variation alone.
The recommendation requires zero observed paired worsenings and less total
time than cleanup alone with the same preset. The active diagnostic can fail
these conditions; it is reported for analysis, not recommended deployment.
Zero observed worsenings on finite validation data do not establish zero risk.

For training and dependent comparison together, use
`python scripts/submit_native_loop.py`. The launcher records both job IDs and
freezes the source under the printed run directory. It submits a finite pair
of one-GPU, one-CPU jobs, leaving QoS and CUDA assignment to Slurm. If training
stops at its budget, resume its checkpoint before submitting comparison again.

For custom runs, inspect the separate phase commands:

```bash
python -m training_data.planar_488.jobs.prepare_native_comparison --help
python -m training_data.planar_488.jobs.compare_native --help
```

The phases are validation preparation, cleanup selection, test preparation, and final cleanup.
Final preparation requires the completed selection report. Changed thresholds,
snapshot hashes, and training reports are rejected.

The reserved validation and test streams are disjoint from training and
calibration. Repeating a run with the same recorded settings repeats its
cohorts; changing chunk sizes does not establish independent data. Confidence
intervals and paired changes must be interpreted with the shot counts. Timings
include neural inference, correction projection, transfers and cleanup, while
excluding setup and simulation. They measure warmed batch throughput, not
single-shot feedback latency. This workflow does not establish an advantage
until a separate final cohort supports one.

## Train and evaluate older round-local targets in separate jobs

The pipeline is native 4.8.8 detectors, neural pre-decoder, residual detectors,
then the selected cleanup decoder. The pilot launcher below uses Tesseract.
The compact comparison loop also supports BP+LSD and optional NVIDIA GPU
cleanup; see the [project setup guide](../../README.md#older-round-local-tools).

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
