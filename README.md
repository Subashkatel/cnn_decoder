# CNN decoder for planar color codes

Training-data generation and a neural pre-decoder for native 4.8.8 color-code
memories. The pipeline is detector inputs, local neural corrections, residual
detectors, then classical cleanup. Tesseract, CPU BP+LSD, and optional NVIDIA GPU
cleanup are available. This is a research adaptation of NVIDIA's
pre-decoder. Check logical errors after cleanup as well as runtime; removing
more detector events alone does not establish an improvement.

## Setup

Use Linux with Python 3.11. For GPU training on Della:

```bash
git clone https://github.com/Subashkatel/cnn_decoder.git
cd cnn_decoder
bash scripts/setup.sh --cuda
source .venv/bin/activate
```

The required Noah circuit builder and NVIDIA model and optimizer sources are
included in [`third_party/`](third_party/README.md), with original licenses and
file fingerprints. No original ZIP, separate source download, saved dataset,
or access to the original workspace is required.

Noah's source defines the native 4.8.8 circuit, noise channels, and measurement
record maps. Our adapter uses Stim to propagate sampled faults through that
circuit and builds local correction targets and model tensors. The native
whole-fault path labels complete source outcomes that match one local action;
unmatched faults remain in the input for cleanup. NVIDIA's configurable neural
model and optimizer consume those tensors. The 6.6.6 data
generator and pretrained weights cannot be substituted directly: the geometry,
flag inputs, frame bookkeeping, and correction mapping differ. See the
[planar guide](training_data/planar_488/README.md) for the conventions and checks.

Setup creates an isolated environment, installs the CUDA 12.4 build of PyTorch,
the pinned Python dependencies, and the compatible Tesseract wheel. It imports
the bundled sources without running a GPU workload. Set
`SETUP_PYTHON=/path/to/python3.11` when Python 3.11 is outside your PATH.

Submit the small GPU check:

```bash
sbatch scripts/smoke_test.sbatch
```

It exports a tiny dataset, performs two real GPU optimizer steps, saves and
reloads the checkpoint, and checks residual decoding with both backends.
Outputs stay under `.runtime/smoke/`. This checks installation and execution;
it does not establish a decoding improvement.

For a Linux machine where you explicitly want a CPU demonstration instead:

```bash
bash scripts/setup.sh --cpu
```

This runs the same tiny check on the CPU. The provided classical cleanup
implementations use one CPU. GPU training on Della runs only inside Slurm.

## Generate data

```bash
python -m training_data atomic-training \
    --distance 3 --rounds 1 --shots 32 \
    --output .runtime/examples/planar_488_atomic
```

This exports the atomic trainer's nine input channels and complete-class labels,
along with physical source outcomes, detector and logical truth, class markers,
and the full correction dictionary. Labels have axes `(shot, valid class)`.
Each label column identifies one dense CNN output through its saved marker.
The NPZ, physical Stim circuit and JSON metadata include hashes and a checked
teacher residual. Read the [class data guide](training_data/planar_488/README.md#complete-fault-class-data)
for the mapping and logical-frame convention.

This CPU reference export is for inspecting data. GPU training generates fresh
batches and does not read this NPZ. NumPy and CUDA use separate random streams.
Keep larger exports inside a compute allocation. Generated files remain local
and are ignored. Use `python -m training_data atomic-training --help` for options.

`native-training` exports the separate four-head native format. Use it with the
native trainer, rather than the atomic class trainer. `noah-training` exports
the older six-input format.

## Code and tests

- `training_data/`: detector handling, data generation, model, and training jobs.
- `third_party/`: the required upstream source, configuration, and licenses.
- `tests/`: contracts checked against Stim and deterministic injected faults.
- `scripts/`: setup and Della Slurm launchers.
- `verification/`: reusable policy selection, runtime analysis, and benchmarking tools.
- `detector_playground.ipynb`: a small detector tutorial with no saved outputs.

Start with the [planar reading guide](training_data/planar_488/README.md).

```bash
python -m unittest discover -s tests -v
```

Tests generate their small samples at runtime. No saved dataset is needed.

For the notebook, install a kernel in your environment:

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name color-code-training-data \
    --display-name "Color code training data"
```

Select that kernel in VS Code. Clear notebook outputs before committing.

## Complete-fault class GPU training on Della

The atomic path predicts each complete detector-and-logical fault effect as
one correction class. It retains the nine native inputs and all flag detectors.
See the [class data and inference guide](training_data/planar_488/README.md#complete-fault-class-data)
for its labels, output layout and logical-frame convention.

```bash
sbatch scripts/train_atomic.sbatch --distance 7 --rounds 7 \
    --embedding colored --model-profile cascade_rf13 \
    --probability .003 --ema-decay .0001 --bf16
```

`--embedding colored` assigns each relative detector template one global output
channel across all four memory cases using the same slot budget (legacy
checkpoints use `--embedding local_rank`). `--model-profile cascade_rf13`
selects NVIDIA's RF13 bottleneck residual backbone (`wide_context` is the
legacy six-layer Conv3D default). For a short execution check, use
`--distance 3 --rounds 1 --steps 16 --batch-size 4 --loss-validation-shots 4`
instead.

Each new run initializes fresh feature weights and physical class-prior output
biases. Physical setup is compiled once inside the allocation; fresh full-noise
training batches are then sampled on CUDA. The job uses one MIG GPU and one CPU.
It saves `latest.pt` and `report.json` under `.runtime/atomic/JOB_ID/`.

To continue a run that checkpointed at its time budget:

```bash
ATOMIC_TRAINING_OUTPUT="$PWD/.runtime/atomic/JOB_ID" \
    sbatch scripts/train_atomic.sbatch \
    --resume "$PWD/.runtime/atomic/JOB_ID/latest.pt"
```

Resume restores the saved recipe, optimizer, RNG and averaged inference model.
It checks the physical responses and class markers before continuing. Reuse a
seed base for exact reproduction. Each run reserves six billion seed values;
independent experiments need nonoverlapping ranges, with bases at least
6,000,000,000 apart. Loss validation, policy selection and final testing
have separate sample streams. Completing training verifies execution; assess
learned logical accuracy on a separately selected policy and fresh final trials.

To start a new optimization run from an atomic checkpoint's averaged weights:

```bash
ATOMIC_TRAINING_OUTPUT="$PWD/.runtime/atomic/finetune" \
    sbatch scripts/train_atomic.sbatch \
    --initialize-from "$PWD/.runtime/atomic/SOURCE_JOB/latest.pt" \
    --distance 7 --rounds 7 --probability .001 \
    --learning-rate .00001 --seed-base 208611250000
```

Use the source model's distance, rounds and correction layout. Noise may change
when the detector and correction meanings still agree. This copies all learned
weights, including output biases, and starts a fresh optimizer and RNG. The
example seed range follows the atomic default range; check prior run ranges in
your workspace before treating an experiment as independent. Use `--resume`
to continue existing optimizer progress.

## Select and test complete-fault classes

Install the separate cleanup environment with `bash scripts/setup_gpu_cleanup.sh`.
The atomic comparison uses its own workers, rather than the native four-head
comparison. Run the following stages in order, waiting for each to finish.
Use the model's distance and rounds; the example evaluates a d7/r7 model at
`p=0.001`. The seed base must belong to your experiment's reserved range, with
its selection and test streams still unused.

```bash
sbatch scripts/prepare_atomic_comparison.sbatch \
    --checkpoints model=.runtime/atomic/JOB_ID/latest.pt \
    --phase validation --output .runtime/atomic_comparison/validation \
    --distance 7 --rounds 7 --probability .001 \
    --seed-base 202611250000 --shots-per-case 25000

sbatch scripts/compare_atomic.sbatch \
    --phase select --prepared .runtime/atomic_comparison/validation \
    --output .runtime/atomic_comparison/selection

sbatch scripts/prepare_atomic_comparison.sbatch \
    --checkpoints model=.runtime/atomic/JOB_ID/latest.pt \
    --phase test --output .runtime/atomic_comparison/test \
    --selection .runtime/atomic_comparison/selection/comparison.json \
    --distance 7 --rounds 7 --probability .001 \
    --seed-base 202611250000 --shots-per-case 25000

sbatch scripts/compare_atomic.sbatch \
    --phase test --prepared .runtime/atomic_comparison/test \
    --selection .runtime/atomic_comparison/selection/comparison.json \
    --output .runtime/atomic_comparison/final
```

Validation compares thresholds 0.5 and 0.9 with raw NVIDIA BP10+JOBS cleanup.
The default rule recommends an active policy only if it introduces no observed
new failures, has reliable outputs and takes less total stage time. Raw cleanup
remains eligible. `--selection-rule fewest_failures` instead ranks net logical
failures while retaining the reliability and time checks. Declare that rule
before viewing validation results. Neither rule guarantees future accuracy.

To evaluate half-precision inference, add `--inference-precision fp16` to
validation preparation. It rounds a separate model copy to FP16 and includes
input conversion in the measured neural time. Sigmoid and correction effects
retain FP32 arithmetic. Select precision using logical outcomes and total
time; final preparation automatically inherits the frozen precision.

To test a smaller GPU repair budget, pass
`--presets bp10-minllr-jobs-draw2-packed` to validation cleanup. This requests
two JOBS repair orderings after belief propagation. Select the budget using
logical outcomes and total stage time on validation data.

To compare that neural cleanup budget with a separately chosen raw decoder,
also pass `--reference-preset bp10-minllr-jobs-draw4-packed`. This example
compares raw four-draw decoding with neural corrections followed by two-draw
decoding. Validation measures the declared raw reference once per physical
case and freezes both decoder settings. Final cleanup inherits the reference.

Final preparation accepts only the selected checkpoint and policy, verifies
source, arithmetic and hardware settings, and draws from the separate test
stream. The report scores every shot, including residual histories with no
detector events but a logical error. Timings include neural inference,
correction conversion, transfers and cleanup. They are warmed bulk stage sums.

For several models, pass unique `name=path` entries to validation preparation.
They share identical physical histories even when trained at different noise
rates. Supply only the chosen entry at the final stage. Preserve the source,
environments, files and execution settings throughout the comparison. If a stage
returns exit 75, rerun the same command with `--resume`. Preparation saves whole
cases; cleanup saves whole decoder batches. Never redraw trials or reset output
directories to continue a partially completed comparison.

## Native whole-fault GPU training on Della

```bash
sbatch scripts/train_native.sbatch --model-profile compact_context
```

This trains the nine-input native correction model on fresh full-noise GPU
samples and saves resumable checkpoints under `.runtime/native/`. Use
`wide_context` for the wider model. See the
[native training guide](training_data/planar_488/README.md#train-native-whole-fault-targets)
for continuation and the target semantics. Cleanup selection and final testing
are separate from this training command.

Large physical response tables automatically use sparse GPU storage. Training
reports record the chosen format and table memory. Source compilation and model
memory remain part of the job budget.

For propagated-round training, the optional
[CPU setup cache](training_data/planar_488/README.md#prepare-native-setup)
compiles and verifies deterministic tables before reserving a GPU. Training
continues to sample fresh faults. Cache files stay under `.runtime/`.

## Select and test native GPU cleanup

Install the separate GPU cleanup environment, then submit the complete native
training and comparison workflow:

```bash
bash scripts/setup_gpu_cleanup.sh
python scripts/submit_native_loop.py
```

The launcher freezes source and submits GPU training followed by a dependent
GPU comparison job. Each job uses one GPU and one CPU, with a 45-minute limit.
The comparison selects a checkpoint and thresholds using validation data, then
generates a separate final cohort. It reports cleanup alone, the recommended
pipeline, and the best active neural candidate, including inference and transfer
costs. Bypass remains eligible when neural corrections do not help.

To compare a completed native training run directly:

```bash
sbatch scripts/compare_native.sbatch .runtime/native/TRAIN_JOB_ID
```

See the [native comparison guide](training_data/planar_488/README.md#select-and-test-native-cleanup)
for output paths, separate phase commands, and statistical limits. These GPU
jobs do not reserve a CPU reference job. Tesseract remains available separately.

## Older round-local tools

The `submit_planar_pilot.py` and `submit_training_loop.py` launchers use the
older round-local targets and six-input checkpoints. Their Tesseract, CPU
BP+LSD, and GPU comparisons remain available for reproducing those experiments.
`python -m training_data noah-training` exports that older six-input format.
See the [round-local guide](training_data/planar_488/README.md#train-and-evaluate-older-round-local-targets-in-separate-jobs).
Native checkpoint formats are checked explicitly and cannot be interchanged
with those older models.

Keep datasets, checkpoints, downloaded bundles, job logs, experiment reports,
and machine-specific settings local. Work on separate branches and use pull
requests for source changes. After a public-history reset, use a fresh clone
so older artifacts are not merged back into the repository.

## Research sources

- [Shutty, Denser Planar Color Codes](https://arxiv.org/abs/2609.21376).
- [Olle et al., Fast and accurate AI-based pre-decoders for color codes](https://arxiv.org/abs/2607.10058).
