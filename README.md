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
sbatch scripts/train_atomic.sbatch --distance 7 --rounds 7
```

For a short execution check, use `--distance 3 --rounds 1 --steps 16
--batch-size 4 --loss-validation-shots 4` instead.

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
