"""Recorded native training settings and independent physical sample streams."""

from dataclasses import asdict, dataclass

import torch

from training_data.planar_488.learning import CheckpointFormat, read_checkpoint
from training_data.planar_488.model import MODEL_PROFILES
from training_data.planar_488.native_comparison import NATIVE_MEMORY_CASES, validate_native_format
from training_data.planar_488.native_corrections import NATIVE_CORRECTION_EMBEDDING
from training_data.planar_488.optimization import validate_optimizer_options
from training_data.planar_488.native_protocol import native_target_schema
from training_data.planar_488.whole_fault_targets import WHOLE_FAULT_SCHEMA


CASES = NATIVE_MEMORY_CASES
NATIVE_CHECKPOINT_FORMAT = CheckpointFormat(WHOLE_FAULT_SCHEMA, NATIVE_CORRECTION_EMBEDDING)
SAMPLE_STREAMS = ("training", "loss_validation", "calibration", "selection", "test", "torch")
# Each case reserves a separate interval for stateless chunk seeds.
STREAM_SEED_SPACING = 1_000_000_000
CASE_SEED_SPACING = 100_000_000


@dataclass(frozen=True)
class NativeTrainingConfiguration:
    """Versioned nine-input training recipe; runtime budgets are separate."""

    distance: int = 7
    rounds: int = 7
    probability: float = .001
    training_probability: float = .003
    model_profile: str = "compact_context"
    batch_size: int = 128
    steps: int = 16000
    learning_rate: float = .0001
    optimizer: str = "lion"
    weight_decay: float = 1e-7
    learning_rate_schedule: str = "warmup_then_decay"
    warmup_steps: int = 100
    ema_decay: float = .999
    gradient_clip: float = 5.0
    tf32: bool = True
    seed_base: int = 202611230000
    target_protocol: str = "whole_fault"

    def __post_init__(self):
        validate_optimizer_options(self)
        native_target_schema(self.target_protocol)
        if self.distance < 3 or self.distance % 4 != 3:
            raise ValueError("This native construction requires distance 3, 7, 11, ...")
        if self.rounds < 1 or self.batch_size < 1:
            raise ValueError("Rounds and batch size must be positive")
        if not 0 < self.steps < STREAM_SEED_SPACING:
            raise ValueError("Steps exceed the reserved training seed stream")
        if self.model_profile not in MODEL_PROFILES:
            raise ValueError("Unknown native model profile")
        final_seed = self.seed_base + len(SAMPLE_STREAMS) * STREAM_SEED_SPACING - 1
        if not 0 <= self.seed_base <= final_seed < 2**64:
            raise ValueError("Reserved sample streams must fit unsigned 64-bit seeds")

    def sample_seed(self, stream: str, *, case_index: int = 0, offset: int = 0) -> int:
        """Training offsets are steps; evaluation offsets identify independent chunks."""
        if stream not in SAMPLE_STREAMS:
            raise ValueError("Unknown sample stream")
        if not 0 <= case_index < len(CASES):
            raise ValueError("Unknown basis/phase case index")
        if stream == "training":
            if case_index != 0 or not 0 <= offset < STREAM_SEED_SPACING:
                raise ValueError("Training uses one global step stream across all cases")
        elif not 0 <= offset < CASE_SEED_SPACING:
            raise ValueError("Chunk offset exceeds its reserved case seed stream")
        stream_index = SAMPLE_STREAMS.index(stream)
        stream_start = self.seed_base + stream_index * STREAM_SEED_SPACING
        return stream_start + case_index * CASE_SEED_SPACING + offset


def record_native_configuration(configuration: NativeTrainingConfiguration) -> dict:
    """Keep whole-fault checkpoint identity identical to the original saved recipe.

    The schema explicitly identifies whole-fault semantics. Omitting its default
    selector preserves exact resume of checkpoints written before the selector.
    Experimental protocols always record their name as well as their schema.
    """
    recorded = asdict(configuration)
    if configuration.target_protocol == "whole_fault":
        del recorded["target_protocol"]
    return recorded


def native_checkpoint_format(configuration: NativeTrainingConfiguration) -> CheckpointFormat:
    schema = native_target_schema(configuration.target_protocol)
    return CheckpointFormat(schema, NATIVE_CORRECTION_EMBEDDING)


def discover_native_configuration(path) -> NativeTrainingConfiguration:
    """Dispatch a supported format, then apply the shared strict checkpoint checks."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    validate_native_format(saved)
    configuration = NativeTrainingConfiguration(**saved["configuration"])
    recorded = record_native_configuration(configuration)
    checkpoint_format = native_checkpoint_format(configuration)
    read_checkpoint(path, recorded, "cpu", checkpoint_format=checkpoint_format)
    return configuration
