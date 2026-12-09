"""Recorded whole-effect training settings and independent sample streams."""

from dataclasses import asdict, dataclass
from functools import lru_cache

from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDING, ATOMIC_EMBEDDINGS
from training_data.planar_488.atomic_model import ATOMIC_MODEL_PROFILES
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
from training_data.planar_488.jobs.native_configuration import NativeTrainingConfiguration
from training_data.planar_488.learning import CheckpointFormat
from training_data.planar_488.optimization import validate_optimizer_options


ATOMIC_CHECKPOINT_FORMAT = CheckpointFormat(ATOMIC_TARGET_SCHEMA, ATOMIC_EMBEDDING)


def atomic_checkpoint_format(embedding: str = ATOMIC_EMBEDDING) -> CheckpointFormat:
    """Bind a checkpoint to the atomic complete-effect schema and its slot embedding."""
    if embedding not in ATOMIC_EMBEDDINGS:
        raise ValueError(f"Unsupported atomic embedding: {embedding}")
    return CheckpointFormat(ATOMIC_TARGET_SCHEMA, embedding)


@lru_cache(maxsize=4)
def _seed_layout(seed_base):
    """Reuse the established six disjoint streams without native target semantics."""
    return NativeTrainingConfiguration(seed_base=seed_base)


@dataclass(frozen=True)
class AtomicTrainingConfiguration:
    """Train one shared nine-input CNN over both bases and both starting phases.

    New runs use fresh weights or an explicitly recorded atomic checkpoint.
    Model outputs are determined by
    physical fault classes, rather than a user-supplied number of channels.
    The probability here controls training and fixed loss validation only.
    Logical decoding policies need separate selection and final histories.
    """

    distance: int = 7
    rounds: int = 7
    probability: float = .003
    training_probability: float = .003
    batch_size: int = 64
    steps: int = 8192
    learning_rate: float = 1e-4
    optimizer: str = "lion"
    weight_decay: float = 1e-7
    learning_rate_schedule: str = "warmup_then_decay"
    warmup_steps: int = 100
    ema_decay: float = .999
    gradient_clip: float = 5.
    tf32: bool = True
    loss_validation_shots: int = 64
    seed_base: int = 202611250000
    initial_checkpoint_sha256: str | None = None
    embedding: str = ATOMIC_EMBEDDING
    model_profile: str = "wide_context"
    bf16: bool = False

    def __post_init__(self):
        validate_optimizer_options(self)
        _seed_layout(self.seed_base)
        if self.embedding not in ATOMIC_EMBEDDINGS:
            raise ValueError(f"Unsupported atomic embedding: {self.embedding}")
        if self.model_profile not in ATOMIC_MODEL_PROFILES:
            raise ValueError(f"Unsupported atomic model profile: {self.model_profile}")
        if self.distance < 3 or self.distance % 4 != 3:
            raise ValueError("Native distances must be 3, 7, 11, ...")
        if self.rounds < 1 or self.batch_size < 1 or self.loss_validation_shots < 1:
            raise ValueError("Rounds, batch size and validation shots must be positive")
        if not 0 < self.steps < 1_000_000_000:
            raise ValueError("Steps must fit the reserved training stream")
        if not 0 < self.training_probability <= .2:
            raise ValueError("Training probability must be in (0, .2] for SI1000")
        if self.probability != self.training_probability:
            raise ValueError("Loss validation uses the training noise probability")
        if self.initial_checkpoint_sha256 is not None:
            digest = self.initial_checkpoint_sha256
            hexadecimal = set("0123456789abcdef")
            if len(digest) != 64 or not set(digest) <= hexadecimal:
                raise ValueError("Initial checkpoint identity must be a SHA256 digest")

    def sample_seed(self, stream, *, case_index=0, offset=0):
        """Use a global step for training and a case/chunk index for evaluation."""
        layout = _seed_layout(self.seed_base)
        return layout.sample_seed(stream, case_index=case_index, offset=offset)


def record_atomic_configuration(configuration):
    """Preserve exact resume of legacy runs written before optional extensions."""
    recorded = asdict(configuration)
    if configuration.initial_checkpoint_sha256 is None:
        del recorded["initial_checkpoint_sha256"]
    if configuration.embedding == ATOMIC_EMBEDDING:
        del recorded["embedding"]
    if configuration.model_profile == "wide_context":
        del recorded["model_profile"]
    if not configuration.bf16:
        del recorded["bf16"]
    return recorded
