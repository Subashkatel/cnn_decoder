"""Predict whole-fault corrections from detectors, retaining the complete logical frame."""

import copy
from dataclasses import dataclass
import math

import torch

from training_data.planar_488.atomic_identity import (
    case_fingerprints,
    require_compatible_palette,
    require_same_case_meanings,
)
from training_data.planar_488.atomic_layout import (
    ATOMIC_COLORED_EMBEDDING,
    ATOMIC_EMBEDDING,
    deserialize_template_slot_map,
)
from training_data.planar_488.atomic_model import build_atomic_predecoder, output_slot_priors
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.gpu_atomic_actions import GpuAtomicActionMap
from training_data.planar_488.jobs.atomic_configuration import (
    AtomicTrainingConfiguration,
    atomic_checkpoint_format,
)
from training_data.planar_488.jobs.runtime import configure_precision
from training_data.planar_488.learning import require_finite, validate_checkpoint
from training_data.planar_488.native_corrections import (
    DETERMINISTIC_RECORD_PLACEMENT,
    LEGACY_RECORD_PLACEMENT,
)


def read_atomic_checkpoint(checkpoint, expected_configuration=None, device="cpu"):
    """Load any supported atomic checkpoint once (weights_only=True) and validate its format."""
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    return validate_checkpoint(
        saved, expected_configuration,
        checkpoint_format=atomic_checkpoint_format(saved.get("embedding")),
    )


class Float16InferenceModel(torch.nn.Module):
    """Round a separate weight copy and include input conversion in each forward."""

    def __init__(self, reference_model):
        super().__init__()
        self.model = copy.deepcopy(reference_model)
        self.model.half()

    def forward(self, inputs):
        converted_inputs = inputs.to(dtype=torch.float16)
        return self.model(converted_inputs)


def prepare_inference_model(model, inference_precision):
    """Preserve FP32 weights or create the explicit rounded FP16 inference copy."""
    if inference_precision == "fp32":
        return model
    if inference_precision == "fp16":
        converted = Float16InferenceModel(model)
        converted.eval()
        converted.requires_grad_(False)
        return converted
    raise ValueError("Unsupported atomic inference precision")


@dataclass(frozen=True)
class AtomicPrediction:
    """Residual detectors, known correction-frame change, and selected class markers.

    Cleanup returns a logical prediction for the residual detectors. XOR that
    prediction with logical_correction to obtain the prediction for the
    original detector history. Logical truth is used only when scoring it.
    All tensors remain on the allocated GPU and preserve input shot order.
    """

    residual_detectors: torch.Tensor
    logical_correction: torch.Tensor
    selected_classes: torch.Tensor


@torch.no_grad()
def atomic_class_logits(model, action_map, detectors):
    """Encode observed detectors and gather raw valid-class logits from an inference model."""
    observed = torch.as_tensor(detectors, device=action_map.device)
    inputs = action_map.encode_inputs(observed)
    dense_logits = model(inputs)
    valid_logits = action_map.read_logits(dense_logits)
    require_finite(valid_logits, "atomic inference logits")
    return observed.bool(), valid_logits.float()


@torch.no_grad()
def atomic_class_probabilities(model, action_map, detectors):
    """Encode observed detectors and gather probabilities from an inference model."""
    observed, valid_logits = atomic_class_logits(model, action_map, detectors)
    probabilities = torch.sigmoid(valid_logits)
    return observed, probabilities


@torch.no_grad()
def apply_atomic_threshold(action_map, observed, probabilities, threshold):
    """Apply one fixed policy without measured logical truth or source outcomes."""
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Select a finite probability threshold in (0, 1]")
    selected = probabilities > threshold
    detector_change, logical_change = action_map.correction_effect(selected)
    residual = observed ^ detector_change
    return AtomicPrediction(
        residual_detectors=residual, logical_correction=logical_change, selected_classes=selected,
    )


@torch.no_grad()
def apply_atomic_complete_only(action_map, observed, probabilities, threshold):
    """Keep thresholded corrections on a shot only when all residual detectors clear to zero."""
    prediction = apply_atomic_threshold(action_map, observed, probabilities, threshold)
    cleared = ~prediction.residual_detectors.any(dim=1)
    residual = torch.where(cleared[:, None], prediction.residual_detectors, observed)
    logical = torch.where(
        cleared[:, None], prediction.logical_correction, torch.zeros_like(prediction.logical_correction),
    )
    selected = torch.where(cleared[:, None], prediction.selected_classes, torch.zeros_like(prediction.selected_classes))
    return AtomicPrediction(
        residual_detectors=residual, logical_correction=logical, selected_classes=selected,
    )


class AtomicPredecoder:
    """Run one shared CNN with a case-specific, complete native detector/action map."""

    def __init__(self, model, cases, device="cuda:0", *, inference_precision="fp32"):
        self.device = torch.device(device)
        reference_model = model.to(self.device)
        reference_model.eval()
        reference_model.requires_grad_(False)
        self.model = prepare_inference_model(reference_model, inference_precision)
        self.inference_precision = inference_precision
        self.actions = {}
        for case in cases:
            physical = case.physical_case
            identity = (physical.basis, physical.start_phase)
            self.actions[identity] = GpuAtomicActionMap(case, self.device)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint,
        device="cuda:0",
        *,
        cases=None,
        distance=None,
        rounds=None,
        probability=None,
        inference_precision="fp32",
    ):
        """Load known physics, or apply a universal-palette checkpoint to any target distance.

        Supplied cases avoid repeated compilation when several models decode
        the same physical cohort. Legacy single-distance checkpoints enforce
        exact case meaning agreement; universal-palette checkpoints validate
        against their embedded template_palette and load seamlessly at unseen d.
        """
        saved = read_atomic_checkpoint(checkpoint, None, "cpu")
        settings = dict(saved["configuration"])
        expected_cases = settings.pop("atomic_cases", None)
        expected_palette_sha = settings.pop("template_palette_sha256", None)
        record_placement = settings.pop("record_placement", LEGACY_RECORD_PLACEMENT)
        for meta_key in ("distances", "distance_weights", "training_probabilities", "probability_weights"):
            settings.pop(meta_key, None)
        settings.setdefault("embedding", saved.get("embedding", ATOMIC_EMBEDDING))
        configuration = AtomicTrainingConfiguration(**settings)
        saved_palette = saved.get("template_palette")

        if expected_palette_sha is not None and saved_palette is None:
            raise ValueError("Checkpoint configuration declares a universal palette, but template_palette is missing")

        if saved_palette is not None:
            if expected_palette_sha is not None and saved_palette.get("sha256") != expected_palette_sha:
                raise ValueError("Checkpoint configuration palette digest disagrees with saved template_palette")
            template_slot, slot_count = deserialize_template_slot_map(saved_palette)
            if cases is None:
                target_d = configuration.distance if distance is None else int(distance)
                target_r = (
                    (target_d if distance is not None else configuration.rounds)
                    if rounds is None else int(rounds)
                )
                target_p = configuration.training_probability if probability is None else float(probability)
                cases = build_atomic_training_cases(
                    target_d, target_r, target_p,
                    embedding=ATOMIC_COLORED_EMBEDDING,
                    template_slot_map=template_slot,
                    output_slots=slot_count,
                    record_placement=record_placement,
                )
            else:
                require_compatible_palette(saved_palette, cases)
                expected_det = record_placement == DETERMINISTIC_RECORD_PLACEMENT
                if any(c.input_layout.deterministic_tie_break != expected_det for c in cases):
                    raise ValueError(
                        f"Supplied cases record_placement does not match checkpoint ({record_placement})"
                    )
            model = build_atomic_predecoder(
                cases[0].physical_case.code.distance, cases[0].physical_case.rounds,
                slot_count, head_priors=None, model_profile=configuration.model_profile,
            )
        else:
            if cases is None:
                if (
                    (distance is not None and int(distance) != configuration.distance)
                    or (rounds is not None and int(rounds) != configuration.rounds)
                    or (probability is not None and not math.isclose(float(probability), configuration.training_probability, rel_tol=1e-9))
                ):
                    raise ValueError(
                        "Legacy single-distance checkpoints cannot override distance, rounds, or probability without explicit cases"
                    )
                cases = build_atomic_training_cases(
                    configuration.distance, configuration.rounds, configuration.training_probability,
                    embedding=configuration.embedding,
                    record_placement=record_placement,
                )
                if case_fingerprints(cases) != expected_cases:
                    raise ValueError("Checkpoint physical responses or atomic class markers changed")
            else:
                require_same_case_meanings(expected_cases, case_fingerprints(cases))
            priors = output_slot_priors(cases)
            model = build_atomic_predecoder(
                configuration.distance, configuration.rounds, cases[0].output_slots, priors,
                model_profile=configuration.model_profile,
            )

        model.load_state_dict(saved["inference_model"])
        configure_precision(tf32=configuration.tf32)
        return cls(model, cases, device, inference_precision=inference_precision)

    def _action_map(self, *, basis, start_phase):
        identity = (basis, start_phase)
        if identity not in self.actions:
            raise ValueError("Unknown memory basis or starting phase")
        return self.actions[identity]

    @torch.no_grad()
    def predict_logits(self, detectors, *, basis, start_phase):
        """Return (observed_bool, valid_class_logits) for soft-prior downstream decoders."""
        action_map = self._action_map(basis=basis, start_phase=start_phase)
        return atomic_class_logits(self.model, action_map, detectors)

    @torch.no_grad()
    def predict_probabilities(self, detectors, *, basis, start_phase):
        """Return (observed_bool, valid_class_probabilities) for soft-prior downstream decoders."""
        action_map = self._action_map(basis=basis, start_phase=start_phase)
        return atomic_class_probabilities(self.model, action_map, detectors)

    @torch.no_grad()
    def predict_batch(self, detectors, *, basis, start_phase, threshold):
        """Apply a caller's fixed policy to one bounded batch without source or truth labels.

        Threshold selection belongs to separate validation data. This method
        does not select a threshold or certify a model's logical accuracy.
        A threshold of one explicitly abstains from every neural correction.
        """
        action_map = self._action_map(basis=basis, start_phase=start_phase)
        observed, probabilities = atomic_class_probabilities(self.model, action_map, detectors)
        return apply_atomic_threshold(action_map, observed, probabilities, threshold)
