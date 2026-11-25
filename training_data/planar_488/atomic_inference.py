"""Predict whole-fault corrections from detectors, retaining the complete logical frame."""

from dataclasses import dataclass
import math

import torch

from training_data.planar_488.atomic_identity import case_fingerprints
from training_data.planar_488.atomic_model import build_atomic_predecoder, output_slot_priors
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.gpu_atomic_actions import GpuAtomicActionMap
from training_data.planar_488.jobs.atomic_configuration import ATOMIC_CHECKPOINT_FORMAT
from training_data.planar_488.jobs.atomic_configuration import AtomicTrainingConfiguration
from training_data.planar_488.jobs.runtime import configure_precision
from training_data.planar_488.learning import read_checkpoint, require_finite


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


class AtomicPredecoder:
    """Run one shared CNN with a case-specific, complete native detector/action map."""

    def __init__(self, model, cases, device="cuda:0"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.actions = {}
        for case in cases:
            physical = case.physical_case
            identity = (physical.basis, physical.start_phase)
            self.actions[identity] = GpuAtomicActionMap(case, self.device)

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cuda:0"):
        """Rebuild known physics and reject changed class meanings before inference."""
        saved = read_checkpoint(checkpoint, None, "cpu", checkpoint_format=ATOMIC_CHECKPOINT_FORMAT)
        settings = dict(saved["configuration"])
        expected_cases = settings.pop("atomic_cases")
        configuration = AtomicTrainingConfiguration(**settings)
        cases = build_atomic_training_cases(
            configuration.distance, configuration.rounds, configuration.training_probability,
        )
        if case_fingerprints(cases) != expected_cases:
            raise ValueError("Checkpoint physical responses or atomic class markers changed")
        priors = output_slot_priors(cases)
        model = build_atomic_predecoder(
            configuration.distance, configuration.rounds, cases[0].output_slots, priors,
        )
        model.load_state_dict(saved["inference_model"])
        configure_precision(tf32=configuration.tf32)
        return cls(model, cases, device)

    @torch.no_grad()
    def predict_batch(self, detectors, *, basis, start_phase, threshold):
        """Apply a caller's fixed policy to one bounded batch without source or truth labels.

        Threshold selection belongs to separate validation data. This method
        does not select a threshold or certify a model's logical accuracy.
        A threshold of one explicitly abstains from every neural correction.
        """
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Select a finite probability threshold in (0, 1]")
        identity = (basis, start_phase)
        if identity not in self.actions:
            raise ValueError("Unknown memory basis or starting phase")
        action_map = self.actions[identity]
        observed = torch.as_tensor(detectors, device=self.device)
        inputs = action_map.encode_inputs(observed)
        dense_logits = self.model(inputs)
        valid_logits = action_map.read_logits(dense_logits)
        require_finite(valid_logits, "atomic inference logits")
        probabilities = torch.sigmoid(valid_logits.float())
        selected = probabilities > threshold
        detector_change, logical_change = action_map.correction_effect(selected)
        residual = observed.bool() ^ detector_change
        return AtomicPrediction(
            residual_detectors=residual, logical_correction=logical_change, selected_classes=selected,
        )
