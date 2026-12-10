"""NVIDIA Conv3D model profiles, masked loss, output priors, and receptive-field coverage."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as functional

from training_data.planar_488.channels import InputChannel, TargetChannel
from training_data.planar_488.dependencies import load_nvidia_module, load_nvidia_predecoder


INPUT_COUNT = len(InputChannel)
HEAD_COUNT = len(TargetChannel)


@dataclass(frozen=True)
class ModelProfile:
    """Convolution widths and kernel sizes per layer; the last width is the head count."""

    filters: tuple[int, ...] = ()
    kernels: tuple[int, ...] = ()
    activation: str = "gelu"
    dropout: float = 0.0
    backbone: str = "v1"
    embed_dim: int = 0
    num_blocks: int = 0
    bottleneck_ratio: int = 2
    plain_stem: bool = False
    norm: str = "batch"


class ChannelLayerNorm3d(torch.nn.Module):
    """Voxel-local channel LayerNorm over dim=1; strictly translation- and grid-size-invariant."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = torch.nn.Parameter(torch.ones(self.num_channels))
        self.bias = torch.nn.Parameter(torch.zeros(self.num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_cl = x.permute(0, 2, 3, 4, 1)
        y_cl = functional.layer_norm(
            x_cl.float(), (self.num_channels,),
            self.weight.float(), self.bias.float(), self.eps,
        ).to(dtype=x.dtype)
        return y_cl.permute(0, 4, 1, 2, 3)


def replace_batchnorm3d(model: torch.nn.Module, norm: str) -> torch.nn.Module:
    """Swap BatchNorm3d layers for voxel-local ChannelLayerNorm3d or Identity without editing third_party."""
    if norm == "batch":
        return model
    if norm not in ("channel_ln", "none"):
        raise ValueError(f"Unsupported normalization mode: {norm}")

    # For PreDecoderModelMemory_v2, never apply channel LayerNorm across independent output logits.
    final_logit_bn = None
    if hasattr(model, "layers") and len(model.layers) > 0:
        last_block = model.layers[-1]
        if hasattr(last_block, "conv2") and isinstance(last_block.conv2[-1], torch.nn.BatchNorm3d):
            final_logit_bn = last_block.conv2[-1]

    def _swap(module: torch.nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.BatchNorm3d):
                if child is final_logit_bn or norm == "none":
                    setattr(module, name, torch.nn.Identity())
                else:
                    setattr(module, name, ChannelLayerNorm3d(child.num_features, eps=child.eps))
            else:
                _swap(child)

    _swap(model)
    return model


MODEL_PROFILES = {
    "inspection": ModelProfile(
        filters=(8, HEAD_COUNT),
        kernels=(3, 3),
        activation="relu",
        dropout=0.0,
    ),
    # NVIDIA paper, Table II model 1 and Table III activation/dropout.
    # Eight inputs preserve Noah's flags and round phase; this changes the first-layer weights.
    "paper_cnn1": ModelProfile(
        filters=(128, 128, 128, HEAD_COUNT),
        kernels=(3, 3, 3, 3),
        activation="gelu",
        dropout=.01,
    ),
    # Compact data anchors let four small convolutions cover an octagon.
    "planar_pilot": ModelProfile(
        filters=(64, 64, 64, HEAD_COUNT),
        kernels=(3, 3, 3, 3),
        activation="gelu",
        dropout=.01,
    ),
    "compact": ModelProfile(
        filters=(32, 32, 32, HEAD_COUNT),
        kernels=(3, 3, 3, 3),
        activation="gelu",
        dropout=.01,
    ),
    "compact_context": ModelProfile(
        filters=(32, 32, 32, 32, 32, HEAD_COUNT),
        kernels=(3, 3, 3, 3, 3, 3),
        activation="gelu",
        dropout=.01,
    ),
    "wide_context": ModelProfile(
        filters=(128, 128, 128, 128, 128, HEAD_COUNT),
        kernels=(3, 3, 3, 3, 3, 3),
        activation="gelu",
        dropout=.01,
    ),
    # NVIDIA PreDecoderModelMemory_v2 (3 residual blocks = 6 k=3 convs, RF13).
    "resnet_rf13": ModelProfile(
        filters=(128, 128, 128, 128, 128, HEAD_COUNT),
        kernels=(3, 3, 3, 3, 3, 3),
        activation="gelu",
        dropout=0.0,
        backbone="v2",
    ),
    "resnet_wide_rf13": ModelProfile(
        filters=(192, 192, 192, 192, 192, HEAD_COUNT),
        kernels=(3, 3, 3, 3, 3, 3),
        activation="gelu",
        dropout=0.0,
        backbone="v2",
    ),
    # NVIDIA PreDecoderModelMemory_Cascade (plain k=3 stem + 5 bottleneck blocks, RF13).
    "cascade_rf13": ModelProfile(
        backbone="cascade",
        embed_dim=256,
        num_blocks=6,
        bottleneck_ratio=2,
        plain_stem=True,
    ),
    # Cross-distance invariant variants (voxel-local ChannelLayerNorm3d, zero BN drift).
    "resnet_rf13_ln": ModelProfile(
        filters=(128, 128, 128, 128, 128, HEAD_COUNT),
        kernels=(3, 3, 3, 3, 3, 3),
        activation="gelu",
        dropout=0.0,
        backbone="v2",
        norm="channel_ln",
    ),
    "resnet_wide_rf13_ln": ModelProfile(
        filters=(192, 192, 192, 192, 192, HEAD_COUNT),
        kernels=(3, 3, 3, 3, 3, 3),
        activation="gelu",
        dropout=0.0,
        backbone="v2",
        norm="channel_ln",
    ),
    "cascade_rf13_ln": ModelProfile(
        backbone="cascade",
        embed_dim=256,
        num_blocks=6,
        bottleneck_ratio=2,
        plain_stem=True,
        norm="channel_ln",
    ),
}


def build_predecoder(
    distance: int, rounds: int, profile: str = "inspection", *, input_channels: int = INPUT_COUNT,
    output_channels: int = HEAD_COUNT,
) -> torch.nn.Module:
    """Use NVIDIA's Conv3D architecture with explicit input and correction channel counts."""
    if output_channels < 1:
        raise ValueError("output_channels must be positive")
    if profile not in MODEL_PROFILES:
        profile_names = ", ".join(MODEL_PROFILES)
        raise ValueError(f"Model profile must be one of: {profile_names}")
    selected_profile = MODEL_PROFILES[profile]
    boundary_count = rounds + 1
    if selected_profile.backbone == "cascade":
        predecoder_module = load_nvidia_module("model.predecoder")
        configuration = SimpleNamespace(
            distance=distance,
            n_rounds=boundary_count,
            model=SimpleNamespace(
                input_channels=input_channels,
                out_channels=output_channels,
                embed_dim=selected_profile.embed_dim,
                num_blocks=selected_profile.num_blocks,
                bottleneck_ratio=selected_profile.bottleneck_ratio,
                kernel_size=3,
                plain_stem=selected_profile.plain_stem,
            ),
        )
        return replace_batchnorm3d(
            predecoder_module.PreDecoderModelMemory_Cascade(configuration),
            selected_profile.norm,
        )
    filters = list(selected_profile.filters)
    filters[-1] = output_channels
    kernels = list(selected_profile.kernels)
    model_configuration = SimpleNamespace(
        dropout_p=selected_profile.dropout,
        activation=selected_profile.activation,
        num_filters=filters,
        kernel_size=kernels,
        input_channels=input_channels,
        out_channels=output_channels,
    )
    configuration = SimpleNamespace(
        distance=distance,
        n_rounds=boundary_count,
        model=model_configuration,
    )
    if selected_profile.backbone == "v2":
        predecoder_module = load_nvidia_module("model.predecoder")
        return replace_batchnorm3d(
            predecoder_module.PreDecoderModelMemory_v2(configuration),
            selected_profile.norm,
        )
    predecoder_class = load_nvidia_predecoder()
    return predecoder_class(configuration)


def initialize_output_bias(model: torch.nn.Module, head_priors: np.ndarray) -> None:
    """Start every head at its training-only prevalence, the constant-prediction baseline."""
    prior_odds = head_priors / (1 - head_priors)
    prior_logits = np.log(prior_odds)
    prior_tensor = torch.from_numpy(prior_logits)
    with torch.no_grad():
        if hasattr(model, "net"):
            model.net[-1].bias.copy_(prior_tensor)
        elif hasattr(model, "output_projection"):
            model.output_projection.bias.copy_(prior_tensor)
        elif hasattr(model, "layers"):
            last_block = model.layers[-1]
            target_layer = (
                last_block.conv2[0]
                if isinstance(last_block.conv2[-1], torch.nn.Identity)
                else last_block.conv2[-1]
            )
            target_layer.bias.copy_(prior_tensor)
            if isinstance(last_block.skip, torch.nn.Conv3d) and last_block.skip.bias is not None:
                last_block.skip.bias.zero_()
        else:
            raise ValueError("Unsupported predecoder model for output bias initialization")


def masked_binary_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    """Average over defined correction targets, excluding padding and gauges."""
    element_losses = functional.binary_cross_entropy_with_logits(
        logits, labels, reduction="none"
    )
    expanded_mask = target_mask.expand_as(logits)
    mask_weights = expanded_mask.to(logits.dtype)
    valid_count = mask_weights.sum()
    if valid_count.item() == 0:
        raise ValueError("The training batch has no valid target positions")
    weighted_losses = element_losses * mask_weights
    loss_total = weighted_losses.sum()
    return loss_total / valid_count


def geometry_coverage(code, layout, model) -> dict:
    """Check whole-face spans and incident face anchors on the compact grid.

    This is a necessary geometry check, not a proof that every trajectory label
    is inferable from a local window. Record-byproduct locality remains empirical.
    """
    receptive_radius = 0
    for layer in model.modules():
        if isinstance(layer, torch.nn.Conv3d):
            spatial_width = layer.kernel_size[-1]
            receptive_radius += spatial_width // 2
    maximum_face_span = 0
    maximum_center_distance = 0
    faces = code.geometry["plaquettes"]
    for face, center in zip(faces, layout.face_sites):
        sites = []
        for qubit_index in face["qubits"]:
            site = layout.data_sites[qubit_index]
            sites.append(site)
            for coordinate, center_coordinate in zip(site, center):
                center_offset = coordinate - center_coordinate
                separation = abs(center_offset)
                maximum_center_distance = max(maximum_center_distance, separation)
        for first_site in sites:
            for second_site in sites:
                for first_coordinate, second_coordinate in zip(first_site, second_site):
                    site_offset = first_coordinate - second_coordinate
                    span = abs(site_offset)
                    maximum_face_span = max(maximum_face_span, span)
    return {
        "grid_shape": list(layout.shape),
        "receptive_radius": receptive_radius,
        "maximum_face_span": maximum_face_span,
        "maximum_incident_center_distance": maximum_center_distance,
        "whole_faces_covered": receptive_radius >= maximum_face_span,
        "incident_centers_covered": receptive_radius >= maximum_center_distance,
    }
