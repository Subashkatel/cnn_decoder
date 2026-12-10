"""Accelerated GPU CNN inference utilities (channels_last_3d, BN folding, torch.compile)."""

from __future__ import annotations

import copy
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval


def configure_fast_inference_backends() -> None:
    """Enable cuDNN autotuning and TF32 for maximum GPU inference throughput."""
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def fold_conv_bn_inplace(model: torch.nn.Module) -> torch.nn.Module:
    """Fold every post-Conv3d BatchNorm3d pair (e.g. PreDecoderModelMemory_v2) into Conv3d weights."""
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.Sequential):
            children = list(module.named_children())
            for idx in range(len(children) - 1):
                name_a, mod_a = children[idx]
                name_b, mod_b = children[idx + 1]
                if isinstance(mod_a, torch.nn.Conv3d) and isinstance(mod_b, torch.nn.BatchNorm3d):
                    fused = fuse_conv_bn_eval(mod_a, mod_b)
                    setattr(module, name_a, fused)
                    setattr(module, name_b, torch.nn.Identity())
    return model


class _TypedInferenceWrapper(torch.nn.Module):
    """Wrap a converted inference model so FP32 or mismatched-layout inputs convert safely."""

    def __init__(self, model: torch.nn.Module, *, dtype: torch.dtype, channels_last: bool):
        super().__init__()
        self.model = model
        self.dtype = dtype
        self.channels_last = channels_last

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.channels_last and inputs.ndim == 5:
            x = inputs.to(dtype=self.dtype, memory_format=torch.channels_last_3d)
        elif inputs.dtype != self.dtype:
            x = inputs.to(dtype=self.dtype)
        else:
            x = inputs
        return self.model(x)


def optimize_cnn_for_inference(
    model: torch.nn.Module,
    device,
    *,
    dtype: torch.dtype = torch.float16,
    channels_last: bool = True,
    fold_bn: bool = True,
    compile_mode: str | None = None,
    configure_backends: bool = False,
) -> torch.nn.Module:
    """Return an eval-only inference copy with BN folding, safe input casting, and optional compile.

    Global cuDNN/TF32 flags are left untouched unless configure_backends=True or
    configure_fast_inference_backends() is called explicitly by the caller.
    """
    if configure_backends:
        configure_fast_inference_backends()
    opt = copy.deepcopy(model).eval()
    opt.requires_grad_(False)
    if fold_bn:
        opt = fold_conv_bn_inplace(opt)
    if channels_last:
        opt = opt.to(device=device, dtype=dtype, memory_format=torch.channels_last_3d)
    else:
        opt = opt.to(device=device, dtype=dtype)
    if dtype != torch.float32 or channels_last:
        opt = _TypedInferenceWrapper(opt, dtype=dtype, channels_last=channels_last)
        opt.eval()
        opt.requires_grad_(False)
    if compile_mode is not None:
        opt = torch.compile(opt, mode=compile_mode)
    return opt
