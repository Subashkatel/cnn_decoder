"""Shared inference settings usable by both Torch and cleanup-only environments."""


NATIVE_INFERENCE_PRECISIONS = ("fp32", "fp16")


def native_execution(record):
    """Older recorded execution settings use the original FP32 inference path."""
    recorded = record.get("execution")
    if recorded is None:
        return None
    execution = dict(recorded)
    execution.setdefault("inference_precision", "fp32")
    if execution["inference_precision"] not in NATIVE_INFERENCE_PRECISIONS:
        raise ValueError("Unsupported native inference precision")
    return execution
