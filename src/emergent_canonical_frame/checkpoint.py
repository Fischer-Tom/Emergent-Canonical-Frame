"""Portable ECF checkpoints for inference."""

from pathlib import Path

import torch

from .models import Model

FORMAT = "ecf-inference-v1"
_MODEL_KEYS = {
    "backbone_name", "output_size", "mesh_subdivisions", "d_model", "d_desc",
    "n_blocks", "n_heads", "dim_feedforward", "downsample_factor", "lora",
}
_LORA_KEYS = {"use", "r", "alpha", "dropout", "targets"}


def _inference_data(checkpoint: dict) -> dict:
    """Extract only architecture, input size, inference flags and model tensors."""
    if "format" in checkpoint:
        if checkpoint["format"] != FORMAT:
            raise ValueError(f"Unsupported checkpoint format: {checkpoint['format']!r}")
        config = checkpoint["model_config"]
        size = checkpoint["image_size"]
    else:
        config = checkpoint["config"]["model"]
        size = checkpoint["config"]["training"]["image_size"]

    # Never instantiate a Hydra target or resolve paths from a downloaded file.
    unknown = config.keys() - _MODEL_KEYS - {"_target_", "repo_path", "weights_path"}
    if unknown:
        raise ValueError(f"Unknown model settings: {sorted(unknown)}")
    model_config = {k: v for k, v in config.items() if k in _MODEL_KEYS}
    if set(model_config.get("lora") or {}) - _LORA_KEYS:
        raise ValueError("Unknown LoRA settings")
    if len(size) != 2 or not all(isinstance(n, int) and n > 0 for n in size):
        raise ValueError("Expected image_size to contain positive height and width")
    state = checkpoint["model"]
    if not state or not all(isinstance(t, torch.Tensor) for t in state.values()):
        raise ValueError("Expected a non-empty model state dictionary")
    return {
        "format": FORMAT,
        "model_config": model_config,
        "image_size": tuple(size),
        "lora_frozen": bool(checkpoint.get("lora_frozen", False)),
        "model": state,
    }


def read_checkpoint(path: str | Path) -> dict:
    """Read an ECF training or inference checkpoint without loading custom objects."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return _inference_data(checkpoint)


def load_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    dinov3_repo: str | Path | None = None,
) -> tuple[Model, tuple[int, int]]:
    """Return an eval-mode model and its (height, width) input size."""
    if dinov3_repo is not None and not (Path(dinov3_repo) / "hubconf.py").is_file():
        raise FileNotFoundError(f"Missing DINOv3 hubconf.py in {dinov3_repo}")
    data = read_checkpoint(checkpoint_path)
    repo = str(dinov3_repo) if dinov3_repo is not None else None
    model = Model(repo_path=repo, **data["model_config"])
    model.load_state_dict(data["model"], strict=True)
    model.backbone.lora_frozen = data["lora_frozen"]
    return model.to(device).eval(), data["image_size"]
