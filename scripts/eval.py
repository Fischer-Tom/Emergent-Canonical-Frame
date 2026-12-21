from pathlib import Path

import cv2
import hydra
import torch
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf

from emergent_canonical_frame.engine.evaluator import evaluate
from emergent_canonical_frame.utils import seed_everything


@hydra.main(version_base=None, config_path="../configs", config_name="eval")
def main(base_cfg: DictConfig) -> None:
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    if base_cfg.evaluation.checkpoint is None:
        raise ValueError("Set evaluation.checkpoint=/path/to/checkpoint.pt")
    checkpoint_path = Path(to_absolute_path(str(base_cfg.evaluation.checkpoint)))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Model/training settings come from the checkpoint; dataset and
    # evaluation settings come from the command line.
    cfg = OmegaConf.create(checkpoint["config"])
    cfg.dataset = base_cfg.dataset
    cfg.model.repo_path = base_cfg.model.repo_path  # local DINOv3 checkout
    cfg.model.weights_path = base_cfg.model.weights_path
    cfg.evaluation = base_cfg.evaluation

    seed_everything(base_cfg.seed, rank=0)
    cv2.setRNGSeed(int(base_cfg.seed))

    device = torch.device(cfg.evaluation.device)
    model = instantiate(cfg.model).to(device)
    model.load_state_dict(checkpoint["model"])
    model.backbone.lora_frozen = bool(checkpoint.get("lora_frozen", False))
    model.eval()

    # Results go next to the checkpoint, e.g. latest_Real275.csv
    dataset_name = str(cfg.dataset._target_).rsplit(".", 1)[-1]
    prefix = checkpoint_path.parent / f"{checkpoint_path.stem}_{dataset_name}"
    if cfg.evaluation.symmetry_metric == "legacy":
        prefix = Path(f"{prefix}_legacy")
    OmegaConf.save(cfg, f"{prefix}_config.yaml", resolve=True)

    evaluate(cfg, model, device, prefix)


if __name__ == "__main__":
    main()
