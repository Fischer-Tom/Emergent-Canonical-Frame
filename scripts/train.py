from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from emergent_canonical_frame.engine.trainer import train


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    if not cfg.model.weights_path or not Path(cfg.model.weights_path).is_file():
        raise FileNotFoundError(
            "Set model.weights_path=/path/to/dinov3_weights.pth or DINOV3_WEIGHTS "
            "before training. The frozen backbone needs pretrained weights."
        )
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    train(cfg)


if __name__ == "__main__":
    main()
