"""Entry point for the CPU or dedicated GPU Hugging Face Space."""

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from emergent_canonical_frame import PoseEstimator
from emergent_canonical_frame.demo import build_demo


def create_demo():
    model_id = os.environ.get("ECF_MODEL_ID")
    if not model_id:
        raise RuntimeError(
            "Set the Space variable ECF_MODEL_ID to the model repository "
            "containing ecf-vitl.pt (owner/repository)."
        )
    checkpoint = hf_hub_download(
        repo_id=model_id,
        filename="ecf-vitl.pt",
        revision=os.environ.get("ECF_MODEL_REVISION", "main"),
    )
    estimator = PoseEstimator.from_pretrained(checkpoint)
    return build_demo(estimator, uco3d_dir=Path(__file__).parent / "assets" / "examples")


if __name__ == "__main__":
    create_demo().launch(share=False)
