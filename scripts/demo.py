"""Local Gradio demo and single-image CLI for the ECF pose estimator."""

import argparse
import json
import os
from pathlib import Path

from emergent_canonical_frame import PoseEstimator
from emergent_canonical_frame.demo import build_demo, pose_data

EXAMPLES = Path(__file__).resolve().parents[1] / "assets" / "examples"
UCO3D_IMAGES = EXAMPLES / "uco3d"
IMAGENET3D_IMAGES = EXAMPLES / "imagenet3d"
# Paths relative to ImageNet3D v1's images directory, from its validation lists.
IMAGENET3D_FILES = (
    "aeroplane/n02690373_7281.JPEG",
    "camera/n02942699_15905.JPEG",
    "teapot/n04398044_22567.JPEG",
    "tractor/2704941104_d1257e33ba.JPEG",
    "school_bus/n04146614_5108.JPEG",
    "toaster/n04442312_19744.JPEG",
)


def imagenet3d_examples(root=None):
    """Use only the selected local validation photos. A partial dataset is fine."""
    if root is not None:
        images = Path(root) / "images"
        return [str(images / name) for name in IMAGENET3D_FILES if (images / name).is_file()]

    base = os.getenv("ECF_DATA_ROOT") or os.getenv("UCO3D_DATASET_ROOT", "datasets")
    images = Path(base) / "imagenet3d" / "imagenet3d_v1" / "images"
    photos = []
    for name in IMAGENET3D_FILES:
        local = IMAGENET3D_IMAGES / Path(name).name
        path = local if local.is_file() else images / name
        if path.is_file():
            photos.append(str(path))
    return photos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/ecf-vitl.pt")
    parser.add_argument("--dinov3-repo", help="Local DINOv3 checkout for offline use")
    parser.add_argument(
        "--imagenet3d-root", type=Path,
        help="Local imagenet3d_v1 directory containing images/ for optional examples",
    )
    parser.add_argument("--device", help="e.g. cpu or cuda (default: automatic)")
    parser.add_argument("--image", help="Process one photo instead of opening Gradio")
    parser.add_argument("--output", default="pose.png", help="CLI axes image path")
    parser.add_argument("--fov", type=float, default=60, help="CLI horizontal FOV in degrees")
    parser.add_argument("--bbox", nargs=4, type=int, help="CLI box: left top right bottom")
    args = parser.parse_args()
    estimator = PoseEstimator.from_pretrained(
        args.checkpoint, device=args.device, dinov3_repo=args.dinov3_repo,
    )
    if args.image:
        result = estimator.predict(args.image, bbox=args.bbox, fov_deg=args.fov)
        print(json.dumps(pose_data(result, args.bbox), indent=2))
        if not result.success:
            raise SystemExit(1)
        result.visualize().save(args.output)
    else:
        photos = imagenet3d_examples(args.imagenet3d_root)
        if args.imagenet3d_root is not None and not photos:
            parser.error(f"No selected ImageNet3D photos in {args.imagenet3d_root}/images")
        build_demo(
            estimator, uco3d_dir=UCO3D_IMAGES, imagenet3d_photos=photos
        ).launch(share=False)


if __name__ == "__main__":
    main()
