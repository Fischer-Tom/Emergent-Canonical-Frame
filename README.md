# Emergent Canonical Frame

Official implementation of [Emergence of a Shared Canonical Object Frame from In-the-Wild Videos](https://arxiv.org/abs/2606.30058)
by Tom Fischer, Martin Sundermeyer, Adam Kortylewski and Eddy Ilg.

Estimate the orientation of a rigid object from one RGB image. The model
predicts correspondences to a learned canonical cube, then fits the pose
with PnP. See [training](#training) to train from uCO3D videos.

[Try the demo](https://huggingface.co/spaces/tom-fischer96/ecf-demo) · [Download the checkpoint](https://huggingface.co/tom-fischer96/ecf-vitl)

## Installation

Use Python 3.10 or later. Run these commands from the repository root in a
virtual environment. Choose one installation for your use case.

| Use case | Command |
| --- | --- |
| Python API, command-line inference and checkpoint export | `python -m pip install -e .` |
| Interactive demo | `python -m pip install -e ".[demo]"` |
| Benchmark evaluation | `python -m pip install -e ".[eval]"` |
| Training | `python -m pip install -e ".[train]"` plus the [training dependencies](#training) |
| Development tools | `python -m pip install -e ".[dev]"` |

Extras can be combined, for example `python -m pip install -e ".[demo,eval]"`.
The API and demo work on CPU and CUDA. If you need a specific PyTorch build,
install matching PyTorch and torchvision packages first. The local inference
checks used Python 3.12, PyTorch 2.15.0, torchvision 0.29.2 and PoseLib 2.0.5.

## Interactive demo

From the repository root, install the demo extra, download the inference
checkpoint and start Gradio.

```bash
python -m pip install -e ".[demo]"
hf download tom-fischer96/ecf-vitl ecf-vitl.pt --local-dir checkpoints
python scripts/demo.py
```

Open the local URL printed by Gradio. Upload a photo or choose one of the
[example images](assets/examples/README.md). Click **Estimate pose** to use the
full image, or click two opposite corners around one object first. Leave a
little space around the object. **Full image** removes the selection.

Try the two flashlight views. The red axis follows the body toward the lens,
and the switch marks the top. The first-aid kit comes from the uCO3D validation
split. The flashlight, chair, telephone and truck come from the training split.

A second gallery adds six [ImageNet3D validation examples](assets/examples/README.md#imagenet3d-validation-photos)
when the dataset is available locally. To point the demo at your own copy:

```bash
python scripts/demo.py --imagenet3d-root /path/to/imagenet3d_v1
```

Without an explicit root, the demo first checks `assets/examples/imagenet3d/`
for each selected JPEG by filename. For missing photos it looks for
`imagenet3d/imagenet3d_v1` under `ECF_DATA_ROOT`,
then uses `UCO3D_DATASET_ROOT` if the first variable is unset, or `datasets/`
if neither is set. Only the selected photos present on disk appear. The
bundled uCO3D examples work without ImageNet3D.

Under **Camera settings**, adjust the horizontal field of view (default 60°)
or enter calibrated intrinsics for the original image. The output shows the
projected canonical axes. Use the image download control to save the PNG or
**Download pose JSON** for the rotation, translation, camera matrix, box,
image size and PnP inlier ratio.

Use `--checkpoint PATH` for another checkpoint, `--device cpu` to force CPU,
or `--dinov3-repo PATH` for an [offline checkout](#inference-checkpoints).
To save an overlay and numerical pose without starting Gradio:

```bash
python scripts/demo.py --image assets/examples/uco3d/chair-250.jpg --output axes.png > pose.json
```

## Hugging Face Space

The [Space directory](space/) is a standalone deployment for CPU or a dedicated
GPU. It contains the app entry point, Space metadata, package requirements and
six uCO3D frames. The Space imports the same `build_demo` interface as the local
CLI. It never searches the host for ImageNet3D photos.

1. Publish a GitHub release containing `emergent_canonical_frame.demo`. The
   [Space requirements](space/requirements.txt) target `v0.1.0`. Use the actual
   release tag or full commit hash if it differs. The Space build must be able
   to read this GitHub revision.
2. Upload the exported `ecf-vitl.pt` to the root of a Hugging Face model repo
   along with the [DINOv3 license](LICENSE-DINOv3.md).
3. Create a Gradio Space. Set the Space variable `ECF_MODEL_ID` to the model
   repo ID, for example `tom-fischer96/ecf-vitl`. Set `ECF_MODEL_REVISION` to a
   model commit for reproducible weights (default `main`). For a private model,
   use a read-only `HF_TOKEN` Space secret.
4. Copy the **contents** of `space/` into the Space repository root so
   `app.py`, `README.md`, `requirements.txt` and `assets/` are at the top level.

The Space downloads the checkpoint from the Hub and the pinned DINOv3 code
from GitHub on first use. Neither the training data nor the training packages
are needed. To run the same entry point locally after installing `.[demo]`:

```bash
ECF_MODEL_ID=tom-fischer96/ecf-vitl python space/app.py
```

To embed the interface in another Python app, pass a loaded estimator to
`emergent_canonical_frame.demo.build_demo(estimator)`. By default this creates
an upload-only interface. Pass `uco3d_dir="assets/examples/uco3d"` from the
project root to include the example gallery.

## Estimate an object pose

With an inference checkpoint in `checkpoints/ecf-vitl.pt`, load the estimator once
and reuse it for multiple images. Inference uses CUDA when available. Pass
`device="cpu"` to run on CPU or `dinov3_repo="./thirdparty/dinov3"` for a local DINOv3 checkout.
The training datasets and nvdiffrast are unnecessary for inference.

```python
from emergent_canonical_frame import PoseEstimator

estimator = PoseEstimator.from_pretrained("checkpoints/ecf-vitl.pt")
result = estimator.predict("chair.jpg")
if result.success:
    print(result.rotation, result.translation, result.inlier_ratio)
    result.visualize().save("axes.png")
```

Pass a file path, a PIL image, or an RGB NumPy array (uint8 or floats in [0, 1]).
Use an image dominated by one object, or select the object with a bounding box.
The estimator processes the exact crop in one pass. Include a little context.

```python
# Full-image pixel boundaries (left, top, right, bottom), right/bottom exclusive.
box = (100, 50, 520, 430)
result = estimator.predict("chair.jpg", bbox=box, fov_deg=65)

# Alternatively use the original undistorted image's pinhole camera matrix.
K = [[600, 0, 319.5], [0, 610, 239.5], [0, 0, 1]]
result = estimator.predict("chair.jpg", bbox=box, intrinsics=K)
```

Without calibration the default is a 60° horizontal field of view, square pixels,
and a centered principal point. Camera assumptions affect the fitted pose. Supply
intrinsics or FOV for the **full image**, even when passing a box.

- `rotation` (3×3) and `translation` (3,) map canonical points into the OpenCV
  camera frame via `X_camera = rotation @ X_canonical + translation`.
  Camera axes point right, down and forward. Translation is in canonical units
  (cube diagonal = 1), with no metric scale. The learned frame is ambiguous
  up to the cube's 24 rotations and may differ from a category's semantic axes.
- `visualize()` returns a PIL copy with projected canonical X, Y, Z axes in red,
  green and blue. On failure it returns the unchanged image.
- `mask` (H×W, boolean) and `coordinates` (H×W×3, float32) use original image
  dimensions. They are nearest-neighbor samples from the prediction grid.
  Coordinates are zero outside the foreground. Pixels outside the box are background.
- `intrinsics` is the full-image camera matrix. `inlier_ratio` is the fraction
  of matched grid points accepted by PnP, not a calibrated confidence score.
- When pose fitting fails, `success` is false, both pose fields are `None`,
  and the inlier ratio is zero. The predicted maps remain available.

## Inference checkpoints

Export a trained model without optimizer state, training settings, or local paths.
The output path must be new. The export keeps the original tensor precision and
includes the DINOv3 weights.

    python scripts/export_checkpoint.py /path/to/latest.pt checkpoints/ecf-vitl.pt

Load either the exported file or the original training checkpoint in Python:

```python
from emergent_canonical_frame.checkpoint import load_model

model, image_size = load_model("checkpoints/ecf-vitl.pt", device="cuda")
```

The loader returns an evaluation-mode model and its input size (height, width).
Torch Hub downloads the DINOv3 architecture code on first use. For offline use,
prepare the same revision on a connected machine and copy the checkout locally:

    git clone https://github.com/facebookresearch/dinov3.git thirdparty/dinov3
    git -C thirdparty/dinov3 checkout 2e5bd03528275b0137a1e7dd65f4d7e53d44d7f8

Pass `dinov3_repo="./thirdparty/dinov3"` to `load_model` or `--dinov3-repo ./thirdparty/dinov3` to the demo.
No separate backbone weights are needed.

## Training

Training uses CUDA, nvdiffrast and uCO3D. Install the training extra first so
PyTorch is available when nvdiffrast builds. The commands below use the source
revisions from the reproduction environment. Set `TORCH_CUDA_ARCH_LIST` for the
target GPU if building on a machine without that GPU.

```bash
python -m pip install -e ".[train]" setuptools wheel ninja
git clone https://github.com/NVlabs/nvdiffrast.git thirdparty/nvdiffrast
git -C thirdparty/nvdiffrast checkout 253ac4fcea7de5f396371124af597e6cc957bfae
python -m pip install --no-build-isolation ./thirdparty/nvdiffrast
git clone https://github.com/facebookresearch/uco3d.git thirdparty/uco3d
git -C thirdparty/uco3d checkout b17b2afcd286d83cc1a31c2546c374bfb2e984f6
python -m pip install ./thirdparty/uco3d
```

Obtain the [DINOv3 ViT-L/16 pretrained weights](https://github.com/facebookresearch/dinov3)
and prepare [uCO3D](https://github.com/facebookresearch/uco3d) with RGB videos,
mask videos and segmented point clouds. Point `dataset.data_root` at the
directory containing `metadata.sqlite`, `set_lists/set_lists_all-categories.sqlite`
and the extracted sequence directories. Use the original DINOv3 backbone
weights for training. The ECF checkpoint is for inference.

```bash
python scripts/train.py model.weights_path=/path/to/dinov3_vitl16.pth dataset.data_root=/path/to/uco3d
```

You can also set `DINOV3_WEIGHTS` and `UCO3D_DATASET_ROOT` for repeated runs.
Training and evaluation accept `model.repo_path` or `DINOV3_REPO` for a local
DINOv3 checkout. The default uses the pinned Torch Hub revision.

Checkpoints are written to `runs/<experiment_name>/<timestamp>/checkpoints/latest.pt`. Any config value can be overridden on the command line, e.g. `training.batch_size=4`. Multi-GPU training works with `torchrun --nproc_per_node=N scripts/train.py`.

## Evaluation

Install the evaluation extra and use the original training checkpoint
(`latest.pt`), which includes the training configuration. Inference-only
exports omit that configuration. By default, dataset paths are relative to
`datasets/`. Set `ECF_DATA_ROOT` to change the common root, or pass dataset
paths explicitly. Check the dataset YAML for additional CAD and mesh paths.

    python scripts/eval.py dataset=imagenet3d dataset.data_root=/path/to/imagenet3d evaluation.checkpoint=/path/to/latest.pt

Available datasets are `imagenet3d`, `pascal3d`, `objectron`, `sunrgbd`, `arkitscenes`, `omni6dpose`, and `real275`; set the paths in the corresponding file under `configs/dataset/` or override them on the command line. Per-category metrics (`<dataset>.csv`), and the per-category alignment rotations (`<dataset>_alignments.npz`) are written next to the checkpoint, prefixed with its name (e.g. `latest_Real275.csv`). Symmetry-aware errors use each dataset's object symmetry axis; `evaluation.symmetry_metric=legacy` gives the earlier metric.

## Citation

```bibtex
@article{fischer2026emergence,
  title={Emergence of a Shared Canonical Object Frame from In-the-Wild Videos},
  author={Fischer, Tom and Sundermeyer, Martin and Kortylewski, Adam and Ilg, Eddy},
  journal={arXiv preprint arXiv:2606.30058},
  year={2026}
}
```

## Licenses and acknowledgments

The original project code is available under the [MIT license](LICENSE).
The checkpoint includes Meta's DINOv3 ViT-L/16 backbone and is distributed
under the [DINOv3 License](LICENSE-DINOv3.md). The MIT license does not apply
to the checkpoint, third-party code or dataset imagery.

The [uCO3D example frames](assets/examples/README.md) are credited to
Xingchen Liu et al. under CC BY 4.0. ImageNet3D photos are optional local
inputs and are excluded from this release. We thank the authors of DINOv3,
uCO3D, PoseLib, nvdiffrast and the evaluation datasets.
