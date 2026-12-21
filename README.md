# Emergent Canonical Frame

[Paper](https://arxiv.org/abs/2606.30058) · [Live demo](https://huggingface.co/spaces/tom-fischer96/ecf-demo) · [Checkpoint](https://huggingface.co/tom-fischer96/ecf-vitl)

Estimate an object's pose from a single RGB image.

## Quick start

```bash
pip install -e ".[demo]"
hf download tom-fischer96/ecf-vitl ecf-vitl.pt --local-dir checkpoints
python scripts/demo.py
```

For a single image, save the projected axes with

```bash
python scripts/demo.py --image assets/examples/uco3d/chair-250.jpg --output axes.png
```

## Python

```python
from emergent_canonical_frame import PoseEstimator

model = PoseEstimator.from_pretrained("checkpoints/ecf-vitl.pt")
pose = model.predict("photo.jpg")
if pose.success:
    print(pose.rotation, pose.translation)
    pose.visualize().save("axes.png")
```

Pass `bbox=(left, top, right, bottom)` or `intrinsics=K` to `predict` if available.
Translation uses the canonical cube diagonal as its unit.

## Training

Requires CUDA, [uCO3D](https://github.com/facebookresearch/uco3d) and
[DINOv3 ViT-L/16 weights](https://github.com/facebookresearch/dinov3).

```bash
pip install -e ".[train]" setuptools wheel ninja
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae
pip install git+https://github.com/facebookresearch/uco3d.git@b17b2afcd286d83cc1a31c2546c374bfb2e984f6

python scripts/train.py \
    model.weights_path=/path/to/dinov3_vitl16.pth \
    dataset.data_root=/path/to/uco3d
```

---

[Code · MIT](LICENSE) · [Weights · DINOv3](LICENSE-DINOv3.md) · [Examples and credits](assets/examples/README.md)
