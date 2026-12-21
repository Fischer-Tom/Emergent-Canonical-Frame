---
title: Emergent Canonical Frame
emoji: 🧭
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "6.32.0"
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Emergent Canonical Frame

Estimate a single object's orientation from a photograph. Choose an example or
upload an image, then select **Estimate pose**. To isolate one object, click
two opposite corners around it first. Adjust the horizontal field of view or
enter the original camera intrinsics under **Camera settings**.

The red, green and blue arrows represent canonical X, Y and Z. Try the two
flashlight views to see how the axes move with the object. Download the PNG
overlay or the JSON pose. The pose maps the learned frame into OpenCV camera
coordinates. Translation uses the canonical cube diagonal as its unit. The
frame is ambiguous up to the cube's 24 rotations.

[Project code](https://github.com/Fischer-Tom/Emergent-Canonical-Frame)

## Examples

The six JPEGs are full video frames from [UnCommon Objects in 3D](https://uco3d.github.io/)
by Xingchen Liu et al., encoded at quality 92 without cropping or resizing.
They are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The first-aid kit comes from validation and the remaining examples from training.
See the [source sequences and frame numbers](https://github.com/Fischer-Tom/Emergent-Canonical-Frame/blob/v0.1.1/assets/examples/README.md#uco3d-video-frames).

The Space code uses the [MIT license](LICENSE). The model includes Meta's
DINOv3 weights and is subject to the [DINOv3 License](LICENSE-DINOv3.md).

## Running a copy

Set the Space variable `ECF_MODEL_ID` to the Hub model repository containing
`ecf-vitl.pt`. Optionally set `ECF_MODEL_REVISION` to a model commit hash.
For a private model, configure a read-only `HF_TOKEN` as a Space secret.
The app supports CPU and dedicated CUDA hardware.
