# Demo examples

## uCO3D video frames

These examples come from [UnCommon Objects in 3D (uCO3D)](https://uco3d.github.io/)
by Xingchen Liu et al. (2025), released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [dataset license and citation](https://github.com/facebookresearch/uco3d/tree/b17b2afcd286d83cc1a31c2546c374bfb2e984f6#license).

Each image is a full frame decoded from its sequence's `rgb_video.mp4` and
encoded as a JPEG at quality 92, without cropping or resizing. Frame numbers
are zero-based video indices. Splits refer to the local uCO3D subset.
The images illustrate the demo and should not be used to measure generalization.

| File | Object | Sequence | Frame | Split |
| --- | --- | --- | ---: | --- |
| [flashlight-0.jpg](uco3d/flashlight-0.jpg) | Flashlight | 494-29795-17364 | 0 | Train |
| [flashlight-776.jpg](uco3d/flashlight-776.jpg) | Flashlight | 494-29795-17364 | 776 | Train |
| [chair-250.jpg](uco3d/chair-250.jpg) | Chair | 2017-26879-34905 | 250 | Train |
| [truck-407.jpg](uco3d/truck-407.jpg) | Toy truck | 27-92237-65486 | 407 | Train |
| [telephone-61.jpg](uco3d/telephone-61.jpg) | Telephone | 96-692-17773 | 61 | Train |
| [first-aid-kit-1466.jpg](uco3d/first-aid-kit-1466.jpg) | First-aid kit | 91-56583-481 | 1466 | Validation |

## ImageNet3D validation photos

The optional gallery uses six local validation photos from
[ImageNet3D](https://imagenet3d.github.io/) by Wufei Ma et al. (NeurIPS 2024).
[The dataset terms](https://github.com/wufeim/imagenet3d/blob/main/datasheet_for_dataset.md#distribution)
specify CC BY-NC 4.0 and the original ImageNet access terms. The repository
includes only the paths below, relative to `imagenet3d_v1/images/`.
Local copies can be placed directly in `assets/examples/imagenet3d/` using
the original JPEG filenames without the category folders. This directory
is excluded from Git and the Apptainer build.

| Subject | Relative path |
| --- | --- |
| Landing jet | `aeroplane/n02690373_7281.JPEG` |
| Camera | `camera/n02942699_15905.JPEG` |
| Teapot and cups | `teapot/n04398044_22567.JPEG` |
| Tractor | `tractor/2704941104_d1257e33ba.JPEG` |
| School bus | `school_bus/n04146614_5108.JPEG` |
| Toaster | `toaster/n04442312_19744.JPEG` |
