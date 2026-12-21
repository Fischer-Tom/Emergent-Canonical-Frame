"""Single-image inference in the original image's OpenCV camera frame."""

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image
from poselib import estimate_absolute_pose
from torchvision.transforms.functional import normalize

from .checkpoint import load_model
from .data.preprocessing import RGB_MEAN, RGB_STD, scale_to_fit_and_blur_pad


@dataclass
class PosePrediction:
    """Canonical-to-camera pose and original-resolution predictions.

    Camera points are R @ X + t, with x right, y down, z forward. Translation
    uses canonical units (cube diagonal = 1). Background coordinates are zero.
    Failed fits retain the maps but have no rotation or translation.
    """

    rotation: np.ndarray | None
    translation: np.ndarray | None
    inlier_ratio: float
    mask: np.ndarray = field(repr=False)
    coordinates: np.ndarray = field(repr=False)
    intrinsics: np.ndarray
    _image: np.ndarray = field(repr=False)

    @property
    def success(self) -> bool:
        return self.rotation is not None and self.translation is not None

    def visualize(self) -> Image.Image:
        """Draw red X, green Y and blue Z axes. Return a clean copy on failure."""
        image = self._image.copy()
        if self.success:
            points = np.vstack((np.zeros(3), np.eye(3) * 0.3))
            camera = points @ self.rotation.T + self.translation
            projected = camera @ self.intrinsics.T
            width = max(1, round(min(self.mask.shape) / 200))
            for end, color in zip(projected[1:], np.eye(3, dtype=int) * 255, strict=True):
                pair = np.stack((projected[0], end))
                if np.any(pair[:, 2] <= 0):
                    continue
                xy = np.rint(pair[:, :2] / pair[:, 2:])
                if np.isfinite(xy).all() and np.abs(xy).max() < 2**30:
                    start, tip = xy.astype(int).tolist()
                    cv2.arrowedLine(
                        image, start, tip, color.tolist(), width, cv2.LINE_AA,
                        tipLength=0.15,
                    )
        return Image.fromarray(image)


def _rgb(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            return np.array(source.convert("RGB"))
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected an RGB array of shape (height, width, 3)")
    if array.dtype == np.uint8:
        return array.copy()
    if np.issubdtype(array.dtype, np.floating) and np.all((0 <= array) & (array <= 1)):
        return np.rint(array * 255).astype(np.uint8)
    raise ValueError("Use uint8 RGB values or floats in [0, 1]")


def _camera(width, height, intrinsics, fov_deg):
    if intrinsics is None:
        angle = 60.0 if fov_deg is None else float(fov_deg)
        if not 0 < angle < 180:
            raise ValueError("Horizontal fov_deg must be between 0 and 180")
        f = width / (2 * np.tan(np.deg2rad(angle) / 2))
        return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]])
    if fov_deg is not None:
        raise ValueError("Provide either intrinsics or fov_deg")
    K = np.array(intrinsics, dtype=np.float64, copy=True)
    if (
        K.shape != (3, 3) or not np.isfinite(K).all()
        or K[0, 0] <= 0 or K[1, 1] <= 0 or K[0, 1] != 0 or K[1, 0] != 0
        or not np.array_equal(K[2], [0, 0, 1])
    ):
        raise ValueError("Expected a finite 3x3 pinhole matrix with positive fx, fy and zero skew")
    return K


def _fit_pose(xy, xyz, K, width, height):
    failed = (None, None, 0.0)
    if len(xy) < 10 or np.linalg.matrix_rank(xyz - xyz.mean(0)) < 2:
        return failed
    camera = {
        "model": "PINHOLE", "width": width, "height": height,
        "params": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
    }
    try:
        pose, info = estimate_absolute_pose(
            xy, xyz.astype(np.float64), camera,
            ransac_opt={"max_reproj_error": 4.0, "max_iterations": 20000,
                        "success_prob": 0.999},
            bundle_opt={"max_iterations": 100, "loss_type": "CAUCHY", "loss_scale": 2.0},
        )
    except RuntimeError:
        return failed
    if pose is None or np.count_nonzero(info["inliers"]) < 4:
        return failed
    R, t = pose.R, pose.t.reshape(3)
    if not np.isfinite(R).all() or not np.isfinite(t).all() or t[2] <= 0:
        return failed
    return R, t, float(np.mean(info["inliers"]))


class PoseEstimator:
    """Estimate a single object's canonical pose per image or bounding box."""

    def __init__(self, model, image_size, device):
        self.model = model.eval()
        self.image_size = image_size
        self.device = torch.device(device)

    @classmethod
    def from_pretrained(
        cls, checkpoint: str | Path, *, device: str | torch.device | None = None,
        dinov3_repo: str | Path | None = None,
    ) -> "PoseEstimator":
        """Load a local inference or training checkpoint, preferring CUDA."""
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, size = load_model(checkpoint, device, dinov3_repo)
        return cls(model, size, device)

    @torch.inference_mode()
    def predict(
        self, image: str | Path | Image.Image | np.ndarray, *,
        bbox: tuple[int, int, int, int] | None = None,
        intrinsics: np.ndarray | None = None,
        fov_deg: float | None = None,
    ) -> PosePrediction:
        """Predict from a path, PIL image or RGB array (uint8 or float in [0, 1]).

        bbox is (left, top, right, bottom) in pixels, right/bottom exclusive.
        Supply the original image's 3x3 pinhole intrinsics or horizontal FOV
        (default 60 degrees). Input images should already be undistorted.
        """
        rgb = _rgb(image)
        h, w = rgb.shape[:2]
        K = _camera(w, h, intrinsics, fov_deg)
        box = np.asarray((0, 0, w, h) if bbox is None else bbox)
        if box.shape != (4,) or not np.issubdtype(box.dtype, np.integer):
            raise ValueError("bbox must contain four integer pixel boundaries")
        left, top, right, bottom = box.tolist()
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise ValueError("Expected a non-empty bounding box inside the image")
        crop = rgb[top:bottom, left:right]
        ch, cw = crop.shape[:2]
        nh, nw = self.image_size
        if min(ch, cw) * min(nh / ch, nw / cw) <= 0.5:
            raise ValueError("Crop is too narrow to resize to the model input")
        tensor = torch.from_numpy(crop).permute(2, 0, 1).float() / 255
        canvas, _, (px, py), (rh, rw) = scale_to_fit_and_blur_pad(tensor[None], nh, nw)
        canvas = normalize(canvas, RGB_MEAN, RGB_STD)
        batch = SimpleNamespace(image_rgb=canvas.to(self.device), valid_masks=None)
        matches = self.model.infer(batch)
        fh, fw = matches["feat_hw"]
        xy = matches["yx_sel"].cpu().numpy()[:, ::-1] + 0.5
        xyz = matches["m_v3d"].cpu().numpy()

        # Grid coordinates start at the outer edge. OpenCV pixel (0, 0) is
        # the first pixel center. Use actual rounded resize dimensions per axis.
        scale = np.array([rw / cw, rh / ch]) * [fw / nw, fh / nh]
        offset = np.array([px * fw / nw, py * fh / nh])
        local = (xy - offset) / scale
        valid = ((local >= 0) & (local < [cw, ch])).all(1) & np.isfinite(xyz).all(1)
        xy, xyz = xy[valid], xyz[valid]
        grid_K = K.copy()
        grid_K[:2] *= scale[:, None]
        grid_K[:2, 2] += offset + (0.5 - np.array([left, top])) * scale
        rotation, translation, ratio = _fit_pose(xy, xyz, grid_K, fw, fh)

        # Sample each original pixel's grid cell, leaving pixels outside the crop blank.
        grid = np.zeros((fh, fw, 3), dtype=np.float32)
        foreground = np.zeros((fh, fw), dtype=bool)
        x, y = xy.astype(int).T
        grid[y, x] = xyz
        foreground[y, x] = True
        gx = ((np.arange(cw) + 0.5) * scale[0] + offset[0]).astype(int)
        gy = ((np.arange(ch) + 0.5) * scale[1] + offset[1]).astype(int)
        mask = np.zeros((h, w), dtype=bool)
        coords = np.zeros((h, w, 3), dtype=np.float32)
        mask[top:bottom, left:right] = foreground[gy[:, None], gx]
        coords[top:bottom, left:right] = grid[gy[:, None], gx]
        return PosePrediction(rotation, translation, ratio, mask, coords, K, rgb)
