from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import torch


@dataclass
class Camera:
    """
    PyTorch3D-compatible PerspectiveCameras replacement (row-major, NDC).

    Conventions match pytorch3d.renderer.PerspectiveCameras:
      - Row-vector convention: v_view = v_world @ R + T
      - NDC space: +X left, +Y up, +Z away from viewer
      - focal_length / principal_point in NDC units

    Batched: every tensor field has leading dim N.
    """

    R: torch.Tensor                          # (N, 3, 3)
    T: torch.Tensor                          # (N, 3)
    focal_length: torch.Tensor               # (N, 2)
    principal_point: torch.Tensor            # (N, 2)
    image_size: Optional[torch.Tensor] = None  # (N, 2) as (H, W)

    def __len__(self) -> int:
        return int(self.R.shape[0])

    @property
    def device(self) -> torch.device:
        return self.R.device

    @property
    def dtype(self) -> torch.dtype:
        return self.R.dtype

    def __getitem__(self, idx) -> "Camera":
        if isinstance(idx, int):
            idx = [idx]
        return Camera(
            R=self.R[idx],
            T=self.T[idx],
            focal_length=self.focal_length[idx],
            principal_point=self.principal_point[idx],
            image_size=None if self.image_size is None else self.image_size[idx],
        )

    def clone(self) -> "Camera":
        return Camera(
            R=self.R.clone(),
            T=self.T.clone(),
            focal_length=self.focal_length.clone(),
            principal_point=self.principal_point.clone(),
            image_size=None if self.image_size is None else self.image_size.clone(),
        )

    def to(self, device=None, non_blocking: bool = False) -> "Camera":
        def mv(t):
            return None if t is None else t.to(device=device, non_blocking=non_blocking)

        return Camera(
            R=mv(self.R),
            T=mv(self.T),
            focal_length=mv(self.focal_length),
            principal_point=mv(self.principal_point),
            image_size=mv(self.image_size),
        )

    def world_to_view_matrix(self) -> torch.Tensor:
        """(N, 4, 4) row-major world->view. v_view_h = v_world_h @ W."""
        N = len(self)
        W = torch.zeros((N, 4, 4), device=self.device, dtype=self.dtype)
        W[:, :3, :3] = self.R
        W[:, 3, :3] = self.T
        W[:, 3, 3] = 1.0
        return W

    def projection_matrix(self) -> torch.Tensor:
        """
        (N, 4, 4) row-major view->NDC perspective projection.
        v_ndc_h = v_view_h @ K; after divide by w, (x, y) in NDC.
        Matches pytorch3d PerspectiveCameras NDC formula.
        """
        N = len(self)
        fx = self.focal_length[:, 0]
        fy = self.focal_length[:, 1]
        px = self.principal_point[:, 0]
        py = self.principal_point[:, 1]

        K = torch.zeros((N, 4, 4), device=self.device, dtype=self.dtype)
        K[:, 0, 0] = fx
        K[:, 1, 1] = fy
        K[:, 2, 0] = px
        K[:, 2, 1] = py
        K[:, 3, 2] = 1.0
        K[:, 2, 3] = 1.0
        return K

    def full_projection_matrix(self) -> torch.Tensor:
        """(N, 4, 4) world->NDC. v_ndc_h = v_world_h @ M."""
        return self.world_to_view_matrix() @ self.projection_matrix()

    def transform_points(self, points: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        Project world-space points to NDC.

        Args:
            points: (N, P, 3) or (P, 3) — if (P, 3), broadcast across N cameras.

        Returns:
            (N, P, 3) with (x_ndc, y_ndc, z_view).
        """
        if points.dim() == 2:
            points = points.unsqueeze(0).expand(len(self), -1, -1)
        ones = torch.ones_like(points[..., :1])
        pts_h = torch.cat([points, ones], dim=-1)           # (N, P, 4)
        M = self.full_projection_matrix()                    # (N, 4, 4)
        out = torch.bmm(pts_h, M)                            # (N, P, 4)
        w = out[..., 3:4].clamp(min=eps)
        return out[..., :3] / w

    @classmethod
    def from_uco3d(cls, cams) -> "Camera":
        """Convert a uco3d `Cameras` (pytorch3d PerspectiveCameras-compatible) to Camera."""
        return cls(
            R=cams.R,
            T=cams.T,
            focal_length=cams.focal_length,
            principal_point=cams.principal_point,
            image_size=getattr(cams, "image_size", None),
        )


def concat_cameras(cams: list[Camera]) -> Camera:
    def _cat(attr):
        vals = [getattr(c, attr) for c in cams]
        if any(v is None for v in vals):
            return None
        return torch.cat(vals, dim=0)

    return Camera(
        R=torch.cat([c.R for c in cams], dim=0),
        T=torch.cat([c.T for c in cams], dim=0),
        focal_length=_cat("focal_length"),
        principal_point=_cat("principal_point"),
        image_size=_cat("image_size"),
    )


@dataclass(slots=True)
class FrameRecord:
    sequence_name: str
    frame_number: int
    image_rgb: Optional[torch.Tensor] = None
    mask: Optional[torch.Tensor] = None
    camera: Optional[Camera] = None
    orig_size_hw: Optional[torch.Tensor] = None
    segmented_point_cloud: Optional[Any] = None


@dataclass(slots=True)
class SequenceSample:
    sequence_name: str
    frame_numbers: torch.Tensor
    cameras: Camera
    image_rgb: Optional[torch.Tensor] = None
    masks: Optional[torch.Tensor] = None
    valid_masks: Optional[torch.Tensor] = None
    orig_sizes_hw: Optional[torch.Tensor] = None
    segmented_point_cloud: Optional[Any] = None
    object_size: Optional[torch.Tensor] = None
    obj_center: Optional[torch.Tensor] = None
    symmetry: Optional[torch.Tensor] = None

    @property
    def num_frames(self) -> int:
        return int(self.frame_numbers.numel())

    @classmethod
    def from_frames(cls, frames: List[FrameRecord]) -> "SequenceSample":
        if not frames:
            raise ValueError("SequenceSample.from_frames requires at least one frame")
        seq = frames[0].sequence_name
        for f in frames:
            if f.sequence_name != seq:
                raise ValueError(f"Mixed sequences: {seq!r} vs {f.sequence_name!r}")
            if f.camera is None or f.camera.R.dim() != 3 or f.camera.R.shape[0] != 1:
                raise ValueError("Each frame must have a camera with batch=1")

        cameras = concat_cameras([f.camera for f in frames])
        frame_numbers = torch.tensor([f.frame_number for f in frames], dtype=torch.long)
        image_rgb = _stack([f.image_rgb for f in frames])
        masks = _stack([f.mask for f in frames])
        orig_sizes_hw = _stack([f.orig_size_hw for f in frames])
        seg_pc = next(
            (f.segmented_point_cloud for f in frames if f.segmented_point_cloud is not None),
            None,
        )
        return cls(
            sequence_name=seq,
            frame_numbers=frame_numbers,
            cameras=cameras,
            image_rgb=image_rgb,
            masks=masks,
            valid_masks=None,
            orig_sizes_hw=orig_sizes_hw,
            segmented_point_cloud=seg_pc,
        )


@dataclass
class Batch:
    sequences: List[SequenceSample]
    cameras: Camera
    image_rgb: Optional[torch.Tensor] = None
    masks: Optional[torch.Tensor] = None
    valid_masks: Optional[torch.Tensor] = None
    orig_sizes_hw: Optional[torch.Tensor] = None
    sequence_names: List[str] = field(default_factory=list)
    seq_lengths: List[int] = field(default_factory=list)
    seq_offsets: List[int] = field(default_factory=list)
    obj_sizes: Optional[torch.Tensor] = None
    obj_centers: Optional[torch.Tensor] = None
    symmetries: Optional[torch.Tensor] = None
    segmented_point_clouds: List[Any] = field(default_factory=list)
    annotations: Optional[Any] = None

    def __len__(self) -> int:
        return sum(self.seq_lengths)

    @property
    def num_sequences(self) -> int:
        return len(self.sequences)

    @property
    def num_frames(self) -> int:
        return sum(self.seq_lengths)

    def to(self, device=None, non_blocking: bool = False) -> "Batch":
        def mv(t):
            return None if t is None else t.to(device=device, non_blocking=non_blocking)

        return Batch(
            sequences=self.sequences,
            cameras=self.cameras.to(device=device, non_blocking=non_blocking),
            image_rgb=mv(self.image_rgb),
            masks=mv(self.masks),
            valid_masks=mv(self.valid_masks),
            orig_sizes_hw=mv(self.orig_sizes_hw),
            sequence_names=list(self.sequence_names),
            seq_lengths=list(self.seq_lengths),
            seq_offsets=list(self.seq_offsets),
            obj_sizes=mv(self.obj_sizes),
            obj_centers=mv(self.obj_centers),
            symmetries=mv(self.symmetries),
            segmented_point_clouds=[
                pc if pc is None else pc.to(device=device) for pc in self.segmented_point_clouds
            ],
            annotations=None if self.annotations is None else self.annotations.to(device=device),
        )


def _stack(tensors):
    return torch.stack(tensors) if tensors[0] is not None else None
