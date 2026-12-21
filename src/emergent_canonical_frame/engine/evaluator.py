from __future__ import annotations

import csv
import os
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from einops import einsum
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from emergent_canonical_frame.data.loader import build_loader
from emergent_canonical_frame.utils.pose import (
    estimate_T_n2c_for_frame,
    rot_err_deg,
    rot_err_deg_sym,
)

def valid_rotations_cube(device, dtype):
    Rs = []
    seen = set()
    eye = torch.eye(3, device=device, dtype=dtype)
    permutations = (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    )
    signs_set = (
        (1, 1, 1),
        (1, 1, -1),
        (1, -1, 1),
        (-1, 1, 1),
        (1, -1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (-1, -1, -1),
    )
    for perm in permutations:
        P = eye[:, perm]
        for signs in signs_set:
            S = torch.diag(torch.tensor(signs, device=device, dtype=dtype))
            R = P @ S
            if int(round(torch.det(R).item())) == 1:
                key = tuple(
                    (R.cpu().numpy() * 100).round().astype(int).flatten()
                )
                if key not in seen:
                    seen.add(key)
                    Rs.append(R)
    Rset = torch.stack(Rs, dim=0)
    if Rset.shape[0] != 24:
        raise RuntimeError(f"Expected 24 cube rotations, got {Rset.shape[0]}")
    return Rset


def convention_alignment(gt_Rs, pred_Rs, sym_error):
    best_score = (-1.0, float("-inf"), float("-inf"))
    R_align = torch.eye(3, device=gt_Rs.device, dtype=gt_Rs.dtype)
    invalid = torch.any(pred_Rs.isnan().flatten(1), dim=1)
    pred_Rs = pred_Rs[~invalid]
    gt_Rs = gt_Rs[~invalid]
    for R in valid_rotations_cube(gt_Rs.device, gt_Rs.dtype):
        rotated_pred_Rs = einsum(R, pred_Rs, "i j, b j k -> b i k")
        ang_errors = torch.stack(
            [sym_error(gt, est) for gt, est in zip(gt_Rs, rotated_pred_Rs)]
        )
        # Rotations about a symmetry axis tie on the symmetric error (up to
        # float noise, hence the rounding); the plain error breaks the tie.
        score = (
            ang_errors.lt(30.0).float().mean().item(),
            -round(ang_errors.mean().item(), 3),
            -rot_err_deg(gt_Rs, rotated_pred_Rs).mean().item(),
        )
        if score > best_score:
            best_score = score
            R_align = R
    return R_align


def load_symmetries_csv(path: str | None) -> dict[str, int]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict[str, int] = {}
    for row in rows:
        row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        category = row.get("category") or row.get("name") or row.get("class")
        value = (
            row.get("symmetry_class")
            or row.get("n_faces")
            or row.get("symmetry")
            or row.get("symmetries")
            or row.get("n_symmetries")
        )
        if category is not None and value not in (None, ""):
            out[str(category)] = int(value)
    return out


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, ListConfig)):
        return list(value)
    return [value]


def _category_names(dataset, dataset_cfg: DictConfig) -> list[str]:
    configured = _as_list(
        dataset_cfg.get("categories", None) or dataset_cfg.get("cate", None)
    )
    if configured:
        return [str(category) for category in configured]
    dataset_categories = _as_list(getattr(dataset, "categories", None))
    if dataset_categories:
        return [str(category) for category in dataset_categories]
    return ["__all__"]


def _instantiate_dataset(dataset_cfg: DictConfig, category: str | None = None):
    if category is None or category == "__all__":
        return instantiate(dataset_cfg)
    field = "cate" if "cate" in dataset_cfg else "categories"
    return instantiate(OmegaConf.merge(dataset_cfg, {field: [category]}))


def _summarize_errors(angular: torch.Tensor, symmetric: torch.Tensor) -> dict:
    nan = float("nan")
    has = len(angular) > 0
    return {
        "median_ang_error": angular.median().item() if has else nan,
        "median_ang_sym_error": symmetric.median().item() if has else nan,
        "acc_ang_15": angular.lt(15.0).float().mean().item() if has else nan,
        "acc_ang_sym_15": symmetric.lt(15.0).float().mean().item() if has else nan,
        "acc_ang_30": angular.lt(30.0).float().mean().item() if has else nan,
        "acc_ang_sym_30": symmetric.lt(30.0).float().mean().item() if has else nan,
        "n_samples": len(angular),
    }


def _print_metrics(m: dict, indent: str = "    ") -> None:
    print(
        f"{indent}Asymmetric:      median={m['median_ang_error']:.2f} deg  "
        f"Acc@15={m['acc_ang_15']:.3f}  Acc@30={m['acc_ang_30']:.3f}"
    )
    print(
        f"{indent}Symmetry-aware:  median={m['median_ang_sym_error']:.2f} deg  "
        f"Acc@15={m['acc_ang_sym_15']:.3f}  Acc@30={m['acc_ang_sym_30']:.3f}"
    )


def _evaluate_category(cfg, model, dataset, n_faces, device, poses_path):
    sym_error = partial(
        rot_err_deg_sym,
        n_faces=n_faces,
        axis=dataset.symmetry_axis,
        legacy=cfg.evaluation.symmetry_metric == "legacy",
    )
    overrides: dict[str, Any] = {}
    num_workers = cfg.evaluation.get("num_workers", None)
    if num_workers is not None:
        overrides["num_workers"] = int(num_workers)
    loader_cfg = OmegaConf.merge(cfg.training, overrides)
    loader = build_loader(dataset, loader_cfg, training=False, distributed=False)

    all_pred_Rs, all_gt_Rs, timings = [], [], []
    for batch in loader:
        batch = batch.to(device=device, non_blocking=True)
        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            inf_dict = model.infer(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start

        cameras = batch.cameras
        timings.extend([elapsed / len(cameras)] * len(cameras))
        pred_Rs = cameras.R.clone()
        for frame_idx in range(len(cameras)):
            Tn2c = estimate_T_n2c_for_frame(
                inf_dict, cameras, frame_idx, inf_dict["feat_hw"]
            )[0]
            pred_Rs[frame_idx] = Tn2c[:3, :3].transpose(-1, -2)
        all_pred_Rs.append(pred_Rs.detach())
        all_gt_Rs.append(cameras.R.detach().clone())

    if not all_pred_Rs:
        empty = torch.empty(0)
        metrics = {**_summarize_errors(empty, empty), "avg_time_ms": 0.0}
        return metrics, np.eye(3, dtype=np.float32), empty, empty

    gt_Rs = torch.cat(all_gt_Rs)
    pred_Rs = torch.cat(all_pred_Rs)
    # Raw rotations for offline alignment checks.
    np.savez(
        poses_path,
        gt=gt_Rs.cpu().numpy(),
        pred=pred_Rs.cpu().numpy(),
        names=[str(x) for x in getattr(dataset, "cur_samples", [])],
        n_faces=n_faces,
        axis=dataset.symmetry_axis,
    )
    R_align = convention_alignment(gt_Rs, pred_Rs, sym_error)
    aligned_pred_Rs = [R_align @ R for R in pred_Rs]
    angular_errors = torch.stack(
        [rot_err_deg(gt, pred) for gt, pred in zip(gt_Rs, aligned_pred_Rs)]
    )
    if n_faces == 1:
        symmetry_errors = angular_errors
    else:
        symmetry_errors = torch.stack(
            [
                sym_error(gt, pred)
                for gt, pred in zip(gt_Rs, aligned_pred_Rs)
            ]
        )
    angular_valid = angular_errors[~torch.isnan(angular_errors)]
    symmetry_valid = symmetry_errors[~torch.isnan(symmetry_errors)]
    metrics = {
        **_summarize_errors(angular_valid, symmetry_valid),
        "n_samples": len(angular_errors),
        "avg_time_ms": 1000.0 * sum(timings) / len(timings),
    }
    return metrics, R_align.cpu().numpy(), angular_valid.cpu(), symmetry_valid.cpu()


def evaluate(cfg: DictConfig, model, device: torch.device, prefix: Path):
    """Evaluates `cfg.dataset` per category and writes `<prefix>*.csv/npz`."""
    metric = cfg.evaluation.symmetry_metric
    if metric not in ("object", "legacy"):
        raise ValueError(f"symmetry_metric must be 'object' or 'legacy', not {metric!r}")
    symmetries = load_symmetries_csv(cfg.evaluation.get("symmetries_csv", None))
    dataset_cfg = cfg.dataset
    dataset_name = str(dataset_cfg._target_).rsplit(".", 1)[-1]

    probe_dataset = None
    categories = _as_list(
        dataset_cfg.get("categories", None) or dataset_cfg.get("cate", None)
    )
    if not categories:
        probe_dataset = instantiate(dataset_cfg)
        categories = _category_names(probe_dataset, dataset_cfg)
    categories = [str(category) for category in categories] or ["__all__"]

    print(f"Evaluating dataset: {dataset_name}")
    metrics_per_category, alignments = {}, {}
    all_angular, all_symmetric = [], []

    for category in categories:
        if probe_dataset is not None and (
            hasattr(probe_dataset, "setup_samples") or category == "__all__"
        ):
            dataset = probe_dataset
        else:
            dataset = _instantiate_dataset(dataset_cfg, category)
        if hasattr(dataset, "setup_samples"):
            dataset.setup_samples([category])
        dataset_symmetries = getattr(dataset, "symmetries", {}) or {}
        n_faces = int(symmetries.get(category, dataset_symmetries.get(category, 1)))
        print(f"  Category: {category}, #sequences: {len(dataset)}, n_faces: {n_faces}")

        metrics, R_align, angular, symmetric = _evaluate_category(
            cfg, model, dataset, n_faces, device,
            f"{prefix}_{category}_poses.npz",
        )
        metrics_per_category[category] = metrics
        alignments[category] = R_align
        all_angular.append(angular)
        all_symmetric.append(symmetric)
        _print_metrics(metrics)

    np.savez(f"{prefix}_alignments.npz", **alignments)

    angular = torch.cat(all_angular)
    symmetric = torch.cat(all_symmetric)
    global_row = _summarize_errors(angular, symmetric)
    print("  Dataset-global metrics:")
    _print_metrics(global_row)

    category_df = pd.DataFrame.from_dict(metrics_per_category, orient="index")
    category_average = category_df.drop(columns=["n_samples"]).mean().to_dict()
    category_average["n_samples"] = category_df["n_samples"].sum()
    metrics_per_category["__global__"] = global_row
    metrics_per_category["__category_avg__"] = category_average

    output_df = pd.DataFrame.from_dict(metrics_per_category, orient="index")
    output_df.index.name = "category"
    csv_path = f"{prefix}.csv"
    output_df.to_csv(csv_path)
    print(f"Saved to {csv_path}")
