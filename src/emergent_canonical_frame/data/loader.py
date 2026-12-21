import torch
from torch.utils.data import DataLoader
from typing import Optional, List

from emergent_canonical_frame.data.augmentations import (
    SampleTransform,
    SharedIteration,
    transform_from_cfg,
)
from emergent_canonical_frame.data.structures import SequenceSample, Batch, concat_cameras

def safe_collate(samples: List[Optional[SequenceSample]]) -> Batch:
    kept = [s for s in samples if s is not None]
    return sequences_to_batch(kept)


def _cat(tensors: List[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
    return None if any(t is None for t in tensors) else torch.cat(tensors, dim=0)

def _per_frame(
    per_seq: List[Optional[torch.Tensor]], seq_lengths: List[int]
) -> Optional[torch.Tensor]:
    if any(t is None for t in per_seq):
        return None
    parts = []
    for vec, length in zip(per_seq, seq_lengths):
        v = vec if vec.dim() == 2 else vec.unsqueeze(0)
        parts.append(v.expand(length, -1))
    return torch.cat(parts, dim=0)



def sequences_to_batch(samples: List[SequenceSample]) -> Batch:

    seq_lengths = [s.num_frames for s in samples]
    seq_offsets: List[int] = []
    running = 0
    for length in seq_lengths:
        seq_offsets.append(running)
        running += length

    return Batch(
        sequences=samples,
        cameras=concat_cameras([s.cameras for s in samples]),
        image_rgb=_cat([s.image_rgb for s in samples]),
        masks=_cat([s.masks for s in samples]),
        valid_masks=_cat([s.valid_masks for s in samples]),
        orig_sizes_hw=_cat([s.orig_sizes_hw for s in samples]),
        sequence_names=[s.sequence_name for s in samples],
        seq_lengths=seq_lengths,
        seq_offsets=seq_offsets,
        obj_sizes=_per_frame([s.object_size for s in samples], seq_lengths),
        obj_centers=_per_frame([s.obj_center for s in samples], seq_lengths),
        symmetries=_per_frame([s.symmetry for s in samples], seq_lengths),
        segmented_point_clouds=[s.segmented_point_cloud for s in samples],
    )


class TransformedDataset(torch.utils.data.Dataset):
    def __init__(self, base, transform: SampleTransform):
        self.base = base
        self.transform = transform
        self.epoch_state = SharedIteration(int(getattr(base, "epoch", 0)))

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx) -> Optional[SequenceSample]:
        epoch = self.epoch_state.get()
        base_epoch = getattr(self.base, "epoch", None)
        if hasattr(self.base, "set_epoch") and base_epoch != epoch:
            self.base.set_epoch(epoch)
        sample = self.base[idx]
        return None if sample is None else self.transform(sample)

    def set_epoch(self, epoch: int) -> None:
        self.epoch_state.set(epoch)

    def set_iteration(self, iteration: int) -> None:
        self.transform.set_iteration(iteration)


def build_loader(
    dataset,
    cfg,
    *,
    training: bool = True,
    distributed: bool = False,
    world_size: int = 1,
    rank: int = 0,
    transform: Optional[SampleTransform] = None,
) -> DataLoader:
    transform = transform or transform_from_cfg(cfg, training=training)
    ds = TransformedDataset(dataset, transform)

    sampler = None
    shuffle = training
    if distributed and training:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        shuffle = False

    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size if training else 1,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=training and cfg.num_workers > 0,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
        collate_fn=safe_collate,
    )
    return loader 