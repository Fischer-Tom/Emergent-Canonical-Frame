"""Image preprocessing shared by training, evaluation and inference."""

import torch.nn.functional as F

RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def scale_to_fit_and_blur_pad(x, Ht, Wt, mode="bilinear", bg_down: int = 16):
    """Fit a batch into a canvas and return scale, padding and resized shape."""
    H, W = x.shape[-2:]
    s = min(Ht / H, Wt / W)
    Hr, Wr = int(round(H * s)), int(round(W * s))
    ac = False if mode == "bilinear" else None
    x_fit = F.interpolate(x, size=(Hr, Wr), mode=mode, align_corners=ac)

    # Downsample the full image before stretching it into the blurred background.
    Hs = max(1, Ht // bg_down)
    Ws = max(1, Wt // bg_down)
    x_small = F.interpolate(x, size=(Hs, Ws), mode="area")
    x_bg = F.interpolate(x_small, size=(Ht, Wt), mode=mode, align_corners=ac)
    pt, pl = (Ht - Hr) // 2, (Wt - Wr) // 2
    x_bg[:, :, pt : pt + Hr, pl : pl + Wr] = x_fit
    return x_bg, s, (pl, pt), (Hr, Wr)
