"""Gaussian fixation heatmaps shared by OSIE/MIT data, training and inference."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter


def gaussian_heatmap(x, y, img_w, img_h, hmap_w, hmap_h, sigma=1.5):
    """Gaussian blob for a fixation at pixel (x, y) of an img_w x img_h image.

    Returns a (hmap_h, hmap_w) float32 array summing to 1; sigma is in heatmap pixels.
    """
    hmap = np.zeros((hmap_h, hmap_w), dtype=np.float32)
    xi = np.clip(int(round(x * hmap_w / img_w)), 0, hmap_w - 1)
    yi = np.clip(int(round(y * hmap_h / img_h)), 0, hmap_h - 1)
    hmap[yi, xi] = 1.0
    hmap = gaussian_filter(hmap, sigma=sigma)
    total = hmap.sum()
    if total > 0:
        hmap /= total
    return hmap


def center_gaussian(batch_size, hmap_h, hmap_w, device="cpu", sigma=1.5):
    """Gaussian blob at the heatmap centre, shape (B, 1, hmap_h, hmap_w).

    This is the initial 'previous fixation' prior used in training and inference.
    """
    hmap = gaussian_heatmap(x=hmap_w / 2, y=hmap_h / 2, img_w=hmap_w, img_h=hmap_h,
                            hmap_w=hmap_w, hmap_h=hmap_h, sigma=sigma)
    hmap_t = torch.from_numpy(hmap).to(device)
    return hmap_t.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1).clone()
