"""Depth: scale-and-shift alignment in disparity or depth space, then AbsRel."""

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize

from .depth_alignment import align_depth_least_square, depth2disparity, disparity2depth
from .segmentation import load_gray


def load_depth(path, shape):
    """Load an 8-bit grayscale or 16-bit PNG depth prediction resized to `shape`."""
    with Image.open(path) as image:
        if image.mode.startswith("I;16"):   # 16-bit PNG (e.g. Marigold, Lotus-2)
            array = np.asarray(image, dtype=np.float32) / 65535.0
            tensor = torch.from_numpy(array)[None, None]
            return resize(tensor, list(shape), interpolation=InterpolationMode.BILINEAR,
                          antialias=True)[0, 0].numpy().astype(np.float32)
    return load_gray(path, shape).astype(np.float32)


def align(gt, valid, pred, lower, upper, alignment="least_square_disparity"):
    """Scale-and-shift align `pred` to the ground truth; returns metric depth clipped to the range."""
    if alignment == "least_square":
        if not valid.any():
            raise ValueError("No valid ground-truth pixels for alignment")
        aligned, _, _ = align_depth_least_square(gt, pred, valid)
        return np.clip(aligned, lower, upper)
    if alignment == "least_square_disparity":
        # Least-squares scale and shift to ground-truth disparity (brighter = closer).
        disparity, positive = depth2disparity(gt, return_mask=True)
        fit = valid & positive & (pred > 0)
        if not fit.any():
            raise ValueError("No positive prediction pixels for alignment")
        aligned, _, _ = align_depth_least_square(disparity, pred, fit)
        return np.clip(disparity2depth(np.clip(aligned, 1e-3, None)), lower, upper)
    raise ValueError(f"Unknown depth alignment: {alignment}")


def benchmark_crop(dataset, array):
    """KITTI benchmark crop (bottom 352 rows, centre 1216 columns); other datasets are left as they are."""
    if dataset != "kitti":
        return array
    h, w = array.shape[:2]
    return array[h - 352:, (w - 1216) // 2:(w - 1216) // 2 + 1216]


def load_prediction(dataset, sample, data_root, path):
    """Prediction on the ground-truth grid: resized to the full frame, then cropped like the ground truth."""
    if dataset == "diode":
        frame = np.load(data_root / sample.target["depth"], mmap_mode="r").squeeze().shape
    else:
        with Image.open(data_root / sample.target["depth"]) as image:
            frame = image.size[::-1]
    return benchmark_crop(dataset, load_depth(path, frame))


def score(dataset, sample, data_root, path, alignment="least_square_disparity"):
    gt, valid, lower, upper = load_target(dataset, sample, data_root)
    depth = align(gt, valid, load_prediction(dataset, sample, data_root, path), lower, upper, alignment)
    p, g, v = torch.from_numpy(depth), torch.from_numpy(gt), torch.from_numpy(valid)
    error = torch.abs(p - g) / g
    error[~v] = 0
    return {"abs_rel": float(error.sum() / v.sum())}


def aggregate(rows):
    return {"AbsRel": float(np.mean([r["abs_rel"] for r in rows]))}


def load_target(dataset, sample, data_root):
    """Return ground-truth depth (m), validity mask and the clipping range."""
    if dataset == "diode":
        gt = np.load(data_root / sample.target["depth"]).squeeze().astype(np.float32)
        valid = np.load(data_root / sample.target["valid_mask"]).squeeze().astype(bool)
        return gt, valid & (gt > 0.6) & (gt < 350.0), 0.6, 350.0   # same range rule as the other datasets
    with Image.open(data_root / sample.target["depth"]) as image:
        gt = np.asarray(image) / (256.0 if dataset == "kitti" else 1000.0)
    gt = gt.astype(np.float32)
    lower, upper = (1e-5, 80.0) if dataset == "kitti" else (1e-3, 10.0)
    if dataset == "kitti":
        gt = benchmark_crop(dataset, gt)   # predictions get the same crop in load_prediction
    valid = (gt > lower) & (gt < upper)
    if dataset in ("nyuv2", "kitti"):
        crop = np.zeros_like(valid)
        h, w = gt.shape
        if dataset == "nyuv2":
            crop[45:471, 41:601] = True                                # Eigen crop
        else:
            crop[int(.3324324 * h):int(.91351351 * h), int(.0359477 * w):int(.96405229 * w)] = True
        valid &= crop
    return gt, valid, lower, upper
