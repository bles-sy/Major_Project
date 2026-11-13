"""Step 3: image preprocessing.

- Load any X-ray (8/16-bit, RGB, grayscale) as a 0-255 grayscale array.
- Find the lungs with a pretrained segmentation model and crop to them, so the AI cannot
  learn from hospital logos, text markers or borders (a known "shortcut" in this dataset).
- Resize to 224 x 224 for the classifier.
"""
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

import config as C


def load_gray(path) -> np.ndarray:
    img = Image.open(path)
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(img.convert("F"), dtype=np.float32)
        a = (a - a.min()) / (a.max() - a.min() + 1e-6) * 255.0
    else:
        a = np.asarray(img.convert("L"), dtype=np.float32)
    return a


def center_square(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return a[y:y + s, x:x + s]


def resize(a: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    mode = Image.NEAREST if nearest else Image.BILINEAR
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((size, size), mode),
                      dtype=np.float32)


def to_xrv(a255: np.ndarray) -> np.ndarray:
    """0..255 -> the [-1024, 1024] range torchxrayvision models expect."""
    return a255 / 255.0 * 2048.0 - 1024.0


class LungCropper:
    """Wraps torchxrayvision's chest X-ray segmentation model (PSPNet)."""

    def __init__(self):
        self.model, self.idx = None, None
        try:
            import torchxrayvision as xrv
            self.model = xrv.baseline_models.chestx_det.PSPNet().eval()
            self.idx = [self.model.targets.index("Left Lung"), self.model.targets.index("Right Lung")]
        except Exception as e:  # pragma: no cover - only if weights cannot be downloaded
            print(f"WARNING: lung segmentation unavailable ({e}); using the full image instead.")

    @torch.no_grad()
    def lung_masks(self, imgs512: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(to_xrv(imgs512)[:, None]).float()
        out = torch.sigmoid(self.model(x))
        if out.shape[-1] != imgs512.shape[-1]:
            out = torch.nn.functional.interpolate(out, size=imgs512.shape[-2:], mode="bilinear")
        return (out[:, self.idx].amax(1) > 0.5).numpy()

    def process(self, paths, batch: int = 8, log_every: int = 50):
        """Returns crops (N,224,224) uint8, lung masks (N,224,224) bool, ok flags (N,)."""
        crops, masks, oks = [], [], []
        for i in range(0, len(paths), batch):
            imgs = np.stack([resize(center_square(load_gray(p)), C.SEG_SIZE) for p in paths[i:i + batch]])
            ms = self.lung_masks(imgs) if self.model is not None else [None] * len(imgs)
            for im, m in zip(imgs, ms):
                c, mk, ok = crop_to_lungs(im, m)
                crops.append(c); masks.append(mk); oks.append(ok)
            if (i // batch) % max(1, log_every // batch) == 0:
                print(f"  lung crop {min(i + batch, len(paths))}/{len(paths)}")
        return np.stack(crops), np.stack(masks), np.array(oks)


def crop_to_lungs(im512: np.ndarray, mask):
    """Bounding box around both lungs (+5% margin). Falls back to the whole image if the
    segmentation looks wrong (lungs < 5% of the picture)."""
    ok = mask is not None and mask.mean() >= 0.05
    if ok:
        ys, xs = np.where(mask)
        pad = int(0.05 * im512.shape[0])
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, im512.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, im512.shape[1])
        crop, mcrop = im512[y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(np.float32)
    else:
        crop = im512
        mcrop = mask.astype(np.float32) if mask is not None else np.ones_like(im512)
    c = np.clip(resize(crop, C.IMG_SIZE), 0, 255).astype(np.uint8)
    m = resize(mcrop, C.IMG_SIZE, nearest=True) > 0.5
    return c, m, bool(ok)


# ---------------------------------------------------------------- robustness degradations
def degrade(crops_u8: np.ndarray, kind: str, level: float, seed: int = 0) -> np.ndarray:
    x = crops_u8.astype(np.float32) / 255.0
    if kind == "noise":
        rng = np.random.default_rng(seed)
        x = x + rng.normal(0, level, size=x.shape).astype(np.float32)
    elif kind == "blur":
        x = np.stack([gaussian_filter(im, sigma=level) for im in x])
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)
