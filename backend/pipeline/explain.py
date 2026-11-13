"""Step 8: explainability.
- Grad-CAM: where on the X-ray the image model looked (should be inside the lungs).
- SHAP: which clinical numbers pushed the tabular model towards COVID or other.
- Top words: which (masked) note words the bag-of-words text model relied on.
"""
import io

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

import config as C


def image_head(prep, image_model):
    """Fold the scaler + logistic regression into one linear layer on raw DenseNet features."""
    w = image_model.clf.coef_[0] / prep.sc_img.scale_
    b = image_model.clf.intercept_[0] - float((prep.sc_img.mean_ * w).sum())
    return w.astype(np.float32), float(b)


def average_heads(heads):
    return np.mean([h[0] for h in heads], 0).astype(np.float32), float(np.mean([h[1] for h in heads]))


def gradcam(encoder, crops_u8: np.ndarray, w: np.ndarray, b: float):
    """Returns (cams (N,224,224) in 0..1, prob_covid (N,)). Explains the predicted class."""
    x = encoder.to_tensor(crops_u8)
    W = torch.from_numpy(w)
    with torch.enable_grad():
        fmap = encoder.feature_maps(x)
        fmap.retain_grad()
        logit = encoder.pool(fmap) @ W + b
        logit.sum().backward()
    sign = torch.sign(logit.detach()).view(-1, 1, 1, 1)
    sign[sign == 0] = 1
    weights = (fmap.grad * sign).mean((2, 3), keepdim=True)
    cam = F.relu((weights * fmap.detach()).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=crops_u8.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam.numpy()
    cam = cam / (cam.reshape(len(cam), -1).max(1)[:, None, None] + 1e-8)
    encoder.model.zero_grad(set_to_none=True)
    return cam, torch.sigmoid(logit.detach()).numpy()


def lung_focus(cams, masks) -> dict:
    """Share of the heatmap that falls inside the lungs vs. the share of the picture that is lung."""
    inside = (cams * masks).reshape(len(cams), -1).sum(1) / (cams.reshape(len(cams), -1).sum(1) + 1e-8)
    area = masks.reshape(len(masks), -1).mean(1)
    return {"heatmap_inside_lungs_pct": round(100 * float(inside.mean()), 1),
            "lung_area_pct": round(100 * float(area.mean()), 1), "n_images": int(len(cams))}


def overlay(crop_u8: np.ndarray, cam: np.ndarray, alpha=0.45) -> Image.Image:
    gray = np.repeat(crop_u8[..., None], 3, -1).astype(np.float32) / 255
    heat = colormaps["inferno"](cam)[..., :3]
    out = (1 - alpha * cam[..., None]) * gray + alpha * cam[..., None] * heat
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def shap_tabular(xgb_model, tab_raw: np.ndarray, out_png) -> list[dict]:
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sv = shap.TreeExplainer(xgb_model.clf).shap_values(tab_raw)
        plt.figure()
        shap.summary_plot(sv, tab_raw, feature_names=C.TAB_COLS, show=False)
        plt.title("SHAP: effect of each clinical value (positive = towards COVID-19)", fontsize=10)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close("all")
        imp = np.abs(sv).mean(0)
        direction = [float(np.corrcoef(np.nan_to_num(tab_raw[:, j], nan=np.nanmedian(tab_raw[:, j])), sv[:, j])[0, 1])
                     if np.nanstd(tab_raw[:, j]) > 0 else 0.0 for j in range(len(C.TAB_COLS))]
        return sorted([{"feature": f, "mean_abs_shap": round(float(v), 4),
                        "higher_value_means": "more COVID-like" if d > 0 else "less COVID-like",
                        "known_in_pct": round(100 * float((~np.isnan(tab_raw[:, j])).mean()), 1)}
                       for j, (f, v, d) in enumerate(zip(C.TAB_COLS, imp, np.nan_to_num(direction)))],
                      key=lambda r: -r["mean_abs_shap"])
    except Exception as e:  # pragma: no cover
        print(f"SHAP skipped: {e}")
        return []


def top_words(tfidf_model, k=15) -> dict:
    vec, lr = tfidf_model.pipe.steps[0][1], tfidf_model.pipe.steps[1][1]
    names, coef = vec.get_feature_names_out(), lr.coef_[0]
    keep = np.array(["mask" not in n for n in names])
    names, coef = names[keep], coef[keep]
    o = np.argsort(coef)
    return {"covid": [{"word": names[i], "weight": round(float(coef[i]), 3)} for i in o[::-1][:k]],
            "other": [{"word": names[i], "weight": round(float(-coef[i]), 3)} for i in o[:k]]}
