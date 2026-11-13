"""Step 4: turn every X-ray and every note into numbers (embeddings) with frozen,
pretrained encoders, and save them to disk (the cache) so this slow step runs only once.

- Image: torchxrayvision DenseNet-121 trained on >200k chest X-rays -> 1024 numbers.
- Text:  Bio_ClinicalBERT trained on clinical notes -> 768 numbers (mean of token vectors).
"""
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from .images import LungCropper, degrade, to_xrv

torch.set_num_threads(max(1, torch.get_num_threads()))


class ImageEncoder:
    def __init__(self):
        import torchxrayvision as xrv
        self.model = xrv.models.DenseNet(weights=C.IMAGE_WEIGHTS).eval()

    @staticmethod
    def to_tensor(crops_u8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(to_xrv(crops_u8.astype(np.float32))[:, None]).float()

    def feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.features(x)                       # (B, 1024, 7, 7)

    @staticmethod
    def pool(fmap: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(F.relu(fmap), 1).flatten(1)  # (B, 1024)

    @torch.no_grad()
    def embed(self, crops_u8: np.ndarray, batch: int = 32) -> np.ndarray:
        out = [self.pool(self.feature_maps(self.to_tensor(crops_u8[i:i + batch]))).numpy()
               for i in range(0, len(crops_u8), batch)]
        return np.concatenate(out).astype(np.float32)


class TextEncoder:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(C.TEXT_MODEL)
        self.model = AutoModel.from_pretrained(C.TEXT_MODEL).eval()

    @torch.no_grad()
    def embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            chunk = [t if t else "." for t in texts[i:i + batch]]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=C.TEXT_MAX_TOKENS,
                           return_tensors="pt")
            h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).numpy())
        return np.concatenate(out).astype(np.float32)


def degradation_keys():
    return [f"noise_{l}" for l in C.NOISE_LEVELS] + [f"blur_{l}" for l in C.BLUR_LEVELS]


def build_or_load(df) -> dict:
    """Returns dict with img (N,1024), txt (N,768), img_<degradation> (N,1024), crops, masks."""
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feat_f, crop_f = C.CACHE_DIR / "features.npz", C.CACHE_DIR / "crops.npz"
    files = df["filename"].to_numpy().astype(str)

    notes = df["note_masked"].tolist()
    note_hash = np.array(hashlib.sha256("\n".join(notes).encode()).hexdigest())
    if feat_f.exists():
        z = np.load(feat_f, allow_pickle=False)
        if len(z["filenames"]) == len(files) and (z["filenames"] == files).all():
            print("Loaded cached features (skipping the slow step).")
            feats = {k: z[k].astype(np.float32) for k in z.files if k not in ("filenames", "note_hash")}
            if "note_hash" not in z.files or str(z["note_hash"]) != str(note_hash):
                print("Notes masking changed -> re-encoding the notes only (a few minutes)...")
                feats["txt"] = TextEncoder().embed(notes)
                save = {k: (v.astype(np.float16) if k.startswith("img_") else v) for k, v in feats.items()}
                np.savez_compressed(feat_f, filenames=files, note_hash=note_hash, **save)
            if crop_f.exists():
                cz = np.load(crop_f)
                feats.update(crops=cz["crops"], masks=cz["masks"], crop_ok=cz["ok"])
            return feats
        print("Cache does not match the data; rebuilding.")

    print("Step 1/3: lung segmentation + crop (slowest step on CPU)...")
    crops, masks, ok = LungCropper().process(df["path"].tolist())
    np.savez_compressed(crop_f, crops=crops, masks=masks, ok=ok)

    print("Step 2/3: image embeddings (original + 6 degraded versions)...")
    enc = ImageEncoder()
    feats = {"img": enc.embed(crops)}
    for i, key in enumerate(degradation_keys()):
        kind, level = key.split("_")
        feats[f"img_{key}"] = enc.embed(degrade(crops, kind, float(level), seed=C.SEED + i))
        print(f"  {key} done")

    print("Step 3/3: text embeddings with Bio_ClinicalBERT...")
    feats["txt"] = TextEncoder().embed(notes)

    save = {k: (v.astype(np.float16) if k.startswith("img_") else v) for k, v in feats.items()}
    np.savez_compressed(feat_f, filenames=files, note_hash=note_hash, **save)
    feats.update(crops=crops, masks=masks, crop_ok=ok)
    return feats
