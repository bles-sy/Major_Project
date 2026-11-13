"""The bridge between the website and the AI.

Run from the backend folder:   uvicorn api.main:app --port 8000

GET  /api/health                 -> is the AI ready?
GET  /api/samples                -> held-out demo patients
POST /api/predict/sample         -> predict a demo patient with the fold model that NEVER saw it
POST /api/predict/upload         -> predict a new X-ray (+ optional notes / clinical numbers)
"""
import base64
import io
import json
import os
import threading

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config as C
from pipeline import data, explain as E, features, models as M
from pipeline.images import LungCropper, center_square, crop_to_lungs, load_gray, resize

app = FastAPI(title="Multimodal Pneumonia AI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

NAMES = {m["key"]: m["name"] for m in M.MODEL_INFO}
_lock = threading.Lock()
_state: dict = {}


DEMO_DIR = C.ROOT / "demo"


def _load_full():
    """Local mode: the full dataset + cache. Rows are indexed by their dataset id."""
    df, _ = data.load_clean()
    feats = features.build_or_load(df)
    R = M.make_raw(df, feats)
    return R, feats["crops"], {i: i for i in range(len(df))}, C.RESULTS_DIR


def _load_demo():
    """Online mode: only the 12 demo patients (see make_demo_bundle.py)."""
    z = np.load(DEMO_DIR / "demo_bundle.npz")
    R = {k: z[k] for k in ("img", "txt", "tab", "m_img", "m_txt")}
    R["text"] = [str(t) for t in z["text"]]
    return R, z["crops"], {int(i): pos for pos, i in enumerate(z["ids"])}, DEMO_DIR


def S() -> dict:
    """Loads everything once, on first use."""
    with _lock:
        if _state:
            return _state
        if not (C.MODELS_DIR / "fold_0.joblib").exists():
            raise HTTPException(503, "Models not trained yet. Run: python run_pipeline.py")
        if os.environ.get("DEMO_MODE") != "1" and (C.DATA_DIR / "metadata.csv").exists() and (C.CACHE_DIR / "features.npz").exists():
            R, crops, row, res_dir = _load_full()
        elif (DEMO_DIR / "demo_bundle.npz").exists():
            R, crops, row, res_dir = _load_demo()
        else:
            raise HTTPException(503, "No data. Run python run_pipeline.py (or make_demo_bundle.py for the online demo).")
        res = json.loads((res_dir / "results.json").read_text())
        best_key = next(m["key"] for m in M.MODEL_INFO if m["name"] == res["best_fusion"])
        folds = [joblib.load(C.MODELS_DIR / f"fold_{f}.joblib") for f in range(C.N_FOLDS)]
        _state.update(R=R, crops=crops, row=row, folds=folds, best=best_key,
                      encoder=features.ImageEncoder(),
                      heads=[E.image_head(f["prep"], f["models"]["image"]) for f in folds],
                      samples=json.loads((res_dir / "samples.json").read_text()))
        return _state


def lazy(name, factory):
    with _lock:
        if name not in _state:
            _state[name] = factory()
        return _state[name]


def b64(img) -> str:
    return "data:image/png;base64," + base64.b64encode(E.png_bytes(img)).decode()


def predict(R1: dict, fold_ids: list[int], crop_u8: np.ndarray, use_image: bool) -> dict:
    st = S()
    probs = {k: [] for k in NAMES}
    attn = []
    for f in fold_ids:
        fm = st["folds"][f]
        X = fm["prep"].transform(R1)
        for k in NAMES:
            probs[k].append(float(fm["models"][k].predict(X)[0]))
        attn.append(fm["models"]["attention"].predict(X, return_attention=True)[1][0])
    p = {NAMES[k]: float(np.mean(v)) for k, v in probs.items()}
    a = np.mean(attn, 0)
    headline = p[NAMES[st["best"]]]
    out = {
        "headline_model": NAMES[st["best"]], "p_covid": headline,
        "prediction": "COVID-19 pneumonia" if headline >= 0.5 else "Other pneumonia",
        "per_model": p,
        "attention": {"X-ray": float(a[0]), "Doctor's notes": float(a[1]), "Clinical numbers": float(a[2])},
        "xray_png": b64(E.overlay(crop_u8, np.zeros(crop_u8.shape, np.float32))),
        "heatmap_png": None,
    }
    if use_image:
        w, b = E.average_heads([st["heads"][f] for f in fold_ids])
        cam, _ = E.gradcam(st["encoder"], crop_u8[None], w, b)
        out["heatmap_png"] = b64(E.overlay(crop_u8, cam[0]))
    return out


def drops(use_image, use_notes, use_clinical):
    return [m for m, on in [("img", use_image), ("txt", use_notes), ("tab", use_clinical)] if not on]


@app.get("/api/health")
def health():
    try:
        st = S()
        return {"ready": True, "best_fusion": NAMES[st["best"]], "n_samples": len(st["samples"])}
    except HTTPException as e:
        return {"ready": False, "detail": e.detail}


@app.get("/api/samples")
def samples():
    return S()["samples"]


class SampleRequest(BaseModel):
    id: int
    use_image: bool = True
    use_notes: bool = True
    use_clinical: bool = True
    heatmap: bool = True   # false = faster (used for the "what if" comparisons)


@app.post("/api/predict/sample")
def predict_sample(req: SampleRequest):
    st = S()
    s = next((s for s in st["samples"] if s["id"] == req.id), None)
    if s is None:
        raise HTTPException(404, "Unknown sample")
    if not (req.use_image or req.use_notes or req.use_clinical):
        raise HTTPException(400, "Keep at least one modality switched on")
    r = st["row"][req.id]
    R1 = M.drop_modalities(M.subset(st["R"], [r]), drops(req.use_image, req.use_notes, req.use_clinical))
    out = predict(R1, [s["fold"]], st["crops"][r], req.use_image and req.heatmap)
    out.update(true_label=s["true_label"], masked_note=s["note"] if req.use_notes else "",
               model_note=f"Predicted by the fold-{s['fold'] + 1} models, which never saw this patient during training.")
    return out


@app.post("/api/predict/upload")
async def predict_upload(image: UploadFile = File(...), notes: str = Form(""),
                         age: str = Form(""), sex: str = Form(""), temperature: str = Form(""),
                         pO2_saturation: str = Form(""), leukocyte_count: str = Form(""),
                         neutrophil_count: str = Form(""), lymphocyte_count: str = Form(""),
                         use_notes: bool = Form(True), use_clinical: bool = Form(True)):
    st = S()
    try:
        gray = load_gray(io.BytesIO(await image.read()))
    except Exception:
        raise HTTPException(400, "Could not read the image. Use a PNG or JPG chest X-ray.")
    im512 = resize(center_square(gray), C.SEG_SIZE)
    cropper = lazy("cropper", LungCropper)
    mask = cropper.lung_masks(im512[None])[0] if cropper.model is not None else None
    crop, _, crop_ok = crop_to_lungs(im512, mask)

    masked = data.mask_note(notes)
    row = pd.DataFrame([{"age": age, "sex": sex, "temperature": temperature, "pO2_saturation": pO2_saturation,
                         "leukocyte_count": leukocyte_count, "neutrophil_count": neutrophil_count,
                         "lymphocyte_count": lymphocyte_count}]).replace("", np.nan)
    tab = data.build_tabular(row).to_numpy(dtype=np.float64)
    has_note = len(masked) >= 3
    txt = (lazy("text_encoder", features.TextEncoder).embed([masked]) if has_note
           else np.zeros((1, st["R"]["txt"].shape[1]), np.float32))
    R1 = {"img": st["encoder"].embed(crop[None]), "txt": txt, "tab": tab, "text": [masked],
          "m_img": np.ones(1, np.float32), "m_txt": np.array([float(has_note)], np.float32)}
    R1 = M.drop_modalities(R1, drops(True, use_notes and has_note, use_clinical))
    out = predict(R1, list(range(C.N_FOLDS)), crop, True)
    out.update(true_label=None, masked_note=masked if use_notes else "", lung_crop_ok=crop_ok,
               model_note="Average of the 5 cross-validation fold models. Research prototype, not for clinical use.")
    return out
