"""Builds a small "demo bundle" so the API can run online without the 1 GB dataset.

It keeps only the 12 held-out demo patients shown on the "Try a patient" page
(images already limited to CC BY / CC BY-NC-SA licences), plus the two JSON files
the API reads. Run once from the backend folder after run_pipeline.py:

    .\\.venv\\Scripts\\python make_demo_bundle.py
"""
import json
import shutil

import numpy as np

import config as C
from pipeline import data, features, models as M

DEMO_DIR = C.ROOT / "demo"


def main():
    df, _ = data.load_clean()
    feats = features.build_or_load(df)
    R = M.make_raw(df, feats)
    samples = json.loads((C.RESULTS_DIR / "samples.json").read_text())
    ids = [s["id"] for s in samples]

    DEMO_DIR.mkdir(exist_ok=True)
    sub = M.subset(R, ids)
    np.savez_compressed(
        DEMO_DIR / "demo_bundle.npz",
        ids=np.array(ids), img=sub["img"], txt=sub["txt"], tab=sub["tab"],
        text=np.array(sub["text"], dtype=str), m_img=sub["m_img"], m_txt=sub["m_txt"],
        crops=feats["crops"][ids],
    )
    for f in ("results.json", "samples.json"):
        shutil.copy(C.RESULTS_DIR / f, DEMO_DIR / f)
    size = sum(p.stat().st_size for p in DEMO_DIR.iterdir()) / 1e6
    print(f"Demo bundle written to {DEMO_DIR} ({len(ids)} patients, {size:.1f} MB)")


if __name__ == "__main__":
    main()
