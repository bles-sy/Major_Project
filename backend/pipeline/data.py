"""Step 1-2: download, clean, label, and leakage control.

Plain-language summary
- Keep only front-view chest X-rays of pneumonia with a known cause.
- Label 1 = COVID-19 pneumonia, 0 = other pneumonia (bacterial / other viral / fungal / ...).
- Hide words in the doctor's notes that would give the answer away.
- Never use outcome columns (ICU, survival, PCR result, ...) as inputs.
"""
import os
import re
import subprocess

import numpy as np
import pandas as pd

import config as C


def download_dataset():
    """Clone the public dataset once (about 1 GB). Skips if already present."""
    if (C.DATA_DIR / "metadata.csv").exists():
        return
    C.DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading dataset (one time)...")
    subprocess.run(["git", "clone", "--depth", "1", C.DATASET_URL, str(C.DATA_DIR)], check=True)


# ---------------------------------------------------------------- labels / cleaning
def load_clean() -> tuple[pd.DataFrame, list[dict]]:
    """Returns the cleaned table (one row per X-ray image) and the cleaning flow for the report."""
    meta = pd.read_csv(C.DATA_DIR / "metadata.csv")
    flow = []

    def log(step, d):
        flow.append({"step": step, "images": int(len(d)), "patients": int(d["patientid"].nunique())})

    df = meta.copy()
    log("All records in metadata.csv", df)
    df = df[df["modality"].astype(str).str.strip().str.lower() == "x-ray"]
    log("X-ray only (CT removed)", df)
    df = df[df["view"].astype(str).str.strip().str.upper().str.startswith(("PA", "AP"))]
    log("Frontal views only (PA / AP)", df)
    df = df[df["folder"].astype(str).str.strip() == "images"]
    df["finding"] = df["finding"].astype(str).str.strip()
    # "Pneumonia/<type>/..." = pneumonia with a known cause. Plain "Pneumonia" (unknown cause),
    # "No Finding", tuberculosis, "todo" etc. are excluded so labels are clean.
    df = df[df["finding"].str.startswith("Pneumonia/")]
    log("Pneumonia with a known cause", df)

    df["label"] = df["finding"].str.contains("COVID-19", regex=False).astype(int)
    df["subtype"] = df["finding"].str.split("/").str[1:].str.join(" / ")
    df["path"] = [str(C.DATA_DIR / "images" / f) for f in df["filename"]]
    df = df[df["path"].map(os.path.exists)]
    df = df.drop_duplicates("filename")
    df["patientid"] = df["patientid"].astype(str)
    log("Image file present, duplicates removed", df)

    df = df.reset_index(drop=True)
    df["note_masked"] = df["clinical_notes"].map(mask_note)
    df["has_note"] = df["note_masked"].str.len() >= 3
    tab = build_tabular(df)
    for c in C.TAB_COLS:
        df[c] = tab[c]
    assert not set(C.FORBIDDEN_INPUTS) & set(C.TAB_COLS), "an outcome column leaked into the inputs"
    return df, flow


# ---------------------------------------------------------------- text leakage control
# Anything that names the diagnosis, the germ, the confirming test, the treatment, or the
# time/place of the 2020 outbreak is replaced by [MASK]. Symptoms and imaging descriptions stay.
_LEAK_TERMS = [
    r"covid[\s\-]*19", r"covid", r"sars[\s\-]*co[\s\-]*v[\s\-]*2", r"sars[\s\-]*cov", r"sars",
    r"mers[\s\-]*cov", r"mers", r"2019[\s\-]*n[\s\-]*cov", r"\bn[\s\-]*cov\b",
    r"corona\s*virus(es)?", r"corona",
    r"rt[\s\-]*pcr", r"\bpcr\b", r"swabs?", r"nucleic acid", r"antigens?", r"serolog\w*",
    r"antibod\w*", r"cultures?d?", r"sputum culture",
    r"influenza\w*", r"\bflu\b", r"h1n1", r"h3n2", r"strep\w*", r"pneumococc\w*",
    r"staph\w*", r"mrsa", r"klebsiella", r"legionell\w*", r"mycoplasma\w*", r"chlamyd\w*",
    r"pneumocystis", r"jirovecii", r"carinii", r"\bpcp\b", r"\bpjp\b", r"aspergill\w*",
    r"candida\w*", r"nocardi\w*", r"varicella", r"herpes", r"\bhsv\b", r"\bvzv\b",
    r"e\.?\s?coli", r"escherichia", r"haemophilus", r"pseudomonas", r"tubercul\w*", r"\btb\b",
    r"lipoid", r"aspiration", r"bacteri\w*", r"fung\w*", r"viral", r"virus\w*", r"\brsv\b",
    r"cryptococc\w*", r"histoplasm\w*", r"actinomyc\w*", r"chlamydophila", r"moraxella",
    r"antibiotic\w*", r"antiviral\w*", r"oseltamivir", r"tamiflu", r"lopinavir", r"ritonavir",
    r"hydroxychloroquine", r"chloroquine", r"remdesivir", r"tocilizumab", r"favipiravir",
    r"arbidol", r"umifenovir", r"interferon", r"ribavirin", r"\w*mycin\b", r"\w*cillin\b",
    r"\w*floxacin\b", r"\w*conazole\b", r"\w*cef\w*", r"trimethoprim", r"sulfamethoxazole",
    r"bactrim", r"cotrimoxazole", r"vancomycin", r"meropenem",
    r"wuhan", r"hubei", r"china", r"chinese", r"italy", r"italian", r"lombardy", r"iran\w*",
    r"korea\w*", r"spain", r"spanish", r"travel\w*", r"pandemic", r"epidemic", r"outbreak",
    r"quarantin\w*", r"isolation ward", r"\b(?:19|20)\d{2}\b",
    r"january", r"february", r"march", r"april", r"june", r"july", r"august", r"september",
    r"october", r"november", r"december",
    # publication / case-report artefacts (how journals write, not medicine) - found by the top-words audit
    r"\bfig\w*", r"\bfigure\w*", r"\barrow\w*", r"\bpanel\w*", r"\bcase\w*", r"\breport\w*",
    r"\bimage\s*\d+", r"\(\s*[a-d]\s*\)",
]
_LEAK_RE = re.compile("|".join(f"(?:{t})" for t in _LEAK_TERMS), flags=re.IGNORECASE)
# Used only for the audit: these must never survive masking.
_AUDIT_RE = re.compile(r"covid|sars|cov-?2|corona|pcr|wuhan|influenza|strep|pneumocystis|\b20(19|20)\b",
                       re.IGNORECASE)


def mask_note(text) -> str:
    if not isinstance(text, str):
        return ""
    t = _LEAK_RE.sub("[MASK]", text)
    t = re.sub(r"(\[MASK\][\s,\-/]*)+", "[MASK] ", t)
    return re.sub(r"\s+", " ", t).strip()


def leakage_audit(df: pd.DataFrame) -> dict:
    remaining = int(df["note_masked"].map(lambda s: bool(_AUDIT_RE.search(s))).sum())
    raw_hits = int(df["clinical_notes"].fillna("").map(lambda s: bool(_AUDIT_RE.search(s))).sum())
    return {"notes_with_giveaway_words_before": raw_hits,
            "notes_with_giveaway_words_after": remaining,
            "forbidden_columns_never_used": C.FORBIDDEN_INPUTS}


# ---------------------------------------------------------------- tabular features
def build_tabular(df: pd.DataFrame) -> pd.DataFrame:
    """Numbers only, with unit fixes and plausibility checks. Missing stays NaN (handled later)."""
    t = pd.DataFrame(index=df.index)
    for c in C.TAB_NUMERIC:
        t[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    t.loc[t["temperature"] > 50, "temperature"] = (t["temperature"] - 32) * 5 / 9   # F -> C
    t.loc[t["pO2_saturation"] <= 1.0, "pO2_saturation"] *= 100                       # fraction -> %
    for c in ["leukocyte_count", "neutrophil_count", "lymphocyte_count"]:
        big = t[c] > 200                                                              # cells/uL -> 10^9/L
        t.loc[big, c] = t.loc[big, c] / 1000
    bounds = {"age": (0, 110), "temperature": (33, 43), "pO2_saturation": (40, 100),
              "leukocyte_count": (0, 100), "neutrophil_count": (0, 100), "lymphocyte_count": (0, 50)}
    for c, (lo, hi) in bounds.items():
        t.loc[(t[c] < lo) | (t[c] > hi), c] = np.nan
    t["sex_male"] = df["sex"].astype(str).str.strip().str.upper().map({"M": 1.0, "F": 0.0})
    return t[C.TAB_COLS]


def describe_dataset(df: pd.DataFrame, flow: list[dict]) -> dict:
    out = {"flow": flow}
    out["classes"] = [
        {"label": "COVID-19 pneumonia", "images": int((df.label == 1).sum()),
         "patients": int(df[df.label == 1].patientid.nunique())},
        {"label": "Other pneumonia", "images": int((df.label == 0).sum()),
         "patients": int(df[df.label == 0].patientid.nunique())},
    ]
    out["subtypes"] = [{"subtype": k, "images": int(v)}
                       for k, v in df["subtype"].value_counts().items()]
    avail = []
    for name, col in [("Doctor's notes", df["has_note"])] + [(c, df[c].notna()) for c in C.TAB_COLS]:
        avail.append({"feature": name,
                      "covid_pct": round(100 * float(col[df.label == 1].mean()), 1),
                      "other_pct": round(100 * float(col[df.label == 0].mean()), 1)})
    out["availability"] = avail
    return out
