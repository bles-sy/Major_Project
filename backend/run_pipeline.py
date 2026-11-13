"""Runs the WHOLE project end to end:

    python run_pipeline.py

1. download + clean data, leakage control      5. robustness tests (missing modalities, noise, blur)
2. lung crop + feature extraction (cached)     6. explainability (Grad-CAM, SHAP, words, attention)
3. patient-grouped 5-fold CV for 7 models      7. writes results.json + figures for the website
4. metrics, 95% CIs, DeLong, calibration          and CSV tables + PNGs for the written report
"""
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from pipeline import data, explain as E, features, models as M, plots as P, stats as S

SCENARIOS = {"All modalities": [], "Notes missing": ["txt"], "Clinical numbers missing": ["tab"],
             "X-ray only (notes + numbers missing)": ["txt", "tab"], "X-ray missing": ["img"]}
NAMES = {m["key"]: m["name"] for m in M.MODEL_INFO}
KEYS = list(NAMES)
FUSIONS = [m["key"] for m in M.MODEL_INFO if m["family"] == "fusion"]
IMG_USERS = ["image"] + FUSIONS


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def main():
    t0 = time.time()
    for d in [C.CACHE_DIR, C.MODELS_DIR, C.RESULTS_DIR / "figures", C.RESULTS_DIR / "tables",
              C.RESULTS_DIR / "samples"]:
        d.mkdir(parents=True, exist_ok=True)
    fig_dir, tab_dir = C.RESULTS_DIR / "figures", C.RESULTS_DIR / "tables"

    # ------------------------------------------------------------------ 1. data
    data.download_dataset()
    df, flow = data.load_clean()
    audit = data.leakage_audit(df)
    print(f"Data: {len(df)} images, {df.patientid.nunique()} patients, {int(df.label.sum())} COVID-19")
    print(f"Leakage audit: {audit['notes_with_giveaway_words_before']} notes had give-away words, "
          f"{audit['notes_with_giveaway_words_after']} after masking")

    # ------------------------------------------------------------------ 2. features (cached)
    feats = features.build_or_load(df)
    y, groups, N = df.label.to_numpy(), df.patientid.to_numpy(), len(df)
    R = M.make_raw(df, feats)

    # ------------------------------------------------------------------ 3. cross-validation
    cv = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    folds = list(cv.split(np.zeros(N), y, groups))
    for tr, te in folds:   # sanity: no patient in both train and test
        assert not set(groups[tr]) & set(groups[te])

    nan = lambda: np.full(N, np.nan)
    oof = {s: {k: nan() for k in KEYS} for s in SCENARIOS}
    oof_deg = {d: {k: nan() for k in IMG_USERS} for d in features.degradation_keys()}
    oof_tfidf, oof_unweighted, fold_of = nan(), nan(), np.zeros(N, int)
    attn = np.full((N, 3), np.nan)
    fold_rows, gap_rows = [], []

    for f, (tr, te) in enumerate(folds):
        print(f"Fold {f + 1}/{C.N_FOLDS}: train {len(tr)} images, test {len(te)} images")
        fold_of[te] = f
        prep = M.FoldPrep().fit(M.subset(R, tr))
        Xtr = prep.transform(M.subset(R, tr))
        ms = M.train_all(Xtr, y[tr], seed=C.SEED + f)
        for k in KEYS:
            gap_rows.append({"fold": f, "model": NAMES[k], "train_auc": roc_auc_score(y[tr], ms[k].predict(Xtr))})

        for s, drop in SCENARIOS.items():
            Xte = prep.transform(M.subset(M.drop_modalities(R, drop), te))
            for k in KEYS:
                oof[s][k][te] = ms[k].predict(Xte)
            if s == "All modalities":
                _, attn[te] = ms["attention"].predict(Xte, return_attention=True)
                Xte_full = Xte
                for k in KEYS:
                    fold_rows.append({"fold": f, "model": NAMES[k], **S.metrics(y[te], oof[s][k][te])})

        for d in features.degradation_keys():
            Xd = prep.transform(M.subset(M.make_raw(df, feats, img_key=f"img_{d}"), te))
            for k in IMG_USERS:
                oof_deg[d][k][te] = ms[k].predict(Xd)

        oof_tfidf[te] = M.TfidfText().fit(Xtr, y[tr]).predict(Xte_full)
        oof_unweighted[te] = M.LinearModel(["img", "txt", "tab"], balanced=False).fit(Xtr, y[tr]).predict(Xte_full)
        joblib.dump({"prep": prep, "models": ms, "test_idx": te}, C.MODELS_DIR / f"fold_{f}.joblib")

    # ------------------------------------------------------------------ 4. statistics
    print("Computing confidence intervals, DeLong test, calibration...")
    full = oof["All modalities"]
    res = {"roc": {}, "confusion": {}, "calibration": {}, "pooled": {}}
    for k in KEYS:
        res["pooled"][NAMES[k]] = S.bootstrap_ci(y, full[k], groups)
        res["roc"][NAMES[k]] = S.roc_points(y, full[k])
        res["confusion"][NAMES[k]] = S.confusion(y, full[k])
        res["calibration"][NAMES[k]] = S.calibration(y, full[k])

    fr = pd.DataFrame(fold_rows)
    per_fold = {NAMES[k]: {m: {"mean": fr[fr.model == NAMES[k]][m].mean(), "std": fr[fr.model == NAMES[k]][m].std()}
                           for m in S.METRICS} for k in KEYS}

    auc_of = {k: res["pooled"][NAMES[k]]["ROC-AUC"]["value"] for k in KEYS}
    best = max(FUSIONS, key=lambda k: auc_of[k])
    best_base = max(["image", "text", "tabular"], key=lambda k: auc_of[k])
    comparisons = []
    for ref in ["image", "text", "tabular"]:
        dl = S.delong_test(y, full[best], full[ref])
        pb = S.paired_bootstrap_auc(y, full[best], full[ref], groups)
        comparisons.append({"best_fusion": NAMES[best], "compared_with": NAMES[ref],
                            "auc_fusion": dl["auc_1"], "auc_baseline": dl["auc_2"],
                            "auc_difference": pb["diff"], "diff_ci_lo": pb["lo"], "diff_ci_hi": pb["hi"],
                            "delong_z": dl["z"], "delong_p": dl["p"], "patient_bootstrap_p": pb["p"]})

    gap = pd.DataFrame(gap_rows).groupby("model", sort=False)["train_auc"].mean()
    train_val = [{"model": NAMES[k], "train_auc": gap[NAMES[k]],
                  "val_auc": per_fold[NAMES[k]]["ROC-AUC"]["mean"]} for k in KEYS]

    # ------------------------------------------------------------------ 5. robustness
    print("Robustness tests...")
    missing_rows = []
    for s in SCENARIOS:
        for k in KEYS:
            m = S.metrics(y, oof[s][k])
            missing_rows.append({"scenario": s, "model": NAMES[k], "ROC-AUC": m["ROC-AUC"],
                                 "Balanced accuracy": m["Balanced accuracy"], "F1": m["F1"]})
    deg_rows = [{"model": NAMES[k], "kind": "clean", "level": 0.0, "ROC-AUC": auc_of[k]} for k in IMG_USERS]
    for d in features.degradation_keys():
        kind, level = d.split("_")
        for k in IMG_USERS:
            deg_rows.append({"model": NAMES[k], "kind": kind, "level": float(level),
                             "ROC-AUC": roc_auc_score(y, oof_deg[d][k])})

    # Fair subset: only images WITH notes. In this dataset every non-COVID case has notes but ~20% of
    # COVID cases do not, so "notes present?" alone would hint at the answer. Here it cannot.
    sub = df["has_note"].to_numpy()
    fair_rows = []
    for k in KEYS:
        ci = S.bootstrap_ci(y[sub], full[k][sub], groups[sub])
        fair_rows.append({"model": NAMES[k], "ROC-AUC": ci["ROC-AUC"]["value"], "lo": ci["ROC-AUC"]["lo"],
                          "hi": ci["ROC-AUC"]["hi"], "Balanced accuracy": ci["Balanced accuracy"]["value"],
                          "F1": ci["F1"]["value"]})
    fair_best = max(FUSIONS, key=lambda k: roc_auc_score(y[sub], full[k][sub]))
    fair = {"n_images": int(sub.sum()), "n_covid": int(y[sub].sum()), "n_other": int((1 - y[sub]).sum()),
            "rows": fair_rows, "best_fusion": NAMES[fair_best],
            "vs_image": {**S.delong_test(y[sub], full[fair_best][sub], full["image"][sub]),
                         **{"patient_bootstrap_" + kk: vv for kk, vv in
                            S.paired_bootstrap_auc(y[sub], full[fair_best][sub], full["image"][sub], groups[sub]).items()}}}
    np.savez_compressed(C.MODELS_DIR / "oof_predictions.npz", y=y, groups=groups, has_note=sub,
                        **{k: full[k] for k in KEYS})

    imbalance = []
    for name, p in [("Early fusion WITH class weights", full["early"]),
                    ("Early fusion WITHOUT class weights", oof_unweighted)]:
        m = S.metrics(y, p)
        imbalance.append({"setting": name, **{k: m[k] for k in ["Recall", "Specificity", "Balanced accuracy", "F1", "ROC-AUC"]}})

    print("Shuffled-label sanity check...")
    rng = np.random.default_rng(C.SEED)
    perm_aucs = []
    for r in range(C.N_PERMUTATIONS):
        yp = rng.permutation(y)
        pp = nan()
        for tr, te in StratifiedGroupKFold(C.N_FOLDS, shuffle=True, random_state=r).split(np.zeros(N), yp, groups):
            prep = M.FoldPrep().fit(M.subset(R, tr))
            mdl = M.LinearModel(["img", "txt", "tab"]).fit(prep.transform(M.subset(R, tr)), yp[tr])
            pp[te] = mdl.predict(prep.transform(M.subset(R, te)))
        perm_aucs.append(roc_auc_score(yp, pp))

    # ------------------------------------------------------------------ 6. explainability
    print("Explainability: Grad-CAM, SHAP, words, attention...")
    enc = features.ImageEncoder()
    cams = np.zeros((N, C.IMG_SIZE, C.IMG_SIZE), np.float32)
    for f, (tr, te) in enumerate(folds):
        fm = joblib.load(C.MODELS_DIR / f"fold_{f}.joblib")
        w, b = E.image_head(fm["prep"], fm["models"]["image"])
        for i in range(0, len(te), 16):
            cams[te[i:i + 16]], _ = E.gradcam(enc, feats["crops"][te[i:i + 16]], w, b)
    focus = E.lung_focus(cams[feats["crop_ok"]], feats["masks"][feats["crop_ok"]])
    focus["lung_crop_success_pct"] = round(100 * float(feats["crop_ok"].mean()), 1)

    lic = df["license"].fillna("").str.strip()
    ok_lic = lic.isin(C.PERMISSIVE_LICENSES).to_numpy()
    gallery = []
    pick_rng = np.random.default_rng(C.SEED)
    for cls in [1, 0]:
        cand = np.where(ok_lic & (y == cls) & feats["crop_ok"])[0]
        _, first = np.unique(groups[cand], return_index=True)     # one image per patient
        cand = cand[first]
        for i in pick_rng.choice(cand, size=min(4, len(cand)), replace=False):
            fn = f"gradcam_{i}.png"
            E.overlay(feats["crops"][i], cams[i]).save(fig_dir / fn)
            E.overlay(feats["crops"][i], np.zeros_like(cams[i])).save(fig_dir / f"crop_{i}.png")
            gallery.append({"heatmap": f"figures/{fn}", "xray": f"figures/crop_{i}.png",
                            "true": "COVID-19" if y[i] else "Other pneumonia",
                            "p_covid_image_model": full["image"][i], "license": lic[i], "source": df["doi"].iloc[i]
                            if isinstance(df["doi"].iloc[i], str) else df["url"].iloc[i]})

    Xall_prep = M.FoldPrep().fit(R)
    Xall = Xall_prep.transform(R)
    shap_rows = E.shap_tabular(M.TabularXGB().fit(Xall, y), Xall["tab_raw"], fig_dir / "shap_summary.png")
    words = E.top_words(M.TfidfText().fit(Xall, y))

    labels = {1: "COVID-19 pneumonia", 0: "Other pneumonia"}
    attention_res = {"by_class": {labels[c]: dict(zip(["img", "txt", "tab"], np.nanmean(attn[y == c], 0)))
                                  for c in [1, 0]},
                     "all_three_available": dict(zip(["img", "txt", "tab"], np.nanmean(
                         attn[(df.has_note.to_numpy()) & (df[C.TAB_NUMERIC].notna().any(axis=1).to_numpy())], 0)))}

    # ------------------------------------------------------------------ 7. demo samples (held-out)
    samples = []
    for cls in [1, 0]:
        cand = np.where(ok_lic & (y == cls) & df.has_note.to_numpy() & feats["crop_ok"])[0]
        _, first = np.unique(groups[cand], return_index=True)
        cand = cand[first]
        for i in pick_rng.choice(cand, size=min(6, len(cand)), replace=False):
            E.overlay(feats["crops"][i], np.zeros_like(cams[i])).save(C.RESULTS_DIR / "samples" / f"{i}.png")
            row = df.iloc[i]
            samples.append({"id": int(i), "fold": int(fold_of[i]), "true_label": labels[cls],
                            "subtype": row["subtype"], "note": row["note_masked"],
                            "clinical": {c: (None if pd.isna(row[c]) else float(row[c])) for c in C.TAB_COLS},
                            "image": f"samples/{i}.png", "license": lic[i],
                            "source": row["doi"] if isinstance(row["doi"], str) else row["url"]})

    # ------------------------------------------------------------------ 8. write everything
    b_auc, ref_auc = auc_of[best], auc_of["image"]
    cmp_img = comparisons[0]
    significant = cmp_img["delong_p"] < 0.05
    conclusion = (
        f"The best multimodal model was {NAMES[best]} (ROC-AUC {b_auc:.3f}, 95% CI "
        f"{res['pooled'][NAMES[best]]['ROC-AUC']['lo']:.3f}-{res['pooled'][NAMES[best]]['ROC-AUC']['hi']:.3f}). "
        f"The best single-modality model was {NAMES[best_base]} (ROC-AUC {auc_of[best_base]:.3f}). "
        f"Compared with the image-only model (ROC-AUC {ref_auc:.3f}), the difference was "
        f"{b_auc - ref_auc:+.3f} (DeLong p = {cmp_img['delong_p']:.3g}; patient-bootstrap p = "
        f"{cmp_img['patient_bootstrap_p']:.3g}), which is "
        f"{'statistically significant' if significant else 'NOT statistically significant at p < 0.05'}. "
        f"Against the strongest single source ({NAMES[best_base]}), the gain was "
        f"{b_auc - auc_of[best_base]:+.3f} (DeLong p = {next(c for c in comparisons if c['compared_with'] == NAMES[best_base])['delong_p']:.3g}), "
        f"so {'fusion is also significantly better than the best single source' if next(c for c in comparisons if c['compared_with'] == NAMES[best_base])['delong_p'] < 0.05 else 'fusion is not proven better than the best single source on this small dataset'}. "
        f"On the fair subset of images that all have notes (n = {fair['n_images']}), {fair['best_fusion']} reached "
        f"ROC-AUC {roc_auc_score(y[sub], full[fair_best][sub]):.3f} vs. {roc_auc_score(y[sub], full['image'][sub]):.3f} for image only "
        f"(DeLong p = {fair['vs_image']['p']:.3g}). "
        f"Shuffled-label models scored ROC-AUC {np.mean(perm_aucs):.2f} on average (chance = 0.50), "
        f"which indicates the pipeline does not leak the answer.")

    results = {
        "meta": {"title": "Explainable Multimodal AI for Early Identification of Pneumonia Type",
                 "task": "COVID-19 pneumonia (1) vs. other pneumonia (0) from chest X-ray + notes + clinical numbers",
                 "generated": datetime.now().isoformat(timespec="minutes"),
                 "runtime_minutes": round((time.time() - t0) / 60, 1),
                 "n_folds": C.N_FOLDS, "n_bootstrap": C.N_BOOT, "seed": C.SEED,
                 "dataset": "COVID-19 Image Data Collection (Cohen et al., 2020)",
                 "dataset_url": C.DATASET_URL, "image_encoder": f"torchxrayvision {C.IMAGE_WEIGHTS}",
                 "text_encoder": C.TEXT_MODEL},
        "dataset": data.describe_dataset(df, flow), "leakage_audit": audit,
        "models": M.MODEL_INFO, "per_fold": per_fold, **res,
        "comparisons": comparisons, "best_fusion": NAMES[best], "train_val_gap": train_val,
        "missing_modality": missing_rows, "degradation": deg_rows, "imbalance": imbalance, "fair_subset": fair,
        "permutation": {"real_auc": auc_of["early"], "shuffled_aucs": perm_aucs, "model": "Early fusion"},
        "supplementary_text_tfidf": S.bootstrap_ci(y, oof_tfidf, groups),
        "explain": {"gradcam": {**focus, "gallery": gallery}, "shap": shap_rows,
                    "shap_image": "figures/shap_summary.png", "words": words},
        "attention": attention_res, "conclusion": conclusion,
        "report_figures": [f"figures/{n}.png" for n in
                           ["roc", "confusion", "calibration", "missing_modalities", "degradation",
                            "train_val_gap", "attention"]],
    }
    results = jsonable(results)
    (C.RESULTS_DIR / "results.json").write_text(json.dumps(results, indent=1))
    (C.RESULTS_DIR / "samples.json").write_text(json.dumps(jsonable(samples), indent=1))

    # report tables (CSV)
    rows = []
    for k in KEYS:
        r = {"Model": NAMES[k], "Type": "Fusion" if k in FUSIONS else "Single modality"}
        for m in S.METRICS:
            pf, po = per_fold[NAMES[k]][m], res["pooled"][NAMES[k]][m]
            r[f"{m} (fold mean ± sd)"] = f"{pf['mean']:.3f} ± {pf['std']:.3f}"
            r[f"{m} (pooled, 95% CI)"] = f"{po['value']:.3f} [{po['lo']:.3f}, {po['hi']:.3f}]"
        rows.append(r)
    pd.DataFrame(rows).to_csv(tab_dir / "main_results.csv", index=False)
    pd.DataFrame(comparisons).to_csv(tab_dir / "significance_tests.csv", index=False)
    pd.DataFrame(missing_rows).to_csv(tab_dir / "missing_modality.csv", index=False)
    pd.DataFrame(deg_rows).to_csv(tab_dir / "image_degradation.csv", index=False)
    pd.DataFrame(train_val).to_csv(tab_dir / "train_vs_validation.csv", index=False)
    pd.DataFrame(imbalance).to_csv(tab_dir / "class_imbalance.csv", index=False)
    pd.DataFrame(fair_rows).to_csv(tab_dir / "fair_subset_with_notes.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(tab_dir / "per_fold_metrics.csv", index=False)
    pd.DataFrame(flow).to_csv(tab_dir / "data_cleaning_flow.csv", index=False)

    P.roc(results, fig_dir / "roc.png")
    P.confusions(results, fig_dir / "confusion.png")
    P.calibration(results, fig_dir / "calibration.png")
    P.missing_modalities(results, fig_dir / "missing_modalities.png")
    P.degradation(results, fig_dir / "degradation.png")
    P.train_val_gap(results, fig_dir / "train_val_gap.png")
    P.attention(results, fig_dir / "attention.png")

    print("\n" + pd.DataFrame([{"Model": NAMES[k],
                                 "ROC-AUC": f"{per_fold[NAMES[k]]['ROC-AUC']['mean']:.3f} ± {per_fold[NAMES[k]]['ROC-AUC']['std']:.3f}",
                                 "F1": f"{per_fold[NAMES[k]]['F1']['mean']:.3f}",
                                 "Bal.acc": f"{per_fold[NAMES[k]]['Balanced accuracy']['mean']:.3f}"}
                                for k in KEYS]).to_string(index=False))
    print("\n" + conclusion)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results in {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()
