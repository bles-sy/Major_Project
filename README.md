# Explainable Multimodal AI for Early Identification of Pneumonia Type

An AI system that combines a **chest X-ray**, the **doctor's notes** and **clinical numbers** (age, sex, temperature, oxygen saturation, blood counts) to tell **COVID-19 pneumonia** apart from **other pneumonia** (bacterial, other viral, fungal, …). It also checks whether combining these sources beats using any single one.

A React website explains the method, runs live predictions with heatmaps, and shows all results.

> Research prototype for an academic project. Not a medical device, not for clinical use.

## What the project does

| Step | What happens |
|---|---|
| 1. Data | Downloads the public [COVID-19 Image Data Collection](https://github.com/ieee8023/covid-chestxray-dataset) (Cohen et al., 2020). Keeps frontal X-rays of pneumonia with a known cause. |
| 2. Leakage control | Masks give-away words in the notes (COVID, SARS, PCR, germ names, drugs, places, dates). Never uses outcome columns (ICU, survival, PCR result…). Splits **by patient**. |
| 3. Preprocessing | Lung segmentation + crop (torchxrayvision PSPNet) to stop "hospital shortcut" learning. Clinical numbers get unit fixes, plausibility checks, median imputation and missing-value flags. |
| 4. Encoders (frozen) | X-ray → DenseNet-121 (torchxrayvision, pretrained on 200k+ X-rays). Notes → Bio_ClinicalBERT. Numbers → XGBoost. |
| 5. Models | 3 baselines (image / text / tabular) + 4 fusions: **early**, **intermediate**, **late**, **attention** (learned per-patient trust per modality, trained with modality dropout). |
| 6. Evaluation | Patient-grouped stratified 5-fold CV. Accuracy, precision, recall, specificity, F1, balanced accuracy, ROC-AUC, PR-AUC, Brier. Patient-level bootstrap 95% CIs, DeLong test, calibration, train-vs-validation gap. |
| 7. Explainability | Grad-CAM on X-rays (with a "% inside lungs" check), SHAP for clinical numbers, attention weights, top note words. |
| 8. Robustness | Missing modalities at test time, X-ray noise and blur, class-imbalance ablation, and a shuffled-label "no cheating" check. |

## Project layout

```
backend/
  config.py            all settings and fixed hyperparameters
  run_pipeline.py      runs everything end to end
  pipeline/            data.py · images.py · features.py · models.py · stats.py · explain.py · plots.py
  api/main.py          FastAPI server for live predictions
  cache/features.npz   saved embeddings (so reruns take minutes, not an hour)
  models/              trained fold models
frontend/              React + Vite + TypeScript website
  public/results/      results.json, figures/, tables/ (written by the pipeline)
```

## Setup (Windows, VS Code terminal)

Requires Python 3.10+, Node 18+ and Git. No GPU needed.

```powershell
# 1. Python environment
cd backend
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt

# 2. Run the AI pipeline (downloads data; first run about 1 hour on CPU, then minutes thanks to the cache)
.\.venv\Scripts\python run_pipeline.py

# 3. Start the AI server (keep this terminal open)
.\.venv\Scripts\uvicorn api.main:app --port 8000
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev        # open http://localhost:5173
```

The Results, Explainability and Robustness pages work even without the AI server. Only "Try a patient" needs it.

## Deploy online for free

**1. AI server → Hugging Face Spaces** (free CPU tier; it sleeps when unused and takes about a minute to wake up).
It runs in demo mode from `backend/demo/` (the 12 demo patients only), so the 1 GB dataset is not needed.

```powershell
cd backend
.\.venv\Scripts\python make_demo_bundle.py              # only after re-running the pipeline
.\.venv\Scripts\python -m pip install huggingface_hub
.\.venv\Scripts\hf auth login                            # token from huggingface.co/settings/tokens, "Write" access
.\.venv\Scripts\python deploy_space.py YOUR_HF_USERNAME/pneumofusion-api
```

The first build takes about 10 minutes. The script prints the API URL, e.g. `https://your-hf-username-pneumofusion-api.hf.space`.

**2. Website → Vercel.** At vercel.com/new, import this GitHub repo and set:
- Root Directory: `frontend` (Vercel detects Vite)
- Environment variable: `VITE_API_URL` = the API URL from step 1

Every `git push` redeploys the website automatically.

## Outputs for the report

- `frontend/public/results/tables/*.csv`: main results, significance tests, per-fold metrics, missing-modality, degradation, imbalance, data-cleaning flow
- `frontend/public/results/figures/*.png`: ROC, confusion matrices, calibration, missing modalities, degradation, train-vs-validation, attention, SHAP, Grad-CAM examples

## Dataset and licences

The dataset is **not** stored in this repository. `run_pipeline.py` downloads it. Example images shown on the website are limited to CC BY / CC BY-NC-SA licensed images, with their source shown.

Cohen J.P., Morrison P., Dao L., Roth K., Duong T.Q., Ghassemi M. *COVID-19 Image Data Collection: Prospective Predictions Are the Future.* arXiv:2006.11988 (2020).

## Future work

MIMIC-IV + MIMIC-CXR + MIMIC-IV-ED (credentialed access): pneumonia vs. no pneumonia with ED vitals, labs and chief complaints. Only `pipeline/data.py` needs a new loader.
