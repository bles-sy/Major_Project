"""Central settings for the whole project. Change things here, not inside the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent                     # .../backend
DATA_DIR = ROOT / "data" / "covid-chestxray-dataset"       # downloaded dataset (not in git)
DATASET_URL = "https://github.com/ieee8023/covid-chestxray-dataset"
CACHE_DIR = ROOT / "cache"                                 # saved features (the "cache")
MODELS_DIR = ROOT / "models"                               # trained fold models (used by the API)
RESULTS_DIR = ROOT.parent / "frontend" / "public" / "results"  # JSON + figures the website reads

SEED = 42
N_FOLDS = 5          # patient-grouped stratified cross-validation
N_BOOT = 1000        # bootstrap resamples for 95% confidence intervals
N_PERMUTATIONS = 5   # shuffled-label sanity check runs

SEG_SIZE = 512       # lung segmentation input size
IMG_SIZE = 224       # classifier input size

IMAGE_WEIGHTS = "densenet121-res224-all"           # torchxrayvision pretrained chest X-ray model
TEXT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"     # pretrained clinical language model
TEXT_MAX_TOKENS = 256

# Tabular (clinical) features. Outcome columns are NEVER used as inputs.
TAB_NUMERIC = ["age", "temperature", "pO2_saturation",
               "leukocyte_count", "neutrophil_count", "lymphocyte_count"]
TAB_COLS = TAB_NUMERIC + ["sex_male"]
FORBIDDEN_INPUTS = ["RT_PCR_positive", "survival", "intubated", "intubation_present",
                    "went_icu", "in_icu", "needed_supplemental_O2", "extubated",
                    "finding", "location", "date", "doi", "url", "offset", "folder"]

# Fixed hyperparameters (chosen before seeing test results, never tuned on test folds)
LR_C = 0.05            # L2 strength for logistic regression heads
HIDDEN = 64            # fusion network hidden size
EPOCHS = 80
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-2
DROPOUT = 0.3
MODALITY_DROPOUT = 0.25  # attention fusion: randomly hide modalities while training

# Robustness: image degradations applied to the lung crop (pixel scale 0..1)
NOISE_LEVELS = [0.05, 0.10, 0.20]
BLUR_LEVELS = [1.0, 2.0, 4.0]

# Licenses we are comfortable showing as example images in the public website/repo
# (heatmap overlays are derivatives, so "no-derivatives" (ND) and unlicensed images are excluded;
#  NC licenses are fine for a non-commercial academic project, with attribution shown)
PERMISSIVE_LICENSES = {"CC BY", "CC BY 3.0", "CC BY 4.0", "CC BY-NC-SA", "CC BY-NC-SA 4.0"}
