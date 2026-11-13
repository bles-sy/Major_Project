"""Step 5-6: the 3 single-modality baselines and the 4 fusion models.

Every model has the same interface: fit(X, y) then predict(X) -> probability of COVID-19.
X is a dict produced by FoldPrep.transform (all scaling is learned on the training fold only).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config as C

MODALITIES = ["img", "txt", "tab"]


# ---------------------------------------------------------------- data preparation per fold
def make_raw(df, feats, img_key="img") -> dict:
    """Raw (unscaled) inputs for all rows. Availability masks say which modality exists."""
    n = len(df)
    return {
        "img": feats[img_key], "txt": feats["txt"],
        "tab": df[C.TAB_COLS].to_numpy(dtype=np.float64),
        "text": df["note_masked"].fillna("").tolist(),
        "m_img": np.ones(n, dtype=np.float32),
        "m_txt": df["has_note"].to_numpy(dtype=np.float32),
    }


def drop_modalities(R: dict, drop) -> dict:
    """Simulate missing modalities at test time."""
    R = dict(R)
    n = len(R["text"])
    if "img" in drop:
        R["img"], R["m_img"] = np.zeros_like(R["img"]), np.zeros(n, np.float32)
    if "txt" in drop:
        R["txt"], R["m_txt"], R["text"] = np.zeros_like(R["txt"]), np.zeros(n, np.float32), [""] * n
    if "tab" in drop:
        R["tab"] = np.full_like(R["tab"], np.nan)
    return R


def subset(R: dict, idx) -> dict:
    return {k: ([v[i] for i in idx] if isinstance(v, list) else v[idx]) for k, v in R.items()}


class FoldPrep:
    """Scalers / imputer fitted on the TRAINING fold only (prevents test-set leakage)."""

    def fit(self, R: dict):
        mi, mt = R["m_img"] > 0, R["m_txt"] > 0
        self.sc_img = StandardScaler().fit(R["img"][mi])
        self.sc_txt = StandardScaler().fit(R["txt"][mt] if mt.sum() > 1 else R["txt"])
        self.imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(R["tab"])
        self.sc_tab = StandardScaler().fit(self.imp.transform(R["tab"]))
        return self

    def transform(self, R: dict) -> dict:
        img = self.sc_img.transform(R["img"]) * R["m_img"][:, None]
        txt = self.sc_txt.transform(R["txt"]) * R["m_txt"][:, None]
        miss = np.isnan(R["tab"]).astype(np.float32)
        tab = np.hstack([self.sc_tab.transform(self.imp.transform(R["tab"])), miss])
        m_tab = (miss[:, :len(C.TAB_COLS)] == 0).any(1).astype(np.float32)
        m = np.stack([R["m_img"], R["m_txt"], m_tab], 1).astype(np.float32)
        return {"img": img.astype(np.float32), "txt": txt.astype(np.float32),
                "tab": tab.astype(np.float32), "tab_raw": R["tab"], "text": R["text"], "m": m}


def class_weights(y):
    n, pos = len(y), max(int(y.sum()), 1)
    neg = max(n - pos, 1)
    return np.where(y == 1, n / (2 * pos), n / (2 * neg)).astype(np.float32)


# ---------------------------------------------------------------- baselines + early fusion
class LinearModel:
    """Logistic regression on the concatenation of the chosen blocks.
    keys=["img"] -> image-only baseline; ["img","txt","tab","m"] -> EARLY fusion."""

    def __init__(self, keys, balanced=True, C_=C.LR_C):
        self.keys, self.balanced, self.C_ = keys, balanced, C_

    def _x(self, X):
        return np.hstack([X[k] for k in self.keys])

    def fit(self, X, y):
        self.clf = LogisticRegression(C=self.C_, max_iter=5000,
                                      class_weight="balanced" if self.balanced else None)
        self.clf.fit(self._x(X), y)
        return self

    def predict(self, X):
        return self.clf.predict_proba(self._x(X))[:, 1]


class TabularXGB:
    """Gradient-boosted trees on clinical numbers; handles missing values natively."""

    def fit(self, X, y):
        pos, neg = max(y.sum(), 1), max((1 - y).sum(), 1)
        self.clf = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                                 scale_pos_weight=neg / pos, eval_metric="logloss",
                                 random_state=C.SEED, n_jobs=-1)
        self.clf.fit(X["tab_raw"], y)
        return self

    def predict(self, X):
        return self.clf.predict_proba(X["tab_raw"])[:, 1]


class TfidfText:
    """Supplementary text baseline (bag of words). Also gives the most important words."""

    def fit(self, X, y):
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True,
                            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b"),
            LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
        self.pipe.fit(X["text"], y)
        return self

    def predict(self, X):
        return self.pipe.predict_proba(X["text"])[:, 1]


class LateFusion:
    """LATE fusion: average the probabilities of the single-modality models that are available."""

    def __init__(self, img_model, txt_model, tab_model):
        self.parts = [img_model, txt_model, tab_model]

    def fit(self, X, y):
        return self   # uses the already-trained baselines

    def predict(self, X):
        P = np.stack([m.predict(X) for m in self.parts], 1)
        M = X["m"]
        return np.where(M.sum(1) > 0, (P * M).sum(1) / np.maximum(M.sum(1), 1), 0.5)


# ---------------------------------------------------------------- neural fusion
class FusionNet(nn.Module):
    """Each modality gets its own small encoder (64 numbers).
    attention=False -> INTERMEDIATE fusion: concatenate the 3 encodings, then an MLP.
    attention=True  -> ATTENTION fusion: learn a weight per modality per patient, weighted sum."""

    def __init__(self, dims, attention: bool, hid=C.HIDDEN, p=C.DROPOUT):
        super().__init__()
        self.attention = attention
        self.enc = nn.ModuleList([nn.Sequential(nn.Dropout(0.1), nn.Linear(d, hid), nn.ReLU(), nn.Dropout(p))
                                  for d in dims])
        if attention:
            self.score = nn.Sequential(nn.Linear(hid, 32), nn.Tanh(), nn.Linear(32, 1))
            self.head = nn.Sequential(nn.Linear(hid, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))
        else:
            self.head = nn.Sequential(nn.Linear(hid * len(dims), hid), nn.ReLU(), nn.Dropout(p),
                                      nn.Linear(hid, 1))

    def forward(self, xs, m):
        hs = [e(x) * m[:, k:k + 1] for k, (e, x) in enumerate(zip(self.enc, xs))]
        if self.attention:
            H = torch.stack(hs, 1)                                   # (B, 3, hid)
            s = self.score(H).squeeze(-1).masked_fill(m == 0, -1e4)  # ignore missing modalities
            a = torch.softmax(s, 1)
            return self.head((a.unsqueeze(-1) * H).sum(1)).squeeze(-1), a
        return self.head(torch.cat(hs, 1)).squeeze(-1), None


class NeuralFusion:
    def __init__(self, attention: bool, modality_dropout: float = 0.0, seed: int = C.SEED):
        self.attention, self.mod_drop, self.seed = attention, modality_dropout, seed

    @staticmethod
    def _t(X):
        return [torch.from_numpy(X[k]) for k in MODALITIES], torch.from_numpy(X["m"])

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        xs, M = self._t(X)
        yt, sw = torch.from_numpy(y.astype(np.float32)), torch.from_numpy(class_weights(y))
        self.net = FusionNet([x.shape[1] for x in xs], self.attention)
        opt = torch.optim.AdamW(self.net.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
        n = len(y)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(C.EPOCHS):
            self.net.train()
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, C.BATCH):
                b = perm[i:i + C.BATCH]
                m = M[b].clone()
                if self.mod_drop > 0:      # modality dropout: learn to cope with missing inputs
                    m = m * (torch.rand(m.shape, generator=g) >= self.mod_drop).float()
                    empty = m.sum(1) == 0
                    m[empty] = M[b][empty]
                logit, _ = self.net([x[b] for x in xs], m)
                loss = (F.binary_cross_entropy_with_logits(logit, yt[b], reduction="none") * sw[b]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict(self, X, return_attention=False):
        self.net.eval()
        xs, M = self._t(X)
        logit, a = self.net(xs, M)
        p = torch.sigmoid(logit).numpy()
        return (p, None if a is None else a.numpy()) if return_attention else p


# ---------------------------------------------------------------- registry
MODEL_INFO = [
    {"key": "image", "name": "Image only", "family": "baseline",
     "how": "Chest X-ray (lung crop) -> DenseNet-121 features -> logistic regression"},
    {"key": "text", "name": "Text only", "family": "baseline",
     "how": "Masked doctor's notes -> Bio_ClinicalBERT features -> logistic regression"},
    {"key": "tabular", "name": "Tabular only", "family": "baseline",
     "how": "Age, sex, temperature, oxygen, blood counts (+ missing flags) -> XGBoost"},
    {"key": "early", "name": "Early fusion", "family": "fusion",
     "how": "Join all features into one long list -> one logistic regression"},
    {"key": "intermediate", "name": "Intermediate fusion", "family": "fusion",
     "how": "Each modality -> its own small neural encoder -> join encodings -> MLP"},
    {"key": "late", "name": "Late fusion", "family": "fusion",
     "how": "Average the probabilities of the three single-modality models"},
    {"key": "attention", "name": "Attention fusion", "family": "fusion",
     "how": "Neural encoders + learned per-patient trust weight for each modality (trained with modality dropout)"},
]


def train_all(X, y, seed=C.SEED) -> dict:
    """Fits every model on one training fold."""
    m = {
        "image": LinearModel(["img"]).fit(X, y),
        "text": LinearModel(["txt"]).fit(X, y),
        "tabular": TabularXGB().fit(X, y),
        "early": LinearModel(["img", "txt", "tab"]).fit(X, y),
        "intermediate": NeuralFusion(attention=False, seed=seed).fit(X, y),
        "attention": NeuralFusion(attention=True, modality_dropout=C.MODALITY_DROPOUT, seed=seed).fit(X, y),
    }
    m["late"] = LateFusion(m["image"], m["text"], m["tabular"])
    return m
