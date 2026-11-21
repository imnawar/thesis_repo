"""
run_experiments.py  --  final experiments for the AraFakeNews paper
=====================================================================

Put this file in the same folder as branch1_v2.py and merged_news.csv, then run:

    python run_experiments.py

What it does (all with FAKE = positive class, the usual convention):
  1. Computes M-CLIP text + CLIP image embeddings ONCE and saves them to
     results/embeddings.npz (later runs reuse the file and take seconds).
  2. For 5 seeds: a leakage-free split grouped by image content hash
     (70/10/20), then trains three heads with IDENTICAL settings:
       full (image + text + |image - text|), image-only, text-only
     plus a variant whose text input is headline + caption.
  3. Zero-shot cosine-similarity baseline (threshold chosen on validation).
  4. Cross-generator test: train on GPT-4.1 fakes -> test on Gemini fakes,
     and the reverse.
  5. Unseen generator: text-only model tested on the Claude texts (never
     seen in training).
  6. Mismatched pairs: real text + generated image, generated text + real image.
  7. Surface-feature baseline (lengths + agency credit), logistic regression.
  8. Detection rate per image style tier.
Outputs (folder results/):
  results_long.csv        every number, per seed
  summary.csv             mean and std over seeds
  latex_tables.tex        ready to paste into the paper
  zero_shot_similarity.csv  per-item cosine similarity (for a histogram)
  run_log.txt             everything printed to the screen

Send me summary.csv, latex_tables.tex, zero_shot_similarity.csv and run_log.txt.

Test mode without models/images:  python run_experiments.py --mock
"""

import os
import re
import sys
import json
import random
import hashlib
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score,
                             precision_score, recall_score, f1_score)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE, VAL_SIZE = 0.2, 0.1
HIDDEN, DROPOUT = 256, 0.2
LR, EPOCHS, BATCH = 1e-3, 15, 64
EMB_BATCH = 32

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "merged_news.csv")
CLAUDE_CSV = os.path.join(HERE, "fake_news_1500_claude.csv")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
EMB_FILE = os.path.join(OUT, "embeddings.npz")


class Tee:
    """Print to screen and to results/run_log.txt."""
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout
    def write(self, s):
        self.out.write(s); self.f.write(s); self.f.flush()
    def flush(self):
        self.out.flush(); self.f.flush()


ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
def normalize_arabic(text):
    if not isinstance(text, str):
        return ""
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    return re.sub(r"\s+", " ", text).strip()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def load_dataset(mock=False):
    df = pd.read_csv(CSV_PATH)
    # merged_news.csv: label 1 = fake, 0 = real (source column confirms it)
    assert set(df.loc[df.source == "fake", "label"]) == {1}, "unexpected label convention"
    df["y"] = df["label"].astype(int)                      # 1 = FAKE (positive)
    df["title_n"] = df["title"].apply(normalize_arabic)
    df["title_caption_n"] = (df["title"].fillna("") + " . " + df["caption"].fillna("")).apply(normalize_arabic)
    df = df.dropna(subset=["image_path"])
    df = df[df["image_path"].astype(str).str.strip() != ""]
    df["image_path"] = df["image_path"].astype(str).apply(
        lambda p: p if os.path.isabs(p) else os.path.join(HERE, p))
    df = df[df["title_n"] != ""].reset_index(drop=True)

    def file_hash(p):
        if mock:
            return hashlib.md5(p.encode()).hexdigest()
        try:
            with open(p, "rb") as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return None
    df["img_hash"] = df["image_path"].apply(file_hash)
    n0 = len(df)
    df = df.dropna(subset=["img_hash"]).reset_index(drop=True)
    if len(df) < n0:
        print(f"Dropped {n0 - len(df)} rows whose image file could not be read.")

    # surface features (computed on the raw text)
    df["f_title_words"] = df["title"].astype(str).str.split().str.len()
    df["f_caption_words"] = df["caption"].astype(str).str.split().str.len()
    df["f_agency_credit"] = df["caption"].astype(str).str.strip().str.endswith(")").astype(int)
    df["generator"] = np.where(df.y == 1, df["model_source"].fillna("unknown"), "real")
    df["style_tier"] = df["quality_tier"].fillna("real")
    print(f"Loaded {len(df)} pairs: {int((df.y==0).sum())} real, {int((df.y==1).sum())} fake")
    print("Fake generators:", df[df.y == 1].generator.value_counts().to_dict())
    return df


def load_claude_titles():
    if not os.path.exists(CLAUDE_CSV):
        print("fake_news_1500_claude.csv not found -> skipping the unseen-generator test.")
        return []
    c = pd.read_csv(CLAUDE_CSV)
    t = [normalize_arabic(x) for x in c["title"].tolist()]
    return [x for x in t if x]


# ---------------------------------------------------------------------------
# 2. Embeddings (computed once, then cached on disk)
# ---------------------------------------------------------------------------
def compute_embeddings(df, claude_titles, mock=False):
    key = {"n": len(df), "paths_md5": hashlib.md5("".join(df.image_path).encode()).hexdigest(),
           "n_claude": len(claude_titles), "mock": mock}
    if os.path.exists(EMB_FILE):
        z = np.load(EMB_FILE, allow_pickle=True)
        if json.loads(str(z["key"])) == key:
            print("Loaded cached embeddings from", EMB_FILE)
            return z["img"], z["txt"], z["txt_tc"], z["claude"]
        print("Cached embeddings do not match the data -> recomputing.")

    if mock:
        rng = np.random.default_rng(0)
        d = 512
        def unit(x): return x / np.linalg.norm(x, axis=1, keepdims=True)
        img = unit(rng.normal(size=(len(df), d)) + 0.6 * df.y.values[:, None])
        txt = unit(rng.normal(size=(len(df), d)) + 0.3 * df.y.values[:, None])
        txt_tc = unit(txt + 0.1 * rng.normal(size=txt.shape))
        claude = unit(rng.normal(size=(len(claude_titles), d)) + 0.3)
    else:
        from PIL import Image
        from tqdm import tqdm
        import branch1_v2 as b1   # reuse YOUR model loading + encoders exactly
        text_model, tok, image_model, preprocess = b1.load_models()
        text_model.eval(); image_model.eval()

        def enc_text(texts):
            out = []
            with torch.no_grad():
                for i in tqdm(range(0, len(texts), EMB_BATCH), desc="Text embeddings"):
                    e = b1.encode_text(text_model, tok, texts[i:i + EMB_BATCH])
                    out.append(F.normalize(e, dim=-1).cpu().numpy())
            return np.concatenate(out) if out else np.zeros((0, 512))

        img_out = []
        with torch.no_grad():
            for i in tqdm(range(0, len(df), EMB_BATCH), desc="Image embeddings"):
                ims = torch.stack([preprocess(Image.open(p).convert("RGB"))
                                   for p in df.image_path.iloc[i:i + EMB_BATCH]]).to(b1.DEVICE)
                img_out.append(F.normalize(b1.encode_image(image_model, ims), dim=-1).cpu().numpy())
        img = np.concatenate(img_out)
        txt = enc_text(df.title_n.tolist())
        txt_tc = enc_text(df.title_caption_n.tolist())
        claude = enc_text(claude_titles)

    np.savez(EMB_FILE, img=img, txt=txt, txt_tc=txt_tc, claude=claude, key=json.dumps(key))
    print("Saved embeddings to", EMB_FILE)
    return img, txt, txt_tc, claude


# ---------------------------------------------------------------------------
# 3. Splits and models
# ---------------------------------------------------------------------------
def grouped_split(df, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
    tv, te = next(gss.split(df, groups=df.img_hash))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=seed)
    tr_rel, va_rel = next(gss2.split(df.iloc[tv], groups=df.img_hash.iloc[tv]))
    tr, va = tv[tr_rel], tv[va_rel]
    assert not (set(df.img_hash.iloc[tr]) & set(df.img_hash.iloc[te])), "image leakage!"
    return tr, va, te


def features(kind, img, txt):
    if kind == "full":
        return np.concatenate([img, txt, np.abs(img - txt)], axis=1)
    if kind == "image":
        return img
    if kind == "text":
        return txt
    raise ValueError(kind)


class Head(nn.Module):
    """Same MLP for every input type: Linear -> ReLU -> Dropout -> Linear."""
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, HIDDEN), nn.ReLU(),
                                 nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_head(Xtr, ytr, Xva, yva, seed):
    set_seed(seed)
    Xtr_t, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    model = Head(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    lossf = nn.BCEWithLogitsLoss()
    best_auc, best_state = -1.0, None
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(Xva_t)).numpy()
        auc = roc_auc_score(yva, pva) if len(set(yva)) > 1 else 0.0
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict(model, X):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    out = {"accuracy": accuracy_score(y, yhat),
           "precision": precision_score(y, yhat, zero_division=0),
           "recall": recall_score(y, yhat, zero_division=0),
           "f1": f1_score(y, yhat, zero_division=0)}
    out["auc"] = roc_auc_score(y, p) if len(set(y)) > 1 else np.nan
    return out


def youden_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return thr[np.argmax(tpr - fpr)]


# ---------------------------------------------------------------------------
# 4. Experiments
# ---------------------------------------------------------------------------
def main(mock=False):
    sys.stdout = Tee(os.path.join(OUT, "run_log.txt"))
    print("Run started", datetime.now().isoformat(timespec="seconds"), "| mock =", mock)
    print(f"Settings: seeds={SEEDS}, split 70/10/20 grouped by image hash, "
          f"MLP hidden={HIDDEN}, dropout={DROPOUT}, AdamW lr={LR}, epochs={EPOCHS}, batch={BATCH}")
    print("Positive class = FAKE (label 1)\n")

    df = load_dataset(mock)
    claude_titles = load_claude_titles()
    IMG, TXT, TXT_TC, CLAUDE = compute_embeddings(df, claude_titles, mock)
    y = df.y.values
    gen = df.generator.values
    rows = []

    def add(seed, exp, model, m):
        for k, v in m.items():
            rows.append({"seed": seed, "experiment": exp, "model": model, "metric": k, "value": float(v)})

    # zero-shot similarity for every item (saved once, for the histogram)
    sim_all = (IMG * TXT).sum(1)
    pd.DataFrame({"label_fake": y, "generator": gen, "style_tier": df.style_tier,
                  "cosine_similarity": sim_all}).to_csv(os.path.join(OUT, "zero_shot_similarity.csv"), index=False)

    for seed in SEEDS:
        print(f"\n========== seed {seed} ==========")
        tr, va, te = grouped_split(df, seed)
        print(f"train {len(tr)} | val {len(va)} | test {len(te)} | test fake rate {y[te].mean():.3f}")

        # --- zero-shot: similarity as the FAKE score (fakes are MORE aligned)
        thr = youden_threshold(y[va], sim_all[va])
        add(seed, "main", "zero-shot (sim = fake score)", metrics(y[te], sim_all[te], thr))
        add(seed, "main", "zero-shot (sim = real score)", {"auc": roc_auc_score(y[te], -sim_all[te])})

        # --- main models
        models = {}
        for kind, name in [("text", "text-only"), ("image", "image-only"), ("full", "image+text")]:
            m = train_head(features(kind, IMG[tr], TXT[tr]), y[tr],
                           features(kind, IMG[va], TXT[va]), y[va], seed)
            models[kind] = m
            add(seed, "main", name, metrics(y[te], predict(m, features(kind, IMG[te], TXT[te]))))
        # headline + caption variant
        for kind, name in [("text", "text-only (headline+caption)"), ("full", "image+text (headline+caption)")]:
            m = train_head(features(kind, IMG[tr], TXT_TC[tr]), y[tr],
                           features(kind, IMG[va], TXT_TC[va]), y[va], seed)
            add(seed, "main", name, metrics(y[te], predict(m, features(kind, IMG[te], TXT_TC[te]))))

        # --- surface-feature baseline
        F_COLS = ["f_title_words", "f_caption_words", "f_agency_credit"]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        lr.fit(df.loc[tr, F_COLS], y[tr])
        add(seed, "main", "surface features (LogReg)", metrics(y[te], lr.predict_proba(df.loc[te, F_COLS])[:, 1]))
        lr2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        lr2.fit(df.loc[tr, ["f_title_words"]], y[tr])
        add(seed, "main", "headline length only (LogReg)", metrics(y[te], lr2.predict_proba(df.loc[te, ["f_title_words"]])[:, 1]))

        # --- cross-generator
        for g_train, g_test in [("gpt-4.1", "gemini"), ("gemini", "gpt-4.1")]:
            tr_g = tr[(gen[tr] == "real") | (gen[tr] == g_train)]
            va_g = va[(gen[va] == "real") | (gen[va] == g_train)]
            for g_eval in [g_train, g_test]:
                te_g = te[(gen[te] == "real") | (gen[te] == g_eval)]
                tag = f"{g_train} -> {g_eval}"
                for kind, name in [("text", "text-only"), ("image", "image-only"), ("full", "image+text")]:
                    m = train_head(features(kind, IMG[tr_g], TXT[tr_g]), y[tr_g],
                                   features(kind, IMG[va_g], TXT[va_g]), y[va_g], seed) if g_eval == g_train else \
                        cg_models[(g_train, kind)]
                    if g_eval == g_train:
                        cg_models[(g_train, kind)] = m
                    add(seed, f"cross-gen {tag}", name,
                        metrics(y[te_g], predict(m, features(kind, IMG[te_g], TXT[te_g]))))

        # --- unseen generator (Claude texts, text-only model)
        if len(CLAUDE):
            real_te = te[y[te] == 0]
            Xc = np.concatenate([TXT[real_te], CLAUDE])
            yc = np.concatenate([np.zeros(len(real_te)), np.ones(len(CLAUDE))])
            add(seed, "unseen generator (Claude, text only)", "text-only",
                metrics(yc, predict(models["text"], Xc)))
            seen_fake = te[y[te] == 1]
            add(seed, "unseen generator (Claude, text only)", "text-only: recall on seen generators (test)",
                {"recall": (predict(models["text"], TXT[seen_fake]) >= 0.5).mean()})

        # --- mismatched pairs (full model, test set only)
        rng = np.random.default_rng(seed)
        real_te, fake_te = te[y[te] == 0], te[y[te] == 1]
        full = models["full"]
        def frac_fake(img, txt):
            return float((predict(full, features("full", img, txt)) >= 0.5).mean())
        k = min(len(real_te), len(fake_te))
        r_idx, f_idx = rng.choice(real_te, k, replace=False), rng.choice(fake_te, k, replace=False)
        add(seed, "mismatched pairs", "real text + real image", {"pred_fake_rate": frac_fake(IMG[r_idx], TXT[r_idx])})
        add(seed, "mismatched pairs", "fake text + fake image", {"pred_fake_rate": frac_fake(IMG[f_idx], TXT[f_idx])})
        add(seed, "mismatched pairs", "real text + fake image", {"pred_fake_rate": frac_fake(IMG[f_idx], TXT[r_idx])})
        add(seed, "mismatched pairs", "fake text + real image", {"pred_fake_rate": frac_fake(IMG[r_idx], TXT[f_idx])})

        # --- detection rate per style tier (fakes in test set)
        for kind, name in [("image", "image-only"), ("full", "image+text")]:
            p = predict(models[kind], features(kind, IMG[te], TXT[te]))
            for tier in ["standard", "high", "low"]:
                sel = (y[te] == 1) & (df.style_tier.values[te] == tier)
                if sel.sum():
                    add(seed, f"style tier: {tier}", name, {"recall": float((p[sel] >= 0.5).mean()), "n": int(sel.sum())})

    # -----------------------------------------------------------------------
    # Summaries
    # -----------------------------------------------------------------------
    long = pd.DataFrame(rows)
    long.to_csv(os.path.join(OUT, "results_long.csv"), index=False)
    summ = long.groupby(["experiment", "model", "metric"], sort=False)["value"].agg(["mean", "std", "count"]).reset_index()
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)

    print("\n\n================ SUMMARY (mean ± std over seeds) ================")
    for exp, g in summ.groupby("experiment", sort=False):
        print(f"\n## {exp}")
        piv = g.assign(v=g.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)) \
               .pivot(index="model", columns="metric", values="v")
        print(piv.reindex(g.model.unique()).to_string())

    write_latex(summ)
    print("\nDone. Files in", OUT)


def fmt(summ, exp, model, metric, digits=3):
    r = summ[(summ.experiment == exp) & (summ.model == model) & (summ.metric == metric)]
    if r.empty or np.isnan(r["mean"].iloc[0]):
        return "--"
    m, s = r["mean"].iloc[0], r["std"].iloc[0]
    return f"{m:.{digits}f}\\,$\\pm$\\,{s:.{digits}f}"


def write_latex(summ):
    L = []
    L.append("% ===== Table: main results (positive class = fake), mean ± std over 5 seeds =====")
    L.append("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nModel & Acc. & Prec. & Rec. & F1 & AUC \\\\\n\\midrule")
    for model in ["zero-shot (sim = fake score)", "surface features (LogReg)", "text-only", "text-only (headline+caption)",
                  "image-only", "image+text", "image+text (headline+caption)"]:
        L.append(model + " & " + " & ".join(fmt(summ, "main", model, k) for k in
                 ["accuracy", "precision", "recall", "f1", "auc"]) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    L.append(f"% zero-shot with similarity as REAL score: AUC = {fmt(summ, 'main', 'zero-shot (sim = real score)', 'auc')}")
    L.append(f"% headline length only: AUC = {fmt(summ, 'main', 'headline length only (LogReg)', 'auc')}\n")

    L.append("% ===== Table: cross-generator (AUC / F1) =====")
    L.append("\\begin{tabular}{@{}llccc@{}}\n\\toprule\nTrain fakes & Test fakes & Text & Image & Full \\\\\n\\midrule")
    for a, b in [("gpt-4.1", "gpt-4.1"), ("gpt-4.1", "gemini"), ("gemini", "gemini"), ("gemini", "gpt-4.1")]:
        exp = f"cross-gen {a} -> {b}"
        L.append(f"{a} & {b} & " + " & ".join(fmt(summ, exp, m, "auc") for m in ["text-only", "image-only", "image+text"]) + " \\\\")
    L.append("\\midrule")
    for a, b in [("gpt-4.1", "gpt-4.1"), ("gpt-4.1", "gemini"), ("gemini", "gemini"), ("gemini", "gpt-4.1")]:
        exp = f"cross-gen {a} -> {b}"
        L.append(f"{a} & {b} (F1) & " + " & ".join(fmt(summ, exp, m, "f1") for m in ["text-only", "image-only", "image+text"]) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n")

    e = "unseen generator (Claude, text only)"
    L.append(f"% Unseen generator (Claude texts vs. real test texts), text-only: AUC = {fmt(summ, e, 'text-only', 'auc')}, "
             f"recall (fake detection rate) = {fmt(summ, e, 'text-only', 'recall')}; "
             f"recall on seen generators = {fmt(summ, e, 'text-only: recall on seen generators (test)', 'recall')}\n")

    L.append("% ===== Table: mismatched pairs (share predicted fake by the full model) =====")
    L.append("\\begin{tabular}{@{}lc@{}}\n\\toprule\nTest pair & Predicted fake \\\\\n\\midrule")
    for m in ["real text + real image", "fake text + fake image", "real text + fake image", "fake text + real image"]:
        L.append(f"{m} & {fmt(summ, 'mismatched pairs', m, 'pred_fake_rate')} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n")

    L.append("% ===== Detection rate (recall on fakes) per style tier =====")
    for tier in ["standard", "high", "low"]:
        exp = f"style tier: {tier}"
        L.append(f"% {tier}: image-only {fmt(summ, exp, 'image-only', 'recall')}, "
                 f"image+text {fmt(summ, exp, 'image+text', 'recall')}, n = {fmt(summ, exp, 'image-only', 'n', 0)}")
    with open(os.path.join(OUT, "latex_tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


cg_models = {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="test the pipeline with random embeddings")
    main(ap.parse_args().mock)
