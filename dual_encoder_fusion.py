"""
AraFakeNews — Part 2: Dual-Encoder Fusion detector (Real vs. Fake)
==================================================================

Text encoder  : Arabic transformer (MARBERTv2 or AraBERT v02) -> [CLS] embedding
Image encoder : ResNet-50 (ImageNet) or ViT-B/16 (ImageNet-21k) -> pooled embedding
Fusion        : "concat" -> concat([CLS], image pooled) -> MLP -> 1 logit   (intermediate / feature-level fusion)
                "late"   -> separate text & image heads, p = a*p_text + (1-a)*p_image, a tuned on validation
Ablations     : --modality text  (text encoder + MLP only)
                --modality image (image encoder + MLP only)

Label convention: 0 = real, 1 = fake (same as merged_news.csv). Positive class = FAKE.

----------------------------------------------------------------------------
IMPORTANT — shortcut removal (why the preprocessing below exists)
----------------------------------------------------------------------------
Checks on merged_news.csv / merged_real_fake_news_cleaned.csv showed three
features that separate the classes without any "fake news" understanding:

 1. Text length. In merged_real_fake_news_cleaned.csv the `text` of REAL rows
    is title + caption + the full article body (~3,200 chars), while FAKE rows
    are title + caption only (~190 chars). Any model will hit ~100% from length.
    -> This script builds text = title [SEP] caption for BOTH classes and never
       uses article_text.
 2. Image file format. Every real image is a .jpg (Aljazeera photo, JPEG
    compression), every fake image is a .png (generator output, lossless).
    A CNN/ViT can learn compression artifacts / resolution instead of content.
    -> All images are converted to RGB, resized to the same resolution and
       re-encoded as JPEG (same quality) once, into IMAGE_CACHE_DIR.
 3. Photo-credit tag at the end of the caption, e.g. "(الجزيرة)", "(غيتي)".
    689 of 2524 fake captions have no tag vs 167 of 3164 real ones; tags like
    "(غيتي)" / "(أسوشيتد برس)" are almost only in real rows.
    -> STRIP_CREDIT_TAG = True removes the trailing "(...)" from captions.

Turn any of these off with the CLI flags if you want to REPORT the effect
(e.g. as an extra table showing how much the shortcut inflates results).

----------------------------------------------------------------------------
Usage
----------------------------------------------------------------------------
  # one experiment
  python dual_encoder_fusion.py --text_model marbert --image_model vit --fusion concat

  # the whole benchmark grid (all text x image x fusion + unimodal ablations)
  python dual_encoder_fusion.py --run_all

  # faster: frozen encoders, train only the MLP head
  python dual_encoder_fusion.py --text_model arabert --image_model resnet50 --freeze_encoders

Outputs (in results/):
  fusion_results.csv               one row per run (all metrics)
  preds_<run_name>.csv             test-set predictions (for error analysis)
  per_source_<run_name>.csv        recall on fake rows per generator (gpt-4.1 / gemini)
  checkpoints/<run_name>.pt        best model weights (by validation F1)
"""

import argparse
import gc
import hashlib
import io
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
from torchvision import transforms as T
from tqdm import tqdm
from transformers import (AutoModel, AutoTokenizer,
                          get_linear_schedule_with_warmup)

# ---------------------------------------------------------------------------
# Config — edit these
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(PROJECT_ROOT, "merged_news.csv")
IMAGE_CACHE_DIR = os.path.join(PROJECT_ROOT, "image_cache_256")
SPLIT_DIR = os.path.join(PROJECT_ROOT, "splits")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

TEXT_MODELS = {
    "marbert": "UBC-NLP/MARBERTv2",
    "arabert": "aubmindlab/bert-base-arabertv02",
}
IMAGE_MODELS = {
    "resnet50": "torchvision/resnet50-IMAGENET1K_V2",
    "vit": "google/vit-base-patch16-224-in21k",
}

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

MAX_TEXT_LEN = 128          # title + caption fit easily (fake median ~190 chars)
IMAGE_SIZE = 224
CACHE_SIDE = 256            # every image is resized to 256x256 and saved as JPEG
CACHE_JPEG_QUALITY = 90
STRIP_CREDIT_TAG = True

# Effective batch = BATCH_SIZE x GRAD_ACCUM = 16 on every device.
# Apple-silicon GPUs (MPS) share memory with the whole Mac, so use small
# micro-batches there and accumulate gradients.
if DEVICE == "mps":
    BATCH_SIZE, GRAD_ACCUM = 4, 4
else:
    BATCH_SIZE, GRAD_ACCUM = 16, 1
GRAD_CHECKPOINTING = DEVICE == "mps"   # recompute activations -> much less memory, ~30% slower
# Partial fine-tuning: train only the top N transformer layers of each encoder
# (ResNet-50: top N of its 4 stages); everything below, incl. the embeddings, stays frozen.
# None = fine-tune everything. Full fine-tuning of MARBERT (163M params) + ViT (86M)
# needs ~4 GB just for weights + gradients + Adam states, too much for a MacBook.
TRAIN_LAST_N = 4 if DEVICE == "mps" else None
EPOCHS = 6
ENCODER_LR = 2e-5           # fine-tuning LR for the pretrained encoders
HEAD_LR = 1e-3              # LR for the MLP head(s)
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
PATIENCE = 2                # early stopping on validation F1
MLP_HIDDEN = 512
DROPOUT = 0.3
# On a Mac, worker processes each hold their own copy of the dataset in the SAME
# unified memory the GPU uses -> run data loading in the main process there.
NUM_WORKERS = 0 if DEVICE == "mps" else 2


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Data loading + text cleaning
# ---------------------------------------------------------------------------
ARABIC_DIACRITICS = re.compile(r"[ً-ْٰـ]")   # harakat + tatweel
TRAILING_CREDIT = re.compile(r"\s*\([^()]{1,40}\)\s*$")          # "(الجزيرة)" at the end


def clean_text(text):
    """Light cleaning only — MARBERT/AraBERT handle raw Arabic well."""
    if not isinstance(text, str):
        return ""
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def resolve_image_path(p):
    """CSV paths are relative to the project; some exports use 1.jpg instead of main_image.jpg."""
    if not isinstance(p, str) or not p.strip():
        return None
    candidates = [p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)]
    if p.endswith("main_image.jpg"):
        candidates.append(candidates[0].replace("main_image.jpg", "1.jpg"))
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def load_data(csv_path=CSV_PATH, strip_credit=STRIP_CREDIT_TAG):
    df = pd.read_csv(csv_path)
    needed = {"title", "caption", "image_path", "label"}
    assert needed.issubset(df.columns), f"CSV must contain {needed}"

    df["label"] = df["label"].astype(int)            # 0 = real, 1 = fake
    df["caption"] = df["caption"].fillna("")
    if strip_credit:
        df["caption"] = df["caption"].apply(lambda c: TRAILING_CREDIT.sub("", str(c)))
    df["title"] = df["title"].apply(clean_text)
    df["caption"] = df["caption"].apply(clean_text)

    # model_source: which generator produced the fake (NaN for real rows)
    if "model_source" not in df.columns:
        df["model_source"] = np.nan
    df["source_group"] = np.where(df["label"] == 0, "real", df["model_source"].fillna("fake_unknown"))

    df["abs_image_path"] = df["image_path"].apply(resolve_image_path)
    missing = df["abs_image_path"].isna().sum()
    if missing:
        print(f"[load_data] WARNING: {missing} rows have no image on disk -> dropped.")
        print(df[df.abs_image_path.isna()].groupby("label").size().rename("missing per label"))
    df = df[df["abs_image_path"].notna() & (df["title"] != "")].reset_index(drop=True)

    print(f"[load_data] {len(df)} rows | real={int((df.label == 0).sum())} fake={int((df.label == 1).sum())}")
    return df


# ---------------------------------------------------------------------------
# 2. Split: 60 / 20 / 20, stratified by label AND generator, saved & reused
# ---------------------------------------------------------------------------
def get_split(df, seed=42):
    """
    The split is saved to splits/split_seed<seed>.csv the first time and
    re-used afterwards, so every model in the benchmark is evaluated on
    exactly the same test rows.
    """
    os.makedirs(SPLIT_DIR, exist_ok=True)
    split_file = os.path.join(SPLIT_DIR, f"split_seed{seed}.csv")
    key = df["image_path"].astype(str) + "||" + df["title"].astype(str)

    if os.path.exists(split_file):
        saved = pd.read_csv(split_file)
        mapping = dict(zip(saved["key"], saved["split"]))
        df = df.assign(split=key.map(mapping))
        if df["split"].isna().any():
            raise RuntimeError(f"{split_file} does not match the current CSV — delete it to re-split.")
        print(f"[split] re-using {split_file}")
    else:
        idx = np.arange(len(df))
        strat = df["source_group"].values
        train_idx, tmp_idx = train_test_split(idx, test_size=0.4, stratify=strat, random_state=seed)
        val_idx, test_idx = train_test_split(tmp_idx, test_size=0.5, stratify=strat[tmp_idx], random_state=seed)
        split = np.empty(len(df), dtype=object)
        split[train_idx], split[val_idx], split[test_idx] = "train", "val", "test"
        df = df.assign(split=split)
        pd.DataFrame({"key": key, "split": df["split"]}).to_csv(split_file, index=False)
        print(f"[split] saved new split to {split_file}")

    for name in ["train", "val", "test"]:
        part = df[df.split == name]
        print(f"   {name:5s}: {len(part):5d} rows | fake rate = {part.label.mean():.3f}")
    return df[df.split == "train"].reset_index(drop=True), \
        df[df.split == "val"].reset_index(drop=True), \
        df[df.split == "test"].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Image normalisation cache (removes the PNG-vs-JPG shortcut)
# ---------------------------------------------------------------------------
def cached_image_path(src):
    h = hashlib.md5(src.encode("utf-8")).hexdigest()
    return os.path.join(IMAGE_CACHE_DIR, f"{h}.jpg")


def build_image_cache(paths, side=CACHE_SIDE, quality=CACHE_JPEG_QUALITY):
    """Every image -> RGB -> side x side -> JPEG(quality). Done once, then re-used."""
    os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)
    todo = [p for p in set(paths) if not os.path.exists(cached_image_path(p))]
    for p in tqdm(todo, desc="Normalising images", disable=not todo):
        try:
            img = Image.open(p).convert("RGB").resize((side, side), Image.BICUBIC)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            with open(cached_image_path(p), "wb") as f:
                f.write(buf.getvalue())
        except Exception as e:
            print(f"   could not process {p}: {e}")


def image_transforms(image_model, train):
    # ResNet-50 (torchvision) uses ImageNet stats; google ViT in21k uses 0.5/0.5
    if image_model == "resnet50":
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    if train:
        aug = [T.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)), T.RandomHorizontalFlip()]
    else:
        aug = [T.Resize(IMAGE_SIZE), T.CenterCrop(IMAGE_SIZE)]
    return T.Compose(aug + [T.ToTensor(), T.Normalize(mean, std)])


# ---------------------------------------------------------------------------
# 4. Dataset
# ---------------------------------------------------------------------------
class NewsDataset(Dataset):
    def __init__(self, df, tokenizer, transform, use_text=True, use_image=True,
                 normalise_images=True):
        self.df = df
        self.tok = tokenizer
        self.tf = transform
        self.use_text = use_text
        self.use_image = use_image
        self.normalise_images = normalise_images

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        item = {"label": torch.tensor(row.label, dtype=torch.float32), "idx": i}
        if self.use_text:
            enc = self.tok(row.title, row.caption or None, truncation=True,
                           max_length=MAX_TEXT_LEN)        # padded per batch in collate()
            item.update(enc)
        if self.use_image:
            p = cached_image_path(row.abs_image_path) if self.normalise_images else row.abs_image_path
            item["pixel_values"] = self.tf(Image.open(p).convert("RGB"))
        return item


class Collator:
    """Pad text only to the longest item in the batch (not to MAX_TEXT_LEN) -> less memory.
    A top-level class (not a nested function) so DataLoader workers can pickle it on macOS."""
    TEXT_KEYS = ("input_ids", "attention_mask", "token_type_ids")

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, items):
        out = {"label": torch.stack([it["label"] for it in items]),
               "idx": torch.tensor([it["idx"] for it in items])}
        if "pixel_values" in items[0]:
            out["pixel_values"] = torch.stack([it["pixel_values"] for it in items])
        if "input_ids" in items[0]:
            feats = [{k: it[k] for k in self.TEXT_KEYS if k in it} for it in items]
            out.update(self.tokenizer.pad(feats, return_tensors="pt"))
        return out


# ---------------------------------------------------------------------------
# 5. Encoders
# ---------------------------------------------------------------------------
def build_text_encoder(name):
    hf = TEXT_MODELS[name]
    tok = AutoTokenizer.from_pretrained(hf)
    enc = AutoModel.from_pretrained(hf)
    return enc, tok, enc.config.hidden_size


def build_image_encoder(name):
    if name == "resnet50":
        net = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)
        dim = net.fc.in_features          # 2048, output of global average pool
        net.fc = nn.Identity()
        return net, dim
    enc = AutoModel.from_pretrained(IMAGE_MODELS[name])
    return enc, enc.config.hidden_size


class TextEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        return self.backbone(**kw).last_hidden_state[:, 0]          # [CLS]


class ImageEncoder(nn.Module):
    def __init__(self, backbone, kind):
        super().__init__()
        self.backbone = backbone
        self.kind = kind

    def forward(self, pixel_values):
        if self.kind == "resnet50":
            return self.backbone(pixel_values)                        # pooled 2048-d
        return self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0]   # ViT [CLS] 768-d


def top_modules(backbone, n):
    """The modules to keep trainable under partial fine-tuning."""
    # transformer blocks live in different places depending on model / transformers version
    for path in ("encoder.layer", "encoder.layers", "layers", "layer"):
        obj = backbone
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
        if isinstance(obj, nn.ModuleList):                                       # BERT / ViT
            mods = list(obj[-n:])
            if isinstance(getattr(backbone, "layernorm", None), nn.Module):      # ViT final LayerNorm
                mods.append(backbone.layernorm)
            return mods
    if hasattr(backbone, "layer4"):                                              # torchvision ResNet
        return [backbone.layer4, backbone.layer3, backbone.layer2, backbone.layer1][:n]
    raise ValueError("unknown backbone for partial fine-tuning")


def mlp_head(in_dim, hidden=MLP_HIDDEN, dropout=DROPOUT):
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, 1),
    )


# ---------------------------------------------------------------------------
# 6. Fusion model
# ---------------------------------------------------------------------------
class DualEncoderFusion(nn.Module):
    """
    modality = "both" | "text" | "image"
    fusion   = "concat" (intermediate fusion) | "late" (weighted average of probabilities)
    """

    def __init__(self, text_model="marbert", image_model="vit", modality="both",
                 fusion="concat", freeze_encoders=False, train_last_n=None):
        super().__init__()
        self.modality, self.fusion = modality, fusion
        self.use_text = modality in ("both", "text")
        self.use_image = modality in ("both", "image")
        self.alpha = 0.5                                   # late-fusion weight, tuned on val

        t_dim = i_dim = 0
        self.tokenizer = None
        if self.use_text:
            t_backbone, self.tokenizer, t_dim = build_text_encoder(text_model)
            self.text_enc = TextEncoder(t_backbone)
            self.text_norm = nn.LayerNorm(t_dim)
        if self.use_image:
            i_backbone, i_dim = build_image_encoder(image_model)
            self.image_enc = ImageEncoder(i_backbone, image_model)
            # LayerNorm puts ResNet (non-negative, large) and BERT features on the same scale
            self.image_norm = nn.LayerNorm(i_dim)

        if fusion == "late" and modality == "both":
            self.text_head = mlp_head(t_dim)
            self.image_head = mlp_head(i_dim)
        else:
            self.head = mlp_head(t_dim + i_dim)

        if GRAD_CHECKPOINTING and not freeze_encoders:
            for enc in [getattr(self, "text_enc", None), getattr(self, "image_enc", None)]:
                bb = getattr(enc, "backbone", None)
                if bb is None:
                    continue
                # transformers v5 renamed it; use whichever exists
                if hasattr(bb, "activation_checkpointing_enable"):
                    bb.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
                elif hasattr(bb, "gradient_checkpointing_enable"):
                    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if freeze_encoders:
            for enc in [getattr(self, "text_enc", None), getattr(self, "image_enc", None)]:
                if enc is not None:
                    for p in enc.parameters():
                        p.requires_grad = False
        elif train_last_n is not None:
            for enc in [getattr(self, "text_enc", None), getattr(self, "image_enc", None)]:
                if enc is None:
                    continue
                for p in enc.parameters():
                    p.requires_grad = False
                for m in top_modules(enc.backbone, train_last_n):
                    for p in m.parameters():
                        p.requires_grad = True

    def encoder_parameters(self):
        ps = []
        if self.use_text:
            ps += list(self.text_enc.parameters())
        if self.use_image:
            ps += list(self.image_enc.parameters())
        return [p for p in ps if p.requires_grad]

    def head_parameters(self):
        enc_ids = set()
        for name in ["text_enc", "image_enc"]:
            if hasattr(self, name):
                enc_ids |= {id(p) for p in getattr(self, name).parameters()}
        return [p for p in self.parameters() if id(p) not in enc_ids]

    def forward(self, batch):
        """Returns dict with 'logit' (always) and per-branch logits for late fusion."""
        feats = []
        if self.use_text:
            t = self.text_norm(self.text_enc(batch["input_ids"], batch["attention_mask"],
                                             batch.get("token_type_ids")))
            feats.append(t)
        if self.use_image:
            v = self.image_norm(self.image_enc(batch["pixel_values"]))
            feats.append(v)

        if self.fusion == "late" and self.modality == "both":
            lt = self.text_head(feats[0]).squeeze(-1)
            li = self.image_head(feats[1]).squeeze(-1)
            p = self.alpha * torch.sigmoid(lt) + (1 - self.alpha) * torch.sigmoid(li)
            p = p.clamp(1e-6, 1 - 1e-6)
            return {"logit": torch.log(p / (1 - p)), "text_logit": lt, "image_logit": li}

        fused = torch.cat(feats, dim=-1)                   # [CLS] ⊕ image pooled
        return {"logit": self.head(fused).squeeze(-1)}


# ---------------------------------------------------------------------------
# 7. Train / evaluate
# ---------------------------------------------------------------------------
def free_memory():
    """Release cached GPU memory between phases (MPS keeps freed blocks otherwise)."""
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


def to_device(batch):
    return {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in batch.items()}


def compute_loss(model, out, y, bce):
    if "text_logit" in out:                      # late fusion: train each branch on its own
        return bce(out["text_logit"], y) + bce(out["image_logit"], y)
    return bce(out["logit"], y)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, tprobs, iprobs, labels, idxs = [], [], [], [], []
    for batch in tqdm(loader, desc="Eval", leave=False):
        batch = to_device(batch)
        out = model(batch)
        probs.append(torch.sigmoid(out["logit"]).float().cpu())
        if "text_logit" in out:
            tprobs.append(torch.sigmoid(out["text_logit"]).float().cpu())
            iprobs.append(torch.sigmoid(out["image_logit"]).float().cpu())
        labels.append(batch["label"].cpu())
        idxs.append(batch["idx"].cpu() if torch.is_tensor(batch["idx"]) else torch.tensor(batch["idx"]))
    res = {"prob": torch.cat(probs).numpy(), "label": torch.cat(labels).numpy().astype(int),
           "idx": torch.cat(idxs).numpy()}
    if tprobs:
        res["text_prob"] = torch.cat(tprobs).numpy()
        res["image_prob"] = torch.cat(iprobs).numpy()
    return res


def metrics(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "auc": roc_auc_score(y, prob) if len(set(y)) > 1 else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def tune_alpha(val_res):
    """Late fusion: grid-search alpha on the validation set (max F1)."""
    best_a, best_f1 = 0.5, -1
    for a in np.round(np.arange(0, 1.0001, 0.05), 2):
        p = a * val_res["text_prob"] + (1 - a) * val_res["image_prob"]
        f1 = f1_score(val_res["label"], (p >= 0.5).astype(int), zero_division=0)
        if f1 > best_f1:
            best_a, best_f1 = float(a), f1
    return best_a, best_f1


def make_loaders(model, train_df, val_df, test_df, image_model, normalise_images):
    kw = dict(use_text=model.use_text, use_image=model.use_image, normalise_images=normalise_images)
    mk = lambda d, train: NewsDataset(d, model.tokenizer, image_transforms(image_model, train), **kw)
    collate = Collator(model.tokenizer)
    dl = lambda ds, shuffle: DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate,
                                        num_workers=NUM_WORKERS, pin_memory=(DEVICE == "cuda"),
                                        persistent_workers=NUM_WORKERS > 0)
    return dl(mk(train_df, True), True), dl(mk(val_df, False), False), dl(mk(test_df, False), False)


def run_experiment(train_df, val_df, test_df, text_model="marbert", image_model="vit",
                   modality="both", fusion="concat", freeze_encoders=False, train_last_n=None, seed=42,
                   epochs=EPOCHS, normalise_images=True, tag="", eval_only=False):
    set_seed(seed)
    if modality == "text":
        name = f"text-{text_model}"
    elif modality == "image":
        name = f"image-{image_model}"
    else:
        name = f"{text_model}+{image_model}-{fusion}"
    if freeze_encoders:
        train_last_n = None
    name += ("-frozen" if freeze_encoders else "") + (f"-top{train_last_n}" if train_last_n else "") + f"-s{seed}" + (f"-{tag}" if tag else "")
    print("\n" + "=" * 78 + f"\nRUN: {name}   (device={DEVICE})\n" + "=" * 78)

    model = DualEncoderFusion(text_model, image_model, modality, fusion, freeze_encoders,
                              train_last_n).to(DEVICE)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {n_train / 1e6:.1f}M of {n_all / 1e6:.1f}M")
    train_dl, val_dl, test_dl = make_loaders(model, train_df, val_df, test_df, image_model, normalise_images)

    groups = [{"params": model.head_parameters(), "lr": HEAD_LR}]
    enc_params = model.encoder_parameters()
    if enc_params:
        groups.append({"params": enc_params, "lr": ENCODER_LR})
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = -(-len(train_dl) // GRAD_ACCUM)          # optimizer steps, rounded up
    total = steps_per_epoch * epochs
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP_RATIO * total), total)
    bce = nn.BCEWithLogitsLoss()
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(os.path.join(RESULTS_DIR, "checkpoints"), exist_ok=True)
    ckpt = os.path.join(RESULTS_DIR, "checkpoints", f"{name}.pt")
    best_f1, bad_epochs, history = -1.0, 0, []
    t0 = time.time()

    if eval_only:
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"--eval_only: no checkpoint at {ckpt}")
        print(f"--eval_only: skipping training, testing saved checkpoint {ckpt}")
        epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        opt.zero_grad(set_to_none=True)
        n_batches = len(train_dl)
        for step, batch in enumerate(tqdm(train_dl, desc=f"Epoch {epoch}/{epochs}", leave=False), 1):
            batch = to_device(batch)
            with torch.autocast("cuda", enabled=use_amp):
                out = model(batch)
                loss = compute_loss(model, out, batch["label"], bce)
            scaler.scale(loss / GRAD_ACCUM).backward()
            running += loss.item() * len(batch["label"])
            del out, loss
            if step % GRAD_ACCUM == 0 or step == n_batches:     # one optimizer step per GRAD_ACCUM micro-batches
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
        free_memory()

        val = predict(model, val_dl)
        free_memory()
        if "text_prob" in val:
            model.alpha, _ = tune_alpha(val)
            val["prob"] = model.alpha * val["text_prob"] + (1 - model.alpha) * val["image_prob"]
        vm = metrics(val["label"], val["prob"])
        train_loss = running / len(train_dl.dataset)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in vm.items()}})
        extra = f" alpha={model.alpha:.2f}" if fusion == "late" and modality == "both" else ""
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} | val acc={vm['accuracy']:.4f} "
              f"f1={vm['f1']:.4f} auc={vm['auc']:.4f}{extra}")

        if vm["f1"] > best_f1:
            best_f1, bad_epochs = vm["f1"], 0
            torch.save({"state_dict": model.state_dict(), "alpha": model.alpha, "epoch": epoch}, ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Early stopping (no val-F1 gain for {PATIENCE} epochs).")
                break

    # ---- test with the best checkpoint --------------------------------------
    free_memory()
    state = torch.load(ckpt, map_location="cpu")      # load on CPU: avoids a 2nd model copy on the GPU
    model.load_state_dict(state["state_dict"])
    model.alpha = state["alpha"]
    test = predict(model, test_dl)
    tm = metrics(test["label"], test["prob"])
    train_time = time.time() - t0

    print(f"\nTEST ({name}, best epoch {state['epoch']}):")
    for k in ["accuracy", "precision", "recall", "f1", "macro_f1", "auc"]:
        print(f"   {k:9s}: {tm[k]:.4f}")
    print(f"   confusion: TN={tm['tn']} FP={tm['fp']} FN={tm['fn']} TP={tm['tp']}")

    # ---- save predictions + per-generator breakdown ------------------------
    pred_df = test_df.iloc[test["idx"]][["title", "caption", "image_path", "label", "source_group"]].copy()
    pred_df["prob_fake"] = test["prob"]
    pred_df["pred"] = (test["prob"] >= 0.5).astype(int)
    pred_df.to_csv(os.path.join(RESULTS_DIR, f"preds_{name}.csv"), index=False, encoding="utf-8-sig")

    per_source = (pred_df.assign(correct=pred_df.pred == pred_df.label)
                  .groupby("source_group")["correct"].agg(["mean", "size"])
                  .rename(columns={"mean": "accuracy", "size": "n"}))
    per_source.to_csv(os.path.join(RESULTS_DIR, f"per_source_{name}.csv"), encoding="utf-8-sig")
    print("   accuracy per source (fake rows = recall for that generator):")
    print(per_source.to_string().replace("\n", "\n   "))
    if history:
        pd.DataFrame(history).to_csv(os.path.join(RESULTS_DIR, f"history_{name}.csv"), index=False)

    row = {"run": name, "text_model": text_model if model.use_text else "-",
           "image_model": image_model if model.use_image else "-", "modality": modality,
           "fusion": fusion if modality == "both" else "-", "frozen": freeze_encoders,
           "trained_layers": "head only" if freeze_encoders else (f"top {train_last_n}" if train_last_n else "all"),
           "seed": seed,
           "best_epoch": state["epoch"], "alpha": model.alpha if fusion == "late" and modality == "both" else "",
           "n_params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
           "train_minutes": round(train_time / 60, 1),
           **{f"test_{k}": (round(v, 4) if isinstance(v, float) else v) for k, v in tm.items()}}
    out_csv = os.path.join(RESULTS_DIR, "fusion_results.csv")
    pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)

    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()
    return row


# ---------------------------------------------------------------------------
# 8. Main
# ---------------------------------------------------------------------------
def main():
    global BATCH_SIZE, GRAD_ACCUM, GRAD_CHECKPOINTING
    ap = argparse.ArgumentParser(description="AraFakeNews dual-encoder fusion benchmark")
    ap.add_argument("--csv", default=CSV_PATH)
    ap.add_argument("--text_model", choices=list(TEXT_MODELS), default="marbert")
    ap.add_argument("--image_model", choices=list(IMAGE_MODELS), default="vit")
    ap.add_argument("--modality", choices=["both", "text", "image"], default="both")
    ap.add_argument("--fusion", choices=["concat", "late"], default="concat")
    ap.add_argument("--freeze_encoders", action="store_true", help="train only the MLP head(s)")
    ap.add_argument("--train_last_n", type=int, default=None,
                    help=f"fine-tune only the top N encoder layers (default on {DEVICE}: {TRAIN_LAST_N}; "
                         f"use 0 to fine-tune all layers)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch_size", type=int, default=None, help=f"micro-batch size (default {BATCH_SIZE} on {DEVICE})")
    ap.add_argument("--grad_accum", type=int, default=None, help=f"gradient accumulation steps (default {GRAD_ACCUM})")
    ap.add_argument("--no_grad_checkpointing", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42],
                    help="model seeds, e.g. --seeds 42 43 44 to report mean ± std")
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--run_all", action="store_true", help="run the full benchmark grid")
    ap.add_argument("--keep_credit_tag", action="store_true", help="do NOT strip '(source)' from captions")
    ap.add_argument("--raw_images", action="store_true", help="do NOT normalise image format (shortcut test)")
    ap.add_argument("--tag", default="", help="suffix added to run names")
    ap.add_argument("--eval_only", action="store_true",
                    help="skip training; evaluate the saved best checkpoint on the test set")
    args = ap.parse_args()
    if args.batch_size:
        BATCH_SIZE = args.batch_size
    if args.grad_accum:
        GRAD_ACCUM = args.grad_accum
    train_last_n = TRAIN_LAST_N if args.train_last_n is None else (args.train_last_n or None)
    if args.no_grad_checkpointing:
        GRAD_CHECKPOINTING = False
    print(f"[config] device={DEVICE} batch={BATCH_SIZE} x accum={GRAD_ACCUM} "
          f"(effective {BATCH_SIZE * GRAD_ACCUM}) grad_checkpointing={GRAD_CHECKPOINTING} "
          f"trained_layers={'head only' if args.freeze_encoders else (f'top {train_last_n}' if train_last_n else 'all')}")

    df = load_data(args.csv, strip_credit=not args.keep_credit_tag)
    train_df, val_df, test_df = get_split(df, seed=args.split_seed)
    if not args.raw_images:
        build_image_cache(df["abs_image_path"].tolist())

    if args.run_all:
        grid = []
        for t in TEXT_MODELS:
            for i in IMAGE_MODELS:
                for f in ["concat", "late"]:
                    grid.append(dict(text_model=t, image_model=i, modality="both", fusion=f))
        grid += [dict(text_model=t, modality="text") for t in TEXT_MODELS]
        grid += [dict(image_model=i, modality="image") for i in IMAGE_MODELS]
    else:
        grid = [dict(text_model=args.text_model, image_model=args.image_model,
                     modality=args.modality, fusion=args.fusion)]

    rows = []
    for cfg in grid:
        for seed in args.seeds:
            rows.append(run_experiment(train_df, val_df, test_df, freeze_encoders=args.freeze_encoders,
                                       train_last_n=train_last_n,
                                       seed=seed, epochs=args.epochs,
                                       normalise_images=not args.raw_images, tag=args.tag,
                                       eval_only=args.eval_only, **cfg))

    summary = pd.DataFrame(rows)
    cols = ["run", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_auc"]
    print("\n" + "=" * 78 + "\nSUMMARY (this invocation)\n" + "=" * 78)
    print(summary[cols].to_string(index=False))
    if len(args.seeds) > 1:
        agg = summary.assign(cfg=summary.run.str.replace(r"-s\d+.*$", "", regex=True)) \
            .groupby("cfg")[cols[1:]].agg(["mean", "std"]).round(4)
        print("\nMean ± std over seeds:\n", agg.to_string())


if __name__ == "__main__":
    main()
