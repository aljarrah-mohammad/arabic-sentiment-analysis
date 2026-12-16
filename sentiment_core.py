"""Arabic sentiment: text cleaning, predictors, word-level explanations, batch scoring.

Used by the training notebook and by the Streamlit app, so training and serving
always see exactly the same preprocessing.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ cleaning
_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_MARKS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")  # tashkeel, Quran marks, tatweel
_REPEAT = re.compile(r"([^\W\d_])\1{2,}")                                       # letters repeated 3+ times
_SPACES = re.compile(r"\s+")
_ALEF = re.compile("[\u0625\u0623\u0622\u0671]")


def clean_light(text) -> str:
    """Gentle cleaning for neural models: keeps negation words, emojis and digits."""
    if not isinstance(text, str):
        return ""
    t = _URL.sub(" ", text)
    t = _MENTION.sub(" ", t)
    t = _MARKS.sub("", t)
    t = _REPEAT.sub(r"\1\1", t)          # "جمييييل" -> "جميل"
    return _SPACES.sub(" ", t).strip()


def normalize_ar(text) -> str:
    """clean_light + letter normalisation (for TF-IDF): alef forms, yaa, taa marbuta, hamza carriers."""
    t = _ALEF.sub("\u0627", clean_light(text))
    return t.replace("\u0649", "\u064a").replace("\u0629", "\u0647").replace("\u0624", "\u0648").replace("\u0626", "\u064a")


# --------------------------------------------------------------- prediction
class Predictor:
    """One interface for the TF-IDF model and the fine-tuned transformer."""

    def __init__(self, kind: str, classes: list[str], model, tokenizer=None, max_len: int = 128):
        self.kind, self.classes, self.model, self.tokenizer, self.max_len = kind, list(classes), model, tokenizer, max_len

    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, len(self.classes)))
        if self.kind == "tfidf":
            return self.model.predict_proba([normalize_ar(t) for t in texts])
        return self._transformer_proba([clean_light(t) for t in texts], batch_size)

    def _transformer_proba(self, texts, batch_size):
        import torch

        device = next(self.model.parameters()).device
        order = np.argsort([len(t) for t in texts])           # similar lengths together = less padding
        out = np.zeros((len(texts), len(self.classes)), dtype="float32")
        self.model.eval()
        with torch.no_grad():
            for s in range(0, len(texts), batch_size):
                idx = order[s:s + batch_size]
                enc = self.tokenizer([texts[i] for i in idx], truncation=True, max_length=self.max_len,
                                     padding=True, return_tensors="pt").to(device)
                logits = self.model(**enc).logits.float()
                out[idx] = torch.softmax(logits, dim=-1).cpu().numpy()
        return out

    def predict(self, texts) -> list[str]:
        return [self.classes[i] for i in self.predict_proba(texts).argmax(axis=1)]


def load_predictor(models_dir: str | Path = "models") -> Predictor:
    """Load the transformer if it was saved, otherwise the TF-IDF baseline."""
    d = Path(models_dir)
    classes = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    if (d / "transformer").exists():
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(d / "transformer")
        model = AutoModelForSequenceClassification.from_pretrained(d / "transformer")
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        return Predictor("transformer", classes, model, tok)
    if (d / "tfidf_lr.joblib").exists():
        import joblib

        return Predictor("tfidf", classes, joblib.load(d / "tfidf_lr.joblib"))
    raise FileNotFoundError(f"No trained model found in {d}/. Run the training notebook first.")


# -------------------------------------------------------------- explanations
def explain_occlusion(predictor: Predictor, text: str, max_words: int = 40) -> dict | None:
    """Which words pushed the prediction? Remove each word and see how the winning class probability changes.

    delta > 0: the word supports the predicted class; delta < 0: it argues against it.
    """
    words = clean_light(text).split()
    if not words:
        return None
    base = predictor.predict_proba([" ".join(words)])[0]
    k = int(base.argmax())
    n = min(len(words), max_words)
    variants = [" ".join(words[:i] + words[i + 1:]) or "." for i in range(n)]
    probs = predictor.predict_proba(variants)
    deltas = base[k] - probs[:, k]
    tokens = [(w, float(deltas[i])) for i, w in enumerate(words[:n])] + [(w, 0.0) for w in words[n:]]
    return {"label": predictor.classes[k], "confidence": float(base[k]), "probs": base, "tokens": tokens}


def explanation_html(tokens, strength: float | None = None) -> str:
    """Words coloured green (support the prediction) or red (argue against it); right-to-left."""
    top = strength or max([abs(d) for _, d in tokens] + [1e-6])
    spans = []
    for w, d in tokens:
        a = min(abs(d) / top, 1.0) * 0.75
        color = f"rgba(30,160,90,{a:.2f})" if d > 0 else f"rgba(214,69,69,{a:.2f})"
        spans.append(f'<span style="background:{color};padding:2px 5px;border-radius:5px;margin:1px">{w}</span>')
    return ('<div dir="rtl" style="font-size:1.25rem;line-height:2.3;text-align:right">' + " ".join(spans) + "</div>")


# ------------------------------------------------------------------- batch
def score_dataframe(df: pd.DataFrame, text_col: str, predictor: Predictor, batch_size: int = 64) -> pd.DataFrame:
    """Add predicted_label, confidence and one probability column per class."""
    probs = predictor.predict_proba(df[text_col].astype(str).tolist(), batch_size=batch_size)
    out = df.copy()
    out["predicted_label"] = [predictor.classes[i] for i in probs.argmax(axis=1)]
    out["confidence"] = probs.max(axis=1).round(4)
    for j, c in enumerate(predictor.classes):
        out[f"prob_{c}"] = probs[:, j].round(4)
    return out
