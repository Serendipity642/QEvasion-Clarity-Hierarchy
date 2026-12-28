"""模型构建与评估工具：多数类基线、TF-IDF+LR、Sentence-Transformer+LR。"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score, recall_score)

from config import (LR_PARAMS, REPORT_LABELS, SEED, ST_BATCH, ST_MAX_LEN,
                    ST_MODEL, TFIDF_UNI, TFIDF_UNI_BI)

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def set_seed(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def compute_metrics(y_true, y_pred, labels=None):
    """表3 所需列：Accuracy / Macro-P / Macro-R / Macro-F1。"""
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Macro-P": round(float(precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)), 4),
        "Macro-R": round(float(recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)), 4),
        "Macro-F1": round(float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)), 4),
    }


def per_class_table(y_true, y_pred, labels, names):
    """表4 所需列：类别 / 样本数 / Precision / Recall / F1 + Macro Average。"""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    rows = [{"类别": n, "样本数": int(si), "Precision": round(float(pi), 4),
             "Recall": round(float(ri), 4), "F1": round(float(fi), 4)}
            for n, pi, ri, fi, si in zip(names, p, r, f, s)]
    rows.append({"类别": "Macro Average", "样本数": int(s.sum()),
                 "Precision": round(float(p.mean()), 4), "Recall": round(float(r.mean()), 4),
                 "F1": round(float(f.mean()), 4)})
    return pd.DataFrame(rows)


def save_predictions(path, ids, y_true, y_pred, proba, names):
    """每样本 gold / prediction / 各类别概率（报告（四）输出要求 + PPT 提交物）。"""
    df = pd.DataFrame({"id": list(ids), "gold": [names[i] for i in y_true],
                       "prediction": [names[i] for i in y_pred]})
    for j, n in enumerate(names):
        df[f"prob_{n}"] = proba[:, j].round(4)
    df["probability"] = proba.max(axis=1).round(4)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def fit_tfidf_lr(tr_text, tr_y, params=TFIDF_UNI_BI, class_weight=None):
    vec = TfidfVectorizer(**params)
    X = vec.fit_transform(tr_text)
    clf = LogisticRegression(**LR_PARAMS, class_weight=class_weight)
    clf.fit(X, tr_y)
    return vec, clf


def predict_tfidf_lr(vec, clf, te_text):
    X = vec.transform(te_text)
    return clf.predict(X), clf.predict_proba(X)


def encode_pairs(model, text_a, text_b):
    ea = model.encode(text_a.tolist(), batch_size=ST_BATCH, show_progress_bar=False,
                      normalize_embeddings=True)
    eb = model.encode(text_b.tolist(), batch_size=ST_BATCH, show_progress_bar=False,
                      normalize_embeddings=True)
    return np.concatenate([ea, eb, np.abs(ea - eb), ea * eb], axis=1)


def load_st_model():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(ST_MODEL)
    model.max_seq_length = ST_MAX_LEN
    return model


def fit_lr_on_features(X, y, class_weight=None):
    clf = LogisticRegression(**LR_PARAMS, class_weight=class_weight)
    clf.fit(X, y)
    return clf


def predict_lr_on_features(clf, X):
    return clf.predict(X), clf.predict_proba(X)


def timed_run(fn):
    t0 = time.time()
    res = fn()
    return res, round(time.time() - t0, 2)
