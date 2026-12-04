import re
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, log_loss

from src.utils import load_data, MODELS
from src.features import extract_stylometric_features

# Fixed pngy_residual (removed "" empty string bug) + rich stylometric features
MARKERS = (",", ".", ";", ":", "!", "?", "\u2014", "\u2013", "\u2019", "\u2018", "\u201c", "\u201d",
           "'", '"', "(", ")", "[", "]", "*", "**", " - ", "  ", " \u2014 ")
FUNCTIONS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
             "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i")
WORDS = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?")


def extract_v2_residual_features(texts):
    # Combine clean pngy marker counts + full 456 stylometric features
    s = pd.Series([str(t) if t is not None else "" for t in texts])
    df_full = extract_stylometric_features(s)
    return df_full.values.astype(np.float64)


def family_columns(labels):
    return [np.array([i for i, label in enumerate(labels) if label.startswith(f + "-")])
            for f in ("claude", "gpt", "gemini", "glm")]


def refine(log_probability, evidence, families, strength=0.10):
    z, style = np.asarray(log_probability, dtype=float), np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = softmax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result


def main():
    train, _ = load_data()
    data = np.load("artifacts/oof_models_v2.npz")
    y_idx = data["y"]
    folds = data["folds"]
    target_str = train["model"].values
    labels = MODELS
    fams = family_columns(labels)

    # Simulate an independent neural/transformer base_lp (using MLP + CatBoost + LGB only, NOT lr_style!)
    independent_oofs = [np.clip(data[m], 1e-7, 1.0) for m in ("mlp_svd_style", "lgb_style_svd", "cat_style_svd", "lr_word_cs")]
    geo = np.exp(np.mean([np.log(o / o.sum(1, keepdims=True)) for o in independent_oofs], axis=0))
    geo /= geo.sum(1, keepdims=True)
    base_lp = np.log(geo)
    print(f"Independent Base OOF BalAcc: {balanced_accuracy_score(y_idx, base_lp.argmax(1)):.5f} | LL: {log_loss(y_idx, geo):.5f}")

    X_v2 = extract_v2_residual_features(train["text"])

    for C in [0.005, 0.01, 0.02, 0.03]:
        ev = np.ones_like(base_lp)
        for fold in range(5):
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            for cols in fams:
                if len(cols) < 2:
                    continue
                sel_tr = tr_idx[np.isin(target_str[tr_idx], np.asarray(labels)[cols])]
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, class_weight="balanced", random_state=166))
                clf.fit(X_v2[sel_tr], target_str[sel_tr])
                p = clf.predict_proba(X_v2[va_idx])
                for j, lab in enumerate(clf.classes_):
                    ev[va_idx, labels.index(lab)] = p[:, j]
        r = refine(base_lp, ev, fams, strength=0.12)
        print(f"V2 Residual (C={C:.3f}, s=0.12): BalAcc={balanced_accuracy_score(y_idx, r.argmax(1)):.5f} | LL={log_loss(y_idx, softmax(r, 1)):.5f}")


if __name__ == "__main__":
    main()
