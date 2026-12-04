import re
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from scipy.sparse import hstack, csr_matrix

from src.utils import load_data, get_folds, MODELS
from src.features import extract_stylometric_features, mask_content_words

# Exact pngy_residual.py from the 0.73 notebook
MARKERS = (",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”",
           "'", '"', "(", ")", "[", "]", "*", "", "**", " - ", "  ")
FUNCTIONS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
             "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i")
WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def pngy_features(texts):
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        tokens = WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [np.log1p(len(tokens)), np.log1p(len(value)), chars/n,
                 len(set(lower))/n, lengths.mean(), lengths.std(),
                 sum(c.isupper() for c in value)/chars, sum(c.isdigit() for c in value)/chars,
                 sum(ord(c) > 127 for c in value)/chars, sum(c.isspace() for c in value)/chars]
        rows.append(np.r_[shape, counts/n, [lower.count(w)/n for w in FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


def family_columns(labels):
    return [np.array([i for i, label in enumerate(labels) if label.startswith(f + "-")])
            for f in ("claude", "gpt", "gemini", "glm")]


def refine(log_probability, evidence, families, strength=0.10, margin_thr=0.65):
    z, style = np.asarray(log_probability, dtype=float), np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = softmax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((margin_thr - (top[:, 1] - top[:, 0])) / margin_thr, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result


class PngyResidual:
    def __init__(self, labels):
        self.labels = list(labels)
        self.families = family_columns(labels)

    def fit(self, texts, target):
        x = pngy_features(texts)
        target = np.asarray(target)
        self.models = []
        for columns in self.families:
            if len(columns) < 2:
                continue
            selected = np.isin(target, np.asarray(self.labels)[columns])
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.03, max_iter=500, class_weight="balanced", random_state=166))
            model.fit(x[selected], target[selected])
            self.models.append((columns, model))
        return self

    def predict_evidence(self, texts):
        x = pngy_features(texts)
        evidence = np.ones((len(x), len(self.labels)), dtype=float)
        for columns, model in self.models:
            p = model.predict_proba(x)
            for j, label in enumerate(model.classes_):
                evidence[:, self.labels.index(label)] = p[:, j]
        return evidence


class UpgradedResidual:
    """Rich 456-dim stylometry + char/word/masked TF-IDF within-family residual."""
    def __init__(self, labels, C_style=0.015, C_text=2.0):
        self.labels = list(labels)
        self.families = family_columns(labels)
        self.C_style = C_style
        self.C_text = C_text

    def fit_predict_oof(self, texts, X_style, masked_texts, target, folds):
        evidence = np.ones((len(texts), len(self.labels)), dtype=float)
        for fold in range(5):
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            for columns in self.families:
                if len(columns) < 2:
                    continue
                fam_labels = np.asarray(self.labels)[columns]
                tr_sel = tr_idx[np.isin(target[tr_idx], fam_labels)]
                va_sel = va_idx  # predict for all val rows

                sc = StandardScaler()
                Xs_tr = sc.fit_transform(X_style[tr_sel])
                Xs_va = sc.transform(X_style[va_sel])
                m_st = LogisticRegression(C=self.C_style, max_iter=1000, class_weight="balanced", random_state=42)
                m_st.fit(Xs_tr, target[tr_sel])
                p_st = m_st.predict_proba(Xs_va)

                vc = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, min_df=2, sublinear_tf=True, max_features=50000)
                vw = TfidfVectorizer(ngram_range=(1, 3), lowercase=False, token_pattern=r"(?u)\b\w+\b|[^\w\s]", min_df=2, sublinear_tf=True, max_features=30000)
                vm = TfidfVectorizer(ngram_range=(1, 3), lowercase=False, token_pattern=r"[^\s]+", min_df=2, sublinear_tf=True, max_features=20000)
                Xt_tr = hstack([vc.fit_transform(texts.iloc[tr_sel]), vw.fit_transform(texts.iloc[tr_sel]), vm.fit_transform(masked_texts.iloc[tr_sel])])
                Xt_va = hstack([vc.transform(texts.iloc[va_sel]), vw.transform(texts.iloc[va_sel]), vm.transform(masked_texts.iloc[va_sel])])
                m_tx = LogisticRegression(C=self.C_text, max_iter=1000, class_weight="balanced", random_state=42)
                m_tx.fit(Xt_tr, target[tr_sel])
                p_tx = m_tx.predict_proba(Xt_va)

                p_comb = 0.5 * p_st + 0.5 * p_tx
                for j, label in enumerate(m_st.classes_):
                    evidence[va_sel, self.labels.index(label)] = p_comb[:, j]
        return evidence


def main():
    train, _ = load_data()
    data = np.load("artifacts/oof_models_v2.npz")
    y_idx = data["y"]
    folds = data["folds"]
    labels = MODELS  # same order as y_idx!
    target_str = train["model"].values

    # Build strong base_lp from our 12-model ensemble
    model_names = [k for k in data.files if k not in ("y", "folds")]
    oofs = [np.clip(data[m], 1e-7, 1.0) for m in model_names]
    oofs = [o / o.sum(1, keepdims=True) for o in oofs]
    geo = np.exp(np.mean([np.log(o) for o in oofs], axis=0))
    geo /= geo.sum(1, keepdims=True)
    base_lp = np.log(geo)

    print(f"Base OOF BalAcc: {balanced_accuracy_score(y_idx, base_lp.argmax(1)):.5f} | LogLoss: {log_loss(y_idx, softmax(base_lp, 1)):.5f}")

    # 1. OOF evaluation of PngyResidual
    ev_pngy = np.ones_like(base_lp)
    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        res = PngyResidual(labels).fit(train.iloc[tr_idx]["text"], target_str[tr_idx])
        ev_pngy[va_idx] = res.predict_evidence(train.iloc[va_idx]["text"])

    # 2. OOF evaluation of UpgradedResidual
    X_style = extract_stylometric_features(train["text"]).values.astype(np.float32)
    masked = train["text"].apply(mask_content_words)
    ev_upg = UpgradedResidual(labels).fit_predict_oof(train["text"], X_style, masked, target_str, folds)

    # Compare within-family accuracy of pngy vs upgraded residual directly!
    fams = family_columns(labels)
    for name, ev in [("PngyResidual (42 feats)", ev_pngy), ("UpgradedResidual (456 style + TF-IDF)", ev_upg)]:
        fam_accs = []
        for cols in fams:
            if len(cols) < 2:
                continue
            mask = np.isin(y_idx, cols)
            pred_fam = cols[ev[mask][:, cols].argmax(1)]
            acc = (pred_fam == y_idx[mask]).mean()
            fam_accs.append((labels[cols[0]].split("-")[0], acc))
        print(f"\n[{name}] Direct within-family accuracy:")
        for fname, facc in fam_accs:
            print(f"  {fname:8s}: {facc:.4f}")

    print("\nRefinement on base_lp across strengths:")
    for s in [0.10, 0.20, 0.35]:
        r_p = refine(base_lp, ev_pngy, fams, strength=s)
        r_u = refine(base_lp, ev_upg, fams, strength=s)
        print(f"  strength={s:.2f} | Pngy: BalAcc={balanced_accuracy_score(y_idx, r_p.argmax(1)):.5f} LL={log_loss(y_idx, softmax(r_p, 1)):.5f} | Upgraded: BalAcc={balanced_accuracy_score(y_idx, r_u.argmax(1)):.5f} LL={log_loss(y_idx, softmax(r_u, 1)):.5f}")


if __name__ == "__main__":
    main()
