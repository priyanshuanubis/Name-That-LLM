import re
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, log_loss
import lightgbm as lgb

from src.utils import load_data, MODELS
from src.features import extract_stylometric_features, mask_content_words


def capped_agglo(S, cap=18, thr=0.02):
    n = len(S)
    A = S.astype(np.float32).copy()
    np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf)
        k = int(np.argmax(M))
        i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr:
            break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new
        A[:, i] = new
        A[i, i] = -np.inf
        A[j] = -np.inf
        A[:, j] = -np.inf
        size[i] += size[j]
        alive[j] = False
        lab[lab == j] = i
    return lab


def group_repel_logp(logp, groups, beta=0.35, n_iters=3, lo=2, hi=18):
    """Soft injective group refinement: penalize assigning two items in the same prompt cluster to the same model."""
    out = logp.copy()
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    for g in np.flatnonzero((cnt >= lo) & (cnt <= hi)):
        idx = np.flatnonzero(inv == g)
        L0 = logp[idx]
        q = softmax(L0, axis=1)
        for _ in range(n_iters):
            # Expected count of other items in group choosing each class
            col_sum = q.sum(axis=0, keepdims=True)
            other_mass = np.clip(col_sum - q, 0.0, 0.999)
            # Soft log(1 - other_mass) penalty
            L = L0 + beta * np.log(np.clip(1.0 - other_mass, 1e-4, 1.0))
            q = softmax(L, axis=1)
        out[idx] = L
    return out


def group_hungarian_blend(logp, groups, mix=0.5, lo=2, hi=18):
    """For high-confidence prompt clusters, use linear_sum_assignment (max log-prob bipartite matching) or soft Sinkhorn."""
    out = logp.copy()
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    for g in np.flatnonzero((cnt >= lo) & (cnt <= hi)):
        idx = np.flatnonzero(inv == g)
        L = logp[idx]
        # Iterative Sinkhorn-like upper bound: column sums <= 1 (add dummy slack columns if n < 18? Better: exact Sinkhorn on n x 18 with max col cap 1)
        # With exact linear_sum_assignment, we find the injective assignment maximizing sum of log-probs
        row_ind, col_ind = linear_sum_assignment(-L)
        # Only boost if mix < 1, or return hard assignment
        for r, c in zip(row_ind, col_ind):
            out[idx[r], c] += mix
    return out


def apply_typographic_invariants(probs, texts, labels, strict_only=True):
    """Test existing strict invariants vs extended invariants."""
    P = probs.copy()
    _SPACED_ALLOWED = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    _SPACED_FORBIDDEN = np.array([l not in _SPACED_ALLOWED for l in labels])
    _NO_CURLY = np.array([l.startswith("claude-") or l.startswith("glm-") for l in labels])
    _NO_GEMINI = np.array([l.startswith("gemini-") for l in labels])
    _NO_STRAIGHT_DQ = np.array([
        l in {"gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "qwen3.8-max", "gemini-3.7-flash"}
        for l in labels
    ])
    _NO_CURLY_DQ = np.array([
        l.startswith("claude-") or l.startswith("glm-") or l in {"gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash"}
        for l in labels
    ])

    for i, t in enumerate(texts):
        if " \u2014 " in t:
            P[i, _SPACED_FORBIDDEN] = 0.0
        if any(c in t for c in ("\u2018", "\u2019", "\u201c", "\u201d")):
            P[i, _NO_CURLY] = 0.0
        if "\u2014" in t:
            P[i, _NO_GEMINI] = 0.0
        if not strict_only:
            if '"' in t:
                # Soft penalty (0.05x) instead of hard 0 for safety on unseen test!
                P[i, _NO_STRAIGHT_DQ] *= 0.05
            if "\u201c" in t or "\u201d" in t:
                P[i, _NO_CURLY_DQ] *= 0.05
        s = P[i].sum()
        if s > 0:
            P[i] /= s
    return P


def main():
    train, _ = load_data()
    data = np.load("artifacts/oof_models_v2.npz")
    y = data["y"]
    folds = data["folds"]
    model_names = [k for k in data.files if k not in ("y", "folds")]
    oofs = [np.clip(data[m], 1e-7, 1.0) for m in model_names]
    oofs = [o / o.sum(1, keepdims=True) for o in oofs]
    geo = np.exp(np.mean([np.log(o) for o in oofs], axis=0))
    geo /= geo.sum(1, keepdims=True)

    # Also compute stacking OOF
    X_meta = np.hstack([np.log(o) for o in oofs] + oofs)
    oof_stack = np.zeros_like(geo)
    for fold in range(5):
        tr, va = folds != fold, folds == fold
        sc = StandardScaler()
        m = LogisticRegression(C=0.001, max_iter=2000, random_state=42).fit(sc.fit_transform(X_meta[tr]), y[tr])
        oof_stack[va] = m.predict_proba(sc.transform(X_meta[va]))
    P_base = 0.5 * oof_stack + 0.5 * geo
    lp_base = np.log(np.clip(P_base, 1e-9, 1.0))

    print(f"Base Ensemble OOF BalAcc: {balanced_accuracy_score(y, P_base.argmax(1)):.5f}")

    # 1. Typographic invariants
    P_strict = apply_typographic_invariants(P_base, train["text"].tolist(), MODELS, strict_only=True)
    P_ext = apply_typographic_invariants(P_base, train["text"].tolist(), MODELS, strict_only=False)
    print(f"After Strict Typographic Invariants:   {balanced_accuracy_score(y, P_strict.argmax(1)):.5f}")
    print(f"After Extended Typographic Invariants: {balanced_accuracy_score(y, P_ext.argmax(1)):.5f}")

    # 2. Prompt-group clustering within each validation fold (realistic test clustering!)
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05)
    tfidf_groups = np.zeros(len(train), dtype=int)
    offset = 0
    for fold in range(5):
        va = np.where(folds == fold)[0]
        Xva = vec.fit_transform(train.iloc[va]["text"].values)
        g = capped_agglo((Xva @ Xva.T).toarray(), cap=18, thr=0.15)
        _, g_inv = np.unique(g, return_inverse=True)
        tfidf_groups[va] = g_inv + offset
        offset += g_inv.max() + 1

    # Check clustering quality
    true_p = train["prompt_id"].values
    for name, grps in [("TF-IDF Fold Clusters (thr=0.15)", tfidf_groups), ("Oracle Prompt IDs", pd.factorize(true_p)[0])]:
        print(f"\n--- Testing Post-Blend Group Refinement with {name} ---")
        for beta in [0.15, 0.30, 0.50, 0.75, 1.0]:
            lp_rep = group_repel_logp(np.log(np.clip(P_ext, 1e-9, 1.0)), grps, beta=beta, n_iters=4)
            print(f"  Soft Repel (beta={beta:.2f}): BalAcc={balanced_accuracy_score(y, lp_rep.argmax(1)):.5f}")
        for mix in [0.5, 1.0, 2.0, 5.0]:
            lp_hun = group_hungarian_blend(np.log(np.clip(P_ext, 1e-9, 1.0)), grps, mix=mix)
            print(f"  Hungarian Boost (mix={mix:.1f}): BalAcc={balanced_accuracy_score(y, lp_hun.argmax(1)):.5f}")


if __name__ == "__main__":
    main()
