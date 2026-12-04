import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

from src.utils import load_data, MODELS


def simulate_logits_at_acc(y, target_acc=0.73, seed=42):
    """Simulate realistic calibrated 18-class log-probs at ~target_acc."""
    rng = np.random.default_rng(seed)
    n = len(y)
    # Use real oof_models_v2 structure blended with latent true signal to match ~0.73 acc
    d = np.load("artifacts/oof_models_v2.npz")
    ms = [k for k in d.files if k not in ("y", "folds")]
    geo = np.exp(np.mean([np.log(np.clip(d[m], 1e-7, 1.0)) for m in ms], axis=0))
    geo /= geo.sum(1, keepdims=True)
    base_lp = np.log(geo)

    one_hot = np.zeros_like(base_lp)
    one_hot[np.arange(n), y] = 1.0
    # Tune signal strength alpha so accuracy ~ target_acc
    for alpha in np.linspace(1.0, 5.0, 41):
        lp = base_lp + alpha * one_hot + rng.normal(0, 0.35, size=base_lp.shape)
        lp = lp - logsumexp(lp, axis=1, keepdims=True)
        acc = balanced_accuracy_score(y, lp.argmax(1))
        if acc >= target_acc:
            print(f"Simulated base BalAcc: {acc:.5f} (alpha={alpha:.2f})")
            return lp
    return lp


def corrupt_groups(groups, frac_merge=0.05, seed=0):
    """Simulate noisy clustering by randomly merging frac_merge of rows into other clusters."""
    rng = np.random.default_rng(seed)
    g = groups.copy()
    uniq = np.unique(g)
    n_corrupt = int(len(g) * frac_merge)
    idx = rng.choice(len(g), size=n_corrupt, replace=False)
    for i in idx:
        g[i] = rng.choice(uniq)
    return g


def group_hungarian_soft(logp, groups, mix=0.5, lo=2, hi=18, max_margin=99.0):
    """Conservative Hungarian boost: only boost Hungarian winner if original top1-top2 margin < max_margin."""
    out = logp.copy()
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    for g in np.flatnonzero((cnt >= lo) & (cnt <= hi)):
        idx = np.flatnonzero(inv == g)
        L = logp[idx]
        # Exact injective assignment maximizing total log-prob
        row_ind, col_ind = linear_sum_assignment(-L)
        for r, c in zip(row_ind, col_ind):
            s = np.sort(L[r])
            margin = s[-1] - s[-2]
            if margin < max_margin:
                out[idx[r], c] += mix
    return out


def group_exact_sinkhorn_marginals(logp, groups, mix=0.5, lo=2, hi=18):
    """Soft bipartite Sinkhorn (doubly-substochastic: row sums = 1, col sums <= 1) in log-space."""
    out = logp.copy()
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    for g in np.flatnonzero((cnt >= lo) & (cnt <= hi)):
        idx = np.flatnonzero(inv == g)
        L = logp[idx]
        n = len(idx)
        # Add (18 - n) slack rows or simply cap column sums at 1.0
        Q = np.exp(L - L.max(1, keepdims=True))
        Q /= Q.sum(1, keepdims=True)
        for _ in range(30):
            # Cap column sums at <= 1.0 (only scale down columns exceeding 1.0!)
            cs = Q.sum(0, keepdims=True)
            scale = np.where(cs > 1.0, 1.0 / np.clip(cs, 1e-12, None), 1.0)
            Q *= scale
            Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
        logQ = np.log(np.clip(Q, 1e-12, None))
        out[idx] = (1.0 - mix) * L + mix * logQ
    return out


def main():
    train, _ = load_data()
    y = train["target"].values
    true_g = pd.factorize(train["prompt_id"])[0]
    lp = simulate_logits_at_acc(y, target_acc=0.73)

    for noise in [0.0, 0.05, 0.10, 0.15]:
        grps = true_g if noise == 0.0 else corrupt_groups(true_g, frac_merge=noise)
        print(f"\n=== Cluster Noise = {noise:.0%} ===")
        for mix in [0.3, 0.6, 1.0, 1.5]:
            lp_h = group_hungarian_soft(lp, grps, mix=mix, max_margin=2.0)
            print(f"  Hungarian (mix={mix:.1f}, max_margin=2.0): {balanced_accuracy_score(y, lp_h.argmax(1)):.5f}")
        for mix in [0.25, 0.40, 0.60, 0.80]:
            lp_s = group_exact_sinkhorn_marginals(lp, grps, mix=mix)
            print(f"  Sub-Sinkhorn (mix={mix:.2f}):            {balanced_accuracy_score(y, lp_s.argmax(1)):.5f}")


if __name__ == "__main__":
    main()
