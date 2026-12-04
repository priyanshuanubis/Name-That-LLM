import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, log_loss

from src.utils import evaluate_oof, MODELS


def optimize_multipliers(probs, y_true, n_iters=3):
    """Coordinate-ascent class multipliers to maximize balanced accuracy."""
    n_classes = probs.shape[1]
    mult = np.ones(n_classes, dtype=np.float64)
    best_ba = balanced_accuracy_score(y_true, np.argmax(probs * mult, axis=1))
    grid = np.linspace(0.6, 1.5, 37)
    for _ in range(n_iters):
        for c in range(n_classes):
            best_g = mult[c]
            for g in grid:
                mult[c] = g
                ba = balanced_accuracy_score(y_true, np.argmax(probs * mult, axis=1))
                if ba > best_ba:
                    best_ba = ba
                    best_g = g
            mult[c] = best_g
    return mult


def main():
    data = np.load("artifacts/oof_models_v2.npz")
    y = data["y"]
    folds = data["folds"]
    model_names = [k for k in data.files if k not in ("y", "folds")]
    oofs = [np.clip(data[m], 1e-7, 1.0) for m in model_names]
    oofs = [o / o.sum(axis=1, keepdims=True) for o in oofs]
    log_oofs = [np.log(o) for o in oofs]

    print(f"Loaded {len(model_names)} models: {model_names}")
    for m, o in zip(model_names, oofs):
        evaluate_oof(y, o, name=m)

    # 1. Equal blends
    eq_avg = np.mean(oofs, axis=0)
    evaluate_oof(y, eq_avg, name="Equal Prob Blend (12 models)")

    geo_raw = np.exp(np.mean(log_oofs, axis=0))
    geo_avg = geo_raw / geo_raw.sum(axis=1, keepdims=True)
    evaluate_oof(y, geo_avg, name="Equal LogProb Blend (12 models)")

    # 2. Out-of-fold Stacking LogReg with StandardScaler
    X_meta = np.hstack(log_oofs + oofs)
    best_meta_oof = None
    best_meta_ba = -1
    best_C = None
    for C in [0.001, 0.002, 0.003, 0.005, 0.01, 0.02]:
        oof_meta = np.zeros_like(oofs[0])
        for fold in range(5):
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_meta[tr_idx])
            Xva = sc.transform(X_meta[va_idx])
            meta = LogisticRegression(C=C, max_iter=2000, random_state=42)
            meta.fit(Xtr, y[tr_idx])
            oof_meta[va_idx] = meta.predict_proba(Xva)
        ba, ll = evaluate_oof(y, oof_meta, name=f"Stacking Scaled LogReg (C={C})")
        if ba > best_meta_ba:
            best_meta_ba = ba
            best_meta_oof = oof_meta
            best_C = C

    # 3. Blend of Stacking LogReg + Geometric Mean
    for alpha in [0.3, 0.5, 0.7, 0.8]:
        comb = alpha * best_meta_oof + (1 - alpha) * geo_avg
        evaluate_oof(y, comb, name=f"Blend {alpha:.1f}*Stack(C={best_C}) + {1-alpha:.1f}*GeoAvg")

    # 4. Leak-free Nested CV test of class multipliers on best_meta_oof
    cal_preds = np.zeros(len(y), dtype=int)
    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        mult = optimize_multipliers(best_meta_oof[tr_idx], y[tr_idx], n_iters=2)
        cal_preds[va_idx] = np.argmax(best_meta_oof[va_idx] * mult, axis=1)
    cal_ba = balanced_accuracy_score(y, cal_preds)
    print(f"[Nested-CV Multiplier Calibrated Stack] OOF Balanced Acc: {cal_ba:.5f}")


if __name__ == "__main__":
    main()
