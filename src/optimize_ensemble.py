import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss

from src.utils import evaluate_oof, MODELS


def main():
    data = np.load("artifacts/oof_models.npz")
    y = data["y"]
    folds = data["folds"]
    model_names = [k for k in data.files if k not in ("y", "folds")]
    oofs = [np.clip(data[m], 1e-7, 1.0) for m in model_names]
    # Normalize each row to sum to 1
    oofs = [o / o.sum(axis=1, keepdims=True) for o in oofs]

    print("Base models:")
    for m, o in zip(model_names, oofs):
        evaluate_oof(y, o, name=m)

    # 1. Equal average
    eq_avg = np.mean(oofs, axis=0)
    evaluate_oof(y, eq_avg, name="Equal Prob Blend")

    # 2. Geometric mean (log-prob average)
    log_oofs = [np.log(o) for o in oofs]
    geo_raw = np.exp(np.mean(log_oofs, axis=0))
    geo_avg = geo_raw / geo_raw.sum(axis=1, keepdims=True)
    evaluate_oof(y, geo_avg, name="Equal LogProb (Geometric) Blend")

    # 3. CV-safe Nelder-Mead / Dirichlet LogLoss weight optimization
    def loss_fn(weights):
        w = np.maximum(weights, 0)
        if w.sum() == 0:
            return 10.0
        w = w / w.sum()
        blend = sum(wi * oi for wi, oi in zip(w, oofs))
        return log_loss(y, blend)

    res = minimize(loss_fn, np.ones(len(oofs)) / len(oofs), method="Nelder-Mead", options={"maxiter": 2000})
    w_opt = np.maximum(res.x, 0)
    w_opt /= w_opt.sum()
    print("\nLogLoss-optimal weights:")
    for m, wi in zip(model_names, w_opt):
        print(f"  {m:16s}: {wi:.4f}")
    opt_blend = sum(wi * oi for wi, oi in zip(w_opt, oofs))
    evaluate_oof(y, opt_blend, name="Weighted Prob Blend")

    # 4. Out-of-fold Meta-Learner (LogisticRegression on log-probs + probs)
    X_meta = np.hstack(log_oofs + oofs)
    for C in [0.005, 0.01, 0.02, 0.05, 0.1]:
        oof_meta = np.zeros_like(oofs[0])
        for fold in range(5):
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            meta = LogisticRegression(C=C, max_iter=1500, random_state=42)
            meta.fit(X_meta[tr_idx], y[tr_idx])
            oof_meta[va_idx] = meta.predict_proba(X_meta[va_idx])
        evaluate_oof(y, oof_meta, name=f"Stacking LogReg (C={C})")


if __name__ == "__main__":
    main()
