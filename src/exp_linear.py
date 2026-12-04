import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB, ComplementNB
import lightgbm as lgb

from src.utils import load_data, get_folds, evaluate_oof, MODELS
from src.features import extract_stylometric_features, mask_content_words


def main():
    t0 = time.time()
    train, _ = load_data()
    folds = get_folds(train, n_splits=5, seed=42)
    y = train["target"].values
    n_classes = len(MODELS)

    print("Extracting stylometric features...")
    df_style = extract_stylometric_features(train["text"])
    X_style_all = df_style.values.astype(np.float32)

    print("Building syntax-masked texts...")
    masked_texts = train["text"].apply(mask_content_words)

    oof_logreg = np.zeros((len(train), n_classes), dtype=np.float64)
    oof_svc = np.zeros((len(train), n_classes), dtype=np.float64)
    oof_cnb = np.zeros((len(train), n_classes), dtype=np.float64)
    oof_lgb_style = np.zeros((len(train), n_classes), dtype=np.float64)

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        # 1. Word n-grams (case-sensitive, keeping punctuation)
        vec_word = TfidfVectorizer(
            ngram_range=(1, 3),
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b|[.,!?;:\u2014\u2013\-'\"\u2018\u2019\u201c\u201d()]",
            min_df=2,
            max_df=0.95,
            max_features=40000,
            sublinear_tf=True,
        )
        # 2. Char n-grams (captures punctuation, spacing, capitalization, morphology)
        vec_char = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 5),
            lowercase=False,
            min_df=3,
            max_df=0.98,
            max_features=80000,
            sublinear_tf=True,
        )
        # 3. Syntax-masked n-grams (pure structure & function words)
        vec_mask = TfidfVectorizer(
            ngram_range=(1, 4),
            lowercase=False,
            token_pattern=r"[^\s]+",
            min_df=3,
            max_features=30000,
            sublinear_tf=True,
        )

        X_tr_text = hstack([
            vec_word.fit_transform(train.iloc[tr_idx]["text"]),
            vec_char.fit_transform(train.iloc[tr_idx]["text"]),
            vec_mask.fit_transform(masked_texts.iloc[tr_idx]),
        ])
        X_va_text = hstack([
            vec_word.transform(train.iloc[va_idx]["text"]),
            vec_char.transform(train.iloc[va_idx]["text"]),
            vec_mask.transform(masked_texts.iloc[va_idx]),
        ])

        scaler = StandardScaler()
        X_tr_st = scaler.fit_transform(X_style_all[tr_idx])
        X_va_st = scaler.transform(X_style_all[va_idx])

        # Weight stylometric block gently so it doesn't overwhelm L2 norm
        X_tr_comb = hstack([X_tr_text, csr_matrix(X_tr_st * 0.05)])
        X_va_comb = hstack([X_va_text, csr_matrix(X_va_st * 0.05)])

        # LogReg
        clf_lr = LogisticRegression(C=4.0, max_iter=1500, random_state=42)
        clf_lr.fit(X_tr_comb, y[tr_idx])
        oof_logreg[va_idx] = clf_lr.predict_proba(X_va_comb)

        # Calibrated LinearSVC
        base_svc = LinearSVC(C=0.5, random_state=42, max_iter=3000)
        clf_svc = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
        clf_svc.fit(X_tr_comb, y[tr_idx])
        oof_svc[va_idx] = clf_svc.predict_proba(X_va_comb)

        # ComplementNB on pure text n-grams (non-negative)
        clf_cnb = ComplementNB(alpha=0.2)
        clf_cnb.fit(X_tr_text, y[tr_idx])
        # Convert log-probs / scores to softmax probs
        scores = clf_cnb.predict_log_proba(X_va_text)
        exp_s = np.exp(scores - scores.max(axis=1, keepdims=True))
        oof_cnb[va_idx] = exp_s / exp_s.sum(axis=1, keepdims=True)

        # LightGBM on pure stylometric features
        clf_lgb = lgb.LGBMClassifier(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        clf_lgb.fit(
            X_style_all[tr_idx], y[tr_idx],
            eval_set=[(X_style_all[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_style[va_idx] = clf_lgb.predict_proba(X_style_all[va_idx])

        print(f"Fold {fold} done ({time.time()-t0:.1f}s)")

    evaluate_oof(y, oof_logreg, "Enhanced TF-IDF+Style LogReg (C=4.0)")
    evaluate_oof(y, oof_svc, "Enhanced TF-IDF+Style Calibrated LinearSVC")
    evaluate_oof(y, oof_cnb, "Enhanced Text ComplementNB")
    evaluate_oof(y, oof_lgb_style, "Pure Stylometric LightGBM")

    # Quick blend check
    blend = 0.45 * oof_logreg + 0.35 * oof_svc + 0.20 * oof_lgb_style
    evaluate_oof(y, blend, "Quick Blend (LR + SVC + LGB_Style)")


if __name__ == "__main__":
    main()
