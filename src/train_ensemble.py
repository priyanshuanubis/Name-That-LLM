import os
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import lightgbm as lgb
from catboost import CatBoostClassifier

from src.utils import load_data, get_folds, evaluate_oof, MODELS
from src.features import (
    extract_stylometric_features,
    mask_content_words,
    extract_punct_sequence,
    extract_sentence_edges,
)


def main():
    t0 = time.time()
    os.makedirs("artifacts", exist_ok=True)
    train, _ = load_data()
    folds = get_folds(train, n_splits=5, seed=42)
    y = train["target"].values
    n_samples = len(train)
    n_classes = len(MODELS)

    print("Extracting stylometric & structural representations...")
    df_style = extract_stylometric_features(train["text"])
    X_style_all = df_style.values.astype(np.float32)
    masked_texts = train["text"].apply(mask_content_words)
    punct_seqs = train["text"].apply(extract_punct_sequence)
    sent_edges = train["text"].apply(extract_sentence_edges)
    print(f"Feature extraction done in {time.time()-t0:.1f}s. Style shape: {X_style_all.shape}")

    model_names = [
        "lr_word", "lr_char", "lr_struct", "lr_style",
        "lr_all", "mlp_svd_style", "lgb_style_svd", "cat_style_svd",
    ]
    oofs = {m: np.zeros((n_samples, n_classes), dtype=np.float64) for m in model_names}

    for fold in range(5):
        ft0 = time.time()
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        # Vectorizers fit strictly on tr_idx
        vw_cs = TfidfVectorizer(
            ngram_range=(1, 3), lowercase=False,
            token_pattern=r"(?u)\b\w+\b|[.,!?;:\u2014\u2013\-'\"\u2018\u2019\u201c\u201d()]",
            min_df=2, max_df=0.95, max_features=50000, sublinear_tf=True,
        )
        vw_lc = TfidfVectorizer(
            ngram_range=(1, 2), lowercase=True,
            min_df=2, max_df=0.90, max_features=30000, sublinear_tf=True,
        )
        vc = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 6), lowercase=False,
            min_df=3, max_df=0.98, max_features=100000, sublinear_tf=True,
        )
        vc_wb = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 6), lowercase=False,
            min_df=3, max_features=60000, sublinear_tf=True,
        )
        vm = TfidfVectorizer(
            ngram_range=(1, 4), lowercase=False, token_pattern=r"[^\s]+",
            min_df=3, max_features=40000, sublinear_tf=True,
        )
        vp = TfidfVectorizer(
            ngram_range=(1, 5), lowercase=False, token_pattern=r"[^\s]+",
            min_df=3, max_features=15000, sublinear_tf=True,
        )
        ve = TfidfVectorizer(
            ngram_range=(1, 2), lowercase=False, token_pattern=r"[^\s]+",
            min_df=2, max_features=15000, sublinear_tf=True,
        )

        Xw_tr = hstack([vw_cs.fit_transform(train.iloc[tr_idx]["text"]),
                        vw_lc.fit_transform(train.iloc[tr_idx]["text"])])
        Xw_va = hstack([vw_cs.transform(train.iloc[va_idx]["text"]),
                        vw_lc.transform(train.iloc[va_idx]["text"])])

        Xc_tr = hstack([vc.fit_transform(train.iloc[tr_idx]["text"]),
                        vc_wb.fit_transform(train.iloc[tr_idx]["text"])])
        Xc_va = hstack([vc.transform(train.iloc[va_idx]["text"]),
                        vc_wb.transform(train.iloc[va_idx]["text"])])

        Xs_tr_txt = hstack([
            vm.fit_transform(masked_texts.iloc[tr_idx]),
            vp.fit_transform(punct_seqs.iloc[tr_idx]),
            ve.fit_transform(sent_edges.iloc[tr_idx]),
        ])
        Xs_va_txt = hstack([
            vm.transform(masked_texts.iloc[va_idx]),
            vp.transform(punct_seqs.iloc[va_idx]),
            ve.transform(sent_edges.iloc[va_idx]),
        ])

        scaler = StandardScaler()
        Xst_tr = scaler.fit_transform(X_style_all[tr_idx])
        Xst_va = scaler.transform(X_style_all[va_idx])

        Xall_tr = hstack([Xw_tr, Xc_tr, Xs_tr_txt, csr_matrix(Xst_tr * 0.05)])
        Xall_va = hstack([Xw_va, Xc_va, Xs_va_txt, csr_matrix(Xst_va * 0.05)])

        # M1: lr_word
        clf = LogisticRegression(C=5.0, max_iter=1500, random_state=42)
        clf.fit(Xw_tr, y[tr_idx])
        oofs["lr_word"][va_idx] = clf.predict_proba(Xw_va)

        # M2: lr_char
        clf = LogisticRegression(C=6.0, max_iter=1500, random_state=42)
        clf.fit(Xc_tr, y[tr_idx])
        oofs["lr_char"][va_idx] = clf.predict_proba(Xc_va)

        # M3: lr_struct
        clf = LogisticRegression(C=3.0, max_iter=1500, random_state=42)
        clf.fit(Xs_tr_txt, y[tr_idx])
        oofs["lr_struct"][va_idx] = clf.predict_proba(Xs_va_txt)

        # M4: lr_style
        clf = LogisticRegression(C=0.006, max_iter=1500, random_state=42)
        clf.fit(Xst_tr, y[tr_idx])
        oofs["lr_style"][va_idx] = clf.predict_proba(Xst_va)

        # M5: lr_all
        clf = LogisticRegression(C=4.0, max_iter=1500, random_state=42)
        clf.fit(Xall_tr, y[tr_idx])
        oofs["lr_all"][va_idx] = clf.predict_proba(Xall_va)

        # SVD for dense non-linear models (MLP, LightGBM, CatBoost)
        svd = TruncatedSVD(n_components=120, random_state=42 + fold)
        Xsvd_tr = svd.fit_transform(hstack([Xw_tr, Xc_tr, Xs_tr_txt]))
        Xsvd_va = svd.transform(hstack([Xw_va, Xc_va, Xs_va_txt]))

        svd_sc = StandardScaler()
        Xsvd_tr_sc = svd_sc.fit_transform(Xsvd_tr)
        Xsvd_va_sc = svd_sc.transform(Xsvd_va)

        Xdense_tr = np.hstack([Xst_tr, Xsvd_tr_sc * 0.5])
        Xdense_va = np.hstack([Xst_va, Xsvd_va_sc * 0.5])

        # M6: MLPClassifier
        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=2.0,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=15,
            random_state=42 + fold,
        )
        mlp.fit(Xdense_tr, y[tr_idx])
        oofs["mlp_svd_style"][va_idx] = mlp.predict_proba(Xdense_va)

        # Raw style + unscaled SVD for tree models
        Xtree_tr = np.hstack([X_style_all[tr_idx], Xsvd_tr])
        Xtree_va = np.hstack([X_style_all[va_idx], Xsvd_va])

        # M7: LightGBM
        lgbm = lgb.LGBMClassifier(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.4,
            reg_alpha=1.0,
            reg_lambda=3.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(
            Xtree_tr, y[tr_idx],
            eval_set=[(Xtree_va, y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oofs["lgb_style_svd"][va_idx] = lgbm.predict_proba(Xtree_va)

        # M8: Fast CatBoost
        cat = CatBoostClassifier(
            iterations=450,
            learning_rate=0.08,
            depth=4,
            rsm=0.3,
            l2_leaf_reg=5.0,
            random_seed=42 + fold,
            verbose=0,
            thread_count=-1,
        )
        cat.fit(Xtree_tr, y[tr_idx], eval_set=(Xtree_va, y[va_idx]), early_stopping_rounds=40, verbose=False)
        oofs["cat_style_svd"][va_idx] = cat.predict_proba(Xtree_va)

        print(f"Fold {fold} finished in {time.time()-ft0:.1f}s (total {time.time()-t0:.1f}s)", flush=True)

    print("\n=== OOF Results ===")
    for m in model_names:
        evaluate_oof(y, oofs[m], name=m)

    np.savez("artifacts/oof_models.npz", y=y, folds=folds, **oofs)
    print("Saved artifacts/oof_models.npz")


if __name__ == "__main__":
    main()
