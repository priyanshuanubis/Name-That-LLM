import time
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.utils import load_data, get_folds, evaluate_oof, MODELS
from src.features import extract_stylometric_features, mask_content_words


def main():
    t0 = time.time()
    train, _ = load_data()
    folds = get_folds(train, n_splits=5, seed=42)
    y = train["target"].values
    n_samples = len(train)
    n_classes = len(MODELS)

    df_style = extract_stylometric_features(train["text"])
    X_style_all = df_style.values.astype(np.float32)
    masked_texts = train["text"].apply(mask_content_words)

    oof_w_cs = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_c_cs = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_m = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_all_clean = np.zeros((n_samples, n_classes), dtype=np.float64)

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        vw = TfidfVectorizer(
            ngram_range=(1, 3), lowercase=False,
            token_pattern=r"(?u)\b\w+\b|[.,!?;:\u2014\u2013\-'\"\u2018\u2019\u201c\u201d()]",
            min_df=2, max_df=0.95, max_features=50000, sublinear_tf=True,
        )
        vc = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 6), lowercase=False,
            min_df=3, max_df=0.98, max_features=100000, sublinear_tf=True,
        )
        vm = TfidfVectorizer(
            ngram_range=(1, 4), lowercase=False, token_pattern=r"[^\s]+",
            min_df=3, max_features=40000, sublinear_tf=True,
        )

        Xw_tr = vw.fit_transform(train.iloc[tr_idx]["text"])
        Xw_va = vw.transform(train.iloc[va_idx]["text"])
        Xc_tr = vc.fit_transform(train.iloc[tr_idx]["text"])
        Xc_va = vc.transform(train.iloc[va_idx]["text"])
        Xm_tr = vm.fit_transform(masked_texts.iloc[tr_idx])
        Xm_va = vm.transform(masked_texts.iloc[va_idx])

        sc = StandardScaler()
        Xs_tr = sc.fit_transform(X_style_all[tr_idx])
        Xs_va = sc.transform(X_style_all[va_idx])

        Xall_tr = hstack([Xw_tr, Xc_tr, Xm_tr, csr_matrix(Xs_tr * 0.05)])
        Xall_va = hstack([Xw_va, Xc_va, Xm_va, csr_matrix(Xs_va * 0.05)])

        for Xtr, Xva, oof, C in [
            (Xw_tr, Xw_va, oof_w_cs, 4.0),
            (Xc_tr, Xc_va, oof_c_cs, 8.0),
            (Xm_tr, Xm_va, oof_m, 4.0),
            (Xall_tr, Xall_va, oof_all_clean, 4.0),
        ]:
            clf = LogisticRegression(C=C, max_iter=1500, random_state=42)
            clf.fit(Xtr, y[tr_idx])
            oof[va_idx] = clf.predict_proba(Xva)

    print(f"Done in {time.time()-t0:.1f}s")
    evaluate_oof(y, oof_w_cs, "lr_word_cs")
    evaluate_oof(y, oof_c_cs, "lr_char_cs")
    evaluate_oof(y, oof_m, "lr_mask")
    evaluate_oof(y, oof_all_clean, "lr_all_clean")

    old = np.load("artifacts/oof_models.npz")
    save_dict = {k: old[k] for k in old.files}
    save_dict["lr_word_cs"] = oof_w_cs
    save_dict["lr_char_cs"] = oof_c_cs
    save_dict["lr_mask"] = oof_m
    save_dict["lr_all_clean"] = oof_all_clean
    np.savez("artifacts/oof_models_v2.npz", **save_dict)
    print("Saved artifacts/oof_models_v2.npz")


if __name__ == "__main__":
    main()
