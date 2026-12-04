import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix

from src.utils import load_data, get_folds, MODELS
from src.features import extract_stylometric_features, mask_content_words


def eval_view(X_blocks, y, folds, C_list=(0.5, 1.0, 2.0, 4.0, 8.0), name="View"):
    best_ba = -1
    best_c = None
    best_oof = None
    for C in C_list:
        oof = np.zeros((len(y), len(MODELS)), dtype=np.float64)
        for fold in range(5):
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            X_tr = X_blocks[fold][0]
            X_va = X_blocks[fold][1]
            clf = LogisticRegression(C=C, max_iter=1500, random_state=42)
            clf.fit(X_tr, y[tr_idx])
            oof[va_idx] = clf.predict_proba(X_va)
        ba = balanced_accuracy_score(y, np.argmax(oof, axis=1))
        print(f"  [{name}] C={C}: BalAcc={ba:.5f}")
        if ba > best_ba:
            best_ba = ba
            best_c = C
            best_oof = oof
    return best_ba, best_c, best_oof


def main():
    train, _ = load_data()
    folds = get_folds(train, n_splits=5, seed=42)
    y = train["target"].values

    df_style = extract_stylometric_features(train["text"])
    X_style_all = df_style.values.astype(np.float32)
    masked_texts = train["text"].apply(mask_content_words)

    blocks_word, blocks_char, blocks_mask, blocks_style, blocks_all = [], [], [], [], []
    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        vw = TfidfVectorizer(ngram_range=(1, 3), lowercase=False,
                             token_pattern=r"(?u)\b\w+\b|[.,!?;:\u2014\u2013\-'\"\u2018\u2019\u201c\u201d()]",
                             min_df=2, max_df=0.95, max_features=50000, sublinear_tf=True)
        vc = TfidfVectorizer(analyzer="char", ngram_range=(1, 6), lowercase=False,
                             min_df=3, max_df=0.98, max_features=100000, sublinear_tf=True)
        vm = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r"[^\s]+",
                             min_df=3, max_features=40000, sublinear_tf=True)

        Xw_tr = vw.fit_transform(train.iloc[tr_idx]["text"])
        Xw_va = vw.transform(train.iloc[va_idx]["text"])
        Xc_tr = vc.fit_transform(train.iloc[tr_idx]["text"])
        Xc_va = vc.transform(train.iloc[va_idx]["text"])
        Xm_tr = vm.fit_transform(masked_texts.iloc[tr_idx])
        Xm_va = vm.transform(masked_texts.iloc[va_idx])

        sc = StandardScaler()
        Xs_tr = sc.fit_transform(X_style_all[tr_idx])
        Xs_va = sc.transform(X_style_all[va_idx])

        blocks_word.append((Xw_tr, Xw_va))
        blocks_char.append((Xc_tr, Xc_va))
        blocks_mask.append((Xm_tr, Xm_va))
        blocks_style.append((Xs_tr, Xs_va))
        blocks_all.append((
            hstack([Xw_tr, Xc_tr, Xm_tr, csr_matrix(Xs_tr * 0.05)]),
            hstack([Xw_va, Xc_va, Xm_va, csr_matrix(Xs_va * 0.05)]),
        ))

    print("Tuning per-view LogReg:")
    _, _, oof_w = eval_view(blocks_word, y, folds, C_list=(1.0, 2.0, 4.0, 8.0), name="Word(1-3)")
    _, _, oof_c = eval_view(blocks_char, y, folds, C_list=(1.0, 2.0, 4.0, 8.0), name="Char(1-6)")
    _, _, oof_m = eval_view(blocks_mask, y, folds, C_list=(0.5, 1.0, 2.0, 4.0), name="Mask(1-4)")
    _, _, oof_s = eval_view(blocks_style, y, folds, C_list=(0.01, 0.03, 0.1, 0.3), name="Style")
    _, _, oof_a = eval_view(blocks_all, y, folds, C_list=(2.0, 4.0, 8.0), name="AllCombined")

    blend = 0.25 * oof_w + 0.35 * oof_c + 0.15 * oof_m + 0.10 * oof_s + 0.15 * oof_a
    ba_blend = balanced_accuracy_score(y, np.argmax(blend, axis=1))
    print(f"\nWeighted View Blend BalAcc: {ba_blend:.5f}")

    preds = np.argmax(blend, axis=1)
    print("\nPer-class Recall:")
    for i, m in enumerate(MODELS):
        mask = (y == i)
        rec = (preds[mask] == i).mean()
        print(f"  {m:24s}: {rec:.3f}")


if __name__ == "__main__":
    main()
