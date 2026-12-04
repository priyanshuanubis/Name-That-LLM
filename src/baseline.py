import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.utils import load_data, get_folds, evaluate_oof, MODELS


def main():
    train, test = load_data()
    folds = get_folds(train, n_splits=5, seed=42)
    y = train["target"].values
    n_classes = len(MODELS)

    oof_probs = np.zeros((len(train), n_classes), dtype=np.float64)

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        vec_word = TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b|[.,!?;:\u2014\u2013\-'\"()]",
            min_df=2,
            max_features=30000,
            sublinear_tf=True,
        )
        vec_char = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            lowercase=False,
            min_df=3,
            max_features=50000,
            sublinear_tf=True,
        )

        X_tr = hstack([
            vec_word.fit_transform(train.iloc[tr_idx]["text"]),
            vec_char.fit_transform(train.iloc[tr_idx]["text"]),
        ])
        X_va = hstack([
            vec_word.transform(train.iloc[va_idx]["text"]),
            vec_char.transform(train.iloc[va_idx]["text"]),
        ])

        clf = LogisticRegression(C=3.0, max_iter=1000, random_state=42)
        clf.fit(X_tr, y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X_va)

    evaluate_oof(y, oof_probs, name="Baseline Word+Char TF-IDF + LogReg (C=3.0)")


if __name__ == "__main__":
    main()
