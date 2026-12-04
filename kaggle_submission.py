"""
Name That LLM - Kaggle Code Competition Submission Script
Self-contained, offline-ready pipeline (CPU/GPU compatible, no internet required).
"""

import os
import re
import math
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score, log_loss
import lightgbm as lgb
from catboost import CatBoostClassifier

MODELS = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
]
MODEL_TO_IDX = {m: i for i, m in enumerate(MODELS)}
IDX_TO_MODEL = {i: m for i, m in enumerate(MODELS)}

FUNCTION_WORDS = [
    "the", "a", "an", "and", "or", "but", "nor", "so", "yet", "for",
    "in", "on", "at", "by", "to", "from", "of", "with", "as", "into",
    "through", "during", "before", "after", "above", "below", "between",
    "under", "over", "without", "within", "along", "across", "beyond",
    "against", "toward", "towards", "upon", "around", "about", "among",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "that", "which", "who", "whom", "whose", "what", "where", "when", "why", "how",
    "this", "these", "those", "it", "its", "they", "them", "their", "theirs",
    "we", "us", "our", "ours", "you", "your", "yours", "he", "him", "his",
    "she", "her", "hers", "i", "me", "my", "mine", "one", "ones",
    "not", "no", "never", "neither", "nor", "none", "nothing", "nowhere",
    "if", "unless", "until", "while", "although", "though", "even", "because",
    "since", "whereas", "whether", "once", "than", "then", "there", "here",
    "all", "each", "every", "both", "few", "more", "most", "other", "another",
    "some", "any", "such", "only", "own", "same", "too", "very", "just",
    "also", "still", "already", "always", "often", "sometimes", "usually",
    "almost", "nearly", "quite", "rather", "somewhat", "perhaps", "maybe",
    "however", "moreover", "furthermore", "therefore", "thus", "hence",
    "instead", "meanwhile", "nevertheless", "nonetheless", "consequently",
    "indeed", "otherwise", "thereby", "wherein", "whereby",
]
FUNCTION_WORD_SET = set(FUNCTION_WORDS)

STYLE_MARKERS = [
    "merely", "simply", "precisely", "essentially", "fundamentally", "ultimately",
    "inherently", "paradoxically", "remarkably", "profoundly", "intricately",
    "quietly", "notably", "crucially", "importantly", "entirely", "wholly",
    "utterly", "deeply", "vastly", "sharply", "subtly", "vividly", "seamlessly",
    "effortlessly", "inevitably", "constantly", "continually", "gradually",
    "increasingly", "simultaneously", "respectively", "specifically", "particularly",
    "especially", "generally", "typically", "broadly", "largely", "mostly",
    "bespoke", "tapestry", "beacon", "delve", "landscape", "testament",
    "nuance", "nuanced", "intricate", "myriad", "plethora", "kaleidoscope",
    "symphony", "prism", "lens", "architecture", "framework", "paradigm",
    "interplay", "choreography", "ecosystem", "threshold", "anchor", "mirror",
    "echo", "echoes", "whisper", "whispers", "fracture", "woven", "weave",
    "unfold", "unfolds", "emerge", "emerges", "transform", "transforms",
    "illuminate", "illuminates", "underscore", "underscores", "reveal", "reveals",
    "suggest", "suggests", "demonstrate", "demonstrates", "illustrate", "illustrates",
    "act", "acts", "serve", "serves", "remain", "remains", "become", "becomes",
]

SENTENCE_STARTERS = [
    "the", "in", "this", "it", "when", "as", "for", "by", "but", "however",
    "yet", "while", "although", "rather", "instead", "here", "there", "a",
    "an", "every", "each", "to", "at", "from", "on", "with", "if", "even",
    "once", "because", "since", "these", "those", "they", "we", "one", "not",
]

SUFFIXES = (
    "ly", "tion", "sion", "ment", "ness", "ity", "ing", "ed",
    "ous", "ive", "al", "ic", "ize", "ise", "able", "ible",
)

RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
RE_WORD = re.compile(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*")
RE_HYPHEN_WORD = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")
RE_VOWEL_GROUP = re.compile(r"[aeiouyAEIOUY]+")
RE_CONTRACTION = re.compile(r"\b[A-Za-z]+['\u2019](?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE)
RE_UNCONTRACTED = re.compile(
    r"\b(?:do not|does not|did not|is not|are not|was not|were not|have not|has not|had not|will not|would not|can not|cannot|could not|should not|it is|that is|there is|they are|we are)\b",
    re.IGNORECASE,
)


def extract_stylometric_features(texts: pd.Series) -> pd.DataFrame:
    rows = []
    for text in texts:
        n_chars = max(len(text), 1)
        words_raw = text.split()
        words_alpha = RE_WORD.findall(text)
        n_words = max(len(words_alpha), 1)
        words_lower = [w.lower() for w in words_alpha]

        f = {}
        f["n_chars"] = len(text)
        f["n_words_ws"] = len(words_raw)
        f["n_words"] = len(words_alpha)
        f["avg_word_len"] = np.mean([len(w) for w in words_alpha]) if words_alpha else 0.0
        f["std_word_len"] = np.std([len(w) for w in words_alpha]) if words_alpha else 0.0
        f["max_word_len"] = max((len(w) for w in words_alpha), default=0)

        for L in range(1, 13):
            f[f"wlen_{L}_frac"] = sum(1 for w in words_alpha if len(w) == L) / n_words
        f["wlen_13p_frac"] = sum(1 for w in words_alpha if len(w) >= 13) / n_words

        n_alpha = sum(c.isalpha() for c in text)
        n_upper = sum(c.isupper() for c in text)
        n_digit = sum(c.isdigit() for c in text)
        n_space = sum(c.isspace() for c in text)
        n_punct = n_chars - n_alpha - n_digit - n_space

        f["alpha_ratio"] = n_alpha / n_chars
        f["upper_ratio"] = n_upper / n_chars
        f["upper_to_alpha"] = n_upper / max(n_alpha, 1)
        f["digit_ratio"] = n_digit / n_chars
        f["space_ratio"] = n_space / n_chars
        f["punct_ratio"] = n_punct / n_chars

        sents = [s.strip() for s in RE_SENT_SPLIT.split(text.strip()) if s.strip()]
        n_sents = max(len(sents), 1)
        f["n_sents"] = len(sents)

        punct_chars = {
            "comma": ",", "period": ".", "semicolon": ";", "colon": ":",
            "excl": "!", "quest": "?", "lparen": "(", "emdash": "\u2014",
            "endash": "\u2013", "hyphen": "-", "sq_straight": "'", "dq_straight": '"',
            "sq_curly_l": "\u2018", "sq_curly_r": "\u2019",
            "dq_curly_l": "\u201c", "dq_curly_r": "\u201d",
            "ellipsis_char": "\u2026", "asterisk": "*", "slash": "/",
        }
        for name, ch in punct_chars.items():
            cnt = text.count(ch)
            f[f"p_{name}_cnt"] = cnt
            f[f"p_{name}_per_100c"] = 100.0 * cnt / n_chars
            f[f"p_{name}_per_sent"] = cnt / n_sents

        spaced_em = text.count(" \u2014 ")
        unspaced_em = len(re.findall(r"\S\u2014\S", text))
        total_em = max(text.count("\u2014"), 1)
        f["spaced_emdash_cnt"] = spaced_em
        f["unspaced_emdash_cnt"] = unspaced_em
        f["spaced_emdash_frac"] = spaced_em / total_em
        f["unspaced_emdash_frac"] = unspaced_em / total_em

        n_curly = sum(text.count(c) for c in ("\u2018", "\u2019", "\u201c", "\u201d"))
        n_straight = text.count("'") + text.count('"')
        f["curly_quote_cnt"] = n_curly
        f["straight_quote_cnt"] = n_straight
        f["curly_quote_frac"] = n_curly / max(n_curly + n_straight, 1)

        f["comma_and_rate"] = len(re.findall(r",\s+and\b", text, re.I)) / n_sents
        f["no_comma_and_rate"] = len(re.findall(r"[^,]\s+and\b", text, re.I)) / n_sents
        f["oxford_comma_ratio"] = f["comma_and_rate"] / max(f["comma_and_rate"] + f["no_comma_and_rate"], 1e-6)
        f["comma_or_rate"] = len(re.findall(r",\s+or\b", text, re.I)) / n_sents
        f["comma_but_rate"] = len(re.findall(r",\s+but\b", text, re.I)) / n_sents
        f["comma_which_rate"] = len(re.findall(r",\s+which\b", text, re.I)) / n_sents
        f["comma_while_rate"] = len(re.findall(r",\s+while\b", text, re.I)) / n_sents
        f["comma_as_rate"] = len(re.findall(r",\s+as\b", text, re.I)) / n_sents
        f["colon_upper_rate"] = len(re.findall(r":\s+[A-Z]", text)) / n_sents
        f["colon_lower_rate"] = len(re.findall(r":\s+[a-z]", text)) / n_sents
        f["not_only_but"] = float(bool(re.search(r"\bnot\s+(?:only|just|merely|simply)\b.{1,80}\bbut\b", text, re.I)))
        f["rather_than_cnt"] = len(re.findall(r"\brather\s+than\b", text, re.I)) / n_sents
        f["instead_of_cnt"] = len(re.findall(r"\binstead\s+of\b", text, re.I)) / n_sents
        f["ellipsis_dots"] = text.count("...")
        f["hyphen_word_rate"] = len(RE_HYPHEN_WORD.findall(text)) / n_words
        f["contraction_rate"] = len(RE_CONTRACTION.findall(text)) / n_words
        f["uncontracted_rate"] = len(RE_UNCONTRACTED.findall(text)) / n_words

        sent_wlens = [max(len(s.split()), 1) for s in sents]
        sent_clens = [len(s) for s in sents]
        f["sent_wlen_mean"] = np.mean(sent_wlens)
        f["sent_wlen_std"] = np.std(sent_wlens)
        f["sent_wlen_cv"] = f["sent_wlen_std"] / max(f["sent_wlen_mean"], 1e-6)
        f["sent_wlen_min"] = min(sent_wlens)
        f["sent_wlen_max"] = max(sent_wlens)
        f["sent_wlen_range"] = f["sent_wlen_max"] - f["sent_wlen_min"]
        f["sent_clen_mean"] = np.mean(sent_clens)
        f["sent_clen_std"] = np.std(sent_clens)
        f["short_sent_frac"] = sum(1 for l in sent_wlens if l <= 10) / n_sents
        f["long_sent_frac"] = sum(1 for l in sent_wlens if l >= 25) / n_sents
        f["clause_per_sent"] = (text.count(",") + text.count(";") + text.count(":") + text.count("\u2014")) / n_sents

        starters = [RE_WORD.match(s).group(0).lower() for s in sents if RE_WORD.match(s)]
        starter_counts = Counter(starters)
        for sw in SENTENCE_STARTERS:
            f[f"sstart_{sw}"] = starter_counts[sw] / n_sents
        f["first_word_len"] = len(starters[0]) if starters else 0
        f["ends_with_period"] = float(text.rstrip().endswith("."))
        f["ends_with_quest"] = float(text.rstrip().endswith("?"))
        f["ends_with_excl"] = float(text.rstrip().endswith("!"))

        counts = Counter(words_lower)
        n_unique = len(counts)
        f["ttr"] = n_unique / n_words
        f["root_ttr"] = n_unique / math.sqrt(n_words)
        f["log_ttr"] = math.log(max(n_unique, 1)) / max(math.log(max(n_words, 2)), 1e-6)
        f["hapax_ratio"] = sum(1 for c in counts.values() if c == 1) / n_words
        f["dis_ratio"] = sum(1 for c in counts.values() if c == 2) / n_words

        syllables = sum(max(len(RE_VOWEL_GROUP.findall(w)), 1) for w in words_lower)
        f["syllables_per_word"] = syllables / n_words
        f["fk_grade"] = 0.39 * f["sent_wlen_mean"] + 11.8 * f["syllables_per_word"] - 15.59
        f["ari"] = 4.71 * (n_alpha / n_words) + 0.5 * f["sent_wlen_mean"] - 21.43

        for suf in SUFFIXES:
            f[f"suf_{suf}"] = sum(1 for w in words_lower if len(w) > len(suf) + 2 and w.endswith(suf)) / n_words
        for fw in FUNCTION_WORDS:
            f[f"fw_{fw}"] = 100.0 * counts[fw] / n_words
        f["fw_total_frac"] = sum(counts[fw] for fw in FUNCTION_WORDS) / n_words
        for sm in STYLE_MARKERS:
            f[f"sm_{sm}"] = 100.0 * counts[sm] / n_words

        rows.append(f)
    return pd.DataFrame(rows)


def mask_content_words(text: str) -> str:
    tokens = re.findall(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*|[^\w\s]", text)
    out = []
    for tok in tokens:
        if tok[0].isalpha():
            low = tok.lower()
            if low in FUNCTION_WORD_SET:
                out.append(tok)
            else:
                cap = "C" if tok[0].isupper() else "c"
                suf = ""
                for s in ("ing", "ed", "ly", "tion", "ment", "ness", "ity", "ous", "ive", "s"):
                    if low.endswith(s) and len(low) > len(s) + 2:
                        suf = "_" + s
                        break
                out.append(f"<{cap}{suf}>")
        else:
            out.append(tok)
    return " ".join(out)


def resolve_data_dir():
    kaggle_dir = "/kaggle/input/competitions/name-that-llm"
    if os.path.exists(f"{kaggle_dir}/train.csv"):
        return kaggle_dir
    return "Data"


def main():
    t0 = time.time()
    data_dir = resolve_data_dir()
    print(f"Using data directory: {data_dir}", flush=True)

    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    train["target"] = train["model"].map(MODEL_TO_IDX)
    y = train["target"].values
    n_classes = len(MODELS)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(len(train), dtype=int)
    for fold, (_, va_idx) in enumerate(sgkf.split(train, y, groups=train["prompt_id"])):
        folds[va_idx] = fold

    print("Extracting stylometric & masked syntax features...", flush=True)
    X_style_tr_all = extract_stylometric_features(train["text"]).values.astype(np.float32)
    X_style_te_all = extract_stylometric_features(test["text"]).values.astype(np.float32)
    masked_tr_all = train["text"].apply(mask_content_words)
    masked_te_all = test["text"].apply(mask_content_words)

    model_names = [
        "lr_word_cs", "lr_char_cs", "lr_mask", "lr_style",
        "lr_all_clean", "mlp_svd_style", "lgb_style_svd", "cat_style_svd",
    ]
    oofs = {m: np.zeros((len(train), n_classes), dtype=np.float64) for m in model_names}
    preds_te = {m: np.zeros((len(test), n_classes), dtype=np.float64) for m in model_names}

    for fold in range(5):
        ft0 = time.time()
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
        Xw_te = vw.transform(test["text"])

        Xc_tr = vc.fit_transform(train.iloc[tr_idx]["text"])
        Xc_va = vc.transform(train.iloc[va_idx]["text"])
        Xc_te = vc.transform(test["text"])

        Xm_tr = vm.fit_transform(masked_tr_all.iloc[tr_idx])
        Xm_va = vm.transform(masked_tr_all.iloc[va_idx])
        Xm_te = vm.transform(masked_te_all)

        sc = StandardScaler()
        Xs_tr = sc.fit_transform(X_style_tr_all[tr_idx])
        Xs_va = sc.transform(X_style_tr_all[va_idx])
        Xs_te = sc.transform(X_style_te_all)

        Xall_tr = hstack([Xw_tr, Xc_tr, Xm_tr, csr_matrix(Xs_tr * 0.05)])
        Xall_va = hstack([Xw_va, Xc_va, Xm_va, csr_matrix(Xs_va * 0.05)])
        Xall_te = hstack([Xw_te, Xc_te, Xm_te, csr_matrix(Xs_te * 0.05)])

        for name, Xtr, Xva, Xte, C in [
            ("lr_word_cs", Xw_tr, Xw_va, Xw_te, 4.0),
            ("lr_char_cs", Xc_tr, Xc_va, Xc_te, 8.0),
            ("lr_mask", Xm_tr, Xm_va, Xm_te, 4.0),
            ("lr_style", Xs_tr, Xs_va, Xs_te, 0.006),
            ("lr_all_clean", Xall_tr, Xall_va, Xall_te, 4.0),
        ]:
            clf = LogisticRegression(C=C, max_iter=1500, random_state=42)
            clf.fit(Xtr, y[tr_idx])
            oofs[name][va_idx] = clf.predict_proba(Xva)
            preds_te[name] += clf.predict_proba(Xte) / 5.0

        svd = TruncatedSVD(n_components=120, random_state=42 + fold)
        Xsvd_tr = svd.fit_transform(hstack([Xw_tr, Xc_tr, Xm_tr]))
        Xsvd_va = svd.transform(hstack([Xw_va, Xc_va, Xm_va]))
        Xsvd_te = svd.transform(hstack([Xw_te, Xc_te, Xm_te]))

        svd_sc = StandardScaler()
        Xdense_tr = np.hstack([Xs_tr, svd_sc.fit_transform(Xsvd_tr) * 0.5])
        Xdense_va = np.hstack([Xs_va, svd_sc.transform(Xsvd_va) * 0.5])
        Xdense_te = np.hstack([Xs_te, svd_sc.transform(Xsvd_te) * 0.5])

        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128), alpha=2.0, learning_rate_init=1e-3,
            max_iter=200, early_stopping=True, validation_fraction=0.12,
            n_iter_no_change=15, random_state=42 + fold,
        )
        mlp.fit(Xdense_tr, y[tr_idx])
        oofs["mlp_svd_style"][va_idx] = mlp.predict_proba(Xdense_va)
        preds_te["mlp_svd_style"] += mlp.predict_proba(Xdense_te) / 5.0

        Xtree_tr = np.hstack([X_style_tr_all[tr_idx], Xsvd_tr])
        Xtree_va = np.hstack([X_style_tr_all[va_idx], Xsvd_va])
        Xtree_te = np.hstack([X_style_te_all, Xsvd_te])

        lgbm = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.03, num_leaves=15,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.4,
            reg_alpha=1.0, reg_lambda=3.0, random_state=42 + fold,
            n_jobs=-1, verbose=-1,
        )
        lgbm.fit(
            Xtree_tr, y[tr_idx], eval_set=[(Xtree_va, y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oofs["lgb_style_svd"][va_idx] = lgbm.predict_proba(Xtree_va)
        preds_te["lgb_style_svd"] += lgbm.predict_proba(Xtree_te) / 5.0

        cat = CatBoostClassifier(
            iterations=450, learning_rate=0.08, depth=4, rsm=0.3,
            l2_leaf_reg=5.0, random_seed=42 + fold, verbose=0, thread_count=-1,
        )
        cat.fit(Xtree_tr, y[tr_idx], eval_set=(Xtree_va, y[va_idx]), early_stopping_rounds=40, verbose=False)
        oofs["cat_style_svd"][va_idx] = cat.predict_proba(Xtree_va)
        preds_te["cat_style_svd"] += cat.predict_proba(Xtree_te) / 5.0

        print(f"Fold {fold} finished in {time.time()-ft0:.1f}s (total {time.time()-t0:.1f}s)", flush=True)

    # Stacking + Geometric Mean Blend
    oof_list = [np.clip(oofs[m], 1e-7, 1.0) for m in model_names]
    oof_list = [o / o.sum(axis=1, keepdims=True) for o in oof_list]
    te_list = [np.clip(preds_te[m], 1e-7, 1.0) for m in model_names]
    te_list = [o / o.sum(axis=1, keepdims=True) for o in te_list]

    X_meta_oof = np.hstack([np.log(o) for o in oof_list] + oof_list)
    X_meta_te = np.hstack([np.log(o) for o in te_list] + te_list)

    oof_stack = np.zeros((len(train), n_classes), dtype=np.float64)
    te_stack = np.zeros((len(test), n_classes), dtype=np.float64)
    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]
        sc_m = StandardScaler()
        meta = LogisticRegression(C=0.001, max_iter=2000, random_state=42)
        meta.fit(sc_m.fit_transform(X_meta_oof[tr_idx]), y[tr_idx])
        oof_stack[va_idx] = meta.predict_proba(sc_m.transform(X_meta_oof[va_idx]))
        te_stack += meta.predict_proba(sc_m.transform(X_meta_te)) / 5.0

    geo_oof = np.exp(np.mean([np.log(o) for o in oof_list], axis=0))
    geo_oof /= geo_oof.sum(axis=1, keepdims=True)
    geo_te = np.exp(np.mean([np.log(o) for o in te_list], axis=0))
    geo_te /= geo_te.sum(axis=1, keepdims=True)

    final_oof = 0.5 * oof_stack + 0.5 * geo_oof
    final_te = 0.5 * te_stack + 0.5 * geo_te

    bal_acc = balanced_accuracy_score(y, np.argmax(final_oof, axis=1))
    acc = accuracy_score(y, np.argmax(final_oof, axis=1))
    ll = log_loss(y, final_oof)
    print(f"\n[Final Ensemble] OOF Balanced Acc: {bal_acc:.5f} | Acc: {acc:.5f} | LogLoss: {ll:.5f}")

    pred_labels = [IDX_TO_MODEL[i] for i in np.argmax(final_te, axis=1)]
    sub = pd.DataFrame({"id": test["id"], "model": pred_labels})
    sub.to_parquet("submission.parquet", index=False)

    # Validation checks
    assert list(sub.columns) == ["id", "model"]
    assert len(sub) == len(test)
    assert sub["id"].nunique() == len(test)
    assert sub.isnull().sum().sum() == 0
    assert set(sub["model"]).issubset(set(MODELS))
    print("Successfully wrote and validated submission.parquet:")
    print(sub.head())


if __name__ == "__main__":
    main()
