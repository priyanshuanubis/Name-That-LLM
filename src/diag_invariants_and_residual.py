import re
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

from src.utils import load_data, get_folds, MODELS


def check_typographic_invariants(train):
    print("=== Typographic & Structural Invariants on train.csv (2699 rows) ===")
    checks = {
        "has_em_dash (—)": lambda t: "\u2014" in t,
        "has_spaced_em_dash ( — )": lambda t: " \u2014 " in t,
        "has_unspaced_em_dash (\\S—\\S)": lambda t: bool(re.search(r"\S\u2014\S", t)),
        "has_en_dash (–)": lambda t: "\u2013" in t,
        "has_spaced_en_dash ( – )": lambda t: " \u2013 " in t,
        "has_double_hyphen (--)": lambda t: "--" in t,
        "has_any_curly_quote": lambda t: any(c in t for c in ("\u2018", "\u2019", "\u201c", "\u201d")),
        "has_curly_single_r (’)": lambda t: "\u2019" in t,
        "has_curly_double (”/“)": lambda t: ("\u201c" in t or "\u201d" in t),
        "has_straight_single (')": lambda t: "'" in t,
        "has_straight_double (\")": lambda t: '"' in t,
        "has_ellipsis_char (…)": lambda t: "\u2026" in t,
        "has_three_dots (...)": lambda t: "..." in t,
        "has_parens (": lambda t: "(" in t,
        "has_brackets [": lambda t: "[" in t,
        "has_asterisk *": lambda t: "*" in t,
        "has_slash /": lambda t: "/" in t,
        "has_semicolon ;": lambda t: ";" in t,
        "has_colon :": lambda t: ":" in t,
        "has_question ?": lambda t: "?" in t,
        "has_excl !": lambda t: "!" in t,
        "has_non_ascii": lambda t: any(ord(c) > 127 for c in t),
    }

    labels = sorted(train["model"].unique())
    rows = []
    for m in labels:
        sub = train[train["model"] == m]["text"]
        r = {"model": m, "n": len(sub)}
        for name, fn in checks.items():
            r[name] = int(sub.apply(fn).sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 260)
    print(df.to_string(index=False))

    print("\n=== Zero-count (Strict Invariant) Candidates ===")
    for name in checks:
        zeros = df[df[name] == 0]["model"].tolist()
        if zeros:
            total_hits = df[name].sum()
            print(f"  {name:32s} (total={total_hits:4d}) | ZERO in {len(zeros):2d} models: {zeros}")


if __name__ == "__main__":
    train, _ = load_data()
    check_typographic_invariants(train)
