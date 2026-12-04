import re
import numpy as np
import pandas as pd


def main():
    train = pd.read_csv("Data/train.csv")
    test = pd.read_csv("Data/test.csv")

    print(f"Train shape: {train.shape}, Test shape: {test.shape}")
    print(f"Unique prompts: {train['prompt_id'].nunique()}")
    print(f"Unique models: {train['model'].nunique()}")

    # Check text formatting patterns
    patterns = {
        "has_newline": r"\n",
        "has_double_newline": r"\n\n",
        "has_em_dash": "\u2014",
        "has_en_dash": "\u2013",
        "has_double_hyphen": r"--",
        "has_semicolon": r";",
        "has_colon": r":",
        "has_parens": r"\(",
        "has_curly_quote": "[\u2018\u2019\u201c\u201d]",
        "has_straight_quote": r"['\"]",
        "has_bold_md": r"\*\*[^*]+\*\*",
        "has_italic_md": r"\*[^*]+\*",
        "has_backtick": r"`",
        "has_digit": r"\d",
    }

    stats = []
    for model, grp in train.groupby("model"):
        row = {
            "model": model,
            "n": len(grp),
            "avg_chars": grp["text"].str.len().mean(),
            "avg_words": grp["text"].str.split().str.len().mean(),
            "std_words": grp["text"].str.split().str.len().std(),
        }
        for name, pat in patterns.items():
            row[name] = grp["text"].str.contains(pat, regex=True).mean()
        stats.append(row)

    df_stats = pd.DataFrame(stats).sort_values("model")
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 200)
    print("\nPer-model stylistic stats (mean or proportion):")
    print(df_stats.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
