import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score, log_loss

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


def load_data(data_dir="Data"):
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    train["target"] = train["model"].map(MODEL_TO_IDX)
    assert train["target"].isnull().sum() == 0, "Unknown model label found!"
    return train, test


def get_folds(train, n_splits=5, seed=42):
    """Deterministic StratifiedGroupKFold grouped by prompt_id."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(train), dtype=int)
    for fold, (_, val_idx) in enumerate(sgkf.split(train, train["target"], groups=train["prompt_id"])):
        folds[val_idx] = fold
    return folds


def evaluate_oof(y_true, oof_probs, name="Model"):
    preds = np.argmax(oof_probs, axis=1)
    bal_acc = balanced_accuracy_score(y_true, preds)
    acc = accuracy_score(y_true, preds)
    ll = log_loss(y_true, oof_probs)
    print(f"[{name}] OOF Balanced Acc: {bal_acc:.5f} | Acc: {acc:.5f} | LogLoss: {ll:.5f}")
    return bal_acc, ll
