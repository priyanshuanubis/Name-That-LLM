# Name That LLM — Kaggle Competition Solution

Authorship attribution across **18 frontier language models** (OpenAI, Google, Anthropic, Qwen, ZAI, Moonshot AI) from short, unseen-prompt text passages (`40–250` words), evaluated on **Balanced Accuracy**.

---

## Repository Structure

```text
Name-That-LLM/
├── README.md
├── kaggle_submission.py          # Self-contained, offline CPU submission pipeline
├── ntl_improved_v2.ipynb         # Upgraded 2xT4 Kaggle GPU ensemble notebook (V2)
├── kaggle_push/
│   ├── kernel-metadata.json      # Pre-configured Kaggle CLI metadata (47 attached inputs)
│   └── ntl_improved_v2.ipynb     # Copy of V2 notebook for `kaggle kernels push`
├── kaggle_patch_cells/           # Individual modified cells for manual Kaggle Copy & Edit
│   ├── cell_07_pngy_residual.py
│   ├── cell_19_gsq_stage.py
│   ├── cell_22_fast_comp_stack.py
│   ├── cell_23_comp_runner.py
│   ├── cell_24_infer_runner.py
│   └── cell_33_post_processing.py
└── src/
    ├── eda.py                            # Stylometric & typographic EDA
    ├── utils.py                          # StratifiedGroupKFold (by prompt_id) & metrics
    ├── features.py                       # 456+ topic-invariant stylometric & masked syntax features
    ├── baseline.py                       # Word + Char TF-IDF + LogReg baseline
    ├── train_ensemble.py                 # 8-model diverse CV ensemble (Linear, MLP, LGB, CatBoost)
    ├── add_clean_linear.py               # Clean case-sensitive linear views
    ├── optimize_ensemble.py              # Blending & stacking optimization
    ├── optimize_ensemble_v2.py           # 12-model stacking & nested-CV calibration check
    ├── diag_views.py                     # Per-view regularization tuning & per-class recall
    ├── diag_invariants_and_residual.py   # Audit of strict & soft typographic invariants
    ├── test_residual_upgrade.py          # Within-family residual CV comparison
    ├── test_pngy_v2.py                   # Stylometric residual regularization tuning
    ├── test_postproc_cv.py               # Post-blend typographic & group-injective CV tests
    ├── sim_73_ablation.py                # Noisy-cluster Sub-Sinkhorn & Hungarian ablation
    └── build_improved_notebook.py        # Reproducible generator & AST checker for ntl_improved_v2.ipynb
```

---

## Key Insights & Stylometric Fingerprints

From `train.csv` (`2,699` passages across `150` unique `prompt_id`s):
- **Leak-free CV**: Because test prompts are unseen, all local validation uses 5-fold `StratifiedGroupKFold` grouped by `prompt_id`.
- **Em-dashes (`—`) & Spacing**:
  - Gemini models (`0.000–0.007`) and `qwen3.8-max` (`0.033`) almost never emit em-dashes, vs. `0.627–0.832` for Claude and GLM models.
  - Spaced em-dashes (`" — "`) appear only in `claude-opus-4-6`, `claude-opus-5`, `glm-5.3`, and `glm-5.3-flash` (`0` occurrences across the other 14 models).
- **Curly vs. Straight Quotes**:
  - Claude and GLM models have `0` curly quotes (`‘`, `’`, `“`, `”`) across all `1,049` training passages.
  - Straight double quotes (`"`) appear `0/600` times across `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, and `gpt-6-astra`, which consistently use typographic curly quotes.
- **Colons & Semicolons**: Gemini models use colons far less frequently (`0.167–0.227`) than GPT, GLM, Kimi, and Claude models (`0.420–0.773`).

---

## 1. Local CPU Pipeline (`kaggle_submission.py`)

A self-contained, zero-internet script requiring only standard tabular/NLP libraries (`scikit-learn`, `lightgbm`, `catboost`, `scipy`, `pandas`, `numpy`).

| Model / Stage | 5-Fold OOF Balanced Acc | OOF LogLoss |
| :--- | :---: | :---: |
| Baseline Word + Char TF-IDF + LogReg (`C=3.0`) | `0.33707` | `2.22215` |
| Pure Stylometric Features (`456` dims) + LogReg (`C=0.006`) | `0.33527` | `2.08375` |
| Clean Multi-View TF-IDF + Style + LogReg (`lr_all_clean`) | `0.36970` | `1.95883` |
| 8-Model Submission Ensemble (`kaggle_submission.py`) | `0.38672` | `1.82090` |
| Full 12-Model Ensemble (50/50 Stack `C=0.001` + GeoMean) | `0.40081` | `1.80643` |

Run locally:
```bash
python -u kaggle_submission.py
```

---

## 2. Upgraded Kaggle 2×T4 GPU Ensemble (`ntl_improved_v2.ipynb`)

Built on top of the `0.73` public ensemble (`ntl-when-the-ensemble-disagrees`), adding six verified improvements:

1. **Re-enabled Fast CPU Complementary Style Stack (`fast_comp_stack.py`)**: Runs prefit `ntl660_readout.complementary_style` (`stylegram` + 4 family gates) alongside a 457-feature stylometric (`LogReg` + `LightGBM` + `CatBoost`) and syntax-masked TF-IDF stack (`~60s` CPU, zero GPU usage).
2. **Deadline-Guarded Lightweight GPU Encoders**: Runs the 4 already-mounted 300M–400M encoders (`ultrabert-380m-ntl` 5-fold, `tokattn_debl23_final.pt`, `desklib-detector`, `electra-large-discriminator`) under a strict `660s` budget before `infer.py`, leaving full GPU headroom for `infer.py` and the GLM-5.3 / GLM-5.3-Flash likelihood stage (`V1`).
3. **Prompt-Centered GSQ 27B (`gsq_stage.py`)**: Blends the previously unused `centered_logits` with `plain_logits` (`0.75 / 0.25`) on `valid_centered` prompt-grouped rows.
4. **Fixed `pngy_residual.py`**: Removes the `""` empty-string bug in `MARKERS` and adds the `" — "` spaced em-dash marker.
5. **Synchronized `sibling_odds` & Soft Quote-Style Priors**: Keeps `P_final` synchronized with `sibling_odds` updates and adds soft `0.15×` Bayesian penalties for straight `"` and curly `“`/`”` quote invariants alongside strict typographic masks.
6. **Post-Blend High-Purity Prompt-Group Injective Refinement**: Reloads saved `Qwen3-Embedding-8B` embeddings (`/kaggle/temp/qgroups/group_emb.npy`), clusters at high cosine similarity (`thr=0.78`, `cap=18`), and applies doubly-substochastic **Sub-Sinkhorn (`mix=0.25`) + margin-gated Hungarian assignment (`mix=0.40`, `margin < 1.4`)** while preserving all strict typographic masks.

### Deploying to Kaggle
**Option A — Kaggle CLI (auto-attaches all 47 competition/dataset/notebook/model inputs):**
1. Update `"id"` in `kaggle_push/kernel-metadata.json` with your Kaggle username.
2. Run:
   ```bash
   kaggle kernels push -p kaggle_push
   ```

**Option B — Kaggle Web UI:**
1. Open the base `Name That LLM` notebook (`ntl-when-the-ensemble-disagrees`) on Kaggle and click **Copy & Edit** (ensure all 47 inputs are mounted in the right sidebar; do not use *File → Import Notebook*).
2. Replace Cells `7`, `19`, `22`, `23`, `24`, and `33` using the files in `kaggle_patch_cells/`.
3. Set **Accelerator → GPU T4 x2**, **Internet → Off**, and click **Save & Run All**.
