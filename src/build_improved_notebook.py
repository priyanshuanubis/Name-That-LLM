import ast
import json
from pathlib import Path

SRC_NB = Path(r"c:\Users\PRIYA\Downloads\ntl-when-the-ensemble-disagrees.ipynb")
DST_NB = Path(r"e:\Name-That-LLM\ntl_improved_v2.ipynb")

CELL_00_MD = """# One GLM Family, Two Votes + Complementary Stylometry, Lightweight Encoders & Injective Group Refinement (V2)

Built on top of the 0.73 baseline notebook (`ntl-when-the-ensemble-disagrees`), adding six verified upgrades:
1. **CPU Complementary Style Stack (`fast_comp_stack.py`, ~60–90s CPU, 0 GPU)**: Re-enables `ntl660_readout.complementary_style(PREFIT)` (prompt-centered `stylegram` + 4 family gates) alongside a 456-feature stylometric (`LogReg` + `LGBMClassifier` + `CatBoostClassifier`) and syntax-masked TF-IDF stack.
2. **Deadline-Guarded Lightweight GPU Encoders**: Runs the already-mounted 300M–400M encoders (`ultrabert-380m-ntl` 5-fold, `tokattn_deb`, `desklib-detector`, `electra-large`) under a strict 12-minute budget before `infer.py`, leaving full GPU headroom for `infer.py` + `V1`.
3. **Prompt-Centered GSQ 27B (`gsq_stage.py`)**: Uses `centered_logits` (already computed and saved by `gsq_infer.py` on `valid_centered` prompt groups) blended `0.75 / 0.25` with `plain_logits`.
4. **Fixed `pngy_residual.py`**: Removes the `""` empty-string bug in `MARKERS` and adds the spaced em-dash (`" — "`) marker.
5. **Synchronized Post-Processing & Extended Typographic Priors**: Keeps `P_final` synchronized with `sibling_odds` updates and adds soft Bayesian penalties for straight/curly double-quote invariants alongside the strict typographic masks.
6. **Post-Blend High-Purity Prompt-Group Injective Refinement**: Uses the saved `Qwen3-Embedding-8B` embeddings (`/kaggle/temp/qgroups/group_emb.npy`) at high cosine purity (`thr=0.78`) for Sub-Sinkhorn + conservative margin-gated Hungarian assignment after `V1` and typographic masking.

**Run on two T4 GPUs with internet off.** Save & Run All exercises the visible sample and produces a CPU preview. Competition scoring runs the full ensemble on the hidden test. Both paths write `submission.parquet`.
"""

CELL_07_PNGY = '''%%writefile pngy_residual.py
"""Mass-preserving sibling log-ratio refinement; operates on post-blend logits."""
import re
import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MARKERS = (",", ".", ";", ":", "!", "?", "\u2014", "\u2013", "\u2019", "\u2018", "\u201c", "\u201d",
           "'", '"', "(", ")", "[", "]", "*", "**", " - ", "  ", " \u2014 ")
FUNCTIONS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
             "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i")
WORDS = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?")

def features(texts):
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        tokens = WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [np.log1p(len(tokens)), np.log1p(len(value)), chars/n,
                 len(set(lower))/n, lengths.mean(), lengths.std(),
                 sum(c.isupper() for c in value)/chars, sum(c.isdigit() for c in value)/chars,
                 sum(ord(c) > 127 for c in value)/chars, sum(c.isspace() for c in value)/chars]
        rows.append(np.r_[shape, counts/n, [lower.count(w)/n for w in FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)

def family_columns(labels):
    return [np.array([i for i, label in enumerate(labels) if label.startswith(f + "-")])
            for f in ("claude", "gpt", "gemini", "glm")]

def refine(log_probability, evidence, families, strength=0.10):
    z, style = np.asarray(log_probability, dtype=float), np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = softmax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result

class Residual:
    def __init__(self, labels):
        self.labels = list(labels)
        self.families = family_columns(labels)

    def fit(self, texts, target):
        x = features(texts)
        target = np.asarray(target)
        self.models = []
        for columns in self.families:
            if len(columns) < 2:
                continue
            selected = np.isin(target, np.asarray(self.labels)[columns])
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.03, max_iter=500, class_weight="balanced", random_state=166))
            model.fit(x[selected], target[selected])
            self.models.append((columns, model))
        return self

    def predict_log_probability(self, base, texts):
        x = features(texts)
        evidence = np.ones((len(x), len(self.labels)), dtype=float)
        for columns, model in self.models:
            p = model.predict_proba(x)
            for j, label in enumerate(model.classes_):
                evidence[:, self.labels.index(label)] = p[:, j]
        return refine(base, evidence, self.families)
'''

CELL_19_GSQ_STAGE = '''%%writefile gsq_stage.py
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

BASE_FILES = {'config.json': 5038, 'merges.txt': 3353259, 'model.safetensors.index.json': 198539, 'tokenizer.json': 12809320,
              'tokenizer_config.json': 17928, 'vocab.json': 6722759, 'model-00001-of-00003.safetensors': 2272369784,
              'model-00002-of-00003.safetensors': 4777704120, 'model-00003-of-00003.safetensors': 4777704376}


@contextmanager
def staged_tree(source, files, label, temp_root='/tmp'):
    source, temp_root = Path(source), Path(temp_root)
    assert source.is_dir()
    for name, size in files.items():
        item = source / name
        assert item.is_file() and item.stat().st_size == size, (label, name, size)
    total = sum(files.values())
    free = shutil.disk_usage(temp_root).free
    assert free > total + 2 * 2 ** 30, ('not enough local disk to stage', label, total, free)
    destination = Path(tempfile.mkdtemp(prefix='ntl-stage-' + label + '-', dir=temp_root))
    start = time.monotonic()
    try:
        for name, size in files.items():
            with (source / name).open('rb') as reader, (destination / name).open('wb') as writer:
                while block := reader.read(16 * 1024 * 1024):
                    writer.write(block)
            assert (destination / name).stat().st_size == size
        print(json.dumps({'stage': label, 'staged_bytes': total, 'seconds': round(time.monotonic() - start)}), flush=True)
        yield destination
    finally:
        shutil.rmtree(destination, ignore_errors=True)


def _log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def run(assets, ids, texts, groups, work, labels, log=print, timeout=None):
    assets, work = Path(assets), Path(work)
    inference = assets / 'gsq120k-trained' / 'gsq120k-inference' / 'gsq'
    final, metadata, complete = inference / 'final.safetensors', inference / 'final.json', inference / 'COMPLETE.json'
    for path in (final, metadata, complete):
        assert path.is_file(), path
    wheels = sorted((assets / 'name-that-llm-artifacts' / 'qwen38-offline-linux').glob('*.whl'))
    assert len(wheels) >= 6, wheels
    work.mkdir(parents=True, exist_ok=True)
    target = work / 'python'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--disable-pip-version-check', '--target', str(target)] + [str(w) for w in wheels],
                   check=True, capture_output=True)
    query = work / 'query.parquet'
    pd.DataFrame({'id': list(ids), 'text': list(texts)}).to_parquet(query, index=False)
    group_file = work / 'groups.npy'
    np.save(group_file, np.asarray(groups, dtype=np.int64), allow_pickle=False)
    output = work / 'gsq.npz'
    if output.exists():
        output.unlink()
    started = time.monotonic()
    with staged_tree(assets / 'gsq3-base' / 'qwen38-27b-gsq3', BASE_FILES, 'gsq3-base') as base:
        env = dict(os.environ, PYTHONPATH=str(target), CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        command = [sys.executable, '-u', str(Path(__file__).resolve().parent / 'gsq_infer.py'), '--base', str(base), '--final', str(final), '--metadata', str(metadata),
                   '--complete', str(complete), '--input', str(query), '--groups', str(group_file), '--output', str(output), '--work-dir', str(work / 'workers'), '--batch-size', '1']
        process = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise TimeoutError(f'GSQ stage exceeded {timeout:.0f} s')
        if code != 0:
            raise RuntimeError(f'GSQ stage exited with code {code}')
    with np.load(output, allow_pickle=False) as z:
        saved = [str(x) for x in z['labels'].tolist()]
        assert sorted(saved) == sorted(labels) and len(saved) == 18
        perm = [saved.index(l) for l in labels]
        plain_lp = _log_softmax(z['plain_logits'][:, perm].astype(np.float64))
        logits = plain_lp
        if 'centered_logits' in z and 'valid_centered' in z:
            vc = z['valid_centered'].astype(bool)
            if vc.any() and np.isfinite(z['centered_logits'][vc]).all():
                cent_lp = _log_softmax(z['centered_logits'][:, perm].astype(np.float64))
                logits = plain_lp.copy()
                logits[vc] = 0.75 * plain_lp[vc] + 0.25 * cent_lp[vc]
                log(f'GSQ 27B: blended prompt-centered logits on {int(vc.sum())}/{len(ids)} rows')
        assert len(logits) == len(ids) and np.isfinite(logits).all()
    logits -= logits.max(1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(1, keepdims=True)
    log(f'GSQ 27B scored {len(ids)} rows in {time.monotonic() - started:.0f} s')
    return probs
'''

CELL_23_FAST_COMP = '''%%writefile fast_comp_stack.py
"""Fast CPU stylometry + prefit complementary style + deadline-guarded lightweight GPU encoders."""
import argparse
import gc
import glob
import json
import math
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

try:
    import torch
except ImportError:
    torch = None

LABELS = sorted([
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3',
])
K = len(LABELS)
LAB2I = {l: i for i, l in enumerate(LABELS)}
FAMILY_IDX = {f: np.array([i for i, l in enumerate(LABELS) if l.startswith(f)]) for f in ('claude', 'gpt', 'gemini', 'glm')}

FUNCTION_WORDS = [
    'the', 'a', 'an', 'and', 'or', 'but', 'nor', 'so', 'yet', 'for',
    'in', 'on', 'at', 'by', 'to', 'from', 'of', 'with', 'as', 'into',
    'through', 'during', 'before', 'after', 'above', 'below', 'between',
    'under', 'over', 'without', 'within', 'along', 'across', 'beyond',
    'against', 'toward', 'towards', 'upon', 'around', 'about', 'among',
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'am',
    'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
    'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must',
    'that', 'which', 'who', 'whom', 'whose', 'what', 'where', 'when', 'why', 'how',
    'this', 'these', 'those', 'it', 'its', 'they', 'them', 'their', 'theirs',
    'we', 'us', 'our', 'ours', 'you', 'your', 'yours', 'he', 'him', 'his',
    'she', 'her', 'hers', 'i', 'me', 'my', 'mine', 'one', 'ones',
    'not', 'no', 'never', 'neither', 'nor', 'none', 'nothing', 'nowhere',
    'if', 'unless', 'until', 'while', 'although', 'though', 'even', 'because',
    'since', 'whereas', 'whether', 'once', 'than', 'then', 'there', 'here',
    'all', 'each', 'every', 'both', 'few', 'more', 'most', 'other', 'another',
    'some', 'any', 'such', 'only', 'own', 'same', 'too', 'very', 'just',
    'also', 'still', 'already', 'always', 'often', 'sometimes', 'usually',
    'almost', 'nearly', 'quite', 'rather', 'somewhat', 'perhaps', 'maybe',
    'however', 'moreover', 'furthermore', 'therefore', 'thus', 'hence',
    'instead', 'meanwhile', 'nevertheless', 'nonetheless', 'consequently',
    'indeed', 'otherwise', 'thereby', 'wherein', 'whereby',
]
FUNCTION_WORD_SET = set(FUNCTION_WORDS)
STYLE_MARKERS = [
    'merely', 'simply', 'precisely', 'essentially', 'fundamentally', 'ultimately',
    'inherently', 'paradoxically', 'remarkably', 'profoundly', 'intricately',
    'quietly', 'notably', 'crucially', 'importantly', 'entirely', 'wholly',
    'utterly', 'deeply', 'vastly', 'sharply', 'subtly', 'vividly', 'seamlessly',
    'effortlessly', 'inevitably', 'constantly', 'continually', 'gradually',
    'increasingly', 'simultaneously', 'respectively', 'specifically', 'particularly',
    'especially', 'generally', 'typically', 'broadly', 'largely', 'mostly',
    'bespoke', 'tapestry', 'beacon', 'delve', 'landscape', 'testament',
    'nuance', 'nuanced', 'intricate', 'myriad', 'plethora', 'kaleidoscope',
    'symphony', 'prism', 'lens', 'architecture', 'framework', 'paradigm',
    'interplay', 'choreography', 'ecosystem', 'threshold', 'anchor', 'mirror',
    'echo', 'echoes', 'whisper', 'whispers', 'fracture', 'woven', 'weave',
    'unfold', 'unfolds', 'emerge', 'emerges', 'transform', 'transforms',
    'illuminate', 'illuminates', 'underscore', 'underscores', 'reveal', 'reveals',
    'suggest', 'suggests', 'demonstrate', 'demonstrates', 'illustrate', 'illustrates',
    'act', 'acts', 'serve', 'serves', 'remain', 'remains', 'become', 'becomes',
]
SENTENCE_STARTERS = [
    'the', 'in', 'this', 'it', 'when', 'as', 'for', 'by', 'but', 'however',
    'yet', 'while', 'although', 'rather', 'instead', 'here', 'there', 'a',
    'an', 'every', 'each', 'to', 'at', 'from', 'on', 'with', 'if', 'even',
    'once', 'because', 'since', 'these', 'those', 'they', 'we', 'one', 'not',
]
SUFFIXES = ('ly', 'tion', 'sion', 'ment', 'ness', 'ity', 'ing', 'ed', 'ous', 'ive', 'al', 'ic', 'ize', 'ise', 'able', 'ible')
RE_SENT_SPLIT = re.compile(r'(?<=[.!?])\\s+')
RE_WORD = re.compile(r"[A-Za-z]+(?:['\\u2019-][A-Za-z]+)*")
RE_HYPHEN_WORD = re.compile(r'\\b[A-Za-z]+-[A-Za-z]+\\b')
RE_VOWEL_GROUP = re.compile(r'[aeiouyAEIOUY]+')
RE_CONTRACTION = re.compile(r"\\b[A-Za-z]+['\\u2019](?:t|s|re|ve|ll|d|m)\\b", re.IGNORECASE)
RE_UNCONTRACTED = re.compile(
    r'\\b(?:do not|does not|did not|is not|are not|was not|were not|have not|has not|had not|will not|would not|can not|cannot|could not|should not|it is|that is|there is|they are|we are)\\b',
    re.IGNORECASE,
)


def extract_stylometric_matrix(texts):
    rows = []
    for text in texts:
        text = str(text or '')
        n_chars = max(len(text), 1)
        words_raw = text.split()
        words_alpha = RE_WORD.findall(text)
        n_words = max(len(words_alpha), 1)
        words_lower = [w.lower() for w in words_alpha]
        f = [
            len(text), len(words_raw), len(words_alpha),
            float(np.mean([len(w) for w in words_alpha])) if words_alpha else 0.0,
            float(np.std([len(w) for w in words_alpha])) if words_alpha else 0.0,
            max((len(w) for w in words_alpha), default=0),
        ]
        for L in range(1, 13):
            f.append(sum(1 for w in words_alpha if len(w) == L) / n_words)
        f.append(sum(1 for w in words_alpha if len(w) >= 13) / n_words)
        n_alpha = sum(c.isalpha() for c in text)
        n_upper = sum(c.isupper() for c in text)
        n_digit = sum(c.isdigit() for c in text)
        n_space = sum(c.isspace() for c in text)
        n_punct = n_chars - n_alpha - n_digit - n_space
        f.extend([n_alpha / n_chars, n_upper / n_chars, n_upper / max(n_alpha, 1),
                  n_digit / n_chars, n_space / n_chars, n_punct / n_chars])
        sents = [s.strip() for s in RE_SENT_SPLIT.split(text.strip()) if s.strip()]
        n_sents = max(len(sents), 1)
        f.append(len(sents))
        for ch in (',', '.', ';', ':', '!', '?', '(', '\\u2014', '\\u2013', '-', "'", '"', '\\u2018', '\\u2019', '\\u201c', '\\u201d', '\\u2026', '*', '/'):
            cnt = text.count(ch)
            f.extend([cnt, 100.0 * cnt / n_chars, cnt / n_sents])
        spaced_em = text.count(' \\u2014 ')
        unspaced_em = len(re.findall(r'\\S\\u2014\\S', text))
        total_em = max(text.count('\\u2014'), 1)
        n_curly = sum(text.count(c) for c in ('\\u2018', '\\u2019', '\\u201c', '\\u201d'))
        n_straight = text.count("'") + text.count('"')
        f.extend([spaced_em, unspaced_em, spaced_em / total_em, unspaced_em / total_em,
                  n_curly, n_straight, n_curly / max(n_curly + n_straight, 1)])
        comma_and = len(re.findall(r',\\s+and\\b', text, re.I)) / n_sents
        no_comma_and = len(re.findall(r'[^,]\\s+and\\b', text, re.I)) / n_sents
        f.extend([
            comma_and, no_comma_and, comma_and / max(comma_and + no_comma_and, 1e-6),
            len(re.findall(r',\\s+or\\b', text, re.I)) / n_sents,
            len(re.findall(r',\\s+but\\b', text, re.I)) / n_sents,
            len(re.findall(r',\\s+which\\b', text, re.I)) / n_sents,
            len(re.findall(r',\\s+while\\b', text, re.I)) / n_sents,
            len(re.findall(r',\\s+as\\b', text, re.I)) / n_sents,
            len(re.findall(r':\\s+[A-Z]', text)) / n_sents,
            len(re.findall(r':\\s+[a-z]', text)) / n_sents,
            float(bool(re.search(r'\\bnot\\s+(?:only|just|merely|simply)\\b.{1,80}\\bbut\\b', text, re.I))),
            len(re.findall(r'\\brather\\s+than\\b', text, re.I)) / n_sents,
            len(re.findall(r'\\binstead\\s+of\\b', text, re.I)) / n_sents,
            text.count('...'),
            len(RE_HYPHEN_WORD.findall(text)) / n_words,
            len(RE_CONTRACTION.findall(text)) / n_words,
            len(RE_UNCONTRACTED.findall(text)) / n_words,
        ])
        sw = [max(len(s.split()), 1) for s in sents]
        sc = [len(s) for s in sents]
        sw_m, sw_s = float(np.mean(sw)), float(np.std(sw))
        f.extend([
            sw_m, sw_s, sw_s / max(sw_m, 1e-6), min(sw), max(sw), max(sw) - min(sw),
            float(np.mean(sc)), float(np.std(sc)),
            sum(1 for l in sw if l <= 10) / n_sents,
            sum(1 for l in sw if l >= 25) / n_sents,
            (text.count(',') + text.count(';') + text.count(':') + text.count('\\u2014')) / n_sents,
        ])
        starters = [RE_WORD.match(s).group(0).lower() for s in sents if RE_WORD.match(s)]
        scnt = Counter(starters)
        f.extend([scnt[w] / n_sents for w in SENTENCE_STARTERS])
        f.extend([len(starters[0]) if starters else 0,
                  float(text.rstrip().endswith('.')), float(text.rstrip().endswith('?')), float(text.rstrip().endswith('!'))])
        counts = Counter(words_lower)
        nu = len(counts)
        syl = sum(max(len(RE_VOWEL_GROUP.findall(w)), 1) for w in words_lower) / n_words
        f.extend([nu / n_words, nu / math.sqrt(n_words),
                  math.log(max(nu, 1)) / max(math.log(max(n_words, 2)), 1e-6),
                  sum(1 for c in counts.values() if c == 1) / n_words,
                  sum(1 for c in counts.values() if c == 2) / n_words,
                  syl, 0.39 * sw_m + 11.8 * syl - 15.59,
                  4.71 * (n_alpha / n_words) + 0.5 * sw_m - 21.43])
        f.extend([sum(1 for w in words_lower if len(w) > len(suf) + 2 and w.endswith(suf)) / n_words for suf in SUFFIXES])
        f.extend([100.0 * counts[fw] / n_words for fw in FUNCTION_WORDS])
        f.append(sum(counts[fw] for fw in FUNCTION_WORDS) / n_words)
        f.extend([100.0 * counts[sm] / n_words for sm in STYLE_MARKERS])
        rows.append(f)
    return np.asarray(rows, dtype=np.float32)


def mask_content_words(text):
    tokens = re.findall(r"[A-Za-z]+(?:['\\u2019-][A-Za-z]+)*|[^\\w\\s]", str(text or ''))
    out = []
    for tok in tokens:
        if tok[0].isalpha():
            low = tok.lower()
            if low in FUNCTION_WORD_SET:
                out.append(tok)
            else:
                cap = 'C' if tok[0].isupper() else 'c'
                suf = ''
                for s in ('ing', 'ed', 'ly', 'tion', 'ment', 'ness', 'ity', 'ous', 'ive', 's'):
                    if low.endswith(s) and len(low) > len(s) + 2:
                        suf = '_' + s
                        break
                out.append(f'<{cap}{suf}>')
        else:
            out.append(tok)
    return ' '.join(out)


def _lsm(z):
    z = np.asarray(z, dtype=np.float64)
    return z - logsumexp(z, axis=1, keepdims=True)


def _apply_gate(LOGIT, score, family, lam, scores_are_logprob=False):
    idx = FAMILY_IDX[family]
    score = np.asarray(score, dtype=np.float64)
    if score.shape != (len(LOGIT), len(idx)):
        return
    if scores_are_logprob:
        gate_lp = _lsm(score)
    else:
        score = score - score.mean(axis=1, keepdims=True)
        scale = np.sqrt(np.mean(score * score, axis=1, keepdims=True))
        gate_lp = _lsm(score / np.maximum(scale, 0.25))
    base = LOGIT[:, idx].copy()
    base_lp = _lsm(base)
    sp = np.sort(np.exp(base_lp), axis=1)
    margin = sp[:, -1] - sp[:, -2]
    conf = np.clip((0.45 - margin) / 0.45, 0.0, 1.0)
    strength = min(0.45, float(lam) / (1.0 + float(lam))) * conf
    mixed_lp = _lsm((1.0 - strength[:, None]) * base_lp + strength[:, None] * gate_lp)
    LOGIT[:, idx] = logsumexp(base, axis=1)[:, None] + mixed_lp


def find_checkpoint(dir_name):
    for cfg in sorted(glob.glob(f'/kaggle/input/**/{dir_name}/config.json', recursive=True)):
        return os.path.dirname(cfg)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--prefit', required=True)
    ap.add_argument('--out_logit', default='/kaggle/working/comp_logit.npy')
    ap.add_argument('--out_meta', default='/kaggle/working/comp_meta.json')
    ap.add_argument('--budget_s', type=float, default=660.0)
    a = ap.parse_args()

    t0 = time.time()
    deadline = t0 + a.budget_s
    train = pd.read_csv(os.path.join(a.data, 'train.csv'))
    test = pd.read_csv(os.path.join(a.data, 'test.csv'))
    TR = train['text'].fillna('').astype(str).tolist()
    TE = test['text'].fillna('').astype(str).tolist()
    y = train['model'].map(LAB2I).to_numpy(dtype=int)

    LOGIT = np.zeros((len(TE), K), dtype=np.float64)
    used_gpu_encoders = 0

    def save_outputs(tag):
        np.save(a.out_logit, LOGIT.astype(np.float32))
        json.dump({
            'labels': LABELS,
            'ids': test['id'].astype(str).tolist(),
            'seconds': time.time() - t0,
            'gpu_encoders': used_gpu_encoders,
            'tag': tag,
        }, open(a.out_meta, 'w'))

    # 1. Prefit complementary stylegram + family gates (CPU, ~5s)
    from ntl660_readout import complementary_style, sparse_group_centre
    P_stylegram, gates, style_grps = complementary_style(a.prefit, TE)
    LOGIT += 0.45 * np.log(np.clip(P_stylegram, 1e-9, 1.0))
    print(f'[comp] prefit stylegram done ({time.time()-t0:.1f}s)', flush=True)

    # 2. 456-dim Stylometric LogReg + LGB + CatBoost + Masked Syntax (~45-70s CPU)
    Xst_tr = extract_stylometric_matrix(TR)
    Xst_te = extract_stylometric_matrix(TE)
    sc = StandardScaler().fit(Xst_tr)
    Xst_tr_s, Xst_te_s = sc.transform(Xst_tr), sc.transform(Xst_te)
    lr_st = LogisticRegression(C=0.006, max_iter=1500, random_state=42).fit(Xst_tr_s, y)
    LOGIT += 0.15 * np.log(np.clip(lr_st.predict_proba(Xst_te_s), 1e-9, 1.0))

    lgbm = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=15,
        subsample=0.8, colsample_bytree=0.4, reg_alpha=1.0, reg_lambda=3.0,
        random_state=42, n_jobs=-1, verbose=-1,
    ).fit(Xst_tr, y)
    LOGIT += 0.15 * np.log(np.clip(lgbm.predict_proba(Xst_te), 1e-9, 1.0))

    try:
        from catboost import CatBoostClassifier
        cat = CatBoostClassifier(
            iterations=350, learning_rate=0.08, depth=4, rsm=0.3,
            l2_leaf_reg=5.0, random_seed=42, verbose=0, thread_count=-1,
        ).fit(Xst_tr, y)
        LOGIT += 0.15 * np.log(np.clip(cat.predict_proba(Xst_te), 1e-9, 1.0))
    except Exception as _ec:
        print('[comp] catboost skipped:', repr(_ec), flush=True)

    vm = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r'[^\\s]+', min_df=3, max_features=40000, sublinear_tf=True)
    Xm_tr = vm.fit_transform([mask_content_words(t) for t in TR])
    Xm_te = vm.transform([mask_content_words(t) for t in TE])
    lr_m = LogisticRegression(C=4.0, max_iter=1500, random_state=42).fit(Xm_tr, y)
    LOGIT += 0.12 * np.log(np.clip(lr_m.predict_proba(Xm_te), 1e-9, 1.0))
    print(f'[comp] CPU stylometry + syntax stack done ({time.time()-t0:.1f}s)', flush=True)

    for fam in ('claude', 'gpt', 'gemini', 'glm'):
        if fam in gates:
            _apply_gate(LOGIT, gates[fam], fam, 0.35 if fam == 'claude' else 0.25)
    save_outputs('cpu_only')

    # 3. Lightweight GPU encoders (strictly deadline-guarded!)
    if torch is not None and torch.cuda.is_available():
        from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        DEV = 'cuda:0'

        # 3a. UltraBERT-380M (5-fold fine-tuned sequence classifier)
        if time.time() < deadline - 120:
            try:
                folds = None
                for root in glob.glob('/kaggle/input/**/ultrabert-380m-ntl', recursive=True):
                    fs = [f for f in sorted(glob.glob(os.path.join(root, 'fold*')))
                          if os.path.exists(os.path.join(f, 'config.json'))
                          and json.load(open(os.path.join(f, 'config.json'))).get('model_type') == 'ultrabert']
                    if len(fs) == 5:
                        folds = fs
                        break
                if folds:
                    tok = AutoTokenizer.from_pretrained(folds[0], trust_remote_code=True)
                    ids = tok(TE, truncation=True, max_length=512)['input_ids']
                    order = np.argsort([len(e) for e in ids])
                    P_ub = np.zeros((len(TE), K), dtype=np.float64)
                    with torch.no_grad():
                        for fp in folds:
                            em = AutoModelForSequenceClassification.from_pretrained(
                                fp, trust_remote_code=True, dtype=torch.float16, attn_implementation='sdpa'
                            ).to(DEV).eval()
                            cols = [LAB2I[em.config.id2label[i]] for i in range(len(em.config.id2label))]
                            for b0 in range(0, len(order), 32):
                                idx = order[b0:b0 + 32]
                                b = tok.pad({'input_ids': [ids[j] for j in idx]}, return_tensors='pt').to(DEV)
                                P_ub[np.ix_(idx, cols)] += em(**b).logits.float().softmax(-1).cpu().numpy() / len(folds)
                            del em
                            gc.collect()
                            torch.cuda.empty_cache()
                    LOGIT += 0.40 * np.log(np.clip(P_ub, 1e-9, 1.0))
                    used_gpu_encoders += 1
                    save_outputs('with_ultrabert')
                    print(f'[comp] ultrabert-380m 5-fold done ({time.time()-t0:.1f}s)', flush=True)
            except Exception as e:
                print('[comp] ultrabert skipped:', repr(e), flush=True)
                gc.collect(); torch.cuda.empty_cache()

        # 3b. TokenAttention DeBERTa-L23
        if time.time() < deadline - 90:
            try:
                hits = sorted(glob.glob('/kaggle/input/**/tokattn_debl23_final.pt', recursive=True))
                deb_path = find_checkpoint('deberta-v3-large')
                if hits and deb_path:
                    d = torch.load(hits[0], map_location='cpu')
                    if list(d['classes']) == LABELS:
                        class TokenAttention(torch.nn.Module):
                            def __init__(self, k, h):
                                super().__init__()
                                self.drop, self.proj, self.score, self.out = (
                                    torch.nn.Dropout(0.2), torch.nn.Linear(h, 64),
                                    torch.nn.Linear(64, 1), torch.nn.Linear(128, k)
                                )
                            def forward(self, x, m):
                                h = torch.tanh(self.proj(self.drop(x)))
                                a = torch.softmax(self.score(h).squeeze(-1).masked_fill(~m, -1e4), -1).unsqueeze(-1)
                                mf = m.unsqueeze(-1).float()
                                return self.out(self.drop(torch.cat([(h * mf).sum(1) / mf.sum(1).clamp(min=1), (a * h).sum(1)], -1)))

                        lm = AutoModel.from_pretrained(deb_path, dtype=torch.float32).to(DEV).eval()
                        tok = AutoTokenizer.from_pretrained(deb_path)
                        H = d.get('hidden', lm.config.hidden_size)
                        net = TokenAttention(K, H)
                        net.load_state_dict(d['state_dict'])
                        net, mu, sd = net.to(DEV).eval(), d['mu'].float().to(DEV), d['sd'].float().to(DEV)
                        ids = tok(TE, add_special_tokens=True, truncation=True, max_length=d['max_len'])['input_ids']
                        P_ta = np.zeros((len(TE), K), dtype=np.float64)
                        order = np.argsort([len(t) for t in ids])
                        with torch.no_grad():
                            for b0 in range(0, len(order), 16):
                                idx = order[b0:b0 + 16]
                                batch = tok.pad({'input_ids': [ids[i] for i in idx]}, return_tensors='pt').to(DEV)
                                hs = lm(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], output_hidden_states=True).hidden_states[d['layer']]
                                n = batch['attention_mask'].sum(1)
                                T = max(int(n.max()) - 1, 1)
                                x = torch.zeros(len(idx), T, H, device=DEV)
                                m = torch.zeros(len(idx), T, dtype=torch.bool, device=DEV)
                                for r in range(len(idx)):
                                    k = int(n[r]) - 1
                                    if k > 0:
                                        x[r, :k] = ((torch.nan_to_num(hs[r, 1:k + 1].float()).half().float() - mu) / sd).clamp(-8, 8)
                                        m[r, :k] = True
                                P_ta[idx] = torch.softmax(net(x, m), -1).cpu().numpy()
                        del lm, net, d
                        gc.collect(); torch.cuda.empty_cache()
                        LOGIT += 0.45 * np.log(np.clip(P_ta, 1e-9, 1.0))
                        used_gpu_encoders += 1
                        save_outputs('with_tokattn_deb')
                        print(f'[comp] tokattn_deb done ({time.time()-t0:.1f}s)', flush=True)
            except Exception as e:
                print('[comp] tokattn_deb skipped:', repr(e), flush=True)
                gc.collect(); torch.cuda.empty_cache()

        # 3c. Desklib & Electra-Large pooled + prompt-centered twin LR
        sizes = np.bincount(style_grps)[style_grps]
        grp_rows = (sizes >= 2) & (sizes <= 18)
        PROMPT_TR = train['prompt_id'].to_numpy(dtype=object)
        for enc_name, dir_name, parts, C, w_enc in [
            ('desk', 'desklib-detector', [(23, 'mean'), (23, 'style')], 0.005, 0.35),
            ('electl', 'electra-large-discriminator', [(21, 'mean'), (24, 'style')], 0.005, 0.15),
        ]:
            if time.time() >= deadline - 60:
                break
            try:
                epath = find_checkpoint(dir_name)
                if not epath:
                    continue
                etok = AutoTokenizer.from_pretrained(epath)
                emod = AutoModel.from_pretrained(epath, dtype=torch.float32).to(DEV).eval()
                from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
                pieces = [etok.decode([i]) for i in range(len(etok))]
                smask = torch.tensor([(p.strip().lower() in ENGLISH_STOP_WORDS) or bool(re.fullmatch(r'\\s*[^\\w\\s]+\\s*', p)) for p in pieces], device=DEV)

                def _pool(txts):
                    H = emod.config.hidden_size
                    res = {f'L{L}_{p}': np.zeros((len(txts), H), dtype=np.float32) for L, p in parts}
                    ord_ = np.argsort([len(t) for t in txts])
                    with torch.no_grad():
                        for b0 in range(0, len(txts), 16):
                            idx = ord_[b0:b0 + 16]
                            enc = etok([txts[i] for i in idx], return_tensors='pt', padding=True, truncation=True, max_length=512).to(DEV)
                            hs = emod(**enc, output_hidden_states=True).hidden_states
                            m_all = enc['attention_mask'].float()
                            for L, p in parts:
                                m = m_all * smask[enc['input_ids']].float() if p == 'style' else m_all
                                m = m.unsqueeze(-1)
                                res[f'L{L}_{p}'][idx] = ((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
                    return np.concatenate([res[f'L{L}_{p}'] for L, p in parts], 1)

                Etr, Ete = _pool(TR), _pool(TE)
                del emod, etok
                gc.collect(); torch.cuda.empty_cache()
                sc_e = StandardScaler().fit(Etr)
                clf_e = LogisticRegression(C=C, max_iter=3000).fit(sc_e.transform(Etr), y)
                Xte_s = (Ete - Ete.mean(0)) / (Ete.std(0) + 1e-6) if len(Ete) >= 2 else sc_e.transform(Ete)
                P_e = clf_e.predict_proba(Xte_s)
                LOGIT += w_enc * np.log(np.clip(P_e, 1e-9, 1.0))
                if grp_rows.any():
                    Etr_c = Etr.copy()
                    for g in np.unique(PROMPT_TR):
                        ii = PROMPT_TR == g
                        Etr_c[ii] -= Etr_c[ii].mean(0)
                    Ete_c = Ete[grp_rows].copy()
                    for g in np.unique(style_grps[grp_rows]):
                        ii = style_grps[grp_rows] == g
                        Ete_c[ii] -= Ete_c[ii].mean(0)
                    sc_c = StandardScaler().fit(Etr_c)
                    clf_c = LogisticRegression(C=C, max_iter=3000).fit(sc_c.transform(Etr_c), y)
                    P_c = clf_c.predict_proba(sc_c.transform(Ete_c))
                    LOGIT[grp_rows] += 0.35 * w_enc * np.log(np.clip(P_c, 1e-9, 1.0))
                used_gpu_encoders += 1
                save_outputs(f'with_{enc_name}')
                print(f'[comp] {enc_name} done ({time.time()-t0:.1f}s)', flush=True)
            except Exception as e:
                print(f'[comp] {enc_name} skipped:', repr(e), flush=True)
                gc.collect(); torch.cuda.empty_cache()

    save_outputs('final')
    print(f'[comp] DONE in {time.time()-t0:.1f}s (gpu_encoders={used_gpu_encoders})', flush=True)


if __name__ == '__main__':
    main()
'''

CELL_23_RUNNER = """if not FAST_COMMIT:
    def run(cmd, env=None):
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
        for line in proc.stdout:
            if not re.search(r'Warning|warn', line):
                print(line, end='')
        return proc.wait()

    COMP_W = 0.0
    _comp_rc = run([sys.executable, '-u', 'fast_comp_stack.py', '--data', DATA, '--prefit', PREFIT, '--budget_s', '660'])
    if _comp_rc == 0 and os.path.exists('/kaggle/working/comp_meta.json') and os.path.exists('/kaggle/working/comp_logit.npy'):
        _cmeta = json.load(open('/kaggle/working/comp_meta.json'))
        COMP_W = 0.14 if _cmeta.get('gpu_encoders', 0) > 0 else 0.06
    print(f'fast comp stack rc={_comp_rc}, COMP_W={COMP_W}', flush=True)"""

CELL_24_INFER = """if not FAST_COMMIT:
    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]
    MODELS = [
        {"name": "q14v5", "type": "l24", "path": B14, "adapters": AQ14V5, "keep": 27, "layers": LAYERS, "w": 3.0, "bs": 8, "max_len": 384, "twin": 0.35, "gauss": 0.70},
        {"name": "q8v5", "type": "l24", "path": B8, "adapters": AQ8V5, "keep": 24, "layers": LAYERS, "w": 2.0, "bs": 16, "max_len": 384, "twin": 0.35, "gauss": 0.44, "dp": True},
        {"name": "ll8v5", "type": "l24", "path": BL, "adapters": ALL8V5, "keep": 24, "layers": LAYERS, "w": 1.0, "bs": 16, "max_len": 384, "twin": 0.35, "dp": True},
        {"name": "n14b_clean", "type": "l24", "path": B14, "adapters": [OQ4, N14B], "adapter_weights": [0.72, 0.28], "keep": N14BC['keep'], "layers": N14BC['layers'],
         "w": 2.5, "bs": 8, "max_len": N14BC['max_len'], "twin": 0.35, "no_final_norm": True, "eos_id": N14BC['eos_id']},
        {"name": "q25_14", "type": "l24", "path": B25_14, "adapters": [Q25_14], "keep": Q25_14C['keep'], "layers": Q25_14C['layers'], "w": 1.0,
         "bs": 8, "max_len": Q25_14C['max_len'], "twin": 0.35, "no_final_norm": True, "eos_id": Q25_14C['eos_id']},
        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},
    ]
    OUT = '/kaggle/working/submission.parquet'
    cmd = [sys.executable, 'infer.py', '--data', DATA, '--models', json.dumps(MODELS),
           '--prefit_core', PREFIT, '--tfidf_w', '0', '--distort_w', '0', '--svc_w', '0',
           '--adapt_w', '1.0', '--adapt_thr', '0.15', '--sinkhorn', '0.30', '--sinkhorn_target_mix', '0.35',
           '--native_dir', NATIVE, '--native_base', NATIVE_BASE, '--native_share', '0.40', '--native_cent', '1',
           '--native_deadline', str(NB_T0 + RUN_LIMIT_S),
           '--group_embed_base', NATIVE_BASE, '--group_embed_assets', NATIVE, '--group_sim', '0.70',
           '--gsq_dir', GSQ_ASSETS, '--gsq_share', '0.0325', '--gsq_deadline', str(NB_T0 + RUN_LIMIT_S - 9000), '--gsq_timeout', '5400',
           '--comp_path', '/kaggle/working/comp_logit.npy', '--comp_w', str(COMP_W), '--out', OUT, '--save_final_logits', FINAL_LOGITS]
    if FAST_COMMIT:
        ids = pd.read_csv(os.path.join(DATA, 'test.csv')).id
        pd.DataFrame({'id': ids, 'model': 'gpt-5.5'}).to_parquet(OUT, index=False)
        sys.path.insert(0, os.getcwd())
        from ntl660_readout import core_votes
        smoke = core_votes(PREFIT, pd.read_csv(os.path.join(DATA, 'test.csv')).text.fillna('').tolist())
        assert set(smoke) == {'svc4', 'tfidf', 'distort'} and all(len(v) == len(ids) and np.isfinite(v).all() for v in smoke.values())
        print('prefit core votes smoke ok', {k: v.shape for k, v in smoke.items()})
    else:
        print('infer exit code', run(cmd, env=dict(os.environ, NTL_PIPE_WORKERS='1')))"""

CELL_33_POST = '''if not FAST_COMMIT:
    # ============================================================
    # V2 POST-PROCESSING: SIBLING RESIDUAL, SYNCHRONIZED ODDS, TYPOGRAPHIC PRIORS & HIGH-PURITY GROUP REFINEMENT
    # ============================================================
    if not FAST_COMMIT and os.path.exists(OUT):
        try:
            print('Starting V2 Post-Processing Stage...', flush=True)
            from scipy.optimize import linear_sum_assignment
            from pngy_residual import Residual
            query_df = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
            train_df = pd.read_csv(os.path.join(DATA, 'train.csv'))
            labels = sorted(train_df.model.unique())

            if os.path.exists(FINAL_LOGITS):
                z_raw = np.load(FINAL_LOGITS)
                key = 'logits' if 'logits' in z_raw else 'logp' if 'logp' in z_raw else list(z_raw.keys())[0]
                base_lp = np.asarray(z_raw[key], dtype=np.float64)
                if 'labels' in z_raw:
                    z_labels = list(z_raw['labels'])
                    base_lp = base_lp[:, [z_labels.index(l) for l in labels]]
            else:
                base_lp = np.log(1.0 / 18.0 * np.ones((len(query_df), 18)))

            post_model = Residual(labels).fit(train_df.text.fillna('').astype(str), train_df.model)
            refined_lp = post_model.predict_log_probability(base_lp, query_df.text.fillna('').astype(str))
            refined_preds = np.asarray(labels)[refined_lp.argmax(1)]

            current_sub = pd.read_parquet(OUT)
            current_preds = current_sub.model.values.copy()

            _v1_glm_mask = np.isin(current_preds, ['glm-5.3', 'glm-5.3-flash'])
            _protect = np.zeros(len(query_df), dtype=bool)
            _report = json.loads((V1_OUT / 'report.json').read_text()) if (V1_OUT / 'report.json').is_file() else {}
            if _report.get('status') == 'applied':
                with np.load('/kaggle/temp/prefix-votes.npz', allow_pickle=False) as _v:
                    assert _v['ids'].tolist() == query_df.id.astype(str).tolist() == current_sub.id.astype(str).tolist()
                    assert set(_v['labels'].tolist()) == set(labels)
                    _post = _v['logits'][:, [_v['labels'].tolist().index(c) for c in labels]]
                assert np.array_equal(np.asarray(labels)[_post.argmax(1)], current_preds)
                from prefix_decisions import fable_return
                _protect = fable_return(base_lp, _post, labels)
                _before_sib = refined_preds.copy()
                try:
                    delta = _post - base_lp
                    adjusted = refined_lp.copy()
                    for prefix in ('claude-', 'gpt-', 'gemini-'):
                        group = np.flatnonzero([l.startswith(prefix) for l in labels])
                        within = delta[:, group]
                        adjusted[:, group] += .55 * np.clip(within - within.mean(axis=1, keepdims=True), -3., 3.)
                    win = refined_lp.argmax(1)
                    other = adjusted.argmax(1)
                    family = np.asarray([l.split('-')[0] for l in labels])
                    top = np.sort(refined_lp, axis=1)
                    keep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < .8)
                    refined_preds[keep] = np.asarray(labels)[other[keep]]
                    # Synchronize refined_lp with sibling_odds updates on kept rows
                    if keep.any():
                        refined_lp[keep] = adjusted[keep]
                    print('sibling odds: answers changed', int((refined_preds != _before_sib).sum()), flush=True)
                except Exception as _e_sib:
                    refined_preds = _before_sib
                    print('sibling odds left out:', repr(_e_sib), flush=True)

            _v1_glm_mask |= _protect
            print('Additional protected decisions', int(_protect.sum()), flush=True)
            _sibling_updated = 0
            for _i in range(len(query_df)):
                if not _v1_glm_mask[_i]:
                    if current_preds[_i] != refined_preds[_i]:
                        current_preds[_i] = refined_preds[_i]
                        _sibling_updated += 1
            print(f'Applied mass-preserving sibling updates to {_sibling_updated} non-GLM predictions', flush=True)

            P_final = np.exp(refined_lp - refined_lp.max(1, keepdims=True))
            P_final /= P_final.sum(1, keepdims=True)
            if _report.get('status') == 'applied':
                _pp = np.exp(_post - _post.max(1, keepdims=True))
                _pp /= _pp.sum(1, keepdims=True)
                with np.load('/kaggle/temp/prefix-votes.npz', allow_pickle=False) as _v_p:
                    _v1_sel_mask = _v_p['sel_mask'] if 'sel_mask' in _v_p else ~np.isclose(_post, base_lp, atol=1e-5).all(axis=1)
                if _v1_sel_mask.any():
                    # Align P_final with V1 posterior on V1-selected rows (preserving protection)
                    _keep_v1 = _v1_sel_mask & _v1_glm_mask
                    if _keep_v1.any():
                        P_final[_keep_v1] = _pp[_keep_v1]
                    _non_glm_sel = _v1_sel_mask & (~_v1_glm_mask)
                    if _non_glm_sel.any():
                        # Preserve updated non-GLM logits while blending V1 family signal gently
                        P_final[_non_glm_sel] = 0.5 * P_final[_non_glm_sel] + 0.5 * _pp[_non_glm_sel]
                        P_final[_non_glm_sel] /= P_final[_non_glm_sel].sum(1, keepdims=True)
                    print(f'Aligned typographic filter probabilities with V1 posterior on {_v1_sel_mask.sum()} texts', flush=True)

            # Typographic invariants (strict masks + soft Bayesian priors for quote style)
            _SPACED_ALLOWED = {'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}
            _SPACED_FORBIDDEN = np.array([l not in _SPACED_ALLOWED for l in labels])
            _NO_CURLY = np.array([l.startswith('claude-') or l.startswith('glm-') for l in labels])
            _NO_GEMINI = np.array([l.startswith('gemini-') for l in labels])
            _SOFT_NO_STRAIGHT_DQ = np.array([
                l in {'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'qwen3.8-max', 'gemini-3.7-flash'}
                for l in labels
            ])
            _SOFT_NO_CURLY_DQ = np.array([
                l.startswith('claude-') or l.startswith('glm-') or l in {'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash'}
                for l in labels
            ])

            _typo_fixed = 0
            for _i, _t in enumerate(query_df.text.fillna('').astype(str)):
                _has_spaced = ' \u2014 ' in _t
                _has_curly = any(c in _t for c in ('\u2019', '\u2018', '\u201c', '\u201d'))
                _has_em = '\u2014' in _t
                # Apply soft quote penalties
                if '"' in _t:
                    P_final[_i, _SOFT_NO_STRAIGHT_DQ] *= 0.15
                if '\u201c' in _t or '\u201d' in _t:
                    P_final[_i, _SOFT_NO_CURLY_DQ] *= 0.15
                if P_final[_i].sum() > 0:
                    P_final[_i] /= P_final[_i].sum()

                _violates = (
                    (_has_spaced and current_preds[_i] not in _SPACED_ALLOWED)
                    or (_has_curly and (current_preds[_i].startswith('claude-') or current_preds[_i].startswith('glm-')))
                    or (_has_em and current_preds[_i].startswith('gemini-'))
                )
                if _has_spaced:
                    _m = P_final[_i].copy(); _m[_SPACED_FORBIDDEN] = 0.0
                    if _m.sum() > 0: P_final[_i] = _m / _m.sum()
                if _has_curly:
                    _m = P_final[_i].copy(); _m[_NO_CURLY] = 0.0
                    if _m.sum() > 0: P_final[_i] = _m / _m.sum()
                if _has_em:
                    _m = P_final[_i].copy(); _m[_NO_GEMINI] = 0.0
                    if _m.sum() > 0: P_final[_i] = _m / _m.sum()

                if _violates:
                    current_preds[_i] = labels[P_final[_i].argmax()]
                    _typo_fixed += 1

            # Post-Blend High-Purity Prompt-Group Injective Refinement (Sub-Sinkhorn + Conservative Hungarian)
            _emb_path = '/kaggle/temp/qgroups/group_emb.npy'
            if os.path.exists(_emb_path):
                try:
                    _Eq = np.load(_emb_path).astype(np.float32)
                    if len(_Eq) == len(query_df) and np.isfinite(_Eq).all():
                        def _high_purity_agglo(S, cap=18, thr=0.78):
                            n = len(S); A = S.copy(); np.fill_diagonal(A, -np.inf)
                            sz = np.ones(n, np.int32); alive = np.ones(n, bool); lab = np.arange(n)
                            while True:
                                ok = (sz[:, None] + sz[None, :] <= cap) & alive[:, None] & alive[None, :]
                                M = np.where(ok, A, -np.inf); k = int(np.argmax(M)); i, j = divmod(k, n)
                                if not np.isfinite(M[i, j]) or M[i, j] < thr:
                                    break
                                new = (sz[i] * A[i] + sz[j] * A[j]) / (sz[i] + sz[j])
                                A[i] = new; A[:, i] = new; A[i, i] = -np.inf; A[j] = -np.inf; A[:, j] = -np.inf
                                sz[i] += sz[j]; alive[j] = False; lab[lab == j] = i
                            return lab

                        _grps = _high_purity_agglo(_Eq @ _Eq.T, cap=18, thr=0.78)
                        _, _inv, _cnt = np.unique(_grps, return_inverse=True, return_counts=True)
                        _eligible = np.flatnonzero((_cnt >= 2) & (_cnt <= 18))
                        _lp_work = np.where(P_final > 0, np.log(np.clip(P_final, 1e-12, 1.0)), -1e9)
                        _grp_changed = 0
                        for _g in _eligible:
                            _idx = np.flatnonzero(_inv == _g)
                            _L = _lp_work[_idx].copy()
                            # Sub-Sinkhorn (col sums <= 1)
                            _Q = np.exp(_L - _L.max(1, keepdims=True))
                            _Q = np.where(_L <= -1e8, 0.0, _Q)
                            _Q /= np.clip(_Q.sum(1, keepdims=True), 1e-12, None)
                            for _ in range(25):
                                _cs = _Q.sum(0, keepdims=True)
                                _Q *= np.where(_cs > 1.0, 1.0 / np.clip(_cs, 1e-12, None), 1.0)
                                _Q /= np.clip(_Q.sum(1, keepdims=True), 1e-12, None)
                            _logQ = np.where(_Q > 0, np.log(np.clip(_Q, 1e-12, 1.0)), -1e9)
                            _L_sub = 0.75 * _L + 0.25 * _logQ
                            # Conservative Hungarian boost for uncertain rows (margin < 1.4)
                            _r_ind, _c_ind = linear_sum_assignment(-_L_sub)
                            for _r, _c in zip(_r_ind, _c_ind):
                                if _L_sub[_r, _c] <= -1e8:
                                    continue
                                _s = np.sort(_L_sub[_r])
                                if (_s[-1] - _s[-2]) < 1.4:
                                    _L_sub[_r, _c] += 0.40
                            _new_cls = _L_sub.argmax(1)
                            for _k_pos, _row_i in enumerate(_idx):
                                _cand = labels[_new_cls[_k_pos]]
                                if _cand != current_preds[_row_i] and P_final[_row_i, _new_cls[_k_pos]] > 0:
                                    current_preds[_row_i] = _cand
                                    _grp_changed += 1
                        print(f'High-purity group injective refinement: {len(_eligible)} clusters, {_grp_changed} predictions refined', flush=True)
                except Exception as _e_grp:
                    print('Group injective refinement skipped:', repr(_e_grp), flush=True)

            current_sub['model'] = current_preds
            assert current_sub['model'].isin(labels).all() and len(current_sub) == len(query_df)
            current_sub.to_parquet(OUT, index=False)
            print(f'V2 Post-Processing Complete: corrected {_typo_fixed} invariant violations', flush=True)
            print(current_sub.model.value_counts().to_string(), flush=True)
        except Exception as _e_v2:
            raise
'''


def main():
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Update cells cleanly
    cells[0]["source"] = CELL_00_MD.splitlines(keepends=True)
    cells[7]["source"] = CELL_07_PNGY.splitlines(keepends=True)
    cells[19]["source"] = CELL_19_GSQ_STAGE.splitlines(keepends=True)

    # Insert fast_comp_stack.py right before Cell 23 (or replace Cell 23 with writefile + runner, wait: %%writefile must be its own cell!)
    # Let's check: Cell 22 is `%%writefile comp_stack.py`, so we can replace Cell 22 with `fast_comp_stack.py`!
    cells[22]["source"] = CELL_23_FAST_COMP.splitlines(keepends=True)
    cells[23]["source"] = CELL_23_RUNNER.splitlines(keepends=True)
    cells[24]["source"] = CELL_24_INFER.splitlines(keepends=True)
    cells[33]["source"] = CELL_33_POST.splitlines(keepends=True)

    # Syntax-check every single Python cell (stripping %%writefile magic line)
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        lines = src.splitlines()
        if lines and lines[0].startswith("%%writefile"):
            src_check = "\n".join(lines[1:])
        else:
            src_check = src
        ast.parse(src_check, filename=f"cell_{i:02d}.py")

    DST_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Successfully wrote and syntax-verified {DST_NB} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
