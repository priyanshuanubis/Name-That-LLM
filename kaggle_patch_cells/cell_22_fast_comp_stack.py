%%writefile fast_comp_stack.py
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
RE_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')
RE_WORD = re.compile(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*")
RE_HYPHEN_WORD = re.compile(r'\b[A-Za-z]+-[A-Za-z]+\b')
RE_VOWEL_GROUP = re.compile(r'[aeiouyAEIOUY]+')
RE_CONTRACTION = re.compile(r"\b[A-Za-z]+['\u2019](?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE)
RE_UNCONTRACTED = re.compile(
    r'\b(?:do not|does not|did not|is not|are not|was not|were not|have not|has not|had not|will not|would not|can not|cannot|could not|should not|it is|that is|there is|they are|we are)\b',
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
        for ch in (',', '.', ';', ':', '!', '?', '(', '\u2014', '\u2013', '-', "'", '"', '\u2018', '\u2019', '\u201c', '\u201d', '\u2026', '*', '/'):
            cnt = text.count(ch)
            f.extend([cnt, 100.0 * cnt / n_chars, cnt / n_sents])
        spaced_em = text.count(' \u2014 ')
        unspaced_em = len(re.findall(r'\S\u2014\S', text))
        total_em = max(text.count('\u2014'), 1)
        n_curly = sum(text.count(c) for c in ('\u2018', '\u2019', '\u201c', '\u201d'))
        n_straight = text.count("'") + text.count('"')
        f.extend([spaced_em, unspaced_em, spaced_em / total_em, unspaced_em / total_em,
                  n_curly, n_straight, n_curly / max(n_curly + n_straight, 1)])
        comma_and = len(re.findall(r',\s+and\b', text, re.I)) / n_sents
        no_comma_and = len(re.findall(r'[^,]\s+and\b', text, re.I)) / n_sents
        f.extend([
            comma_and, no_comma_and, comma_and / max(comma_and + no_comma_and, 1e-6),
            len(re.findall(r',\s+or\b', text, re.I)) / n_sents,
            len(re.findall(r',\s+but\b', text, re.I)) / n_sents,
            len(re.findall(r',\s+which\b', text, re.I)) / n_sents,
            len(re.findall(r',\s+while\b', text, re.I)) / n_sents,
            len(re.findall(r',\s+as\b', text, re.I)) / n_sents,
            len(re.findall(r':\s+[A-Z]', text)) / n_sents,
            len(re.findall(r':\s+[a-z]', text)) / n_sents,
            float(bool(re.search(r'\bnot\s+(?:only|just|merely|simply)\b.{1,80}\bbut\b', text, re.I))),
            len(re.findall(r'\brather\s+than\b', text, re.I)) / n_sents,
            len(re.findall(r'\binstead\s+of\b', text, re.I)) / n_sents,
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
            (text.count(',') + text.count(';') + text.count(':') + text.count('\u2014')) / n_sents,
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
    tokens = re.findall(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*|[^\w\s]", str(text or ''))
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

    vm = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r'[^\s]+', min_df=3, max_features=40000, sublinear_tf=True)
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
                smask = torch.tensor([(p.strip().lower() in ENGLISH_STOP_WORDS) or bool(re.fullmatch(r'\s*[^\w\s]+\s*', p)) for p in pieces], device=DEV)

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
