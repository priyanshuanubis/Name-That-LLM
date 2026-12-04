import re
import math
from collections import Counter
import numpy as np
import pandas as pd

# Core English function words (topic-independent)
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

# Stylistic / LLM-characteristic adverbs, verbs, and rhetorical markers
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

SUFFIXES = ("ly", "tion", "sion", "ment", "ness", "ity", "ing", "ed", "ous", "ive", "al", "ic", "ize", "ise", "able", "ible")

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
    """Extract dense, topic-invariant stylometric features for each passage."""
    rows = []
    for text in texts:
        n_chars = max(len(text), 1)
        words_raw = text.split()
        n_words_ws = max(len(words_raw), 1)
        words_alpha = RE_WORD.findall(text)
        n_words = max(len(words_alpha), 1)
        words_lower = [w.lower() for w in words_alpha]

        f = {}
        # Length features
        f["n_chars"] = len(text)
        f["n_words_ws"] = len(words_raw)
        f["n_words"] = len(words_alpha)
        f["avg_word_len"] = np.mean([len(w) for w in words_alpha]) if words_alpha else 0.0
        f["std_word_len"] = np.std([len(w) for w in words_alpha]) if words_alpha else 0.0
        f["max_word_len"] = max((len(w) for w in words_alpha), default=0)

        # Word length distribution
        for L in range(1, 13):
            f[f"wlen_{L}_frac"] = sum(1 for w in words_alpha if len(w) == L) / n_words
        f["wlen_13p_frac"] = sum(1 for w in words_alpha if len(w) >= 13) / n_words

        # Character type ratios
        n_alpha = sum(c.isalpha() for c in text)
        n_upper = sum(c.isupper() for c in text)
        n_lower = sum(c.islower() for c in text)
        n_digit = sum(c.isdigit() for c in text)
        n_space = sum(c.isspace() for c in text)
        n_punct = n_chars - n_alpha - n_digit - n_space

        f["alpha_ratio"] = n_alpha / n_chars
        f["upper_ratio"] = n_upper / n_chars
        f["upper_to_alpha"] = n_upper / max(n_alpha, 1)
        f["digit_ratio"] = n_digit / n_chars
        f["space_ratio"] = n_space / n_chars
        f["punct_ratio"] = n_punct / n_chars

        # Specific punctuation counts & rates (per 100 chars and per sentence)
        sents = [s.strip() for s in RE_SENT_SPLIT.split(text.strip()) if s.strip()]
        n_sents = max(len(sents), 1)
        f["n_sents"] = len(sents)

        punct_chars = {
            "comma": ",",
            "period": ".",
            "semicolon": ";",
            "colon": ":",
            "excl": "!",
            "quest": "?",
            "lparen": "(",
            "emdash": "\u2014",
            "endash": "\u2013",
            "hyphen": "-",
            "sq_straight": "'",
            "dq_straight": '"',
            "sq_curly_l": "\u2018",
            "sq_curly_r": "\u2019",
            "dq_curly_l": "\u201c",
            "dq_curly_r": "\u201d",
            "ellipsis_char": "\u2026",
            "asterisk": "*",
            "slash": "/",
        }
        for name, ch in punct_chars.items():
            cnt = text.count(ch)
            f[f"p_{name}_cnt"] = cnt
            f[f"p_{name}_per_100c"] = 100.0 * cnt / n_chars
            f[f"p_{name}_per_sent"] = cnt / n_sents

        # Em-dash spacing style (huge LLM family signal!)
        spaced_em = text.count(" \u2014 ")
        unspaced_em = len(re.findall(r"\S\u2014\S", text))
        total_em = max(text.count("\u2014"), 1)
        f["spaced_emdash_cnt"] = spaced_em
        f["unspaced_emdash_cnt"] = unspaced_em
        f["spaced_emdash_frac"] = spaced_em / total_em
        f["unspaced_emdash_frac"] = unspaced_em / total_em

        # Curly vs straight quote ratios
        n_curly = sum(text.count(c) for c in ("\u2018", "\u2019", "\u201c", "\u201d"))
        n_straight = text.count("'") + text.count('"')
        f["curly_quote_cnt"] = n_curly
        f["straight_quote_cnt"] = n_straight
        f["curly_quote_frac"] = n_curly / max(n_curly + n_straight, 1)

        # Punctuation bigram / clause patterns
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

        # Contractions vs uncontracted
        f["contraction_rate"] = len(RE_CONTRACTION.findall(text)) / n_words
        f["uncontracted_rate"] = len(RE_UNCONTRACTED.findall(text)) / n_words

        # Sentence length statistics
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

        # Sentence starters
        starters = []
        for s in sents:
            m = RE_WORD.match(s)
            if m:
                starters.append(m.group(0).lower())
        starter_counts = Counter(starters)
        for sw in SENTENCE_STARTERS:
            f[f"sstart_{sw}"] = starter_counts[sw] / n_sents
        f["first_word_len"] = len(starters[0]) if starters else 0
        f["ends_with_period"] = float(text.rstrip().endswith("."))
        f["ends_with_quest"] = float(text.rstrip().endswith("?"))
        f["ends_with_excl"] = float(text.rstrip().endswith("!"))

        # Lexical richness
        counts = Counter(words_lower)
        n_unique = len(counts)
        f["ttr"] = n_unique / n_words
        f["root_ttr"] = n_unique / math.sqrt(n_words)
        f["log_ttr"] = math.log(max(n_unique, 1)) / max(math.log(max(n_words, 2)), 1e-6)
        hapax = sum(1 for c in counts.values() if c == 1)
        dis = sum(1 for c in counts.values() if c == 2)
        f["hapax_ratio"] = hapax / n_words
        f["dis_ratio"] = dis / n_words

        # Syllables & readability proxies
        syllables = sum(max(len(RE_VOWEL_GROUP.findall(w)), 1) for w in words_lower)
        f["syllables_per_word"] = syllables / n_words
        f["fk_grade"] = 0.39 * f["sent_wlen_mean"] + 11.8 * f["syllables_per_word"] - 15.59
        f["ari"] = 4.71 * (n_alpha / n_words) + 0.5 * f["sent_wlen_mean"] - 21.43

        # Suffix frequencies
        for suf in SUFFIXES:
            f[f"suf_{suf}"] = sum(1 for w in words_lower if len(w) > len(suf) + 2 and w.endswith(suf)) / n_words

        # Function word frequencies (per 100 words)
        for fw in FUNCTION_WORDS:
            f[f"fw_{fw}"] = 100.0 * counts[fw] / n_words
        f["fw_total_frac"] = sum(counts[fw] for fw in FUNCTION_WORDS) / n_words

        # Style / LLM marker frequencies (per 100 words)
        for sm in STYLE_MARKERS:
            f[f"sm_{sm}"] = 100.0 * counts[sm] / n_words

        rows.append(f)

    return pd.DataFrame(rows)


def mask_content_words(text: str) -> str:
    """Replace non-function words with <W> (preserving capitalization & punctuation).
    Classic topic-invariant syntactic/stylistic representation!"""
    tokens = re.findall(r"[A-Za-z]+(?:['\u2019-][A-Za-z]+)*|[^\w\s]", text)
    out = []
    for tok in tokens:
        if tok[0].isalpha():
            low = tok.lower()
            if low in FUNCTION_WORD_SET:
                out.append(tok)
            else:
                # Keep word length bucket + capitalization + suffix hint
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


def extract_punct_sequence(text: str) -> str:
    """Extract pure punctuation + sentence-boundary sequence."""
    return " ".join(re.findall(r"[.,!?;:\u2014\u2013\-()'\"\u2018\u2019\u201c\u201d]", text))


def extract_sentence_edges(text: str) -> str:
    """Extract first 2 and last 2 words of every sentence to capture framing style."""
    sents = [s.strip() for s in RE_SENT_SPLIT.split(text.strip()) if s.strip()]
    edges = []
    for s in sents:
        ws = RE_WORD.findall(s)
        if len(ws) >= 2:
            edges.append(f"START_{ws[0].lower()}_{ws[1].lower()}")
            edges.append(f"END_{ws[-2].lower()}_{ws[-1].lower()}")
        elif len(ws) == 1:
            edges.append(f"START_{ws[0].lower()}")
    return " ".join(edges)

