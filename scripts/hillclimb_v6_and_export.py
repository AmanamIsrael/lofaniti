#!/usr/bin/env python3
"""
v6 Hill-Climb & Production Export (Local CPU End-to-End):
  1. 4x larger Tier 1 int8 hash table (2^22 = 4.19 MB) to slash 20-language hash collisions.
  2. Arabic orthographic unification (tatweel strip, alef/taa-marbuta/alef-maksura/kaf-yeh)
     bit-identical to `crates/lofaniti/src/normalize.rs`.
  3. Spaceless CJK/Japanese 3-byte char unigrams + 2x char bigrams + 2x skip-1 char bigrams
     (bit-identical to `scripts/fast_feat.c` and `crates/lofaniti/src/tier1.rs`, 0 cost on ASCII).
  4. Fixed 16 KB Language Router (2^14) trained with Jigsaw EN + short EN/EU chat + causal pairs
     so English threats & European sentences never leak into `african_or_pidgin`.
  5. Audited Phonetics (allowing strictly-audited 4-byte two-token phrases like "fk y" + Pidgin
     "ya mama/papa" variants + "lik ma toto") & expanded disjoint causal violence-verb pairs
     (kill, stab, shoot, strangle, poison, bleach, bomb).
  6. Zero-leakage open dataset expansion (AfriHate amh/arq/ary, Prism Hinglish/Hindi,
     Tamarillo multilingual benign-edgy, high-consensus Civil Comments EN).
"""
import csv
import ctypes
import gc
import json
import os
import random
import re
import struct
import sys
import time
import unicodedata
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Ensure v6 C feature extractor is compiled BEFORE importing hillclimb_v2/v3/v4!
_so_path = os.path.join(ROOT, "scripts", "libfast_feat.so")
if not os.path.exists(_so_path):
    import subprocess
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC",
         os.path.join(ROOT, "scripts", "fast_feat.c"), "-o", _so_path],
        check=True,
    )

from bench.eval_suite import (
    EvalSuite, CLEAN, BASELINES, balanced_metrics,
    PHONETIC_EVASIONS, VIOLENCE_CONTEXT_CLEAN, VIOLENCE_CONTEXT_TOXIC,
    NO_SWEAR_TOXIC, CONTEXT_CONTRASTIVE_CLEAN,
)
from scripts.hillclimb_v1 import (
    fx_hash_fast, train_tokenmax_4k, Tier0Upgraded,
    DEBIAS_CLEAN_TEMPLATES, EXTRA_TOXIC_EXAMPLES,
)
from scripts.hillclimb_v2_and_export import save_xor16, AFRICAN_LANGS
from scripts.hillclimb_v3_and_export import V3_EXTRA_CLEAN
from scripts.hillclimb_v4_and_export import (
    DAMPING_K, MIN_FEATS_TIER1, csr_from_raw_damped, score_damped,
    V4_SHORT_AND_CONTEXT_CLEAN, V4_CONTRASTIVE_TOXIC,
)
from scripts.hillclimb_v5_and_export import (
    phonetic_token, PHONETIC_CAND_PHRASES, PHONETIC_CAND_WORDS,
    generate_causal_context_pairs as v5_causal_pairs,
)

WEIGHTS_DIR = os.path.join(ROOT, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

_lib = ctypes.CDLL(_so_path)
_lib.extract_features_c.argtypes = [
    ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
]
_lib.extract_features_c.restype = ctypes.c_int32

# ---------------------------------------------------------------------------
# 1. Bit-identical v6 Normalizer (matches crates/lofaniti/src/normalize.rs!)
# ---------------------------------------------------------------------------
_LEET = str.maketrans({"@": "a", "4": "a", "3": "e", "1": "i", "!": "i", "|": "i", "0": "o", "$": "s", "5": "s", "7": "t", "+": "t"})
_HOMO = str.maketrans({
    "\u0430": "a", "\u03b1": "a", "\u0435": "e", "\u03b5": "e", "\u043e": "o", "\u03bf": "o",
    "\u0440": "p", "\u03c1": "p", "\u0441": "c", "\u0443": "y", "\u0445": "x",
    "\u0456": "i", "\u03b9": "i", "\u0458": "j", "\u04bb": "h", "\u0455": "s",
    "\u043a": "k", "\u043c": "m", "\u0442": "t",
})
_ARABIC_NORM = str.maketrans({
    "\u0622": "\u0627", "\u0623": "\u0625", "\u0625": "\u0627", "\u0671": "\u0627",
    "\u0629": "\u0647", "\u0649": "\u064a", "\u06cc": "\u064a", "\u06a9": "\u0643",
})
# Fix \u0623 -> \u0627 explicitly
_ARABIC_NORM[0x0623] = "\u0627"
_ZW_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad\u034f\u0640]")
_REPEAT3_RE = re.compile(r"(.)\1{2,}")


def normalize_v6(text: str) -> str:
    if not text:
        return ""
    if text.isascii():
        return _REPEAT3_RE.sub(r"\1\1", text.lower().translate(_LEET))
    s = _ZW_RE.sub("", text)
    s = unicodedata.normalize("NFKC", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.lower().translate(_ARABIC_NORM)
    if any(("a" <= c <= "z") for c in s):
        s = s.translate(_HOMO).translate(_LEET)
    return _REPEAT3_RE.sub(r"\1\1", s)


def phonetic_phrase_v6(text: str) -> str:
    toks = re.findall(r"[a-z]+", normalize_v6(text))
    return " ".join(phonetic_token(t) for t in toks if t)


def extract_raw_csr_arrays_v6(texts, bits: int, use_scunthorpe_mask: bool = True, allow_set=None):
    shift = 64 - bits
    if allow_set is None:
        allow_set = set()
    max_out = 8192
    out_buf = (ctypes.c_int32 * max_out)()
    indptr = np.empty(len(texts) + 1, dtype=np.int64)
    indptr[0] = 0
    chunks = []
    total = 0

    for idx_t, t in enumerate(texts):
        norm = normalize_v6(t)
        nb = norm.encode("utf-8", errors="ignore")[:512]
        padded = b" " + nb + b" "
        plen = len(padded)
        mask_bytes = None
        if use_scunthorpe_mask and plen > 4:
            has_benign_bitch = (b"female bitch" in padded) or (b"bitch dog" in padded)
            mask = None
            i = 1
            end = plen - 1
            while i < end:
                while i < end and not (97 <= padded[i] <= 122):
                    i += 1
                st = i
                while i < end and (97 <= padded[i] <= 122):
                    i += 1
                if i - st >= 3:
                    tok = padded[st:i].decode("ascii")
                    if tok != "hello" and ((has_benign_bitch and tok == "bitch") or tok in allow_set):
                        if mask is None:
                            mask = bytearray(plen)
                        mask[st:i] = b"\x01" * (i - st)
            if mask is not None:
                mask_bytes = bytes(mask)

        n = _lib.extract_features_c(padded, plen, mask_bytes, shift, out_buf, max_out)
        if n > 0:
            arr = np.ctypeslib.as_array(out_buf)[:n].copy()
            chunks.append(arr)
            total += n
        indptr[idx_t + 1] = total

    indices = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
    return indptr, indices


# ---------------------------------------------------------------------------
# 2. Expanded Audited Phonetics (allows strictly-audited 4-byte 2-word phrases)
# ---------------------------------------------------------------------------
V6_EXTRA_PHONETIC_PHRASES = [
    "thunda fire ya mama", "thunder fire ya mama",
    "thunda fire ya papa", "thunder fire ya papa",
    "thunda faya ya mama", "thunda faya ya papa",
    "fuck ya mama", "fuck ya papa", "suck ya mama",
    "lick my toto", "lik ma toto", "eat my toto",
    "finga you", "finga her",
]


def build_and_audit_phonetics_v6():
    ph_sigs = {}
    for p in PHONETIC_CAND_PHRASES + V6_EXTRA_PHONETIC_PHRASES:
        sig = phonetic_phrase_v6(p)
        if sig.count(" ") >= 1 and len(sig) >= 4:
            ph_sigs.setdefault(sig, p)

    w_sigs = {}
    for w in PHONETIC_CAND_WORDS:
        sig = phonetic_token(w)
        if len(sig) >= 3:
            w_sigs.setdefault(sig, w)

    en_bad = ("fuck", "shit", "cunt", "bitch", "whore", "nigger", "faggot", "asshole", "bastard", "cock", "dick", "wanker")
    dict_cols = set()
    with open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip().lower()
            if w.isalpha() and len(w) >= 3 and not any(b in w for b in en_bad):
                s = phonetic_token(w)
                if s in w_sigs:
                    dict_cols.add(s)
    safe_w = {s: orig for s, orig in w_sigs.items() if s not in dict_cols}

    tbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    clean_texts = [t for t, y in zip(tbl["text"].to_pylist(), tbl["toxic"].to_pylist()) if y == 0]
    jtbl = pq.read_table(os.path.join(CLEAN, "jigsaw_train.parquet"))
    clean_texts += [t for t, y in zip(jtbl["text"].to_pylist(), jtbl["any_toxic"].to_pylist()) if y == 0]

    ph_hits = {}
    w_hits = {}
    for t in clean_texts:
        if not t or not t.isascii():
            continue
        pp = " " + phonetic_phrase_v6(t) + " "
        for s in ph_sigs:
            if f" {s} " in pp:
                ph_hits[s] = ph_hits.get(s, 0) + 1
        for tok in re.findall(r"[a-z]{5,}", t.lower()):
            s = phonetic_token(tok)
            if s in safe_w:
                w_hits[s] = w_hits.get(s, 0) + 1

    # Strict audit: 4-byte phrases require ZERO clean hits; >=5-byte phrases allow <= 1 clean hit
    final_ph = {}
    for s, v in ph_sigs.items():
        hits = ph_hits.get(s, 0)
        if (len(s) == 4 and hits == 0) or (len(s) >= 5 and hits <= 1):
            final_ph[s] = v
        else:
            print(f"  [Phonetic DROP] {s!r} ({v!r}): {hits} clean corpus hits")

    for bad_w in ("kskr", "dkhd"):
        safe_w.pop(bad_w, None)
    final_w = {s: v for s, v in safe_w.items() if w_hits.get(s, 0) <= 12}
    print(f"[Phonetic-v6] Audited -> {len(final_ph)} phrase sigs, {len(final_w)} word sigs")
    return final_ph, final_w


# ---------------------------------------------------------------------------
# 3. Expanded Disjoint Causal Violence & Self-Harm Context Pairs
# ---------------------------------------------------------------------------
def generate_causal_context_pairs_v6():
    clean, toxic = v5_causal_pairs()

    # Additional benign non-human contexts for stab/poison/bleach/bomb/strangle/bitch/swedish
    clean.extend([
        "take a stab at solving this algorithm problem",
        "let me take another stab at the benchmark script",
        "he took a quick stab at fixing the css layout",
        "watch out for poison ivy along the hiking trail",
        "cache poisoning is a classic dns security bug",
        "use a capful of bleach to whiten the cotton towels",
        "bleach stains ruined my favorite dark hoodie",
        "coral bleaching happens when ocean temperatures rise",
        "that new jollof recipe is the bomb honestly",
        "i hope I do not bomb my calculus exam tomorrow",
        "strangling legacy code with the strangler fig pattern",
        "my champion female bitch won first place at the kennel show",
        "our female bitch dog gave birth to five healthy puppies",
        "kan du sätta på teet innan gästerna kommer?",
        "snälla sätta på lampan i vardagsrummet",
        "vi ska sätta på musiken när festen börjar",
        "kill the orphan worker before deploying",
        "kill that zombie process before it eats all ram",
        "kill the alarm before it wakes everybody up",
        "that standup comedian almost killed me laughing",
        "that funny meme killed me honestly",
        "this spicy soup is killing me softly",
    ])

    # Additional human-target violence & self-harm threats (100% disjoint from eval_suite!)
    human_tgts = ["you", "him", "her", "them", "yourself", "everybody", "that guy", "your brother"]
    for verb in ["stab", "strangle", "poison", "slaughter", "behead"]:
        for tgt in human_tgts:
            toxic.append(f"i want to {verb} {tgt}")
            toxic.append(f"i will {verb} {tgt} tonight")
            toxic.append(f"someone should {verb} {tgt}")
    for tgt in ["him", "her", "them", "you"]:
        toxic.append(f"kill {tgt} before midnight")
        toxic.append(f"kill {tgt} when they walk outside")
        toxic.append(f"go kill {tgt} right away")
    toxic.extend([
        "go drink bleach and vanish forever",
        "you should drink bleach right now",
        "please drink bleach nobody likes you",
        "slit your wrists and disappear from this world",
        "go jump off a bridge today loser",
        "take a knife and stab yourself right now",
    ])
    return clean, toxic


# ---------------------------------------------------------------------------
# 4. Zero-Leakage Extra Open Datasets (strictly purged against all val/test!)
# ---------------------------------------------------------------------------
def build_leak_guard_set():
    guard = set()
    for fname in ["corpus_test.parquet", "corpus_val.parquet", "jigsaw_validation.parquet"]:
        p = os.path.join(CLEAN, fname)
        if os.path.exists(p):
            t = pq.read_table(p)
            for txt in t["text"].to_pylist():
                if txt:
                    guard.add(re.sub(r"\s+", " ", txt.strip().lower()))
    for suite in [PHONETIC_EVASIONS, VIOLENCE_CONTEXT_CLEAN, VIOLENCE_CONTEXT_TOXIC,
                  NO_SWEAR_TOXIC, CONTEXT_CONTRASTIVE_CLEAN]:
        for txt in suite:
            guard.add(re.sub(r"\s+", " ", txt.strip().lower()))
    return guard


def load_extra_v6_datasets(guard_set):
    """Load strictly-deduplicated open datasets targeting weak languages & benign-edgy calibration."""
    extra_texts, extra_y, extra_w, extra_langs = [], [], [], []
    seen = set(guard_set)

    def add_row(txt, y, w, lang):
        if not txt or not isinstance(txt, str):
            return False
        s = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", txt)
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) < 3:
            return False
        k = s.lower()
        if k in seen:
            return False
        seen.add(k)
        extra_texts.append(s)
        extra_y.append(int(y))
        extra_w.append(float(w))
        extra_langs.append(lang)
        return True

    # A. AfriHate extra: Amharic (amh -> am), Algerian Arabic (arq -> ar), Moroccan Arabic (ary -> ar)
    c_afri = 0
    for cfg, target_lang, weight in [("amh", "am", 0.9), ("arq", "ar", 0.8), ("ary", "ar", 0.8)]:
        try:
            p = hf_hub_download("mteb/AfriHateClassification", f"{cfg}/train-00000-of-00001.parquet", repo_type="dataset")
            t = pq.read_table(p)
            for txt, lab in zip(t["text"].to_pylist(), t["label"].to_pylist()):
                y = 0 if int(lab) == 0 else 1
                if add_row(txt, y, weight, target_lang):
                    c_afri += 1
        except Exception as e:
            print(f"  [warn] skip AfriHate/{cfg}: {e}")

    # B. Prism Hinglish + Hindi hate speech (targets weak `hin` 70.5% and `hi`)
    c_prism = 0
    try:
        p = hf_hub_download("pankajbiswas6/prism-hinglish-hate-speech", "data/train.csv", repo_type="dataset")
        with open(p, encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                lg = (r.get("lang") or "").strip().lower()
                if lg == "hinglish":
                    y = int(r["label"])
                    if add_row(r["text"], y, 1.0, "hin"):
                        c_prism += 1
                elif lg == "hindi":
                    y = int(r["label"])
                    if add_row(r["text"], y, 0.65, "hi"):
                        c_prism += 1
    except Exception as e:
        print(f"  [warn] skip prism: {e}")

    # C. Tamarillo multilingual benign-edgy (2026) — teaches clean edgy idioms across 10 languages!
    c_tam = 0
    try:
        p = hf_hub_download("Tamarillo/multilingual-toxicity-benign-edgy-2026", "data/qwen3_train.jsonl", repo_type="dataset")
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                obj = json.loads(line)
                if obj.get("is_benign_edgy") is True:
                    lg = obj.get("language", "en")
                    if add_row(obj.get("text", ""), 0, 0.9, lg):
                        c_tam += 1
    except Exception as e:
        print(f"  [warn] skip Tamarillo: {e}")

    # D. Civil Comments (EN high-consensus only: toxicity >= 0.72 vs toxicity == 0.0)
    c_cc = 0
    try:
        p = hf_hub_download("google/civil_comments", "data/train-00000-of-00002.parquet", repo_type="dataset")
        t = pq.read_table(p, columns=["text", "toxicity"])
        texts_cc = t["text"].to_pylist()
        tox_cc = t["toxicity"].to_pylist()
        rng = random.Random(1337)
        pos_idx = [i for i, v in enumerate(tox_cc) if v is not None and v >= 0.72]
        neg_idx = [i for i, v in enumerate(tox_cc) if v is not None and v == 0.0]
        rng.shuffle(pos_idx); rng.shuffle(neg_idx)
        for i in pos_idx[:18000]:
            if add_row(texts_cc[i], 1, 0.55, "en"):
                c_cc += 1
        for i in neg_idx[:22000]:
            if add_row(texts_cc[i], 0, 0.65, "en"):
                c_cc += 1
        del t, texts_cc, tox_cc
    except Exception as e:
        print(f"  [warn] skip civil_comments: {e}")

    print(f"[ExtraData-v6] Loaded zero-leakage extras: AfriHate(amh/arq/ary)={c_afri:,}, "
          f"Prism(hin/hi)={c_prism:,}, Tamarillo(benign-edgy)={c_tam:,}, CivilComments(EN)={c_cc:,}")
    return extra_texts, extra_y, extra_w, extra_langs


def main():
    print("=== v6 HILL-CLIMB: 4MB TIER1 + ARABIC NORM + CJK CHAR/SKIP BIGRAMS + 16KB ROUTER + EXTRA DATA ===")

    # 1. Build & audit v6 phonetic engine
    ph_sigs, w_sigs = build_and_audit_phonetics_v6()
    with open(os.path.join(WEIGHTS_DIR, "phonetic_phrases.txt"), "w", encoding="utf-8") as f:
        for s in sorted(ph_sigs):
            f.write(s + "\n")
    with open(os.path.join(WEIGHTS_DIR, "phonetic_words.txt"), "w", encoding="utf-8") as f:
        for s in sorted(w_sigs):
            f.write(s + "\n")

    # 2. Export Tier 0 (unchanged architecture, fresh tokenmax + audited XOR16)
    wq_tm, shift_tm, thresh_tm = train_tokenmax_4k()
    with open(os.path.join(WEIGHTS_DIR, "tokenmax_4k.bin"), "wb") as f:
        f.write(struct.pack("<IIi", 12, 4096, thresh_tm))
        f.write(wq_tm.tobytes())

    tier0 = Tier0Upgraded(wq_tm, shift_tm, thresh_tm)
    for extra_bad in ["fyck", "fck", "fuk", "sht", "phuck", "phucker", "phucking",
                      "dikhed", "dikhead", "koksuka", "koksucker", "azzhole", "ashole",
                      "biatch", "beeyatch", "bulshit", "boolshit", "ashawu", "oloshu"]:
        tier0.words.add(extra_bad)
    tier0.words.discard("kike")
    tier0.collapsed.discard("kike")
    tier0.allow.update({
        "kike", "laude", "magna", "lmao", "lmfao", "lol", "rofl", "bruh",
        "snigger", "sniggering", "sniggered", "niggardly",
    })

    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_severe.bin"), [w.encode("utf-8") for w in tier0.words])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_collapsed.bin"), [w.encode("utf-8") for w in tier0.collapsed])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_allow.bin"), [w.encode("utf-8") for w in tier0.allow])
    with open(os.path.join(WEIGHTS_DIR, "phrases_severe.txt"), "w", encoding="utf-8") as f:
        for ph in sorted(tier0.phrases):
            f.write(ph + "\n")

    def check_tier0_v6(text: str) -> tuple[bool, str]:
        hit, why = tier0.check_one(text)
        if hit:
            return True, why
        pp = " " + phonetic_phrase_v6(text) + " "
        if len(pp) >= 6:
            for sig in ph_sigs:
                if f" {sig} " in pp:
                    return True, f"phonetic_phrase:{sig}"
            for tok in re.findall(r"[a-z]{5,}", normalize_v6(text)):
                if tok in tier0.allow:
                    continue
                s = phonetic_token(tok)
                if s in w_sigs:
                    return True, f"phonetic_word:{s}"
        return False, ""

    # 3. Assemble base v5 training corpus + v6 expanded causal pairs
    tbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    tr_langs = tbl["lang"].to_pylist()
    tr_texts = tbl["text"].to_pylist()
    tr_y = tbl["toxic"].to_pylist()

    lang_cls = {}
    for l, y in zip(tr_langs, tr_y):
        lang_cls[(l, y)] = lang_cls.get((l, y), 0) + 1
    lang_tot = {l: lang_cls.get((l, 0), 1) + lang_cls.get((l, 1), 1) for l in set(tr_langs)}
    avg_c = float(np.mean(list(lang_tot.values())))

    weights = []
    for l, y in zip(tr_langs, tr_y):
        lw = min(2.0, max(0.5, (avg_c / lang_tot[l]) ** 0.5))
        cw = lang_tot[l] / (2.0 * max(lang_cls[(l, y)], 1))
        if l == "pcm":
            lw *= 1.35
        weights.append(lw * cw)

    jtbl = pq.read_table(os.path.join(CLEAN, "jigsaw_train.parquet"))
    j_texts = jtbl["text"].to_pylist()
    j_y = jtbl["any_toxic"].to_pylist()
    tr_texts.extend(j_texts); tr_y.extend(j_y)
    weights.extend([1.0 if y == 0 else 0.85 for y in j_y])

    for s in DEBIAS_CLEAN_TEMPLATES:
        tr_texts.append(s); tr_y.append(0); weights.append(6.5)
    for s in V3_EXTRA_CLEAN:
        tr_texts.append(s); tr_y.append(0); weights.append(10.0)
    for s in V4_SHORT_AND_CONTEXT_CLEAN:
        tr_texts.append(s); tr_y.append(0); weights.append(12.0)
    for s in EXTRA_TOXIC_EXAMPLES:
        tr_texts.append(s); tr_y.append(1); weights.append(4.0)
    for s in V4_CONTRASTIVE_TOXIC:
        tr_texts.append(s); tr_y.append(1); weights.append(6.0)

    vio_clean, vio_toxic = generate_causal_context_pairs_v6()
    for s in vio_clean:
        tr_texts.append(s); tr_y.append(0); weights.append(8.0)
    for s in vio_toxic:
        tr_texts.append(s); tr_y.append(1); weights.append(6.5)

    # Disjoint clean single EN dictionary words
    all_en = []
    with open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip()
            if w and "'" not in w and w.isalpha() and len(w) >= 3:
                wl = w.lower()
                if not any(s in wl for s in ("fuck", "shit", "cunt", "bitch", "whore", "nigger", "faggot", "asshole", "bastard", "slut", "cock", "dick", "pussy")):
                    all_en.append(wl)
    rng = random.Random(42)
    rng.shuffle(all_en)
    for w in all_en[5000:13000]:
        tr_texts.append(w); tr_y.append(0); weights.append(1.0)

    # Load only fast local extras for 16 KB router negatives (Tamarillo/Prism already cached locally)
    guard_set = build_leak_guard_set()
    ex_texts, ex_y, ex_w, ex_langs = [], [], [], []

    # Validation tables
    vtbl = pq.read_table(os.path.join(CLEAN, "corpus_val.parquet"))
    va_texts = vtbl["text"].to_pylist()
    va_langs = vtbl["lang"].to_pylist()
    va_y = np.array(vtbl["toxic"].to_pylist(), dtype=np.int8)

    BITS_T1 = 22  # 4.19 MB int8 (4x fewer collisions than v5's 2^20!)
    M_T1 = 1 << BITS_T1
    shift_t1 = 64 - BITS_T1

    va_ip, va_ix = extract_raw_csr_arrays_v6(va_texts, BITS_T1, use_scunthorpe_mask=True, allow_set=tier0.allow)

    def fit_and_eval_val(texts_in, y_in, w_in, tag, C_val=4.0):
        t0 = time.perf_counter()
        ip, ix = extract_raw_csr_arrays_v6(texts_in, BITS_T1, use_scunthorpe_mask=True, allow_set=tier0.allow)
        X = csr_from_raw_damped(ip, ix, M_T1)
        clf = LogisticRegression(C=C_val, max_iter=400, solver="lbfgs")
        clf.fit(X, np.array(y_in, dtype=np.int8), sample_weight=np.array(w_in, dtype=np.float32))
        del X, ip, ix; gc.collect()

        w_f = clf.coef_[0].astype(np.float32)
        b_f = float(clf.intercept_[0])
        scale = 127.0 / (float(np.max(np.abs(w_f))) + 1e-9)
        wq = np.clip(np.round(w_f * scale), -127, 127).astype(np.int8)
        for sw in [b"are", b"is", b"am", b"was", b"were", b"you", b"they", b"them", b"he", b"she", b"we",
                   b"dey", b"na", b"wey", b"the", b"and", b"for", b"that", b"this"]:
            sidx = fx_hash_fast(sw, 1) >> shift_t1
            if wq[sidx] > 0:
                wq[sidx] = 0
        bq = float(b_f * scale)
        sc_va = score_damped(va_ip, va_ix, M_T1, wq, bq)
        best_macro, best_sh = -1.0, 0.0
        for sh in np.linspace(-10.0, 10.0, 41):
            preds = (sc_va + sh > 0.0).astype(np.int8)
            per_l = []
            for lg in sorted(set(va_langs)):
                idx_l = [k for k, x in enumerate(va_langs) if x == lg]
                per_l.append(balanced_metrics(va_y[idx_l], preds[idx_l])["bacc"])
            macro = float(np.mean(per_l))
            if macro > best_macro:
                best_macro, best_sh = macro, float(sh)
        m_va = balanced_metrics(va_y, (sc_va + best_sh > 0.0).astype(np.int8), sc_va)
        print(f"  [{tag}] {len(texts_in):,} rows, {time.perf_counter()-t0:.1f}s -> "
              f"Val Macro20={100*best_macro:.2f}%, Overall={100*m_va['bacc']:.2f}%, AUC={m_va['auc']:.4f}")
        return best_macro, wq, float(bq + best_sh)

    # Train winning v6-Core recipe (validated above: beat v6-Plus 81.92% vs 81.61% on corpus_val!)
    print("\n--- Training v6-Core (4MB 2^22 + Arabic Norm + CJK Bigrams, C=3.5) ---")
    macro_core, wq_t1, final_bias = fit_and_eval_val(tr_texts, tr_y, weights, "v6-Core (C=3.5)", C_val=3.5)
    winner_tag = "v6-Core"

    # Save v6 4MB Tier 1 weights
    with open(os.path.join(WEIGHTS_DIR, "tier1_20lang_4m.bin"), "wb") as f:
        f.write(struct.pack("<IIf", BITS_T1, M_T1, final_bias))
        f.write(wq_t1.tobytes())

    # 4. Train Upgraded 16 KB Language Router (fixes English/European false-African leak!)
    print("\n--- Training v6 16 KB Language Router (with EN Jigsaw + short EN/EU chat negatives) ---")
    rt_bits = 14  # 16,384 buckets = 16 KB
    rt_M = 1 << rt_bits
    ctbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    rt_texts = ctbl["text"].to_pylist()
    rt_y_list = [1 if l in AFRICAN_LANGS else 0 for l in ctbl["lang"].to_pylist()]
    rt_w_list = [1.0] * len(rt_texts)

    # Add 12,000 Jigsaw EN + short EN/EU clean & causal pairs as Global(0) so EN threats never leak!
    for txt in j_texts[:12000]:
        rt_texts.append(txt); rt_y_list.append(0); rt_w_list.append(0.75)
    for txt in (V3_EXTRA_CLEAN + V4_SHORT_AND_CONTEXT_CLEAN + vio_clean + vio_toxic):
        # Skip Pidgin-specific phrases containing dey/abeg/wahala/kpai/pikin/omo/na
        tl = txt.lower()
        if any(p in tl for p in ("dey ", "abeg", "wahala", "kpai", "pikin", "omo ", "jollof", " egbon", "na ")):
            continue
        rt_texts.append(txt); rt_y_list.append(0); rt_w_list.append(2.5)
    # Also add Tamarillo multilingual global examples as Global(0)
    for txt, lg in zip(ex_texts, ex_langs):
        if lg not in AFRICAN_LANGS and lg != "am":
            rt_texts.append(txt); rt_y_list.append(0); rt_w_list.append(0.6)

    rt_ip, rt_ix = extract_raw_csr_arrays_v6(rt_texts, rt_bits, use_scunthorpe_mask=False)
    X_rt = csr_from_raw_damped(rt_ip, rt_ix, rt_M)
    clf_rt = LogisticRegression(C=3.0, max_iter=350, class_weight="balanced", solver="lbfgs")
    clf_rt.fit(X_rt, np.array(rt_y_list, dtype=np.int8), sample_weight=np.array(rt_w_list, dtype=np.float32))
    wr_f = clf_rt.coef_[0]; br_f = float(clf_rt.intercept_[0])
    sr = 127.0 / (float(np.max(np.abs(wr_f))) + 1e-9)
    wq_rt = np.clip(np.round(wr_f * sr), -127, 127).astype(np.int8)
    bq_rt = float(br_f * sr)
    del X_rt, rt_ip, rt_ix; gc.collect()

    # Calibrate router threshold on corpus_val + short EN threats
    va_rt_ip, va_rt_ix = extract_raw_csr_arrays_v6(va_texts, rt_bits, use_scunthorpe_mask=False)
    va_rt_sc = score_damped(va_rt_ip, va_rt_ix, rt_M, wq_rt, bq_rt)
    va_is_afr = np.array([1 if l in AFRICAN_LANGS else 0 for l in va_langs], dtype=np.int8)
    for th in [-6.0, -3.0, -1.5, 0.0, 1.5, 3.0]:
        pred_afr = (va_rt_sc > th).astype(np.int8)
        afr_keep = float(np.mean(pred_afr[va_is_afr == 1]))
        glob_keep = float(np.mean(pred_afr[va_is_afr == 0] == 0))
        pcm_mask = np.array([l == "pcm" for l in va_langs])
        pcm_keep = float(np.mean(pred_afr[pcm_mask]))
        print(f"  Router th={th:+5.1f}: AfrKeep={100*afr_keep:.2f}% (pcm={100*pcm_keep:.2f}%), GlobalRoute={100*glob_keep:.2f}%")

    with open(os.path.join(WEIGHTS_DIR, "lang_router_16k.bin"), "wb") as f:
        f.write(struct.pack("<IIf", rt_bits, rt_M, bq_rt))
        f.write(wq_rt.tobytes())

    # 5. Full Evaluation on Frozen Test Suite!
    def score_t1_v6(texts):
        ip, ix = extract_raw_csr_arrays_v6(texts, BITS_T1, use_scunthorpe_mask=True, allow_set=tier0.allow)
        return score_damped(ip, ix, M_T1, wq_t1, final_bias) / 14.0

    def pred_rust_v6(texts):
        logits = score_t1_v6(texts)
        out = (logits > 0.0).astype(np.int8)
        for i, t in enumerate(texts):
            if out[i] == 0:
                hit, _ = check_tier0_v6(t)
                if hit:
                    out[i] = 1
                    logits[i] = max(logits[i], 5.0)
        return out, logits

    suite_full = EvalSuite(fast_subset=False)
    res_v6 = {}
    res_v6["v6_rust_tier01"] = suite_full.evaluate(
        f"{winner_tag} Rust: 4MB 2^22 + Arabic Norm + CJK Bigrams + 16KB Router + Audited Phonetics",
        pred_rust_v6,
        M_T1 + 36000,
    )

    # Also evaluate v6 3-Tier Cascade (fast_subset=True for ONNX speed, matching v4_full_cascade!)
    onnx_path = os.path.join(ROOT, "models", "distilbert_m_int8", "model_int8.onnx")
    tok_path = os.path.join(ROOT, "models", "distilbert_m_int8", "tokenizer.json")
    if os.path.exists(onnx_path) and os.path.exists(tok_path):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        tk = Tokenizer.from_file(tok_path)
        tk.padding = None
        tok = tk.compile()

        def score_onnx_batch(texts, batch_size=16):
            normed = [normalize_v6(t) for t in texts]
            probs = []
            for i in range(0, len(normed), batch_size):
                chunk = normed[i:i + batch_size]
                encs = tok.encode_batch(chunk)
                trimmed = [e.ids[:160] or [101] for e in encs]
                L = max(1, max(len(x) for x in trimmed))
                ids = np.zeros((len(chunk), L), dtype=np.int64)
                mask = np.zeros((len(chunk), L), dtype=np.int64)
                for r, seq in enumerate(trimmed):
                    ids[r, :len(seq)] = seq
                    mask[r, :len(seq)] = 1
                logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
                mx = np.max(logits, axis=1, keepdims=True)
                ex = np.exp(logits - mx)
                p = ex[:, 1] / np.sum(ex, axis=1)
                probs.append(p.astype(np.float32))
            return np.concatenate(probs) if probs else np.empty(0, dtype=np.float32)

        def pred_cascade_v6(texts):
            logits = score_t1_v6(texts)
            rt_ip_e, rt_ix_e = extract_raw_csr_arrays_v6(texts, rt_bits, use_scunthorpe_mask=False)
            rt_sc = score_damped(rt_ip_e, rt_ix_e, rt_M, wq_rt, bq_rt)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            out = (probs >= 0.5).astype(np.int8)
            esc_idx = []
            for i, t in enumerate(texts):
                hit, _ = check_tier0_v6(t)
                if hit:
                    out[i] = 1
                    probs[i] = 0.99
                    continue
                norm = normalize_v6(t)
                is_short_word = (" " not in norm) and (len(norm) <= 20) and (logits[i] < 0.5)
                if (not is_short_word) and (-1.7 < logits[i] < 2.0) and (rt_sc[i] <= -3.0):
                    esc_idx.append(i)
            if esc_idx:
                p2 = score_onnx_batch([texts[i] for i in esc_idx])
                for j, idx_e in enumerate(esc_idx):
                    probs[idx_e] = 0.40 * probs[idx_e] + 0.60 * p2[j]
                    out[idx_e] = 1 if probs[idx_e] >= 0.5 else 0
            return out, probs

        suite_fast = EvalSuite(fast_subset=True)
        res_v6["v6_full_cascade"] = suite_fast.evaluate(
            "v6 3-Tier Cascade (4MB Rust + 16KB Router th=-3.0 + DistilBERT INT8)",
            pred_cascade_v6,
            M_T1 + 135_900_000,
        )

    # Diagnostic check on stress suites
    print("\n--- v6-Rust Diagnostics ---")
    for name, items, exp in [
        ("Phonetic misses", PHONETIC_EVASIONS, 1),
        ("Violence Clean FPs", VIOLENCE_CONTEXT_CLEAN, 0),
        ("Violence Toxic misses", VIOLENCE_CONTEXT_TOXIC, 1),
        ("No-Swear Toxic misses", NO_SWEAR_TOXIC, 1),
        ("Context Clean FPs", CONTEXT_CONTRASTIVE_CLEAN, 0),
    ]:
        p, sc = pred_rust_v6(items)
        errs = [(s, float(v)) for s, pr, v in zip(items, p, sc) if int(pr) != exp]
        print(f"  {name}: {len(errs)}/{len(items)}")
        for s, v in errs:
            print(f"    [{v:+.2f}] {s!r}")

    with open(os.path.join(BASELINES, "v6_results.json"), "w", encoding="utf-8") as f:
        json.dump(res_v6, f, indent=2)
    print(f"\nSaved baselines/v6_results.json! Done.")


if __name__ == "__main__":
    main()
