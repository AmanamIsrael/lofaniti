#!/usr/bin/env python3
"""Record strict v0 baselines across all metrics into baselines/v0_baselines.json."""
import json
import os
import re
import sys
import unicodedata
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.eval_suite import EvalSuite, CLEAN, BASELINES

DICT_DIR = os.path.join(ROOT, "dictionaries")

HOMOGLYPHS = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u04bb": "h",
    "\u0455": "s", "\u043a": "k", "\u043c": "m", "\u0442": "t",
    "\u03b1": "a", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p", "\u03b9": "i",
    "@": "a", "4": "a", "3": "e", "1": "i", "!": "i", "0": "o", "$": "s", "5": "s",
    "7": "t", "+": "t",
})
ZERO_WIDTH = {0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0x00AD}
REPEAT2_RE = re.compile(r"(.)\1{2,}")
REPEAT1_RE = re.compile(r"(.)\1+")
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
SPACED_RE = re.compile(r"(?<!\w)(?:[a-z][\s._\-\*]){2,}[a-z](?!\w)")
CENSOR_RE = [
    re.compile(r"\bf[\*\._\-@u4]+c?k\b"),
    re.compile(r"\bs[\*\._\-h]+[\*i1!]t\b"),
    re.compile(r"\bb[\*\._\-i1!]+tch\b"),
    re.compile(r"\bc[\*u]+nt\b"),
    re.compile(r"\bm0?therf[\*u]+cker\b"),
    re.compile(r"\bbullsh[\*i1!]t\b"),
]

MASK64 = 0xFFFFFFFFFFFFFFFF
K1 = 0x9E3779B97F4A7C15
K2 = 0xBF58476D1CE4E5B9


def fx_hash_fast(data: bytes, seed: int = 0) -> int:
    h = (0x517CC1B727220A95 ^ seed) & MASK64
    for b in data:
        h = ((h ^ b) * K1) & MASK64
    h ^= h >> 33
    h = (h * K2) & MASK64
    h ^= h >> 29
    return h


def normalize_lofaniti(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    out = []
    has_latin = False
    for ch in s:
        cp = ord(ch)
        if cp in ZERO_WIDTH or unicodedata.category(ch) == "Mn":
            continue
        lc = ch.lower()
        if "a" <= lc <= "z":
            has_latin = True
        out.append(lc)
    s = "".join(out)
    if has_latin:
        s = s.translate(HOMOGLYPHS)
    return REPEAT2_RE.sub(r"\1\1", s)


# ---------------------------------------------------------------------------
# Baseline v0-A: Tier 0 Dictionary-Only (audited EN + PCM + 24-lang)
# ---------------------------------------------------------------------------
class Tier0DictBaseline:
    def __init__(self):
        en = json.load(open(os.path.join(DICT_DIR, "en.json"), encoding="utf-8"))
        pcm = json.load(open(os.path.join(DICT_DIR, "pcm.json"), encoding="utf-8"))
        ml = json.load(open(os.path.join(DICT_DIR, "multilingual.json"), encoding="utf-8"))
        allow = json.load(open(os.path.join(DICT_DIR, "allowlist.json"), encoding="utf-8"))

        self.allow = set(allow["scunthorpe_en"]) | set(allow["benign_pcm"])
        self.stems = en["severe_substr_stems"]
        self.words = set()
        self.collapsed = set()
        self.phrases = set()

        for term in en["severe"] + pcm["severe"]:
            nt = normalize_lofaniti(term)
            if " " in nt:
                self.phrases.add(nt)
            else:
                self.words.add(nt)
                c = REPEAT1_RE.sub(r"\1", nt)
                if len(c) >= 4:
                    self.collapsed.add(c)
        for lang, terms in ml["global_safe_by_lang"].items():
            for term in terms:
                nt = normalize_lofaniti(term)
                if " " in nt:
                    self.phrases.add(nt)
                else:
                    self.words.add(nt)
        self.words -= self.allow
        self.collapsed -= self.allow
        self.est_bytes = int((len(self.words) + len(self.collapsed)) * 2.5 + sum(len(p) for p in self.phrases))

    def check_one(self, text: str) -> int:
        if "*" in text:
            low = text.lower()
            for pat in CENSOR_RE:
                if pat.search(low):
                    return 1
        norm = normalize_lofaniti(text)
        # Multi-word severe phrases (like "thunder fire your papa", "god punish you")
        padded = f" {norm} "
        for ph in self.phrases:
            if f" {ph} " in padded:
                return 1
        # Spaced-out letters ("f u c k", "a s h a w o")
        for m in SPACED_RE.finditer(norm):
            joined = re.sub(r"[^a-z]", "", m.group(0))
            if joined in self.words or REPEAT1_RE.sub(r"\1", joined) in self.collapsed:
                return 1
        # Token checks
        for tok in WORD_RE.findall(norm):
            if tok in self.allow:
                continue
            if tok in self.words:
                return 1
            c = REPEAT1_RE.sub(r"\1", tok)
            if len(c) >= 4 and c in self.collapsed:
                return 1
            if len(tok) >= 5 and tok.isascii():
                for st in self.stems:
                    if st in tok:
                        return 1
        return 0

    def predict_batch(self, texts):
        preds = np.array([self.check_one(t) for t in texts], dtype=np.int8)
        return preds, None


# ---------------------------------------------------------------------------
# Baseline v0-B: Naive 20-Lang UTF-8 Int8 Linear (256 KB, NO debiasing/Jigsaw)
# ---------------------------------------------------------------------------
def build_v0_linear_20lang():
    BITS = 18
    M = 1 << BITS
    SHIFT = 64 - BITS

    tbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    tr_texts = tbl["text"].to_pylist()
    tr_y = np.array(tbl["toxic"].to_pylist(), dtype=np.int8)

    def featurize(texts):
        indptr, indices, data = [0], [], []
        for txt in texts:
            b = normalize_lofaniti(txt).encode("utf-8")
            padded = b" " + b + b" "
            L = len(padded)
            f = []
            for w in b.split():
                if len(w) >= 2:
                    f.append(fx_hash_fast(w, 1) >> SHIFT)
            for n in (3, 4, 5, 6):
                if L >= n:
                    for i in range(L - n + 1):
                        f.append(fx_hash_fast(padded[i:i+n], n) >> SHIFT)
            nf = len(f)
            if nf:
                inv = float(nf ** -0.5)
                indices.extend(f)
                data.extend([inv] * nf)
            indptr.append(len(indices))
        return csr_matrix((np.array(data, dtype=np.float32),
                           np.array(indices, dtype=np.int32),
                           np.array(indptr, dtype=np.int32)), shape=(len(texts), M))

    print("Training v0-B Naive 20-Lang UTF-8 Linear (256 KB)...")
    X_tr = featurize(tr_texts)
    clf = LogisticRegression(C=3.0, max_iter=300, solver="lbfgs")
    clf.fit(X_tr, tr_y)
    w_f = clf.coef_[0]
    b_f = float(clf.intercept_[0])
    scale = 127.0 / (float(np.max(np.abs(w_f))) + 1e-9)
    wq = np.clip(np.round(w_f * scale), -127, 127).astype(np.int8)
    bq = float(b_f * scale)

    def predict_batch(texts):
        X = featurize(texts)
        sc = (X @ wq.astype(np.float32)) + bq
        return (sc > 0.0).astype(np.int8), sc

    return predict_batch, M


# ---------------------------------------------------------------------------
# Baseline v0-C: Pretrained DistilBERT-Multilingual INT8 ONNX (130 MB)
# ---------------------------------------------------------------------------
def build_v0_onnx():
    import onnxruntime as ort
    from tokenizers import Tokenizer
    mdir = os.path.join(ROOT, "models", "distilbert_m_int8")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(os.path.join(mdir, "model_int8.onnx"), sess_options=opts,
                                providers=["CPUExecutionProvider"])
    t = Tokenizer.from_file(os.path.join(mdir, "tokenizer.json"))
    t.padding = None
    tok = t.compile()

    def predict_batch(texts, batch_size=16, max_len=96):
        probs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i+batch_size]
            encs = tok.encode_batch(chunk)
            trimmed = [e.ids[:max_len] for e in encs]
            L = max(1, max(len(x) for x in trimmed))
            ids = np.zeros((len(chunk), L), dtype=np.int64)
            mask = np.zeros((len(chunk), L), dtype=np.int64)
            for r, seq in enumerate(trimmed):
                ids[r, :len(seq)] = seq
                mask[r, :len(seq)] = 1
            logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs.extend((e[:, 1] / e.sum(axis=1)).tolist())
        arr = np.array(probs, dtype=np.float32)
        return (arr > 0.5).astype(np.int8), arr

    return predict_batch, os.path.getsize(os.path.join(mdir, "model_int8.onnx"))


def main():
    suite_full = EvalSuite(fast_subset=False)
    results = {}

    t0 = Tier0DictBaseline()
    results["v0_tier0_dict"] = suite_full.evaluate("v0-A: Tier 0 Dictionary-Only (Audited EN+PCM+24L)", t0.predict_batch, t0.est_bytes)

    lin_fn, lin_sz = build_v0_linear_20lang()
    results["v0_tier1_naive_20lang"] = suite_full.evaluate("v0-B: Tier 1 Naive 20-Lang UTF-8 Linear (256 KB)", lin_fn, lin_sz)

    # Run ONNX on fast stratified subset (1,200 across 20 langs + 800 Jigsaw + ALL HateCheck + ALL stress!)
    suite_fast = EvalSuite(fast_subset=True)
    onnx_fn, onnx_sz = build_v0_onnx()
    results["v0_tier2_distilbert_int8"] = suite_fast.evaluate("v0-C: Tier 2 DistilBERT-Multilingual INT8 ONNX (130 MB)", onnx_fn, onnx_sz)

    out_path = os.path.join(BASELINES, "v0_baselines.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved frozen v0 baselines to {out_path}")


if __name__ == "__main__":
    main()
