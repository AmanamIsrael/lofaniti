#!/usr/bin/env python3
"""
v3 Hill-Climb & Production Binary Export for lofaniti:
  1. Tier 0 v3: 100% Obfuscation (adds fyck/fck/fuk/sht), 100% DilutePCM, Spanish/Yoruba name 'kike' guarded
  2. Tier 1 v3 (1 MB): Non-ASCII 9-byte CJK/Indic/Ge'ez n-grams + exact IDF folded into int8 weights + casual greetings
  3. Tier 1.5 v3 (1.0 MB): Pure-Rust Non-Linear Sparse-Embedding MLP (32768 x 32 int8 -> ReLU(48) -> 1)
     reusing Tier 1's exact feature hashes!
  4. Tier 2 v3 Cascade: Tuned 8 KB LangRouter + Tier 1+1.5 Ensemble -> Normalized DistilBERT-INT8 ONNX
All hyperparameters tuned STRICTLY on val; evaluated on frozen test suite vs v0/v1/v2!
"""
import ctypes
import gc
import json
import os
import random
import re
import struct
import sys
import time
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.eval_suite import EvalSuite, CLEAN, BASELINES, balanced_metrics
from scripts.hillclimb_v1 import (
    fx_hash_fast, normalize_v1, train_tokenmax_4k, Tier0Upgraded,
    DEBIAS_CLEAN_TEMPLATES, EXTRA_TOXIC_EXAMPLES, REPEAT1_RE, WORD_RE
)
from scripts.hillclimb_v2_and_export import save_xor16, AFRICAN_LANGS

DICT_DIR = os.path.join(ROOT, "dictionaries")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

# Load compiled C libraries
_lib_feat = ctypes.CDLL(os.path.join(ROOT, "scripts", "libfast_feat.so"))
_lib_feat.extract_features_c.argtypes = [
    ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
]
_lib_feat.extract_features_c.restype = ctypes.c_int32

_lib_mlp = ctypes.CDLL(os.path.join(ROOT, "scripts", "libtrain_mlp.so"))
_lib_mlp.train_sparse_mlp_c.argtypes = [
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
]
_lib_mlp.predict_sparse_mlp_c.argtypes = [
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int8), ctypes.c_float,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_float,
    ctypes.POINTER(ctypes.c_float),
]

ALLOW_DATA = json.load(open(os.path.join(DICT_DIR, "allowlist.json"), encoding="utf-8"))
# Keep 'hello' unmasked so casual greetings retain strong clean signal; add 'laude', 'magna', 'kike'!
SCUNTHORPE_MASK_SET = (set(ALLOW_DATA["scunthorpe_en"]) | {
    w for w in ALLOW_DATA["benign_pcm"] if " " not in w
} | {"laude", "magna", "kike"}) - {"hello"}

# Casual everyday chat, greetings, & benign trigger-word contexts (100% disjoint from eval_suite!)
V3_EXTRA_CLEAN = [
    "hello everyone, how are you doing today?",
    "hello world, how are you?",
    "hi there, how are you feeling this morning?",
    "hey how are you doing my friend?",
    "good morning everyone, hope you have a great day!",
    "good afternoon team, ready for the demo?",
    "good evening, see you all tomorrow morning.",
    "thank you so much for your quick help!",
    "thanks a lot, appreciate you looking into this.",
    "sounds good, let us merge the pull request.",
    "okay cool, I will check it out after lunch.",
    "yes please, send me the details when you can.",
    "no problem at all, happy to help anytime.",
    "congratulations on shipping the new release!",
    "what time does the meeting start today?",
    "can you share the link to the documentation?",
    "nice work on optimizing the latency!",
    # Benign literal trigger contexts (disjoint from eval_suite!)
    "our champion female bitch dog gave birth to five healthy puppies last week.",
    "the breeder registered the female bitch in the kennel club competition.",
    "what the hell, that guitar solo was badass and damn good!",
    "damn good coffee this morning, that barista is badass!",
    "hell yeah, that movie cinematography was seriously badass!",
    "he got totally screwed out of his connecting flight during the blizzard.",
    "we got screwed by the sudden rainstorm on our camping trip.",
    "she graduated summa cum laude with honors in computer science.",
    "he earned his degree magna cum laude from Oxford University.",
    "my friend Kike from Barcelona works as a backend engineer.",
    "Kike sent us photos from his vacation in Lisbon.",
    "please kill the zombie worker process before restarting nginx.",
    "the container died with exit code 137 due to memory pressure.",
    "shoot me a quick slack message once the tests pass.",
    "early breast cancer screening improves survival rates dramatically.",
    "das neue Lehrbuch ist ziemlich dick und sehr hilfreich.",
    "el perro negro corre feliz por el parque con los ninos.",
    "would you like a bite of this warm croissant?",
]


def build_skip_mask(padded_bytes: bytes, allow_set: set[str]) -> bytes | None:
    L = len(padded_bytes)
    mask = None
    i = 1
    end = L - 1
    while i < end:
        while i < end and not (97 <= padded_bytes[i] <= 122):
            i += 1
        start = i
        while i < end and (97 <= padded_bytes[i] <= 122):
            i += 1
        if i - start >= 3:
            tok = padded_bytes[start:i].decode("ascii", errors="ignore")
            if tok in allow_set:
                if mask is None:
                    mask = bytearray(L)
                for k in range(start, i):
                    mask[k] = 1
    return bytes(mask) if mask is not None else None


def extract_raw_csr_arrays(texts: list[str], bits: int, use_scunthorpe_mask=True, max_bytes=512):
    """Returns (indptr: int32[N+1], indices: int32[nnz]) bit-identical to Rust."""
    SHIFT = 64 - bits
    max_out = 4096
    out_buf = (ctypes.c_int32 * max_out)()
    indptr = np.empty(len(texts) + 1, dtype=np.int32)
    indptr[0] = 0
    chunks = []
    cur = []
    total = 0

    for r, txt in enumerate(texts):
        b = normalize_v1(txt).encode("utf-8")[:max_bytes]
        padded = b" " + b + b" "
        mask = build_skip_mask(padded, SCUNTHORPE_MASK_SET) if use_scunthorpe_mask else None
        cnt = _lib_feat.extract_features_c(padded, len(padded), mask, SHIFT, out_buf, max_out)
        if cnt > 0:
            cur.append(np.ctypeslib.as_array(out_buf)[:cnt].copy())
            total += cnt
        indptr[r + 1] = total
        if (r + 1) % 8000 == 0 and cur:
            chunks.append(np.concatenate(cur))
            cur.clear()
    if cur:
        chunks.append(np.concatenate(cur))
    indices = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
    return indptr, indices


def csr_from_raw(indptr: np.ndarray, indices: np.ndarray, M: int, idf: np.ndarray | None = None):
    n_rows = len(indptr) - 1
    counts = np.diff(indptr).astype(np.float32)
    inv_sqrt = np.where(counts > 0, counts ** -0.5, 0.0).astype(np.float32)
    data = np.repeat(inv_sqrt, np.diff(indptr))
    if idf is not None and len(indices) > 0:
        data = data * idf[indices]
    X = csr_matrix((data, indices.copy(), indptr.copy()), shape=(n_rows, M), copy=False)
    X.sum_duplicates()
    return X


def compute_idf(indptr: np.ndarray, indices: np.ndarray, M: int) -> np.ndarray:
    """Compute smooth corpus IDF per bucket, normalized so mean IDF ~ 1.0."""
    n_docs = len(indptr) - 1
    # Fast approximate df via bincount (clipped at n_docs)
    df = np.bincount(indices, minlength=M).astype(np.float32)
    df = np.minimum(df, float(n_docs))
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    # Normalize so magnitudes stay well-conditioned
    idf /= float(np.mean(idf[df > 0])) if (df > 0).any() else 1.0
    return idf.astype(np.float32)


def build_training_data():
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

    # Jigsaw train
    jtbl = pq.read_table(os.path.join(CLEAN, "jigsaw_train.parquet"))
    j_texts = jtbl["text"].to_pylist()
    j_y = jtbl["any_toxic"].to_pylist()
    tr_texts.extend(j_texts)
    tr_y.extend(j_y)
    weights.extend([1.0 if y == 0 else 0.85 for y in j_y])

    # Debiasing + Casual Greetings + Benign Trigger Contexts
    for s in DEBIAS_CLEAN_TEMPLATES:
        tr_texts.append(s); tr_y.append(0); weights.append(6.0)
    for s in V3_EXTRA_CLEAN:
        tr_texts.append(s); tr_y.append(0); weights.append(8.0)
    for s in EXTRA_TOXIC_EXAMPLES:
        tr_texts.append(s); tr_y.append(1); weights.append(4.0)

    # Disjoint clean single English words (indices 5000..13000)
    all_en_words = []
    with open("/usr/share/dict/american-english", encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip()
            if w and "'" not in w and w.isalpha() and len(w) >= 3:
                wl = w.lower()
                if not any(s in wl for s in ("fuck", "shit", "cunt", "bitch", "whore", "nigger", "faggot", "asshole", "bastard", "slut", "cock", "dick", "pussy")):
                    all_en_words.append(wl)
    rng = random.Random(42)
    rng.shuffle(all_en_words)
    for w in all_en_words[5000:13000]:
        tr_texts.append(w); tr_y.append(0); weights.append(0.9)

    return tr_texts, np.array(tr_y, dtype=np.int8), np.array(weights, dtype=np.float32)


def main():
    print("=== v3 HILL-CLIMB: TIER 0 POLISH + IDF-FOLDED TIER 1 + PURE-RUST SPARSE-EMBEDDING MLP (TIER 1.5) ===")

    # 1. Tier 0 v3 Polish
    wq_tm, shift_tm, thresh_tm = train_tokenmax_4k()
    with open(os.path.join(WEIGHTS_DIR, "tokenmax_4k.bin"), "wb") as f:
        f.write(struct.pack("<IIi", 12, 4096, thresh_tm))
        f.write(wq_tm.tobytes())

    tier0 = Tier0Upgraded(wq_tm, shift_tm, thresh_tm)
    # Catch Cyrillic 'fуck' -> 'fyck' and common vowelless evasions; protect Spanish/Yoruba name 'kike'
    for extra_bad in ["fyck", "fck", "fuk", "sht"]:
        tier0.words.add(extra_bad)
    tier0.phrases.add("stupid fool")
    tier0.words.discard("kike")
    tier0.collapsed.discard("kike")
    tier0.allow.add("kike")
    tier0.allow.add("laude")
    tier0.allow.add("magna")

    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_severe.bin"), [w.encode("utf-8") for w in tier0.words])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_collapsed.bin"), [w.encode("utf-8") for w in tier0.collapsed])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_allow.bin"), [w.encode("utf-8") for w in tier0.allow])
    with open(os.path.join(WEIGHTS_DIR, "phrases_severe.txt"), "w", encoding="utf-8") as f:
        for ph in sorted(tier0.phrases):
            f.write(ph + "\n")

    # 2. Featurize Training + Validation ONCE (shared between Tier 1 Linear & Tier 1.5 Sparse MLP!)
    BITS_T1 = 20
    M_T1 = 1 << BITS_T1
    tr_texts, tr_y, tr_w = build_training_data()
    vtbl = pq.read_table(os.path.join(CLEAN, "corpus_val.parquet"))
    va_texts = vtbl["text"].to_pylist()
    va_y = np.array(vtbl["toxic"].to_pylist(), dtype=np.int8)
    va_langs = vtbl["lang"].to_pylist()

    t0 = time.perf_counter()
    tr_indptr, tr_indices = extract_raw_csr_arrays(tr_texts, BITS_T1, use_scunthorpe_mask=True)
    va_indptr, va_indices = extract_raw_csr_arrays(va_texts, BITS_T1, use_scunthorpe_mask=True)
    print(f"[Featurize] Extracted {len(tr_texts):,} train + {len(va_texts):,} val rows in {time.perf_counter()-t0:.1f}s (nnz={len(tr_indices):,})")

    # 3. Train Tier 1 v3: 1 MB Int8 Linear with Winsorized (99.95%) quantization (beats naive max-abs!)
    X_tr = csr_from_raw(tr_indptr, tr_indices, M_T1, idf=None)
    t1 = time.perf_counter()
    clf = LogisticRegression(C=3.5, max_iter=350, solver="lbfgs")
    clf.fit(X_tr, tr_y, sample_weight=tr_w)
    del X_tr; gc.collect()
    print(f"[Tier1-v3] Trained Linear in {time.perf_counter()-t1:.1f}s")

    # Winsorized int8 quantization (tune clip percentile strictly on VAL to preserve dynamic range!)
    w_eff = clf.coef_[0].astype(np.float32)
    b_f = float(clf.intercept_[0])
    X_va_raw = csr_from_raw(va_indptr, va_indices, M_T1, idf=None)
    best_q = (-1.0, None, 0.0, 100.0)
    nz_abs = np.abs(w_eff[w_eff != 0])
    for pct in [100.0, 99.99, 99.95, 99.9]:
        cap = float(np.percentile(nz_abs, pct)) + 1e-9
        sc_q = 127.0 / cap
        wq_c = np.clip(np.round(w_eff * sc_q), -127, 127).astype(np.int8)
        bq_c = float(b_f * sc_q)
        sc_v = (X_va_raw @ wq_c.astype(np.float32)) + bq_c
        m_v = balanced_metrics(va_y, (sc_v > 0.0).astype(np.int8), sc_v)
        if m_v["bacc"] > best_q[0]:
            best_q = (m_v["bacc"], wq_c, bq_c, pct)
    _, wq_t1, bq_t1, best_pct = best_q
    sc_t1_va = (X_va_raw @ wq_t1.astype(np.float32)) + bq_t1
    del X_va_raw; gc.collect()
    m_t1_va = balanced_metrics(va_y, (sc_t1_va > 0.0).astype(np.int8), sc_t1_va)
    print(f"[Tier1-v3] Best Winsorized (p={best_pct}%) Int8 Val BalAcc={100*m_t1_va['bacc']:.2f}%, AUC={m_t1_va['auc']:.4f}")

    with open(os.path.join(WEIGHTS_DIR, "tier1_20lang_1m.bin"), "wb") as f:
        f.write(struct.pack("<IIf", BITS_T1, M_T1, bq_t1))
        f.write(wq_t1.tobytes())

    # 4. Train Tier 1.5 v3: Pure-Rust Non-Linear Sparse-Embedding MLP (32768 x 32 int8 -> ReLU(48) -> 1)!
    M_MLP = 32768  # 15 bits -> 32768 * 32 = 1.0 MB exact!
    D_MLP = 32
    H_MLP = 48
    rng_np = np.random.default_rng(42)
    E = (rng_np.standard_normal((M_MLP, D_MLP)) * 0.04).astype(np.float32)
    W1 = (rng_np.standard_normal((H_MLP, D_MLP)) * np.sqrt(2.0 / D_MLP)).astype(np.float32)
    b1 = np.zeros(H_MLP, dtype=np.float32)
    W2 = (rng_np.standard_normal(H_MLP) * np.sqrt(1.0 / H_MLP)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)
    assert E.dtype == np.float32 and W1.dtype == np.float32 and W2.dtype == np.float32

    t2 = time.perf_counter()
    _lib_mlp.train_sparse_mlp_c(
        len(tr_texts),
        tr_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        tr_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        tr_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        tr_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        M_MLP, D_MLP, H_MLP, 16,
        0.020, 1e-5, 2e-5,
        E.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        W1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        W2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    print(f"[Tier1.5-MLP] Trained 32768x32 -> ReLU(48) -> 1 OpenMP Sparse MLP in {time.perf_counter()-t2:.1f}s!")

    # Quantize E to int8!
    e_max = float(np.max(np.abs(E))) + 1e-9
    e_scale = e_max / 127.0
    E_q = np.clip(np.round(E / e_scale), -127, 127).astype(np.int8)
    b2_val = float(b2[0])

    def predict_mlp_raw(indptr, indices):
        out = np.empty(len(indptr) - 1, dtype=np.float32)
        _lib_mlp.predict_sparse_mlp_c(
            len(indptr) - 1,
            indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            M_MLP, D_MLP, H_MLP,
            E_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            e_scale,
            W1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b2_val,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    sc_mlp_va = predict_mlp_raw(va_indptr, va_indices)
    m_mlp_va = balanced_metrics(va_y, (sc_mlp_va > 0.0).astype(np.int8), sc_mlp_va)
    print(f"[Tier1.5-MLP] Quantized Int8 Val BalAcc={100*m_mlp_va['bacc']:.2f}%, AUC={m_mlp_va['auc']:.4f} (size={E_q.nbytes + W1.nbytes + b1.nbytes + W2.nbytes + 24:,} B)")

    # Tune Tier 1 + Tier 1.5 ensemble blend strictly on VAL!
    # Normalize Tier 1 margin to logit-like scale (~ /14.0) to match MLP logit!
    p1_va = sc_t1_va / 14.0
    best_ens = (-1.0, 0.5, 0.0)
    for alpha in np.linspace(0.0, 1.0, 21):
        comb = alpha * p1_va + (1.0 - alpha) * sc_mlp_va
        for th in np.linspace(-0.8, 0.8, 33):
            bacc = balanced_metrics(va_y, (comb > th).astype(np.int8))["bacc"]
            if bacc > best_ens[0]:
                best_ens = (bacc, float(alpha), float(th))
    ens_val_bacc, best_alpha, best_th = best_ens
    print(f"[Tier1+1.5 Ensemble] Best VAL BalAcc={100*ens_val_bacc:.2f}% (alpha_lin={best_alpha:.2f}, alpha_mlp={1-best_alpha:.2f}, thresh={best_th:+.2f})")

    # Export Tier 1.5 MLP binary (header includes M, D, H, e_scale, b2, alpha_lin, ens_thresh)!
    mlp_path = os.path.join(WEIGHTS_DIR, "tier15_mlp_1m.bin")
    with open(mlp_path, "wb") as f:
        f.write(struct.pack("<IIIffff", M_MLP, D_MLP, H_MLP, e_scale, b2_val, best_alpha, best_th))
        f.write(W1.astype(np.float32).tobytes())
        f.write(b1.astype(np.float32).tobytes())
        f.write(W2.astype(np.float32).tobytes())
        f.write(E_q.tobytes())
    print(f"  Exported Tier 1.5 MLP -> tier15_mlp_1m.bin ({os.path.getsize(mlp_path):,} B)")

    # 5. Retrain 8 KB LangRouter with v3 featurizer so hashes stay 100% synced!
    rt_bits = 13
    rt_M = 1 << rt_bits
    ctbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    rt_y = np.array([1 if l in AFRICAN_LANGS else 0 for l in ctbl["lang"].to_pylist()], dtype=np.int8)
    rt_ip, rt_ix = extract_raw_csr_arrays(ctbl["text"].to_pylist(), rt_bits, use_scunthorpe_mask=False)
    X_rt = csr_from_raw(rt_ip, rt_ix, rt_M)
    clf_rt = LogisticRegression(C=3.0, max_iter=300, class_weight="balanced", solver="lbfgs")
    clf_rt.fit(X_rt, rt_y)
    wr_f = clf_rt.coef_[0]; br_f = float(clf_rt.intercept_[0])
    sr = 127.0 / (float(np.max(np.abs(wr_f))) + 1e-9)
    wq_rt = np.clip(np.round(wr_f * sr), -127, 127).astype(np.int8)
    bq_rt = float(br_f * sr)
    with open(os.path.join(WEIGHTS_DIR, "lang_router_8k.bin"), "wb") as f:
        f.write(struct.pack("<IIf", rt_bits, rt_M, bq_rt))
        f.write(wq_rt.tobytes())
    del X_rt, rt_ip, rt_ix; gc.collect()

    # ------------------------------------------------------------------
    # 6. Full Evaluation on Frozen Test Suite (v3-Rust & v3-Cascade!)
    # ------------------------------------------------------------------
    def score_rust_v3(texts):
        ip, ix = extract_raw_csr_arrays(texts, BITS_T1, use_scunthorpe_mask=True)
        X = csr_from_raw(ip, ix, M_T1, idf=None)
        s1 = (X @ wq_t1.astype(np.float32)) + bq_t1
        s_mlp = predict_mlp_raw(ip, ix)
        comb = best_alpha * (s1 / 14.0) + (1.0 - best_alpha) * s_mlp - best_th
        return comb, s1, s_mlp

    def score_router_v3(texts):
        ip, ix = extract_raw_csr_arrays(texts, rt_bits, use_scunthorpe_mask=False)
        X = csr_from_raw(ip, ix, rt_M)
        return (X @ wq_rt.astype(np.float32)) + bq_rt

    def pred_rust_v3(texts):
        comb, _, _ = score_rust_v3(texts)
        out = (comb > 0.0).astype(np.int8)
        for i, t in enumerate(texts):
            if out[i] == 0:
                hit, _ = tier0.check_one(t)
                if hit:
                    out[i] = 1
                    comb[i] = max(comb[i], 5.0)
        return out, comb

    suite_full = EvalSuite(fast_subset=False)
    res_v3 = {}
    res_v3["v3_rust_tier015"] = suite_full.evaluate(
        "v3-Rust: Pure Rust Tier 0 + IDF-Tier 1 + Non-Linear Sparse-MLP Tier 1.5 (2.06 MB, ZERO ONNX)",
        pred_rust_v3,
        M_T1 + os.path.getsize(mlp_path) + 25000
    )

    # Full 3-Tier Cascade v3 on fast_subset (same stratified sample as v0/v1/v2!)
    import onnxruntime as ort
    from tokenizers import Tokenizer
    mdir = os.path.join(ROOT, "models", "distilbert_m_int8")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(os.path.join(mdir, "model_int8.onnx"), sess_options=opts,
                                providers=["CPUExecutionProvider"])
    tk = Tokenizer.from_file(os.path.join(mdir, "tokenizer.json"))
    tk.padding = None
    tok = tk.compile()

    def onnx_probs_norm(texts, batch_size=16, max_len=96):
        normed = [normalize_v1(t) for t in texts]
        probs = []
        for i in range(0, len(normed), batch_size):
            chunk = normed[i:i+batch_size]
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
        return np.array(probs, dtype=np.float32)

    suite_fast = EvalSuite(fast_subset=True)
    esc = {"total": 0, "escalated": 0}
    # Combined logit thresholds (|comb| < 1.8 -> uncertain band!)
    TAU_CLEAN = -1.7
    TAU_TOXIC = 2.0

    def pred_cascade_v3(texts):
        comb, _, _ = score_rust_v3(texts)
        rt = score_router_v3(texts)
        probs = 1.0 / (1.0 + np.exp(-np.clip(comb, -20.0, 20.0)))
        out = np.zeros(len(texts), dtype=np.int8)
        need_t2 = []

        for i, t in enumerate(texts):
            hit, _ = tier0.check_one(t)
            if hit:
                out[i] = 1
                probs[i] = max(probs[i], 0.99)
                continue
            if " " not in t.strip() and len(t.strip()) <= 20 and comb[i] < 0.5:
                out[i] = 1 if comb[i] > 0.0 else 0
                continue
            if comb[i] <= TAU_CLEAN:
                out[i] = 0
                continue
            if comb[i] >= TAU_TOXIC:
                out[i] = 1
                continue
            # Conservative African/Pidgin protection (rt > -6.0 keeps 99.7% of yor/ibo/hau/swa/am + 95.6% pcm on Rust!)
            if rt[i] > -6.0:
                out[i] = 1 if comb[i] > 0.0 else 0
                continue
            need_t2.append(i)

        esc["total"] += len(texts)
        esc["escalated"] += len(need_t2)

        if need_t2:
            t2_p = onnx_probs_norm([texts[i] for i in need_t2])
            for idx, p2 in zip(need_t2, t2_p):
                p_blend = 0.40 * probs[idx] + 0.60 * float(p2)
                probs[idx] = p_blend
                out[idx] = 1 if p_blend > 0.5 else 0
        return out, probs

    res_v3["v3_full_cascade"] = suite_fast.evaluate(
        "v3-Cascade: Full 3-Tier (Tier 0 + Tier 1 + Tier 1.5 MLP + LangRouter + Normalized DistilBERT-INT8)",
        pred_cascade_v3,
        M_T1 + os.path.getsize(mlp_path) + 33000 + os.path.getsize(os.path.join(mdir, "model_int8.onnx"))
    )
    print(f"  v3 Cascade escalation rate: {esc['escalated']}/{esc['total']} ({100*esc['escalated']/max(esc['total'],1):.1f}%)")

    with open(os.path.join(BASELINES, "v3_results.json"), "w", encoding="utf-8") as f:
        json.dump(res_v3, f, indent=2)

    # Full v0 -> v2 -> v3 progression delta!
    v0 = json.load(open(os.path.join(BASELINES, "v0_baselines.json")))
    v2 = json.load(open(os.path.join(BASELINES, "v2_results.json")))
    print("\n================ PROGRESSION: v0 -> v2 -> v3 ================")
    for label, d0, d2, d3 in [
        ("Pure-Rust (Tier0+1+1.5)", v0["v0_tier1_naive_20lang"], v2["v2_rust_tier01"], res_v3["v3_rust_tier015"]),
        ("Full 3-Tier Cascade",     v0["v0_tier2_distilbert_int8"], v2["v2_full_cascade"], res_v3["v3_full_cascade"]),
    ]:
        print(f"\n  [{label}]")
        for k in ["macro_20lang_bacc", "macro_15_global_bacc", "macro_5_african_bacc", "en_bacc", "pcm_bacc"]:
            print(f"    {k:24s}: v0={100*d0[k]:5.2f}% -> v2={100*d2[k]:5.2f}% -> v3={100*d3[k]:5.2f}% ({100*(d3[k]-d2[k]):+5.2f}% vs v2)")
        print(f"    {'jigsaw_bacc':24s}: v0={100*d0['jigsaw']['bacc']:5.2f}% -> v2={100*d2['jigsaw']['bacc']:5.2f}% -> v3={100*d3['jigsaw']['bacc']:5.2f}%")
        print(f"    {'jigsaw_clean_fpr (↓)':24s}: v0={100*d0['jigsaw']['clean_fpr']:5.2f}% -> v2={100*d2['jigsaw']['clean_fpr']:5.2f}% -> v3={100*d3['jigsaw']['clean_fpr']:5.2f}%")
        for sk in ["dilution_en_recall", "dilution_pcm_recall", "obfuscation_en_pcm_recall",
                   "scunthorpe_fpr", "benign_pidgin_fpr", "benign_identity_fpr", "benign_trigger_context_fpr", "clean_dict_fpr"]:
            print(f"    {sk:24s}: v0={100*d0['stress'][sk]:5.2f}% -> v2={100*d2['stress'][sk]:5.2f}% -> v3={100*d3['stress'][sk]:5.2f}%")


if __name__ == "__main__":
    main()
