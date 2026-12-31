#!/usr/bin/env python3
"""
Phase 4 Hill-Climb (v2) + Production Binary Weight Export for lofaniti Rust crate:
  1. Scunthorpe-masked Tier 1 n-grams (eliminates interior false triggers on allowlisted words!)
  2. Per-language class-balanced weighting (fixes AfriHate_pcm 38/62 skew!)
  3. 8 KB Learned Language-Group Router (African/Pidgin/Amharic vs 14 Global languages -> ~98% routing!)
  4. Calibrated 3-Tier Cascade (Tier 0 + Tier 1 + Router-Gated Normalized DistilBERT-INT8)
  5. Exports all compact binary weight files to weights/ for zero-copy Rust loading!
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
import unicodedata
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

DICT_DIR = os.path.join(ROOT, "dictionaries")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

# Load fast C featurizer (bit-identical to Rust!)
_lib = ctypes.CDLL(os.path.join(ROOT, "scripts", "libfast_feat.so"))
_lib.extract_features_c.argtypes = [
    ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p,
    ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
]
_lib.extract_features_c.restype = ctypes.c_int32

ALLOW_DATA = json.load(open(os.path.join(DICT_DIR, "allowlist.json"), encoding="utf-8"))
SCUNTHORPE_MASK_SET = set(ALLOW_DATA["scunthorpe_en"]) | {
    w for w in ALLOW_DATA["benign_pcm"] if " " not in w
}


def build_skip_mask(padded_bytes: bytes, allow_set: set[str]) -> bytes | None:
    """Mark byte positions belonging to allowlisted Scunthorpe/benign tokens so raw substrings aren't hashed."""
    if not allow_set:
        return None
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


def featurize_fast_csr(texts: list[str], bits: int, use_scunthorpe_mask=True, max_bytes=512):
    M = 1 << bits
    SHIFT = 64 - bits
    max_out = 4096
    out_buf = (ctypes.c_int32 * max_out)()
    indptr = np.empty(len(texts) + 1, dtype=np.int32)
    indptr[0] = 0
    # First pass into flat Python/numpy chunks to keep peak RAM < 300 MB!
    chunks_idx = []
    chunks_dat = []
    chunk_i = []
    chunk_d = []
    total = 0

    for r, txt in enumerate(texts):
        b = normalize_v1(txt).encode("utf-8")[:max_bytes]
        padded = b" " + b + b" "
        mask = build_skip_mask(padded, SCUNTHORPE_MASK_SET) if use_scunthorpe_mask else None
        cnt = _lib.extract_features_c(padded, len(padded), mask, SHIFT, out_buf, max_out)
        if cnt > 0:
            arr = np.ctypeslib.as_array(out_buf)[:cnt].copy()
            chunk_i.append(arr)
            chunk_d.append(np.full(cnt, float(cnt ** -0.5), dtype=np.float32))
            total += cnt
        indptr[r + 1] = total
        if (r + 1) % 8000 == 0 and chunk_i:
            chunks_idx.append(np.concatenate(chunk_i))
            chunks_dat.append(np.concatenate(chunk_d))
            chunk_i.clear()
            chunk_d.clear()

    if chunk_i:
        chunks_idx.append(np.concatenate(chunk_i))
        chunks_dat.append(np.concatenate(chunk_d))
    indices = np.concatenate(chunks_idx) if chunks_idx else np.empty(0, dtype=np.int32)
    data = np.concatenate(chunks_dat) if chunks_dat else np.empty(0, dtype=np.float32)
    del chunks_idx, chunks_dat, chunk_i, chunk_d
    X = csr_matrix((data, indices, indptr), shape=(len(texts), M), copy=False)
    X.sum_duplicates()
    return X


# ---------------------------------------------------------------------------
# Build collision-free 32-bit XOR filter binary (bit-identical to Rust!)
# ---------------------------------------------------------------------------
def build_xor16(keys: list[bytes]):
    keys = sorted(set(k for k in keys if k))
    n = len(keys)
    seg_len = max(8, int(np.ceil(1.25 * n / 3.0)) + 24)
    size = seg_len * 3

    for seed in range(2000):
        h0 = np.empty(n, dtype=np.int32)
        h1 = np.empty(n, dtype=np.int32)
        h2 = np.empty(n, dtype=np.int32)
        fp = np.empty(n, dtype=np.uint32)
        counts = np.zeros(size, dtype=np.int32)
        xors = np.zeros(size, dtype=np.int32)

        for i, k in enumerate(keys):
            hv = fx_hash_fast(k, seed)
            s0 = (hv & 0xFFFFFFFF) % seg_len
            s1 = seg_len + (((hv >> 21) & 0xFFFFFFFF) % seg_len)
            s2 = 2 * seg_len + (((hv >> 42) & 0xFFFFFFFF) % seg_len)
            h0[i], h1[i], h2[i] = s0, s1, s2
            fp[i] = ((hv ^ (hv >> 32)) & 0xFFFFFFFF) or 1
            counts[s0] += 1; xors[s0] ^= i
            counts[s1] += 1; xors[s1] ^= i
            counts[s2] += 1; xors[s2] ^= i

        queue = [pos for pos in range(size) if counts[pos] == 1]
        stack = []
        head = 0
        while head < len(queue):
            pos = queue[head]
            head += 1
            if counts[pos] != 1:
                continue
            ki = xors[pos]
            stack.append((ki, pos))
            for slot in (h0[ki], h1[ki], h2[ki]):
                counts[slot] -= 1
                xors[slot] ^= ki
                if counts[slot] == 1:
                    queue.append(slot)

        if len(stack) == n:
            table = np.zeros(size, dtype=np.uint32)
            for ki, pos in reversed(stack):
                val = int(fp[ki])
                for slot in (h0[ki], h1[ki], h2[ki]):
                    if slot != pos:
                        val ^= int(table[slot])
                table[pos] = val
            for i in range(n):
                assert (table[h0[i]] ^ table[h1[i]] ^ table[h2[i]]) == fp[i]
            return seed, seg_len, table
    raise RuntimeError(f"XOR32 failed for {n} keys")


def save_xor16(path: str, keys: list[bytes]):
    seed, seg_len, table = build_xor16(keys)
    with open(path, "wb") as f:
        f.write(struct.pack("<II", seed, seg_len))
        f.write(table.tobytes())
    print(f"  Exported XOR32 ({len(set(keys)):,} keys) -> {os.path.basename(path)} ({os.path.getsize(path):,} B)")


# ---------------------------------------------------------------------------
# 1. Train 8 KB African/Pidgin/Amharic vs Global Language Router!
# ---------------------------------------------------------------------------
AFRICAN_LANGS = {"pcm", "yor", "ibo", "hau", "swa", "am"}


def train_lang_router_8k():
    BITS = 13  # 8,192 bytes = 8 KB!
    M = 1 << BITS
    tbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    langs = tbl["lang"].to_pylist()
    texts = tbl["text"].to_pylist()
    y = np.array([1 if l in AFRICAN_LANGS else 0 for l in langs], dtype=np.int8)

    t0 = time.perf_counter()
    X_tr = featurize_fast_csr(texts, BITS, use_scunthorpe_mask=False)
    clf = LogisticRegression(C=3.0, max_iter=300, class_weight="balanced", solver="lbfgs")
    clf.fit(X_tr, y)
    w_f = clf.coef_[0]
    b_f = float(clf.intercept_[0])
    scale = 127.0 / (float(np.max(np.abs(w_f))) + 1e-9)
    wq = np.clip(np.round(w_f * scale), -127, 127).astype(np.int8)
    bq = float(b_f * scale)

    vtbl = pq.read_table(os.path.join(CLEAN, "corpus_val.parquet"))
    vy = np.array([1 if l in AFRICAN_LANGS else 0 for l in vtbl["lang"].to_pylist()], dtype=np.int8)
    X_va = featurize_fast_csr(vtbl["text"].to_pylist(), BITS, use_scunthorpe_mask=False)
    sc_va = (X_va @ wq.astype(np.float32)) + bq
    m = balanced_metrics(vy, (sc_va > 0.0).astype(np.int8), sc_va)
    print(f"[LangRouter-8KB] Trained in {time.perf_counter()-t0:.1f}s -> Val BalAcc={100*m['bacc']:.2f}%, AUC={m['auc']:.4f}")

    path = os.path.join(WEIGHTS_DIR, "lang_router_8k.bin")
    with open(path, "wb") as f:
        f.write(struct.pack("<IIf", BITS, M, bq))
        f.write(wq.tobytes())
    return wq, BITS, bq


# ---------------------------------------------------------------------------
# 2. Train v2 Tier 1 (1 MB Int8, Per-Lang Class Balanced + Scunthorpe-Masked!)
# ---------------------------------------------------------------------------
def train_tier1_v2(bits=20):
    M = 1 << bits
    tbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    tr_langs = tbl["lang"].to_pylist()
    tr_texts = tbl["text"].to_pylist()
    tr_y = tbl["toxic"].to_pylist()

    # Compute per-language AND per-class balanced weights (fixes pcm 38/62 skew!)
    lang_cls = {}
    for l, y in zip(tr_langs, tr_y):
        lang_cls[(l, y)] = lang_cls.get((l, y), 0) + 1
    lang_tot = {l: lang_cls.get((l, 0), 1) + lang_cls.get((l, 1), 1) for l in set(tr_langs)}
    avg_c = float(np.mean(list(lang_tot.values())))

    weights = []
    for l, y in zip(tr_langs, tr_y):
        lw = min(2.0, max(0.5, (avg_c / lang_tot[l]) ** 0.5))
        # Balance positive vs negative inside each language!
        cw = (lang_tot[l] / (2.0 * max(lang_cls[(l, y)], 1)))
        # Extra slight boost for Nigerian Pidgin (pcm) clean class precision!
        if l == "pcm":
            lw *= 1.35
        weights.append(lw * cw)

    # Jigsaw train (clean discussions + obscene + context-only toxic)
    jtbl = pq.read_table(os.path.join(CLEAN, "jigsaw_train.parquet"))
    j_texts = jtbl["text"].to_pylist()
    j_y = jtbl["any_toxic"].to_pylist()
    tr_texts.extend(j_texts)
    tr_y.extend(j_y)
    weights.extend([1.0 if y == 0 else 0.85 for y in j_y])

    # Debiasing counter-examples (disjoint from test!)
    for s in DEBIAS_CLEAN_TEMPLATES:
        tr_texts.append(s)
        tr_y.append(0)
        weights.append(6.5)
    for s in EXTRA_TOXIC_EXAMPLES:
        tr_texts.append(s)
        tr_y.append(1)
        weights.append(4.0)

    # Disjoint clean dictionary words (indices 5000..13000)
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
        tr_texts.append(w)
        tr_y.append(0)
        weights.append(0.9)

    tr_y_arr = np.array(tr_y, dtype=np.int8)
    w_arr = np.array(weights, dtype=np.float32)

    t0 = time.perf_counter()
    X_tr = featurize_fast_csr(tr_texts, bits, use_scunthorpe_mask=True)
    print(f"[Tier1-v2] Fast C featurized {len(tr_texts):,} rows in {time.perf_counter()-t0:.1f}s (nnz={X_tr.nnz:,})")

    t1 = time.perf_counter()
    clf = LogisticRegression(C=3.5, max_iter=350, solver="lbfgs")
    clf.fit(X_tr, tr_y_arr, sample_weight=w_arr)
    print(f"[Tier1-v2] Trained LogisticRegression in {time.perf_counter()-t1:.1f}s")

    w_f = clf.coef_[0]
    b_f = float(clf.intercept_[0])
    scale = 127.0 / (float(np.max(np.abs(w_f))) + 1e-9)
    wq = np.clip(np.round(w_f * scale), -127, 127).astype(np.int8)
    bq = float(b_f * scale)

    vtbl = pq.read_table(os.path.join(CLEAN, "corpus_val.parquet"))
    X_va = featurize_fast_csr(vtbl["text"].to_pylist(), bits, use_scunthorpe_mask=True)
    y_va = np.array(vtbl["toxic"].to_pylist(), dtype=np.int8)
    sc_va = (X_va @ wq.astype(np.float32)) + bq
    best_bacc, best_shift = -1.0, 0.0
    for sh in np.linspace(-15.0, 15.0, 61):
        m = balanced_metrics(y_va, (sc_va + sh > 0).astype(np.int8))
        if m["bacc"] > best_bacc:
            best_bacc, best_shift = m["bacc"], float(sh)
    final_bias = float(bq + best_shift)
    print(f"[Tier1-v2] Val BalAcc={100*best_bacc:.2f}% at bias_shift={best_shift:+.2f} (final bias={final_bias:.2f})")

    path = os.path.join(WEIGHTS_DIR, "tier1_20lang_1m.bin")
    with open(path, "wb") as f:
        f.write(struct.pack("<IIf", bits, M, final_bias))
        f.write(wq.tobytes())
    print(f"  Exported Tier 1 -> {os.path.basename(path)} ({os.path.getsize(path):,} B)")
    return wq, bits, final_bias


def main():
    print("=== PHASE 4 v2: TRAINING & EXPORTING ALL PRODUCTION WEIGHTS ===")
    # Export TokenMax 4K
    wq_tm, shift_tm, thresh_tm = train_tokenmax_4k()
    tm_path = os.path.join(WEIGHTS_DIR, "tokenmax_4k.bin")
    with open(tm_path, "wb") as f:
        f.write(struct.pack("<IIi", 12, 4096, thresh_tm))
        f.write(wq_tm.tobytes())
    print(f"  Exported TokenMax -> tokenmax_4k.bin ({os.path.getsize(tm_path):,} B, thresh={thresh_tm})")

    # Build & export Tier 0 XOR16 filters + phrases!
    tier0 = Tier0Upgraded(wq_tm, shift_tm, thresh_tm)
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_severe.bin"), [w.encode("utf-8") for w in tier0.words])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_collapsed.bin"), [w.encode("utf-8") for w in tier0.collapsed])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_allow.bin"), [w.encode("utf-8") for w in tier0.allow])
    with open(os.path.join(WEIGHTS_DIR, "phrases_severe.txt"), "w", encoding="utf-8") as f:
        for ph in sorted(tier0.phrases):
            f.write(ph + "\n")
    with open(os.path.join(WEIGHTS_DIR, "stems_severe.txt"), "w", encoding="utf-8") as f:
        for st in sorted(tier0.stems):
            f.write(st + "\n")

    # Train & export 8 KB African/Pidgin vs Global Router
    wq_rt, bits_rt, bias_rt = train_lang_router_8k()
    gc.collect()

    # Train & export v2 Tier 1 (1 MB)
    wq_t1, bits_t1, bias_t1 = train_tier1_v2(bits=20)
    gc.collect()

    # Evaluate v2 Pure-Rust Tier 0+1 on FULL 20-lang test suite!
    suite_full = EvalSuite(fast_subset=False)

    def score_t1(texts):
        X = featurize_fast_csr(texts, bits_t1, use_scunthorpe_mask=True)
        return (X @ wq_t1.astype(np.float32)) + bias_t1

    def score_router(texts):
        X = featurize_fast_csr(texts, bits_rt, use_scunthorpe_mask=False)
        return (X @ wq_rt.astype(np.float32)) + bias_rt

    def pred_rust_v2(texts):
        sc = score_t1(texts)
        out = (sc > 0.0).astype(np.int8)
        for i, t in enumerate(texts):
            if out[i] == 0:
                hit, _ = tier0.check_one(t)
                if hit:
                    out[i] = 1
                    sc[i] = max(sc[i], 50.0)
        return out, sc

    res_v2 = {}
    res_v2["v2_rust_tier01"] = suite_full.evaluate(
        "v2-Rust: Pure Rust Tier 0 + Tier 1 (1.03 MB, Scunthorpe-Masked + Class-Balanced)",
        pred_rust_v2,
        (1 << bits_t1) + 25000
    )

    # Evaluate v2 Full 3-Tier Cascade with 8 KB Learned Language Router!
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
    esc_stats = {"total": 0, "escalated": 0}
    TAU_CLEAN = -24.0
    TAU_TOXIC = 28.0

    def pred_cascade_v2(texts):
        sc = score_t1(texts)
        rt = score_router(texts)  # > 0 means African/Pidgin/Amharic -> trust Tier 1!
        probs = 1.0 / (1.0 + np.exp(-np.clip(sc / 14.0, -20.0, 20.0)))
        out = np.zeros(len(texts), dtype=np.int8)
        need_t2 = []

        for i, t in enumerate(texts):
            hit, _ = tier0.check_one(t)
            if hit:
                out[i] = 1
                probs[i] = max(probs[i], 0.99)
                continue
            # Single clean word -> trust Tier 1
            if " " not in t.strip() and len(t.strip()) <= 20 and sc[i] < 6.0:
                out[i] = 1 if sc[i] > 0.0 else 0
                continue
            # Confident Tier 1 fast-path
            if sc[i] <= TAU_CLEAN:
                out[i] = 0
                continue
            if sc[i] >= TAU_TOXIC:
                out[i] = 1
                continue
            # Learned 8 KB Router: African/Pidgin/Amharic -> trust Tier 1 (trained on them!)
            if rt[i] > 0.0:
                out[i] = 1 if sc[i] > 0.0 else 0
                continue
            need_t2.append(i)

        esc_stats["total"] += len(texts)
        esc_stats["escalated"] += len(need_t2)

        if need_t2:
            t2_p = onnx_probs_norm([texts[i] for i in need_t2])
            for idx, p2 in zip(need_t2, t2_p):
                # Balanced 40% Tier 1 + 60% Tier 2 ensemble (preserves Jigsaw + boosts 14 global langs!)
                p_blend = 0.40 * probs[idx] + 0.60 * float(p2)
                probs[idx] = p_blend
                out[idx] = 1 if p_blend > 0.5 else 0
        return out, probs

    res_v2["v2_full_cascade"] = suite_fast.evaluate(
        "v2-Cascade: Full 3-Tier (Tier 0 + Tier 1 + 8KB LangRouter + Normalized DistilBERT-INT8)",
        pred_cascade_v2,
        (1 << bits_t1) + 33000 + os.path.getsize(os.path.join(mdir, "model_int8.onnx"))
    )
    print(f"  v2 Cascade escalation rate: {esc_stats['escalated']}/{esc_stats['total']} ({100*esc_stats['escalated']/max(esc_stats['total'],1):.1f}%)")

    with open(os.path.join(BASELINES, "v2_results.json"), "w", encoding="utf-8") as f:
        json.dump(res_v2, f, indent=2)

    # Print v2 vs v0 & v1 delta!
    v0 = json.load(open(os.path.join(BASELINES, "v0_baselines.json")))
    v1 = json.load(open(os.path.join(BASELINES, "v1_results.json")))
    print("\n================ PROGRESSION: v0 -> v1 -> v2 ================")
    for label, d0, d1, d2 in [
        ("Pure-Rust Tier0+1", v0["v0_tier1_naive_20lang"], v1["v1_rust_tier01"], res_v2["v2_rust_tier01"]),
        ("Full 3-Tier Cascade", v0["v0_tier2_distilbert_int8"], v1["v1_full_cascade"], res_v2["v2_full_cascade"]),
    ]:
        print(f"\n  [{label}]")
        for k in ["macro_20lang_bacc", "macro_15_global_bacc", "macro_5_african_bacc", "en_bacc", "pcm_bacc"]:
            print(f"    {k:24s}: v0={100*d0[k]:5.2f}% -> v1={100*d1[k]:5.2f}% -> v2={100*d2[k]:5.2f}%")
        print(f"    {'jigsaw_bacc':24s}: v0={100*d0['jigsaw']['bacc']:5.2f}% -> v1={100*d1['jigsaw']['bacc']:5.2f}% -> v2={100*d2['jigsaw']['bacc']:5.2f}%")
        print(f"    {'jigsaw_clean_fpr (↓)':24s}: v0={100*d0['jigsaw']['clean_fpr']:5.2f}% -> v1={100*d1['jigsaw']['clean_fpr']:5.2f}% -> v2={100*d2['jigsaw']['clean_fpr']:5.2f}%")
        for sk in ["dilution_en_recall", "dilution_pcm_recall", "obfuscation_en_pcm_recall",
                   "scunthorpe_fpr", "benign_pidgin_fpr", "benign_identity_fpr", "clean_dict_fpr"]:
            print(f"    {sk:24s}: v0={100*d0['stress'][sk]:5.2f}% -> v1={100*d1['stress'][sk]:5.2f}% -> v2={100*d2['stress'][sk]:5.2f}%")


if __name__ == "__main__":
    main()
