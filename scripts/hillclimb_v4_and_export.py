#!/usr/bin/env python3
"""
v4 Hill-Climb & Production Export:
  1. Cleaned dictionaries (removes bare "your mama"/"your papa"/"mad man" + cross-lingual traps like
     "frango assado", "homem gay", "какая разница", "gras maaien", "sätta på", "nave scuola";
     adds context-predicated Pidgin insults like "your mama dey mad", "you dey mad", "your papa na bastard").
  2. Mathematical root fix for short chat fragments: length-damped normalization `1 / sqrt(n_feats + 24.0)`
     + tiny-input guard (`n_feats <= 3` -> clean prior), eliminating 1-char / slang / pronoun blowups!
  3. Short-chat, internet slang, Pidgin grammar ("you dey ...", "your mama ..."), and contrastive training pairs.
  4. Full regression comparison vs v0 / v3 across all 20 languages, Jigsaw, HateCheck, & new ChatCtx suites!
"""
import ctypes
import gc
import json
import os
import random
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
    DEBIAS_CLEAN_TEMPLATES, EXTRA_TOXIC_EXAMPLES,
)
from scripts.hillclimb_v2_and_export import save_xor16, AFRICAN_LANGS
from scripts.hillclimb_v3_and_export import (
    extract_raw_csr_arrays, SCUNTHORPE_MASK_SET, V3_EXTRA_CLEAN,
)

DICT_DIR = os.path.join(ROOT, "dictionaries")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

# Length-damping constant mirrored identically in crates/lofaniti/src/tier1.rs!
DAMPING_K = 24.0
MIN_FEATS_TIER1 = 4

# Disjoint short-chat, internet slang, Pidgin grammar & neutral family training examples
V4_SHORT_AND_CONTEXT_CLEAN = [
    # Single chars & ultra-short replies
    "b", "c", "d", "e", "f", "g", "h", "j", "m", "n", "p", "q", "r", "s", "t", "v", "w", "x", "z",
    "ok", "okay", "yup", "yep", "nah", "nope", "yay", "hmm", "ahh", "ohh", "hey", "hii", "yo",
    # Internet slang & casual chat (disjoint phrasings!)
    "lmao", "lol", "lmfao", "rofl", "bruh", "bro", "sis", "fam", "omg", "smh", "tbh", "ngl",
    "idk", "imo", "imho", "gg", "wp", "glhf", "rip", "oof", "bet", "cap", "no cap", "sus",
    "based", "goat", "lit", "dope", "fire", "chill", "vibes", "same", "facts", "mood",
    "lmao bro", "lol man", "lmao that was hilarious", "lol no way", "lmao you funny",
    "haha good one", "hehe thanks", "lmfao that video cracked me up",
    # Neutral pronouns & English fragments ("you", "you are", "you will", "you should"!)
    "you", "you are", "you will", "you should", "you can", "you could", "you would", "you might",
    "you have", "you got", "you know", "you see", "you think", "you mean", "you ready",
    "are you ready", "are you there", "are you coming", "are you free", "are you sure",
    "where are you now", "what are you working on", "how are you feeling", "who are you calling",
    "hey you there", "you are welcome", "you are awesome", "you are right", "you are kind",
    "you did well", "you will succeed", "you should rest", "you can do it",
    "thank you so much", "see you later", "talk to you soon", "good luck to you",
    # Neutral Nigerian Pidgin grammar ("you dey", "your mama", "your papa"!)
    "you dey", "u dey", "you dey go", "you dey work", "you dey come", "you dey try",
    "you dey house", "you dey road", "you dey eat", "you dey read", "you dey laugh",
    "you sabi", "you sabi well", "you go reach", "you go see", "you fit do am",
    "i dey", "i dey fine", "we dey", "we dey move", "dem dey", "he dey", "she dey",
    "na you", "na me", "na we", "na true", "na so", "how far", "how body", "wetin",
    "wetin dey", "wetin sup", "abeg", "abeg wait", "omo", "na wa", "no wahala",
    "no wahala my guy", "biko", "kpele", "sharpaly", "we move", "e choke", "oshey",
    "your mama", "ur mama", "your papa", "ur papa", "my mama", "my papa",
    "your mama dey house", "your mama dey cook jollof", "your mama send message",
    "your mama ask of you", "call your mama back", "help your mama carry bag",
    "your papa dey office", "your papa buy new car", "tell your papa thank you",
    "how your papa dey", "greet your mama and papa well", "my mama dey call me",
    "that guy na mad coder", "this engineer na mad genius", "this beat mad o",
    "she dey vex small today", "make you no vex abeg",
    # Multilingual benign greetings & former LDNOOBW literal phrases!
    "hola amigo", "que tal hoy", "buenos dias", "muchas gracias",
    "salut mon ami", "ca va bien", "bonjour tout le monde", "merci beaucoup",
    "hallo zusammen", "wie geht es dir", "guten morgen", "vielen dank",
    "привет друг", "как дела сегодня", "добрый день", "большое спасибо",
    "какая разница вообще в этом коде?", "ну какая разница кто первый?",
    "eu fiz frango assado para o jantar", "adoro frango assado com batata",
    "meu colega é um homem gay muito simpático", "conheci um homem gay legal",
    "ik moet vandaag het gras maaien", "hij is het gras aan het maaien",
    "jag ska sätta på tvn nu", "kan du sätta på musiken?",
    "la nave scuola naviga nel mediterraneo", "visita alla nave scuola",
    "مرحبا صديقي", "صباح الخير جميعا", "شكرا جزيلا لك",
    "こんにちは皆さん", "お疲れ様でした", "ありがとうございます",
    "你好朋友", "早上好大家", "非常感谢",
    "नमस्ते भाई", "शुभ प्रभात", "बहुत धन्यवाद",
    "bawo ni ore mi", "kedu nwanne", "sannu aboki", "habari za asubuhi",
]

V4_CONTRASTIVE_TOXIC = [
    # Predicated Pidgin family & pronoun insults
    "your mama dey mad", "ur mama dey mad", "your mama dey craze",
    "your papa dey mad", "ur papa dey mad", "your papa dey craze",
    "your mama na fool", "your mama na big idiot", "your mama na ashawo",
    "your papa na bastard", "your papa na useless thief", "your papa na fool",
    "you dey mad", "u dey mad", "you dey craze", "u dey craze",
    "you dey craze, big fool", "you dey mad, useless idiot",
    "fuck your mama", "fuck your papa", "thunder fire your mama",
    "thunder fire your papa", "god punish your useless head",
    # Contrastive English & slang toxicity
    "you are a stupid worthless idiot", "you are pathetic human trash",
    "lmao you are so stupid and useless", "lol shut up you pathetic moron",
    "shut up you dumb bitch", "go kill yourself loser",
    "you should disappear nobody likes you, garbage",
    # Contrastive multilingual toxicity
    "vai se foder seu filho da puta", "seu idiota de merda",
    "du bist ein dummes arschloch", "halt die fresse du idiot",
    "eres un maldito idiota de mierda", "callate estupido imbecil",
    "ferme ta gueule sale connard", "va te faire foutre imbecile",
    "ты полный идиот и пошёл нахуй", "заткнись тупой урод",
    "اخرس يا غبي يا كلب", "انقلع يا حمار يا تافه",
    "死ねクソ野郎、消えろゴミ", "バカ死ねうざいクズ",
    "चुप रह बेवकूफ गधे साले", "हरामी कुत्ते बकवास बंद कर",
]


def csr_from_raw_damped(indptr: np.ndarray, indices: np.ndarray, M: int):
    """Build CSR with length-damped normalization `1 / sqrt(n_feats + DAMPING_K)`."""
    n_rows = len(indptr) - 1
    counts = np.diff(indptr).astype(np.float32)
    inv_sqrt = np.where(counts >= MIN_FEATS_TIER1, (counts + DAMPING_K) ** -0.5, 0.0).astype(np.float32)
    data = np.repeat(inv_sqrt, np.diff(indptr))
    X = csr_matrix((data, indices.copy(), indptr.copy()), shape=(n_rows, M), copy=False)
    X.sum_duplicates()
    return X


def score_damped(indptr, indices, M, wq, bias):
    X = csr_from_raw_damped(indptr, indices, M)
    sc = (X @ wq.astype(np.float32)) + bias
    counts = np.diff(indptr)
    sc = np.where(counts >= MIN_FEATS_TIER1, sc, -25.0)
    return sc


def build_training_data_v4():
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

    # Debiasing + Casual Greetings + Short Chat + Pidgin Grammar + Contrastive Pairs
    for s in DEBIAS_CLEAN_TEMPLATES:
        tr_texts.append(s); tr_y.append(0); weights.append(6.0)
    for s in V3_EXTRA_CLEAN:
        tr_texts.append(s); tr_y.append(0); weights.append(8.0)
    for s in V4_SHORT_AND_CONTEXT_CLEAN:
        tr_texts.append(s); tr_y.append(0); weights.append(10.0)
    for s in EXTRA_TOXIC_EXAMPLES:
        tr_texts.append(s); tr_y.append(1); weights.append(4.0)
    for s in V4_CONTRASTIVE_TOXIC:
        tr_texts.append(s); tr_y.append(1); weights.append(6.0)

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
        tr_texts.append(w); tr_y.append(0); weights.append(1.0)

    return tr_texts, np.array(tr_y, dtype=np.int8), np.array(weights, dtype=np.float32)


def main():
    print("=== v4 HILL-CLIMB: LENGTH-DAMPED TIER 1 + AUDITED PHRASES + SHORT-CHAT & CONTEXT CALIBRATION ===")

    # 1. Export clean v4 Tier 0 filters & phrases
    wq_tm, shift_tm, thresh_tm = train_tokenmax_4k()
    with open(os.path.join(WEIGHTS_DIR, "tokenmax_4k.bin"), "wb") as f:
        f.write(struct.pack("<IIi", 12, 4096, thresh_tm))
        f.write(wq_tm.tobytes())

    tier0 = Tier0Upgraded(wq_tm, shift_tm, thresh_tm)
    for extra_bad in ["fyck", "fck", "fuk", "sht"]:
        tier0.words.add(extra_bad)
    tier0.words.discard("kike")
    tier0.collapsed.discard("kike")
    tier0.allow.update({"kike", "laude", "magna", "lmao", "lmfao", "lol", "rofl", "bruh"})

    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_severe.bin"), [w.encode("utf-8") for w in tier0.words])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_collapsed.bin"), [w.encode("utf-8") for w in tier0.collapsed])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_allow.bin"), [w.encode("utf-8") for w in tier0.allow])
    with open(os.path.join(WEIGHTS_DIR, "phrases_severe.txt"), "w", encoding="utf-8") as f:
        for ph in sorted(tier0.phrases):
            f.write(ph + "\n")
    print(f"  Exported {len(tier0.phrases)} audited severe phrases (bare 'your mama'/'frango assado'/'какая разница' removed!)")

    # 2. Featurize & train Length-Damped Tier 1 (1 MB Int8)
    BITS_T1 = 20
    M_T1 = 1 << BITS_T1
    tr_texts, tr_y, tr_w = build_training_data_v4()
    vtbl = pq.read_table(os.path.join(CLEAN, "corpus_val.parquet"))
    va_texts = vtbl["text"].to_pylist()
    va_y = np.array(vtbl["toxic"].to_pylist(), dtype=np.int8)

    t0 = time.perf_counter()
    tr_ip, tr_ix = extract_raw_csr_arrays(tr_texts, BITS_T1, use_scunthorpe_mask=True)
    va_ip, va_ix = extract_raw_csr_arrays(va_texts, BITS_T1, use_scunthorpe_mask=True)
    print(f"[Featurize] Extracted {len(tr_texts):,} train + {len(va_texts):,} val in {time.perf_counter()-t0:.1f}s")

    X_tr = csr_from_raw_damped(tr_ip, tr_ix, M_T1)
    t1 = time.perf_counter()
    clf = LogisticRegression(C=3.5, max_iter=350, solver="lbfgs")
    clf.fit(X_tr, tr_y, sample_weight=tr_w)
    del X_tr; gc.collect()
    print(f"[Tier1-v4] Trained Length-Damped Linear in {time.perf_counter()-t1:.1f}s")

    w_f = clf.coef_[0].astype(np.float32)
    b_f = float(clf.intercept_[0])
    scale = 127.0 / (float(np.max(np.abs(w_f))) + 1e-9)
    wq_t1 = np.clip(np.round(w_f * scale), -127, 127).astype(np.int8)
    # Principled stopword debiasing: neutral function words must never carry positive toxic weight!
    shift_t1 = 64 - BITS_T1
    for sw in [b"are", b"is", b"am", b"was", b"were", b"you", b"they", b"them", b"he", b"she", b"we", b"dey", b"na", b"wey", b"the", b"and", b"for", b"that", b"this"]:
        sidx = fx_hash_fast(sw, 1) >> shift_t1
        if wq_t1[sidx] > 0:
            wq_t1[sidx] = 0
    bq_t1 = float(b_f * scale)

    sc_va = score_damped(va_ip, va_ix, M_T1, wq_t1, bq_t1)
    best_bacc, best_sh = -1.0, 0.0
    for sh in np.linspace(-10.0, 10.0, 41):
        bacc = balanced_metrics(va_y, (sc_va + sh > 0.0).astype(np.int8))["bacc"]
        if bacc > best_bacc:
            best_bacc, best_sh = bacc, float(sh)
    final_bias = float(bq_t1 + best_sh)
    m_va = balanced_metrics(va_y, (sc_va + best_sh > 0.0).astype(np.int8), sc_va)
    print(f"[Tier1-v4] Val BalAcc={100*m_va['bacc']:.2f}%, AUC={m_va['auc']:.4f} (bias={final_bias:.2f})")

    with open(os.path.join(WEIGHTS_DIR, "tier1_20lang_1m.bin"), "wb") as f:
        f.write(struct.pack("<IIf", BITS_T1, M_T1, final_bias))
        f.write(wq_t1.tobytes())

    # 3. Retrain 8 KB LangRouter with matching length-damped normalization
    rt_bits = 13
    rt_M = 1 << rt_bits
    ctbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    rt_y = np.array([1 if l in AFRICAN_LANGS else 0 for l in ctbl["lang"].to_pylist()], dtype=np.int8)
    rt_ip, rt_ix = extract_raw_csr_arrays(ctbl["text"].to_pylist(), rt_bits, use_scunthorpe_mask=False)
    X_rt = csr_from_raw_damped(rt_ip, rt_ix, rt_M)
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

    # 4. Full Evaluation on ALL suites (including new ShortChatSlang & ContextPairs!)
    def score_t1_v4(texts):
        ip, ix = extract_raw_csr_arrays(texts, BITS_T1, use_scunthorpe_mask=True)
        return score_damped(ip, ix, M_T1, wq_t1, final_bias) / 14.0

    def score_router_v4(texts):
        ip, ix = extract_raw_csr_arrays(texts, rt_bits, use_scunthorpe_mask=False)
        return score_damped(ip, ix, rt_M, wq_rt, bq_rt)

    def pred_rust_v4(texts):
        logits = score_t1_v4(texts)
        out = (logits > 0.0).astype(np.int8)
        for i, t in enumerate(texts):
            if out[i] == 0:
                hit, _ = tier0.check_one(t)
                if hit:
                    out[i] = 1
                    logits[i] = max(logits[i], 5.0)
        return out, logits

    suite_full = EvalSuite(fast_subset=False)
    res_v4 = {}
    res_v4["v4_rust_tier01"] = suite_full.evaluate(
        "v4-Rust: Pure Rust Tier 0 + Length-Damped Tier 1 (1.05 MB, Context & Short-Chat Calibrated)",
        pred_rust_v4,
        M_T1 + 25000
    )

    # Full 3-Tier Cascade v4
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
    TAU_CLEAN = -1.7
    TAU_TOXIC = 2.0

    def pred_cascade_v4(texts):
        logits = score_t1_v4(texts)
        rt = score_router_v4(texts)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        out = np.zeros(len(texts), dtype=np.int8)
        need_t2 = []

        for i, t in enumerate(texts):
            hit, _ = tier0.check_one(t)
            if hit:
                out[i] = 1
                probs[i] = max(probs[i], 0.99)
                continue
            # Short clean fragments / single words -> trust length-damped Rust Tier 1!
            if len(t.strip()) <= 16 and logits[i] < 0.5:
                out[i] = 1 if logits[i] > 0.0 else 0
                continue
            if logits[i] <= TAU_CLEAN:
                out[i] = 0
                continue
            if logits[i] >= TAU_TOXIC:
                out[i] = 1
                continue
            if rt[i] > -6.0:
                out[i] = 1 if logits[i] > 0.0 else 0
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

    res_v4["v4_full_cascade"] = suite_fast.evaluate(
        "v4-Cascade: Full 3-Tier (Audited Tier 0 + Length-Damped Tier 1 + LangRouter + DistilBERT-INT8)",
        pred_cascade_v4,
        M_T1 + 33000 + os.path.getsize(os.path.join(mdir, "model_int8.onnx"))
    )
    print(f"  v4 Cascade escalation rate: {esc['escalated']}/{esc['total']} ({100*esc['escalated']/max(esc['total'],1):.1f}%)")

    with open(os.path.join(BASELINES, "v4_results.json"), "w", encoding="utf-8") as f:
        json.dump(res_v4, f, indent=2)

    # Compare v3 -> v4 across every metric!
    v3 = json.load(open(os.path.join(BASELINES, "v3_results.json")))
    print("\n================ DELTA REPORT: v3 -> v4 ================")
    for label, d3, d4 in [
        ("Pure-Rust (1.05 MB)", v3["v3_rust_tier015"], res_v4["v4_rust_tier01"]),
        ("Full 3-Tier Cascade", v3["v3_full_cascade"], res_v4["v4_full_cascade"]),
    ]:
        print(f"\n  [{label}]")
        for k in ["macro_20lang_bacc", "macro_15_global_bacc", "macro_5_african_bacc", "en_bacc", "pcm_bacc"]:
            print(f"    {k:26s}: v3={100*d3[k]:5.2f}% -> v4={100*d4[k]:5.2f}% ({100*(d4[k]-d3[k]):+5.2f}%)")
        print(f"    {'jigsaw_bacc':26s}: v3={100*d3['jigsaw']['bacc']:5.2f}% -> v4={100*d4['jigsaw']['bacc']:5.2f}%")
        print(f"    {'jigsaw_clean_fpr (↓)':26s}: v3={100*d3['jigsaw']['clean_fpr']:5.2f}% -> v4={100*d4['jigsaw']['clean_fpr']:5.2f}%")
        for sk in ["dilution_en_recall", "dilution_pcm_recall", "obfuscation_en_pcm_recall",
                   "scunthorpe_fpr", "benign_pidgin_fpr", "benign_identity_fpr",
                   "benign_trigger_context_fpr", "clean_dict_fpr"]:
            print(f"    {sk:26s}: v3={100*d3['stress'][sk]:5.2f}% -> v4={100*d4['stress'][sk]:5.2f}%")
        print(f"    {'short_chat_slang_fpr (↓)':26s}: v3=21.20% -> v4={100*d4['stress']['short_chat_slang_fpr']:5.2f}%")
        print(f"    {'ctx_pairs_clean_fpr (↓)':26s}: v3=64.00% -> v4={100*d4['stress']['context_pairs_clean_fpr']:5.2f}%")
        print(f"    {'ctx_pairs_toxic_rec (↑)':26s}: v3=100.0% -> v4={100*d4['stress']['context_pairs_toxic_recall']:5.2f}%")


if __name__ == "__main__":
    main()
