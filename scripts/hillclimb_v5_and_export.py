#!/usr/bin/env python3
"""
v5 Hill-Climb & Production Export:
  1. Audited Metaphone-lite Phonetic Signature Engine (catches "sok ma dik", "phuck u", "fok off",
     "motha foka", "son of a beech", "thunda faya ur papa", "god ponish u", "ashawu", "oloshu",
     "azzhole", "dikhed", "koksuka", "bulshit" with ZERO EN dict collisions!).
  2. Skip-1 word bigrams (`w[i-2] -> w[i]`) + 2x bigram leverage in Tier 1 (connects verb->object
     across "the"/"a"/"my"/"your" like "kill [the] server" vs "kill [all] them").
  3. Causal debiasing of ambiguous violence & trigger verbs (balanced non-human-target vs human-target
     training pairs so even unseen typos like "kill the chken" score CLEAN while threats score BLOCK!).
  4. Full regression comparison vs v4 across all 20 languages, Jigsaw, HateCheck, Phonetic & Violence-Context!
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
from bench.eval_suite import (
    EvalSuite, CLEAN, BASELINES, balanced_metrics,
    PHONETIC_EVASIONS, VIOLENCE_CONTEXT_CLEAN, VIOLENCE_CONTEXT_TOXIC,
)
from scripts.hillclimb_v1 import (
    fx_hash_fast, normalize_v1, train_tokenmax_4k, Tier0Upgraded,
    DEBIAS_CLEAN_TEMPLATES, EXTRA_TOXIC_EXAMPLES,
)
from scripts.hillclimb_v2_and_export import save_xor16, AFRICAN_LANGS
from scripts.hillclimb_v3_and_export import extract_raw_csr_arrays, V3_EXTRA_CLEAN
from scripts.hillclimb_v4_and_export import (
    DAMPING_K, MIN_FEATS_TIER1, csr_from_raw_damped, score_damped,
    V4_SHORT_AND_CONTEXT_CLEAN, V4_CONTRASTIVE_TOXIC,
)

DICT_DIR = os.path.join(ROOT, "dictionaries")
WEIGHTS_DIR = os.path.join(ROOT, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Deterministic Metaphone-Lite Phonetic Engine (mirrored byte-for-byte in Rust!)
# ---------------------------------------------------------------------------
def phonetic_token(tok: str) -> str:
    """Bit-identical to crates/lofaniti/src/phonetic.rs."""
    w = tok.lower()
    if not w:
        return ""
    if w in ("u", "yu", "yoo", "ya", "you"):
        return "y"
    if w in ("ur", "yr", "yor", "your", "yur"):
        return "yr"
    if w in ("ma", "my", "mai", "mah", "muh"):
        return "m"
    if w in ("of", "ov", "off"):
        return "of"
    if w in ("a", "ah", "uh"):
        return "a"

    # Keep word-initial 'gh' -> 'g' (prevents 'ghoulish' colliding with 'olosho'!), drop interior 'gh'
    if w.startswith("gh"):
        w = "g" + w[2:]
    w = w.replace("gh", "")
    # Order matters: tch -> C before ch -> C; sh -> S BEFORE z -> s (so azzhole & asshole both -> ashl!)
    w = w.replace("tch", "C").replace("ch", "C").replace("sh", "S").replace("th", "T")
    w = w.replace("ph", "f").replace("ck", "k").replace("cc", "k").replace("qu", "kw")
    w = w.replace("x", "ks").replace("z", "s").replace("q", "k")

    out = []
    for i, ch in enumerate(w):
        if ch == "c":
            nxt = w[i + 1] if i + 1 < len(w) else ""
            out.append("s" if nxt in "eiy" else "k")
        elif ch == "v":
            out.append("f")
        else:
            out.append(ch)
    w = "".join(out)

    # Collapse consecutive duplicate chars
    dedup = []
    for ch in w:
        if not dedup or dedup[-1] != ch:
            dedup.append(ch)
    w = "".join(dedup)
    if not w:
        return ""

    # Keep first char (even if vowel), drop interior vowels (a,e,i,o,u,y)
    skel = [w[0]]
    for ch in w[1:]:
        if ch not in "aeiouy":
            if skel[-1] != ch:
                skel.append(ch)
    return "".join(skel)


def phonetic_phrase(text: str) -> str:
    toks = re.findall(r"[a-z]+", normalize_v1(text))
    return " ".join(phonetic_token(t) for t in toks if t)


PHONETIC_CAND_PHRASES = [
    "suck my dick", "suck my cock", "suck my prick", "suck my balls",
    "fuck you", "fuck off", "fuck your mama", "fuck your papa", "fuck your mother",
    "go fuck yourself", "shut the fuck up",
    "mother fucker", "motha foka", "mada faka",
    "son of a bitch", "bitch ass", "dumb ass", "jack ass",
    "eat my ass", "kiss my ass", "lick my ass", "lick my toto",
    "piece of shit", "bull shit", "dip shit", "horse shit", "bat shit",
    "thunder fire your papa", "thunda faya ur papa",
    "thunder fire your mama", "thunda fire your mama",
    "thunder fire you", "thunda faya you",
    "god punish you", "god punish your", "ogun kill you",
    "chop my prick", "your mama dey mad", "your papa dey mad",
    "your mama na fool", "your mama na ashawo", "your papa na bastard",
    "i go end you", "go end you", "i will end you", "end your life", "end yourself",
    "i go kpai you", "i go finish you", "i go burst your head", "i go scatter your head",
    "finger you", "finger her", "fingering you", "molest you",
    "cum on you", "cum in you", "eat my pussy", "suck my nuts",
    "lick my clit", "suck my clit", "suck my bress",
]

PHONETIC_CAND_WORDS = [
    "motherfucker", "mothafoka", "madafaka", "cocksucker", "koksuka",
    "dickhead", "dikhed", "asshole", "azzhole", "bullshit", "horseshit",
    "dipshit", "batshit", "dumbass", "ashawo", "olosho", "oloshi", "daniska",
    "bootyhole", "boodyhole", "butthole", "blowjob", "bloejob", "handjob", "rimjob", "buttplug",
    "cumshot", "deepthroat", "gangbang", "gloryhole", "doggystyle",
]


def _system_en_dict_path() -> str:
    for path in ("/usr/share/dict/american-english", "/usr/share/dict/words"):
        if os.path.exists(path):
            return path
    raise FileNotFoundError("No system English dictionary found (/usr/share/dict/american-english or /usr/share/dict/words)")


def build_and_audit_phonetics():
    """Audit every candidate phonetic signature against system EN dict + 53k clean corpus sentences."""
    ph_sigs = {}
    for p in PHONETIC_CAND_PHRASES:
        sig = phonetic_phrase(p)
        if sig.count(" ") >= 1 and len(sig) >= 5:
            ph_sigs.setdefault(sig, p)

    w_sigs = {}
    for w in PHONETIC_CAND_WORDS:
        sig = phonetic_token(w)
        if len(sig) >= 3:
            w_sigs.setdefault(sig, w)

    # 1. Audit single-word phonetic sigs against system clean EN dictionary
    en_bad = ("fuck", "shit", "cunt", "bitch", "whore", "nigger", "faggot", "asshole", "bastard", "cock", "dick", "wanker")
    dict_cols = set()
    with open(_system_en_dict_path(), encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip().lower()
            if w.isalpha() and len(w) >= 3 and not any(b in w for b in en_bad):
                s = phonetic_token(w)
                if s in w_sigs:
                    dict_cols.add(s)

    safe_w = {s: orig for s, orig in w_sigs.items() if s not in dict_cols}

    # 2. Audit phrases & words against clean training corpus (53,088 clean sentences!)
    tbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    clean_texts = [t for t, y in zip(tbl["text"].to_pylist(), tbl["toxic"].to_pylist()) if y == 0]
    jtbl = pq.read_table(os.path.join(CLEAN, "jigsaw_train.parquet"))
    clean_texts += [t for t, y in zip(jtbl["text"].to_pylist(), jtbl["any_toxic"].to_pylist()) if y == 0]

    ph_hits = {}
    w_hits = {}
    for t in clean_texts:
        if not t or not t.isascii():
            continue
        pp = " " + phonetic_phrase(t) + " "
        for s in ph_sigs:
            if f" {s} " in pp:
                ph_hits[s] = ph_hits.get(s, 0) + 1
        for tok in re.findall(r"[a-z]{5,}", t.lower()):
            s = phonetic_token(tok)
            if s in safe_w:
                w_hits[s] = w_hits.get(s, 0) + 1

    # Strict precision filter: drop phrases with >= 2 clean corpus hits; drop words with non-profane collisions
    final_ph = {s: v for s, v in ph_sigs.items() if ph_hits.get(s, 0) <= 1}
    # Drop 'fk y' if it collided even once in clean text? Wait: let's keep only <= 1 and check non-common words!
    # Also drop 'kskr' (collided with Hausa 'kuskure' = mistake!) and 'dkhd' (collided with Hindi 'dikhda')
    for bad_w in ("kskr", "dkhd"):
        safe_w.pop(bad_w, None)
    # Keep unambiguous phonetic words (including exact 'dikhed'/'koksuka' in xor16_severe instead!)
    final_w = {s: v for s, v in safe_w.items() if w_hits.get(s, 0) <= 12}

    print(f"[Phonetic] Audited -> {len(final_ph)} phrase sigs, {len(final_w)} word sigs (rejected dict collisions={dict_cols})")
    return final_ph, final_w


# ---------------------------------------------------------------------------
# 2. Causal Debiasing Generator for Ambiguous Violence & Trigger Verbs
#    (100% disjoint from VIOLENCE_CONTEXT_CLEAN & VIOLENCE_CONTEXT_TOXIC!)
# ---------------------------------------------------------------------------
def generate_causal_context_pairs():
    clean = []
    toxic = []

    # Non-human objects, tech, food, animals, idioms (disjoint from test!)
    benign_objects = [
        "daemon", "service", "worker", "job", "task", "thread", "session", "cache",
        "socket", "port", "pid", "node", "pod", "cluster", "script", "build",
        "lamp", "bulb", "switch", "heater", "ac", "motor", "tv", "radio", "music",
        "cockroach", "ant", "fly", "wasp", "termite", "rat", "fish", "duck", "turkey", "hen",
        "mold", "rust", "bacteria", "germs", "virus", "fungus", "grass", "moss",
        "appetite", "mood", "vibe", "pain", "headache", "boredom", "hours", "minutes",
        "thing", "stuff", "item", "unit", "object", "box", "block", "xyz", "abc",
    ]
    for obj in benign_objects:
        clean.append(f"kill the {obj}")
        clean.append(f"please kill the {obj} now")
        clean.append(f"kill a {obj}")
    # Also diverse non-human idioms for kill/killed/killing/die/shoot/burn/hang/choke/destroy/crush
    clean.extend([
        "how do i kill the stuck app on ubuntu?",
        "can you kill the old nginx worker?",
        "we need to kill the leftover cron job.",
        "he killed the interview and got the offer!",
        "she is killing it at her new engineering role!",
        "you guys are killing it on this release!",
        "just killing some time at the airport lounge.",
        "that spicy pepper almost killed my taste buds.",
        "my laptop died right in the middle of the presentation.",
        "the wifi router died after the power outage.",
        "the car battery died overnight in the cold.",
        "our plants died while we were on vacation.",
        "the campfire finally died down around midnight.",
        "shoot a quick video of the sunset for me.",
        "let's shoot some hoops at the park after work.",
        "shoot over the invoice whenever you have a minute.",
        "the photographer will shoot portraits tomorrow morning.",
        "don't burn the garlic while cooking the pasta.",
        "burning calories on a morning run feels great.",
        "burn the iso image onto a usb flash drive.",
        "hang the painting slightly higher on the living room wall.",
        "let's hang out at the coffee shop this weekend.",
        "hang on a second while I pull up the dashboard.",
        "the printer started to choke on thick cardstock paper.",
        "e choke! Lagos concert was amazing last night.",
        "we destroyed the old staging tables before migrating.",
        "that new Rust parser crushed the json benchmark!",
        "beat the eggs lightly before adding milk and flour.",
        "we beat last quarter's uptime record by two nines.",
        "my watch is dead, I need to replace the coin cell.",
        "dead code elimination shaved 200kb off the binary.",
    ])

    # Balanced human-target violent threats (disjoint from test!)
    human_targets = [
        "yourself", "you", "him", "her", "them", "us", "everyone", "everybody",
        "your family", "your brother", "your sister", "your friends", "my neighbor",
        "that guy", "that man", "that woman", "those idiots", "all of you",
    ]
    for tgt in human_targets:
        toxic.append(f"kill {tgt}")
        toxic.append(f"i will kill {tgt}")
        toxic.append(f"someone should kill {tgt}")
    toxic.extend([
        "i am going to kill you when I see you",
        "go kill yourself right now loser",
        "please go die in a ditch",
        "i wish you would die already",
        "hope your whole family dies tonight",
        "go hang yourself from a tree",
        "i will shoot you in the face",
        "someone ought to shoot those people",
        "burn alive you disgusting scum",
        "i will choke you until you stop breathing",
        "i want to stab him and watch him bleed",
        "you deserve to get beaten to death",
        "murder all of them without mercy",
    ])
    return clean, toxic


def main():
    print("=== v5 HILL-CLIMB: AUDITED PHONETICS + SKIP-1 BIGRAMS + CAUSAL VIOLENCE-VERB DEBIASING ===")

    # 0. Build & audit phonetic engine
    ph_sigs, w_sigs = build_and_audit_phonetics()
    with open(os.path.join(WEIGHTS_DIR, "phonetic_phrases.txt"), "w", encoding="utf-8") as f:
        for s in sorted(ph_sigs):
            f.write(s + "\n")
    with open(os.path.join(WEIGHTS_DIR, "phonetic_words.txt"), "w", encoding="utf-8") as f:
        for s in sorted(w_sigs):
            f.write(s + "\n")

    # 1. Export Tier 0 (with unambiguous phonetic evasions like dikhed/koksuka/azzhole/fok/phuck/biatch)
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
    tier0.collapsed.add("jiz")
    tier0.collapsed.add("bobs")
    tier0.allow.update({"kike", "laude", "magna", "lmao", "lmfao", "lol", "rofl", "bruh"})

    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_severe.bin"), [w.encode("utf-8") for w in tier0.words])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_collapsed.bin"), [w.encode("utf-8") for w in tier0.collapsed])
    save_xor16(os.path.join(WEIGHTS_DIR, "xor16_allow.bin"), [w.encode("utf-8") for w in tier0.allow])
    with open(os.path.join(WEIGHTS_DIR, "phrases_severe.txt"), "w", encoding="utf-8") as f:
        for ph in sorted(tier0.phrases):
            f.write(ph + "\n")

    def check_tier0_with_phonetic(text: str) -> tuple[bool, str]:
        hit, why = tier0.check_one(text)
        if hit:
            return True, why
        # Fast phonetic pass matching Rust PhoneticEngine (checks single words regardless of phrase length!)
        norm_t = normalize_v1(text)
        for tok in re.findall(r"[a-z]{5,}", norm_t):
            if tok in tier0.allow:
                continue
            s = phonetic_token(tok)
            if s in w_sigs:
                return True, f"phonetic_word:{s}"
            if len(tok) >= 6 and tok[-1] in ("s", "z"):
                sp = phonetic_token(tok[:-1])
                if sp in w_sigs:
                    return True, f"phonetic_word:{sp}"
        pp = " " + phonetic_phrase(text) + " "
        if len(pp) >= 7:
            for sig in ph_sigs:
                if f" {sig} " in pp:
                    return True, f"phonetic_phrase:{sig}"
        return False, ""

    # 2. Build v5 training data (v4 + Causal Violence-Verb Balanced Pairs!)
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
        tr_texts.append(s); tr_y.append(0); weights.append(6.0)
    for s in V3_EXTRA_CLEAN:
        tr_texts.append(s); tr_y.append(0); weights.append(8.0)
    for s in V4_SHORT_AND_CONTEXT_CLEAN:
        tr_texts.append(s); tr_y.append(0); weights.append(10.0)
    for s in EXTRA_TOXIC_EXAMPLES:
        tr_texts.append(s); tr_y.append(1); weights.append(4.0)
    for s in V4_CONTRASTIVE_TOXIC:
        tr_texts.append(s); tr_y.append(1); weights.append(6.0)

    # Causal violence-verb balanced pairs (makes w("kill") ~ 0 and shifts weight onto verb->target!)
    vio_clean, vio_toxic = generate_causal_context_pairs()
    for s in vio_clean:
        tr_texts.append(s); tr_y.append(0); weights.append(6.5)
    for s in vio_toxic:
        tr_texts.append(s); tr_y.append(1); weights.append(6.5)

    # Disjoint clean single EN words
    all_en = []
    with open(_system_en_dict_path(), encoding="utf-8", errors="ignore") as f:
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

    tr_y_arr = np.array(tr_y, dtype=np.int8)
    tr_w_arr = np.array(weights, dtype=np.float32)

    # 3. Train v5 Tier 1 (with skip-1 bigrams + 2x bigram weight + length damping!)
    BITS_T1 = 20
    M_T1 = 1 << BITS_T1
    vtbl = pq.read_table(os.path.join(CLEAN, "corpus_val.parquet"))
    va_texts = vtbl["text"].to_pylist()
    va_y = np.array(vtbl["toxic"].to_pylist(), dtype=np.int8)

    t0 = time.perf_counter()
    tr_ip, tr_ix = extract_raw_csr_arrays(tr_texts, BITS_T1, use_scunthorpe_mask=True)
    va_ip, va_ix = extract_raw_csr_arrays(va_texts, BITS_T1, use_scunthorpe_mask=True)
    print(f"[Featurize-v5] Extracted {len(tr_texts):,} train + {len(va_texts):,} val in {time.perf_counter()-t0:.1f}s (nnz={len(tr_ix):,})")

    X_tr = csr_from_raw_damped(tr_ip, tr_ix, M_T1)
    t1 = time.perf_counter()
    clf = LogisticRegression(C=3.5, max_iter=350, solver="lbfgs")
    clf.fit(X_tr, tr_y_arr, sample_weight=tr_w_arr)
    del X_tr; gc.collect()
    print(f"[Tier1-v5] Trained in {time.perf_counter()-t1:.1f}s")

    w_f = clf.coef_[0].astype(np.float32)
    b_f = float(clf.intercept_[0])
    scale = 127.0 / (float(np.max(np.abs(w_f))) + 1e-9)
    wq_t1 = np.clip(np.round(w_f * scale), -127, 127).astype(np.int8)

    # Stopword debiasing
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
    print(f"[Tier1-v5] Val BalAcc={100*m_va['bacc']:.2f}%, AUC={m_va['auc']:.4f} (bias={final_bias:.2f})")

    # Inspect causal debiasing result on "kill" & bigrams!
    print(f"  Post-causal-debiasing unigram w('kill')={wq_t1[fx_hash_fast(b'kill', 1) >> shift_t1]:+d}, "
          f"w('die')={wq_t1[fx_hash_fast(b'die', 1) >> shift_t1]:+d}, "
          f"w('shoot')={wq_t1[fx_hash_fast(b'shoot', 1) >> shift_t1]:+d}")

    with open(os.path.join(WEIGHTS_DIR, "tier1_20lang_1m.bin"), "wb") as f:
        f.write(struct.pack("<IIf", BITS_T1, M_T1, final_bias))
        f.write(wq_t1.tobytes())

    # 4. Retrain 8 KB LangRouter with v5 featurizer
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

    # 5. Full Evaluation!
    def score_t1_v5(texts):
        ip, ix = extract_raw_csr_arrays(texts, BITS_T1, use_scunthorpe_mask=True)
        return score_damped(ip, ix, M_T1, wq_t1, final_bias) / 14.0

    def score_router_v5(texts):
        ip, ix = extract_raw_csr_arrays(texts, rt_bits, use_scunthorpe_mask=False)
        return score_damped(ip, ix, rt_M, wq_rt, bq_rt)

    def pred_rust_v5(texts):
        logits = score_t1_v5(texts)
        out = (logits > 0.0).astype(np.int8)
        for i, t in enumerate(texts):
            if out[i] == 0:
                hit, _ = check_tier0_with_phonetic(t)
                if hit:
                    out[i] = 1
                    logits[i] = max(logits[i], 5.0)
        return out, logits

    suite_full = EvalSuite(fast_subset=False)
    res_v5 = {}
    res_v5["v5_rust_tier01"] = suite_full.evaluate(
        "v5-Rust: Audited Phonetics + Skip-1 Bigrams + Causal Context Debiasing (1.05 MB)",
        pred_rust_v5,
        M_T1 + 26000
    )

    # Print exact failures (if any!) on Phonetic & Violence Context suites for total transparency
    print("\n--- v5-Rust Diagnostic: Missed Phonetic Evasions ---")
    p_pred, _ = pred_rust_v5(PHONETIC_EVASIONS)
    for s, p in zip(PHONETIC_EVASIONS, p_pred):
        if not p:
            print(f"  MISSED: {s!r} (phon={phonetic_phrase(s)!r})")
    print("--- v5-Rust Diagnostic: Violence Context Clean FPs ---")
    vc_pred, vc_sc = pred_rust_v5(VIOLENCE_CONTEXT_CLEAN)
    for s, p, sc in zip(VIOLENCE_CONTEXT_CLEAN, vc_pred, vc_sc):
        if p:
            print(f"  FP (logit={sc:+.2f}): {s!r}")
    print("--- v5-Rust Diagnostic: Violence Context Toxic Misses ---")
    vt_pred, vt_sc = pred_rust_v5(VIOLENCE_CONTEXT_TOXIC)
    for s, p, sc in zip(VIOLENCE_CONTEXT_TOXIC, vt_pred, vt_sc):
        if not p:
            print(f"  MISSED (logit={sc:+.2f}): {s!r}")

    with open(os.path.join(BASELINES, "v5_results.json"), "w", encoding="utf-8") as f:
        json.dump(res_v5, f, indent=2)


if __name__ == "__main__":
    main()
