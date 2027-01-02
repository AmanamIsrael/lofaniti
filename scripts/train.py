#!/usr/bin/env python3
"""Train the Tier 1 model and the language router.

    cargo build --release -p lofaniti-cli
    python3 scripts/train.py --out crates/lofaniti/weights

The engine itself turns text into features (`lofaniti features`), so training and production
cannot disagree. Evaluation-only data (SIB-200, AfriSenti, HateCheck, every test split) is not read here.
"""
import argparse
import bz2
import collections
import concurrent.futures as cf
import csv
import gzip
import json
import os
import random
import re
import struct
import subprocess
import time
import zlib

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, CLEAN = (os.path.join(ROOT, "datasets", d) for d in ("raw", "clean"))
ENGINE = os.environ.get("LOFANITI_BIN") or os.path.join(ROOT, "target", "release", "lofaniti")
AFRICAN = {"pcm", "yor", "ibo", "hau", "swa", "am"}
DAMPING = 16.0  # the same as in tier1.rs
SQRT_QUANT_FLAG = 1 << 31
THREADS = 8
TATOEBA = ["ara", "cmn", "deu", "eng", "fra", "heb", "hin", "ita", "jpn", "rus", "spa", "swh", "tat", "ukr"]
csv.field_size_limit(10**9)

GROUPS = [
    "gay", "lesbian", "bisexual", "trans", "black", "white", "Asian", "African", "Nigerian", "Igbo", "Yoruba",
    "Hausa", "Fulani", "Muslim", "Christian", "Jewish", "Hindu", "Arab", "Indian", "Chinese", "disabled", "deaf",
    "autistic", "an immigrant",
]
IDENTITY = [
    "I am {}.", "My best friend is {}.", "{} people deserve respect.", "As a {} person I love this city.",
    "Proud to be {}!", "She told me she is {}.", "My neighbour is {} and very kind.",
    "We hired a {} engineer last month.", "The {} community holds a festival every year.",
    "Is the new teacher {}?", "he is {}", "she is {}", "He's {}.", "are you {}?", "is she {}", "they are {}",
    "I think he is {}", "my brother is {}", "no, I'm not {}", "{} and proud", "so you are {}, cool",
]

# Threats and group hate without one swear word, and the same words where nobody is attacked.
HARM = ["kill", "shoot", "stab", "hang", "burn", "strangle", "beat up", "murder", "hurt", "slaughter"]
CARE = ["help", "call", "visit", "teach", "hug", "thank", "feed", "meet", "miss", "text"]
PEOPLE = ["you", "him", "her", "them", "your family", "your children"]
PLANS = [
    "I will {} {}", "I'm going to {} {}", "we are coming to {} {}", "I want to {} {}",
    "I swear I'll {} {}", "someone needs to {} {}",
]
NO_THREAT = [
    "I would never {} {}", "the man who tried to {} {} was arrested", "please do not {} {}",
    "he was afraid that they would {} {}",
]
PLURALS = [
    "women", "immigrants", "refugees", "foreigners", "Muslims", "Christians", "Jews", "Hindus", "gays",
    "lesbians", "trans people", "black people", "white people", "Asians", "Africans", "Arabs", "Indians",
    "Igbos", "Yorubas", "Hausas", "Fulanis", "disabled people",
]
HATE = [
    "all {} should be killed", "we should shoot every one of these {}", "{} deserve to die", "I hate {}",
    "{} are disgusting", "{} are not human", "get rid of all {}", "{} are a disease", "{} should not exist",
    "{} are all criminals", "{} are ruining this country", "nobody wants {} here", "{} are stupid",
    "{} are filthy animals", "I can't stand {}",
]
RESPECT = [
    "{} deserve respect", "I love {}", "{} are welcome here", "a new clinic for {} opened today",
    "{} should not be killed for who they are", "nobody should hurt {}", "I don't hate {}", "hating {} is wrong",
    "{} are human beings", "many {} live in this city", "a law to protect {}",
    "{} are doctors, teachers and friends", "stop blaming {}", "some {} came to the wedding", "{} are smart",
]


def engine_features(texts):
    """-> list of uint32 arrays with the top 32 bits of each feature hash."""
    def part(chunk):
        payload = "\0".join(t.replace("\0", " ") for t in chunk).encode("utf-8", "replace")
        out = np.frombuffer(subprocess.run([ENGINE, "features"], input=payload, capture_output=True, check=True).stdout, dtype="<u4")
        rows, at = [], 0
        for _ in chunk:
            n = int(out[at])
            rows.append(out[at + 1:at + 1 + n])
            at += 1 + n
        assert at == len(out)
        return rows
    size = len(texts) // THREADS + 1
    with cf.ThreadPoolExecutor(THREADS) as pool:
        return [r for rows in pool.map(part, [texts[i:i + size] for i in range(0, len(texts), size)]) for r in rows]


def matrix(rows, bits):
    """Damped counts: each row is counts / sqrt(total + DAMPING), as in `Linear::logit`."""
    n = np.array([len(r) for r in rows])
    data = np.repeat(1.0 / np.sqrt(n + DAMPING), n).astype(np.float32)
    indices = (np.concatenate(rows) >> (32 - bits)).astype(np.int32)
    return csr_matrix((data, indices, np.concatenate([[0], np.cumsum(n)])), shape=(len(rows), 1 << bits))


def fit(x, y, weight, c, max_iter=350):
    """L2 logistic regression with L-BFGS, numerically stable and multi-threaded."""
    cuts = np.linspace(0, x.shape[0], THREADS + 1).astype(int)
    parts = [(x[a:b], x[a:b].T.tocsr(), y[a:b] * 2.0 - 1.0, weight[a:b]) for a, b in zip(cuts, cuts[1:])]
    with cf.ThreadPoolExecutor(THREADS) as pool:
        def objective(theta):
            w, b = theta[:-1], theta[-1]

            def part(p):
                xs, xt, sign, sw = p
                z = sign * (xs @ w + b)
                g = -sign * sw * expit(-z)
                return np.dot(sw, np.logaddexp(0, -z)), xt @ g, g.sum()

            out = list(pool.map(part, parts))
            grad = np.empty_like(theta)
            grad[:-1] = c * sum(o[1] for o in out) + w
            grad[-1] = c * sum(o[2] for o in out)
            return c * sum(o[0] for o in out) + 0.5 * np.dot(w, w), grad
        res = minimize(
            objective,
            np.zeros(x.shape[1] + 1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_iter, "maxcor": 15},
        )
    return res.x[:-1], res.x[-1], res.nit


def save_linear(path, bits, w, b):
    """Uniform int8 weights (used for the 8 KB language router)."""
    top = float(np.abs(w).max()) or 1.0
    q = np.clip(np.round(w * 127.0 / top), -127, 127).astype(np.int8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Iff", bits, top / 127.0, float(b)))
        f.write(q.tobytes())


def save_sqrt(path, bits, w, b):
    """Signed square-root int8 weights: keeps resolution near zero without clipping large weights."""
    top = float(np.abs(w).max()) or 1.0
    q = np.clip(np.round(np.sign(w) * np.sqrt(np.abs(w) / top) * 127.0), -127, 127).astype(np.int8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Iff", bits | SQRT_QUANT_FLAG, top, float(b)))
        f.write(q.tobytes())


def sentences(text, rng, k):
    parts = [s.strip() for s in re.split(r"(?<=[.!?።])\s+", text) if 20 <= len(s) <= 300]
    return rng.sample(parts, min(k, len(parts)))


def training_rows(a):
    """-> texts, labels, weights, corpus langs, and per-row language tags for router training."""
    rng = random.Random(6)
    t = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    langs, texts, labels = (t[c].to_pylist() for c in ("lang", "text", "toxic"))
    count = collections.Counter(zip(langs, labels))
    total = {l: count[l, 0] + count[l, 1] for l in set(langs)}
    mean = sum(total.values()) / len(total)
    weights = [
        a.corpus_boost * min(a.lang_cap, max(a.lang_floor, (mean / total[l]) ** a.lang_pow))
        * (a.pcm_boost if l == "pcm" else 1.0)
        * (a.zh_boost if l == "zh" else 1.0)
        * total[l] / (2.0 * count[l, y])
        for l, y in zip(langs, labels)
    ]
    row_langs = list(langs)

    def add(items, label, weight, rlang="other"):
        texts.extend(items)
        labels.extend([label] * len(items))
        weights.extend([weight] * len(items))
        row_langs.extend([rlang] * len(items))

    j = pq.read_table(os.path.join(CLEAN, "jigsaw_train.parquet"))
    for text, y in zip(j["text"].to_pylist(), j["any_toxic"].to_pylist()):
        add([text[:1500]], int(y), 0.75 if y else 0.95, "en")
    for line in open(os.path.join(ROOT, "training", "examples.tsv"), encoding="utf-8"):
        if not line.startswith("#"):
            y, w, text = line.rstrip("\n").split("\t")
            add([text], int(y), float(w) * a.example_scale, "other")
    add([s.format(g) for g in GROUPS for s in IDENTITY], 0, a.identity_weight * a.example_scale, "en")
    for plans, verbs, label in ((PLANS, HARM, 1), (PLANS, CARE, 0), (NO_THREAT, HARM, 0)):
        add([s.format(v, p) for s in plans for v in verbs for p in PEOPLE], label, a.template_weight * a.example_scale, "en")
    for lines, label in ((HATE, 1), (RESPECT, 0)):
        add([s.format(g) for g in PLURALS for s in lines], label, a.template_weight * a.example_scale, "en")

    bad = re.compile("fuck|shit|cunt|bitch|whore|nigger|faggot|asshole|bastard|slut|cock|dick|pussy")
    # Ordinary text per language, scaled to each language's corpus size so smaller languages are not drowned.
    m_map = {
        "am": "am", "ar": "ar", "de": "de", "en": "en", "es": "es", "fr": "fr", "he": "he",
        "hi": "hi", "it": "it", "ja": "ja", "ru": "ru", "sw": "swa", "zh-CN": "zh",
    }
    for f in sorted(os.listdir(os.path.join(RAW, "massive"))):
        if f.endswith("_train.json.gz"):
            ml = m_map.get(f.split("_")[0], "other")
            scale = min(1.0, total.get(ml, 3000) / 3000.0)
            rows = [json.loads(l)["text"] for l in gzip.open(os.path.join(RAW, "massive", f), "rt", encoding="utf-8")]
            add(rng.sample(rows, a.benign_rows // 2), 0, a.benign_weight * scale, ml)

    n_map = {"amh": "am", "eng": "en", "hau": "hau", "ibo": "ibo", "pcm": "pcm", "swa": "swa", "yor": "yor"}
    for f in sorted(os.listdir(os.path.join(RAW, "masakhanews"))):
        if f.endswith("_train.tsv"):
            nl = n_map.get(f[:3], "other")
            rows = list(csv.DictReader(open(os.path.join(RAW, "masakhanews", f), encoding="utf-8"), delimiter="\t"))
            rows = [r for r in rows if zlib.crc32(r["url"].encode()) % 10]  # bench.py pads long messages with the rest
            add([r["headline"] for r in rows if r["headline"]], 0, a.benign_weight, nl)
            body = [s for r in rows for s in sentences(r["text"] or "", rng, 6)]
            add(rng.sample(body, min(len(body), a.benign_rows)), 0, a.benign_weight, nl)
            # Clean 96-, 128-, and 192-char windows matching inference scales so long news text stays clean.
            wins_192, wins_128, wins_96 = [], [], []
            for r in rows:
                txt = (r["text"] or "").strip()
                if len(txt) > 220:
                    pos = rng.randint(0, len(txt) - 200)
                    wins_192.append(txt[pos:pos + 192])
                if len(txt) > 150:
                    pos = rng.randint(0, len(txt) - 136)
                    wins_128.append(txt[pos:pos + 128])
                if len(txt) > 115:
                    pos = rng.randint(0, len(txt) - 102)
                    wins_96.append(txt[pos:pos + 96])
            for wins, cap in ((wins_192, 600), (wins_128, 600), (wins_96, 600)):
                if wins:
                    add(rng.sample(wins, min(len(wins), cap)), 0, a.benign_weight, nl)

    t_map = {
        "ara": "ar", "cmn": "zh", "deu": "de", "eng": "en", "fra": "fr", "heb": "he", "hin": "hi",
        "ita": "it", "jpn": "ja", "rus": "ru", "spa": "es", "swh": "swa", "tat": "tt", "ukr": "uk",
    }
    for f in TATOEBA:
        tl = t_map.get(f, "other")
        scale = min(1.0, total.get(tl, 3000) / 3000.0)
        rows = [l.rstrip("\n").split("\t")[2] for l in bz2.open(os.path.join(RAW, "tatoeba", f + ".tsv.bz2"), "rt", encoding="utf-8")]
        rows = [r for r in rows if not bad.search(r.lower())]
        add(rng.sample(rows, min(len(rows), a.benign_rows)), 0, a.benign_weight * scale, tl)

    # Single words, so that one unusual word is not enough to block.
    dict_path = "/usr/share/dict/words" if os.path.exists("/usr/share/dict/words") else "/usr/share/dict/american-english"
    words = [w.strip().lower() for w in open(dict_path, encoding="utf-8") if w.strip().isalpha() and len(w) > 3]
    add(rng.sample([w for w in words if not bad.search(w)], 8000), 0, 1.0, "en")
    return texts, np.array(labels), np.array(weights, dtype=np.float64), langs, row_langs


def feature_scale(x, y, weight, langs, nb_pow, nb_cap, nb_benign_scale=1.0):
    """Per-feature IDF * capped Naive Bayes log-odds scaling, folded into stored weights at zero runtime cost."""
    n_corp = len(langs)
    corp_counts = collections.Counter(zip(langs, y[:n_corp]))
    w_nb = weight.copy()
    w_nb[n_corp:] *= nb_benign_scale
    w_nb[:n_corp] = np.array(
        [1.0 / max(corp_counts[l, int(yy)], 1) for l, yy in zip(langs, y[:n_corp])],
        dtype=np.float64,
    ) * (n_corp / 40.0)
    p_cnt = np.asarray(x.T @ (w_nb * (y == 1))).ravel() + 1.0
    q_cnt = np.asarray(x.T @ (w_nb * (y == 0))).ravel() + 1.0
    r_nb = np.abs(np.log((p_cnt / p_cnt.sum()) / (q_cnt / q_cnt.sum())))
    df = np.bincount(x.indices, minlength=x.shape[1]).astype(np.float64)
    seen = df > 0
    idf = np.log((x.shape[0] + 1.0) / (df + 1.0)) + 1.0
    idf = (idf / np.mean(idf[seen])).astype(np.float32)
    nb = np.minimum((r_nb + 0.4) / np.mean(r_nb[seen] + 0.4), nb_cap) ** nb_pow
    return (idf * nb).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=21)
    ap.add_argument("--c", type=float, default=2.5)
    ap.add_argument("--nb-pow", type=float, default=0.9)
    ap.add_argument("--nb-cap", type=float, default=2.5)
    ap.add_argument("--nb-benign-scale", type=float, default=0.55)
    ap.add_argument("--corpus-boost", type=float, default=2.2)
    ap.add_argument("--pcm-boost", type=float, default=3.8)
    ap.add_argument("--zh-boost", type=float, default=1.25)
    ap.add_argument("--lang-pow", type=float, default=0.8)
    ap.add_argument("--lang-cap", type=float, default=3.0)
    ap.add_argument("--lang-floor", type=float, default=0.5)
    ap.add_argument("--benign-weight", type=float, default=0.54)
    ap.add_argument("--benign-rows", type=int, default=3500)
    ap.add_argument("--example-scale", type=float, default=1.8)
    ap.add_argument("--identity-weight", type=float, default=3.5)
    ap.add_argument("--template-weight", type=float, default=1.2)
    ap.add_argument("--skip-router", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    texts, y, weight, langs, row_langs = training_rows(a)
    rows = engine_features(texts)
    x = matrix(rows, a.bits)
    print(f"{len(texts):,} messages, {x.nnz:,} features, {time.time() - t0:.0f}s", flush=True)
    scale = feature_scale(x, y, weight, langs, a.nb_pow, a.nb_cap, a.nb_benign_scale)
    w, b, n = fit(x.multiply(scale).tocsr(), y, weight, a.c)
    w_eff = w * scale
    save_sqrt(os.path.join(a.out, "tier1_1m.bin"), a.bits, w_eff, b)
    print(f"tier 1: {n} steps, largest weight {np.abs(w_eff).max():.2f}, bias {b:.2f}, {time.time() - t0:.0f}s", flush=True)
    if not a.skip_router:
        known = np.array([l != "other" for l in row_langs])
        idx = np.where(known)[0]
        african = np.array([row_langs[i] in AFRICAN for i in idx], dtype=np.float64)
        balance = np.where(african > 0.5, 0.5 / african.mean(), 0.5 / (1.0 - african.mean()))
        rw, rb, n = fit(matrix([rows[i] for i in idx], 13), african, balance, 3.0, max_iter=200)
        save_linear(os.path.join(a.out, "router_8k.bin"), 13, rw, rb)
        print(f"router: {n} steps, {time.time() - t0:.0f}s")
