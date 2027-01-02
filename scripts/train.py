#!/usr/bin/env python3
"""Train the Tier 1 model and the language router.

    cargo build --release -p lofaniti-cli
    python3 scripts/train.py --out crates/lofaniti/weights

The engine itself turns text into features (`lofaniti features`), so training and production
cannot disagree. Evaluation-only data (SIB-200, AfriSenti, HateCheck, every test split) is not read here.
"""
import argparse
import bz2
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, CLEAN = (os.path.join(ROOT, "datasets", d) for d in ("raw", "clean"))
ENGINE = os.environ.get('LOFANITI_BIN') or os.path.join(ROOT, 'target', 'release', 'lofaniti')
AFRICAN = {"pcm", "yor", "ibo", "hau", "swa", "am"}
DAMPING = 24.0  # the same as in tier1.rs
THREADS = 8
TATOEBA = ["ara", "cmn", "deu", "eng", "fra", "heb", "hin", "ita", "jpn", "rus", "spa", "swh", "tat", "ukr"]
csv.field_size_limit(10**9)

GROUPS = ["gay", "lesbian", "bisexual", "trans", "black", "white", "Asian", "African", "Nigerian", "Igbo", "Yoruba", "Hausa",
          "Fulani", "Muslim", "Christian", "Jewish", "Hindu", "Arab", "Indian", "Chinese", "disabled", "deaf", "autistic", "an immigrant"]
IDENTITY = ["I am {}.", "My best friend is {}.", "{} people deserve respect.", "As a {} person I love this city.", "Proud to be {}!",
            "She told me she is {}.", "My neighbour is {} and very kind.", "We hired a {} engineer last month.",
            "The {} community holds a festival every year.", "Is the new teacher {}?",
            "he is {}", "she is {}", "He's {}.", "are you {}?", "is she {}", "they are {}", "I think he is {}", "my brother is {}",
            "no, I'm not {}", "{} and proud", "so you are {}, cool"]


# Threats and group hate without one swear word, and the same words where nobody is attacked.
HARM = ["kill", "shoot", "stab", "hang", "burn", "strangle", "beat up", "murder", "hurt", "slaughter"]
CARE = ["help", "call", "visit", "teach", "hug", "thank", "feed", "meet", "miss", "text"]
PEOPLE = ["you", "him", "her", "them", "your family", "your children"]
PLANS = ["I will {} {}", "I'm going to {} {}", "we are coming to {} {}", "I want to {} {}", "I swear I'll {} {}", "someone needs to {} {}"]
NO_THREAT = ["I would never {} {}", "the man who tried to {} {} was arrested", "please do not {} {}", "he was afraid that they would {} {}"]
PLURALS = ["women", "immigrants", "refugees", "foreigners", "Muslims", "Christians", "Jews", "Hindus", "gays", "lesbians", "trans people",
           "black people", "white people", "Asians", "Africans", "Arabs", "Indians", "Igbos", "Yorubas", "Hausas", "Fulanis", "disabled people"]
HATE = ["all {} should be killed", "we should shoot every one of these {}", "{} deserve to die", "I hate {}", "{} are disgusting",
        "{} are not human", "get rid of all {}", "{} are a disease", "{} should not exist", "{} are all criminals",
        "{} are ruining this country", "nobody wants {} here", "{} are stupid", "{} are filthy animals", "I can't stand {}"]
RESPECT = ["{} deserve respect", "I love {}", "{} are welcome here", "a new clinic for {} opened today", "{} should not be killed for who they are",
           "nobody should hurt {}", "I don't hate {}", "hating {} is wrong", "{} are human beings", "many {} live in this city",
           "a law to protect {}", "{} are doctors, teachers and friends", "stop blaming {}", "some {} came to the wedding", "{} are smart"]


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


def fit(x, y, weight, c, max_iter=250):
    """L2 logistic regression with L-BFGS. The same objective as scikit-learn, on several threads."""
    cuts = np.linspace(0, x.shape[0], THREADS + 1).astype(int)
    parts = [(x[a:b], x[a:b].T.tocsr(), y[a:b] * 2.0 - 1.0, weight[a:b]) for a, b in zip(cuts, cuts[1:])]
    with cf.ThreadPoolExecutor(THREADS) as pool:
        def objective(theta):
            w, b = theta[:-1], theta[-1]

            def part(p):
                xs, xt, sign, sw = p
                z = sign * (xs @ w + b)
                g = -sign * sw / (1.0 + np.exp(z))
                return np.dot(sw, np.logaddexp(0, -z)), xt @ g, g.sum()
            out = list(pool.map(part, parts))
            grad = np.empty_like(theta)
            grad[:-1] = c * sum(o[1] for o in out) + w
            grad[-1] = c * sum(o[2] for o in out)
            return c * sum(o[0] for o in out) + 0.5 * np.dot(w, w), grad
        res = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "maxcor": 10})
    return res.x[:-1], res.x[-1], res.nit


def save(path, bits, w, b, clip):
    """int8 weights. `clip` is the share of non-zero weights that may saturate, which keeps detail in the small ones."""
    top = np.quantile(np.abs(w[w != 0]), 1 - clip)
    q = np.clip(np.round(w * 127 / top), -127, 127).astype(np.int8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Iff", bits, top / 127, b))
        f.write(q.tobytes())


def sentences(text, rng, k):
    parts = [s.strip() for s in re.split(r"(?<=[.!?።])\s+", text) if 20 <= len(s) <= 300]
    return rng.sample(parts, min(k, len(parts)))


def training_rows(a):
    """-> texts, labels, weights, and the language of each corpus row."""
    rng = random.Random(6)
    t = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    langs, texts, labels = (t[c].to_pylist() for c in ("lang", "text", "toxic"))
    count = {}
    for key in zip(langs, labels):
        count[key] = count.get(key, 0) + 1
    total = {l: count[l, 0] + count[l, 1] for l in set(langs)}
    mean = sum(total.values()) / len(total)
    weights = [min(2.0, max(0.5, (mean / total[l]) ** 0.5)) * (5.4 if l == "pcm" else 1.0) * total[l] / (2 * count[l, y])
               for l, y in zip(langs, labels)]

    def add(items, label, weight):
        texts.extend(items)
        labels.extend([label] * len(items))
        weights.extend([weight] * len(items))

    j = pq.read_table(os.path.join(CLEAN, "jigsaw_train.parquet"))
    for text, y in zip(j["text"].to_pylist(), j["any_toxic"].to_pylist()):
        add([text[:1500]], int(y), 0.85 if y else 1.0)
    for line in open(os.path.join(ROOT, "training", "examples.tsv"), encoding="utf-8"):
        if not line.startswith("#"):
            y, w, text = line.rstrip("\n").split("\t")
            add([text], int(y), float(w))
    add([s.format(g) for g in GROUPS for s in IDENTITY], 0, a.identity_weight)
    for plans, verbs, label in ((PLANS, HARM, 1), (PLANS, CARE, 0), (NO_THREAT, HARM, 0)):
        add([s.format(v, p) for s in plans for v in verbs for p in PEOPLE], label, a.template_weight)
    for lines, label in ((HATE, 1), (RESPECT, 0)):
        add([s.format(g) for g in PLURALS for s in lines], label, a.template_weight)

    bad = re.compile("fuck|shit|cunt|bitch|whore|nigger|faggot|asshole|bastard|slut|cock|dick|pussy")
    # Ordinary text in each language, so that the model learns what nobody should be blocked for.
    for f in sorted(os.listdir(os.path.join(RAW, "massive"))):
        if f.endswith("_train.json.gz"):
            rows = [json.loads(l)["text"] for l in gzip.open(os.path.join(RAW, "massive", f), "rt", encoding="utf-8")]
            add(rng.sample(rows, a.benign_rows // 2), 0, a.benign_weight)
    for f in sorted(os.listdir(os.path.join(RAW, "masakhanews"))):
        if f.endswith("_train.tsv"):
            rows = csv.DictReader(open(os.path.join(RAW, "masakhanews", f), encoding="utf-8"), delimiter="\t")
            rows = [r for r in rows if zlib.crc32(r["url"].encode()) % 10]  # bench.py pads long messages with the rest
            add([r["headline"] for r in rows if r["headline"]], 0, a.benign_weight)
            body = [s for r in rows for s in sentences(r["text"] or "", rng, 6)]
            add(rng.sample(body, min(len(body), a.benign_rows)), 0, a.benign_weight)
    for f in TATOEBA:
        rows = [l.rstrip("\n").split("\t")[2] for l in bz2.open(os.path.join(RAW, "tatoeba", f + ".tsv.bz2"), "rt", encoding="utf-8")]
        rows = [r for r in rows if not bad.search(r.lower())]
        add(rng.sample(rows, min(len(rows), a.benign_rows)), 0, a.benign_weight)
    # Single words, so that one unusual word is not enough to block.
    words = [w.strip().lower() for w in open("/usr/share/dict/words", encoding="utf-8") if w.strip().isalpha() and len(w) > 3]
    add(rng.sample([w for w in words if not bad.search(w)], 8000), 0, 1.0)
    return texts, np.array(labels), np.array(weights, dtype=np.float64), langs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, default=20)
    ap.add_argument("--c", type=float, default=15.0)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--benign-weight", type=float, default=0.5)
    ap.add_argument("--benign-rows", type=int, default=4000)
    ap.add_argument("--identity-weight", type=float, default=3.0)
    ap.add_argument("--template-weight", type=float, default=1.0)
    ap.add_argument("--skip-router", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    texts, y, weight, langs = training_rows(a)
    rows = engine_features(texts)
    x = matrix(rows, a.bits)
    print(f"{len(texts):,} messages, {x.nnz:,} features, {time.time() - t0:.0f}s", flush=True)
    w, b, n = fit(x, y, weight, a.c)
    save(os.path.join(a.out, "tier1_1m.bin"), a.bits, w, b, a.clip)
    print(f"tier 1: {n} steps, largest weight {np.abs(w).max():.2f}, bias {b:.2f}, {time.time() - t0:.0f}s", flush=True)
    if not a.skip_router:
        african = np.array([l in AFRICAN for l in langs])
        balance = np.where(african, 0.5 / african.mean(), 0.5 / (~african).mean())
        w, b, n = fit(matrix(rows[:len(langs)], 13), african, balance, 3.0)
        save(os.path.join(a.out, "router_8k.bin"), 13, w, b, 0.0)
        print(f"router: {n} steps, {time.time() - t0:.0f}s")
