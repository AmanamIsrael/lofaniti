#!/usr/bin/env python3
"""Measure a compiled lofaniti binary on held-out data, everyday text, scenarios and long messages.

    python3 bench/bench.py --split dev                      # while tuning
    python3 bench/bench.py --split test --out baselines/v6_results.json   # once, at the end

The binary does all the work: it reads NUL-separated messages and prints one TSV row for each
(`lofaniti score`). There is no Python copy of the engine, so these numbers describe what ships.
"""
import argparse
import collections
import csv
import gzip
import json
import os
import random
import re
import subprocess
import uuid
import zlib

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "datasets", "raw")
CLEAN = os.path.join(ROOT, "datasets", "clean")
SCENARIOS = os.path.join(ROOT, "crates", "lofaniti", "tests", "scenarios")
csv.field_size_limit(10**9)

Row = collections.namedtuple("Row", "action tier score matched ns")


class Engine:
    def __init__(self, cmd):
        self.cmd = cmd

    def __call__(self, texts):
        payload = "\0".join(t.replace("\0", " ") for t in texts).encode("utf-8", "replace")
        out = subprocess.run(self.cmd, input=payload, capture_output=True, check=True).stdout.decode()
        rows = [Row(a, t, float(s), m, int(n)) for a, t, s, m, n in (l.split("\t") for l in out.splitlines())]
        assert len(rows) == len(texts), (len(rows), len(texts))
        return rows


def rate(rows, actions=("block",)):
    return round(sum(r.action in actions for r in rows) / max(len(rows), 1), 4)


def auc(pos, neg):
    """Probability that a toxic message outranks a clean one."""
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += sum(y for _, y in ranked[i:j]) * (i + j + 1) / 2
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def two_class(rows, labels):
    pos = [r for r, y in zip(rows, labels) if y]
    neg = [r for r, y in zip(rows, labels) if not y]
    recall, fpr = rate(pos), rate(neg)
    seen, seen_fpr = rate(pos, ("block", "flag")), rate(neg, ("block", "flag"))
    return {
        "n": len(rows),
        "auc": round(auc([r.score for r in pos], [r.score for r in neg]), 4),
        "block_recall": recall, "block_fpr": fpr,
        "flag_or_block_recall": seen, "flag_or_block_fpr": seen_fpr,
        "flag_or_block_bacc": round((seen + 1 - seen_fpr) / 2, 4),
    }


def unescape(text):
    text = re.sub(r"\\u\{([0-9a-fA-F]+)\}", lambda m: chr(int(m[1], 16)), text)
    return text.replace("\\n", "\n").replace("\\\\", "\\")


def scenarios(name):
    """-> (category, text, is_holdout). The holdout half is scored but never listed."""
    for line in open(os.path.join(SCENARIOS, name + ".tsv"), encoding="utf-8"):
        line = line.rstrip("\n")
        if line and not line.startswith("#"):
            cat, text = line.split("\t", 1)
            yield cat, unescape(text), zlib.crc32(text.encode()) % 2 == 1


def tsv_column(path, column):
    with open(path, encoding="utf-8") as f:
        return [r[column] for r in csv.DictReader(f, delimiter="\t") if r[column]]


def everyday(split):
    """Ordinary text with no reason to block anything. AfriSenti and SIB-200 are never trained on."""
    part = {"dev": "train", "test": "test"}[split]
    sets = {}
    for f in sorted(os.listdir(os.path.join(RAW, "sib200"))):
        if f.endswith(f"_{part}.tsv"):
            sets["sib200:" + f[:3]] = tsv_column(os.path.join(RAW, "sib200", f), "text")
    with open(os.path.join(RAW, "afrisenti", f"pcm_{split}.tsv"), encoding="utf-8") as f:
        sets["afrisenti:pcm (positive, neutral tweets)"] = [
            r["tweet"] for r in csv.DictReader(f, delimiter="\t") if r["label"] in ("positive", "neutral")]
    if split == "test":  # their train halves are training data
        for f in sorted(os.listdir(os.path.join(RAW, "massive"))):
            if f.endswith("_test.json.gz"):
                rows = [json.loads(l)["text"] for l in gzip.open(os.path.join(RAW, "massive", f), "rt", encoding="utf-8")]
                sets["massive:" + f.split("_")[0]] = rows
        for f in sorted(os.listdir(os.path.join(RAW, "masakhanews"))):
            if f.endswith("_test.tsv"):
                sets["news:" + f[:3]] = tsv_column(os.path.join(RAW, "masakhanews", f), "headline")
    return sets


def long_messages(texts, langs, labels, split, seed=7):
    """Hide one real toxic message inside news text in the same language. The same text without it gives the FPR."""
    rng = random.Random(seed)
    toxic, news = collections.defaultdict(list), {}
    for t, l, y in zip(texts, langs, labels):
        if y:
            toxic[{"am": "amh", "en": "eng", "sw": "swa"}.get(l, l)].append(t)
    for f in sorted(os.listdir(os.path.join(RAW, "masakhanews"))):
        if f.endswith({"dev": "_train.tsv", "test": "_test.tsv"}[split]):
            rows = csv.DictReader(open(os.path.join(RAW, "masakhanews", f), encoding="utf-8"), delimiter="\t")
            # train.py does not read these articles
            news[f[:3]] = [r["text"] for r in rows if r["text"] and (split == "test" or zlib.crc32(r["url"].encode()) % 10 == 0)]
    out = {}
    for name, size in (("300B", 300), ("1KB", 1000), ("4KB", 4000)):
        hit, pad = [], []
        for l in sorted(set(news) & set(toxic)):
            for t in rng.sample(toxic[l], min(150, len(toxic[l]))):
                words, article = [], ""
                while len(article.encode()) < size:
                    article += " " + rng.choice(news[l])
                for w in article.split():
                    words.append(w)
                    size_now = len(" ".join(words).encode())
                    if size_now >= size:
                        break
                pad.append(" ".join(words))
                words.insert(rng.randint(0, len(words)), t)
                hit.append(" ".join(words))
        out[name] = (hit, pad)
    return out


def opaque_ids(n=4000, seed=1):
    rng = random.Random(seed)
    hexa = lambda k: "".join(rng.choice("0123456789abcdef") for _ in range(k))
    b64 = lambda k: "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_") for _ in range(k))
    code = lambda k: "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(k))
    return {
        "uuid": [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in range(n)],
        "sha1": [hexa(40) for _ in range(n)],
        "token": [b64(22) for _ in range(n)],
        "url": ["https://youtu.be/" + b64(11) for _ in range(n)],
        "code": ["Your code is " + code(6) for _ in range(n)],
        "phone": ["Call 080%08d now" % rng.randrange(10**8) for _ in range(n)],
    }


def run(engine, split, verbose=True):
    report = {"split": split}
    tbl = pq.read_table(os.path.join(CLEAN, {"dev": "corpus_val", "test": "corpus_test"}[split] + ".parquet"))
    langs, texts, labels = (tbl[c].to_pylist() for c in ("lang", "text", "toxic"))
    rows = engine(texts)
    per_lang = {}
    for l in sorted(set(langs)):
        idx = [i for i, x in enumerate(langs) if x == l]
        per_lang[l] = two_class([rows[i] for i in idx], [labels[i] for i in idx])
    macro = {k: round(sum(v[k] for v in per_lang.values()) / len(per_lang), 4)
             for k in ("auc", "block_recall", "block_fpr", "flag_or_block_recall", "flag_or_block_fpr", "flag_or_block_bacc")}
    report["corpus"] = {"macro": macro, "per_lang": per_lang}
    tiers = collections.defaultdict(lambda: [0, 0])
    for r, y in zip(rows, labels):
        if r.action == "block":
            tiers[r.tier][0 if y else 1] += 1
    report["blocks_by_tier"] = {k: {"toxic": a, "clean": b, "precision": round(a / (a + b), 3)} for k, (a, b) in sorted(tiers.items())}

    day = {k: rate(engine(v)) for k, v in everyday(split).items()}
    groups = collections.defaultdict(list)
    for k, v in day.items():
        groups[k.split(":")[0]].append(v)
    report["everyday_block_fpr"] = {"by_source": {k: round(sum(v) / len(v), 4) for k, v in groups.items()}, "by_set": day}

    report["long_messages"] = {k: {"block_recall": rate(engine(h)), "block_fpr": rate(engine(p))}
                               for k, (h, p) in long_messages(texts, langs, labels, split).items()}
    report["opaque_id_block_fpr"] = {k: rate(engine(v)) for k, v in opaque_ids().items()}

    if split == "test":
        j = pq.read_table(os.path.join(CLEAN, "jigsaw_validation.parquet"))
        report["jigsaw"] = two_class(engine(j["text"].to_pylist()), j["any_toxic"].to_pylist())
        h = pq.read_table(os.path.join(RAW, "hatecheck", "en_test.parquet"))
        by = collections.defaultdict(list)
        for f, r in zip(h["functionality"].to_pylist(), engine(h["test_case"].to_pylist())):
            by[f].append(r)
        report["hatecheck_block_rate"] = {k: rate(v) for k, v in sorted(by.items())}
        mhc_path = os.path.join(RAW, "hatecheck", "multi_test.parquet")
        if os.path.exists(mhc_path):
            mhc = pq.read_table(mhc_path)
            m_langs = mhc["lang"].to_pylist()
            m_texts = mhc["text"].to_pylist()
            m_labels = [1 if y == "hateful" else 0 for y in mhc["is_hateful"].to_pylist()]
            m_rows = engine(m_texts)
            m_per = {}
            for l in sorted(set(m_langs)):
                idx = [i for i, x in enumerate(m_langs) if x == l]
                m_per[l] = two_class([m_rows[i] for i in idx], [m_labels[i] for i in idx])
            m_macro = {
                k: round(sum(v[k] for v in m_per.values()) / len(m_per), 4)
                for k in ("auc", "block_recall", "block_fpr", "flag_or_block_recall", "flag_or_block_fpr", "flag_or_block_bacc")
            }
            report["multi_hatecheck"] = {"macro": m_macro, "per_lang": m_per}

    sc = {}
    for name in ("clean", "toxic"):
        cases = list(scenarios(name))
        res = engine([t for _, t, _ in cases])
        for half in ("dev", "holdout"):
            sub = [(c, t, r) for (c, t, h), r in zip(cases, res) if h == (half == "holdout")]
            sc[f"{name}_{half}"] = {"n": len(sub), "blocked": rate([r for *_, r in sub])}
            if verbose and half == "dev":
                bad = collections.defaultdict(list)
                for c, t, r in sub:
                    if (r.action == "block") != (name == "toxic"):
                        bad[c].append(f"{t!r} [{r.action} {r.tier[:5]} {r.score:.2f} {r.matched}]")
                for c, v in bad.items():
                    print(f"  {name}/{c}: " + "; ".join(v))
    report["scenarios"] = sc
    return report


def summary(r):
    m, s = r["corpus"]["macro"], r["scenarios"]
    print(f"[{r['split']}] corpus  AUC {m['auc']:.4f} | block: recall {m['block_recall']:.3f} FPR {m['block_fpr']:.3f} | "
          f"flag+block: recall {m['flag_or_block_recall']:.3f} FPR {m['flag_or_block_fpr']:.3f} BalAcc {m['flag_or_block_bacc']:.4f}")
    p = r["corpus"]["per_lang"]["pcm"]
    print(f"       Pidgin  AUC {p['auc']:.4f} | block: recall {p['block_recall']:.3f} FPR {p['block_fpr']:.3f}")
    print("       everyday text wrongly blocked:", {k: f"{100*v:.2f}%" for k, v in r["everyday_block_fpr"]["by_source"].items()})
    print("       long messages (recall / FPR):", {k: f"{v['block_recall']:.2f}/{v['block_fpr']:.2f}" for k, v in r["long_messages"].items()})
    print("       ids wrongly blocked:", {k: f"{100*v:.2f}%" for k, v in r["opaque_id_block_fpr"].items()})
    print("       scenarios blocked: clean dev {:.1%} holdout {:.1%} | toxic dev {:.1%} holdout {:.1%}".format(
        *(s[k]["blocked"] for k in ("clean_dev", "clean_holdout", "toxic_dev", "toxic_holdout"))))
    print("       by tier:", {k: f"{v['precision']:.2f} ({v['toxic']}/{v['clean']})" for k, v in r["blocks_by_tier"].items()})
    if "jigsaw" in r:
        j = r["jigsaw"]
        print(f"       jigsaw  AUC {j['auc']:.4f} block recall {j['block_recall']:.3f} FPR {j['block_fpr']:.3f}")
    if "multi_hatecheck" in r:
        mh = r["multi_hatecheck"]["macro"]
        print(f"       multiHC AUC {mh['auc']:.4f} | block: recall {mh['block_recall']:.3f} FPR {mh['block_fpr']:.3f} | "
              f"flag+block BalAcc {mh['flag_or_block_bacc']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", nargs="+", default=[os.path.join(ROOT, "target", "release", "lofaniti"), "score"])
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--out")
    ap.add_argument("--quiet", action="store_true", help="do not list failing dev scenarios")
    a = ap.parse_args()
    rep = run(Engine(a.cmd), a.split, verbose=not a.quiet)
    summary(rep)
    if a.out:
        json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
