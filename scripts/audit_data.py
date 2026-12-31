#!/usr/bin/env python3
"""Deep data research & audit across all 20+ languages, Pidgin, HateCheck, Jigsaw & dictionaries."""
import collections
import glob
import json
import math
import os
import re
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "datasets", "raw")
TOKEN_RE = re.compile(r"[a-zA-Z']{2,}")


def audit_afrihate_pcm():
    print("\n================ 1. AFRIHATE NIGERIAN PIDGIN (pcm) ================")
    splits = {}
    for sp in ("train", "val", "test"):
        tbl = pq.read_table(os.path.join(RAW, "afrihate_pcm", f"{sp}.parquet"))
        texts = tbl["text"].to_pylist()
        labels = tbl["label"].to_pylist()
        cnt = collections.Counter(labels)
        norm_set = {t.strip().lower() for t in texts if t}
        dups = len(texts) - len(norm_set)
        print(f"  {sp:5s}: n={len(texts):5d} | labels={dict(cnt)} | internal_dups={dups}")
        splits[sp] = (texts, labels, norm_set)

    # Check train/test leakage!
    leak_tr_te = len(splits["train"][2] & splits["test"][2])
    leak_tr_va = len(splits["train"][2] & splits["val"][2])
    print(f"  Cross-split exact overlap: train∩test={leak_tr_te}, train∩val={leak_tr_va}")

    # Extract top log-odds words strictly from TRAIN split to study Pidgin profanity & benign slang!
    pos_c = collections.Counter()
    neg_c = collections.Counter()
    for t, lab in zip(splits["train"][0], splits["train"][1]):
        if not t:
            continue
        toks = set(TOKEN_RE.findall(t.lower()))
        toks.discard("user")
        if lab == "Normal":
            neg_c.update(toks)
        else:
            pos_c.update(toks)

    n_pos = sum(1 for l in splits["train"][1] if l != "Normal")
    n_neg = sum(1 for l in splits["train"][1] if l == "Normal")
    scored = []
    for w in set(pos_c) | set(neg_c):
        p = pos_c[w]
        q = neg_c[w]
        if p + q < 8:
            continue
        # Smoothed log-odds ratio
        lor = math.log(((p + 1) / (n_pos + 2)) / ((q + 1) / (n_neg + 2)))
        scored.append((lor, p, q, w))
    scored.sort(reverse=True)
    print("  Top 45 Abuse/Hate-associated Pidgin/EN tokens (train-only):")
    print("   ", ", ".join(f"{w}({p}/{q})" for _, p, q, w in scored[:45]))
    print("  Top 30 Benign/Normal-associated Pidgin tokens (train-only):")
    print("   ", ", ".join(f"{w}({p}/{q})" for _, p, q, w in scored[-30:]))


def audit_afrihate_extra():
    print("\n================ 2. AFRIHATE EXTRA (yor, ibo, hau, swa) ================")
    for lang in ("yor", "ibo", "hau", "swa"):
        parts = []
        for sp in ("train", "validation", "test"):
            p = os.path.join(RAW, "afrihate_extra", f"{lang}_{sp}.parquet")
            tbl = pq.read_table(p)
            cnt = collections.Counter(tbl["label"].to_pylist())
            parts.append(f"{sp}={len(tbl)}({dict(cnt)})")
        print(f"  {lang}: " + " | ".join(parts))


def audit_textdetox():
    print("\n================ 3. TEXTDETOX (15 LANGUAGES) ================")
    total = 0
    for p in sorted(glob.glob(os.path.join(RAW, "textdetox", "*.parquet"))):
        lang = os.path.basename(p).replace(".parquet", "")
        tbl = pq.read_table(p)
        texts = [t or "" for t in tbl["text"].to_pylist()]
        labels = tbl["toxic"].to_pylist()
        by_norm = collections.defaultdict(set)
        for t, y in zip(texts, labels):
            by_norm[t.strip().lower()].add(y)
        dups = len(texts) - len(by_norm)
        conflicts = sum(1 for ys in by_norm.values() if len(ys) > 1)
        total += len(texts)
        print(f"  {lang:4s}: n={len(texts):5d} | pos={sum(labels):4d} | dups={dups:4d} | label_conflicts={conflicts:3d}")
    print(f"  TOTAL textdetox raw: {total:,}")


def audit_jigsaw():
    print("\n================ 4. JIGSAW TOXICITY (FINE-GRAINED LABELS) ================")
    for sp in ("train", "validation"):
        tbl = pq.read_table(os.path.join(RAW, "jigsaw", f"{sp}.parquet"))
        n = len(tbl)
        cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
        arrs = {c: tbl[c].to_pylist() for c in cols}
        any_tox = sum(1 for i in range(n) if any(arrs[c][i] for c in cols))
        obscene = sum(arrs["obscene"])
        ctx_only = sum(1 for i in range(n) if arrs["toxic"][i] == 1 and arrs["obscene"][i] == 0)
        print(f"  {sp:10s}: n={n:6d} | any_tox={any_tox:5d} | obscene={obscene:5d} | toxic_but_NOT_obscene={ctx_only:5d}")


def audit_hatecheck():
    print("\n================ 5. HATECHECK & MULTI-HATECHECK ================")
    hc = pq.read_table(os.path.join(RAW, "hatecheck", "en_test.parquet"))
    funcs = collections.Counter(hc["functionality"].to_pylist())
    print(f"  HateCheck EN: n={len(hc)}, {len(funcs)} functionalities")
    for k, v in sorted(funcs.items()):
        if any(s in k for s in ("profan", "slur", "spell", "counter", "derog_impl")):
            print(f"    {k:32s}: {v}")
    mhc = pq.read_table(os.path.join(RAW, "hatecheck", "multi_test.parquet"))
    print(f"  Multi-HateCheck: n={len(mhc)}, langs={dict(collections.Counter(mhc['lang'].to_pylist()))}")


def audit_dictionaries():
    print("\n================ 6. DICTIONARIES AUDIT ================")
    dsj = json.load(open(os.path.join(RAW, "dictionaries", "dsojevic_en.json"), encoding="utf-8"))
    sevs = collections.Counter(x.get("severity") for x in dsj)
    with_exc = sum(1 for x in dsj if x.get("exceptions"))
    print(f"  dsojevic_en.json: {len(dsj)} rules | severities={dict(sevs)} | with_exceptions={with_exc}")
    print(f"    sample rule: {dsj[0]}")
    srg = pq.read_table(os.path.join(RAW, "dictionaries", "surgeai_en.parquet"))
    print(f"  surgeai_en.parquet: {len(srg)} entries")
    ld_files = sorted(glob.glob(os.path.join(RAW, "dictionaries", "ldnoobw", "*.txt")))
    ld_total = sum(sum(1 for l in open(f, encoding="utf-8") if l.strip()) for f in ld_files)
    print(f"  LDNOOBW: {len(ld_files)} languages, {ld_total} raw terms")


if __name__ == "__main__":
    audit_afrihate_pcm()
    audit_afrihate_extra()
    audit_textdetox()
    audit_jigsaw()
    audit_hatecheck()
    audit_dictionaries()
