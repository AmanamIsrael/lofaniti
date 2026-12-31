#!/usr/bin/env python3
"""
Phase 2a: Clean, deduplicate, remove label conflicts & cross-split leakage
across all 20 languages + Jigsaw + HateCheck for lofaniti.
"""
import collections
import glob
import json
import os
import random
import re
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "datasets", "raw")
CLEAN = os.path.join(ROOT, "datasets", "clean")
os.makedirs(CLEAN, exist_ok=True)

URL_RE = re.compile(r"https?://\S+|www\.\S+|##url\b", re.IGNORECASE)
USER_RE = re.compile(r"@(?:user|username)\b", re.IGNORECASE)
WS_RE = re.compile(r"\s+")


def clean_text(t: str) -> str:
    if not t:
        return ""
    s = URL_RE.sub(" ", t)
    s = USER_RE.sub(" ", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def norm_key(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def dedup_and_resolve(rows: list[tuple[str, int, str]]):
    """Deduplicate by normalized text; drop any exact text with conflicting labels."""
    by_key = collections.defaultdict(list)
    for text, label, meta in rows:
        ct = clean_text(text)
        if len(ct) < 2:
            continue
        by_key[norm_key(ct)].append((ct, int(label), meta))

    kept = []
    n_dups = 0
    n_conflicts = 0
    for k, items in by_key.items():
        labels = {y for _, y, _ in items}
        if len(labels) > 1:
            n_conflicts += len(items)
            continue
        n_dups += len(items) - 1
        kept.append(items[0])
    return kept, n_dups, n_conflicts


def process_textdetox(seed=42):
    """Clean all 15 TextDetox languages, deduplicate BEFORE splitting (80/10/10 stratified)."""
    splits = {"train": [], "val": [], "test": []}
    stats = {}
    for p in sorted(glob.glob(os.path.join(RAW, "textdetox", "*.parquet"))):
        lang = os.path.basename(p).replace(".parquet", "")
        tbl = pq.read_table(p)
        raw_rows = [(t or "", int(y), "textdetox") for t, y in zip(tbl["text"].to_pylist(), tbl["toxic"].to_pylist())]
        cleaned, dups, conflicts = dedup_and_resolve(raw_rows)

        rng = random.Random(f"lofaniti_{seed}_{lang}")
        pos = [r for r in cleaned if r[1] == 1]
        neg = [r for r in cleaned if r[1] == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)

        def split_cls(arr):
            n = len(arr)
            n_te = max(1, int(n * 0.15))
            n_va = max(1, int(n * 0.10))
            return arr[n_te + n_va:], arr[n_te:n_te + n_va], arr[:n_te]

        p_tr, p_va, p_te = split_cls(pos)
        n_tr, n_va, n_te = split_cls(neg)
        for sp_name, items in [("train", p_tr + n_tr), ("val", p_va + n_va), ("test", p_te + n_te)]:
            for text, y, src in items:
                splits[sp_name].append((lang, text, y, src))

        stats[lang] = {
            "raw": len(raw_rows), "clean": len(cleaned),
            "dups_removed": dups, "conflicts_removed": conflicts,
            "train": len(p_tr) + len(n_tr), "val": len(p_va) + len(n_va), "test": len(p_te) + len(n_te),
        }
    return splits, stats


def process_afrihate_pcm():
    """Clean Nigerian Pidgin (pcm), preserving official val/test while purging ALL train leakage."""
    raw_sp = {}
    for sp, fn in [("train", "train"), ("val", "val"), ("test", "test")]:
        tbl = pq.read_table(os.path.join(RAW, "afrihate_pcm", f"{fn}.parquet"))
        rows = []
        for t, lab in zip(tbl["text"].to_pylist(), tbl["label"].to_pylist()):
            y = 0 if lab == "Normal" else 1
            rows.append((t or "", y, f"afrihate_pcm:{lab}"))
        cleaned, dups, conf = dedup_and_resolve(rows)
        raw_sp[sp] = (cleaned, dups, conf, len(rows))

    # Strictly remove any text in test from val & train, and any text in val from train!
    test_keys = {norm_key(r[0]) for r in raw_sp["test"][0]}
    val_clean = [r for r in raw_sp["val"][0] if norm_key(r[0]) not in test_keys]
    val_keys = {norm_key(r[0]) for r in val_clean}
    heldout_keys = test_keys | val_keys
    train_clean = [r for r in raw_sp["train"][0] if norm_key(r[0]) not in heldout_keys]
    leaked_purged = len(raw_sp["train"][0]) - len(train_clean) + (len(raw_sp["val"][0]) - len(val_clean))

    splits = {
        "train": [("pcm", t, y, src) for t, y, src in train_clean],
        "val":   [("pcm", t, y, src) for t, y, src in val_clean],
        "test":  [("pcm", t, y, src) for t, y, src in raw_sp["test"][0]],
    }
    stats = {
        "pcm": {
            "raw": sum(v[3] for v in raw_sp.values()),
            "clean": len(train_clean) + len(val_clean) + len(raw_sp["test"][0]),
            "leaked_purged": leaked_purged,
            "train": len(train_clean), "val": len(val_clean), "test": len(raw_sp["test"][0]),
        }
    }
    return splits, stats


def process_afrihate_extra():
    """Clean yor, ibo, hau, swa with strict zero-leakage deduplication."""
    splits = {"train": [], "val": [], "test": []}
    stats = {}
    for lang in ("yor", "ibo", "hau", "swa"):
        raw_sp = {}
        for sp, fn in [("train", "train"), ("val", "validation"), ("test", "test")]:
            tbl = pq.read_table(os.path.join(RAW, "afrihate_extra", f"{lang}_{fn}.parquet"))
            rows = [(t or "", 0 if int(y) == 0 else 1, f"afrihate_{lang}:{int(y)}")
                    for t, y in zip(tbl["text"].to_pylist(), tbl["label"].to_pylist())]
            cleaned, dups, conf = dedup_and_resolve(rows)
            raw_sp[sp] = (cleaned, dups, conf, len(rows))

        test_keys = {norm_key(r[0]) for r in raw_sp["test"][0]}
        val_clean = [r for r in raw_sp["val"][0] if norm_key(r[0]) not in test_keys]
        heldout = test_keys | {norm_key(r[0]) for r in val_clean}
        train_clean = [r for r in raw_sp["train"][0] if norm_key(r[0]) not in heldout]

        for sp_name, items in [("train", train_clean), ("val", val_clean), ("test", raw_sp["test"][0])]:
            for t, y, src in items:
                splits[sp_name].append((lang, t, y, src))
        stats[lang] = {
            "raw": sum(v[3] for v in raw_sp.values()),
            "clean": len(train_clean) + len(val_clean) + len(raw_sp["test"][0]),
            "train": len(train_clean), "val": len(val_clean), "test": len(raw_sp["test"][0]),
        }
    return splits, stats


def process_jigsaw(heldout_en_keys: set[str]):
    """Clean Jigsaw fine-grained dataset, purging any overlap with TextDetox EN heldout."""
    out = {}
    for sp in ("train", "validation"):
        tbl = pq.read_table(os.path.join(RAW, "jigsaw", f"{sp}.parquet"))
        cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
        texts = tbl["comment_text"].to_pylist()
        arrs = {c: tbl[c].to_pylist() for c in cols}
        seen = set()
        rows = {k: [] for k in ["text", "any_toxic"] + cols}
        for i, raw_t in enumerate(texts):
            ct = clean_text(raw_t or "")
            if len(ct) < 2:
                continue
            nk = norm_key(ct)
            if nk in seen or nk in heldout_en_keys:
                continue
            seen.add(nk)
            any_t = int(any(arrs[c][i] for c in cols))
            rows["text"].append(ct)
            rows["any_toxic"].append(any_t)
            for c in cols:
                rows[c].append(int(arrs[c][i]))
        out[sp] = rows
        pq.write_table(pa.table(rows), os.path.join(CLEAN, f"jigsaw_{sp}.parquet"))
        print(f"  jigsaw_{sp}: {len(rows['text']):,} clean rows (obscene={sum(rows['obscene']):,}, ctx_only={sum(1 for t,o in zip(rows['any_toxic'], rows['obscene']) if t==1 and o==0):,})")


def main():
    print("Cleaning & deduplicating all 20 languages...")
    td_sp, td_stats = process_textdetox()
    pcm_sp, pcm_stats = process_afrihate_pcm()
    ex_sp, ex_stats = process_afrihate_extra()

    all_sp = {"train": [], "val": [], "test": []}
    for src in (td_sp, pcm_sp, ex_sp):
        for sp in ("train", "val", "test"):
            all_sp[sp].extend(src[sp])

    # Global cross-split leakage check across ALL 20 languages combined!
    test_global = {norm_key(r[1]) for r in all_sp["test"]}
    val_global = {norm_key(r[1]) for r in all_sp["val"]} - test_global
    heldout_global = test_global | val_global
    before_tr = len(all_sp["train"])
    all_sp["val"] = [r for r in all_sp["val"] if norm_key(r[1]) not in test_global]
    all_sp["train"] = [r for r in all_sp["train"] if norm_key(r[1]) not in heldout_global]
    print(f"Global cross-language leakage purged from train: {before_tr - len(all_sp['train'])}")

    for sp in ("train", "val", "test"):
        rows = all_sp[sp]
        tbl = pa.table({
            "lang": [r[0] for r in rows],
            "text": [r[1] for r in rows],
            "toxic": [r[2] for r in rows],
            "source": [r[3] for r in rows],
        })
        pq.write_table(tbl, os.path.join(CLEAN, f"corpus_{sp}.parquet"))
        print(f"  Wrote corpus_{sp}.parquet: {len(rows):,} rows across {len({r[0] for r in rows})} languages")

    # Clean Jigsaw (removing any overlap with EN val/test!)
    heldout_en = {norm_key(r[1]) for r in all_sp["test"] + all_sp["val"] if r[0] == "en"}
    process_jigsaw(heldout_en)

    # Save hygiene report
    report = {**td_stats, **pcm_stats, **ex_stats}
    with open(os.path.join(CLEAN, "hygiene_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nPer-language clean counts (train / val / test):")
    for lang in sorted(report):
        s = report[lang]
        print(f"  {lang:4s}: train={s['train']:5d}  val={s['val']:4d}  test={s['test']:4d}  (raw={s['raw']:5d})")


if __name__ == "__main__":
    main()
