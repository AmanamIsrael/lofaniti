#!/usr/bin/env python3
"""Merge dictionaries/*.json into the term table that the engine loads.

    python3 scripts/build_terms.py      # standard library only

Tier 0 uses `severe` (en, pcm), `global_safe_by_lang` (other languages), the allowlists, and
dictionaries/tier0.json. Terms under `moderate` and `context_gated` are not used: they need
context, and the model judges them. Run bench/bench.py after you add a term.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "crates", "lofaniti", "weights", "terms.tsv")


def load(name):
    return json.load(open(os.path.join(ROOT, "dictionaries", name + ".json"), encoding="utf-8"))


def table():
    en, pcm, other, allow, tier0 = map(load, ("en", "pcm", "multilingual", "allowlist", "tier0"))
    listed = set(en["severe"]) | set(pcm["severe"]) | set(tier0["split"]) | set(tier0["joined"]) | set(tier0["misspelled"])
    listed |= {t for terms in other["global_safe_by_lang"].values() for t in terms}
    allowed = set(allow["scunthorpe_en"]) | set(allow["benign_pcm"])
    def is_swear(term):
        """Explicit swears, and longer spellings of them (`shitbag`, `fuc king`)."""
        whole = term.replace(" ", "") if term in tier0["split"] else term
        built_on = any(p in whole for p in ["shit"] + tier0["swear_parts"]) and not any(p in whole for p in tier0["severe_parts"])
        return term in swear or whole in swear or (built_on and " " not in whole and term not in tier0["joined"])

    swear = set(tier0["swear"])
    rows = [("allow", t) for t in allowed]
    rows += [("swear" if is_swear(t) else "severe", t) for t in (listed | swear) - allowed]
    rows += [("swear-part", t) for t in tier0["swear_parts"]] + [("severe-part", t) for t in tier0["severe_parts"]]
    rows += [("masked", t) for t in tier0["masked"]] + [("sound", t) for t in tier0["sound"]]
    return sorted(rows)


if __name__ == "__main__":
    rows = table()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("# Made by scripts/build_terms.py from dictionaries/*.json. Do not edit.\n")
        f.writelines(f"{kind}\t{term}\n" for kind, term in rows)
    print(f"{len(rows):,} terms -> {os.path.relpath(OUT, ROOT)}")
