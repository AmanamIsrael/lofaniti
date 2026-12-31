#!/usr/bin/env python3
"""
Fast, zero-dependency (stdlib-only) Tier 0 weight exporter & collision auditor.

Synchronizes curated EN/PCM explicit slang and allowlist updates into dictionaries/*.json,
cleans unreachable punctuated entries, rebuilds collision-free 32-bit XOR filter binaries
(weights/xor16_severe.bin, weights/xor16_collapsed.bin, weights/xor16_allow.bin),
regenerates phrases_severe.txt / phonetic_words.txt / phonetic_phrases.txt,
and verifies ZERO hash collisions against the system English dictionary.
"""
import ast
import json
import math
import os
import re
import struct
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DICT_DIR = os.path.join(ROOT, "dictionaries")
WEIGHTS_DIR = os.path.join(ROOT, "weights")

MASK64 = 0xFFFFFFFFFFFFFFFF
K1 = 0x9E3779B97F4A7C15
K2 = 0xBF58476D1CE4E5B9

HOMOGLYPHS = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0458": "j", "\u04bb": "h",
    "\u0455": "s", "\u043a": "k", "\u043c": "m", "\u0442": "t",
    "\u03b1": "a", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p", "\u03b9": "i",
    "@": "a", "4": "a", "3": "e", "1": "i", "!": "i", "|": "i",
    "0": "o", "$": "s", "5": "s", "7": "t", "+": "t",
})
ZERO_WIDTH = {0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0x00AD, 0x034F}
REPEAT2_RE = re.compile(r"(.)\1{2,}")
REPEAT1_RE = re.compile(r"(.)\1+")

EXTRA_TIER0_WORDS = [
    "bitch", "bitches", "bitching", "prick", "wanker", "twat",
    "werey", "oloshi", "olosho", "ashawo",
    "fyck", "fck", "fuk", "sht", "phuck", "phucker", "phucking",
    "dikhed", "dikhead", "koksuka", "koksucker", "azzhole", "ashole",
    "biatch", "beeyatch", "bulshit", "boolshit", "ashawu", "oloshu",
]

EXTRA_TIER0_ALLOW = {"kike", "laude", "magna", "lmao", "lmfao", "lol", "rofl", "bruh"}


def fx_hash_fast(data: bytes, seed: int = 0) -> int:
    h = (0x517CC1B727220A95 ^ seed) & MASK64
    for b in data:
        h = ((h ^ b) * K1) & MASK64
    h ^= h >> 33
    h = (h * K2) & MASK64
    h ^= h >> 29
    return h


def normalize_v1(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    out = []
    has_latin = False
    for ch in s:
        cp = ord(ch)
        if cp in ZERO_WIDTH or unicodedata.category(ch) == "Mn":
            continue
        lc = ch.lower()
        if "a" <= lc <= "z":
            has_latin = True
        out.append(lc)
    s = "".join(out)
    if has_latin:
        s = s.translate(HOMOGLYPHS)
    return REPEAT2_RE.sub(r"\1\1", s)


def load_literal_from_script(script_path: str, var_name: str):
    """Extract a top-level constant from build_dictionaries.py without importing pyarrow."""
    tree = ast.parse(open(script_path, encoding="utf-8").read(), filename=script_path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{var_name} not found in {script_path}")


def build_xor32(keys: list[bytes]) -> tuple[int, int, list[int]]:
    keys = sorted(set(k for k in keys if k))
    n = len(keys)
    seg_len = max(8, int(math.ceil(1.25 * n / 3.0)) + 24)
    size = seg_len * 3

    for seed in range(2000):
        h0 = [0] * n
        h1 = [0] * n
        h2 = [0] * n
        fp = [0] * n
        counts = [0] * size
        xors = [0] * size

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
            table = [0] * size
            for ki, pos in reversed(stack):
                val = fp[ki]
                for slot in (h0[ki], h1[ki], h2[ki]):
                    if slot != pos:
                        val ^= table[slot]
                table[pos] = val
            for i in range(n):
                assert (table[h0[i]] ^ table[h1[i]] ^ table[h2[i]]) == fp[i]
            return seed, seg_len, table
    raise RuntimeError(f"XOR32 failed for {n} keys")


def xor32_contains(seed: int, seg_len: int, table: list[int], tok: bytes) -> bool:
    if seg_len == 0 or not tok:
        return False
    hv = fx_hash_fast(tok, seed)
    s0 = (hv & 0xFFFFFFFF) % seg_len
    s1 = seg_len + (((hv >> 21) & 0xFFFFFFFF) % seg_len)
    s2 = 2 * seg_len + (((hv >> 42) & 0xFFFFFFFF) % seg_len)
    fp = ((hv ^ (hv >> 32)) & 0xFFFFFFFF) or 1
    return (table[s0] ^ table[s1] ^ table[s2]) == fp


def save_xor32(path: str, keys: list[bytes]) -> tuple[int, int, list[int]]:
    seed, seg_len, table = build_xor32(keys)
    with open(path, "wb") as f:
        f.write(struct.pack("<II", seed, seg_len))
        f.write(struct.pack(f"<{len(table)}I", *table))
    print(f"  Exported XOR32 ({len(set(keys)):,} keys) -> {os.path.basename(path)} ({os.path.getsize(path):,} B)")
    return seed, seg_len, table


def sync_dictionaries():
    """Sync curated lists from scripts/build_dictionaries.py into dictionaries/*.json cleanly."""
    bd_path = os.path.join(ROOT, "scripts", "build_dictionaries.py")
    curated_en = set(load_literal_from_script(bd_path, "EN_CURATED_EXPLICIT_SLANG"))
    pcm_curated = load_literal_from_script(bd_path, "PCM_CURATED")
    scunthorpe_base = set(load_literal_from_script(bd_path, "SCUNTHORPE_BASE"))

    en_path = os.path.join(DICT_DIR, "en.json")
    en = json.load(open(en_path, encoding="utf-8"))
    en_sev = set(en["severe"]) | curated_en
    # Convert hyphenated single-token severe entries to space-separated phrases & drop unreachable punct patterns
    cleaned_sev = set()
    for w in en_sev:
        if " " not in w and "-" in w:
            parts = [p for p in w.split("-") if p]
            if len(parts) >= 2 and all(p.isalnum() for p in parts):
                cleaned_sev.add(" ".join(parts))
            continue
        if " " not in w and any(not ch.isalnum() for ch in w):
            continue
        cleaned_sev.add(w)
    en_sev = cleaned_sev
    en_mod = set(en["moderate"]) - en_sev
    en_ctx = set(en["context_gated"]) - en_sev - en_mod
    en["severe"] = sorted(en_sev)
    en["moderate"] = sorted(en_mod)
    en["context_gated"] = sorted(en_ctx)
    with open(en_path, "w", encoding="utf-8") as f:
        json.dump(en, f, indent=2, ensure_ascii=False)
        f.write("\n")

    pcm_path = os.path.join(DICT_DIR, "pcm.json")
    pcm = json.load(open(pcm_path, encoding="utf-8"))
    pcm_sev = set(pcm["severe"]) | set(pcm_curated["severe"])
    pcm_ctx = set(pcm["context_gated"]) - pcm_sev
    pcm_mod = set(pcm["moderate"]) - pcm_sev - pcm_ctx
    pcm["severe"] = sorted(pcm_sev)
    pcm["moderate"] = sorted(pcm_mod)
    pcm["context_gated"] = sorted(pcm_ctx)
    with open(pcm_path, "w", encoding="utf-8") as f:
        json.dump(pcm, f, indent=2, ensure_ascii=False)
        f.write("\n")

    allow_path = os.path.join(DICT_DIR, "allowlist.json")
    allow = json.load(open(allow_path, encoding="utf-8"))
    allow["scunthorpe_en"] = sorted(set(allow["scunthorpe_en"]) | scunthorpe_base)
    with open(allow_path, "w", encoding="utf-8") as f:
        json.dump(allow, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Synced dictionaries: en.severe={len(en_sev)}, pcm.severe={len(pcm_sev)}, allow.scunthorpe_en={len(allow['scunthorpe_en'])}")
    return en, pcm, allow


def main():
    en, pcm, allow_doc = sync_dictionaries()
    ml = json.load(open(os.path.join(DICT_DIR, "multilingual.json"), encoding="utf-8"))

    allow = set(allow_doc["scunthorpe_en"]) | set(allow_doc["benign_pcm"]) | EXTRA_TIER0_ALLOW
    words = set()
    collapsed = set()
    phrases = set()

    for term in en["severe"] + pcm["severe"]:
        nt = normalize_v1(term)
        if " " in nt:
            phrases.add(nt)
        else:
            words.add(nt)
            c = REPEAT1_RE.sub(r"\1", nt)
            if len(c) >= 4:
                collapsed.add(c)

    for extra in EXTRA_TIER0_WORDS:
        words.add(extra)
        c = REPEAT1_RE.sub(r"\1", extra)
        if len(c) >= 4:
            collapsed.add(c)

    # Safe 3-char collapsed form for `jizz` -> catches `jiizz`, `jiiizzz` with zero dict collisions
    collapsed.add("jiz")

    for _lang, terms in ml["global_safe_by_lang"].items():
        for term in terms:
            nt = normalize_v1(term)
            if " " in nt:
                phrases.add(nt)
            else:
                words.add(nt)

    words.discard("kike")
    collapsed.discard("kike")
    words -= allow
    # Keep "bobs" in collapsed so repeat-stretched "boobss"/"boobsss" are caught;
    # exact "bobs" is already exempted by allow_words before collapsed_words runs.
    collapsed -= (allow - {"bobs"})

    sev_xor = save_xor32(os.path.join(WEIGHTS_DIR, "xor16_severe.bin"), [w.encode("utf-8") for w in words])
    col_xor = save_xor32(os.path.join(WEIGHTS_DIR, "xor16_collapsed.bin"), [w.encode("utf-8") for w in collapsed])
    allow_xor = save_xor32(os.path.join(WEIGHTS_DIR, "xor16_allow.bin"), [w.encode("utf-8") for w in allow])

    with open(os.path.join(WEIGHTS_DIR, "phrases_severe.txt"), "w", encoding="utf-8") as f:
        for ph in sorted(phrases):
            f.write(ph + "\n")
    print(f"  Exported {len(phrases):,} severe phrases -> phrases_severe.txt")

    # Add audited bljb (bloejob) & bdhl (boodyhole) to phonetic_words.txt
    pw_path = os.path.join(WEIGHTS_DIR, "phonetic_words.txt")
    pwords = {l.strip() for l in open(pw_path, encoding="utf-8") if l.strip()}
    pwords.update({"bljb", "bdhl"})
    with open(pw_path, "w", encoding="utf-8") as f:
        for s in sorted(pwords):
            f.write(s + "\n")
    print(f"  Exported {len(pwords):,} phonetic word signatures -> phonetic_words.txt")

    # Add audited Pidgin phonetic phrase `sk m brs` (`suck/sok my/ma bress`) to phonetic_phrases.txt
    pp_path = os.path.join(WEIGHTS_DIR, "phonetic_phrases.txt")
    pphrases = {l.strip() for l in open(pp_path, encoding="utf-8") if l.strip()}
    pphrases.add("sk m brs")
    with open(pp_path, "w", encoding="utf-8") as f:
        for s in sorted(pphrases):
            f.write(s + "\n")
    print(f"  Exported {len(pphrases):,} phonetic phrase signatures -> phonetic_phrases.txt")

    # Audit ZERO XOR hash collisions across the entire system English dictionary!
    dict_path = "/usr/share/dict/words" if os.path.exists("/usr/share/dict/words") else "/usr/share/dict/american-english"
    if os.path.exists(dict_path):
        sys_words = sorted(set(w.strip().lower() for w in open(dict_path, encoding="utf-8", errors="ignore") if w.strip().isalpha()))
        sev_cols = []
        col_cols = []
        for w in sys_words:
            wb = w.encode("utf-8")
            if xor32_contains(*allow_xor, wb):
                continue
            if xor32_contains(*sev_xor, wb) and w not in words:
                sev_cols.append(w)
            c = REPEAT1_RE.sub(r"\1", w)
            if len(c) >= 3 and xor32_contains(*col_xor, c.encode("utf-8")) and c not in collapsed:
                col_cols.append((w, c))
        print(f"  Collision audit ({len(sys_words):,} dict words): severe_collisions={len(sev_cols)}, collapsed_collisions={len(col_cols)}")
        assert not sev_cols and not col_cols, f"Unexpected XOR32 collisions: {sev_cols} {col_cols}"


if __name__ == "__main__":
    main()
