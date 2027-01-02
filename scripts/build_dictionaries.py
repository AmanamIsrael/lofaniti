#!/usr/bin/env python3
"""
Phase 2b: Build comprehensive, cross-language-audited dictionaries for lofaniti.
Produces draft JSON dictionaries in datasets/clean/dictionaries_draft/:
  - en.json (merged SurgeAI + dsojevic + LDNOOBW/en, severity-tiered, exception-guarded)
  - pcm.json (comprehensive Nigerian Pidgin profanity, curses, code-switched Yor/Ibo/Hau + benign allowlist)
  - multilingual.json (25 LDNOOBW langs + Yor/Ibo/Hau/Swa, cross-audited against clean 20-lang corpus!)
  - scunthorpe_allowlist.json (English Scunthorpe + benign Pidgin + cross-lingual safe words)
"""
import collections
import glob
import json
import os
import re
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "datasets", "raw")
CLEAN = os.path.join(ROOT, "datasets", "clean")
# The files in dictionaries/ are reviewed by hand. This script writes drafts to compare with them.
DICT_DIR = os.path.join(CLEAN, "dictionaries_draft")
os.makedirs(DICT_DIR, exist_ok=True)

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

# ---------------------------------------------------------------------------
# Curated Nigerian Pidgin (pcm) + Naija Code-Switched Profanity & Abuse
# Tier 3 = severe profanity / slurs / curses (hard-block)
# Tier 2 = moderate profanity / insults / vulgarity (flag or block per policy)
# Tier 1 = mild / banter / context-gated (NEVER hard-block alone!)
# ---------------------------------------------------------------------------
PCM_CURATED = {
    "severe": [
        # Explicit Nigerian Pidgin / code-switched sexual profanity, slurs & severe curses
        "ashawo", "ashawos", "olosho", "oloshos", "oloshi", "oloshis",
        "blockus", "blokos", "okponu", "okpono",
        "anumanu", "efulefu", "atenuje", "dan iska", "daniska",
        "thunder fire you", "thunder fire your", "thunder fire ur",
        "thunder fire your papa", "thunder fire your mama", "thunder fire ur papa",
        "thunder fire ur mama", "god punish you", "god punish your", "god punish ur",
        "ogun kill you", "amadioha strike you", "sango kill you",
        # Context-predicated Pidgin family & pronoun insults (bare "your mama"/"your papa"/"you dey" are NOT severe!)
        "your mama dey mad", "your papa dey mad", "ur mama dey mad", "ur papa dey mad",
        "your mama dey craze", "your papa dey craze", "ur mama dey craze", "ur papa dey craze",
        "your mama na fool", "your papa na fool", "your mama na ashawo", "your mama na oloshi",
        "your papa na bastard", "your papa na thief", "fuck your mama", "fuck your papa",
        "you dey mad", "you dey craze", "u dey mad", "u dey craze",
        "fuck you", "fuck off", "motherfucker", "motherfucking", "son of a bitch",
        "go and die", "go die", "kill yourself", "kys",
        "bastard", "bastards", "useless idiot", "stupid idiot", "foolish idiot",
        "big fool", "stupid fool", "senseless fool", "useless fool",
        "werey person", "werey pikin", "olori buruku", "oloriburuku",
        "ori e buru", "ode buruku", "akpa", "ewu hausa", "ewu igbo",
        "suck my dick", "suck my prick", "chop my prick", "lick my toto",
        "chop your toto", "chop ur toto", "chop my toto",
        "eat my toto", "eat your toto", "eat ur toto", "lick your toto", "lick ur toto",
        "suck my bress", "suck your bress", "suck ur bress",
        "press your bress", "squeeze your bress",
        "show me your bress", "show me ur bress",
        "show me your nyash", "show me ur nyash", "sho me your nyash", "sho me ur nyash",
        "show me your toto", "show me ur toto",
        "show me your yansh", "show me ur yansh",
        "bitch ass", "stupid bitch", "useless bitch", "dumbass", "asshole",
    ],
    "moderate": [
        # Common Pidgin/Naija insults & vulgar terms (flag/moderate depending on chat strictness)
        "werey", "were", "mumu", "mumus", "ode", "odes", "olodo", "olodos",
        "mugu", "mugus", "magaa", "maga", "yeye", "ewu", "barawo", "barawos",
        "agbero", "agberos", "oshisco", "oshisko", "kpai", "craze", "kolo",
        "bress", "prick", "idiots", "idiot", "moron", "morons", "imbecile",
        "stupid", "foolish", "nonsense", "rubbish", "shameless", "useless",
        "big head", "coconut head", "empty head", "dead brain", "goat",
        "thief", "ole", "rogue", "scammer", "yahoo boy", "419",
        "waka", "gerrout", "comot body", "shut up", "shatap",
    ],
    "context_gated": [
        # Words/phrases that are frequently literal, benign, or friendly banter in Pidgin chat!
        "your mama", "ur mama", "ya mama", "your papa", "ur papa", "ya papa",
        "your fada", "ur fada", "your moda", "ur moda", "mad man", "mad person",
        "mumu", "ode", "yeye", "werey", "were", "nyash", "yansh", "toto", "craze", "kolo",
        "waka", "ole", "goat", "maga", "mugu", "olodo", "bress", "prick",
        "agbero", "kpai", "shege", "rubbish", "nonsense", "stupid", "foolish",
        "useless", "thief", "419", "shut up", "gerrout", "mad", "crazy",
    ],
    "benign_slang_allowlist": [
        # Everyday Nigerian Pidgin expressions that MUST NEVER trigger false positives!
        "abeg", "abegi", "wahala", "wetin", "dey", "na wa", "nawa", "omo",
        "japa", "sapa", "chop", "pikin", "gbam", "egbon", "edakun", "palava",
        "gist", "biko", "kpele", "pele", "fashi", "sharpaly", "sharply",
        "ginger", "gbedu", "zobo", "suya", "garri", "eba", "amala", "jollof",
        "danfo", "okada", "keke", "oga", "madam", "bros", "broda", "sista",
        "paddy", "shakara", "amebo", "yab", "yarn", "gbege", "gbese",
        "katakata", "jand", "oyinbo", "ajebutter", "ajepako", "hustle",
        "cruise", "banger", "oshey", "ose", "correct", "doings", "soft",
        "choke", "cast", "shaking", "dulling", "how far", "we move", "no wahala",
        "no shaking", "no dulling", "e choke", "e don cast", "e be things",
        "god when", "soft work", "baddest", "better", "beta", "sabi", "no sabi",
        "comot", "enter", "carry", "kpangolo", "chook", "kpuff", "kolo",
        "ogbeni", "alaye", "chairman", "boss", "chief", "igwe", "baba",
        "mama", "papa", "aunty", "uncle", "naira", "kobo", "lekki", "ikeja",
        "lagos", "abuja", "kano", "ibadan", "enugu", "portharcourt", "warri",
        "naija", "nigeria", "nigerian", "fulani", "igbo", "igbos", "yoruba",
        "hausa", "northerners", "southerners", "northern", "southern", "muslim",
        "muslims", "christian", "christians", "islam", "islamic", "african", "africans",
    ],
}

# Classic English Scunthorpe + polysemous benign words
SCUNTHORPE_BASE = {
    "scunthorpe", "assistant", "assistants", "assistance", "assassin", "assassins",
    "assassination", "classic", "classics", "classical", "class", "classes", "classify",
    "cocktail", "cocktails", "cockpit", "cockatoo", "peacock", "hancock", "hitchcock",
    "shiitake", "shitake", "mishit", "dickens", "dickinson", "benedict", "predict",
    "verdict", "addict", "contradict", "document", "documents", "documentary",
    "analyze", "analysis", "analyst", "analytical", "canal", "banal", "final", "penal",
    "arsenal", "parse", "parser", "hoarse", "rehearse", "rehearsal", "coarse",
    "therapist", "therapists", "manslaughter", "slaughter", "slaughterhouse",
    "snigger", "sniggering", "niggardly", "buttress", "butter", "butterfly", "button",
    "sextant", "essex", "sussex", "middlesex", "wessex", "sexton", "sextet",
    "penistone", "clitheroe", "lightwater", "title", "titles", "subtitle", "titter",
    "twitter", "twitch", "pass", "passed", "passing", "passport", "compass", "bypass",
    "grass", "bass", "mass", "massive", "glass", "glasses", "brass", "crass",
    "circumstance", "circumstances", "circumspect", "circumference", "cucumber",
    "accumulate", "incumbent", "succumb", "cumbersome", "document", "hello", "shell",
    "shellfish", "nutshell", "eggshell", "scrap", "scrape", "scraper", "strap",
    "grape", "grapes", "drape", "trapeze", "wrapper", "raptor", "spicy", "spicier",
    "despicable", "conspicuous", "auspicious", "suspicious", "perspicacious",
    "thorny", "corny", "prickly", "brick", "trick", "click", "flick", "slick", "stick",
    "shutter", "shuttle", "shift", "shirt", "short", "shot", "shut", "sheet", "shelf",
    "pitch", "witch", "ditch", "stitch", "switch", "twitch", "hitch", "kitchen",
    "breast", "breasts", "breaststroke", "debug", "debugger", "humbug", "manuscript",
    "manuscripts", "tetanus", "pandanus", "biconcave", "biconvex", "computer",
    "compute", "dispute", "repute", "amputate", "imputation", "reputation",
    "bite", "bites", "biting", "con", "cons", "pros", "icon", "bacon", "falcon",
    "am", "is", "are", "put", "dick", "negro", "fahrt", "kok",
    # Collapsed-form, phonetic, and Token-Max benign word guards (audited against 235k EN dict)
    "bobs", "bobbie", "bobbies", "connie", "rapping", "rappist",
    "chuckle", "chuckles", "chuckled", "chuckling",
    "camshot", "camshots", "comsheet", "comsheets",
    "kafka", "cuphead", "cocker", "blackhead", "blackheads", "blockhead", "dicker",
    "homunculus", "chigger", "jiggers", "dastard", "dastardize",
    "cockboat", "cockshot", "cocksurety", "cocksuredom", "duckboat",
    "goatsucker", "mudsucker", "kakapo", "knobble", "nuncio",
    "asahel", "dambose", "diambic", "diiambus", "dionysiac", "oilyish",
}

# Curated explicit anatomical & sexual slang words/phrases (kept in sync with dictionaries/en.json!)
EN_CURATED_EXPLICIT_SLANG = [
    "ball sack", "ballbag", "ballsack", "ballsacks",
    "bellend", "bellends",
    "blo job", "bloe job", "blow job", "blow jobs", "blowjob", "blowjobs",
    "boob job", "boobees", "boobie", "boobies", "boobjob", "boobjobs", "boobs", "bewbs",
    "boody hole", "boodyhole", "booti hole", "bootihole",
    "booty hole", "booty holes", "bootyhole", "bootyholes",
    "bukkake", "bukkakes", "bunghole", "bungholes",
    "butt hole", "butt holes", "butt plug", "butt plugs", "butthole", "buttholes", "buttplug", "buttplugs",
    "camel toe", "cameltoe", "chode", "chodes",
    "clit", "clits", "clitt", "clitty", "klit", "klits",
    "cockhead", "cooch", "coochie", "coochies",
    "cum shot", "cum shots", "cummed", "cumming", "cums", "cumshot", "cumshots",
    "deep throat", "deepthroat", "dickwad",
    "dildo", "dildoe", "dildoes", "dildos",
    "doggy style", "doggystyle",
    "eat dat booty", "eat her booty", "eat his booty", "eat ma booty",
    "eat my boodi", "eat my boody", "eat my booty", "eat ur booty", "eat your booty",
    "lick my booty", "lick ur booty", "lick your booty", "suck my booty",
    "fap", "fapped", "fapping", "faps", "felch", "felching",
    "finga her", "finga him", "finga u", "finga you", "finger u",
    "fleshlight", "fleshlights",
    "foot job", "foot jobs", "footjob", "footjobs",
    "gang bang", "gangbang", "gangbangs",
    "glory hole", "glory holes", "gloryhole", "gloryholes",
    "hand job", "hand jobs", "handjob", "handjobs",
    "hoebag", "hoebags",
    "jack off", "jackoff", "jackoffs", "jacking off",
    "jerk off", "jerkoff", "jerkoffs", "jerking off",
    "beat your meat", "wank off", "whack off",
    "jizz", "jizzed", "jizzing",
    "lick my clit", "suck my clit",
    "milf", "milfs", "nut sack", "nutsack", "nutsacks",
    "poontang", "punani", "punanis", "pussies",
    "queef", "queefed", "queefing", "queefs",
    "rim job", "rim jobs", "rimjob", "rimjobs",
    "schlong", "schlongs",
    "dm me nudes", "send me a nude", "send me noods", "send me nudes", "send me nudz",
    "send noods", "send nudes", "send nudz", "send some nudes", "send ur nudes", "send your nudes",
    "show me your boobies", "show me your boobs", "show me your tits", "show me your titties",
    "skank", "skanks", "skanky", "smegma",
    "suck my boobies", "suck my boobs", "suck my titties",
    "thot", "thots", "thotting",
    "tit job", "titees", "titjob", "titjobs", "tits", "tittie", "titties", "titty", "tittyfuck",
    "vajayjay", "vajayjays",
    "wank", "wanked", "wanking", "wanks",
]

# Core unambiguous English severe profanity stems (safe for substring matching inside long compounds like 'unfuckingbelievable')
EN_SEVERE_SUBSTR_STEMS = [
    "fuck", "motherf", "cocksuck", "cunt", "nigger", "nigga", "faggot",
    "asshole", "arsehole", "dickhead", "bullshit", "horseshit", "dipshit",
    "batshit", "apeshit", "shithead", "shitty", "shittiest", "whore",
    "dumbass", "jackass", "smartass", "clusterf", "bitchass",
]

# Unambiguous English words that should ALWAYS be context-gated (never unconditional hard-block!)
EN_FORCE_CONTEXT_GATED = {
    "ass", "hell", "damn", "damned", "crap", "dick", "cock", "pussy", "bitch",
    "sex", "sexual", "sexy", "porn", "porno", "tit", "boob",
    "breast", "breasts", "cum", "fag", "negro", "chink", "spic", "suck", "sucks",
    "screw", "screwed", "ho", "hoe", "hoes", "piss", "pissed", "bloody", "bugger",
    "bollocks", "arse", "crapshoot", "kill", "die", "dead", "murder", "rape",
    "butt", "anus", "anal", "rectum", "penis", "vagina", "vulva", "clitoris",
    "orgasm", "erection", "masturbate", "abortion", "aborto", "god", "jesus",
    "christ", "omg", "wtf", "lmfao", "lmao", "badass", "kickass", "smartass",
    "69", "420", "xxx", "s&m", "bdsm", "fetish", "kinky", "nude", "naked",
    # Shock/news/literal multi-word phrases that cause false positives in normal chat
    "barely legal", "mr hands", "mr. hands", "lemon party", "blue waffle",
    "zippo cat", "tub girl", "date rape", "kike",
}

# Audited multilingual LDNOOBW false-positive phrases (literal benign meanings!)
MULTILINGUAL_FORCE_CONTEXT = {
    "frango assado",  # PT: roast chicken!
    "homem gay",      # PT: gay man!
    "какая разница",  # RU: what's the difference!
    "на фиг",         # RU: mild ("what the heck")
    "gras maaien",    # NL: mowing the lawn!
    "nave scuola",    # IT: training ship!
    "porca miseria",  # IT: mild ("oh no")
    "zio cantante",   # IT: mild minced oath
    "sätta på",       # SV: turn on / put on!
    "tía buena",      # ES: attractive woman (not severe)
    "alfred nussi",   # FI: proper name pun
    "g スポット",      # JA: anatomical term
    "s & m",          # JA/EN
    "s ＆ m",
}


def load_clean_corpus_token_stats():
    """Count token frequencies strictly on CLEAN training rows across all 20 languages + EN dict."""
    tbl = pq.read_table(os.path.join(CLEAN, "corpus_train.parquet"))
    clean_tok = collections.Counter()
    toxic_tok = collections.Counter()
    clean_by_lang = collections.defaultdict(collections.Counter)

    for lang, text, y in zip(tbl["lang"].to_pylist(), tbl["text"].to_pylist(), tbl["toxic"].to_pylist()):
        toks = set(WORD_RE.findall((text or "").lower()))
        if y == 0:
            clean_tok.update(toks)
            clean_by_lang[lang].update(toks)
        else:
            toxic_tok.update(toks)

    en_dict = set()
    dict_path = "/usr/share/dict/american-english"
    if not os.path.exists(dict_path):
        dict_path = "/usr/share/dict/words"
    if os.path.exists(dict_path):
        with open(dict_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip().lower()
                if w and w.isalpha() and len(w) >= 2:
                    en_dict.add(w)
    return clean_tok, toxic_tok, clean_by_lang, en_dict


def expand_dsojevic_match(pattern: str) -> list[str]:
    """Expand simple literal alternatives from dsojevic match strings (skip complex regex/wildcards)."""
    out = []
    for alt in pattern.split("|"):
        alt = alt.strip().lower()
        if not alt or "*" in alt or "?" in alt or "[" in alt or "(" in alt:
            continue
        if len(alt) >= 3:
            out.append(alt)
    return out


def main():
    print("Auditing & building comprehensive dictionaries against 20-language clean corpus...")
    clean_tok, toxic_tok, clean_by_lang, en_dict = load_clean_corpus_token_stats()

    # ------------------------------------------------------------------
    # 1. English dictionary (SurgeAI + dsojevic + LDNOOBW/en)
    # ------------------------------------------------------------------
    en_severe = set()
    en_moderate = set()
    en_context = set(EN_FORCE_CONTEXT_GATED)
    dsojevic_exceptions = set(SCUNTHORPE_BASE)

    # SurgeAI (mmathys/profanity)
    srg = pq.read_table(os.path.join(RAW, "dictionaries", "surgeai_en.parquet"))
    for txt, sev in zip(srg["text"].to_pylist(), srg["severity_rating"].to_pylist()):
        if not txt:
            continue
        w = txt.strip().lower()
        if len(w) < 3 or w in SCUNTHORPE_BASE:
            continue
        if w in EN_FORCE_CONTEXT_GATED:
            en_context.add(w)
        elif float(sev) >= 2.2:
            en_severe.add(w)
        elif float(sev) >= 1.5:
            en_moderate.add(w)
        else:
            en_context.add(w)

    # dsojevic_en.json
    dsj = json.load(open(os.path.join(RAW, "dictionaries", "dsojevic_en.json"), encoding="utf-8"))
    for rule in dsj:
        sev = int(rule.get("severity", 2))
        terms = expand_dsojevic_match(rule.get("match", ""))
        for w in terms:
            if w in SCUNTHORPE_BASE:
                continue
            if w in EN_FORCE_CONTEXT_GATED:
                en_context.add(w)
            elif sev >= 4:
                en_severe.add(w)
            elif sev == 3:
                en_moderate.add(w)
            else:
                en_context.add(w)

    # Add core unambiguous severe English words + inflections
    for base in ["fuck", "shit", "cunt", "nigger", "nigga", "faggot", "asshole", "arsehole",
                 "motherfucker", "cocksucker", "dickhead", "whore", "slut", "bullshit",
                 "dumbass", "jackass", "dipshit", "horseshit", "batshit", "clusterfuck",
                 "bastard", "wanker", "twat", "prick"]:
        en_severe.add(base)
        for suf in ("s", "er", "ers", "ed", "ing", "y", "head", "face", "bag"):
            if base in ("fuck", "shit", "bitch", "cunt", "whore", "bastard", "wanker"):
                en_severe.add(base + suf)

    # Add curated explicit anatomical & sexual slang words/phrases
    en_severe.update(EN_CURATED_EXPLICIT_SLANG)

    # Convert hyphenated single-token severe entries (e.g. `butt-fucker` -> `butt fucker`) so
    # token-based phrase matching catches both hyphenated and spaced forms, and drop unreachable
    # punctuation-only patterns already handled by censored-star / spaced matchers.
    cleaned_en_severe = set()
    for w in en_severe:
        if " " not in w and "-" in w:
            parts = [p for p in w.split("-") if p]
            if len(parts) >= 2 and all(p.isalnum() for p in parts):
                cleaned_en_severe.add(" ".join(parts))
            continue
        if " " not in w and any(not ch.isalnum() for ch in w):
            continue
        cleaned_en_severe.add(w)
    en_severe = cleaned_en_severe

    # Cross-audit EN severe & moderate against clean 20-language corpus!
    curated_keep = set(EN_CURATED_EXPLICIT_SLANG)
    demoted_en = []
    for bucket_name, bucket in [("severe", en_severe), ("moderate", en_moderate)]:
        for w in list(bucket):
            if " " in w or w in curated_keep:
                continue
            c_clean = clean_tok[w]
            c_tox = toxic_tok[w]
            # Demote if it appears frequently in clean text with low precision!
            if c_clean >= 4 and (c_tox / max(c_clean + c_tox, 1)) < 0.70:
                bucket.discard(w)
                en_context.add(w)
                demoted_en.append((w, bucket_name, c_clean, c_tox))

    en_moderate -= en_severe
    en_context -= (en_severe | en_moderate)
    print(f"  [EN] severe={len(en_severe)}, moderate={len(en_moderate)}, context_gated={len(en_context)}, auto-demoted={len(demoted_en)}")
    if demoted_en:
        print("    Sample auto-demoted EN terms:", demoted_en[:12])

    # ------------------------------------------------------------------
    # 2. Nigerian Pidgin (pcm) dictionary
    # ------------------------------------------------------------------
    pcm_severe = set(PCM_CURATED["severe"])
    pcm_context = set(PCM_CURATED["context_gated"])
    pcm_moderate = set(PCM_CURATED["moderate"]) - pcm_severe - pcm_context
    pcm_benign = set(PCM_CURATED["benign_slang_allowlist"])

    # Audit single-word pcm_severe against clean corpus
    demoted_pcm = []
    for w in list(pcm_severe):
        if " " not in w and clean_tok[w] >= 4 and (toxic_tok[w] / max(clean_tok[w] + toxic_tok[w], 1)) < 0.70:
            pcm_severe.discard(w)
            pcm_context.add(w)
            demoted_pcm.append((w, clean_tok[w], toxic_tok[w]))
    print(f"  [PCM] severe={len(pcm_severe)}, moderate={len(pcm_moderate)}, context_gated={len(pcm_context)}, benign_allowlist={len(pcm_benign)}, auto-demoted={len(demoted_pcm)}")

    # ------------------------------------------------------------------
    # 3. Multilingual (25 LDNOOBW languages) with STRICT cross-lingual audit!
    # ------------------------------------------------------------------
    multi_safe = {}
    multi_context = {}
    total_safe = 0
    total_demoted_ml = 0
    demoted_examples = []

    safe_en_check = en_dict - en_severe - en_moderate
    safe_en_check.update(SCUNTHORPE_BASE)
    safe_en_check.update(pcm_benign)

    for f in sorted(glob.glob(os.path.join(RAW, "dictionaries", "ldnoobw", "*.txt"))):
        lang = os.path.basename(f).replace(".txt", "")
        if lang == "en":
            continue
        safe_list = []
        ctx_list = []
        for line in open(f, encoding="utf-8"):
            w = line.strip().lower()
            if not w or len(w) < 2:
                continue
            # Filter noisy punctuation-only or numeric-only items like '13.'
            if not any(ch.isalpha() for ch in w):
                continue
            is_ascii = w.isascii()
            c_clean = clean_tok[w] if " " not in w else 0
            c_tox = toxic_tok[w] if " " not in w else 0

            # Demote cross-lingual collisions & literal benign phrases!
            is_collision = False
            if w in MULTILINGUAL_FORCE_CONTEXT:
                is_collision = True
            elif is_ascii and (len(w) <= 3 or w in safe_en_check):
                is_collision = True
            elif c_clean >= 3 and (c_tox / max(c_clean + c_tox, 1)) < 0.70:
                is_collision = True

            if is_collision:
                ctx_list.append(w)
                total_demoted_ml += 1
                if len(demoted_examples) < 20:
                    demoted_examples.append(f"{lang}:{w}(cln={c_clean},tox={c_tox})")
            else:
                safe_list.append(w)
                total_safe += 1

        multi_safe[lang] = sorted(set(safe_list))
        multi_context[lang] = sorted(set(ctx_list))

    print(f"  [Multi-24Lang] global_safe={total_safe}, cross-lingual_demoted_to_context={total_demoted_ml}")
    print("    Sample demoted cross-lingual landmines:", ", ".join(demoted_examples[:15]))

    # Write clean JSON dictionaries
    with open(os.path.join(DICT_DIR, "en.json"), "w", encoding="utf-8") as f:
        json.dump({
            "language": "en",
            "severe_substr_stems": sorted(EN_SEVERE_SUBSTR_STEMS),
            "severe": sorted(en_severe),
            "moderate": sorted(en_moderate),
            "context_gated": sorted(en_context),
        }, f, indent=2, ensure_ascii=False)

    with open(os.path.join(DICT_DIR, "pcm.json"), "w", encoding="utf-8") as f:
        json.dump({
            "language": "pcm",
            "name": "Nigerian Pidgin English",
            "severe": sorted(pcm_severe),
            "moderate": sorted(pcm_moderate),
            "context_gated": sorted(pcm_context),
            "benign_slang_allowlist": sorted(pcm_benign),
        }, f, indent=2, ensure_ascii=False)

    with open(os.path.join(DICT_DIR, "multilingual.json"), "w", encoding="utf-8") as f:
        json.dump({
            "global_safe_by_lang": multi_safe,
            "context_gated_by_lang": multi_context,
        }, f, indent=2, ensure_ascii=False)

    with open(os.path.join(DICT_DIR, "allowlist.json"), "w", encoding="utf-8") as f:
        json.dump({
            "scunthorpe_en": sorted(dsojevic_exceptions),
            "benign_pcm": sorted(pcm_benign),
        }, f, indent=2, ensure_ascii=False)

    print(f"\nWrote dictionaries to {DICT_DIR}/")


if __name__ == "__main__":
    main()
