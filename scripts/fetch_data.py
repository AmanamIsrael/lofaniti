#!/usr/bin/env python3
"""Reproducible dataset & dictionary fetcher for lofaniti."""
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "datasets", "raw")

TEXTDETOX_LANGS = [
    "am", "ar", "de", "en", "es", "fr", "he", "hi", "hin", "it", "ja", "ru", "tt", "uk", "zh"
]
LDNOOBW_LANGS = [
    "ar", "cs", "da", "de", "en", "eo", "es", "fa", "fi", "fil", "fr", "hi", "hu",
    "it", "ja", "ko", "nl", "no", "pl", "pt", "ru", "sv", "th", "tr", "zh"
]
AFRIHATE_EXTRA_LANGS = ["yor", "ibo", "hau", "swa"]
MASSIVE_LANGS = ["am", "ar", "de", "en", "es", "fr", "he", "hi", "it", "ja", "ru", "sw", "zh-CN"]
MASAKHANEWS_LANGS = ["pcm", "yor", "ibo", "hau", "swa", "amh", "eng"]
SIB200_LANGS = [
    "amh_Ethi", "arb_Arab", "deu_Latn", "eng_Latn", "spa_Latn", "fra_Latn", "heb_Hebr", "hin_Deva", "ita_Latn",
    "jpn_Jpan", "rus_Cyrl", "swh_Latn", "zho_Hans", "tat_Cyrl", "ukr_Cyrl", "yor_Latn", "ibo_Latn", "hau_Latn"
]
TATOEBA_LANGS = ["ara", "cmn", "deu", "eng", "fra", "heb", "hin", "ita", "jpn", "rus", "spa", "swh", "tat", "ukr"]


def download(url: str, dst: str) -> tuple[str, int]:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst, os.path.getsize(dst)
    req = urllib.request.Request(url, headers={"User-Agent": "lofaniti/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        blob = resp.read()
    with open(dst, "wb") as f:
        f.write(blob)
    return dst, len(blob)


def main():
    jobs = []
    # 1. TextDetox (15 languages)
    for lang in TEXTDETOX_LANGS:
        url = (
            "https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset/"
            f"resolve/refs%2Fconvert%2Fparquet/default/{lang}/0000.parquet"
        )
        jobs.append((url, os.path.join(DATA, "textdetox", f"{lang}.parquet")))

    # 2. AfriHate Nigerian Pidgin (pcm: train, val, test)
    for split in ("train", "val", "test"):
        url = (
            "https://huggingface.co/datasets/cike-dev/AfriHate_pcm/"
            f"resolve/refs%2Fconvert%2Fparquet/pcm/{split}/0000.parquet"
        )
        jobs.append((url, os.path.join(DATA, "afrihate_pcm", f"{split}.parquet")))

    # 3. AfriHate Nigerian code-switching neighbors (Yoruba, Igbo, Hausa) + Swahili
    for lang in AFRIHATE_EXTRA_LANGS:
        for split in ("train", "validation", "test"):
            url = (
                "https://huggingface.co/datasets/mteb/AfriHateClassification/"
                f"resolve/refs%2Fconvert%2Fparquet/{lang}/{split}/0000.parquet"
            )
            jobs.append((url, os.path.join(DATA, "afrihate_extra", f"{lang}_{split}.parquet")))

    # 4. HateCheck (EN) + Multi-HateCheck (10 languages)
    jobs.append((
        "https://huggingface.co/datasets/Paul/hatecheck/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
        os.path.join(DATA, "hatecheck", "en_test.parquet"),
    ))
    jobs.append((
        "https://huggingface.co/datasets/mteb/multi-hatecheck/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
        os.path.join(DATA, "hatecheck", "multi_test.parquet"),
    ))

    # 5. Jigsaw Toxicity (train + validation — fine-grained obscene/toxic/insult/threat/identity_hate)
    for split in ("train", "validation"):
        url = (
            "https://huggingface.co/datasets/Arsive/toxicity_classification_jigsaw/"
            f"resolve/refs%2Fconvert%2Fparquet/default/{split}/0000.parquet"
        )
        jobs.append((url, os.path.join(DATA, "jigsaw", f"{split}.parquet")))

    # 6. Profanity dictionaries: SurgeAI + dsojevic + LDNOOBW (25 langs)
    jobs.append((
        "https://huggingface.co/datasets/mmathys/profanity/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
        os.path.join(DATA, "dictionaries", "surgeai_en.parquet"),
    ))
    jobs.append((
        "https://raw.githubusercontent.com/dsojevic/profanity-list/main/en.json",
        os.path.join(DATA, "dictionaries", "dsojevic_en.json"),
    ))
    for lang in LDNOOBW_LANGS:
        url = (
            "https://raw.githubusercontent.com/LDNOOBW/"
            f"List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/master/{lang}"
        )
        jobs.append((url, os.path.join(DATA, "dictionaries", "ldnoobw", f"{lang}.txt")))

    # 7. Ordinary text, to train and measure what nobody should be blocked for.
    # SIB-200 (CC BY-SA) and AfriSenti (CC BY-NC-SA) are for evaluation only. train.py does not read them.
    hf = "https://huggingface.co/datasets"
    for split in ("train", "test"):
        for lang in MASSIVE_LANGS:
            url = f"{hf}/mteb/amazon_massive_intent/resolve/main/{split}/{lang}.json.gz"
            jobs.append((url, os.path.join(DATA, "massive", f"{lang}_{split}.json.gz")))
        for lang in MASAKHANEWS_LANGS:
            url = f"{hf}/masakhane/masakhanews/resolve/main/data/{lang}/{split}.tsv"
            jobs.append((url, os.path.join(DATA, "masakhanews", f"{lang}_{split}.tsv")))
        for lang in SIB200_LANGS:
            url = f"{hf}/Davlan/sib200/resolve/main/data/{lang}/{split}.tsv"
            jobs.append((url, os.path.join(DATA, "sib200", f"{lang}_{split}.tsv")))
    for split in ("dev", "test"):
        jobs.append((f"{hf}/masakhane/afrisenti/resolve/main/data/pcm/{split}.tsv", os.path.join(DATA, "afrisenti", f"pcm_{split}.tsv")))
    for lang in TATOEBA_LANGS:
        url = f"https://downloads.tatoeba.org/exports/per_language/{lang}/{lang}_sentences.tsv.bz2"
        jobs.append((url, os.path.join(DATA, "tatoeba", f"{lang}.tsv.bz2")))

    print(f"Fetching {len(jobs)} files...")
    with ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(lambda j: download(*j), jobs))

    total = sum(sz for _, sz in results)
    print(f"Done: {len(results)} files, {total / 1e6:.2f} MB total.")


if __name__ == "__main__":
    main()
