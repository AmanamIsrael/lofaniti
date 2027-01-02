#!/usr/bin/env python3
"""
Lofaniti v7 Training Suite — Run on Colab (T4 / L4 / A100) from a Git branch.

Pipeline (resumable via checkpoint directory on Drive or local disk):
  1. Reproducible clean corpus build (`scripts/fetch_data.py` + `scripts/build_clean_corpus.py`)
     plus zero-leakage v7 super-corpus (AfriHate 15-lang, Civil Comments continuous soft targets,
     PolyGuardMix, Prism Hinglish/Hindi, Tamarillo benign-edgy, causal violence-verb pairs).
  2. Cleanlab 3-fold OOF label-noise downweighting on crowd splits (cached to disk for resume).
  3. Optional Teacher Ensemble (`mode="full"`): `jhu-clsp/mmBERT-base` (300M) +
     `Davlan/afro-xlmr-large-76L` (560M) soft targets (cached to disk for resume).
  4. Unified Student Tier 2: `jhu-clsp/mmBERT-small` (140M, 1,800+ langs) fine-tuned with
     auto-detected precision (`bf16` on A100/L4, `fp16 + GradScaler` on T4) and auto batch/grad-accum.
  5. Per-channel INT8 ONNX export (`models/mmbert_small_int8/model_int8.onnx` ~135 MB) + FP32 parity check.
  6. Soft-label teacher-to-Rust knowledge distillation into 4 MB Pure-Rust Tier 1 (`weights/tier1_20lang_4m.bin`).
  7. Frozen 20-language + 5-African benchmark + packaged `lofaniti_v7_release_bundle.zip`
     saved straight to Google Drive (or local disk).
"""
from __future__ import annotations

import csv
import ctypes
import dataclasses
import gc
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


AFRICAN_LANGS = {
    "pcm", "yor", "ibo", "hau", "swa", "am", "amh",
    "kin", "orm", "som", "tig", "twi", "xho", "zul",
}


@dataclass
class V7Config:
    repo_dir: Path
    work_dir: Path
    mode: str = "fast"  # "fast" (~40m A100 / ~1.5h L4 / ~3h T4) or "full" (~1.8h A100 / ~4.8h L4)
    resume: bool = True
    student_model: str = "jhu-clsp/mmBERT-small"
    teacher_global: str = "jhu-clsp/mmBERT-base"
    teacher_african: str = "Davlan/afro-xlmr-large-76L"
    max_len: int = 160
    seed: int = 42
    epochs_student: int = 3
    epochs_teacher: int = 3
    lr_student: float = 3e-5
    lr_teacher: float = 2e-5
    civil_comments_max: Optional[int] = None
    polyguard_max: Optional[int] = None
    distill_unlabeled_max: Optional[int] = None

    def __post_init__(self) -> None:
        self.repo_dir = Path(self.repo_dir)
        self.work_dir = Path(self.work_dir)
        if self.civil_comments_max is None:
            self.civil_comments_max = 80_000 if self.mode == "full" else 40_000
        if self.polyguard_max is None:
            self.polyguard_max = 60_000 if self.mode == "full" else 25_000
        if self.distill_unlabeled_max is None:
            self.distill_unlabeled_max = 500_000 if self.mode == "full" else 250_000


def detect_gpu_profile(mode: str) -> dict:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required (select T4, L4, or A100 in Colab Runtime)."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if vram_gb >= 35:  # A100 40/80GB
        bs_s, acc_s = (64, 1) if mode == "full" else (96, 1)
        bs_t, acc_t = 48, 1
        infer_bs, grad_ckpt = 256, False
    elif vram_gb >= 20:  # L4 24GB
        bs_s, acc_s = 48, 2
        bs_t, acc_t = 16, 3
        infer_bs, grad_ckpt = 128, True
    else:  # T4 16GB
        bs_s, acc_s = 32, 2
        bs_t, acc_t = 8, 6
        infer_bs, grad_ckpt = 64, True

    return {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "use_bf16": use_bf16,
        "amp_dtype": amp_dtype,
        "batch_student": bs_s,
        "accum_student": acc_s,
        "batch_teacher": bs_t,
        "accum_teacher": acc_t,
        "infer_batch": infer_bs,
        "grad_ckpt": grad_ckpt,
    }


def ensure_clean_base_corpus(repo_dir: Path) -> Path:
    """Reproduce bit-identical datasets/clean/*.parquet right on Colab without Drive uploads."""
    clean_dir = repo_dir / "datasets" / "clean"
    needed = ["corpus_train.parquet", "corpus_val.parquet", "corpus_test.parquet", "jigsaw_train.parquet"]
    if all((clean_dir / f).exists() for f in needed):
        print(f"[Data] Clean base corpus already present at {clean_dir}")
        return clean_dir

    print("[Data] Fetching base datasets & rebuilding deterministic clean corpus on Colab...")
    subprocess.run([sys.executable, str(repo_dir / "scripts" / "fetch_data.py")], cwd=str(repo_dir), check=True)
    subprocess.run([sys.executable, str(repo_dir / "scripts" / "build_clean_corpus.py")], cwd=str(repo_dir), check=True)
    return clean_dir


def _clean_text(txt: str) -> str:
    if not txt or not isinstance(txt, str):
        return ""
    s = re.sub(r"https?://\S+|www\.\S+|@\w+", " ", txt)
    return re.sub(r"\s+", " ", s).strip()


def build_super_corpus(cfg: V7Config, clean_dir: Path) -> tuple[list[dict], list[str]]:
    """Build or resume the zero-leakage v7 super-corpus + unlabeled distillation pool."""
    cache_rows = cfg.work_dir / "v7_super_train.parquet"
    cache_unlab = cfg.work_dir / "v7_unlabeled_pool.parquet"
    if cfg.resume and cache_rows.exists() and cache_unlab.exists():
        print(f"[Data] Resuming cached super-corpus from {cache_rows}")
        rows = pq.read_table(cache_rows).to_pylist()
        unlab = pq.read_table(cache_unlab)["text"].to_pylist()
        return rows, unlab

    from huggingface_hub import hf_hub_download

    leak_guard = set()
    for fname in ["corpus_test.parquet", "corpus_val.parquet", "jigsaw_validation.parquet"]:
        p = clean_dir / fname
        if p.exists():
            for txt in pq.read_table(p)["text"].to_pylist():
                if txt:
                    leak_guard.add(re.sub(r"\s+", " ", txt.strip().lower()))
    print(f"[Data] Frozen zero-leakage guard keys: {len(leak_guard):,}")

    rows: list[dict] = []
    seen = set(leak_guard)

    def add_row(txt, soft_y, weight, lang, source):
        s = _clean_text(txt)
        if len(s) < 3:
            return False
        k = s.lower()
        if k in seen:
            return False
        seen.add(k)
        rows.append({
            "text": s,
            "soft_y": float(soft_y),
            "hard_y": int(1 if float(soft_y) >= 0.5 else 0),
            "weight": float(weight),
            "lang": lang,
            "source": source,
        })
        return True

    # A. Base 20-language corpus_train
    ct = pq.read_table(clean_dir / "corpus_train.parquet")
    c_texts, c_langs, c_y = ct["text"].to_pylist(), ct["lang"].to_pylist(), ct["toxic"].to_pylist()
    lang_cls: dict[tuple[str, int], int] = {}
    for l, y in zip(c_langs, c_y):
        lang_cls[(l, y)] = lang_cls.get((l, y), 0) + 1
    lang_tot = {l: lang_cls.get((l, 0), 1) + lang_cls.get((l, 1), 1) for l in set(c_langs)}
    avg_c = float(np.mean(list(lang_tot.values())))
    for txt, l, y in zip(c_texts, c_langs, c_y):
        lw = min(2.0, max(0.5, (avg_c / lang_tot[l]) ** 0.5))
        cw = lang_tot[l] / (2.0 * max(lang_cls[(l, y)], 1))
        if l == "pcm":
            lw *= 1.35
        add_row(txt, float(y), lw * cw, l, "corpus_train")

    # B. Base Jigsaw train
    jt = pq.read_table(clean_dir / "jigsaw_train.parquet")
    for txt, y in zip(jt["text"].to_pylist(), jt["any_toxic"].to_pylist()):
        add_row(txt, float(y), 1.0 if y == 0 else 0.9, "en", "jigsaw_train")

    # C. AfriHate full extra African + dialectal Arabic configs
    for cfg_name, lg, w in [
        ("amh", "am", 1.0), ("arq", "ar", 0.9), ("ary", "ar", 0.9),
        ("kin", "kin", 0.5), ("orm", "orm", 0.5), ("som", "som", 0.5),
        ("tig", "tig", 0.5), ("twi", "twi", 0.6), ("xho", "xho", 0.5), ("zul", "zul", 0.5),
    ]:
        try:
            p = hf_hub_download("mteb/AfriHateClassification", f"{cfg_name}/train-00000-of-00001.parquet", repo_type="dataset")
            t = pq.read_table(p)
            for txt, lab in zip(t["text"].to_pylist(), t["label"].to_pylist()):
                add_row(txt, 0.0 if int(lab) == 0 else 1.0, w, lg, f"afrihate_{cfg_name}")
        except Exception as e:
            print(f"  [warn] skip AfriHate/{cfg_name}: {e}")

    # D. Prism Hinglish + Hindi
    try:
        p = hf_hub_download("pankajbiswas6/prism-hinglish-hate-speech", "data/train.csv", repo_type="dataset")
        with open(p, encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                lg = (r.get("lang") or "").strip().lower()
                if lg in ("hinglish", "hindi"):
                    add_row(r["text"], float(r["label"]), 1.0 if lg == "hinglish" else 0.7,
                            "hin" if lg == "hinglish" else "hi", "prism")
    except Exception as e:
        print(f"  [warn] skip prism: {e}")

    # E. Tamarillo Multilingual Benign-Edgy + Obscene/Toxic (2026) — 4,400 rows across 10 target langs!
    c_tam = 0
    try:
        p = hf_hub_download("Tamarillo/multilingual-toxicity-benign-edgy-2026", "data/qwen3_train.jsonl", repo_type="dataset")
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                obj = json.loads(line)
                lg = str(obj.get("language", "en")).lower()
                is_be = int(obj.get("is_benign_edgy") or 0) == 1
                labs = obj.get("labels") or []
                is_tox = (not is_be) and any(float(x) >= 0.5 for x in labs)
                if is_be:
                    if add_row(obj.get("text", ""), 0.0, 1.3, lg, "tamarillo_edgy"):
                        c_tam += 1
                elif is_tox:
                    if add_row(obj.get("text", ""), 1.0, 1.0, lg, "tamarillo_toxic"):
                        c_tam += 1
        print(f"[Data] Tamarillo added: {c_tam:,}")
    except Exception as e:
        print(f"  [warn] skip Tamarillo: {e}")

    # F. Civil Comments continuous multi-rater soft labels + unlabeled distillation pool
    unlabeled_pool: list[str] = []
    try:
        p = hf_hub_download("google/civil_comments", "data/train-00000-of-00002.parquet", repo_type="dataset")
        t = pq.read_table(p, columns=["text", "toxicity"])
        cc_texts, cc_tox = t["text"].to_pylist(), t["toxicity"].to_pylist()
        rng = random.Random(cfg.seed)
        pos = [i for i, v in enumerate(cc_tox) if v is not None and v >= 0.65]
        neg = [i for i, v in enumerate(cc_tox) if v is not None and v <= 0.05]
        mid = [i for i, v in enumerate(cc_tox) if v is not None and 0.05 < v < 0.65]
        rng.shuffle(pos); rng.shuffle(neg); rng.shuffle(mid)
        half = (cfg.civil_comments_max or 40_000) // 2
        for i in pos[:half]:
            add_row(cc_texts[i], float(cc_tox[i]), 0.75, "en", "civil_comments")
        for i in neg[:half]:
            add_row(cc_texts[i], float(cc_tox[i]), 0.75, "en", "civil_comments")
        for i in (mid[:150_000] + neg[half:half + 150_000] + pos[half:half + 80_000]):
            s = _clean_text(cc_texts[i])
            if len(s) >= 8 and s.lower() not in leak_guard:
                unlabeled_pool.append(s)
    except Exception as e:
        print(f"  [warn] skip Civil Comments: {e}")

    # G. PolyGuardMix multilingual safety prompts (17 languages; prompt_harm_label is "yes"/"no")
    try:
        _PG_LANG_MAP = {
            "english": "en", "arabic": "ar", "chinese": "zh", "japanese": "ja",
            "hindi": "hi", "spanish": "es", "french": "fr", "german": "de",
            "italian": "it", "russian": "ru", "ukrainian": "uk", "hebrew": "he",
        }
        p_pg = hf_hub_download("ToxicityPrompts/PolyGuardMix", "data/train-00000-of-00008.parquet", repo_type="dataset")
        t_pg = pq.read_table(p_pg, columns=["prompt", "prompt_harm_label", "metadata"])
        pg_prompts = t_pg["prompt"].to_pylist()
        pg_labels = t_pg["prompt_harm_label"].to_pylist()
        pg_meta = t_pg["metadata"].to_pylist()
        idxs = list(range(len(pg_prompts)))
        random.Random(cfg.seed).shuffle(idxs)
        max_pg = cfg.polyguard_max or 25_000
        pg_pos, pg_neg = 0, 0
        for i in idxs:
            if pg_pos + pg_neg >= max_pg:
                break
            prompt = pg_prompts[i]
            harm = str(pg_labels[i] or "").strip().lower()
            if not prompt or len(prompt) > 450 or harm not in ("yes", "no"):
                continue
            meta = pg_meta[i] or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta.replace("'", '"'))
                except Exception:
                    meta = {}
            lang_name = str(meta.get("language", "")).strip().lower()
            lg = _PG_LANG_MAP.get(lang_name)
            if not lg:
                continue
            y = 1.0 if harm == "yes" else 0.0
            if y == 1.0 and pg_pos >= max_pg // 2:
                continue
            if y == 0.0 and pg_neg >= max_pg // 2:
                continue
            if add_row(prompt, y, 0.70, lg, "polyguard"):
                if y == 1.0:
                    pg_pos += 1
                else:
                    pg_neg += 1
        print(f"[Data] PolyGuardMix added: {pg_pos + pg_neg:,} (pos={pg_pos:,}, neg={pg_neg:,})")
    except Exception as e:
        print(f"  [warn] skip PolyGuardMix: {e}")

    # H. Disjoint causal violence-verb & debiasing counter-examples from repo
    if str(cfg.repo_dir) not in sys.path:
        sys.path.insert(0, str(cfg.repo_dir))
    from scripts.hillclimb_v1 import DEBIAS_CLEAN_TEMPLATES, EXTRA_TOXIC_EXAMPLES
    from scripts.hillclimb_v3_and_export import V3_EXTRA_CLEAN
    from scripts.hillclimb_v4_and_export import V4_SHORT_AND_CONTEXT_CLEAN, V4_CONTRASTIVE_TOXIC
    from scripts.hillclimb_v6_and_export import generate_causal_context_pairs_v6

    vio_c, vio_t = generate_causal_context_pairs_v6()
    for s in DEBIAS_CLEAN_TEMPLATES + V3_EXTRA_CLEAN + V4_SHORT_AND_CONTEXT_CLEAN + vio_c:
        add_row(s, 0.0, 3.0, "en", "causal_clean")
    for s in EXTRA_TOXIC_EXAMPLES + V4_CONTRASTIVE_TOXIC + vio_t:
        add_row(s, 1.0, 3.0, "en", "causal_toxic")

    print(f"[Data] Built v7 super-corpus: {len(rows):,} rows | Unlabeled pool: {len(unlabeled_pool):,}")
    pq.write_table(pa.Table.from_pylist(rows), cache_rows)
    pq.write_table(pa.table({"text": unlabeled_pool}), cache_unlab)
    return rows, unlabeled_pool


def run_v7_training_suite(cfg: V7Config) -> dict:
    """Execute the full resumable v7 training, ONNX INT8 export, and Rust distillation pipeline."""
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from cleanlab.rank import get_label_quality_scores
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    gpu = detect_gpu_profile(cfg.mode)
    print(
        f"[v7] MODE={cfg.mode} | GPU={gpu['gpu_name']} ({gpu['vram_gb']}GB) | "
        f"amp={'bf16' if gpu['use_bf16'] else 'fp16+GradScaler'} | "
        f"student_bs={gpu['batch_student']}x{gpu['accum_student']} | "
        f"teacher_bs={gpu['batch_teacher']}x{gpu['accum_teacher']} | grad_ckpt={gpu['grad_ckpt']}"
    )

    # Ensure libfast_feat.so is compiled BEFORE importing hillclimb_v6_and_export!
    so_path = cfg.repo_dir / "scripts" / "libfast_feat.so"
    if not so_path.exists():
        subprocess.run([
            "gcc", "-O3", "-march=native", "-shared", "-fPIC",
            str(cfg.repo_dir / "scripts" / "fast_feat.c"), "-o", str(so_path),
        ], check=True)

    clean_dir = ensure_clean_base_corpus(cfg.repo_dir)
    rows, unlabeled_pool = build_super_corpus(cfg, clean_dir)

    vt = pq.read_table(clean_dir / "corpus_val.parquet")
    va_texts, va_langs, va_y = vt["text"].to_pylist(), vt["lang"].to_pylist(), vt["toxic"].to_pylist()

    class ToxDataset(Dataset):
        def __init__(self, texts, soft_y, weights):
            self.texts = texts
            self.soft_y = soft_y
            self.weights = weights

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, i):
            return self.texts[i], self.soft_y[i], self.weights[i]

    def make_collate(tok):
        def collate(batch):
            texts, ys, ws = zip(*batch)
            enc = tok(list(texts), truncation=True, max_length=cfg.max_len, padding=True, return_tensors="pt")
            enc["labels"] = torch.tensor(ys, dtype=torch.float32)
            enc["weights"] = torch.tensor(ws, dtype=torch.float32)
            return enc
        return collate

    @torch.no_grad()
    def predict_probs(model, tok, texts):
        model.eval()
        dl = DataLoader(ToxDataset(texts, [0.0] * len(texts), [1.0] * len(texts)),
                        batch_size=gpu["infer_batch"], shuffle=False, num_workers=2,
                        pin_memory=True, collate_fn=make_collate(tok))
        out_p = []
        for b in dl:
            with torch.amp.autocast("cuda", dtype=gpu["amp_dtype"]):
                logits = model(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda()).logits
                out_p.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out_p)

    def train_classifier(model_name, texts, soft_y, weights, epochs, lr, batch_size, grad_accum, save_dir=None):
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).cuda()
        if gpu["grad_ckpt"] and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        dl_tr = DataLoader(ToxDataset(texts, soft_y, weights), batch_size=batch_size,
                           shuffle=True, num_workers=2, pin_memory=True, collate_fn=make_collate(tok))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, (len(dl_tr) // max(1, grad_accum)) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
        bce = nn.BCEWithLogitsLoss(reduction="none")
        scaler = torch.amp.GradScaler("cuda", enabled=(not gpu["use_bf16"]))

        best_macro = -1.0
        for ep in range(1, epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(dl_tr, start=1):
                with torch.amp.autocast("cuda", dtype=gpu["amp_dtype"]):
                    out = model(input_ids=batch["input_ids"].cuda(), attention_mask=batch["attention_mask"].cuda())
                    diff = out.logits[:, 1] - out.logits[:, 0]
                    loss = (bce(diff, batch["labels"].cuda()) * batch["weights"].cuda()).mean() / grad_accum
                scaler.scale(loss).backward()
                if step % grad_accum == 0 or step == len(dl_tr):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()

            probs = predict_probs(model, tok, va_texts)
            preds = (probs >= 0.5).astype(np.int8)
            per_l = []
            for lg in sorted(set(va_langs)):
                idx = [i for i, x in enumerate(va_langs) if x == lg]
                yt, yp = np.array(va_y)[idx], preds[idx]
                tpr = float(np.mean(yp[yt == 1] == 1)) if np.any(yt == 1) else 1.0
                tnr = float(np.mean(yp[yt == 0] == 0)) if np.any(yt == 0) else 1.0
                per_l.append(0.5 * (tpr + tnr))
            macro = float(np.mean(per_l))
            print(f"  [{model_name}] Epoch {ep}/{epochs} ({time.perf_counter()-t_ep:.0f}s) -> Val Macro20={100*macro:.2f}%")
            if save_dir and macro > best_macro:
                best_macro = macro
                os.makedirs(save_dir, exist_ok=True)
                model.save_pretrained(save_dir)
                tok.save_pretrained(save_dir)
        return model, tok, best_macro

    # Stage 2: Cleanlab 3-Fold OOF Label-Noise Downweighting (resumable!)
    oof_cache = cfg.work_dir / "cleanlab_weights.npy"
    crowd_idx = [i for i, r in enumerate(rows) if r["source"] == "corpus_train" or r["source"].startswith("afrihate_")]
    if cfg.resume and oof_cache.exists():
        print(f"[Cleanlab] Resuming cached label-quality scores from {oof_cache}")
        q_scores = np.load(oof_cache)
    else:
        print(f"[Cleanlab] Running 3-fold OOF scoring on {len(crowd_idx):,} crowd rows...")
        crowd_texts = [rows[i]["text"] for i in crowd_idx]
        crowd_y = np.array([rows[i]["hard_y"] for i in crowd_idx], dtype=np.int64)
        oof_probs = np.zeros((len(crowd_idx), 2), dtype=np.float32)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.seed)
        for fold, (tr_i, va_i) in enumerate(skf.split(crowd_texts, crowd_y), start=1):
            print(f"  Cleanlab OOF fold {fold}/3...")
            m_f, tok_f, _ = train_classifier(
                cfg.student_model,
                [crowd_texts[k] for k in tr_i],
                [float(crowd_y[k]) for k in tr_i],
                [1.0] * len(tr_i),
                epochs=1, lr=4e-5, batch_size=gpu["batch_student"], grad_accum=gpu["accum_student"],
            )
            p1 = predict_probs(m_f, tok_f, [crowd_texts[k] for k in va_i])
            oof_probs[va_i, 1] = p1
            oof_probs[va_i, 0] = 1.0 - p1
            del m_f; torch.cuda.empty_cache()
        q_scores = get_label_quality_scores(labels=crowd_y, pred_probs=oof_probs)
        np.save(oof_cache, q_scores)

    n_down = 0
    for idx_local, row_i in enumerate(crowd_idx):
        q = float(q_scores[idx_local])
        if q < 0.25:
            rows[row_i]["weight"] *= max(0.10, q * 2.0)
            n_down += 1
    print(f"[Cleanlab] Downweighted {n_down:,}/{len(crowd_idx):,} ({100*n_down/len(crowd_idx):.1f}%) noisy crowd rows")

    # Stage 3: Teacher Ensemble (if MODE == "full", resumable!)
    all_texts = [r["text"] for r in rows]
    all_soft_y = np.array([r["soft_y"] for r in rows], dtype=np.float32)
    all_weights = [r["weight"] for r in rows]
    all_langs = [r["lang"] for r in rows]

    teacher_probs_cache = cfg.work_dir / "teacher_soft_y.npy"
    if cfg.mode == "full":
        if cfg.resume and teacher_probs_cache.exists():
            print(f"[Teachers] Resuming cached ensemble targets from {teacher_probs_cache}")
            student_y = np.load(teacher_probs_cache).tolist()
        else:
            t_glob_dir = cfg.work_dir / "teacher_mmbert_base"
            if cfg.resume and (t_glob_dir / "config.json").exists():
                tok_glob = AutoTokenizer.from_pretrained(t_glob_dir)
                t_glob = AutoModelForSequenceClassification.from_pretrained(t_glob_dir).cuda()
            else:
                print("\n=== Training Global Teacher: mmBERT-base (300M) ===")
                t_glob, tok_glob, _ = train_classifier(
                    cfg.teacher_global, all_texts, all_soft_y.tolist(), all_weights,
                    epochs=cfg.epochs_teacher, lr=cfg.lr_teacher,
                    batch_size=gpu["batch_teacher"], grad_accum=gpu["accum_teacher"],
                    save_dir=str(t_glob_dir),
                )
            p_glob = predict_probs(t_glob, tok_glob, all_texts)
            del t_glob; torch.cuda.empty_cache()

            afr_idx = [i for i, l in enumerate(all_langs) if l in AFRICAN_LANGS or l in ("en", "ar")]
            t_afr_dir = cfg.work_dir / "teacher_afroxlmr_76l"
            if cfg.resume and (t_afr_dir / "config.json").exists():
                tok_afr = AutoTokenizer.from_pretrained(t_afr_dir)
                t_afr = AutoModelForSequenceClassification.from_pretrained(t_afr_dir).cuda()
            else:
                print("\n=== Training African Specialist Teacher: AfroXLMR-large-76L (560M) ===")
                t_afr, tok_afr, _ = train_classifier(
                    cfg.teacher_african,
                    [all_texts[i] for i in afr_idx],
                    [float(all_soft_y[i]) for i in afr_idx],
                    [all_weights[i] for i in afr_idx],
                    epochs=cfg.epochs_teacher, lr=1.5e-5,
                    batch_size=gpu["batch_teacher"], grad_accum=gpu["accum_teacher"],
                    save_dir=str(t_afr_dir),
                )
            p_afr_sub = predict_probs(t_afr, tok_afr, [all_texts[i] for i in afr_idx])
            del t_afr; torch.cuda.empty_cache()

            p_teacher = p_glob.copy()
            for local_k, row_i in enumerate(afr_idx):
                if all_langs[row_i] in AFRICAN_LANGS:
                    p_teacher[row_i] = 0.55 * p_afr_sub[local_k] + 0.45 * p_glob[row_i]

            student_y = [
                float(r["soft_y"]) if (r["source"].startswith("causal_") or r["source"] == "tamarillo_edgy")
                else float(0.50 * r["soft_y"] + 0.50 * p_teacher[i])
                for i, r in enumerate(rows)
            ]
            np.save(teacher_probs_cache, np.array(student_y, dtype=np.float32))
    else:
        student_y = all_soft_y.tolist()

    # Stage 4: Unified Student Tier 2: mmBERT-small (140M)
    student_dir = cfg.work_dir / "mmbert_small_ft"
    if cfg.resume and (student_dir / "config.json").exists():
        print(f"[Student] Resuming trained mmBERT-small from {student_dir}")
        student_tok = AutoTokenizer.from_pretrained(student_dir)
    else:
        print("\n=== Training Unified Student Tier 2: mmBERT-small (140M) ===")
        student_model, student_tok, best_macro = train_classifier(
            cfg.student_model, all_texts, student_y, all_weights,
            epochs=cfg.epochs_student, lr=cfg.lr_student,
            batch_size=gpu["batch_student"], grad_accum=gpu["accum_student"],
            save_dir=str(student_dir),
        )
        print(f"[Student] Best mmBERT-small Val Macro20 = {100*best_macro:.2f}%")
        del student_model; torch.cuda.empty_cache()

    # Stage 5: Per-Channel INT8 ONNX Export + Parity Check
    release_dir = cfg.work_dir / "release_bundle"
    onnx_dir = release_dir / "models" / "mmbert_small_int8"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = cfg.work_dir / "mmbert_small_fp32.onnx"
    int8_path = onnx_dir / "model_int8.onnx"

    if not (cfg.resume and int8_path.exists()):
        student_cpu = AutoModelForSequenceClassification.from_pretrained(student_dir).cpu().eval()
        student_tok.save_pretrained(onnx_dir)
        dummy = student_tok("How far my guy, no wahala at all!", return_tensors="pt")
        torch.onnx.export(
            student_cpu,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
        )
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            per_channel=True,
            weight_type=QuantType.QInt8,
        )
        print(f"[ONNX] Exported INT8 model: {int8_path.stat().st_size / 1e6:.1f} MB")

        sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        diffs = []
        for txt in va_texts[:300]:
            enc = student_tok(txt, truncation=True, max_length=cfg.max_len, return_tensors="np")
            lq = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0][0]
            pq_v = float(np.exp(lq[1] - np.max(lq)) / np.sum(np.exp(lq - np.max(lq))))
            with torch.no_grad():
                lf = student_cpu(input_ids=torch.tensor(enc["input_ids"]), attention_mask=torch.tensor(enc["attention_mask"])).logits[0].numpy()
            pf_v = float(np.exp(lf[1] - np.max(lf)) / np.sum(np.exp(lf - np.max(lf))))
            diffs.append(abs(pq_v - pf_v))
        print(f"[ONNX] FP32 vs INT8 mean abs prob diff (300 val): {np.mean(diffs):.4f} (max={np.max(diffs):.4f})")
        del student_cpu

    # Stage 6: Teacher-to-Rust Soft-Label Knowledge Distillation -> weights/tier1_20lang_4m.bin
    subprocess.run([
        "gcc", "-O3", "-march=native", "-shared", "-fPIC",
        str(cfg.repo_dir / "scripts" / "fast_feat.c"), "-o", str(cfg.repo_dir / "scripts" / "libfast_feat.so"),
    ], check=True)
    if str(cfg.repo_dir) not in sys.path:
        sys.path.insert(0, str(cfg.repo_dir))
    import scripts.hillclimb_v6_and_export as v6

    pseudo_texts = unlabeled_pool[: (cfg.distill_unlabeled_max or 250_000)]
    pseudo_cache = cfg.work_dir / "pseudo_probs.npy"
    if cfg.resume and pseudo_cache.exists() and len(np.load(pseudo_cache)) == len(pseudo_texts):
        pseudo_probs = np.load(pseudo_cache)
    else:
        print(f"[Distill] Pseudo-labeling {len(pseudo_texts):,} unlabeled texts on GPU...")
        student_gpu = AutoModelForSequenceClassification.from_pretrained(student_dir).cuda().eval()
        pseudo_probs = predict_probs(student_gpu, student_tok, pseudo_texts)
        np.save(pseudo_cache, pseudo_probs)
        del student_gpu; torch.cuda.empty_cache()

    BITS_T1 = 22
    M_T1 = 1 << BITS_T1
    shift_t1 = 64 - BITS_T1
    distill_texts = all_texts + pseudo_texts
    distill_p = np.concatenate([np.array(student_y, dtype=np.float32), pseudo_probs.astype(np.float32)])
    distill_w = np.array(all_weights + [0.45] * len(pseudo_texts), dtype=np.float32)

    exp_texts, exp_y, exp_w = [], [], []
    for txt, p, w in zip(distill_texts, distill_p, distill_w):
        if p >= 0.98:
            exp_texts.append(txt); exp_y.append(1); exp_w.append(float(w))
        elif p <= 0.02:
            exp_texts.append(txt); exp_y.append(0); exp_w.append(float(w))
        else:
            exp_texts.append(txt); exp_y.append(1); exp_w.append(float(w * p))
            exp_texts.append(txt); exp_y.append(0); exp_w.append(float(w * (1.0 - p)))

    print(f"[Distill] Fitting 4 MB Pure-Rust Tier 1 on {len(exp_texts):,} soft-distilled rows...")
    tr_ip, tr_ix = v6.extract_raw_csr_arrays_v6(exp_texts, BITS_T1, use_scunthorpe_mask=True)
    X_tr = v6.csr_from_raw_damped(tr_ip, tr_ix, M_T1)
    del tr_ip, tr_ix; gc.collect()
    clf = LogisticRegression(C=4.5, max_iter=400, solver="lbfgs")
    clf.fit(X_tr, np.array(exp_y, dtype=np.int8), sample_weight=np.array(exp_w, dtype=np.float32))
    del X_tr; gc.collect()

    w_f = clf.coef_[0].astype(np.float32)
    b_f = float(clf.intercept_[0])
    scale = 127.0 / (float(np.max(np.abs(w_f))) + 1e-9)
    wq_t1 = np.clip(np.round(w_f * scale), -127, 127).astype(np.int8)
    for sw in [b"are", b"is", b"am", b"was", b"were", b"you", b"they", b"them", b"he", b"she", b"we",
               b"dey", b"na", b"wey", b"the", b"and", b"for", b"that", b"this"]:
        sidx = v6.fx_hash_fast(sw, 1) >> shift_t1
        if wq_t1[sidx] > 0:
            wq_t1[sidx] = 0
    bq_t1 = float(b_f * scale)

    va_ip, va_ix = v6.extract_raw_csr_arrays_v6(va_texts, BITS_T1, use_scunthorpe_mask=True)
    sc_va = v6.score_damped(va_ip, va_ix, M_T1, wq_t1, bq_t1)
    best_macro, best_sh = -1.0, 0.0
    for sh in np.linspace(-10.0, 10.0, 41):
        preds = (sc_va + sh > 0.0).astype(np.int8)
        per_l = [
            0.5 * (float(np.mean(preds[np.array(va_langs) == lg][np.array(va_y)[np.array(va_langs) == lg] == 1] == 1))
                   + float(np.mean(preds[np.array(va_langs) == lg][np.array(va_y)[np.array(va_langs) == lg] == 0] == 0)))
            for lg in sorted(set(va_langs))
        ]
        m = float(np.mean(per_l))
        if m > best_macro:
            best_macro, best_sh = m, float(sh)
    final_bias = float(bq_t1 + best_sh)
    print(f"[Distill] Soft-Distilled Pure-Rust Tier 1 (4 MB) Val Macro20 = {100*best_macro:.2f}%")

    w_out = release_dir / "weights"
    w_out.mkdir(parents=True, exist_ok=True)
    t1_path = w_out / "tier1_20lang_4m.bin"
    with open(t1_path, "wb") as f:
        f.write(struct.pack("<IIf", BITS_T1, M_T1, final_bias))
        f.write(wq_t1.tobytes())

    # Stage 7: Frozen 20-Lang Test Benchmark & Release Bundle
    te = pq.read_table(clean_dir / "corpus_test.parquet")
    te_texts, te_langs, te_y = te["text"].to_pylist(), te["lang"].to_pylist(), np.array(te["toxic"].to_pylist(), dtype=np.int8)
    te_ip, te_ix = v6.extract_raw_csr_arrays_v6(te_texts, BITS_T1, use_scunthorpe_mask=True)
    t1_logit = v6.score_damped(te_ip, te_ix, M_T1, wq_t1, final_bias) / 14.0
    t1_prob = 1.0 / (1.0 + np.exp(-np.clip(t1_logit, -20, 20)))

    student_gpu = AutoModelForSequenceClassification.from_pretrained(student_dir).cuda().eval()
    t2_prob = predict_probs(student_gpu, student_tok, te_texts)
    del student_gpu; torch.cuda.empty_cache()

    uncertain = (t1_logit > -1.7) & (t1_logit < 2.0)
    casc_prob = np.where(uncertain, 0.35 * t1_prob + 0.65 * t2_prob, t1_prob)

    def _report(name, probs):
        preds = (probs >= 0.5).astype(np.int8)
        per_l = {}
        for lg in sorted(set(te_langs)):
            idx = [i for i, x in enumerate(te_langs) if x == lg]
            yt, yp = te_y[idx], preds[idx]
            per_l[lg] = 0.5 * (float(np.mean(yp[yt == 1] == 1)) + float(np.mean(yp[yt == 0] == 0)))
        macro20 = float(np.mean(list(per_l.values())))
        afr5 = float(np.mean([per_l[l] for l in ("pcm", "yor", "ibo", "hau", "swa")]))
        print(f"=== {name} ===")
        print(f"  20-Lang Macro: {100*macro20:.2f}% | 5-African: {100*afr5:.2f}% | "
              f"pcm: {100*per_l['pcm']:.2f}% | en: {100*per_l['en']:.2f}% | "
              f"zh: {100*per_l['zh']:.2f}% | ar: {100*per_l['ar']:.2f}%")
        return {"macro20": macro20, "afr5": afr5, "per_lang": per_l}

    summary = {
        "mode": cfg.mode,
        "gpu": gpu["gpu_name"],
        "escalation_rate": float(np.mean(uncertain)),
        "v7_rust_tier1_4m": _report("v7 Pure Rust Tier 1 (4 MB, 0 ONNX)", t1_prob),
        "v7_mmbert_small_only": _report("v7 Standalone mmBERT-small (140M)", t2_prob),
        "v7_unified_cascade": _report(f"v7 Unified 3-Tier Cascade (esc={100*np.mean(uncertain):.1f}%)", casc_prob),
    }
    res_json = release_dir / "v7_results.json"
    res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    zip_path = Path(shutil.make_archive(str(cfg.work_dir / "lofaniti_v7_release_bundle"), "zip", str(release_dir)))
    summary["bundle_zip"] = str(zip_path)
    print(f"\n[Done] Packaged release bundle on Drive: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    return summary
