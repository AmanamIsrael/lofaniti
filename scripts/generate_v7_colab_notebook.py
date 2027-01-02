#!/usr/bin/env python3
"""Generate the thin 3-cell Colab branch launcher notebook (Git branch pull + Google Drive output)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "01_Lofaniti_v7_mmBERT_Distill_ColabA100.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


cells = [
    md(
        """# Lofaniti v7 Training Suite — Thin Colab Branch Launcher

**Zero manual Drive uploads.** Clones directly from your `lofaniti` GitHub branch, rebuilds the deterministic clean 20-language corpus from HuggingFace on Colab (~20s), saves resumable checkpoints + the final bundle directly to **Google Drive**, and runs `scripts/v7_train_suite.py` with auto GPU scaling (**T4 / L4 / A100**):

- **Unified Tier 2 Student:** `jhu-clsp/mmBERT-small` (140M, 1,800+ langs → ~135 MB INT8 ONNX, 15–30 ms CPU, fixes DistilBERT's African collapse)
- **Optional Teacher Ensemble (`MODE = "full"`):** `jhu-clsp/mmBERT-base` (300M) + `Davlan/afro-xlmr-large-76L` (560M) + Cleanlab 3-fold noise downweighting
- **Soft-Distilled Pure-Rust Tier 1:** `weights/tier1_20lang_4m.bin` (`4 MB` `2^22` int8, 0 µs latency penalty)

### Optional Colab Secrets (Left Sidebar Key Icon — never paste tokens in cells)
- `GITHUB_TOKEN` *(only needed if `AmanamIsrael/lofaniti` is private; omit if public)*
- `HF_TOKEN` *(optional: faster HuggingFace Hub downloads)*
"""
    ),
    code(
        """from pathlib import Path

# 1. Branch & Run Config
GITHUB_REPO = "AmanamIsrael/lofaniti"
GITHUB_BRANCH = "feat/v6-v7-upgrade"
MODE = "fast"                   # "fast" (~40m A100 / ~1.5h L4 / ~3h T4) or "full" (~1.8h A100 / ~4.8h L4)
RESUME = True                   # Resumes Cleanlab / Teachers / Student from Drive checkpoints if disconnected

# 2. Google Drive Output (Zero manual upload needed — Drive ONLY saves checkpoints & final zip!)
USE_DRIVE = True
DRIVE_WORK_DIR = Path("/content/drive/MyDrive/lofaniti-v7-work")
"""
    ),
    code(
        """import importlib.util
import os
import subprocess
import sys

def _secret(*names, default=""):
    try:
        from google.colab import userdata
    except Exception:
        userdata = None
    if userdata is not None:
        for n in names:
            try:
                v = userdata.get(n)
                if v and str(v).strip():
                    return str(v).strip()
            except Exception:
                pass
    for n in names:
        v = os.environ.get(n, "").strip()
        if v:
            return v
    return default

# Set optional HF_TOKEN for faster HuggingFace downloads
hf_tok = _secret("HF_TOKEN")
if hf_tok:
    os.environ["HF_TOKEN"] = hf_tok

# 1. Install minimal dependencies if missing
required_pkgs = [
    ("transformers", "transformers>=4.49.0"),
    ("datasets", "datasets>=3.0.0"),
    ("accelerate", "accelerate>=1.2.0"),
    ("huggingface_hub", "huggingface_hub>=0.27.0"),
    ("onnxruntime", "onnxruntime>=1.20.0"),
    ("onnx", "onnx>=1.17.0"),
    ("cleanlab", "cleanlab>=2.7.0"),
    ("sklearn", "scikit-learn>=1.5.0"),
    ("pyarrow", "pyarrow>=17.0.0"),
    ("scipy", "scipy>=1.14.0"),
]
missing = [spec for mod, spec in required_pkgs if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *missing], check=True)

# 2. Clone or update directly from GitHub branch (no Drive code upload!)
REPO_DIR = Path("/content/lofaniti")
gh_tok = _secret("GITHUB_TOKEN", "GH_TOKEN")
remote_url = (
    f"https://x-access-token:{gh_tok}@github.com/{GITHUB_REPO}.git"
    if gh_tok else f"https://github.com/{GITHUB_REPO}.git"
)

if (REPO_DIR / ".git").exists():
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", "origin", GITHUB_BRANCH], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-B", GITHUB_BRANCH, "FETCH_HEAD"], check=True)
else:
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", GITHUB_BRANCH, remote_url, str(REPO_DIR)],
        check=True,
    )

rev = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"Checked out {GITHUB_REPO}@{GITHUB_BRANCH} ({rev}) -> {REPO_DIR}")
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# 3. Mount Google Drive for persistent checkpoints & final release bundle
WORK_DIR = Path("/content/lofaniti-v7-work")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_WORK_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR = DRIVE_WORK_DIR
    print(f"Checkpoints & final bundle will save to Google Drive: {WORK_DIR}")
"""
    ),
    code(
        """from scripts.v7_train_suite import V7Config, run_v7_training_suite

cfg = V7Config(
    repo_dir=REPO_DIR,
    work_dir=WORK_DIR,
    mode=MODE,
    resume=RESUME,
)
summary = run_v7_training_suite(cfg)

print("\\nBundle saved on Google Drive:", summary["bundle_zip"])
print("\\nNext step locally:")
print("  unzip -o lofaniti_v7_release_bundle.zip -d /path/to/lofaniti/")
print("  RUSTFLAGS='-C target-cpu=native' cargo build --release --workspace --features onnx")
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "colab": {"include_colab_link": True, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote Drive-only Colab launcher {NB_PATH} ({len(cells)} cells, {NB_PATH.stat().st_size:,} bytes)")
