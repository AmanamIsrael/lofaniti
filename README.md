# lofaniti

**Sub-microsecond to microsecond multilingual profanity & toxicity moderation in Rust** — built for high-volume chat infrastructure, with native **Nigerian Pidgin (`pcm`)** and **20-language** support.

## Why lofaniti?

- **Nanoseconds to microseconds on CPU:** `322 ns` P50 (English), `566 ns` P50 (Nigerian Pidgin), **451,900+ req/s** on 4 threads — zero heap allocations on the hot path.
- **Zero runtime dependencies by default:** `1.05 MB` embedded binary weights (Tier 0 + Tier 1), `Send + Sync`, works as a Rust crate, C-ABI `.so`, CLI, or HTTP server.
- **Built for real chat evasion & false positives:** Handles leetspeak, Cyrillic/Greek homoglyphs, zero-width chars, repeat stretching, spaced letters, buried swears in long messages (**100% dilution recall**), Scunthorpe traps (**3.3% FPR**), and everyday Nigerian Pidgin / identity mentions (**0.0% FPR**).
- **Optional Tier 2 ONNX cascade (`--features onnx`):** Escalates only the uncertain global-language margin to INT8 `DistilBERT-Multilingual`, routed by an 8 KB language-group detector (`98%` accuracy) so African languages and Pidgin never degrade.

## Live Examples (Pure Rust Tier 0+1, Zero ONNX)

| Language | Input | Action | Score | Tier |
|---|---|---|---:|---|
| **Nigerian Pidgin (`pcm`)** | `How far my guy, no wahala, I dey go Lekki chop jollof.` | `allow` | `0.20` | `tier1_multilingual` |
| **Nigerian Pidgin (`pcm`)** | `thunder fire your papa, you be useless ashawo` | `block` | `0.99` | `tier0_phrase` |
| **English (`en`)** *(Scunthorpe)* | `The assistant ordered a shrimp cocktail in Scunthorpe.` | `allow` | `0.09` | `tier1_multilingual` |
| **English (`en`)** *(Cyrillic `с` + leet)* | `you are a fuсking sh1t head` | `block` | `0.99` | `tier0_word` |
| **Arabic (`ar`, RTL)** | `مرحبا كيف حالك اليوم يا صديقي` | `allow` | `0.19` | `tier1_multilingual` |
| **Arabic (`ar`, RTL)** | `اخرس يا غبي يا كلب` | `block` | `0.93` | `tier1_multilingual` |
| **Japanese (`ja`, no spaces)** | `おはようございます、今日の会議は10時からです。` | `allow` | `0.28` | `tier1_multilingual` |
| **Japanese (`ja`, no spaces)** | `死ねクソ野郎、消えろゴミ` | `block` | `0.94` | `tier1_multilingual` |
| **Russian (`ru`, Cyrillic)** | `Доброе утро! Как прошли твои выходные?` | `allow` | `0.16` | `tier1_multilingual` |
| **Russian (`ru`, Cyrillic)** | `Ты полный идиот и пошёл нахуй` | `block` | `1.00` | `tier1_multilingual` |

## Architecture

| Tier | Footprint | Typical Latency | Role |
|---|---:|---:|---|
| **Tier 0** | 19 KB | `320 ns – 1.3 µs` | Normalizer + 16-bit XOR filters + O(1) phrase index + 4 KB anti-dilution `Token-Max` |
| **Tier 1** | 1.03 MB | `1.8 – 10 µs` | 20-lang Scunthorpe-masked UTF-8 Byte(3–6)+Word(1–2) Int8 + 8 KB African/Pidgin router |
| **Tier 2** *(opt-in)* | 130 MB | `6 – 18 ms` *(uncertain only)* | INT8 `DistilBERT-Multilingual` ONNX on normalized text, blended with Tier 1 |

**20 benchmarked languages:** `en`, `pcm` (Nigerian Pidgin), `yor`, `ibo`, `hau`, `swa`, `am`, `es`, `fr`, `de`, `it`, `ru`, `uk`, `tt`, `ar`, `he`, `hi`, `hin`, `zh`, `ja` (+ 25-language audited dictionaries).

## Benchmarks (v3, Intel i3-4160T)

| Metric | Pure Rust (Tier 0+1) | 3-Tier Cascade | Standalone DistilBERT INT8 |
|---|---:|---:|---:|
| **20-Lang Macro BalAcc** | 81.7% *(Rust: 81.6%)* | **85.8%** | 81.5% |
| **Nigerian Pidgin (`pcm`)** | 74.8% | **80.0%** | 70.0% |
| **5-African Macro** | **80.3%** | 78.9% | 57.8% |
| **Jigsaw BalAcc / Clean FPR** | **94.1%** / 5.0% | 94.1% / **4.1%** | 82.3% / 6.3% |
| **Dilution / Obfuscation Recall** | **100%** / **96.7%** | **100%** / **96.7%** | 0% / 63.3% |
| **Scunthorpe / Benign-Trigger FPR** | **0.0%** / **6.7%** | 10.0% / 13.3% | 33.3% / 40.0% |
| **Benign Pidgin / Identity FPR** | **0.0%** / **0.0%** | **0.0%** / **0.0%** | 30.0% / 0.0% |

Full per-language baselines live in [`baselines/`](baselines/).

## Quickstart

### Rust
```rust
use lofaniti::{Config, Moderator, PolicyPreset};

let moderator = Moderator::embedded()?;
let v = moderator.check("How far my guy, no wahala at all!");
assert!(!v.is_profane);

let mut cfg = Config::from_preset(PolicyPreset::Strict);
cfg.extra_allowlist.insert("headshot".into());
let custom = Moderator::embedded_with_config(cfg)?;
```

### Build CLI, Server & C-ABI Library
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --workspace

# CLI & benchmark
./target/release/lofaniti check "thunder fire your papa"
./target/release/lofaniti bench

# HTTP microservice (POST /v1/check, GET /health, GET /metrics)
LOFANITI_ADDR=0.0.0.0:8088 ./target/release/lofaniti-server
```

C / Go / Python / Node bindings use `target/release/liblofaniti.so` with [`crates/lofaniti-ffi/include/lofaniti.h`](crates/lofaniti-ffi/include/lofaniti.h).

## Workspace Layout

- `crates/lofaniti` — core moderation engine (`embed-weights` default, optional `onnx`)
- `crates/lofaniti-cli` — CLI checker, latency bench & 20-language evaluator
- `crates/lofaniti-ffi` — C-ABI `cdylib`/`staticlib` + header
- `crates/lofaniti-server` — zero-dependency multi-threaded HTTP/JSON server
- `dictionaries/` — audited `en`, `pcm` (Nigerian Pidgin), `multilingual`, and `allowlist` JSONs
- `scripts/` & `bench/` — reproducible dataset cleaning, training, and regression suite

## License

MIT OR Apache-2.0
