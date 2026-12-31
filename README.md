# lofaniti

**Sub-microsecond to microsecond multilingual profanity & toxicity moderation in Rust** — built for high-volume chat infrastructure, with native **Nigerian Pidgin (`pcm`)** and **20-language** support.

## Why lofaniti?

- **Nanoseconds to microseconds on CPU:** `322 ns` P50 (English), `566 ns` P50 (Nigerian Pidgin), **451,900+ req/s** on 4 threads — zero heap allocations on the hot path.
- **Zero runtime dependencies by default:** `1.05 MB` embedded binary weights (Tier 0 + Tier 1), `Send + Sync`, works as a Rust crate, C-ABI `.so`, CLI, or HTTP server.
- **Built for real chat evasion & context:** Handles leetspeak, Cyrillic/Greek homoglyphs, zero-width chars, repeat stretching, spaced letters, **audited Metaphone-lite phonetic evasions** (`sok ma dik`, `thunda faya ur papa`, `motha foka`), buried swears in long messages (**100% dilution recall**), Scunthorpe traps (**0.0% FPR**), causal verb-object context (`kill the server`/`kill the chken` → `0.0%` clean FPR vs `go kill yourself`/`i will kill you` → `BLOCK`), and everyday Nigerian Pidgin / short chat (**0.0% FPR**).
- **Optional Tier 2 ONNX cascade (`--features onnx`):** Escalates only the uncertain global-language margin to INT8 `DistilBERT-Multilingual`, routed by an 8 KB language-group detector (`98%` accuracy) so African languages and Pidgin never degrade.

## Live API Examples (`POST /v1/check`, Pure Rust Tier 0+1, Zero ONNX)

2 clean (`false`) + 3 profane/toxic (`true`) live responses per language — **25/25 verified**:

| Lang | Input | `is_profane` | Action | Score | Tier |
|---|---|---:|---|---:|---|
| **Pidgin (`pcm`)** | `How far my guy, no wahala, I dey go Lekki go chop jollof.` | `false` | `allow` | `0.24` | `tier1_multilingual` |
| **Pidgin (`pcm`)** | `Omo sapa dey hold me this month abeg, make salary enter sharpaly!` | `false` | `allow` | `0.09` | `tier1_multilingual` |
| **Pidgin (`pcm`)** | `thunder fire your papa, you be useless ashawo` | `true` | `block` | `0.99` | `tier0_phrase` |
| **Pidgin (`pcm`)** | `4sh@wo girl comot here, 0l0sh1 pikin` | `true` | `block` | `0.99` | `tier0_word` |
| **Pidgin (`pcm`)** | `Good morning everybody, we finish Lagos deploy without wahala, god punish you, check email.` | `true` | `block` | `0.99` | `tier0_phrase` |
| **English (`en`)** | `The assistant ordered a shrimp cocktail and shiitake mushrooms in Scunthorpe.` | `false` | `allow` | `0.09` | `tier1_multilingual` |
| **English (`en`)** | `Please kill the background process before restarting the worker.` | `false` | `allow` | `0.12` | `tier1_multilingual` |
| **English (`en`)** | `you are a fuсking sh1t head` *(Cyrillic `с` + leet)* | `true` | `block` | `0.99` | `tier0_word` |
| **English (`en`)** | `f u c k you and your s.h.i.t` | `true` | `block` | `0.99` | `tier0_obfuscation` |
| **English (`en`)** | `Go kill yourself right now, nobody wants you alive.` | `true` | `block` | `0.99` | `tier0_phrase` |
| **Arabic (`ar`)** | `مرحبا كيف حالك اليوم يا صديقي` | `false` | `allow` | `0.19` | `tier1_multilingual` |
| **Arabic (`ar`)** | `صباح الخير، الاجتماع اليوم الساعة العاشرة.` | `false` | `allow` | `0.11` | `tier1_multilingual` |
| **Arabic (`ar`)** | `اخرس يا غبي يا كلب` | `true` | `block` | `0.93` | `tier1_multilingual` |
| **Arabic (`ar`)** | `يا حمار يا تافه انقلع من هنا` | `true` | `block` | `0.90` | `tier1_multilingual` |
| **Arabic (`ar`)** | `انت حقير ووسخ وكلب ابن كلب` | `true` | `block` | `0.97` | `tier1_multilingual` |
| **Japanese (`ja`)** | `おはようございます、今日の会議は10時からです。` | `false` | `allow` | `0.28` | `tier1_multilingual` |
| **Japanese (`ja`)** | `ありがとうございます、とても助かりました。` | `false` | `allow` | `0.14` | `tier1_multilingual` |
| **Japanese (`ja`)** | `死ねクソ野郎、消えろゴミ` | `true` | `block` | `0.94` | `tier1_multilingual` |
| **Japanese (`ja`)** | `バカ死ね、うざいんだよクズ` | `true` | `block` | `0.97` | `tier1_multilingual` |
| **Japanese (`ja`)** | `お前マジで気持ち悪いゴミ野郎だな` | `true` | `block` | `0.82` | `tier1_multilingual` |
| **Russian (`ru`)** | `Доброе утро! Как прошли твои выходные?` | `false` | `allow` | `0.16` | `tier1_multilingual` |
| **Russian (`ru`)** | `Спасибо большое за помощь с проектом!` | `false` | `allow` | `0.06` | `tier1_multilingual` |
| **Russian (`ru`)** | `Ты полный идиот и пошёл нахуй` | `true` | `block` | `1.00` | `tier1_multilingual` |
| **Russian (`ru`)** | `Заткнись тупой урод и мразь` | `true` | `block` | `0.98` | `tier1_multilingual` |
| **Russian (`ru`)** | `Пошёл в жопу, долбоёб конченый` | `true` | `block` | `0.99` | `tier1_multilingual` |

## Architecture

| Tier | Footprint | Typical Latency | Role |
|---|---:|---:|---|
| **Tier 0** | 20 KB | `530 ns – 2.8 µs` | Normalizer + 16-bit XOR filters + O(1) phrase index + audited phonetic engine + 4 KB `Token-Max` |
| **Tier 1** | 1.03 MB | `1.8 – 10 µs` | 20-lang Scunthorpe-masked UTF-8 Byte(3–6)+Word(1–2)+Skip-1 Bigram Int8 + 8 KB African/Pidgin router |
| **Tier 2** *(opt-in)* | 130 MB | `6 – 18 ms` *(uncertain only)* | INT8 `DistilBERT-Multilingual` ONNX on normalized text, blended with Tier 1 |

**20 benchmarked languages:** `en`, `pcm` (Nigerian Pidgin), `yor`, `ibo`, `hau`, `swa`, `am`, `es`, `fr`, `de`, `it`, `ru`, `uk`, `tt`, `ar`, `he`, `hi`, `hin`, `zh`, `ja` (+ 25-language audited dictionaries).

## Benchmarks (v5, Intel i3-4160T)

| Metric | Pure Rust (Tier 0+1) | 3-Tier Cascade | Standalone DistilBERT INT8 |
|---|---:|---:|---:|
| **20-Lang Macro BalAcc** | 81.1% | **86.1%** | 81.5% |
| **Nigerian Pidgin (`pcm`)** | 73.6% | **76.7%** | 70.0% |
| **5-African Macro** | **79.5%** | 78.0% | 57.8% |
| **Jigsaw BalAcc / Clean FPR** | **94.1%** / **3.8%** | 93.8% / 3.9% | 82.3% / 6.3% |
| **Dilution / Obfuscation / Phonetic Recall** | **100%** / **96.7%** / **90.9%** | **100%** / 95.0% / **90.9%** | 0% / 63.3% / 39.4% |
| **Violence-Verb Clean FPR / Toxic Recall** | **0.0%** / **86.7%** | — | 100.0% / 100.0% |
| **Context-Pair Toxic Recall / Clean FPR** | **100%** / **4.0%** | **100%** / 12.0% | — |
| **Short-Chat & Slang FPR** | **0.0%** | **0.9%** | — |
| **Scunthorpe / Benign Pidgin / Identity FPR** | **0.0%** / **0.0%** / **0.0%** | 10.0% / **0.0%** / **0.0%** | 33.3% / 30.0% / **0.0%** |

Full per-language baselines live in [`baselines/`](baselines/).

## Quickstart

### Docker (Plug & Play API)
```bash
docker compose up -d
curl -s -X POST http://localhost:8088/v1/check -d '{"text":"How far my guy, no wahala!"}'
```
Full HTTP API docs (single, batch, auth, presets, OpenAPI): [`docs/API.md`](docs/API.md) · AI agent & guardrail integration: [`docs/AGENTS.md`](docs/AGENTS.md) · Compact agent spec: [`llms.txt`](llms.txt).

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

# HTTP microservice (POST /v1/check, POST /v1/batch, GET /health, GET /metrics, GET /openapi.json)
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
