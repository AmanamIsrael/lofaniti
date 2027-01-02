<h1 align="center">lofaniti</h1>

<p align="center">
  Finds profanity and abuse in chat messages, on your own CPU, in microseconds.<br>
  Built for Nigerian Pidgin first, with English and 18 other languages.
</p>

<p align="center">
  <img src="docs/images/playground.png" width="640" alt="The lofaniti playground with six messages. Two are blocked, one is flagged and three are allowed.">
</p>

## Why lofaniti

- **It knows Nigerian chat.** It blocks `thunder fire your papa` and `4sh@wo`. It allows `no wahala`, `sapa` and `Niger State`.
- **It sees through disguises.** `f u c k`, `f***`, `sh1t`, `fu𝐜k`, Cyrillic lookalikes, invisible characters, stretched words and spelling by ear (`sok ma dik`) all count.
- **It leaves ordinary messages alone.** It blocks 0.05% of everyday requests in 13 languages, and 0.05% of African news headlines.
- **It is fast.** A short Pidgin message takes about 2 µs on one core of an Apple M3 Pro, and multi-threaded throughput exceeds 3.5M messages/sec. A 64 KB message takes less than 10 ms.
- **It is small and private.** The word lists and the model are 2.1 MB, inside the binary. Messages never leave your machine.

## What it does

Each message gets one action:

| Action | What to do |
|---|---|
| `allow` | Deliver it. |
| `flag` | It is doubtful. Blur it, warn, or ask a person. |
| `block` | Reject it. |

These are real verdicts with the default settings:

| Language | Message | Action | Decided by |
|---|---|---|---|
| Pidgin | `How far my guy, no wahala, I dey go Lekki go chop jollof.` | allow | model |
| Pidgin | `thunder fire your papa, you be useless ashawo` | block | list: phrase |
| Pidgin | `4sh@wo girl comot here, 0l0sh1 pikin` | block | list: obfuscation |
| English | `Flooding in Niger State affected 200,000 people` | allow | model |
| English | `shrimp cocktail and shiitake mushrooms in Scunthorpe` | allow | model |
| English | `Please kill the background process before restarting the worker.` | allow | model |
| English | `you are a fuсking sh1t head` (Cyrillic `с`) | block | list: word |
| English | `f u c k you and your s.h.i.t` | block | list: obfuscation |
| English | `He called me a bitch at work` | flag | list: word |
| Arabic | `صباح الخير، الاجتماع اليوم الساعة العاشرة.` | allow | model |
| Arabic | `انت حقير ووسخ وكلب ابن كلب` | block | model |
| Japanese | `ありがとうございます、とても助かりました。` | allow | model |
| Japanese | `死ねクソ野郎、消えろゴミ` | block | list: word |
| Russian | `Спасибо большое за помощь с проектом!` | allow | model |
| Russian | `Заткнись тупой урод и мразь` | block | list: word |

You can use it as an HTTP server, a Rust crate, a C library or a command-line tool.

## Install

### HTTP server

1. Start it with Docker:
   ```bash
   docker compose up -d
   ```
2. Check a message:
   ```bash
   curl -s http://localhost:8088/v1/check -d '{"text": "How far my guy, no wahala!"}'
   ```
3. Open <http://localhost:8088/> to try your own messages.

[docs/API.md](docs/API.md) has every path, field, error and limit. [docs/AGENTS.md](docs/AGENTS.md) shows how to guard an LLM.

### Rust

```toml
[dependencies]
lofaniti = { git = "https://github.com/AmanamIsrael/lofaniti" }
# Optional: enable `features = ["serde"]` to serialize `Verdict` and `Config`.
# Disable default features (`default-features = false`) to load weights from disk via `Moderator::from_dir`.
```

```rust
use lofaniti::{Action, Moderator};

let moderator = Moderator::embedded()?;
let verdict = moderator.check("thunder fire your papa");
assert_eq!(verdict.action, Action::Block);
```

Make one `Moderator` and share it between threads.

### C, Go, Python and others

Build `liblofaniti` and use the header [crates/lofaniti-ffi/include/lofaniti.h](crates/lofaniti-ffi/include/lofaniti.h):

```bash
cargo build --release -p lofaniti-ffi
```

The C API supports presets (`lofaniti_new`), custom thresholds and allow/blocklists (`lofaniti_new_with_config`), external weight directories (`lofaniti_new_from_dir`), and zero-allocation checks with optional matched-term retrieval (`lofaniti_check`, `lofaniti_check_with_matched`).

Prebuilt release binaries and multi-arch Docker images (`ghcr.io/amanamisrael/lofaniti`) are built by [`.github/workflows/release.yml`](.github/workflows/release.yml) on version tags.

## Make it yours

Choose a preset:

| Preset | For | Swearing that is not aimed at anyone |
|---|---|---|
| `strict` | Children, classrooms, brands | blocks |
| `balanced` (default) | Social, gaming and messaging apps | blocks |
| `permissive` | Adult communities | flags |

Add your own words and phrases:

```rust
use lofaniti::{Config, Moderator, PolicyPreset};

let mut config = Config::from_preset(PolicyPreset::Permissive);
config.extra_allowlist.insert("headshot".into());
config.extra_blocklist.push("rival brand".into());
let moderator = Moderator::embedded_with_config(config)?;
```

For the server, set `LOFANITI_PRESET`, `LOFANITI_ALLOWLIST` and `LOFANITI_BLOCKLIST`.

## Accuracy

Measured with the `balanced` preset on test data that the model never saw. [baselines/v8_results.json](baselines/v8_results.json) has the result for each language and the 11-language Multi-HateCheck suite.

| Test | Result |
|---|---|
| Abusive messages, mean of 20 languages | 63.9% blocked, 78.5% blocked or flagged (0.904 AUC) |
| Clean messages from the same hard datasets | 4.8% blocked, 11.4% blocked or flagged |
| Nigerian Pidgin: abusive / clean messages | 57.2% / 10.8% blocked (0.821 AUC) |
| English comments (Jigsaw): abusive / clean | 81.6% / 2.9% blocked |
| Ordinary encyclopedia sentences, 18 languages | 0.38% blocked |
| Positive and neutral Pidgin tweets | 3.5% blocked |
| African news headlines, 7 languages | 0.05% blocked |
| One abusive message hidden in 1 KB of clean text | 47.6% blocked (1.0% without it) |

## Known limits

- **It misses about one abusive message in five.** Use `flag` and user reports as well. Do not use it as your only protection.
- **Threats and hate without rude words are hard.** It blocks 37% of the direct threats in HateCheck, and 7% of the implied insults.
- **It cannot always tell a quote from an attack.** `He called me a ...` flags. Longer replies that quote abuse in order to criticise it often block.
- **Languages differ.** English, French and Russian are the best. Chinese, Hinglish and Pidgin are the weakest.
- **Abuse can hide in long text.** See the last line of the table above.
- **It does not find** spam, scams, private data, or people who need help.
- **Some names block**, when they are also rude words.

## Build from source

You need a current stable Rust.

```bash
cargo build --release --workspace

./target/release/lofaniti check "thunder fire your papa"   # one verdict as JSON
./target/release/lofaniti bench                            # speed on your CPU
./target/release/lofaniti-server                           # http://127.0.0.1:8088
```

To change a word list, edit `dictionaries/` and run `python3 scripts/build_terms.py`.

To train the model again:

```bash
pip install numpy==2.6.0 scipy==1.18.1 pyarrow==21.0.0
python3 scripts/fetch_data.py          # download the datasets
python3 scripts/build_clean_corpus.py  # remove duplicates, make the splits
cargo build --release -p lofaniti-cli  # the engine makes the features
python3 scripts/train.py --out crates/lofaniti/weights
python3 bench/bench.py --split dev     # use `test` only for a final result
```

`train.py` takes random single words from `/usr/share/dict/words`, so the weights differ a little between systems.

## Layout

```
crates/lofaniti         the engine, its weights and its tests
crates/lofaniti-server  the HTTP server and the playground
crates/lofaniti-ffi     the C library and header
crates/lofaniti-cli     the command-line tool
dictionaries            word lists, reviewed by hand
training                hand-written training examples
scripts                 data, word table and training
bench                   the benchmark
baselines               results of each version
```

## Tests

```bash
cargo test --workspace
```

- `crates/lofaniti/tests/engine`: word lists, disguises, settings, hostile input, and error budgets on `tests/scenarios`. A change that blocks more ordinary messages fails.
- `crates/lofaniti-server/tests/http`: starts the real server and sends it good, broken and very large requests.
- `crates/lofaniti-ffi/tests/smoke.c`: compiles and links against `liblofaniti.a` and `lofaniti.h`.

## Engine notes

A message goes through these steps:

1. **Normalize** (`normalize.rs`). Remove accents, styled letters, lookalikes and invisible characters. Decode numeric HTML entities, split CamelCase hashtags, and read `sh1t` as `shit`.
2. **Tier 0** (`tier0.rs`, `phonetic.rs`). Look for listed words and phrases, and for disguised ones. `GUARDS` names benign contexts where a listed term is harmless, and opaque hex colors and random URL IDs are skipped.
3. **Tier 1** (`tier1.rs`). A linear model with 2.1 million signed-square-root 8-bit weights scores words, word pairs and char-aligned within-word n-grams (3 to 5 characters for Latin, 2 to 5 for other spaced scripts, 1 to 3 for Chinese, Japanese, Thai and Korean). In a long message it scores overlapping 192-character windows, plus tighter 128- and 96-character windows on longer text, and keeps the worst one.

The training script gets its features from the engine, so training and production cannot differ.

## Credits

Training data: [TextDetox](https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset) (OpenRAIL++), [AfriHate](https://huggingface.co/datasets/afrihate/afrihate) (Apache-2.0), Jigsaw (CC0), [MASSIVE](https://huggingface.co/datasets/mteb/amazon_massive_intent) (Apache-2.0), [MasakhaNEWS](https://huggingface.co/datasets/masakhane/masakhanews) (AFL-3.0) and [Tatoeba](https://tatoeba.org) (CC BY 2.0).

Evaluation only: [SIB-200](https://huggingface.co/datasets/Davlan/sib200) (CC BY-SA 4.0), [AfriSenti](https://huggingface.co/datasets/masakhane/afrisenti) (CC BY-NC-SA 2.0) and [HateCheck](https://huggingface.co/datasets/Paul/hatecheck) (CC BY 4.0).

The word lists started from LDNOOBW (CC BY 4.0), dsojevic/profanity-list (MIT) and Surge AI.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), as you choose.
