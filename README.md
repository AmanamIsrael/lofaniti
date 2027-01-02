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
- **It leaves ordinary messages alone.** It blocks 0.05% of everyday requests in 13 languages, and 0.15% of African news headlines.
- **It is fast.** A short Pidgin message takes about 2 µs on one core of an Apple M3 Pro, and multi-threaded throughput exceeds 4M messages/sec. A 64 KB message takes less than 10 ms.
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

Measured with the `balanced` preset on test data that the model never saw. [baselines/v7_results.json](baselines/v7_results.json) has the result for each language.

| Test | Result |
|---|---|
| Abusive messages, mean of 20 languages | 64.0% blocked, 78.0% blocked or flagged |
| Clean messages from the same hard datasets | 4.7% blocked, 11.2% blocked or flagged |
| Nigerian Pidgin: abusive / clean messages | 57.9% / 10.5% blocked (0.821 AUC) |
| English comments (Jigsaw): abusive / clean | 82.2% / 2.7% blocked |
| Ordinary encyclopedia sentences, 18 languages | 0.5% blocked |
| Positive and neutral Pidgin tweets | 3.8% blocked |
| One abusive message hidden in 1 KB of clean text | 46.7% blocked (0.8% without it) |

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
crates/lofaniti-ffi     the C library
crates/lofaniti-cli     the command-line tool
dictionaries            word lists, reviewed by hand
training                hand-written training examples
scripts                 data, word table and training
bench                   the benchmark
baselines               results of each version
```

`weights/` and the `hillclimb_v1` to `v5` scripts belong to older versions. The engine does not read them.

## Tests

```bash
cargo test --workspace
```

- `crates/lofaniti/tests/engine`: word lists, disguises, settings, hostile input, and error budgets on `tests/scenarios`. A change that blocks more ordinary messages fails.
- `crates/lofaniti-server/tests/http`: starts the real server and sends it good, broken and very large requests.

## Engine notes

A message goes through these steps:

1. **Normalize** (`normalize.rs`). Remove accents, styled letters, lookalikes and invisible characters. Read `sh1t` as `shit`.
2. **Tier 0** (`tier0.rs`, `phonetic.rs`). Look for listed words and phrases, and for disguised ones. `GUARDS` names the contexts in which a listed term is harmless, such as `faggots and peas`.
3. **Tier 1** (`tier1.rs`). A linear model with 1 million 8-bit weights scores words, word pairs and groups of 3 to 6 bytes. In a long message it scores each window of 192 features and keeps the worst one.

The training script gets its features from the engine, so training and production cannot differ.

## Credits

Training data: [TextDetox](https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset) (OpenRAIL++), [AfriHate](https://huggingface.co/datasets/afrihate/afrihate) (Apache-2.0), Jigsaw (CC0), [MASSIVE](https://huggingface.co/datasets/mteb/amazon_massive_intent) (Apache-2.0), [MasakhaNEWS](https://huggingface.co/datasets/masakhane/masakhanews) (AFL-3.0) and [Tatoeba](https://tatoeba.org) (CC BY 2.0).

Evaluation only: [SIB-200](https://huggingface.co/datasets/Davlan/sib200) (CC BY-SA 4.0), [AfriSenti](https://huggingface.co/datasets/masakhane/afrisenti) (CC BY-NC-SA 2.0) and [HateCheck](https://huggingface.co/datasets/Paul/hatecheck) (CC BY 4.0).

The word lists started from LDNOOBW (CC BY 4.0), dsojevic/profanity-list (MIT) and Surge AI.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), as you choose.
