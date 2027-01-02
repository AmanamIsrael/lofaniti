# HTTP API

`lofaniti-server` judges chat messages over HTTP. It sends nothing to other services.

## Start

```bash
docker compose up -d
curl http://localhost:8088/health
```

Without Compose:

```bash
docker build -t lofaniti .
docker run -d --name lofaniti -p 8088:8088 -e LOFANITI_PRESET=balanced lofaniti
```

Without Docker:

```bash
cargo run --release -p lofaniti-server
```

Open <http://localhost:8088/> for a page where you can type messages and see the verdicts.

## Settings

The server reads these environment variables when it starts.

| Variable | Default | What it does |
|---|---|---|
| `LOFANITI_ADDR` | `127.0.0.1:8088`, and `0.0.0.0:8088` in Docker | Address and port |
| `LOFANITI_PRESET` | `balanced` | `strict`, `balanced` or `permissive` |
| `LOFANITI_ALLOWLIST` | empty | Words and phrases that never count against a message. Separate them with commas. |
| `LOFANITI_BLOCKLIST` | empty | Words and phrases that always block. Separate them with commas. |
| `LOFANITI_API_KEY` | empty | When set, `/v1/*` needs this key |

The server does not start if a setting is wrong. Examples are an unknown preset and a list entry without letters or digits.

Both lists ignore case, accents and common disguises. A blocklist term matches whole words: `cat` does not block `category`. Chinese, Japanese, Thai and Korean terms also match inside longer text, because these scripts do not separate words the same way. If a term is on both lists, it blocks.

### Presets

| Preset | Flags at | Blocks at | Swearing that is not aimed at anyone |
|---|---:|---:|---|
| `strict` | 0.30 | 0.45 | blocks |
| `balanced` | 0.45 | 0.68 | blocks |
| `permissive` | 0.65 | 0.85 | flags |

## `POST /v1/check`

Send one message, up to 64 KiB.

```bash
curl -s http://localhost:8088/v1/check \
  -H "Content-Type: application/json" \
  -d '{"text": "thunder fire your papa, you be useless ashawo"}'
```

```json
{
  "is_profane": true,
  "action": "block",
  "severity": "severe",
  "score": 0.99,
  "tier1_margin": 0.0,
  "tier": "tier0_phrase",
  "route": "global",
  "matched": "thunder fire your",
  "latency_ns": 4542
}
```

The server also accepts the message as a `text/plain` body. Explicit `text/plain` requests always moderate the full raw body, even when it starts with `{`.

## `POST /v1/batch`

Send up to 512 messages, up to 512 KiB in total. The results come back in the same order.

```bash
curl -s http://localhost:8088/v1/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["good morning", "thunder fire your papa"]}'
```

The answer has `results` (one verdict for each message), `count`, `blocked`, `flagged` and `total_latency_ns`. A plain array, `["...", "..."]`, also works.

## Verdict

| Field | Type | Meaning |
|---|---|---|
| `action` | `allow`, `flag` or `block` | What to do with the message. Use this field. |
| `is_profane` | boolean | `true` when `action` is `block` |
| `severity` | `none`, `mild`, `moderate` or `severe` | How bad it is, for logs and strikes |
| `score` | 0 to 1 | How sure the engine is. Word lists give `0.99`. |
| `tier1_margin` | number | The raw score of the model. `0` when a word list decided. |
| `tier` | string | What decided: `tier0_word`, `tier0_phrase`, `tier0_obfuscation`, `tier1_multilingual` or `custom_blocklist` |
| `matched` | string or `null` | The term that matched, when a word list decided |
| `route` | `global` or `african_or_pidgin` | A guess at the language group. It is often wrong for messages of a few words. It is `global` when a word list decided. |
| `latency_ns` | integer | Time in the engine, in nanoseconds |

`flag` means that the message is doubtful. Deliver it with a warning, blur it, or send it to a person. A report of abuse, such as `he called me a bitch`, flags and does not block.

## Errors

An error has the form `{"error": "..."}`. The server never answers `allow` to a request that it cannot read.

| Status | Reason |
|---:|---|
| 400 | The JSON is not valid, `text` or `texts` is missing, or a batch has more than 512 messages |
| 401 | The API key is missing or wrong |
| 404 | Unknown path |
| 405 | Wrong method |
| 408 | The body took more than 10 seconds to arrive |
| 413 | The body is larger than 64 KiB (`/v1/check`) or 512 KiB (`/v1/batch`) |

Send the key as `Authorization: Bearer <key>` or `X-API-Key: <key>`.

## Other paths

- `GET /health`: status, version, preset and the size of the weights.
- `GET /metrics`: Prometheus counters `lofaniti_requests_total`, `lofaniti_blocked_total`, `lofaniti_flagged_total` and `lofaniti_latency_ns_sum`, and the gauge `lofaniti_avg_latency_ns`.
- `GET /openapi.json`: OpenAPI 3.1.

These paths do not need the API key.

## Limits

- 4,096 connections at a time. More clients wait.
- 32 KB of headers for each request.
- A connection that sends nothing for 10 seconds closes.
- On `SIGTERM`, the server completes the open requests and stops. It waits 8 seconds at most.

The server speaks plain HTTP/1.1. Put a proxy in front of it for TLS and for limits on each client.

## Client examples

### Python

```python
import requests

verdict = requests.post(
    "http://localhost:8088/v1/check",
    json={"text": "How far my guy, no wahala!"},
    timeout=1,
).json()
if verdict["action"] == "block":
    print("blocked:", verdict["severity"], verdict["matched"])
```

### TypeScript

```ts
const response = await fetch("http://localhost:8088/v1/check", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text: "Omo sapa dey hold me abeg!" }),
});
if (!response.ok) throw new Error(`lofaniti: ${response.status}`);
const verdict = await response.json();
```

### Go

```go
body := strings.NewReader(`{"text": "hello team"}`)
response, err := http.Post("http://localhost:8088/v1/check", "application/json", body)
```
