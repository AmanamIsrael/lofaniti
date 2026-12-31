# lofaniti HTTP API Reference

Plug-and-play multilingual profanity & toxicity moderation over HTTP/JSON — runs in microseconds on CPU with zero external dependencies.

## Start in 1 Command (Docker)

```bash
docker compose up -d
```

Or build & run directly:

```bash
docker build -t lofaniti .
docker run -d --name lofaniti -p 8088:8088 -e LOFANITI_PRESET=balanced lofaniti
```

Verify it is up:

```bash
curl http://localhost:8088/health
```

## Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `LOFANITI_ADDR` | `0.0.0.0:8088` *(Docker)* | Bind host and port |
| `LOFANITI_PRESET` | `balanced` | Policy preset: `strict`, `balanced`, or `permissive` |
| `LOFANITI_ALLOWLIST` | *(empty)* | Comma-separated extra words allowed through Tier 0 (e.g. `headshot,frag`) |
| `LOFANITI_BLOCKLIST` | *(empty)* | Comma-separated extra words/phrases always blocked |
| `LOFANITI_API_KEY` | *(empty)* | When set, requires `Authorization: Bearer <key>` or `X-API-Key: <key>` on `/v1/*` |

## Endpoints

### `POST /v1/check` — Moderate One Message

Accepts JSON `{"text": "..."}` (UTF-8 or `\uXXXX`-escaped) or raw `text/plain` body (up to `64 KiB`).

```bash
curl -s -X POST http://localhost:8088/v1/check \
  -H "Content-Type: application/json" \
  -d '{"text": "thunder fire your papa, you be useless ashawo"}'
```

Response (`200 OK`):

```json
{
  "is_profane": true,
  "action": "block",
  "severity": "severe",
  "score": 0.9900,
  "tier1_margin": 60.00,
  "tier": "tier0_phrase",
  "route": "global",
  "matched": "thunder fire your",
  "latency_ns": 3399
}
```

### `POST /v1/batch` — Moderate Up to 512 Messages

Accepts `{"texts": ["...", "..."]}` (up to `512` items / `512 KiB`).

```bash
curl -s -X POST http://localhost:8088/v1/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["How far my guy, no wahala!", "you are a fuсking sh1t head", "死ねクソ野郎"]}'
```

Response (`200 OK`):

```json
{
  "results": [
    {"is_profane": false, "action": "allow", "severity": "none", "score": 0.1421, "tier1_margin": -1.80, "tier": "tier1_multilingual", "route": "african_or_pidgin", "matched": null, "latency_ns": 16200},
    {"is_profane": true, "action": "block", "severity": "severe", "score": 0.9900, "tier1_margin": 60.00, "tier": "tier0_word", "route": "global", "matched": "fucking", "latency_ns": 3900},
    {"is_profane": true, "action": "block", "severity": "severe", "score": 0.9382, "tier1_margin": 2.72, "tier": "tier1_multilingual", "route": "global", "matched": null, "latency_ns": 8400}
  ],
  "count": 3,
  "blocked": 2,
  "flagged": 0,
  "total_latency_ns": 29100
}
```

### Utility Endpoints

- `GET /health` — `{"status":"ok","version":"0.1.0","preset":"balanced","weights_bytes":1076064}`
- `GET /metrics` — Prometheus counters (`lofaniti_requests_total`, `lofaniti_blocked_total`, `lofaniti_flagged_total`, `lofaniti_avg_latency_ns`)
- `GET /openapi.json` — OpenAPI 3.1.0 machine-readable specification

## Response Schema

| Field | Type | Meaning |
|---|---|---|
| `is_profane` | `boolean` | `true` when `action == "block"` |
| `action` | `"allow" \| "flag" \| "block"` | Recommended moderation action |
| `severity` | `"none" \| "mild" \| "moderate" \| "severe"` | Severity grade for strikes/logging |
| `score` | `number (0.0–1.0)` | Calibrated toxicity/profanity probability |
| `tier1_margin` | `number` | Raw signed Tier 1 logit (for custom thresholding) |
| `tier` | `string` | Which tier resolved it (`tier0_word`, `tier0_phrase`, `tier0_obfuscation`, `tier0_token_max`, `tier1_multilingual`, `custom_blocklist`) |
| `route` | `"global" \| "african_or_pidgin"` | Learned 8 KB script/language route |
| `matched` | `string \| null` | Triggered term/phrase when resolved by Tier 0 or custom blocklist |
| `latency_ns` | `integer` | Server-side inference time in nanoseconds |

## Error Codes

- `400 Bad Request` — malformed JSON or invalid batch array
- `401 Unauthorized` — missing/wrong `Authorization: Bearer` or `X-API-Key` (only when `LOFANITI_API_KEY` is set)
- `413 Payload Too Large` — exceeds `64 KiB` (`/v1/check`) or `512 KiB` (`/v1/batch`)
- `404 Not Found` — unknown route

## Client Examples

### Python
```python
import requests

resp = requests.post(
    "http://localhost:8088/v1/check",
    json={"text": "How far my guy, no wahala!"},
    timeout=1.0,
)
verdict = resp.json()
if verdict["action"] == "block":
    raise ValueError(f"Blocked ({verdict['severity']}): {verdict['matched']}")
```

### TypeScript / Node / Bun
```ts
const res = await fetch("http://localhost:8088/v1/check", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text: "Omo sapa dey hold me abeg!" }),
});
const verdict = await res.json();
// verdict.action: "allow" | "flag" | "block"
```

### Go
```go
payload := bytes.NewBufferString(`{"text":"hello team"}`)
resp, err := http.Post("http://localhost:8088/v1/check", "application/json", payload)
```
