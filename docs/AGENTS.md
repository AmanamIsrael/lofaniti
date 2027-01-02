# Using lofaniti with AI Agents

This guide is for two workflows:
1. **AI coding agents** (Claude Code, Cursor, Codex, Antigravity, Windsurf) integrating `lofaniti` into your codebase.
2. **Runtime LLM agents** that call `lofaniti` as a guardrail or moderation tool.

---

## 1. For AI Coding Agents (Copy-Paste Prompt Context)

Point your coding agent at [`llms.txt`](../llms.txt) or paste this block directly:

```text
Add content moderation using lofaniti (running at http://localhost:8088 via Docker):
- Start container: `docker compose up -d` (exposes port 8088, health at GET /health, OpenAPI at GET /openapi.json).
- Single check: POST /v1/check with {"text": "<message>"} -> returns
  {"is_profane": bool, "action": "allow"|"flag"|"block", "severity": "none"|"mild"|"moderate"|"severe", "score": float, "tier": str, "matched": str|null, "latency_ns": int}.
- Batch check (up to 512 items): POST /v1/batch with {"texts": ["..."]} -> returns {"results": [...], "count": int, "blocked": int, "flagged": int, "total_latency_ns": int}.
- Auth: if LOFANITI_API_KEY is set, send `Authorization: Bearer <key>` or `X-API-Key: <key>`.
- Action policy:
  - "allow" -> deliver normally
  - "flag"  -> allow or blur + log to moderation queue
  - "block" -> reject with HTTP 400 / moderation notice; log severity, tier, matched
- Errors: a request that lofaniti cannot read gets 4xx, never "allow". Check the status before you read "action".
- Decide what happens when the server does not answer: let the message through, or hold it. Set the HTTP timeout to 200 ms or less.
```

Agents can also auto-discover the live schema at runtime via `GET http://localhost:8088/openapi.json`.

---

## 2. LLM Guardrail Pattern (Pre-Prompt & Post-Response)

Run `lofaniti` **before** calling an expensive LLM (rejects abusive prompts before they cost tokens) and **after** generation (prevents toxic outputs from reaching users):

### Python Guardrail Middleware
```python
import os
import httpx

LOFANITI_URL = os.getenv("LOFANITI_URL", "http://localhost:8088")
LOFANITI_KEY = os.getenv("LOFANITI_API_KEY", "")

client = httpx.Client(
    base_url=LOFANITI_URL,
    timeout=0.25,
    headers={"X-API-Key": LOFANITI_KEY} if LOFANITI_KEY else {},
)

def guard_text(text: str) -> dict:
    r = client.post("/v1/check", json={"text": text})
    r.raise_for_status()
    return r.json()

def safe_agent_turn(user_message: str, call_llm) -> str:
    # 1. Check the input
    in_verdict = guard_text(user_message)
    if in_verdict["action"] == "block":
        return "Your message violated our community safety policy."

    # 2. Run LLM / agent
    reply = call_llm(user_message)

    # 3. Check the output
    out_verdict = guard_text(reply)
    if out_verdict["action"] == "block":
        return "I can't share that response."
    return reply
```

### TypeScript Guardrail Middleware
```ts
const LOFANITI_URL = process.env.LOFANITI_URL ?? "http://localhost:8088";

export async function moderate(text: string) {
  const res = await fetch(`${LOFANITI_URL}/v1/check`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(process.env.LOFANITI_API_KEY
        ? { "X-API-Key": process.env.LOFANITI_API_KEY }
        : {}),
    },
    body: JSON.stringify({ text }),
    signal: AbortSignal.timeout(250),
  });
  if (!res.ok) throw new Error(`lofaniti HTTP ${res.status}`);
  return (await res.json()) as {
    is_profane: boolean;
    action: "allow" | "flag" | "block";
    severity: "none" | "mild" | "moderate" | "severe";
    score: number;
    tier: string;
    route: "global" | "african_or_pidgin";
    matched: string | null;
    latency_ns: number;
  };
}
```

---

## 3. Function-Calling / Tool Schema (OpenAI, Anthropic & MCP)

Give an autonomous agent a moderation tool directly:

```json
{
  "name": "lofaniti_moderate",
  "description": "Check whether one or more user messages contain profanity, slurs, obfuscated evasion, or toxic abuse across 20+ languages including Nigerian Pidgin. Returns action (allow, flag, block), severity, and score.",
  "input_schema": {
    "type": "object",
    "properties": {
      "texts": {
        "type": "array",
        "items": { "type": "string" },
        "minItems": 1,
        "maxItems": 512,
        "description": "One or more UTF-8 messages to moderate."
      }
    },
    "required": ["texts"]
  }
}
```

Tool handler:
- If `len(texts) == 1`: `POST /v1/check` with `{"text": texts[0]}`
- If `len(texts) > 1`: `POST /v1/batch` with `{"texts": texts}`

---

## 4. Production Tips for Agent & Chat Systems

- **Use `/v1/batch` for many messages**, for example a whole thread or the chunks that a search returned.
- **Choose a preset with `LOFANITI_PRESET`.** Use `strict` for children and brands, `balanced` for general chat, and `permissive` for adult communities.
- **Put the words of your product in `LOFANITI_ALLOWLIST`**, for example `headshot,respawn`.
- **Treat `flag` as its own case.** It means doubtful. Blur the message, or send it to a person.
- **Do not use lofaniti to find people in danger.** It lets most messages about self-harm through, so that people can ask for help. It does not recognise them.
- **Run it next to your app.** The server uses a few MB of memory, and 64 MB is a safe limit for the container.
