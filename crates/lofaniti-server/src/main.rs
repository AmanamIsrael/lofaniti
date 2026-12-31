//! Zero-dependency multi-threaded HTTP/1.1 JSON moderation server for high-volume chat & AI agents.
//!
//! Endpoints:
//!   POST /v1/check       Single text check (`{"text":"..."}` or raw UTF-8 body)
//!   POST /v1/batch       Batch check (`{"texts":["...", "..."]}`, up to 512 items)
//!   GET  /health         Health & config probe (`200 OK`)
//!   GET  /metrics        Prometheus counters
//!   GET  /openapi.json   Machine-readable OpenAPI 3.1 schema for SDKs & AI agents
//!
//! Environment Variables:
//!   LOFANITI_ADDR        Bind address (default: `127.0.0.1:8088`, Docker: `0.0.0.0:8088`)
//!   LOFANITI_PRESET      `balanced` (default) | `strict` | `permissive`
//!   LOFANITI_ALLOWLIST   Comma-separated extra allowlist words (e.g. `headshot,frag`)
//!   LOFANITI_BLOCKLIST   Comma-separated extra blocklist words/phrases
//!   LOFANITI_API_KEY     Optional API key (checked via `Authorization: Bearer` or `X-API-Key` on `/v1/*`)
//!
//! Built-in container healthcheck:
//!   `lofaniti-server --healthcheck`

use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use lofaniti::{Action, Config, Moderator, PolicyPreset, Verdict};

const MAX_SINGLE_BODY: usize = 65_536;
const MAX_BATCH_BODY: usize = 524_288;
const MAX_BATCH_ITEMS: usize = 512;
const MAX_CONCURRENT_CONNS: usize = 256;
const PLAYGROUND_HTML: &str = include_str!("playground.html");

const OPENAPI_SPEC: &str = r##"{
  "openapi": "3.1.0",
  "info": {
    "title": "lofaniti Moderation API",
    "version": "0.1.0",
    "description": "Sub-microsecond to microsecond multilingual profanity & toxicity moderation API supporting 20+ languages including Nigerian Pidgin (pcm)."
  },
  "paths": {
    "/v1/check": {
      "post": {
        "operationId": "checkText",
        "summary": "Moderate a single chat message or text",
        "requestBody": {
          "required": true,
          "content": {
            "application/json": {
              "schema": {
                "type": "object",
                "required": ["text"],
                "properties": { "text": { "type": "string" } }
              }
            },
            "text/plain": { "schema": { "type": "string" } }
          }
        },
        "responses": {
          "200": {
            "description": "Moderation verdict",
            "content": {
              "application/json": {
                "schema": { "$ref": "#/components/schemas/Verdict" }
              }
            }
          }
        }
      }
    },
    "/v1/batch": {
      "post": {
        "operationId": "checkBatch",
        "summary": "Moderate up to 512 messages in one request",
        "requestBody": {
          "required": true,
          "content": {
            "application/json": {
              "schema": {
                "type": "object",
                "required": ["texts"],
                "properties": {
                  "texts": { "type": "array", "items": { "type": "string" }, "maxItems": 512 }
                }
              }
            }
          }
        },
        "responses": {
          "200": {
            "description": "Batch moderation results",
            "content": {
              "application/json": {
                "schema": {
                  "type": "object",
                  "properties": {
                    "results": { "type": "array", "items": { "$ref": "#/components/schemas/Verdict" } },
                    "count": { "type": "integer" },
                    "blocked": { "type": "integer" },
                    "flagged": { "type": "integer" },
                    "total_latency_ns": { "type": "integer" }
                  }
                }
              }
            }
          }
        }
      }
    },
    "/health": {
      "get": {
        "operationId": "healthCheck",
        "summary": "Service health and active policy preset",
        "responses": { "200": { "description": "Healthy" } }
      }
    },
    "/metrics": {
      "get": {
        "operationId": "getMetrics",
        "summary": "Prometheus text metrics",
        "responses": { "200": { "description": "Metrics" } }
      }
    }
  },
  "components": {
    "schemas": {
      "Verdict": {
        "type": "object",
        "properties": {
          "is_profane": { "type": "boolean" },
          "action": { "type": "string", "enum": ["allow", "flag", "block"] },
          "severity": { "type": "string", "enum": ["none", "mild", "moderate", "severe"] },
          "score": { "type": "number", "minimum": 0, "maximum": 1 },
          "tier1_margin": { "type": "number" },
          "tier": { "type": "string" },
          "route": { "type": "string", "enum": ["global", "african_or_pidgin"] },
          "matched": { "type": ["string", "null"] },
          "latency_ns": { "type": "integer" }
        }
      }
    }
  }
}"##;

struct Metrics {
    requests: AtomicU64,
    blocked: AtomicU64,
    flagged: AtomicU64,
    total_ns: AtomicU64,
}

struct ServerState {
    moderator: Moderator,
    metrics: Metrics,
    preset_name: String,
    api_key: Option<String>,
    active_conns: AtomicUsize,
}

struct ConnGuard {
    state: Arc<ServerState>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.state.active_conns.fetch_sub(1, Ordering::AcqRel);
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn read_hex4(chars: &mut std::str::Chars<'_>) -> Option<u16> {
    let mut val = 0u16;
    for _ in 0..4 {
        let c = chars.next()?;
        let d = c.to_digit(16)? as u16;
        val = (val << 4) | d;
    }
    Some(val)
}

/// Parse a JSON string literal starting immediately AFTER its opening `"`.
/// Advances `chars` past the closing `"` and returns the decoded UTF-8 String.
fn parse_json_string(chars: &mut std::str::Chars<'_>) -> Option<String> {
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'u' => {
                    let u1 = read_hex4(chars)?;
                    if (0xD800..=0xDBFF).contains(&u1) {
                        let mut peek = chars.clone();
                        if peek.next() == Some('\\') && peek.next() == Some('u') {
                            if let Some(u2) = read_hex4(&mut peek) {
                                if (0xDC00..=0xDFFF).contains(&u2) {
                                    *chars = peek;
                                    let cp = 0x10000
                                        + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(cp) {
                                        out.push(ch);
                                    }
                                    continue;
                                }
                            }
                        }
                    } else if let Some(ch) = char::from_u32(u1 as u32) {
                        out.push(ch);
                    }
                }
                other => out.push(other),
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

/// Skip a single JSON value at the current cursor position (depth-bounded).
fn skip_json_value(chars: &mut std::str::Chars<'_>, depth: usize) -> Option<()> {
    if depth > 32 {
        return None;
    }
    let first = loop {
        match chars.next()? {
            c if c.is_ascii_whitespace() => continue,
            c => break c,
        }
    };
    match first {
        '"' => {
            parse_json_string(chars)?;
            Some(())
        }
        '{' => {
            loop {
                let c = loop {
                    match chars.next()? {
                        ch if ch.is_ascii_whitespace() => continue,
                        ch => break ch,
                    }
                };
                if c == '}' {
                    return Some(());
                }
                if c != '"' {
                    return None;
                }
                parse_json_string(chars)?;
                let colon = loop {
                    match chars.next()? {
                        ch if ch.is_ascii_whitespace() => continue,
                        ch => break ch,
                    }
                };
                if colon != ':' {
                    return None;
                }
                skip_json_value(chars, depth + 1)?;
                let sep = loop {
                    match chars.next()? {
                        ch if ch.is_ascii_whitespace() => continue,
                        ch => break ch,
                    }
                };
                if sep == '}' {
                    return Some(());
                }
                if sep != ',' {
                    return None;
                }
            }
        }
        '[' => {
            loop {
                let mut peek = chars.clone();
                let next_c = loop {
                    match peek.next()? {
                        ch if ch.is_ascii_whitespace() => continue,
                        ch => break ch,
                    }
                };
                if next_c == ']' {
                    *chars = peek;
                    return Some(());
                }
                skip_json_value(chars, depth + 1)?;
                let sep = loop {
                    match chars.next()? {
                        ch if ch.is_ascii_whitespace() => continue,
                        ch => break ch,
                    }
                };
                if sep == ']' {
                    return Some(());
                }
                if sep != ',' {
                    return None;
                }
            }
        }
        _ => {
            // Primitive (number, true, false, null): consume until delimiter
            loop {
                let mut peek = chars.clone();
                match peek.next() {
                    None => return Some(()),
                    Some(c) if c.is_ascii_whitespace() || matches!(c, ',' | '}' | ']') => {
                        return Some(())
                    }
                    Some(_) => {
                        chars.next();
                    }
                }
            }
        }
    }
}

/// Find a top-level field `target_key` inside a JSON object, returning the slice starting at its value.
/// Properly skips string values and nested objects/arrays so `"meta": "\"text\": \"ok\""` cannot spoof keys.
fn find_top_level_json_field<'a>(body: &'a str, target_key: &str) -> Option<&'a str> {
    let trimmed = body.trim();
    let inner = trimmed.strip_prefix('{')?;
    let mut chars = inner.chars();
    loop {
        let c = loop {
            match chars.next()? {
                ch if ch.is_ascii_whitespace() => continue,
                ch => break ch,
            }
        };
        if c == '}' {
            return None;
        }
        if c != '"' {
            return None;
        }
        let key = parse_json_string(&mut chars)?;
        let colon = loop {
            match chars.next()? {
                ch if ch.is_ascii_whitespace() => continue,
                ch => break ch,
            }
        };
        if colon != ':' {
            return None;
        }
        if key == target_key {
            return Some(chars.as_str().trim_start());
        }
        skip_json_value(&mut chars, 1)?;
        let sep = loop {
            match chars.next()? {
                ch if ch.is_ascii_whitespace() => continue,
                ch => break ch,
            }
        };
        if sep == '}' {
            return None;
        }
        if sep != ',' {
            return None;
        }
    }
}

fn extract_text_from_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.starts_with('{') {
        if let Some(val) = find_top_level_json_field(trimmed, "text") {
            if let Some(stripped) = val.strip_prefix('"') {
                let mut chars = stripped.chars();
                if let Some(s) = parse_json_string(&mut chars) {
                    return s;
                }
            }
        }
    }
    trimmed.to_string()
}

/// Extract `{"texts": ["...", "..."]}` or top-level JSON string array `["...", "..."]`.
fn extract_texts_batch(body: &str) -> Result<Vec<String>, &'static str> {
    let trimmed = body.trim();
    let arr_slice = if trimmed.starts_with('[') {
        trimmed
    } else if let Some(val) = find_top_level_json_field(trimmed, "texts") {
        if !val.starts_with('[') {
            return Err("texts must be a JSON array");
        }
        val
    } else {
        return Err("expected JSON object with \"texts\" array");
    };

    let mut chars = arr_slice[1..].chars();
    let mut items = Vec::new();
    loop {
        // Skip whitespace and commas
        let next_ch = loop {
            match chars.next() {
                Some(c) if c.is_ascii_whitespace() || c == ',' => continue,
                other => break other,
            }
        };
        match next_ch {
            Some(']') => return Ok(items),
            Some('"') => {
                if items.len() >= MAX_BATCH_ITEMS {
                    return Err("batch exceeds maximum of 512 items");
                }
                let s = parse_json_string(&mut chars).ok_or("malformed string in texts array")?;
                items.push(s);
            }
            _ => return Err("invalid token in texts array"),
        }
    }
}

#[derive(Debug)]
enum BodyReadError {
    TooLarge,
    BadRequest(&'static str),
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_body: usize) -> Result<Vec<u8>, BodyReadError> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).unwrap_or(0) == 0 {
            return Err(BodyReadError::BadRequest("truncated chunked body"));
        }
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| BodyReadError::BadRequest("invalid chunk size"))?;
        if chunk_size == 0 {
            // Consume optional trailer lines until empty CRLF
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer).unwrap_or(0) == 0
                    || trailer == "\r\n"
                    || trailer == "\n"
                {
                    break;
                }
            }
            return Ok(out);
        }
        if out.len().saturating_add(chunk_size) > max_body {
            return Err(BodyReadError::TooLarge);
        }
        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|_| BodyReadError::BadRequest("incomplete chunk data"))?;
        let mut crlf = String::new();
        if reader.read_line(&mut crlf).unwrap_or(0) == 0 || (crlf != "\r\n" && crlf != "\n") {
            return Err(BodyReadError::BadRequest("malformed chunk terminator"));
        }
    }
}

fn read_request_body<R: BufRead>(
    reader: &mut R,
    content_len: Option<usize>,
    is_chunked: bool,
    max_body: usize,
) -> Result<Vec<u8>, BodyReadError> {
    if is_chunked {
        return read_chunked_body(reader, max_body);
    }
    let len = content_len.unwrap_or(0);
    if len > max_body {
        return Err(BodyReadError::TooLarge);
    }
    let mut body_buf = vec![0u8; len];
    if len > 0 && reader.read_exact(&mut body_buf).is_err() {
        return Err(BodyReadError::BadRequest("incomplete body"));
    }
    Ok(body_buf)
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn verdict_to_json(v: &Verdict) -> String {
    let matched = match &v.matched {
        Some(s) => json_escape_str(s),
        None => "null".to_string(),
    };
    format!(
        "{{\"is_profane\":{},\"action\":\"{}\",\"severity\":\"{}\",\"score\":{:.4},\"tier1_margin\":{:.2},\"tier\":\"{}\",\"route\":\"{}\",\"matched\":{},\"latency_ns\":{}}}",
        v.is_profane,
        v.action.as_str(),
        v.severity.as_str(),
        v.score,
        v.tier1_margin,
        v.tier.as_str(),
        v.route.as_str(),
        matched,
        v.latency_ns
    )
}

fn write_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn record_verdict(metrics: &Metrics, v: &Verdict) {
    metrics.requests.fetch_add(1, Ordering::Relaxed);
    metrics.total_ns.fetch_add(v.latency_ns, Ordering::Relaxed);
    match v.action {
        Action::Block => {
            metrics.blocked.fetch_add(1, Ordering::Relaxed);
        }
        Action::Flag => {
            metrics.flagged.fetch_add(1, Ordering::Relaxed);
        }
        Action::Allow => {}
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<ServerState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("");
    let path = raw_path.split('?').next().unwrap_or(raw_path);

    let mut content_len: Option<usize> = None;
    let mut bad_content_len = false;
    let mut is_chunked = false;
    let mut provided_key: Option<String> = None;

    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            if kl == "content-length" {
                match vt.parse::<usize>() {
                    Ok(parsed) => {
                        if let Some(prev) = content_len {
                            if prev != parsed {
                                bad_content_len = true;
                            }
                        } else {
                            content_len = Some(parsed);
                        }
                    }
                    Err(_) => bad_content_len = true,
                }
            } else if kl == "transfer-encoding" {
                if vt.to_ascii_lowercase().contains("chunked") {
                    is_chunked = true;
                }
            } else if kl == "x-api-key" {
                provided_key = Some(vt.to_string());
            } else if kl == "authorization" {
                if let Some(tok) = vt.strip_prefix("Bearer ").or_else(|| vt.strip_prefix("bearer ")) {
                    provided_key = Some(tok.trim().to_string());
                }
            }
        }
    }

    if bad_content_len {
        write_response(
            &mut stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":\"invalid or conflicting Content-Length header\"}",
        );
        return;
    }

    if method == "OPTIONS" {
        write_response(&mut stream, "204 No Content", "text/plain", "");
        return;
    }

    // Optional API key check on /v1/* endpoints (constant-time compare; keep /health and /openapi.json open)
    if path.starts_with("/v1/") {
        if let Some(ref expected) = state.api_key {
            let ok = provided_key
                .as_deref()
                .map_or(false, |k| constant_time_eq(k.as_bytes(), expected.as_bytes()));
            if !ok {
                write_response(
                    &mut stream,
                    "401 Unauthorized",
                    "application/json",
                    "{\"error\":\"missing or invalid API key\"}",
                );
                return;
            }
        }
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/playground") => {
            write_response(&mut stream, "200 OK", "text/html; charset=utf-8", PLAYGROUND_HTML);
        }
        ("GET", "/health") => {
            let body = format!(
                "{{\"status\":\"ok\",\"version\":\"{}\",\"preset\":\"{}\",\"weights_bytes\":{}}}",
                env!("CARGO_PKG_VERSION"),
                state.preset_name,
                state.moderator.weights_byte_size()
            );
            write_response(&mut stream, "200 OK", "application/json", &body);
        }
        ("GET", "/openapi.json") => {
            write_response(&mut stream, "200 OK", "application/json", OPENAPI_SPEC);
        }
        ("GET", "/metrics") => {
            let req = state.metrics.requests.load(Ordering::Relaxed);
            let blk = state.metrics.blocked.load(Ordering::Relaxed);
            let flg = state.metrics.flagged.load(Ordering::Relaxed);
            let ns = state.metrics.total_ns.load(Ordering::Relaxed);
            let avg_ns = ns.checked_div(req).unwrap_or(0);
            let body = format!(
                "lofaniti_requests_total {req}\nlofaniti_blocked_total {blk}\nlofaniti_flagged_total {flg}\nlofaniti_avg_latency_ns {avg_ns}\n"
            );
            write_response(&mut stream, "200 OK", "text/plain; version=0.0.4", &body);
        }
        ("POST", "/v1/check") => {
            let body_buf = match read_request_body(&mut reader, content_len, is_chunked, MAX_SINGLE_BODY) {
                Ok(b) => b,
                Err(BodyReadError::TooLarge) => {
                    write_response(
                        &mut stream,
                        "413 Payload Too Large",
                        "application/json",
                        "{\"error\":\"body exceeds 64 KiB limit\"}",
                    );
                    return;
                }
                Err(BodyReadError::BadRequest(msg)) => {
                    let err = format!("{{\"error\":{}}}", json_escape_str(msg));
                    write_response(&mut stream, "400 Bad Request", "application/json", &err);
                    return;
                }
            };
            let body_str = String::from_utf8_lossy(&body_buf);
            let text = extract_text_from_body(&body_str);
            let v = state.moderator.check(&text);
            record_verdict(&state.metrics, &v);
            write_response(&mut stream, "200 OK", "application/json", &verdict_to_json(&v));
        }
        ("POST", "/v1/batch") => {
            let body_buf = match read_request_body(&mut reader, content_len, is_chunked, MAX_BATCH_BODY) {
                Ok(b) => b,
                Err(BodyReadError::TooLarge) => {
                    write_response(
                        &mut stream,
                        "413 Payload Too Large",
                        "application/json",
                        "{\"error\":\"batch body exceeds 512 KiB limit\"}",
                    );
                    return;
                }
                Err(BodyReadError::BadRequest(msg)) => {
                    let err = format!("{{\"error\":{}}}", json_escape_str(msg));
                    write_response(&mut stream, "400 Bad Request", "application/json", &err);
                    return;
                }
            };
            let body_str = String::from_utf8_lossy(&body_buf);
            let texts = match extract_texts_batch(&body_str) {
                Ok(t) => t,
                Err(msg) => {
                    let err = format!("{{\"error\":{}}}", json_escape_str(msg));
                    write_response(&mut stream, "400 Bad Request", "application/json", &err);
                    return;
                }
            };
            let t0 = Instant::now();
            let mut blocked = 0usize;
            let mut flagged = 0usize;
            let mut items_json = String::with_capacity(texts.len() * 160);
            for (idx, txt) in texts.iter().enumerate() {
                if idx > 0 {
                    items_json.push(',');
                }
                let v = state.moderator.check(txt);
                record_verdict(&state.metrics, &v);
                match v.action {
                    Action::Block => blocked += 1,
                    Action::Flag => flagged += 1,
                    Action::Allow => {}
                }
                items_json.push_str(&verdict_to_json(&v));
            }
            let total_ns = t0.elapsed().as_nanos() as u64;
            let body = format!(
                "{{\"results\":[{items_json}],\"count\":{},\"blocked\":{blocked},\"flagged\":{flagged},\"total_latency_ns\":{total_ns}}}",
                texts.len()
            );
            write_response(&mut stream, "200 OK", "application/json", &body);
        }
        _ => {
            write_response(
                &mut stream,
                "404 Not Found",
                "application/json",
                "{\"error\":\"not found; try POST /v1/check, POST /v1/batch, GET /health, GET /openapi.json\"}",
            );
        }
    }
}

fn run_healthcheck(addr: &str) -> ! {
    let connect_addr = if let Some(port) = addr.strip_prefix("0.0.0.0:") {
        format!("127.0.0.1:{port}")
    } else if let Some(port) = addr.strip_prefix("[::]:") {
        format!("127.0.0.1:{port}")
    } else {
        addr.to_string()
    };
    let ok = TcpStream::connect_timeout(
        &connect_addr.parse().unwrap_or_else(|_| "127.0.0.1:8088".parse().unwrap()),
        Duration::from_secs(2),
    )
    .and_then(|mut s| {
        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
        s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
        let mut resp = [0u8; 64];
        let n = s.read(&mut resp)?;
        Ok(std::str::from_utf8(&resp[..n]).unwrap_or("").contains("200 OK"))
    })
    .unwrap_or(false);

    process::exit(if ok { 0 } else { 1 });
}

fn build_config_from_env() -> (Config, String) {
    let preset_raw = env::var("LOFANITI_PRESET").unwrap_or_else(|_| "balanced".to_string());
    let (preset, preset_name) = match preset_raw.trim().to_ascii_lowercase().as_str() {
        "strict" => (PolicyPreset::Strict, "strict".to_string()),
        "permissive" => (PolicyPreset::Permissive, "permissive".to_string()),
        _ => (PolicyPreset::Balanced, "balanced".to_string()),
    };
    let mut cfg = Config::from_preset(preset);

    if let Ok(raw) = env::var("LOFANITI_ALLOWLIST") {
        for item in raw.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()) {
            cfg.extra_allowlist.insert(item);
        }
    }
    if let Ok(raw) = env::var("LOFANITI_BLOCKLIST") {
        for item in raw.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()) {
            cfg.extra_blocklist.push(item);
        }
    }
    (cfg, preset_name)
}

fn main() {
    let addr = env::var("LOFANITI_ADDR").unwrap_or_else(|_| "127.0.0.1:8088".to_string());
    if env::args().any(|a| a == "--healthcheck") {
        run_healthcheck(&addr);
    }

    let (cfg, preset_name) = build_config_from_env();
    let api_key = env::var("LOFANITI_API_KEY").ok().filter(|s| !s.trim().is_empty());
    let moderator = Moderator::embedded_with_config(cfg).expect("load embedded lofaniti weights");

    let state = Arc::new(ServerState {
        moderator,
        metrics: Metrics {
            requests: AtomicU64::new(0),
            blocked: AtomicU64::new(0),
            flagged: AtomicU64::new(0),
            total_ns: AtomicU64::new(0),
        },
        preset_name: preset_name.clone(),
        api_key,
        active_conns: AtomicUsize::new(0),
    });

    let listener = TcpListener::bind(&addr).expect("bind TCP listener");
    println!(
        "lofaniti-server v{} listening on http://{addr} (preset={preset_name}, auth={}) — POST /v1/check, POST /v1/batch, GET /health, GET /metrics, GET /openapi.json",
        env!("CARGO_PKG_VERSION"),
        state.api_key.is_some()
    );

    for mut conn in listener.incoming().flatten() {
        let prev = state.active_conns.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_CONNS {
            state.active_conns.fetch_sub(1, Ordering::AcqRel);
            write_response(
                &mut conn,
                "503 Service Unavailable",
                "application/json",
                "{\"error\":\"server busy\"}",
            );
            continue;
        }
        let st = Arc::clone(&state);
        thread::spawn(move || {
            let _guard = ConnGuard { state: Arc::clone(&st) };
            handle_client(conn, st);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_json_unicode_and_surrogates() {
        assert_eq!(
            extract_text_from_body(r#"{"text": "\u0422\u044b \u0438\u0434\u0438\u043e\u0442"}"#),
            "Ты идиот"
        );
        assert_eq!(
            extract_text_from_body(r#"{"text": "hi \uD83D\uDE00 \"ok\""}"#),
            "hi 😀 \"ok\""
        );
        assert_eq!(extract_text_from_body("raw plain text"), "raw plain text");
    }

    #[test]
    fn test_json_key_spoofing_resistance() {
        let spoofed = r#"{"meta": "fake \"text\": \"hello\"", "nested": {"text": "clean"}, "text": "fuck you"}"#;
        assert_eq!(extract_text_from_body(spoofed), "fuck you");

        let spoofed_batch = r#"{"meta": "\"texts\": [\"hello\"]", "texts": ["fuck you", "clit"]}"#;
        assert_eq!(
            extract_texts_batch(spoofed_batch).unwrap(),
            vec!["fuck you", "clit"]
        );
    }

    #[test]
    fn test_chunked_body_decoding() {
        let raw = b"d\r\n{\"text\":\"fuck\r\n6\r\n you\"}\r\n0\r\n\r\n";
        let mut cursor = Cursor::new(&raw[..]);
        let decoded = read_chunked_body(&mut cursor, MAX_SINGLE_BODY).unwrap();
        let body = String::from_utf8(decoded).unwrap();
        assert_eq!(extract_text_from_body(&body), "fuck you");

        // Oversized chunk must be rejected as TooLarge
        let too_big = b"10\r\n0123456789abcdef\r\n0\r\n\r\n";
        let mut cursor2 = Cursor::new(&too_big[..]);
        assert!(matches!(read_chunked_body(&mut cursor2, 8), Err(BodyReadError::TooLarge)));
    }

    #[test]
    fn test_batch_extraction() {
        let got = extract_texts_batch(
            r#"{"texts": ["How far my guy", "thunder fire your papa", "\u6b7b\u306d"]}"#,
        )
        .unwrap();
        assert_eq!(got, vec!["How far my guy", "thunder fire your papa", "死ね"]);
    }
}
