//! Zero-dependency multi-threaded HTTP/1.1 JSON moderation server for high-volume chat infra.
//!
//! Endpoints:
//!   POST /v1/check   (raw UTF-8 text body or JSON `{"text":"..."}`)
//!   GET  /health     -> 200 OK `{"status":"ok"}`
//!   GET  /metrics    -> Prometheus-style request/block/latency counters

use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use lofaniti::Moderator;

struct Metrics {
    requests: AtomicU64,
    blocked: AtomicU64,
    flagged: AtomicU64,
    total_ns: AtomicU64,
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

fn extract_text_from_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.starts_with('{') {
        // Zero-dep JSON `"text":"..."` extractor with full `\uXXXX` & UTF-16 surrogate pair support
        if let Some(pos) = trimmed.find("\"text\"") {
            let rest = &trimmed[pos + 6..];
            if let Some(colon) = rest.find(':') {
                let val = rest[colon + 1..].trim_start();
                if let Some(stripped) = val.strip_prefix('"') {
                    let mut out = String::with_capacity(stripped.len());
                    let mut chars = stripped.chars();
                    while let Some(c) = chars.next() {
                        if c == '\\' {
                            match chars.next() {
                                Some('n') => out.push('\n'),
                                Some('r') => out.push('\r'),
                                Some('t') => out.push('\t'),
                                Some('"') => out.push('"'),
                                Some('\\') => out.push('\\'),
                                Some('/') => out.push('/'),
                                Some('u') => {
                                    if let Some(u1) = read_hex4(&mut chars) {
                                        if (0xD800..=0xDBFF).contains(&u1) {
                                            // High surrogate: decode following \uXXXX low surrogate
                                            let mut peek = chars.clone();
                                            if peek.next() == Some('\\') && peek.next() == Some('u') {
                                                if let Some(u2) = read_hex4(&mut peek) {
                                                    if (0xDC00..=0xDFFF).contains(&u2) {
                                                        chars = peek;
                                                        let cp = 0x10000
                                                            + (((u1 as u32 - 0xD800) << 10)
                                                                | (u2 as u32 - 0xDC00));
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
                                }
                                Some(other) => out.push(other),
                                None => break,
                            }
                        } else if c == '"' {
                            return out;
                        } else {
                            out.push(c);
                        }
                    }
                    return out;
                }
            }
        }
    }
    trimmed.to_string()
}

fn write_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn handle_client(mut stream: TcpStream, moderator: Arc<Moderator>, metrics: Arc<Metrics>) {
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
    let path = parts.next().unwrap_or("");

    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        let low = line.to_ascii_lowercase();
        if let Some(rest) = low.strip_prefix("content-length:") {
            content_len = rest.trim().parse().unwrap_or(0).min(65_536);
        }
    }

    match (method, path) {
        ("GET", "/health") => {
            write_response(&mut stream, "200 OK", "application/json", "{\"status\":\"ok\"}");
        }
        ("GET", "/metrics") => {
            let req = metrics.requests.load(Ordering::Relaxed);
            let blk = metrics.blocked.load(Ordering::Relaxed);
            let flg = metrics.flagged.load(Ordering::Relaxed);
            let ns = metrics.total_ns.load(Ordering::Relaxed);
            let avg_ns = ns.checked_div(req).unwrap_or(0);
            let body = format!(
                "lofaniti_requests_total {req}\nlofaniti_blocked_total {blk}\nlofaniti_flagged_total {flg}\nlofaniti_avg_latency_ns {avg_ns}\n"
            );
            write_response(&mut stream, "200 OK", "text/plain; version=0.0.4", &body);
        }
        ("POST", "/v1/check") => {
            let mut body_buf = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut body_buf).is_err() {
                write_response(&mut stream, "400 Bad Request", "application/json", "{\"error\":\"incomplete body\"}");
                return;
            }
            let body_str = String::from_utf8_lossy(&body_buf);
            let text = extract_text_from_body(&body_str);
            let v = moderator.check(&text);

            metrics.requests.fetch_add(1, Ordering::Relaxed);
            metrics.total_ns.fetch_add(v.latency_ns, Ordering::Relaxed);
            match v.action {
                lofaniti::Action::Block => { metrics.blocked.fetch_add(1, Ordering::Relaxed); }
                lofaniti::Action::Flag => { metrics.flagged.fetch_add(1, Ordering::Relaxed); }
                lofaniti::Action::Allow => {}
            }

            let json = format!(
                "{{\"is_profane\":{},\"action\":\"{}\",\"severity\":\"{}\",\"score\":{:.4},\"tier\":\"{}\",\"route\":\"{}\",\"matched\":{},\"latency_ns\":{}}}",
                v.is_profane,
                v.action.as_str(),
                v.severity.as_str(),
                v.score,
                v.tier.as_str(),
                v.route.as_str(),
                match &v.matched {
                    Some(s) => format!("{:?}", s),
                    None => "null".to_string(),
                },
                v.latency_ns
            );
            write_response(&mut stream, "200 OK", "application/json", &json);
        }
        _ => {
            write_response(&mut stream, "404 Not Found", "application/json", "{\"error\":\"not found\"}");
        }
    }
}

fn main() {
    let addr = env::var("LOFANITI_ADDR").unwrap_or_else(|_| "127.0.0.1:8088".to_string());
    let moderator = Arc::new(Moderator::embedded().expect("load embedded lofaniti weights"));
    let metrics = Arc::new(Metrics {
        requests: AtomicU64::new(0),
        blocked: AtomicU64::new(0),
        flagged: AtomicU64::new(0),
        total_ns: AtomicU64::new(0),
    });

    let listener = TcpListener::bind(&addr).expect("bind TCP listener");
    println!("lofaniti-server listening on http://{addr} (POST /v1/check, GET /health, GET /metrics)");

    for conn in listener.incoming().flatten() {
        let m = Arc::clone(&moderator);
        let met = Arc::clone(&metrics);
        thread::spawn(move || handle_client(conn, m, met));
    }
}
