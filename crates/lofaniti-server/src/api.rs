//! Routes, request bodies and responses.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use lofaniti::{Action, Moderator, Verdict};
use serde::de::{Deserializer, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::json;

const MAX_CHECK_BODY: usize = 64 * 1024;
const MAX_BATCH_BODY: usize = 512 * 1024;
const MAX_BATCH_ITEMS: usize = 512;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

struct App {
    moderator: Moderator,
    preset: &'static str,
    api_key: Option<String>,
    requests: AtomicU64,
    blocked: AtomicU64,
    flagged: AtomicU64,
    total_ns: AtomicU64,
}

pub fn router(moderator: Moderator, preset: &'static str, api_key: Option<String>) -> Router {
    let zero = AtomicU64::default;
    let app = App { moderator, preset, api_key, requests: zero(), blocked: zero(), flagged: zero(), total_ns: zero() };
    let app = Arc::new(app);
    Router::new()
        .route("/", get(|| async { Html(include_str!("playground.html")) }))
        .route("/playground", get(|| async { Html(include_str!("playground.html")) }))
        .route(
            "/openapi.json",
            get(|| async { ([(header::CONTENT_TYPE, "application/json")], include_str!("openapi.json")) }),
        )
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/check", post(check))
        .route("/v1/batch", post(batch))
        .method_not_allowed_fallback(|| async {
            Failure(StatusCode::METHOD_NOT_ALLOWED, "method not allowed; see GET /openapi.json".into())
        })
        .fallback(|| async { Failure(StatusCode::NOT_FOUND, "not found; see GET /openapi.json".into()) })
        .layer(from_fn_with_state(app.clone(), gate))
        .with_state(app)
}

/// Runs around every request: CORS, the API key, and a limit on how long a slow body may take.
async fn gate(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let mut response = if request.method() == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else if request.uri().path().starts_with("/v1/") && !app.accepts(request.headers()) {
        Failure(StatusCode::UNAUTHORIZED, "missing or invalid API key".into()).into_response()
    } else {
        match tokio::time::timeout(REQUEST_TIMEOUT, next.run(request)).await {
            Ok(response) => response,
            Err(_) => Failure(StatusCode::REQUEST_TIMEOUT, "the body took too long to arrive".into()).into_response(),
        }
    };
    let headers = response.headers_mut();
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    headers.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Content-Type, Authorization, X-API-Key"),
    );
    response
}

impl App {
    fn accepts(&self, headers: &HeaderMap) -> bool {
        let Some(expected) = &self.api_key else { return true };
        let bearer = headers.get(header::AUTHORIZATION).and_then(|v| v.as_bytes().split_at_checked(7));
        let bearer =
            bearer.filter(|(scheme, _)| scheme.eq_ignore_ascii_case(b"bearer ")).map(|(_, key)| key.trim_ascii());
        let given = headers.get("x-api-key").map(HeaderValue::as_bytes).or(bearer);
        // Compare every byte, so that the time taken says nothing about the key.
        given.is_some_and(|k| {
            k.len() == expected.len() && k.iter().zip(expected.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
        })
    }

    fn judge(&self, text: &str) -> Verdict {
        let verdict = self.moderator.check(text);
        self.requests.fetch_add(1, Relaxed);
        self.total_ns.fetch_add(verdict.latency_ns, Relaxed);
        match verdict.action {
            Action::Block => self.blocked.fetch_add(1, Relaxed),
            Action::Flag => self.flagged.fetch_add(1, Relaxed),
            Action::Allow => 0,
        };
        verdict
    }
}

struct Failure(StatusCode, String);

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

fn bad_request(reason: impl fmt::Display) -> Failure {
    Failure(StatusCode::BAD_REQUEST, reason.to_string())
}

async fn read_body(body: Body, limit: usize) -> Result<String, Failure> {
    let too_large = || Failure(StatusCode::PAYLOAD_TOO_LARGE, format!("the body is larger than {} KiB", limit / 1024));
    let bytes = to_bytes(body, limit).await.map_err(|e| {
        let source = std::error::Error::source(&e);
        if source.is_some_and(|s| s.is::<http_body_util::LengthLimitError>()) {
            too_large()
        } else {
            bad_request("the body is incomplete")
        }
    })?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// A JSON string. Half of a surrogate pair, which JavaScript sends when it cuts an emoji in two,
/// becomes a replacement character instead of an error.
struct Text(String);

impl<'de> Deserialize<'de> for Text {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Bytes;
        impl Visitor<'_> for Bytes {
            type Value = Text;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string")
            }
            fn visit_bytes<E>(self, bytes: &[u8]) -> Result<Text, E> {
                Ok(Text(String::from_utf8_lossy(bytes).into_owned()))
            }
        }
        deserializer.deserialize_bytes(Bytes)
    }
}

#[derive(Deserialize)]
struct CheckBody {
    text: Text,
}

#[derive(Deserialize)]
struct BatchBody {
    texts: Vec<Text>,
}

/// JSON must be valid. A body that we cannot read must never come back as `allow`.
fn message_in(body: &str, content_type: &str) -> Result<String, Failure> {
    let media_type = content_type.split(';').next().unwrap_or("").trim();
    if media_type == "text/plain" {
        return Ok(body.to_string());
    }
    let looks_like_json = body.trim_start().starts_with('{');
    if !looks_like_json && !content_type.contains("json") {
        return Ok(body.to_string());
    }
    serde_json::from_str::<CheckBody>(body)
        .map(|b| b.text.0)
        .map_err(|e| bad_request(format!("expected {{\"text\": \"...\"}}: {e}")))
}

fn messages_in(body: &str) -> Result<Vec<Text>, Failure> {
    let texts = if body.trim_start().starts_with('[') {
        serde_json::from_str(body)
    } else {
        serde_json::from_str::<BatchBody>(body).map(|b| b.texts)
    };
    let texts = texts.map_err(|e| bad_request(format!("expected {{\"texts\": [\"...\"]}}: {e}")))?;
    if texts.len() > MAX_BATCH_ITEMS {
        return Err(bad_request(format!("a batch holds at most {MAX_BATCH_ITEMS} messages")));
    }
    Ok(texts)
}

#[derive(Serialize)]
struct VerdictJson {
    is_profane: bool,
    action: &'static str,
    severity: &'static str,
    score: f64,
    tier1_margin: f64,
    tier: &'static str,
    route: &'static str,
    matched: Option<String>,
    latency_ns: u64,
}

impl From<Verdict> for VerdictJson {
    fn from(v: Verdict) -> Self {
        let round = |x: f32| (x as f64 * 1e4).round() / 1e4;
        Self {
            is_profane: v.is_profane,
            action: v.action.as_str(),
            severity: v.severity.as_str(),
            score: round(v.score),
            tier1_margin: round(v.tier1_margin),
            tier: v.tier.as_str(),
            route: v.route.as_str(),
            matched: v.matched,
            latency_ns: v.latency_ns,
        }
    }
}

#[derive(Serialize)]
struct BatchJson {
    results: Vec<VerdictJson>,
    count: usize,
    blocked: usize,
    flagged: usize,
    total_latency_ns: u64,
}

async fn check(State(app): State<Arc<App>>, headers: HeaderMap, body: Body) -> Result<Json<VerdictJson>, Failure> {
    let body = read_body(body, MAX_CHECK_BODY).await?;
    let content_type =
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
    Ok(Json(app.judge(&message_in(&body, &content_type)?).into()))
}

async fn batch(State(app): State<Arc<App>>, body: Body) -> Result<Json<BatchJson>, Failure> {
    let texts = messages_in(&read_body(body, MAX_BATCH_BODY).await?)?;
    let started = Instant::now();
    let results: Vec<VerdictJson> = texts.iter().map(|t| app.judge(&t.0).into()).collect();
    let count_of = |action: Action| results.iter().filter(|r| r.action == action.as_str()).count();
    Ok(Json(BatchJson {
        count: results.len(),
        blocked: count_of(Action::Block),
        flagged: count_of(Action::Flag),
        total_latency_ns: started.elapsed().as_nanos() as u64,
        results,
    }))
}

async fn health(State(app): State<Arc<App>>) -> Response {
    let (version, weights) = (env!("CARGO_PKG_VERSION"), app.moderator.weights_byte_size());
    Json(json!({ "status": "ok", "version": version, "preset": app.preset, "weights_bytes": weights })).into_response()
}

async fn metrics(State(app): State<Arc<App>>) -> Response {
    let [requests, blocked, flagged, ns] =
        [&app.requests, &app.blocked, &app.flagged, &app.total_ns].map(|m| m.load(Relaxed));
    let body = format!(
        "# HELP lofaniti_requests_total Total messages checked.\n\
         # TYPE lofaniti_requests_total counter\nlofaniti_requests_total {requests}\n\
         # HELP lofaniti_blocked_total Total messages blocked.\n\
         # TYPE lofaniti_blocked_total counter\nlofaniti_blocked_total {blocked}\n\
         # HELP lofaniti_flagged_total Total messages flagged.\n\
         # TYPE lofaniti_flagged_total counter\nlofaniti_flagged_total {flagged}\n\
         # HELP lofaniti_latency_ns_sum Cumulative engine check latency in nanoseconds.\n\
         # TYPE lofaniti_latency_ns_sum counter\nlofaniti_latency_ns_sum {ns}\n\
         # HELP lofaniti_avg_latency_ns Mean engine check latency since startup in nanoseconds.\n\
         # TYPE lofaniti_avg_latency_ns gauge\nlofaniti_avg_latency_ns {}\n",
        ns.checked_div(requests).unwrap_or(0)
    );
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], body).into_response()
}
