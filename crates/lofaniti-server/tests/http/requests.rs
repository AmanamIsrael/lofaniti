//! What a client sends, and what it gets back.

use crate::Server;

#[test]
fn a_body_that_cannot_be_read_is_an_error_and_never_allow() {
    let server = Server::start(&[]);
    for body in [
        "",
        "{",
        "{}",
        r#"{"text": null}"#,
        r#"{"text": 5}"#,
        r#"{"message": "hi"}"#,
        r#"{"text": "fuck you"#,
        r#"{"text": "a"} x"#,
        r#"{'text': 'a'}"#,
        r#"{"text": "\x"}"#,
    ] {
        let (status, answer) = server.post("/v1/check", body);
        assert_eq!(status, 400, "{body}");
        assert!(answer["error"].is_string() && answer["action"].is_null(), "{body}: {answer}");
    }
    for body in ["", "{}", "[", r#"{"texts": "fuck"}"#, r#"{"texts": ["a", null]}"#, "[1]"] {
        assert_eq!(server.post("/v1/batch", body).0, 400, "{body}");
    }
}

#[test]
fn abuse_is_found_in_every_encoding() {
    let server = Server::start(&[]);
    for body in [
        r#"{"text": "fuck you"}"#.as_bytes(),
        br#"{"user": {"text": "hi"}, "text": "fuck you", "n": [1, {"text": "x"}]}"#,
        br#"{"text": "\u0066\u0075ck you"}"#,
        // Half of an emoji, as JavaScript sends it after `slice`
        br#"{"text": "\ud83d fuck you"}"#,
        br#"{"text": "say \"hi\"\nfuck you"}"#,
        b"{\"text\": \"fuck you \xff\"}",
    ] {
        let (status, answer) = server.post("/v1/check", body);
        assert_eq!((status, answer["action"].as_str()), (200, Some("block")), "{}", String::from_utf8_lossy(body));
    }
    for (kind, body) in [
        ("text/plain", "fuck you"),
        ("text/plain; charset=utf-8", "{fuck you"),
        ("text/plain", r#"{"text": "hello", "other": "fuck you"}"#),
        ("application/x-www-form-urlencoded", "fuck you"),
    ] {
        let (status, answer) = server.send("POST", "/v1/check", &format!("Content-Type: {kind}\r\n"), body.as_bytes());
        assert!(status == 200 && answer.contains(r#""action":"block""#), "{kind}: {answer}");
    }
}

#[test]
fn wrong_methods_return_json_errors_and_metrics_expose_latency_sum() {
    let server = Server::start(&[]);
    let (status, body) = server.send("GET", "/v1/check", "", b"");
    assert_eq!(status, 405, "{body}");
    let err: serde_json::Value = serde_json::from_str(&body).expect("405 must return JSON");
    assert!(err["error"].is_string(), "{err}");

    let _ = server.post("/v1/check", r#"{"text": "hello"}"#);
    let (status, metrics) = server.send("GET", "/metrics", "", b"");
    assert_eq!(status, 200);
    assert!(metrics.contains("# HELP lofaniti_requests_total"), "{metrics}");
    assert!(metrics.contains("lofaniti_latency_ns_sum "), "{metrics}");
    assert!(metrics.contains("lofaniti_avg_latency_ns "), "{metrics}");
}

#[test]
fn a_batch_keeps_its_order() {
    let server = Server::start(&[]);
    for body in [r#"{"texts": ["good morning", "fuck you", ""]}"#, r#"["good morning", "fuck you", ""]"#] {
        let (status, answer) = server.post("/v1/batch", body);
        let actions: Vec<_> =
            answer["results"].as_array().unwrap().iter().map(|r| r["action"].as_str().unwrap()).collect();
        assert_eq!((status, actions), (200, vec!["allow", "block", "allow"]));
        assert_eq!((&answer["count"], &answer["blocked"]), (&3.into(), &1.into()));
    }
}
