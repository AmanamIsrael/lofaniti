//! One client must not be able to use up the server.

use crate::Server;
use std::io::{Read, Write};
use std::time::{Duration, Instant};

#[test]
fn large_bodies_and_batches_are_refused() {
    let server = Server::start(&[]);
    let text = |bytes: usize| format!(r#"{{"text": "{}"}}"#, "a ".repeat(bytes / 2));
    assert_eq!(server.post("/v1/check", text(60_000)).0, 200);
    assert_eq!(server.post("/v1/check", text(70_000)).0, 413);
    assert_eq!(server.post("/v1/batch", serde_json::to_vec(&vec!["hi"; 512]).unwrap()).0, 200);
    assert_eq!(server.post("/v1/batch", serde_json::to_vec(&vec!["hi"; 513]).unwrap()).0, 400);
}

#[test]
fn headers_without_an_end_are_cut_off() {
    let server = Server::start(&[]);
    let mut stream = server.connect();
    stream.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
    stream.write_all(b"GET / HTTP/1.1\r\n").unwrap();
    let sent = (0..1000)
        .take_while(|i| stream.write_all(format!("X-{i}: {}\r\n", "a".repeat(8000)).as_bytes()).is_ok())
        .count();
    assert!(sent < 1000, "the server read 8 MB of headers");
}

#[test]
fn idle_connections_do_not_block_others() {
    let server = Server::start(&[]);
    let idle: Vec<_> = (0..100).map(|_| server.connect()).collect();
    for mut stream in &idle {
        stream.write_all(b"POST /v1/check HTTP/1.1\r\nContent-Length: 100\r\n\r\n").unwrap();
    }
    let started = Instant::now();
    assert_eq!(server.post("/v1/check", r#"{"text": "hi"}"#).0, 200);
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn a_stop_signal_ends_the_server_cleanly() {
    let mut server = Server::start(&[]);
    let mut idle = server.connect();
    let pid = server.process.id().to_string();
    assert!(std::process::Command::new("kill").args(["-TERM", &pid]).status().unwrap().success());
    assert!(server.process.wait().unwrap().success());
    assert_eq!(idle.read(&mut [0; 8]).unwrap_or(0), 0);
}
