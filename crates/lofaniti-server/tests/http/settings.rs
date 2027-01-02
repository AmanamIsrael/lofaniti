//! Settings from the environment.

use crate::{command, Server};

#[test]
fn a_wrong_setting_stops_the_server() {
    for setting in [("LOFANITI_PRESET", "strct"), ("LOFANITI_BLOCKLIST", "spam,!!!"), ("LOFANITI_ADDR", "nowhere")] {
        let output = command(&[setting]).output().unwrap();
        assert!(!output.status.success() && !output.stderr.is_empty(), "{setting:?}");
    }
}

#[test]
fn lists_and_preset_apply() {
    let server = Server::start(&[
        ("LOFANITI_PRESET", "Permissive"),
        ("LOFANITI_BLOCKLIST", "zorbo coin, 傻瓜"),
        ("LOFANITI_ALLOWLIST", "nigger"),
    ]);
    let action =
        |text: &str| server.post("/v1/check", serde_json::json!({ "text": text }).to_string()).1["action"].clone();
    assert_eq!(action("buy ZORBO  coin"), "block");
    assert_eq!(action("你真是个傻瓜吧"), "block");
    assert_eq!(action("this is fucking great"), "flag");
    assert_ne!(action("nigger"), "block");
    let (_, health) = server.send("GET", "/health", "", b"");
    assert!(health.contains(r#""preset":"permissive""#), "{health}");
}

#[test]
fn the_api_key_guards_the_v1_routes() {
    let server = Server::start(&[("LOFANITI_API_KEY", "s3cret")]);
    let status = |path, header: &str| server.send("POST", path, header, br#"{"text": "hi"}"#).0;
    for wrong in ["", "X-API-Key: s3cre\r\n", "X-API-Key: s3creT\r\n", "Authorization: Basic s3cret\r\n"] {
        assert_eq!(status("/v1/check", wrong), 401, "{wrong}");
    }
    for right in ["X-API-Key: s3cret\r\n", "Authorization: Bearer s3cret\r\n", "Authorization: bearer s3cret\r\n"] {
        assert_eq!(status("/v1/check", right), 200, "{right}");
    }
    assert_eq!(server.send("GET", "/health", "", b"").0, 200);
}
