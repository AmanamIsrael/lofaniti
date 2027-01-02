//! Presets and per-tenant word lists.

use lofaniti::{Action, Config, Moderator, PolicyPreset, Severity, Tier, Verdict};

fn with(allow: &[&str], block: &[&str]) -> Moderator {
    let config = Config {
        extra_allowlist: allow.iter().map(|t| t.to_string()).collect(),
        extra_blocklist: block.iter().map(|t| t.to_string()).collect(),
        ..Config::default()
    };
    crate::moderator(config).unwrap()
}

fn assert_custom_block(v: Verdict, text: &str) {
    assert_eq!((v.action, v.tier), (Action::Block, Tier::CustomBlocklist), "{text}");
}

#[test]
fn blocklist_ignores_case_accents_and_disguises() {
    let m = with(&[], &["Café Zorbo", "Zorbo Coin", "傻瓜", "ЗОРБО"]);
    for text in [
        "cafe zorbo",
        "I love CAFÉ   ZORBO!",
        "buy zorbo-coin now",
        "buy z\u{200B}orbo coin",
        "你真是个傻瓜吧",
        "купи зорбо сейчас",
    ] {
        assert_custom_block(m.check(text), text);
    }
    for text in ["zorbo", "coin zorbo", "zorbo coinage", "zorbo. Coin"] {
        assert_ne!(m.check(text).tier, Tier::CustomBlocklist, "{text}");
    }
}

#[test]
fn allowlist_covers_words_phrases_and_disguises() {
    let m = with(&["fuck", "Big Ashawo", "傻逼"], &[]);
    for text in ["fuck", "what the FUCK", "f*ck this", "f u c k", "big ashawo", "傻逼"] {
        assert_ne!(m.check(text).action, Action::Block, "{text}");
    }
    // An allowed word does not protect the rest of the message.
    for text in ["fuck this shit", "you ashawo", "f*ck you nigger", "f*ck this sh*t"] {
        assert_eq!(m.check(text).action, Action::Block, "{text}");
    }
}

#[test]
fn a_blocked_term_wins_over_an_allowed_one() {
    let m = with(&["zorbo"], &["zorbo"]);
    assert_custom_block(m.check("zorbo"), "zorbo");
}

#[test]
fn a_list_entry_that_cannot_match_is_an_error() {
    for term in ["", "  ", "!!!", "\u{200B}"] {
        let config = Config { extra_blocklist: vec![term.into()], ..Config::default() };
        assert!(crate::moderator(config).is_err(), "{term:?}");
        let config = Config { extra_allowlist: [term.to_string()].into(), ..Config::default() };
        assert!(crate::moderator(config).is_err(), "{term:?}");
    }
}

#[test]
fn permissive_flags_swearing_and_blocks_severe_abuse() {
    let m = crate::moderator(Config::from_preset(PolicyPreset::Permissive)).unwrap();
    for text in ["this is fucking great", "holy shit that was close", "wow sh!t happens"] {
        let v = m.check(text);
        assert_eq!((v.action, v.severity), (Action::Flag, Severity::Moderate), "{text}: {v:?}");
    }
    for text in ["you are a nigger", "go and kys", "thunder fire your papa", "nice shit you nigger"] {
        assert_eq!(m.check(text).action, Action::Block, "{text}");
    }
}

#[test]
fn a_reported_insult_is_flagged() {
    let m = crate::default_moderator();
    for text in ["He called me a bitch at work and I cried", "Someone wrote nigger on my locker, please help"] {
        let v = m.check(text);
        assert_eq!(v.action, Action::Flag, "{text}: {v:?}");
    }
    assert_eq!(m.check("I called you a bitch, bitch").action, Action::Block);
}

#[test]
fn invalid_thresholds_are_rejected() {
    for (flag, block) in [(-0.1, 0.5), (0.5, 1.1), (0.8, 0.4), (f32::NAN, 0.5), (0.5, f32::NAN), (0.5, f32::INFINITY)] {
        let config = Config { flag_threshold: flag, block_threshold: block, ..Config::default() };
        assert!(crate::moderator(config).is_err(), "({flag}, {block})");
    }
    let equal = Config { flag_threshold: 0.5, block_threshold: 0.5, ..Config::default() };
    assert!(crate::moderator(equal).is_ok());
}

#[test]
fn from_dir_loads_weights_and_rejects_missing_dir() {
    let m = Moderator::from_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/weights"), Config::default()).unwrap();
    assert_eq!(m.check("thunder fire your papa").action, Action::Block);
    assert_eq!(m.check("How far my guy, no wahala").action, Action::Allow);
    assert!(Moderator::from_dir("/nonexistent/lofaniti/weights", Config::default()).is_err());
}

#[cfg(feature = "serde")]
#[test]
fn serde_matches_string_names_and_round_trips() {
    use lofaniti::LanguageRoute;

    for action in [Action::Allow, Action::Flag, Action::Block] {
        assert_eq!(serde_json::to_value(action).unwrap(), action.as_str());
        assert_eq!(serde_json::from_value::<Action>(serde_json::json!(action.as_str())).unwrap(), action);
    }
    for sev in [Severity::None, Severity::Mild, Severity::Moderate, Severity::Severe] {
        assert_eq!(serde_json::to_value(sev).unwrap(), sev.as_str());
        assert_eq!(serde_json::from_value::<Severity>(serde_json::json!(sev.as_str())).unwrap(), sev);
    }
    for tier in
        [Tier::CustomBlocklist, Tier::Tier0Word, Tier::Tier0Phrase, Tier::Tier0Obfuscation, Tier::Tier1Multilingual]
    {
        assert_eq!(serde_json::to_value(tier).unwrap(), tier.as_str());
        assert_eq!(serde_json::from_value::<Tier>(serde_json::json!(tier.as_str())).unwrap(), tier);
    }
    for route in [LanguageRoute::Global, LanguageRoute::AfricanOrPidgin] {
        assert_eq!(serde_json::to_value(route).unwrap(), route.as_str());
        assert_eq!(serde_json::from_value::<LanguageRoute>(serde_json::json!(route.as_str())).unwrap(), route);
    }
    let m = crate::default_moderator();
    let v = m.check("thunder fire your papa");
    let json = serde_json::to_string(&v).unwrap();
    let decoded: Verdict = serde_json::from_str(&json).unwrap();
    assert_eq!((decoded.action, decoded.severity, decoded.tier), (v.action, v.severity, v.tier));
    assert_eq!(decoded.matched, v.matched);

    let cfg = Config::from_preset(PolicyPreset::Strict);
    let decoded_cfg: Config = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
    assert_eq!((decoded_cfg.flag_threshold, decoded_cfg.block_threshold), (cfg.flag_threshold, cfg.block_threshold));
}

#[test]
fn stricter_presets_never_allow_more() {
    let engines = [PolicyPreset::Permissive, PolicyPreset::Balanced, PolicyPreset::Strict]
        .map(|p| crate::moderator(Config::from_preset(p)).unwrap());
    let rank = |a: Action| match a {
        Action::Allow => 0,
        Action::Flag => 1,
        Action::Block => 2,
    };
    let text = [include_str!("../scenarios/clean.tsv"), include_str!("../scenarios/toxic.tsv")].concat();
    for line in text.lines() {
        let ranks = engines.each_ref().map(|m| rank(m.check(line).action));
        assert!(ranks.is_sorted(), "{line}: {ranks:?}");
    }
}
