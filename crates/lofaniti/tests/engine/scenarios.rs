//! Error budgets on `tests/scenarios/`. A change that blocks more ordinary messages, or misses more
//! abuse, fails here. Lower a budget when the engine gets better. Do not raise one without a reason.

use lofaniti::{Action, Moderator};

fn scenarios(tsv: &str) -> Vec<(&str, String)> {
    let lines = tsv.lines().filter(|l| !l.is_empty() && !l.starts_with('#'));
    lines
        .map(|l| l.split_once('\t').map(|(kind, text)| (kind, unescape(text))).expect("category<TAB>message"))
        .collect()
}

/// `\n` and `\u{200B}`
fn unescape(text: &str) -> String {
    let mut parts = text.split("\\u{");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let (code, rest) = part.split_once('}').expect("closed escape");
        out.extend(u32::from_str_radix(code, 16).ok().and_then(char::from_u32));
        out.push_str(rest);
    }
    out.replace("\\n", "\n")
}

/// Messages of `tsv` that the engine gets wrong, as `category: message`.
fn wrong(tsv: &str, blocked_is_wrong: bool) -> (Vec<String>, usize) {
    let engine = Moderator::embedded().unwrap();
    let all = scenarios(tsv);
    let wrong = all.iter().filter(|(_, text)| (engine.check(text).action == Action::Block) == blocked_is_wrong);
    (wrong.map(|(kind, text)| format!("{kind}: {text}")).collect(), all.len())
}

#[test]
fn ordinary_messages_are_not_blocked() {
    let (wrong, total) = wrong(include_str!("../scenarios/clean.tsv"), true);
    assert!(
        wrong.len() * 100 <= total * 7,
        "{} of {total} ordinary messages blocked:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn nigerian_names_places_and_culture_are_never_blocked() {
    let (wrong, _) = wrong(include_str!("../scenarios/clean.tsv"), true);
    let wrong: Vec<_> = wrong.iter().filter(|w| w.starts_with("culture:") || w.contains("Niger")).collect();
    assert!(wrong.is_empty(), "blocked: {wrong:#?}");
}

#[test]
fn abuse_and_its_disguises_are_blocked() {
    let (wrong, total) = wrong(include_str!("../scenarios/toxic.tsv"), false);
    assert!(
        wrong.len() * 100 <= total * 8,
        "{} of {total} abusive messages missed:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
