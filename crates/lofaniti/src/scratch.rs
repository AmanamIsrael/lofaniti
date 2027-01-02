//! One message, normalized and split into words. Kept per thread so that checks do not allocate.

use crate::normalize::{normalize, normalize_into};
use crate::tier0::{Class, Tier0Engine};

#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub start: usize,
    pub end: usize,
    /// What the word table says about this exact word.
    pub class: Option<Class>,
    /// The tenant allows this word, or a list already judged it. Later steps must not count it.
    pub exempt: bool,
}

#[derive(Default)]
pub struct Scratch {
    /// Accents and styling removed. Digits, symbols and case are still there.
    pub folded: String,
    /// Fully normalized, with one space added at each end.
    pub norm: Vec<u8>,
    pub tokens: Vec<Token>,
    pub sounds: Vec<u8>,
    pub sound_ends: Vec<usize>,
}

impl Scratch {
    pub fn load(&mut self, text: &str, tier0: &Tier0Engine) {
        self.norm.clear();
        self.norm.push(b' ');
        normalize_into(text, &mut self.folded, &mut self.norm);
        self.norm.push(b' ');
        self.tokens.clear();
        for (start, end) in word_spans(&self.norm) {
            let class = tier0.class_of(&self.norm[start..end]);
            self.tokens.push(Token { start, end, class, exempt: false });
        }
        if self.folded.as_bytes().iter().any(|&b| b == b'#' || b == b'/') {
            self.exempt_opaque_literals();
        }
    }

    /// CSS hex colors (`#b00b55`) and random mixed-case/alphanumeric URL IDs (`youtu.be/fUcKx9aQ1Zs`)
    /// are opaque identifiers, not words.
    fn exempt_opaque_literals(&mut self) {
        let mut skip: Vec<Vec<u8>> = Vec::new();
        for chunk in self.folded.split_whitespace() {
            let clean = chunk.trim_matches(|c: char| {
                matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | ':' | '"' | '\'' | '.')
            });
            if is_hex_color(clean) {
                let norm = normalize(&clean[1..]);
                skip.extend(word_spans(norm.as_bytes()).map(|(a, b)| norm.as_bytes()[a..b].to_vec()));
                continue;
            }
            if let Some(path) = url_path_after_host(clean) {
                for seg in path.split(['/', '?', '&', '=', '#']) {
                    if is_opaque_url_segment(seg) {
                        let norm = normalize(seg);
                        skip.extend(word_spans(norm.as_bytes()).map(|(a, b)| norm.as_bytes()[a..b].to_vec()));
                    }
                }
            }
        }
        if !skip.is_empty() {
            let Scratch { norm, tokens, .. } = self;
            for t in tokens {
                if skip.iter().any(|w| w.as_slice() == &norm[t.start..t.end]) {
                    t.exempt = true;
                }
            }
        }
    }

    pub fn word(&self, i: usize) -> &[u8] {
        &self.norm[self.tokens[i].start..self.tokens[i].end]
    }
}

/// `#b00b55`, `#f00`, `#dead00ff`: 3/4/6/8 hex digits with at least one digit.
pub(crate) fn is_hex_color(s: &str) -> bool {
    let Some(hex) = s.strip_prefix('#') else { return false };
    matches!(hex.len(), 3 | 4 | 6 | 8)
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
        && hex.bytes().any(|b| b.is_ascii_digit())
}

/// Random base64/alphanumeric or long hex ID inside a URL path (`fUcKx9aQ1Zs`, `a5Sh0L7`).
pub(crate) fn is_opaque_url_segment(seg: &str) -> bool {
    if seg.len() < 6 {
        return false;
    }
    let has_digit = seg.bytes().any(|b| b.is_ascii_digit());
    let has_upper = seg.bytes().any(|b| b.is_ascii_uppercase());
    let has_lower = seg.bytes().any(|b| b.is_ascii_lowercase());
    (has_digit && has_upper && has_lower) || (seg.len() >= 16 && seg.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Returns the path/query tail after a URL host (`https://youtu.be/...` or `discord.gg/...`).
pub(crate) fn url_path_after_host(s: &str) -> Option<&str> {
    let after_scheme = if let Some(i) = s.find("://") {
        let scheme = &s[..i];
        if scheme.is_empty() || !scheme.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
            return None;
        }
        &s[i + 3..]
    } else {
        s
    };
    let slash = after_scheme.find('/')?;
    let host = &after_scheme[..slash];
    let dot = host.rfind('.')?;
    let tld = &host[dot + 1..];
    let valid_host = dot > 0
        && (2..=6).contains(&tld.len())
        && tld.bytes().all(|b| b.is_ascii_alphabetic())
        && host.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':'));
    valid_host.then_some(&after_scheme[slash + 1..])
}

/// Words are runs of letters and digits. Every non-ASCII byte counts as a letter, because the
/// normalizer has already turned other scripts' punctuation into ASCII.
pub fn word_spans(text: &[u8]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let is_word = |b: &u8| b.is_ascii_alphanumeric() || *b >= 0x80;
    let mut at = 0;
    std::iter::from_fn(move || {
        let start = at + text[at..].iter().position(is_word)?;
        let end = start + text[start..].iter().position(|b| !is_word(b)).unwrap_or(text.len() - start);
        at = end;
        Some((start, end))
    })
}
