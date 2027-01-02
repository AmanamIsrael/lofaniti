//! One message, normalized and split into words. Kept per thread so that checks do not allocate.

use crate::normalize::normalize_into;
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
    }

    pub fn word(&self, i: usize) -> &[u8] {
        &self.norm[self.tokens[i].start..self.tokens[i].end]
    }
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
