//! Tier 0 nanosecond-to-microsecond word, phrase, obfuscation, and Token-Max detector.

use std::collections::{HashMap, HashSet};

use crate::hash::fx_hash_fast;
use crate::normalize::{collapse_repeats_into, is_evasion_sep};
use crate::phonetic::PhoneticEngine;
use crate::policy::Tier;
use crate::xor_filter::Xor16Filter;

#[derive(Clone, Debug)]
pub struct TokenMax4K {
    shift: u32,
    thresh: i32,
    weights: Vec<i8>,
}

impl TokenMax4K {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 12 {
            return Err("tokenmax blob too short".into());
        }
        let bits = u32::from_le_bytes(data[0..4].try_into().unwrap());
        let m = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let thresh = i32::from_le_bytes(data[8..12].try_into().unwrap());
        if data.len() != 12 + m {
            return Err(format!("tokenmax size mismatch: {} != {}", data.len(), 12 + m));
        }
        let weights: Vec<i8> = data[12..].iter().map(|&b| b as i8).collect();
        Ok(Self {
            shift: 64 - bits,
            thresh,
            weights,
        })
    }

    #[inline]
    pub fn is_profane_token(&self, tok: &[u8]) -> bool {
        if tok.len() < 4 || !tok.is_ascii() {
            return false;
        }
        let mut tbuf = [0u8; 130];
        let tlen = tok.len().min(128);
        tbuf[0] = b'<';
        tbuf[1..1 + tlen].copy_from_slice(&tok[..tlen]);
        tbuf[1 + tlen] = b'>';
        let full = &tbuf[..tlen + 2];
        let l = full.len();
        let mut acc = 0i32;
        for n in 2..=5usize {
            if l < n {
                continue;
            }
            let seed = n as u64;
            for i in 0..=(l - n) {
                let idx = (fx_hash_fast(&full[i..i + n], seed) >> self.shift) as usize;
                acc += unsafe { *self.weights.get_unchecked(idx) } as i32;
            }
        }
        acc > self.thresh
    }

    pub fn byte_size(&self) -> usize {
        12 + self.weights.len()
    }
}

#[derive(Clone, Debug)]
pub struct Tier0Engine {
    pub severe_words: Xor16Filter,
    pub collapsed_words: Xor16Filter,
    pub allow_words: Xor16Filter,
    pub token_max: TokenMax4K,
    /// O(1) first-word-hash indexed multi-word severe phrases (eliminates O(P * N) scan!).
    pub phrases_by_first: HashMap<u64, Vec<Vec<u8>>>,
    pub phrases_byte_size: usize,
    pub stems: Vec<Vec<u8>>,
    /// Audited Metaphone-lite phonetic matcher (catches "sok ma dik", "phuck u", "thunda faya ur papa").
    pub phonetic: PhoneticEngine,
}

pub struct Tier0Hit {
    pub tier: Tier,
    pub matched: String,
}

impl Tier0Engine {
    pub fn from_blobs(
        severe_bin: &[u8],
        collapsed_bin: &[u8],
        allow_bin: &[u8],
        tokmax_bin: &[u8],
        phrases_txt: &str,
        stems_txt: &str,
        phonetic_phrases_txt: &str,
        phonetic_words_txt: &str,
    ) -> Result<Self, String> {
        let severe_words = Xor16Filter::from_bytes(severe_bin)?;
        let collapsed_words = Xor16Filter::from_bytes(collapsed_bin)?;
        let allow_words = Xor16Filter::from_bytes(allow_bin)?;
        let token_max = TokenMax4K::from_bytes(tokmax_bin)?;
        let mut phrases_by_first: HashMap<u64, Vec<Vec<u8>>> = HashMap::new();
        let mut phrases_byte_size = 0usize;
        for line in phrases_txt.lines().map(str::trim).filter(|s| s.len() >= 4) {
            let bytes = line.as_bytes();
            let first_end = bytes.iter().position(|&b| !is_word_byte(b)).unwrap_or(bytes.len());
            if first_end >= 1 {
                let fh = fx_hash_fast(&bytes[..first_end], 99);
                phrases_byte_size += bytes.len();
                phrases_by_first.entry(fh).or_default().push(bytes.to_vec());
            }
        }
        let stems: Vec<Vec<u8>> = stems_txt
            .lines()
            .map(str::trim)
            .filter(|s| s.len() >= 4)
            .map(|s| s.as_bytes().to_vec())
            .collect();
        let phonetic = PhoneticEngine::from_texts(phonetic_phrases_txt, phonetic_words_txt);
        Ok(Self {
            severe_words,
            collapsed_words,
            allow_words,
            token_max,
            phrases_by_first,
            phrases_byte_size,
            stems,
            phonetic,
        })
    }

    pub fn byte_size(&self) -> usize {
        self.severe_words.byte_size()
            + self.collapsed_words.byte_size()
            + self.allow_words.byte_size()
            + self.token_max.byte_size()
            + self.phrases_byte_size
            + self.stems.iter().map(Vec::len).sum::<usize>()
            + self.phonetic.byte_size()
    }

    /// Fast censored-star check (`f*ck`, `s**t`, `b*tch`, `c*nt`, `a**hole`, `bullsh*t`, `m0therf*cker`).
    #[inline]
    fn check_censor_stars(raw: &str) -> Option<&'static str> {
        if !raw.as_bytes().contains(&b'*') {
            return None;
        }
        for tok in raw.split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '*' | '@' | '$' | '!' | '.' | '-' | '_')) {
            if !tok.as_bytes().contains(&b'*') || tok.len() < 3 || tok.len() > 24 {
                continue;
            }
            let mut low = [0u8; 24];
            let l = tok.len();
            for (i, b) in tok.bytes().enumerate() {
                low[i] = b.to_ascii_lowercase();
            }
            let w = &low[..l];
            let first = w[0];
            let last = w[l - 1];
            if first == b'f' && (last == b'k' || w.windows(2).any(|x| x == b"ck")) && l >= 4 {
                return Some("f*ck");
            }
            if first == b's' && last == b't' && l == 4 && (w[1] == b'h' || w[1] == b'*') {
                return Some("s**t");
            }
            if first == b'b' && l >= 5 && w.ends_with(b"tch") {
                return Some("b*tch");
            }
            if first == b'c' && last == b't' && l == 4 && w[2] == b'n' {
                return Some("c*nt");
            }
            if first == b'a' && (w.starts_with(b"a**") || w.starts_with(b"a$$") || w.starts_with(b"a*$")) {
                return Some("a**");
            }
            if w.starts_with(b"bullsh") || w.starts_with(b"m0therf") || w.starts_with(b"motherf") {
                return Some("censored_compound");
            }
            if first == b'w' && l >= 5 && w[1] == b'h' && w.ends_with(b"re") {
                return Some("wh*re");
            }
        }
        None
    }

    /// Detect spaced/punctuated letter runs like `f u c k`, `s.h.i.t`, `a s h a w o`, `o.l.o.s.h.o`.
    #[inline]
    fn check_spaced_evasion(&self, norm: &[u8]) -> Option<Tier0Hit> {
        let len = norm.len();
        let mut i = 0usize;
        let mut joined = [0u8; 32];
        let mut collapsed = [0u8; 32];

        while i + 4 < len {
            // Start of a single ASCII letter surrounded by boundaries/separators
            if norm[i].is_ascii_lowercase()
                && (i == 0 || !norm[i - 1].is_ascii_alphanumeric())
                && is_evasion_sep(norm[i + 1])
            {
                let mut j = i;
                let mut k = 0usize;
                while j < len && norm[j].is_ascii_lowercase() && k < joined.len() {
                    joined[k] = norm[j];
                    k += 1;
                    if j + 2 < len && is_evasion_sep(norm[j + 1]) && norm[j + 2].is_ascii_lowercase() {
                        // Ensure the next letter is also a single char (not start of a normal word)
                        if j + 3 == len || !norm[j + 3].is_ascii_alphanumeric() {
                            j += 2;
                            continue;
                        }
                    }
                    break;
                }
                if k >= 3 {
                    let cand = &joined[..k];
                    if !self.allow_words.contains(cand) {
                        if self.severe_words.contains(cand) {
                            return Some(Tier0Hit {
                                tier: Tier::Tier0Obfuscation,
                                matched: String::from_utf8_lossy(cand).into_owned(),
                            });
                        }
                        let cl = collapse_repeats_into(cand, &mut collapsed);
                        if cl >= 4 && self.collapsed_words.contains(&collapsed[..cl]) {
                            return Some(Tier0Hit {
                                tier: Tier::Tier0Obfuscation,
                                matched: String::from_utf8_lossy(&collapsed[..cl]).into_owned(),
                            });
                        }
                    }
                }
                i = j + 1;
            } else {
                i += 1;
            }
        }
        None
    }

    /// Check normalized padded buffer `padded` (`b" " + norm + b" "`) and raw text.
    #[inline]
    pub fn check(
        &self,
        raw: &str,
        padded: &[u8],
        extra_allow: &HashSet<String>,
    ) -> Option<Tier0Hit> {
        let norm = &padded[1..padded.len() - 1];

        // Context guard for literal benign dog breeding phrase
        let has_benign_bitch = find_subslice(norm, b"female bitch").is_some()
            || find_subslice(norm, b"bitch dog").is_some()
            || find_subslice(norm, b"bitch who").is_some();

        // 1. Censored stars (`f*ck`, `s**t`, `c*nt`)
        if let Some(m) = Self::check_censor_stars(raw) {
            return Some(Tier0Hit {
                tier: Tier::Tier0Obfuscation,
                matched: m.to_string(),
            });
        }

        // 2. Spaced-letter evasion (`f u c k`, `s.h.i.t`, `a s h a w o`)
        if let Some(hit) = self.check_spaced_evasion(norm) {
            return Some(hit);
        }

        // 3. Single-pass token scan: O(1) first-word phrase check -> allowlist -> XOR16 -> stems -> Token-Max 4K
        let mut collapsed_buf = [0u8; 64];
        let mut i = 0usize;
        let len = norm.len();
        let has_space = norm.contains(&b' ');
        while i < len {
            while i < len && !is_word_byte(norm[i]) {
                i += 1;
            }
            let start = i;
            while i < len && is_word_byte(norm[i]) {
                i += 1;
            }
            let tok = &norm[start..i];
            if tok.is_empty() {
                continue;
            }

            // O(1) multi-word severe phrase check triggered ONLY if this token starts a known phrase!
            // Checked for 1-char tokens too so "i go end you" and "u dey mad" match in nanoseconds.
            if has_space && !self.phrases_by_first.is_empty() {
                let fh = fx_hash_fast(tok, 99);
                if let Some(cands) = self.phrases_by_first.get(&fh) {
                    let rem = &norm[start..];
                    for ph in cands {
                        if rem.len() >= ph.len() && &rem[..ph.len()] == ph.as_slice() {
                            let right_ok =
                                rem.len() == ph.len() || !is_word_byte(rem[ph.len()]);
                            if right_ok {
                                return Some(Tier0Hit {
                                    tier: Tier::Tier0Phrase,
                                    matched: String::from_utf8_lossy(ph).into_owned(),
                                });
                            }
                        }
                    }
                }
            }

            if tok.len() < 3 {
                continue;
            }
            if has_benign_bitch && tok == b"bitch" {
                continue;
            }
            if self.allow_words.contains(tok) {
                continue;
            }
            if !extra_allow.is_empty() {
                if let Ok(s) = std::str::from_utf8(tok) {
                    if extra_allow.contains(s) {
                        continue;
                    }
                }
            }

            if self.severe_words.contains(tok) {
                return Some(Tier0Hit {
                    tier: Tier::Tier0Word,
                    matched: String::from_utf8_lossy(tok).into_owned(),
                });
            }

            if tok.is_ascii() {
                let cl = collapse_repeats_into(tok, &mut collapsed_buf);
                if cl >= 4 && self.collapsed_words.contains(&collapsed_buf[..cl]) {
                    return Some(Tier0Hit {
                        tier: Tier::Tier0Obfuscation,
                        matched: String::from_utf8_lossy(&collapsed_buf[..cl]).into_owned(),
                    });
                }
                if tok.len() >= 5 {
                    for st in &self.stems {
                        if find_subslice(tok, st).is_some() {
                            return Some(Tier0Hit {
                                tier: Tier::Tier0Word,
                                matched: String::from_utf8_lossy(tok).into_owned(),
                            });
                        }
                    }
                    if self.token_max.is_profane_token(tok) {
                        return Some(Tier0Hit {
                            tier: Tier::Tier0TokenMax,
                            matched: String::from_utf8_lossy(tok).into_owned(),
                        });
                    }
                }
            }
        }

        // 4. Audited Metaphone-lite phonetic signature pass ("sok ma dik", "motha foka", "thunda faya ur papa")
        if let Some(hit) = self.phonetic.check(norm, &self.allow_words, extra_allow) {
            return Some(hit);
        }

        None
    }
}

#[inline(always)]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80
}

#[inline(always)]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let limit = haystack.len() - needle.len();
    let mut i = 0;
    while i <= limit {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}
