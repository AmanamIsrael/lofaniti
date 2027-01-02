//! Tier 1: a linear model over char-aligned within-word n-grams and words, plus a small language router.
//!
//! Training reads its features from `for_each_feature` through `lofaniti features`, so there is
//! no second implementation that can drift.

use std::borrow::Cow;

use crate::hash::{finish, pair, start, step};
use crate::policy::LanguageRoute;
use crate::scratch::Scratch;
use crate::tier0::Class;

/// A long message is scored as overlapping stretches of this many characters, and the worst one
/// counts. Padding cannot bury an insult.
const WINDOW: usize = 192;
const BLOCK: usize = 32;
const MIN_FEATURES: i32 = 4;
/// Shrinks the score of very short messages, which have little evidence.
const DAMPING: f32 = 16.0;
/// Bit flag in the header's `bits` field indicating signed-square-root int8 quantization.
const SQRT_QUANT_FLAG: u32 = 1 << 31;
const SQRT_LUT_SCALE: f32 = 4096.0;

#[inline]
fn is_cjk_like(c: char) -> bool {
    matches!(c as u32, 0x0E00..=0x0E7F | 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7A3)
}

#[inline]
fn step_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = step(h, b);
    }
    h
}

/// Calls `f(char position, hash, weight)` for each feature of the message.
#[inline]
pub fn for_each_feature(s: &Scratch, mut f: impl FnMut(usize, u64, i32)) {
    let (mut prev, mut prev2) = (None, None);
    let mut char_pos = 0usize;
    let mut last_byte = 0usize;
    for t in &s.tokens {
        char_pos += t.start.saturating_sub(last_byte);
        let pos = char_pos;
        let bytes = &s.norm[t.start..t.end];
        last_byte = t.end;
        if t.exempt {
            char_pos += if bytes.is_ascii() {
                bytes.len()
            } else {
                std::str::from_utf8(bytes).map_or(bytes.len(), |x| x.chars().count())
            };
            (prev, prev2) = (None, None);
            continue;
        }
        let allow_ngrams = t.class != Some(Class::Allow);
        if bytes.is_ascii() {
            let word = finish(step_bytes(start(1), bytes));
            f(pos, word, 2);
            if let Some(p) = prev {
                f(pos, pair(p, word, false), 2);
            }
            if let Some(p) = prev2 {
                f(pos, pair(p, word, true), 2);
            }
            (prev2, prev) = (prev, Some(word));
            if allow_ngrams {
                ascii_word_ngrams(bytes, pos, &mut f);
            }
            char_pos += bytes.len();
            continue;
        }
        let Ok(text) = std::str::from_utf8(bytes) else {
            char_pos += bytes.len();
            (prev, prev2) = (None, None);
            continue;
        };
        if text.chars().any(is_cjk_like) {
            (prev, prev2) = (None, None);
            if allow_ngrams {
                char_pos += cjk_ngrams(text, pos, &mut f);
            } else {
                char_pos += text.chars().count();
            }
            continue;
        }
        let word = finish(step_bytes(start(1), bytes));
        f(pos, word, 2);
        if let Some(p) = prev {
            f(pos, pair(p, word, false), 2);
        }
        if let Some(p) = prev2 {
            f(pos, pair(p, word, true), 2);
        }
        (prev2, prev) = (prev, Some(word));
        if allow_ngrams {
            char_pos += unicode_word_ngrams(text, pos, &mut f);
        } else {
            char_pos += text.chars().count();
        }
    }
}

/// Within-word 3..=5 char n-grams with virtual space boundaries (`" word "`).
#[inline]
fn ascii_word_ngrams(word: &[u8], base: usize, f: &mut impl FnMut(usize, u64, i32)) {
    let len = word.len();
    // Padded length is `len + 2`: index 0 is leading ' ', 1..=len is word, len+1 is trailing ' '.
    let plen = len + 2;
    let byte_at = |idx: usize| if idx == 0 || idx == len + 1 { b' ' } else { word[idx - 1] };
    for i in 0..plen {
        let max_n = (plen - i).min(5);
        if max_n < 3 {
            break;
        }
        let mut h = start(3);
        let at = base + i.saturating_sub(1).min(len.saturating_sub(1));
        for n in 0..max_n {
            h = step(h, byte_at(i + n));
            if n >= 2 {
                f(at, finish(h), 1);
            }
        }
    }
}

/// Space-less scripts (Chinese, Japanese, Thai, Korean): char-aligned 1..=3 char n-grams.
/// Returns the character count of `text`.
#[inline]
fn cjk_ngrams(text: &str, base: usize, f: &mut impl FnMut(usize, u64, i32)) -> usize {
    let mut n_chars = 0usize;
    for (rel_at, _) in text.char_indices() {
        let at = base + n_chars;
        n_chars += 1;
        let rest = &text[rel_at..];
        let mut h = start(4);
        for (k, (ci, ch)) in rest.char_indices().take(3).enumerate() {
            let cb = &rest.as_bytes()[ci..ci + ch.len_utf8()];
            h = step_bytes(h, cb);
            f(at, finish(h), if k == 0 { 1 } else { 2 });
        }
    }
    n_chars
}

/// Space-separated non-ASCII scripts (Arabic, Hebrew, Cyrillic, Hindi, Amharic): char-aligned 2..=5 `char_wb`.
/// Returns the character count of `text`.
#[inline]
fn unicode_word_ngrams(text: &str, base: usize, f: &mut impl FnMut(usize, u64, i32)) -> usize {
    // Emit leading space + 1..4 chars (n = 2..=5).
    {
        let mut h = step(start(3), b' ');
        for (k, (ci, ch)) in text.char_indices().take(4).enumerate() {
            h = step_bytes(h, &text.as_bytes()[ci..ci + ch.len_utf8()]);
            if k >= 1 {
                f(base, finish(h), 1);
            }
        }
    }
    // Emit interior and trailing-space n-grams (2..=5 chars).
    let mut n_chars = 0usize;
    for (rel_at, _) in text.char_indices() {
        let at = base + n_chars;
        n_chars += 1;
        let rest = &text[rel_at..];
        let mut h = start(3);
        let mut count = 0usize;
        for (ci, ch) in rest.char_indices().take(5) {
            h = step_bytes(h, &rest.as_bytes()[ci..ci + ch.len_utf8()]);
            count += 1;
            if count >= 2 {
                f(at, finish(h), 1);
            }
        }
        if count < 5 {
            // Trailing space boundary completes n-gram of length `count + 1` (in 2..=5).
            h = step(h, b' ');
            f(at, finish(h), 1);
        }
    }
    n_chars
}

/// `[bits: u32][scale: f32][bias: f32][weights: i8 * 2^bits]`, little-endian.
/// If bit 31 of `bits` is set, weights use signed-square-root quantization with `scale = max|w|`.
#[derive(Clone, Debug)]
struct Linear {
    shift: u32,
    scale: f32,
    bias: f32,
    lut: [i32; 256],
    weights: Cow<'static, [u8]>,
}

impl Linear {
    fn from_bytes(data: Cow<'static, [u8]>) -> Result<Self, String> {
        let word = |i: usize| data.get(i * 4..i * 4 + 4).map(|b| b.try_into().expect("four bytes"));
        let (Some(bits_raw), Some(scale_raw), Some(bias)) = (word(0), word(1), word(2)) else {
            return Err("model file is too short".into());
        };
        let (bits_raw, scale_raw, bias) =
            (u32::from_le_bytes(bits_raw), f32::from_le_bytes(scale_raw), f32::from_le_bytes(bias));
        let sqrt_quant = (bits_raw & SQRT_QUANT_FLAG) != 0;
        let bits = bits_raw & !SQRT_QUANT_FLAG;
        if !(8..=24).contains(&bits) || data.len() != 12 + (1 << bits) {
            return Err(format!("model file has {} bytes, which does not fit {bits} bits", data.len()));
        }
        let mut lut = [0i32; 256];
        let scale = if sqrt_quant {
            for (b, slot) in lut.iter_mut().enumerate() {
                let q = b as u8 as i8 as f32;
                let norm = q / 127.0;
                *slot = (q.signum() * norm * norm * SQRT_LUT_SCALE).round() as i32;
            }
            scale_raw / SQRT_LUT_SCALE
        } else {
            for (b, slot) in lut.iter_mut().enumerate() {
                *slot = b as u8 as i8 as i32;
            }
            scale_raw
        };
        let weights = match data {
            Cow::Borrowed(d) => Cow::Borrowed(&d[12..]),
            Cow::Owned(mut d) => Cow::Owned(d.split_off(12)),
        };
        Ok(Self { shift: 64 - bits, scale, bias, lut, weights })
    }

    #[inline(always)]
    fn weight(&self, hash: u64) -> i32 {
        self.lut[self.weights[(hash >> self.shift) as usize] as usize]
    }

    fn logit(&self, sum: Sum) -> f32 {
        self.scale * sum.total as f32 / (sum.count as f32 + DAMPING).sqrt() + self.bias
    }
}

#[derive(Clone, Copy, Default)]
struct Sum {
    total: i64,
    count: i32,
}

impl Sum {
    #[inline(always)]
    fn add(&mut self, weight: i32, times: i32) {
        self.total += weight as i64 * times as i64;
        self.count += times;
    }
}

#[derive(Clone, Debug)]
pub struct Tier1Engine {
    toxicity: Linear,
    router: Linear,
}

impl Tier1Engine {
    pub fn from_blobs(toxicity: Cow<'static, [u8]>, router: Cow<'static, [u8]>) -> Result<Self, String> {
        Ok(Self { toxicity: Linear::from_bytes(toxicity)?, router: Linear::from_bytes(router)? })
    }

    pub fn byte_size(&self) -> usize {
        24 + self.toxicity.weights.len() + self.router.weights.len()
    }

    /// Log-odds that the message is abusive, and its language group.
    pub fn score(&self, s: &Scratch) -> (f32, LanguageRoute) {
        const SMALL: usize = WINDOW / BLOCK * 4;
        let max_blocks = s.norm.len().div_ceil(BLOCK);
        let (mut small, mut large) = ([Sum::default(); SMALL], Vec::new());
        let blocks_all = if max_blocks <= SMALL {
            &mut small[..max_blocks]
        } else {
            large.resize(max_blocks, Sum::default());
            &mut large[..]
        };
        let mut language = Sum::default();
        let mut used_blocks = 1usize;
        for_each_feature(s, |at, hash, times| {
            let b = at / BLOCK;
            used_blocks = used_blocks.max(b + 1);
            blocks_all[b].add(self.toxicity.weight(hash), times);
            language.add(self.router.weight(hash), times);
        });
        let blocks = &blocks_all[..used_blocks];

        let mut worst = f32::NEG_INFINITY;
        let score_scale = |win_blocks: usize, penalty: f32| -> f32 {
            let size = win_blocks.min(blocks.len());
            let n_windows = blocks.len().saturating_sub(size) + 1;
            let best = blocks
                .windows(size)
                .map(|w| {
                    w.iter().fold(Sum::default(), |a, b| Sum { total: a.total + b.total, count: a.count + b.count })
                })
                .filter(|sum| sum.count >= MIN_FEATURES)
                .map(|sum| self.toxicity.logit(sum))
                .fold(f32::NEG_INFINITY, f32::max);
            if n_windows > 1 {
                best - penalty * (n_windows as f32).ln()
            } else {
                best
            }
        };
        worst = worst.max(score_scale(WINDOW / BLOCK, 0.12));
        // On long messages, also inspect tighter 128-char (>192 chars) and 96-char (>256 chars) windows.
        if blocks.len() > WINDOW / BLOCK {
            worst = worst.max(score_scale(4, 0.25));
            if blocks.len() > 8 {
                worst = worst.max(score_scale(3, 0.36));
            }
        }
        let route =
            if self.router.logit(language) > 0.0 { LanguageRoute::AfricanOrPidgin } else { LanguageRoute::Global };
        (worst.max(-20.0), route)
    }
}

pub fn probability(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}
