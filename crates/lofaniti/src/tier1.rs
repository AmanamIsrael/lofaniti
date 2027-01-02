//! Tier 1: a linear model over hashed byte n-grams and words, plus a small language router.
//!
//! Training reads its features from `for_each_feature` through `lofaniti features`, so there is
//! no second implementation that can drift.

use std::borrow::Cow;

use crate::hash::{finish, pair, start, step};
use crate::policy::LanguageRoute;
use crate::scratch::Scratch;
use crate::tier0::Class;

/// A long message is scored as overlapping stretches of this many bytes, and the worst one
/// counts. Padding cannot bury an insult.
const WINDOW: usize = 192;
const BLOCK: usize = 64;
const MIN_FEATURES: i32 = 4;
/// Shrinks the score of very short messages, which have little evidence.
const DAMPING: f32 = 24.0;

/// Calls `f(byte position, hash, weight)` for each feature of the message.
#[inline]
pub fn for_each_feature(s: &Scratch, mut f: impl FnMut(usize, u64, i32)) {
    // Words, neighbours, and pairs with one word between them.
    let (mut prev, mut prev2) = (None, None);
    for t in &s.tokens {
        if t.exempt {
            (prev, prev2) = (None, None);
            continue;
        }
        let word = finish(s.norm[t.start..t.end].iter().fold(start(1), |h, &b| step(h, b)));
        f(t.start, word, 1);
        if let Some(p) = prev {
            f(t.start, pair(p, word, false), 2);
        }
        if let Some(p) = prev2 {
            f(t.start, pair(p, word, true), 2);
        }
        (prev2, prev) = (prev, Some(word));
    }
    // Byte n-grams, except where they touch a harmless lookalike or an exempt word.
    let mut from = 0;
    for t in s.tokens.iter().filter(|t| t.exempt || t.class == Some(Class::Allow)) {
        ngrams(&s.norm, from, t.start, &mut f);
        from = t.end;
    }
    ngrams(&s.norm, from, s.norm.len(), &mut f);
}

#[inline]
fn ngrams(norm: &[u8], from: usize, to: usize, f: &mut impl FnMut(usize, u64, i32)) {
    for at in from..to {
        let text = &norm[at..to.min(at + 9)];
        if text.len() < 3 {
            break;
        }
        let mut h = start(3);
        for (n, &b) in text.iter().enumerate() {
            h = step(h, b);
            // Three characters of Chinese, Hindi or Amharic take nine bytes.
            if (2..6).contains(&n) || (n == 8 && text[0] >= 0xC0) {
                f(at, finish(h), 1);
            }
            if n == 5 && text[0] < 0xC0 {
                break;
            }
        }
    }
}

/// `[bits: u32][scale: f32][bias: f32][weights: i8 * 2^bits]`, little-endian.
#[derive(Clone, Debug)]
struct Linear {
    shift: u32,
    scale: f32,
    bias: f32,
    weights: Cow<'static, [u8]>,
}

impl Linear {
    fn from_bytes(data: Cow<'static, [u8]>) -> Result<Self, String> {
        let word = |i: usize| data.get(i * 4..i * 4 + 4).map(|b| b.try_into().expect("four bytes"));
        let (Some(bits), Some(scale), Some(bias)) = (word(0), word(1), word(2)) else {
            return Err("model file is too short".into());
        };
        let (bits, scale, bias) = (u32::from_le_bytes(bits), f32::from_le_bytes(scale), f32::from_le_bytes(bias));
        if !(8..=24).contains(&bits) || data.len() != 12 + (1 << bits) {
            return Err(format!("model file has {} bytes, which does not fit {bits} bits", data.len()));
        }
        let weights = match data {
            Cow::Borrowed(d) => Cow::Borrowed(&d[12..]),
            Cow::Owned(mut d) => Cow::Owned(d.split_off(12)),
        };
        Ok(Self { shift: 64 - bits, scale, bias, weights })
    }

    #[inline(always)]
    fn weight(&self, hash: u64) -> i32 {
        self.weights[(hash >> self.shift) as usize] as i8 as i32
    }

    fn logit(&self, sum: Sum) -> f32 {
        self.scale * sum.total as f32 / (sum.count as f32 + DAMPING).sqrt() + self.bias
    }
}

#[derive(Clone, Copy, Default)]
struct Sum {
    total: i32,
    count: i32,
}

impl Sum {
    #[inline(always)]
    fn add(&mut self, weight: i32, times: i32) {
        self.total += weight * times;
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
        let n_blocks = s.norm.len().div_ceil(BLOCK);
        let (mut small, mut large) = ([Sum::default(); SMALL], Vec::new());
        let blocks = if n_blocks <= SMALL {
            &mut small[..n_blocks]
        } else {
            large.resize(n_blocks, Sum::default());
            &mut large[..]
        };
        let mut language = Sum::default();
        for_each_feature(s, |at, hash, times| {
            blocks[at / BLOCK].add(self.toxicity.weight(hash), times);
            language.add(self.router.weight(hash), times);
        });

        let size = (WINDOW / BLOCK).min(blocks.len());
        let worst = blocks
            .windows(size)
            .map(|w| w.iter().fold(Sum::default(), |a, b| Sum { total: a.total + b.total, count: a.count + b.count }))
            .filter(|sum| sum.count >= MIN_FEATURES)
            .map(|sum| self.toxicity.logit(sum))
            .fold(f32::NEG_INFINITY, f32::max);
        let route =
            if self.router.logit(language) > 0.0 { LanguageRoute::AfricanOrPidgin } else { LanguageRoute::Global };
        (worst.max(-20.0), route)
    }
}

pub fn probability(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}
