//! Tier 1: Zero-allocation, Scunthorpe-masked 20-language UTF-8 Int8 Linear (1 MB)
//! with Non-ASCII 9-byte CJK/Indic/Ge'ez n-grams + 8 KB Learned African/Pidgin Language Router.

use std::collections::HashSet;

use crate::hash::{fx_hash_fast, mix_bigram, mix_skip_bigram};
use crate::policy::LanguageRoute;
use crate::tier0::is_benign_bitch_context;
use crate::xor_filter::Xor16Filter;

#[derive(Clone, Debug)]
pub struct SparseInt8Linear {
    shift: u32,
    bias: f32,
    weights: Vec<i8>,
}

impl SparseInt8Linear {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 12 {
            return Err("linear blob too short".into());
        }
        let bits = u32::from_le_bytes(data[0..4].try_into().unwrap());
        let m = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let bias = f32::from_le_bytes(data[8..12].try_into().unwrap());
        if data.len() != 12 + m {
            return Err(format!(
                "linear blob size mismatch: got {}, expected {}",
                data.len(),
                12 + m
            ));
        }
        let weights: Vec<i8> = data[12..].iter().map(|&b| b as i8).collect();
        Ok(Self {
            shift: 64 - bits,
            bias,
            weights,
        })
    }

    pub fn byte_size(&self) -> usize {
        12 + self.weights.len()
    }

    /// Score normalized padded buffer (`b" " + norm + b" "`) using bit-identical UTF-8 Byte(3-6)
    /// + Non-ASCII 9-byte + Word(1-2). Skips byte n-grams overlapping allowlisted Scunthorpe tokens.
    #[inline]
    pub fn score_padded(&self, padded: &[u8], skip_mask: Option<&[u8]>) -> f32 {
        let cap_len = padded.len().min(514);
        let slice = &padded[..cap_len];
        let end = cap_len - 1;
        let has_non_ascii = slice[1..end].iter().any(|&b| b >= 0x80);

        let mut acc: i32 = 0;
        let mut n_feats: u32 = 0;

        // 1. Word unigrams, 2x adjacent word bigrams, and 2x skip-1 word bigrams (w[i-2] -> w[i])
        let mut i = 1usize;
        let mut n_prev = 0u8;
        let mut prev1 = 0u64;
        let mut prev2 = 0u64;
        while i < end {
            while i < end && slice[i].is_ascii_whitespace() {
                i += 1;
            }
            let start = i;
            while i < end && !slice[i].is_ascii_whitespace() {
                i += 1;
            }
            if i - start >= 2 {
                // Skip word unigrams/bigrams for per-tenant `extra_allowlist` tokens (marked `2` in skip_mask)
                let word_masked = skip_mask.map_or(false, |mask| {
                    mask[start..i].iter().any(|&m| m == 2)
                });
                if word_masked {
                    n_prev = 0;
                    continue;
                }
                let hw = fx_hash_fast(&slice[start..i], 1);
                let idx = (hw >> self.shift) as usize;
                acc += unsafe { *self.weights.get_unchecked(idx) } as i32;
                n_feats += 1;
                if n_prev >= 1 {
                    let hb = mix_bigram(prev1, hw);
                    let bidx = (hb >> self.shift) as usize;
                    acc += 2 * (unsafe { *self.weights.get_unchecked(bidx) } as i32);
                    n_feats += 2;
                }
                if n_prev >= 2 {
                    let hs = mix_skip_bigram(prev2, hw);
                    let sidx = (hs >> self.shift) as usize;
                    acc += 2 * (unsafe { *self.weights.get_unchecked(sidx) } as i32);
                    n_feats += 2;
                }
                prev2 = prev1;
                prev1 = hw;
                if n_prev < 2 {
                    n_prev += 1;
                }
            }
        }

        // 2. UTF-8 byte 3..6-grams
        for n in 3..=6usize {
            if cap_len < n {
                continue;
            }
            let seed = n as u64;
            let limit = cap_len - n;
            if let Some(mask) = skip_mask {
                for j in 0..=limit {
                    let mut masked = false;
                    for k in 0..n {
                        if unsafe { *mask.get_unchecked(j + k) } != 0 {
                            masked = true;
                            break;
                        }
                    }
                    if masked {
                        continue;
                    }
                    let idx = (fx_hash_fast(&slice[j..j + n], seed) >> self.shift) as usize;
                    acc += unsafe { *self.weights.get_unchecked(idx) } as i32;
                    n_feats += 1;
                }
            } else {
                for j in 0..=limit {
                    let idx = (fx_hash_fast(&slice[j..j + n], seed) >> self.shift) as usize;
                    acc += unsafe { *self.weights.get_unchecked(idx) } as i32;
                    n_feats += 1;
                }
            }
        }

        // 3. Non-ASCII 9-byte n-grams (captures 3-char CJK/Devanagari/Amharic phrases at 0 cost on ASCII)
        if has_non_ascii && cap_len >= 9 {
            for j in 1..=(end.saturating_sub(9)) {
                let b0 = slice[j];
                if b0 >= 0x80 && (b0 & 0xC0) != 0x80 {
                    let idx = (fx_hash_fast(&slice[j..j + 9], 9) >> self.shift) as usize;
                    acc += unsafe { *self.weights.get_unchecked(idx) } as i32;
                    n_feats += 1;
                }
            }
        }

        // Length-damped shrinkage prevents 1-char / 1-2 word fragments ("l", "lmao", "you dey") from amplifying!
        if n_feats < 4 {
            return -25.0;
        }
        (acc as f32) / ((n_feats as f32) + 24.0).sqrt() + self.bias
    }
}

#[derive(Clone, Debug)]
pub struct Tier1Engine {
    pub linear: SparseInt8Linear,
    pub lang_router: SparseInt8Linear,
}

impl Tier1Engine {
    pub fn from_blobs(tier1_bin: &[u8], router_bin: &[u8]) -> Result<Self, String> {
        Ok(Self {
            linear: SparseInt8Linear::from_bytes(tier1_bin)?,
            lang_router: SparseInt8Linear::from_bytes(router_bin)?,
        })
    }

    pub fn byte_size(&self) -> usize {
        self.linear.byte_size() + self.lang_router.byte_size()
    }

    /// Build stack-allocated Scunthorpe + per-tenant allowlist skip mask for `padded[..cap_len]`.
    /// Value `1` masks byte n-grams (built-in Scunthorpe); value `2` masks both byte n-grams and word features (`extra_allow`).
    #[inline]
    pub fn build_skip_mask_with_extra(
        padded: &[u8],
        allow_filter: &Xor16Filter,
        extra_allow: &HashSet<String>,
        mask_out: &mut [u8; 514],
    ) -> bool {
        let cap_len = padded.len().min(514);
        let has_benign_bitch = is_benign_bitch_context(&padded[..cap_len]);
        let mut any = false;
        let mut i = 1usize;
        let end = cap_len - 1;
        while i < end {
            while i < end && !padded[i].is_ascii_lowercase() {
                i += 1;
            }
            let start = i;
            while i < end && padded[i].is_ascii_lowercase() {
                i += 1;
            }
            let tok = &padded[start..i];
            if tok.is_empty() {
                continue;
            }
            let is_extra = !extra_allow.is_empty()
                && std::str::from_utf8(tok)
                    .map(|s| extra_allow.contains(s))
                    .unwrap_or(false);
            if is_extra {
                if !any {
                    mask_out[..cap_len].fill(0);
                    any = true;
                }
                mask_out[start..i].fill(2);
            } else if tok.len() >= 3
                && tok != b"hello"
                && ((has_benign_bitch && tok == b"bitch") || allow_filter.contains(tok))
            {
                if !any {
                    mask_out[..cap_len].fill(0);
                    any = true;
                }
                mask_out[start..i].fill(1);
            }
        }
        any
    }

    /// Build stack-allocated Scunthorpe skip mask for `padded[..cap_len]`.
    #[inline]
    pub fn build_skip_mask(padded: &[u8], allow_filter: &Xor16Filter, mask_out: &mut [u8; 514]) -> bool {
        let empty = HashSet::new();
        Self::build_skip_mask_with_extra(padded, allow_filter, &empty, mask_out)
    }

    /// Score message calibrated logit (`margin / 14.0`) AND route language group in ~1-6 us (zero allocs).
    #[inline]
    pub fn score_and_route(
        &self,
        padded: &[u8],
        allow_filter: &Xor16Filter,
        router_african_threshold: f32,
    ) -> (f32, LanguageRoute) {
        let empty = HashSet::new();
        self.score_and_route_with_allow(padded, allow_filter, &empty, router_african_threshold)
    }

    /// Score message calibrated logit with per-tenant `extra_allowlist` masking applied end-to-end.
    #[inline]
    pub fn score_and_route_with_allow(
        &self,
        padded: &[u8],
        allow_filter: &Xor16Filter,
        extra_allow: &HashSet<String>,
        router_african_threshold: f32,
    ) -> (f32, LanguageRoute) {
        let mut mask_buf = [0u8; 514];
        let has_mask = Self::build_skip_mask_with_extra(padded, allow_filter, extra_allow, &mut mask_buf);
        let mask_opt = if has_mask { Some(&mask_buf[..]) } else { None };
        let margin = self.linear.score_padded(padded, mask_opt);
        let logit = margin / 14.0;
        let route_score = self.lang_router.score_padded(padded, None);
        let route = if route_score > router_african_threshold {
            LanguageRoute::AfricanOrPidgin
        } else {
            LanguageRoute::Global
        };
        (logit, route)
    }

    #[inline]
    pub fn logit_to_prob(logit: f32) -> f32 {
        let x = logit.clamp(-20.0, 20.0);
        1.0 / (1.0 + (-x).exp())
    }
}
