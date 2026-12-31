//! Audited Metaphone-lite phonetic signature matcher (zero-allocation hot path).
//!
//! Catches pronunciation-based spelling manipulations like:
//! `"sok ma dik"`, `"suk mai dicc"`, `"phuck u"`, `"fok off"`, `"motha foka"`,
//! `"son of a beech"`, `"thunda faya ur papa"`, `"god ponish u"`, `"ashawu"`, `"oloshu"`.
//!
//! Rules are bit-identical to `phonetic_token()` in `scripts/hillclimb_v5_and_export.py`
//! and audited against 50k English dictionary words + 53k clean corpus sentences.

use std::collections::{HashMap, HashSet};

use crate::hash::fx_hash_fast;
use crate::policy::Tier;
use crate::tier0::Tier0Hit;
use crate::xor_filter::Xor16Filter;

const SEED_PHRASE_FIRST: u64 = 131;
const SEED_WORD: u64 = 137;

/// Compute the Metaphone-lite phonetic skeleton of an ASCII lowercase `[a-z]+` token into `out`.
/// Returns the number of bytes written to `out`.
#[inline]
pub fn phonetic_token_into(tok: &[u8], out: &mut [u8; 64]) -> usize {
    if tok.is_empty() {
        return 0;
    }

    // 1. Exact short function-word equivalences
    let special: Option<&[u8]> = match tok {
        b"u" | b"yu" | b"yoo" | b"ya" | b"you" => Some(b"y"),
        b"ur" | b"yr" | b"yor" | b"your" | b"yur" => Some(b"yr"),
        b"ma" | b"my" | b"mai" | b"mah" | b"muh" => Some(b"m"),
        b"of" | b"ov" | b"off" => Some(b"of"),
        b"a" | b"ah" | b"uh" => Some(b"a"),
        _ => None,
    };
    if let Some(s) = special {
        let n = s.len();
        out[..n].copy_from_slice(s);
        return n;
    }

    // Working stack buffers (token capped at 32 bytes; max expansion is 2x for x->ks / qu->kw -> 64 bytes)
    let mut a = [0u8; 64];
    let mut b = [0u8; 64];
    let mut len = tok.len().min(32);
    a[..len].copy_from_slice(&tok[..len]);

    // 2. Keep word-initial "gh" -> "g", drop all remaining "gh"
    {
        let mut wi = 0usize;
        let mut ri = 0usize;
        if len >= 2 && a[0] == b'g' && a[1] == b'h' {
            b[wi] = b'g';
            wi += 1;
            ri = 2;
        }
        while ri < len {
            if ri + 1 < len && a[ri] == b'g' && a[ri + 1] == b'h' {
                ri += 2;
            } else {
                b[wi] = a[ri];
                wi += 1;
                ri += 1;
            }
        }
        len = wi;
    }
    // Now active buffer is `b[..len]`

    // Helper: sequential byte-pattern replacements in exact Python order:
    // tch->C, ch->C, sh->S, th->T, ph->f, ck->k, cc->k, qu->kw, x->ks, z->s, q->k
    len = replace_seq(&b[..len], &mut a, b"tch", b"C");
    len = replace_seq(&a[..len], &mut b, b"ch", b"C");
    len = replace_seq(&b[..len], &mut a, b"sh", b"S");
    len = replace_seq(&a[..len], &mut b, b"th", b"T");
    len = replace_seq(&b[..len], &mut a, b"ph", b"f");
    len = replace_seq(&a[..len], &mut b, b"ck", b"k");
    len = replace_seq(&b[..len], &mut a, b"cc", b"k");
    len = replace_seq(&a[..len], &mut b, b"qu", b"kw");
    len = replace_seq(&b[..len], &mut a, b"x", b"ks");
    // In-place single-byte replacements: z->s, q->k
    for ch in &mut a[..len] {
        if *ch == b'z' {
            *ch = b's';
        } else if *ch == b'q' {
            *ch = b'k';
        }
    }

    // 3. Soft 'c' before e/i/y -> 's' else 'k', and 'v' -> 'f'
    for i in 0..len {
        let ch = a[i];
        b[i] = if ch == b'c' {
            let nxt = if i + 1 < len { a[i + 1] } else { 0 };
            if matches!(nxt, b'e' | b'i' | b'y') {
                b's'
            } else {
                b'k'
            }
        } else if ch == b'v' {
            b'f'
        } else {
            ch
        };
    }

    // 4. Collapse consecutive duplicate bytes into `a`
    let mut dlen = 0usize;
    for i in 0..len {
        let ch = b[i];
        if dlen == 0 || a[dlen - 1] != ch {
            a[dlen] = ch;
            dlen += 1;
        }
    }
    if dlen == 0 {
        return 0;
    }

    // 5. Keep first char (even if vowel), drop interior vowels (a,e,i,o,u,y), dedup adjacent
    let mut slen = 1usize;
    out[0] = a[0];
    for &ch in &a[1..dlen] {
        if !matches!(ch, b'a' | b'e' | b'i' | b'o' | b'u' | b'y') && out[slen - 1] != ch {
            out[slen] = ch;
            slen += 1;
        }
    }
    slen
}

#[inline]
fn replace_seq(src: &[u8], dst: &mut [u8; 64], pat: &[u8], rep: &[u8]) -> usize {
    let plen = pat.len();
    let rlen = rep.len();
    let slen = src.len();
    let mut ri = 0usize;
    let mut wi = 0usize;
    while ri < slen {
        if ri + plen <= slen && &src[ri..ri + plen] == pat {
            if wi + rlen <= dst.len() {
                dst[wi..wi + rlen].copy_from_slice(rep);
                wi += rlen;
            }
            ri += plen;
        } else {
            if wi < dst.len() {
                dst[wi] = src[ri];
                wi += 1;
            }
            ri += 1;
        }
    }
    wi
}

#[derive(Clone, Debug)]
pub struct PhoneticEngine {
    /// O(1) first-signature-token indexed phonetic phrases (e.g. "sk" -> ["sk m dk", "sk m kk", ...]).
    phrases_by_first: HashMap<u64, Vec<Vec<u8>>>,
    /// O(1) exact-verified single-word phonetic signatures (e.g. "mfkr", "ashl", "olS").
    words: HashMap<u64, Vec<Vec<u8>>>,
    byte_size: usize,
}

impl PhoneticEngine {
    pub fn from_texts(phrases_txt: &str, words_txt: &str) -> Self {
        let mut phrases_by_first: HashMap<u64, Vec<Vec<u8>>> = HashMap::new();
        let mut words: HashMap<u64, Vec<Vec<u8>>> = HashMap::new();
        let mut byte_size = 0usize;

        for line in phrases_txt.lines().map(str::trim).filter(|s| s.len() >= 5) {
            let bytes = line.as_bytes();
            let first_end = bytes.iter().position(|&b| b == b' ').unwrap_or(bytes.len());
            if first_end >= 1 && first_end < bytes.len() {
                let fh = fx_hash_fast(&bytes[..first_end], SEED_PHRASE_FIRST);
                byte_size += bytes.len();
                phrases_by_first.entry(fh).or_default().push(bytes.to_vec());
            }
        }

        for line in words_txt.lines().map(str::trim).filter(|s| s.len() >= 3) {
            let bytes = line.as_bytes();
            let wh = fx_hash_fast(bytes, SEED_WORD);
            byte_size += bytes.len();
            words.entry(wh).or_default().push(bytes.to_vec());
        }

        Self {
            phrases_by_first,
            words,
            byte_size,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.byte_size
    }

    /// Check normalized lowercase buffer `norm` for phonetic phrase or single-word evasions.
    /// Zero heap allocations on the no-match fast path!
    #[inline]
    pub fn check(
        &self,
        norm: &[u8],
        allow_words: &Xor16Filter,
        extra_allow: &HashSet<String>,
    ) -> Option<Tier0Hit> {
        if self.phrases_by_first.is_empty() && self.words.is_empty() {
            return None;
        }

        // Build space-separated phonetic signature sequence into a stack buffer
        // while simultaneously checking single-word phonetic signatures (for [a-z]{5,}).
        let mut pbuf = [0u8; 1024];
        let mut plen = 0usize;
        let mut tok_spans = [(0u16, 0u16); 256];
        let mut tok_allowed = [false; 256];
        let mut n_toks = 0usize;
        let mut sig_tmp = [0u8; 64];

        let mut i = 0usize;
        let nlen = norm.len();
        while i < nlen {
            while i < nlen && !norm[i].is_ascii_lowercase() {
                i += 1;
            }
            let start = i;
            while i < nlen && norm[i].is_ascii_lowercase() {
                i += 1;
            }
            let tok = &norm[start..i];
            if tok.is_empty() {
                continue;
            }

            let slen = phonetic_token_into(tok, &mut sig_tmp);
            if slen == 0 {
                continue;
            }
            let sig = &sig_tmp[..slen];

            let is_extra_allowed = !extra_allow.is_empty()
                && std::str::from_utf8(tok)
                    .map(|s| extra_allow.contains(s))
                    .unwrap_or(false);

            // Single-word phonetic check (only tokens >= 5 ASCII letters, respecting allowlist)
            if tok.len() >= 5 && !self.words.is_empty() {
                let allowed = allow_words.contains(tok) || is_extra_allowed;
                if !allowed {
                    if self.word_sig_matches(sig) {
                        return Some(Tier0Hit {
                            tier: Tier::Tier0Obfuscation,
                            matched: format!(
                                "phonetic:{}",
                                String::from_utf8_lossy(tok)
                            ),
                        });
                    }
                    // Also check singular stem for trailing `-s`/`-z` plurals (`bloejobs`, `buttplugz`, `cumshotz`)
                    if tok.len() >= 6 && matches!(tok[tok.len() - 1], b's' | b'z') {
                        let mut sing_tmp = [0u8; 64];
                        let sing_len = phonetic_token_into(&tok[..tok.len() - 1], &mut sing_tmp);
                        if sing_len >= 3 && self.word_sig_matches(&sing_tmp[..sing_len]) {
                            return Some(Tier0Hit {
                                tier: Tier::Tier0Obfuscation,
                                matched: format!(
                                    "phonetic:{}",
                                    String::from_utf8_lossy(tok)
                                ),
                            });
                        }
                    }
                }
            }

            // Append to phonetic phrase buffer (if near capacity on huge diluted text, check & reset tail)
            if n_toks >= tok_spans.len() || plen + 1 + slen > pbuf.len() {
                if let Some(hit) = self.match_phrases(&pbuf[..plen], &tok_spans[..n_toks], &tok_allowed[..n_toks]) {
                    return Some(hit);
                }
                // Keep last 4 tokens in case a phrase straddles the chunk boundary
                let keep = n_toks.min(4);
                if keep > 0 {
                    let keep_start = tok_spans[n_toks - keep].0 as usize;
                    let keep_len = plen - keep_start;
                    pbuf.copy_within(keep_start..plen, 0);
                    for k in 0..keep {
                        let (s, l) = tok_spans[n_toks - keep + k];
                        tok_spans[k] = (s - keep_start as u16, l);
                        tok_allowed[k] = tok_allowed[n_toks - keep + k];
                    }
                    plen = keep_len;
                    n_toks = keep;
                } else {
                    plen = 0;
                    n_toks = 0;
                }
            }

            if plen > 0 {
                pbuf[plen] = b' ';
                plen += 1;
            }
            let s_off = plen as u16;
            pbuf[plen..plen + slen].copy_from_slice(sig);
            plen += slen;
            tok_spans[n_toks] = (s_off, slen as u16);
            tok_allowed[n_toks] = is_extra_allowed;
            n_toks += 1;
        }

        if n_toks >= 2 && !self.phrases_by_first.is_empty() {
            return self.match_phrases(&pbuf[..plen], &tok_spans[..n_toks], &tok_allowed[..n_toks]);
        }
        None
    }

    #[inline]
    fn word_sig_matches(&self, sig: &[u8]) -> bool {
        let wh = fx_hash_fast(sig, SEED_WORD);
        self.words
            .get(&wh)
            .map_or(false, |cands| cands.iter().any(|c| c.as_slice() == sig))
    }

    #[inline]
    fn match_phrases(
        &self,
        pbuf: &[u8],
        tok_spans: &[(u16, u16)],
        tok_allowed: &[bool],
    ) -> Option<Tier0Hit> {
        for (ti, &(start_u16, len_u16)) in tok_spans.iter().enumerate() {
            let start = start_u16 as usize;
            let len = len_u16 as usize;
            let first = &pbuf[start..start + len];
            let fh = fx_hash_fast(first, SEED_PHRASE_FIRST);
            if let Some(cands) = self.phrases_by_first.get(&fh) {
                let rem = &pbuf[start..];
                for ph in cands {
                    if rem.len() >= ph.len() && &rem[..ph.len()] == ph.as_slice() {
                        let right_ok = rem.len() == ph.len() || rem[ph.len()] == b' ';
                        if right_ok {
                            let ph_words = ph.iter().filter(|&&b| b == b' ').count() + 1;
                            let end_ti = (ti + ph_words).min(tok_allowed.len());
                            if tok_allowed[ti..end_ti].iter().any(|&a| a) {
                                continue;
                            }
                            return Some(Tier0Hit {
                                tier: Tier::Tier0Obfuscation,
                                matched: format!(
                                    "phonetic:{}",
                                    String::from_utf8_lossy(ph)
                                ),
                            });
                        }
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(s: &str) -> String {
        let mut out = [0u8; 64];
        let n = phonetic_token_into(s.as_bytes(), &mut out);
        String::from_utf8(out[..n].to_vec()).unwrap()
    }

    #[test]
    fn test_phonetic_signatures_match_python() {
        assert_eq!(sig("suck"), "sk");
        assert_eq!(sig("sok"), "sk");
        assert_eq!(sig("ma"), "m");
        assert_eq!(sig("my"), "m");
        assert_eq!(sig("dick"), "dk");
        assert_eq!(sig("dik"), "dk");
        assert_eq!(sig("dicc"), "dk");
        assert_eq!(sig("phuck"), "fk");
        assert_eq!(sig("fuck"), "fk");
        assert_eq!(sig("fok"), "fk");
        assert_eq!(sig("asshole"), "asSl");
        assert_eq!(sig("azzhole"), "ashl");
        assert_eq!(sig("ghoulish"), "glS");
        assert_eq!(sig("olosho"), "olS");
        assert_eq!(sig("bitch"), "bC");
        assert_eq!(sig("beech"), "bC");
        assert_eq!(sig("thunder"), "Tndr");
        assert_eq!(sig("thunda"), "Tnd");
    }
}
