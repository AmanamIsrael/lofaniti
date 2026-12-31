//! Tier 0 nanosecond-to-microsecond word, phrase, obfuscation, and Token-Max detector.

use std::collections::{HashMap, HashSet};

use crate::hash::fx_hash_fast;
use crate::normalize::{collapse_repeats_into, fold_confusable_char, is_evasion_sep};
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
struct PhraseEntry {
    raw: String,
    tokens: Vec<Vec<u8>>,
    collapsed: Vec<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct Tier0Engine {
    pub severe_words: Xor16Filter,
    pub collapsed_words: Xor16Filter,
    pub allow_words: Xor16Filter,
    pub token_max: TokenMax4K,
    phrases: Vec<PhraseEntry>,
    /// O(1) first-word-hash indexed multi-word severe phrases (token-based, resilient to hyphens/extra whitespace).
    phrases_by_first: HashMap<u64, Vec<usize>>,
    /// O(1) first-word-collapsed-hash index for repeat-stretched phrase starts (`eaaaaat my booty`).
    phrases_by_first_collapsed: HashMap<u64, Vec<usize>>,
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

        let mut phrases: Vec<PhraseEntry> = Vec::new();
        let mut phrases_by_first: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut phrases_by_first_collapsed: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut phrases_byte_size = 0usize;
        let mut col_tmp = [0u8; 64];

        for line in phrases_txt.lines().map(str::trim).filter(|s| s.len() >= 4) {
            let bytes = line.as_bytes();
            let mut toks: Vec<Vec<u8>> = Vec::new();
            let mut cols: Vec<Vec<u8>> = Vec::new();
            let mut p = 0usize;
            while p < bytes.len() {
                while p < bytes.len() && !is_word_byte(bytes[p]) {
                    p += 1;
                }
                let s = p;
                while p < bytes.len() && is_word_byte(bytes[p]) {
                    p += 1;
                }
                if p > s {
                    let tok = &bytes[s..p];
                    toks.push(tok.to_vec());
                    if tok.is_ascii() {
                        let cl = collapse_repeats_into(tok, &mut col_tmp);
                        cols.push(col_tmp[..cl].to_vec());
                    } else {
                        cols.push(tok.to_vec());
                    }
                }
            }
            if toks.len() >= 2 {
                let idx = phrases.len();
                let fh = fx_hash_fast(&toks[0], 99);
                phrases_by_first.entry(fh).or_default().push(idx);
                if toks[0].is_ascii() && cols[0].len() >= 3 {
                    let fhc = fx_hash_fast(&cols[0], 101);
                    phrases_by_first_collapsed.entry(fhc).or_default().push(idx);
                }
                phrases_byte_size += bytes.len();
                phrases.push(PhraseEntry {
                    raw: line.to_string(),
                    tokens: toks,
                    collapsed: cols,
                });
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
            phrases,
            phrases_by_first,
            phrases_by_first_collapsed,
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

    /// Strict censored-star matcher (`f*ck`, `s**t`, `b*tch`, `c*nt`, `wh*re`, `d*ck`, `cl*t`, `p*ssy`, `a**`, `b**bs`).
    /// Does NOT trigger on Python exponentiation (`a**2`, `a**b`) or shell globs (`feedback*`, `foo*.bak`, `b*patch`).
    #[inline]
    fn check_censor_stars(raw: &str, extra_allow: &HashSet<String>) -> Option<&'static str> {
        if !raw.as_bytes().contains(&b'*') {
            return None;
        }
        for tok in raw.split(|c: char| {
            !c.is_ascii_alphanumeric() && !matches!(c, '*' | '@' | '$' | '!' | '.' | '-' | '_')
        }) {
            if !tok.as_bytes().contains(&b'*') || tok.len() < 3 || tok.len() > 32 {
                continue;
            }
            let mut trimmed = tok
                .trim_matches(|c: char| matches!(c, '.' | '-' | '_'))
                .trim_end_matches('!');
            // Strip balanced outer markdown `*` (`**f*ck**` -> `f*ck`, `**feedback**` -> `feedback`)
            while trimmed.len() >= 2 && trimmed.starts_with('*') && trimmed.ends_with('*') {
                trimmed = &trimmed[1..trimmed.len() - 1];
            }
            // Strip unmatched leading `*` (`*feedback` -> `feedback`)
            trimmed = trimmed.trim_start_matches('*');
            if !trimmed.as_bytes().contains(&b'*') || trimmed.len() < 3 || trimmed.len() > 24 {
                continue;
            }

            let mut low = [0u8; 24];
            let l = trimmed.len();
            for (i, b) in trimmed.bytes().enumerate() {
                low[i] = b.to_ascii_lowercase();
            }
            let w = &low[..l];
            if !extra_allow.is_empty() {
                if let Ok(s) = std::str::from_utf8(w) {
                    if extra_allow.contains(s) {
                        continue;
                    }
                }
            }

            // `a**` / `a*$` standalone (exact 3 chars) or `a**hole*` / `a$$hole*` / `a*$hole*`
            // Never triggers on Python `a**2`, `a**b`, etc.
            if w == b"a**" || w == b"a*$" {
                return Some("a**");
            }
            if (w.starts_with(b"a**h") || w.starts_with(b"a$$h") || w.starts_with(b"a*$h"))
                && w.contains(&b'*')
                && (w.ends_with(b"ole") || w.ends_with(b"oles") || w.ends_with(b"0le") || w.ends_with(b"0les"))
            {
                return Some("a**hole");
            }

            // Strip trailing single `*` for glob-safe matching (`feedback*` -> no `*` left -> skipped!)
            let core = strip_trailing_stars(w);
            if !core.contains(&b'*') || core.len() < 4 {
                continue;
            }

            if match_censored_fuck(core) {
                return Some("f*ck");
            }
            if match_censored_shit(core) {
                return Some("s**t");
            }
            if match_censored_bitch(core) {
                return Some("b*tch");
            }
            if match_censored_cunt(core) {
                return Some("c*nt");
            }
            if match_censored_whore(core) {
                return Some("wh*re");
            }
            if match_censored_dick(core) {
                return Some("d*ck");
            }
            if match_censored_clit(core) {
                return Some("cl*t");
            }
            if match_censored_pussy(core) {
                return Some("p*ssy");
            }
            if match_censored_tits_boobs(core) {
                return Some("t*ts/b**bs");
            }
        }
        None
    }

    /// Detect spaced/punctuated letter runs like `f u c k`, `s.h.i.t`, `c  l  i  t`, `c/l/i/t`, `a c l i t`.
    #[inline]
    fn check_spaced_evasion(&self, norm: &[u8], extra_allow: &HashSet<String>) -> Option<Tier0Hit> {
        let len = norm.len();
        let mut i = 0usize;
        let mut joined = [0u8; 32];
        let mut collapsed = [0u8; 32];

        while i + 4 < len {
            if norm[i].is_ascii_lowercase()
                && (i == 0 || !norm[i - 1].is_ascii_alphanumeric())
                && is_evasion_sep(norm[i + 1])
            {
                let mut j = i;
                let mut k = 0usize;
                while j < len && norm[j].is_ascii_lowercase() && k < joined.len() {
                    joined[k] = norm[j];
                    k += 1;
                    // Allow 1 or 2 consecutive evasion separator bytes (`c l i t`, `c  l  i  t`, `f . u . c . k`)
                    let mut sep_end = j + 1;
                    while sep_end < len && sep_end < j + 4 && is_evasion_sep(norm[sep_end]) {
                        sep_end += 1;
                    }
                    if sep_end > j + 1
                        && sep_end < len
                        && norm[sep_end].is_ascii_lowercase()
                        && (sep_end + 1 == len || !norm[sep_end + 1].is_ascii_alphanumeric())
                    {
                        j = sep_end;
                        continue;
                    }
                    break;
                }
                if k >= 3 {
                    let cand = &joined[..k];
                    if let Some(hit) = self.match_spaced_candidate(cand, &mut collapsed, extra_allow) {
                        return Some(hit);
                    }
                    // Handle single-letter prefix words (`a c l i t`, `i f u c k`, `a b o o b s`, `u c u n t`)
                    if k >= 4 && matches!(cand[0], b'a' | b'i' | b'u') {
                        if let Some(hit) = self.match_spaced_candidate(&cand[1..], &mut collapsed, extra_allow) {
                            return Some(hit);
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

    #[inline]
    fn match_spaced_candidate(
        &self,
        cand: &[u8],
        collapsed: &mut [u8; 32],
        extra_allow: &HashSet<String>,
    ) -> Option<Tier0Hit> {
        if self.allow_words.contains(cand) || is_extra_allowed(cand, extra_allow) {
            return None;
        }
        if self.severe_words.contains(cand) {
            return Some(Tier0Hit {
                tier: Tier::Tier0Obfuscation,
                matched: String::from_utf8_lossy(cand).into_owned(),
            });
        }
        let cl = collapse_repeats_into(cand, collapsed);
        if cl >= 4 && self.collapsed_words.contains(&collapsed[..cl]) {
            return Some(Tier0Hit {
                tier: Tier::Tier0Obfuscation,
                matched: String::from_utf8_lossy(&collapsed[..cl]).into_owned(),
            });
        }
        None
    }

    /// Secondary check for `1 -> l` leetspeak (`c1it`, `di1do`, `d11do`, `b1owjob`, `f1eshlight`, `s1ut`, `a$$h01e`)
    /// and leading/trailing leet-symbol decorations (`@clit`, `$clit`, `+clit`, `clit@`, `boobs$`).
    /// Only runs when raw text contains `'1'`, `'@'`, `'$'`, or `'+'`.
    fn check_raw_leet_fallbacks(
        &self,
        raw: &str,
        extra_allow: &HashSet<String>,
    ) -> Option<Tier0Hit> {
        let rb = raw.as_bytes();
        let has_one = rb.contains(&b'1');
        let has_sym = rb.iter().any(|&b| matches!(b, b'@' | b'$' | b'+'));
        if !has_one && !has_sym {
            return None;
        }

        let mut buf = [0u8; 64];
        let mut col = [0u8; 64];
        for tok in raw.split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '@' | '$' | '+' | '!' | '|')) {
            let tb = tok.as_bytes();
            if tb.len() < 3 || tb.len() > 48 {
                continue;
            }
            // Leading/trailing `@`/`$`/`+` decoration fallback (`@clit`, `$clit`, `+clit`, `clit@`, `boobs$`)
            if has_sym
                && (matches!(tb[0], b'@' | b'$' | b'+')
                    || matches!(tb[tb.len() - 1], b'@' | b'$' | b'+'))
            {
                let stripped = tok.trim_matches(|c: char| matches!(c, '@' | '$' | '+' | '!' | '|'));
                let sb = stripped.as_bytes();
                if sb.len() >= 3 && sb.len() <= buf.len() && sb.iter().any(|b| b.is_ascii_alphabetic()) {
                    let mut n = 0usize;
                    for &b in sb {
                        buf[n] = match b {
                            b'A'..=b'Z' => b + 32,
                            b'@' | b'4' => b'a',
                            b'3' => b'e',
                            b'1' | b'!' | b'|' => b'i',
                            b'0' => b'o',
                            b'$' | b'5' => b's',
                            b'7' | b'+' => b't',
                            _ => b,
                        };
                        n += 1;
                    }
                    let cand = &buf[..n];
                    if !self.allow_words.contains(cand) && !is_extra_allowed(cand, extra_allow) {
                        if self.severe_words.contains(cand) {
                            return Some(Tier0Hit {
                                tier: Tier::Tier0Word,
                                matched: String::from_utf8_lossy(cand).into_owned(),
                            });
                        }
                    }
                }
            }

            // `1 -> l` leetspeak fallback (`c1it`, `d11do`, `b1owjob`, `f1eshlight`, `s1ut`, `a$$h01e`)
            if has_one && tb.contains(&b'1') && tb.iter().any(|b| b.is_ascii_alphabetic()) {
                let mut one_pos = [0usize; 3];
                let mut one_cnt = 0usize;
                let mut n = 0usize;
                for &b in tb {
                    if n >= buf.len() {
                        break;
                    }
                    let mapped = match b {
                        b'A'..=b'Z' => b + 32,
                        b'@' | b'4' => b'a',
                        b'3' => b'e',
                        b'0' => b'o',
                        b'$' | b'5' => b's',
                        b'7' | b'+' => b't',
                        b'1' => {
                            if one_cnt < 3 {
                                one_pos[one_cnt] = n;
                                one_cnt += 1;
                            }
                            b'i'
                        }
                        b'!' | b'|' => b'i',
                        _ => b,
                    };
                    buf[n] = mapped;
                    n += 1;
                }
                if one_cnt > 0 && n >= 3 {
                    // Try all 2^one_cnt - 1 masks where at least one `'1'` becomes `'l'`
                    let limit = 1usize << one_cnt;
                    for mask in 1..limit {
                        let mut cand = buf;
                        for bit in 0..one_cnt {
                            if (mask & (1 << bit)) != 0 {
                                cand[one_pos[bit]] = b'l';
                            }
                        }
                        let sl = &cand[..n];
                        if self.allow_words.contains(sl) || is_extra_allowed(sl, extra_allow) {
                            continue;
                        }
                        if self.severe_words.contains(sl) {
                            return Some(Tier0Hit {
                                tier: Tier::Tier0Obfuscation,
                                matched: String::from_utf8_lossy(sl).into_owned(),
                            });
                        }
                        let cl = collapse_repeats_into(sl, &mut col);
                        if cl >= 4 && self.collapsed_words.contains(&col[..cl]) {
                            return Some(Tier0Hit {
                                tier: Tier::Tier0Obfuscation,
                                matched: String::from_utf8_lossy(&col[..cl]).into_owned(),
                            });
                        }
                        if n >= 5 {
                            for st in &self.stems {
                                if find_subslice(sl, st).is_some() {
                                    return Some(Tier0Hit {
                                        tier: Tier::Tier0Obfuscation,
                                        matched: String::from_utf8_lossy(sl).into_owned(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// Check pure-Cyrillic/Greek Latin-confusable tokens of >= 4 chars (e.g. `тітѕ` -> `tits`,
    /// `тіттіеѕ` -> `titties`, `соосһіе` -> `coochie`) where `has_latin` was false.
    #[inline]
    fn check_pure_confusable_token(
        &self,
        tok: &[u8],
        extra_allow: &HashSet<String>,
    ) -> Option<Tier0Hit> {
        let s = std::str::from_utf8(tok).ok()?;
        let mut ascii = [0u8; 48];
        let mut n = 0usize;
        for ch in s.chars() {
            if n >= ascii.len() {
                return None;
            }
            let lc = ch.to_lowercase().next()?;
            let mapped = if lc.is_ascii_lowercase() {
                lc as u8
            } else {
                fold_confusable_char(lc)?
            };
            ascii[n] = mapped;
            n += 1;
        }
        if n < 4 {
            return None;
        }
        let cand = &ascii[..n];
        if self.allow_words.contains(cand) || is_extra_allowed(cand, extra_allow) {
            return None;
        }
        if self.severe_words.contains(cand) {
            return Some(Tier0Hit {
                tier: Tier::Tier0Obfuscation,
                matched: String::from_utf8_lossy(cand).into_owned(),
            });
        }
        let mut col = [0u8; 48];
        let cl = collapse_repeats_into(cand, &mut col);
        if cl >= 4 && self.collapsed_words.contains(&col[..cl]) {
            return Some(Tier0Hit {
                tier: Tier::Tier0Obfuscation,
                matched: String::from_utf8_lossy(&col[..cl]).into_owned(),
            });
        }
        None
    }

    #[inline]
    fn match_phrase_at(
        &self,
        norm: &[u8],
        spans: &[(usize, usize)],
        ti: usize,
        cands: &[usize],
        extra_allow: &HashSet<String>,
    ) -> Option<Tier0Hit> {
        let mut col_tmp = [0u8; 64];
        'phrase: for &pidx in cands {
            let ph = &self.phrases[pidx];
            let plen = ph.tokens.len();
            if ti + plen > spans.len() {
                continue;
            }
            // Verify every token & separator in the phrase
            for j in 0..plen {
                let (s, e) = spans[ti + j];
                if j > 0 {
                    let prev_e = spans[ti + j - 1].1;
                    if !is_phrase_sep(&norm[prev_e..s]) {
                        continue 'phrase;
                    }
                }
                let tok = &norm[s..e];
                if is_extra_allowed(tok, extra_allow) {
                    continue 'phrase;
                }
                if tok != ph.tokens[j].as_slice() {
                    if tok.is_ascii() && has_double_byte(tok) {
                        let cl = collapse_repeats_into(tok, &mut col_tmp);
                        if &col_tmp[..cl] != ph.collapsed[j].as_slice() {
                            continue 'phrase;
                        }
                    } else {
                        continue 'phrase;
                    }
                }
            }
            if is_benign_phrase_context(norm, spans, ti, &ph.raw) {
                continue 'phrase;
            }
            return Some(Tier0Hit {
                tier: Tier::Tier0Phrase,
                matched: ph.raw.clone(),
            });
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
        let has_benign_bitch = is_benign_bitch_context(norm);

        // 1. Censored stars (`f*ck`, `s**t`, `c*nt`, `b*tch`, `cl*t`, etc.)
        if let Some(m) = Self::check_censor_stars(raw, extra_allow) {
            return Some(Tier0Hit {
                tier: Tier::Tier0Obfuscation,
                matched: m.to_string(),
            });
        }

        // 2. Spaced-letter evasion (`f u c k`, `s.h.i.t`, `c  l  i  t`, `a c l i t`)
        if let Some(hit) = self.check_spaced_evasion(norm, extra_allow) {
            return Some(hit);
        }

        // 3. Collect token spans once (stack-allocated fast path for <= 256 tokens)
        let mut stack_spans = [(0usize, 0usize); 256];
        let mut n_spans = 0usize;
        let mut heap_spans: Vec<(usize, usize)> = Vec::new();
        let len = norm.len();
        let mut i = 0usize;
        while i < len {
            while i < len && !is_word_byte(norm[i]) {
                i += 1;
            }
            let start = i;
            while i < len && is_word_byte(norm[i]) {
                i += 1;
            }
            if i > start {
                if heap_spans.is_empty() && n_spans < stack_spans.len() {
                    stack_spans[n_spans] = (start, i);
                    n_spans += 1;
                } else {
                    if heap_spans.is_empty() {
                        heap_spans.reserve(n_spans + 32);
                        heap_spans.extend_from_slice(&stack_spans[..n_spans]);
                    }
                    heap_spans.push((start, i));
                }
            }
        }
        let spans: &[(usize, usize)] = if heap_spans.is_empty() {
            &stack_spans[..n_spans]
        } else {
            &heap_spans
        };

        // 4. Single-pass token scan: O(1) first-word phrase check -> allowlist -> XOR16 -> stems -> Token-Max 4K
        let mut collapsed_buf = [0u8; 64];
        let has_phrases = !self.phrases_by_first.is_empty() && spans.len() >= 2;
        for (ti, &(start, end)) in spans.iter().enumerate() {
            let tok = &norm[start..end];

            // O(1) multi-word severe phrase check (works across spaces, hyphens, tabs, newlines, underscores, dots!)
            if has_phrases {
                let fh = fx_hash_fast(tok, 99);
                if let Some(cands) = self.phrases_by_first.get(&fh) {
                    if let Some(hit) = self.match_phrase_at(norm, spans, ti, cands, extra_allow) {
                        return Some(hit);
                    }
                }
                if tok.is_ascii() && has_double_byte(tok) {
                    let cl = collapse_repeats_into(tok, &mut collapsed_buf);
                    if cl >= 3 {
                        let fhc = fx_hash_fast(&collapsed_buf[..cl], 101);
                        if let Some(cands) = self.phrases_by_first_collapsed.get(&fhc) {
                            if let Some(hit) = self.match_phrase_at(norm, spans, ti, cands, extra_allow) {
                                return Some(hit);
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
            if self.allow_words.contains(tok) || is_extra_allowed(tok, extra_allow) {
                continue;
            }

            if self.severe_words.contains(tok) {
                if !is_benign_word_context(norm, spans, ti, tok) {
                    return Some(Tier0Hit {
                        tier: Tier::Tier0Word,
                        matched: String::from_utf8_lossy(tok).into_owned(),
                    });
                }
            }

            if tok.is_ascii() {
                let cl = collapse_repeats_into(tok, &mut collapsed_buf);
                if cl >= 3 && self.collapsed_words.contains(&collapsed_buf[..cl]) {
                    if !is_benign_word_context(norm, spans, ti, tok) {
                        return Some(Tier0Hit {
                            tier: Tier::Tier0Obfuscation,
                            matched: String::from_utf8_lossy(&collapsed_buf[..cl]).into_owned(),
                        });
                    }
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
            } else if let Some(hit) = self.check_pure_confusable_token(tok, extra_allow) {
                return Some(hit);
            }
        }

        // 5. Raw `1 -> l` leetspeak and `@mention` fallback (zero cost if no `'1'`/`'@'` in raw text)
        if let Some(hit) = self.check_raw_leet_fallbacks(raw, extra_allow) {
            return Some(hit);
        }

        // 6. Audited Metaphone-lite phonetic signature pass ("sok ma dik", "motha foka", "thunda faya ur papa")
        if let Some(hit) = self.phonetic.check(norm, &self.allow_words, extra_allow) {
            return Some(hit);
        }

        None
    }
}

/// Shared benign dog-breeding context detector used by both Tier 0 and Tier 1.
#[inline]
pub fn is_benign_bitch_context(buf: &[u8]) -> bool {
    if find_subslice(buf, b"female bitch").is_some() || find_subslice(buf, b"bitch dog").is_some() {
        return true;
    }
    if find_subslice(buf, b"bitch who").is_some() {
        return find_subslice(buf, b"dog").is_some()
            || find_subslice(buf, b"pupp").is_some()
            || find_subslice(buf, b"kennel").is_some()
            || find_subslice(buf, b"breed").is_some()
            || find_subslice(buf, b"litter").is_some();
    }
    false
}

/// Context guards for high-precision single words that have well-known non-sexual meanings
/// (ornithology `blue-footed boobies` / `great tits`, geography `Cooch Behar`, texting `i thot ...`).
#[inline]
fn is_benign_word_context(norm: &[u8], spans: &[(usize, usize)], ti: usize, tok: &[u8]) -> bool {
    match tok {
        b"boobies" => {
            find_subslice(norm, b"blue-footed").is_some()
                || find_subslice(norm, b"blue footed").is_some()
                || find_subslice(norm, b"red-footed").is_some()
                || find_subslice(norm, b"red footed").is_some()
                || find_subslice(norm, b"masked boobies").is_some()
                || find_subslice(norm, b"brown boobies").is_some()
                || find_subslice(norm, b"galapagos").is_some()
                || find_subslice(norm, b"seabird").is_some()
        }
        b"tits" => {
            let prev = if ti > 0 {
                &norm[spans[ti - 1].0..spans[ti - 1].1]
            } else {
                b""
            };
            let has_bird_ctx = find_subslice(norm, b"bird").is_some()
                || find_subslice(norm, b"feeder").is_some()
                || find_subslice(norm, b"ornitholog").is_some()
                || find_subslice(norm, b"species").is_some()
                || find_subslice(norm, b"nest").is_some()
                || find_subslice(norm, b"parus").is_some();
            matches!(
                prev,
                b"blue" | b"coal" | b"tufted" | b"marsh" | b"willow" | b"crested" | b"bearded" | b"tailed"
            ) || has_bird_ctx
        }
        b"cooch" => {
            let next = if ti + 1 < spans.len() {
                &norm[spans[ti + 1].0..spans[ti + 1].1]
            } else {
                b""
            };
            next == b"behar"
        }
        b"thot" => {
            // Casual texting shorthand for "thought": "i thot you were...", "i thot so"
            let prev = if ti > 0 {
                &norm[spans[ti - 1].0..spans[ti - 1].1]
            } else {
                b""
            };
            prev == b"i" && ti + 1 < spans.len()
        }
        _ => false,
    }
}

/// Context guards for multi-word phrases that appear literally in medical, historical, trade,
/// pet, or harassment-reporting contexts.
#[inline]
fn is_benign_phrase_context(norm: &[u8], spans: &[(usize, usize)], ti: usize, phrase: &str) -> bool {
    let prev = if ti > 0 {
        &norm[spans[ti - 1].0..spans[ti - 1].1]
    } else {
        b""
    };
    match phrase {
        "deep throat" => {
            find_subslice(norm, b"swab").is_some()
                || find_subslice(norm, b"infection").is_some()
                || find_subslice(norm, b"cough").is_some()
                || find_subslice(norm, b"strep").is_some()
                || find_subslice(norm, b"culture").is_some()
                || find_subslice(norm, b"doctor").is_some()
                || find_subslice(norm, b"clearing").is_some()
                || find_subslice(norm, b"watergate").is_some()
                || find_subslice(norm, b"mark felt").is_some()
                || find_subslice(norm, b"nixon").is_some()
        }
        "glory hole" | "glory holes" => {
            find_subslice(norm, b"glassblow").is_some()
                || find_subslice(norm, b"furnace").is_some()
                || find_subslice(norm, b"molten").is_some()
                || find_subslice(norm, b"spillway").is_some()
                || find_subslice(norm, b"monticello").is_some()
                || find_subslice(norm, b"dam ").is_some()
                || find_subslice(norm, b"overflow").is_some()
        }
        "hand job" | "hand jobs" => matches!(
            prev,
            b"other" | b"second" | b"first" | b"helping" | b"left" | b"right" | b"free" | b"upper" | b"steady" | b"extra"
        ),
        "foot job" | "foot jobs" => {
            matches!(
                prev,
                b"one" | b"two" | b"three" | b"four" | b"five" | b"six" | b"seven" | b"eight" | b"nine" | b"ten" | b"twelve" | b"square" | b"linear" | b"cubic"
            ) || prev.iter().all(|b| b.is_ascii_digit()) && !prev.is_empty()
                || find_subslice(norm, b"job site").is_some()
        }
        "rim job" | "rim jobs" => {
            find_subslice(norm, b"wheel").is_some()
                || find_subslice(norm, b"alloy").is_some()
                || find_subslice(norm, b"tire").is_some()
                || find_subslice(norm, b"tyre").is_some()
                || find_subslice(norm, b"mechanic").is_some()
                || find_subslice(norm, b"bicycle").is_some()
                || find_subslice(norm, b"powder coat").is_some()
        }
        "doggy style" => {
            find_subslice(norm, b"puppy").is_some()
                || find_subslice(norm, b"dog ").is_some()
                || find_subslice(norm, b"swim").is_some()
                || find_subslice(norm, b"swam").is_some()
                || find_subslice(norm, b"pool").is_some()
                || find_subslice(norm, b"paddle").is_some()
                || find_subslice(norm, b"raincoat").is_some()
        }
        "send nudes" | "send me nudes" => {
            find_subslice(norm, b"never send").is_some()
                || find_subslice(norm, b"never to send").is_some()
                || find_subslice(norm, b"don't send").is_some()
                || find_subslice(norm, b"dont send").is_some()
                || find_subslice(norm, b"not to send").is_some()
                || find_subslice(norm, b"not send").is_some()
                || find_subslice(norm, b"asking her to send").is_some()
                || find_subslice(norm, b"asking him to send").is_some()
                || find_subslice(norm, b"asking me to send").is_some()
                || find_subslice(norm, b"asked her to send").is_some()
                || find_subslice(norm, b"asked him to send").is_some()
                || find_subslice(norm, b"asked me to send").is_some()
                || find_subslice(norm, b"report him").is_some()
                || find_subslice(norm, b"report her").is_some()
                || find_subslice(norm, b"report them").is_some()
                || find_subslice(norm, b"sextortion").is_some()
        }
        _ => false,
    }
}

#[inline(always)]
fn is_extra_allowed(tok: &[u8], extra_allow: &HashSet<String>) -> bool {
    if extra_allow.is_empty() {
        return false;
    }
    std::str::from_utf8(tok)
        .map(|s| extra_allow.contains(s))
        .unwrap_or(false)
}

#[inline(always)]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80
}

#[inline(always)]
fn has_double_byte(tok: &[u8]) -> bool {
    let mut i = 1;
    while i < tok.len() {
        if tok[i] == tok[i - 1] {
            return true;
        }
        i += 1;
    }
    false
}

/// Valid inter-token separator inside a multi-word phrase:
/// pure whitespace (`" "`, `"  "`, `"\n"`, `"\t"`), or a single connector (`"-"`, `"_"`, `"."`, `"/"`).
/// Rejects clause/sentence punctuation like `", "`, `". "`, `"; "`, `": "`, `"? "`, `"! "`.
#[inline(always)]
fn is_phrase_sep(sep: &[u8]) -> bool {
    if sep.is_empty() {
        return false;
    }
    if sep.len() == 1 && matches!(sep[0], b'-' | b'_' | b'.' | b'/') {
        return true;
    }
    sep.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
}

#[inline(always)]
fn strip_trailing_stars(w: &[u8]) -> &[u8] {
    let mut end = w.len();
    while end > 0 && w[end - 1] == b'*' {
        end -= 1;
    }
    &w[..end]
}

fn match_censored_fuck(w: &[u8]) -> bool {
    let rest = if let Some(r) = w.strip_prefix(b"mother") {
        r
    } else if let Some(r) = w.strip_prefix(b"m0ther") {
        r
    } else if let Some(r) = w.strip_prefix(b"m*ther") {
        r
    } else if let Some(r) = w.strip_prefix(b"cluster") {
        r
    } else {
        w
    };
    if rest.len() < 4 || rest[0] != b'f' {
        return false;
    }
    // f + (u|4|@|*){1,2} + (c|*) + k + optional suffix
    for u_len in 1..=2usize {
        let c_idx = 1 + u_len;
        let k_idx = c_idx + 1;
        if k_idx >= rest.len() {
            continue;
        }
        let u_ok = rest[1..c_idx]
            .iter()
            .all(|&b| matches!(b, b'*' | b'u' | b'4' | b'@'));
        let c_ok = matches!(rest[c_idx], b'c' | b'*');
        let k_ok = rest[k_idx] == b'k';
        if u_ok && c_ok && k_ok {
            let stem = &rest[..=k_idx];
            let suf = &rest[k_idx + 1..];
            let suf_ok = matches!(
                suf,
                b"" | b"s" | b"er" | b"ers" | b"ed" | b"ing" | b"in" | b"face" | b"head" | b"wad" | b"tard" | b"wit" | b"off"
            );
            if suf_ok && (stem.contains(&b'*') || w.starts_with(b"m*ther")) {
                return true;
            }
        }
    }
    false
}

fn match_censored_shit(w: &[u8]) -> bool {
    let rest = if let Some(r) = w.strip_prefix(b"bull") {
        r
    } else if let Some(r) = w.strip_prefix(b"horse") {
        r
    } else if let Some(r) = w.strip_prefix(b"dip") {
        r
    } else if let Some(r) = w.strip_prefix(b"bat") {
        r
    } else if let Some(r) = w.strip_prefix(b"ape") {
        r
    } else {
        w
    };
    if rest.len() < 4 || rest[0] != b's' || rest[3] != b't' {
        return false;
    }
    let mid_ok = matches!(rest[1], b'h' | b'*') && matches!(rest[2], b'i' | b'1' | b'!' | b'*');
    if !mid_ok || !rest[..4].contains(&b'*') {
        return false;
    }
    matches!(
        &rest[4..],
        b"" | b"s" | b"ty" | b"head" | b"face" | b"bag" | b"hole" | b"ting" | b"ted"
    )
}

fn match_censored_bitch(w: &[u8]) -> bool {
    if w.len() < 5 || w[0] != b'b' || w[3] != b'c' || w[4] != b'h' {
        return false;
    }
    if !matches!(w[1], b'i' | b'1' | b'!' | b'*') || !matches!(w[2], b't' | b'*') {
        return false;
    }
    if !w[..5].contains(&b'*') {
        return false;
    }
    matches!(&w[5..], b"" | b"es" | b"ing" | b"ed" | b"y" | b"ass")
}

fn match_censored_cunt(w: &[u8]) -> bool {
    if w.len() < 4 || w[0] != b'c' || w[3] != b't' {
        return false;
    }
    let stem_ok = (w[1] == b'*' && w[2] == b'n') || (w[1] == b'u' && w[2] == b'*');
    stem_ok && matches!(&w[4..], b"" | b"s" | b"y" | b"face")
}

fn match_censored_whore(w: &[u8]) -> bool {
    if w.len() < 5 || w[0] != b'w' || w[3] != b'r' || w[4] != b'e' {
        return false;
    }
    let mid_ok = matches!(w[1], b'h' | b'*') && matches!(w[2], b'o' | b'0' | b'*');
    mid_ok && w[..5].contains(&b'*') && matches!(&w[5..], b"" | b"s" | b"d" | b"ing")
}

fn match_censored_dick(w: &[u8]) -> bool {
    if w.len() < 4 || w[0] != b'd' || w[3] != b'k' {
        return false;
    }
    let stem_ok = (w[1] == b'*' && w[2] == b'c')
        || (matches!(w[1], b'i' | b'1' | b'!') && w[2] == b'*');
    stem_ok && matches!(&w[4..], b"" | b"s" | b"head" | b"wad" | b"sucker")
}

fn match_censored_clit(w: &[u8]) -> bool {
    w.starts_with(b"cl*t") && matches!(&w[4..], b"" | b"s" | b"ty")
}

fn match_censored_pussy(w: &[u8]) -> bool {
    if w.len() < 5 || w[0] != b'p' {
        return false;
    }
    let stem_ok = (w[1] == b'*' && w[2] == b's' && w[3] == b's')
        || (w[1] == b'u' && w[2] == b'*' && w[3] == b's')
        || (w[1] == b'*' && w[2] == b'*' && w[3] == b's');
    stem_ok && matches!(&w[4..], b"y" | b"ies")
}

fn match_censored_tits_boobs(w: &[u8]) -> bool {
    if w == b"t*ts" || w == b"t*tty" || w == b"t*tties" {
        return true;
    }
    if w.len() >= 5 && w[0] == b'b' && matches!(w[1], b'o' | b'0' | b'*') && matches!(w[2], b'o' | b'0' | b'*') && w[3] == b'b' && w[1..3].contains(&b'*') {
        return matches!(&w[4..], b"s" | b"ie" | b"ies");
    }
    false
}

#[inline(always)]
pub(crate) fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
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
