//! Zero-allocation single-pass UTF-8 text normalizer for high-volume chat moderation.
//!
//! Handles:
//! - Ultra-fast ASCII path (context-aware leetspeak, lowercase, 3+ repeat collapse)
//! - Pure-numeric token protection (e.g. `7175`, `7177135`, `$7175` stay digits instead of `tits`/`titties`)
//! - Trailing/standalone `!` and `|` protection (`clit!` -> `clit!`, `sh!t` -> `shit`)
//! - Full UTF-8 path (zero-width/BiDi/variation-selector stripping, combining diacritics strip,
//!   Unicode space/punctuation/emoji folding, fullwidth & all Mathematical Alphanumeric / Enclosed
//!   Latin blocks, and Cyrillic/Greek homoglyph folding ONLY when mixed with Latin)

/// Check if an ASCII byte can be part of a leetspeak token.
#[inline(always)]
fn is_ascii_leet_tok_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'@' | b'$' | b'+' | b'!' | b'|')
}

/// Returns true if a single-digit token at `bytes[start..end]` sits next to a single ASCII letter
/// separated by an evasion separator (e.g. `b 0 0 b 1 3 s`, `f 4 c k`, `0.l.0.s.h.0`),
/// as opposed to standalone numbers or spaced digits (`code 7 1 7 5`, `I have 5 apples`).
#[inline]
fn has_adjacent_single_letter(bytes: &[u8], start: usize, end: usize) -> bool {
    if start >= 2 && is_evasion_sep(bytes[start - 1]) && bytes[start - 2].is_ascii_alphabetic() {
        if start == 2 || !bytes[start - 3].is_ascii_alphanumeric() {
            return true;
        }
    }
    if end + 2 <= bytes.len() && is_evasion_sep(bytes[end]) && bytes[end + 1].is_ascii_alphabetic() {
        if end + 2 == bytes.len() || !bytes[end + 2].is_ascii_alphanumeric() {
            return true;
        }
    }
    false
}

/// Normalize `input` directly into caller-provided `out` slice (zero heap allocations).
/// Returns the number of valid UTF-8 bytes written.
#[inline]
pub fn normalize_into(input: &str, out: &mut [u8]) -> usize {
    let bytes = input.as_bytes();
    let max_out = out.len();
    if bytes.is_empty() || max_out == 0 {
        return 0;
    }

    // Ultra-fast ASCII path (~90%+ of English, Pidgin & Latin chat)
    if bytes.iter().all(|&b| b < 0x80) {
        return normalize_ascii_into(bytes, out);
    }

    normalize_utf8_into(input, out)
}

#[inline]
fn normalize_ascii_into(bytes: &[u8], out: &mut [u8]) -> usize {
    let max_out = out.len();
    let len = bytes.len();
    let mut n = 0usize;
    let mut prev1 = 0u8;
    let mut prev2 = 0u8;
    let mut i = 0usize;

    while i < len {
        let raw = bytes[i];
        if !is_ascii_leet_tok_byte(raw) {
            let b = raw;
            if !(b == prev1 && b == prev2) {
                if n < max_out {
                    out[n] = b;
                    n += 1;
                    prev2 = prev1;
                    prev1 = b;
                } else {
                    return n;
                }
            }
            i += 1;
            continue;
        }

        // Scan contiguous ASCII alphanumeric/leet token so we know if it is pure-numeric
        // (e.g. `7175`, `$7175`, `7177135`) and where the last alphanumeric byte is (for `!`/`|`).
        let start = i;
        let mut has_letter = false;
        let mut digit_count = 0usize;
        let mut last_alnum = None;
        while i < len && is_ascii_leet_tok_byte(bytes[i]) {
            let c = bytes[i];
            if c.is_ascii_alphabetic() {
                has_letter = true;
                last_alnum = Some(i);
            } else if c.is_ascii_digit() {
                digit_count += 1;
                last_alnum = Some(i);
            }
            i += 1;
        }

        let is_pure_number = !has_letter
            && (digit_count >= 2
                || (digit_count == 1
                    && !has_adjacent_single_letter(bytes, start, i)));
        for pos in start..i {
            let raw_b = bytes[pos];
            let b = if is_pure_number {
                raw_b
            } else {
                match raw_b {
                    b'A'..=b'Z' => raw_b + 32,
                    b'@' | b'4' => b'a',
                    b'3' => b'e',
                    b'1' => b'i',
                    b'!' | b'|' => {
                        // Only treat `!` / `|` as `i` when followed by an alphanumeric inside the same token
                        // (e.g. `sh!t`, `cl!t`, `sh!!t`, `!diot`), NOT trailing punctuation (`clit!`, `send nudes!`).
                        if last_alnum.map_or(false, |la| pos < la) {
                            b'i'
                        } else {
                            raw_b
                        }
                    }
                    b'0' => b'o',
                    b'$' | b'5' => b's',
                    b'7' | b'+' => b't',
                    _ => raw_b,
                }
            };
            if b == prev1 && b == prev2 {
                continue;
            }
            if n < max_out {
                out[n] = b;
                n += 1;
                prev2 = prev1;
                prev1 = b;
            } else {
                return n;
            }
        }
    }
    n
}

/// Fold Mathematical Alphanumeric, Letterlike, Enclosed, Squared, and Fullwidth Latin chars to ASCII.
#[inline]
fn fold_styled_latin(ch: char) -> char {
    let cp = ch as u32;
    match cp {
        // Fullwidth ASCII (`！`..`～`)
        0xFF01..=0xFF5E => char::from_u32(cp - 0xFEE0).unwrap_or(ch),
        // Mathematical Alphanumeric Latin blocks (`1D400..=1D6A3`): 13 contiguous 52-char blocks (A-Z, a-z)
        0x1D400..=0x1D6A3 => {
            let offset = (cp - 0x1D400) % 52;
            let letter = if offset < 26 { offset } else { offset - 26 };
            char::from_u32(b'a' as u32 + letter).unwrap_or(ch)
        }
        // Mathematical Alphanumeric Digits (`1D7CE..=1D7FF`): 5 contiguous 10-digit blocks
        0x1D7CE..=0x1D7FF => {
            let d = (cp - 0x1D7CE) % 10;
            char::from_u32(b'0' as u32 + d).unwrap_or(ch)
        }
        // Letterlike symbols filling holes in Math Script / Fraktur / Double-Struck / Italic
        0x2102 | 0x212D => 'c',
        0x210B | 0x210C | 0x210D | 0x210E => 'h',
        0x2110 | 0x2111 => 'i',
        0x2112 => 'l',
        0x2115 => 'n',
        0x2119 => 'p',
        0x211A => 'q',
        0x211B | 0x211C | 0x211D => 'r',
        0x2124 | 0x2128 => 'z',
        0x212C => 'b',
        0x212F | 0x2130 => 'e',
        0x2131 => 'f',
        0x2133 => 'm',
        0x2134 => 'o',
        // Enclosed Alphanumerics (`Ⓐ`..`Ⓩ`, `ⓐ`..`ⓩ`)
        0x24B6..=0x24CF => char::from_u32(b'a' as u32 + (cp - 0x24B6)).unwrap_or(ch),
        0x24D0..=0x24E9 => char::from_u32(b'a' as u32 + (cp - 0x24D0)).unwrap_or(ch),
        // Squared / Negative Circled / Negative Squared Latin (`🄰`..`🅉`, `🅐`..`🅩`, `🅰`..`🆉`)
        0x1F130..=0x1F149 => char::from_u32(b'a' as u32 + (cp - 0x1F130)).unwrap_or(ch),
        0x1F150..=0x1F169 => char::from_u32(b'a' as u32 + (cp - 0x1F150)).unwrap_or(ch),
        0x1F170..=0x1F189 => char::from_u32(b'a' as u32 + (cp - 0x1F170)).unwrap_or(ch),
        _ => ch,
    }
}

/// Map a single Cyrillic/Greek Latin-confusable lowercase char to its ASCII lookalike.
#[inline(always)]
pub fn fold_confusable_char(lc: char) -> Option<u8> {
    match lc {
        '\u{0430}' | '\u{03B1}' => Some(b'a'),
        '\u{0435}' | '\u{03B5}' => Some(b'e'),
        '\u{043E}' | '\u{03BF}' => Some(b'o'),
        '\u{0440}' | '\u{03C1}' => Some(b'p'),
        '\u{0441}' => Some(b'c'),
        '\u{0443}' => Some(b'y'),
        '\u{0445}' => Some(b'x'),
        '\u{0456}' | '\u{03B9}' => Some(b'i'),
        '\u{0458}' => Some(b'j'),
        '\u{04BB}' => Some(b'h'),
        '\u{0455}' => Some(b's'),
        '\u{043A}' => Some(b'k'),
        '\u{043C}' => Some(b'm'),
        '\u{0442}' => Some(b't'),
        _ => None,
    }
}

#[inline]
fn is_stripped_invisible_or_mark(cp: u32) -> bool {
    matches!(
        cp,
        // Zero-width, directional marks, BiDi isolates, soft hyphen, combining grapheme joiner,
        // Hangul fillers, and emoji variation selectors
        0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2069
            | 0xFEFF
            | 0x00AD
            | 0x034F
            | 0x180E
            | 0x3164
            | 0xFFA0
            | 0xFE00..=0xFE0F
            // Combining non-spacing marks (Mn): Latin diacritics, Hebrew/Arabic harakat, Devanagari matras
            | 0x0300..=0x036F
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06ED
            | 0x0900..=0x0902
            | 0x093A
            | 0x093C
            | 0x0941..=0x0948
            | 0x094D
            | 0x0951..=0x0957
            | 0x0962..=0x0963
    )
}

#[inline]
fn fold_unicode_punct_or_emoji(ch: char) -> char {
    let cp = ch as u32;
    match cp {
        // Unicode whitespace -> ASCII space
        0x00A0 | 0x1680 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000 => ' ',
        // Unicode hyphens & dashes (`‐`, `‑`, `‒`, `–`, `—`, `―`) -> `-`
        0x2010..=0x2015 => '-',
        // Curly single quotes / apostrophes (`‘`, `’`, `‚`, `‛`) -> `'`
        0x2018..=0x201B => '\'',
        // Curly double quotes & guillemets (`“`, `”`, `„`, `‟`, `«`, `»`) -> `"`
        0x201C..=0x201F | 0x00AB | 0x00BB => '"',
        // Ellipsis & CJK punctuation (`…`, `、`, `。`) -> `.`
        0x2026 | 0x3001 | 0x3002 => '.',
        // Arrows, math symbols, dingbats, geometric shapes, misc symbols & emojis -> space
        // (Styled Latin letters in 0x2100..=0x2134, 0x24B6..=0x24E9, 0x1F130..=0x1F189 are folded BEFORE this!)
        0x2190..=0x2BFF | 0x1F000..=0x1FAFF => ' ',
        _ => ch,
    }
}

fn normalize_utf8_into(input: &str, out: &mut [u8]) -> usize {
    let max_out = out.len();
    let bytes = input.as_bytes();

    // Only apply Cyrillic/Greek -> Latin homoglyph folding when the text actually mixes Latin letters!
    // Keeps authentic Russian/Ukrainian/Greek/Arabic/CJK/Amharic intact.
    let has_latin = bytes.iter().any(|b| b.is_ascii_alphabetic())
        || input.chars().any(|ch| {
            let f = fold_styled_latin(ch);
            f.is_ascii_alphabetic()
                || matches!(
                    ch,
                    'á' | 'à'
                        | 'â'
                        | 'ä'
                        | 'ã'
                        | 'å'
                        | 'é'
                        | 'è'
                        | 'ê'
                        | 'ë'
                        | 'í'
                        | 'ì'
                        | 'î'
                        | 'ï'
                        | 'ó'
                        | 'ò'
                        | 'ô'
                        | 'ö'
                        | 'õ'
                        | 'ú'
                        | 'ù'
                        | 'û'
                        | 'ü'
                        | 'ñ'
                        | 'ç'
                        | 'Á'
                        | 'À'
                        | 'Â'
                        | 'Ä'
                        | 'Ã'
                        | 'Å'
                        | 'É'
                        | 'È'
                        | 'Ê'
                        | 'Ë'
                        | 'Í'
                        | 'Ì'
                        | 'Î'
                        | 'Ï'
                        | 'Ó'
                        | 'Ò'
                        | 'Ô'
                        | 'Ö'
                        | 'Õ'
                        | 'Ú'
                        | 'Ù'
                        | 'Û'
                        | 'Ü'
                        | 'Ñ'
                        | 'Ç'
                )
        });

    let mut n = 0usize;
    let mut prev1 = '\0';
    let mut prev2 = '\0';
    let mut tmp = [0u8; 4];

    // Collect folded chars for tiny lookahead on `!`/`|` and pure-numeric runs without heap alloc
    // when input is typical chat size; otherwise stream directly.
    let chars: Vec<char> = input
        .chars()
        .filter(|&ch| !is_stripped_invisible_or_mark(ch as u32))
        .map(|ch| {
            let s = fold_styled_latin(ch);
            if s != ch {
                s
            } else {
                fold_unicode_punct_or_emoji(ch)
            }
        })
        .collect();

    let clen = chars.len();
    let mut idx = 0usize;
    while idx < clen {
        let ch = chars[idx];
        // Handle ASCII alphanumeric/leet token runs with exact same context-aware rules as ASCII path
        if has_latin && ch.is_ascii() && is_ascii_leet_tok_byte(ch as u8) {
            let start = idx;
            let mut tok_has_letter = false;
            let mut digit_count = 0usize;
            let mut last_alnum = None;
            while idx < clen && chars[idx].is_ascii() && is_ascii_leet_tok_byte(chars[idx] as u8) {
                let c = chars[idx] as u8;
                if c.is_ascii_alphabetic() {
                    tok_has_letter = true;
                    last_alnum = Some(idx);
                } else if c.is_ascii_digit() {
                    digit_count += 1;
                    last_alnum = Some(idx);
                }
                idx += 1;
            }
            // If immediately adjacent to a non-ASCII Cyrillic/Greek confusable or accented Latin char
            // (e.g. `fuсk`, `f!сk`, `ѕh1t`), treat the token as having letters and extend `last_alnum`.
            let left_conf = start > 0
                && chars[start - 1]
                    .to_lowercase()
                    .next()
                    .and_then(fold_confusable_char)
                    .is_some();
            let right_conf = idx < clen
                && chars[idx]
                    .to_lowercase()
                    .next()
                    .and_then(fold_confusable_char)
                    .is_some();
            if left_conf || right_conf {
                tok_has_letter = true;
                if right_conf {
                    last_alnum = Some(idx);
                }
            }

            let is_pure_number = !tok_has_letter && digit_count >= 2;
            for pos in start..idx {
                let raw_b = chars[pos] as u8;
                let mapped = if is_pure_number {
                    raw_b as char
                } else {
                    match raw_b {
                        b'A'..=b'Z' => (raw_b + 32) as char,
                        b'@' | b'4' => 'a',
                        b'3' => 'e',
                        b'1' => 'i',
                        b'!' | b'|' => {
                            if last_alnum.map_or(false, |la| pos < la) {
                                'i'
                            } else {
                                raw_b as char
                            }
                        }
                        b'0' => 'o',
                        b'$' | b'5' => 's',
                        b'7' | b'+' => 't',
                        _ => raw_b as char,
                    }
                };
                if mapped == prev1 && mapped == prev2 {
                    continue;
                }
                if n < max_out {
                    out[n] = mapped as u8;
                    n += 1;
                    prev2 = prev1;
                    prev1 = mapped;
                } else {
                    return n;
                }
            }
            continue;
        }

        for lc in ch.to_lowercase() {
            let mapped = if has_latin {
                if let Some(c) = fold_confusable_char(lc) {
                    c as char
                } else {
                    match lc {
                        'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' => 'a',
                        'é' | 'è' | 'ê' | 'ë' => 'e',
                        'í' | 'ì' | 'î' | 'ï' => 'i',
                        'ó' | 'ò' | 'ô' | 'ö' | 'õ' => 'o',
                        'ú' | 'ù' | 'û' | 'ü' => 'u',
                        'ñ' => 'n',
                        'ç' => 'c',
                        _ => lc,
                    }
                }
            } else {
                lc
            };

            if mapped == prev1 && mapped == prev2 {
                continue;
            }
            let enc = mapped.encode_utf8(&mut tmp).as_bytes();
            if n + enc.len() <= max_out {
                out[n..n + enc.len()].copy_from_slice(enc);
                n += enc.len();
                prev2 = prev1;
                prev1 = mapped;
            } else {
                return n;
            }
        }
        idx += 1;
    }
    n
}

/// Collapse all consecutive identical ASCII bytes (`fuuuuck -> fuk`, `oloshiii -> oloshi`) into `out`.
#[inline]
pub fn collapse_repeats_into(tok: &[u8], out: &mut [u8]) -> usize {
    let mut n = 0usize;
    let mut prev = 0u8;
    for &b in tok {
        if b != prev {
            if n < out.len() {
                out[n] = b;
                n += 1;
                prev = b;
            } else {
                break;
            }
        }
    }
    n
}

/// Check if a byte is an ASCII word separator used in spacing evasion (`f u c k`, `s.h.i.t`, `b-i-t-c-h`, `c/l/i/t`).
#[inline(always)]
pub fn is_evasion_sep(b: u8) -> bool {
    matches!(b, b' ' | b'.' | b'_' | b'-' | b'*' | b'\t' | b'/' | b',' | b'~')
}
