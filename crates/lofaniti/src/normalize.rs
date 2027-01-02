//! Zero-allocation single-pass UTF-8 text normalizer for high-volume chat moderation.
//!
//! Handles:
//! - Ultra-fast ASCII path (leetspeak, lowercase, 3+ repeat collapse)
//! - Full UTF-8 path (zero-width stripping, combining diacritics strip, fullwidth & math bold fold,
//!   Cyrillic/Greek homoglyph folding ONLY when mixed with Latin so Russian/Ukrainian stay authentic)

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
        let mut n = 0usize;
        let mut prev1 = 0u8;
        let mut prev2 = 0u8;
        for &raw in bytes {
            let b = match raw {
                b'A'..=b'Z' => raw + 32,
                b'@' | b'4' => b'a',
                b'3' => b'e',
                b'1' | b'!' | b'|' => b'i',
                b'0' => b'o',
                b'$' | b'5' => b's',
                b'7' | b'+' => b't',
                _ => raw,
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
                break;
            }
        }
        return n;
    }

    // Full multilingual UTF-8 path:
    // Only apply Cyrillic/Greek -> Latin homoglyph folding when the text actually mixes Latin letters!
    // This keeps authentic Russian/Ukrainian/Greek/Arabic/CJK/Amharic intact.
    let has_latin = bytes.iter().any(|b| b.is_ascii_alphabetic())
        || input.chars().any(|ch| {
            let cp = ch as u32;
            (0xFF21..=0xFF5A).contains(&cp) || (0x1D400..=0x1D7FF).contains(&cp)
        });

    let mut n = 0usize;
    let mut prev1 = '\0';
    let mut prev2 = '\0';
    let mut tmp = [0u8; 4];

    for ch in input.chars() {
        let cp = ch as u32;
        // Strip zero-width, directional marks, soft hyphen, combining grapheme joiner, Arabic tatweel
        if matches!(
            cp,
            0x200B..=0x200F | 0x202A..=0x202E | 0x2060 | 0xFEFF | 0x00AD | 0x034F | 0x0640
        ) {
            continue;
        }
        // Strip combining non-spacing marks (Mn) matching Python's `unicodedata.category == "Mn"`:
        // Latin diacritics, Hebrew/Arabic harakat, Devanagari matras/nukta/virama!
        if matches!(
            cp,
            0x0300..=0x036F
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
        ) {
            continue;
        }
        // Fold fullwidth ASCII and mathematical alphanumeric symbols (bold/italic/sans/mono)
        let folded = match cp {
            0xFF01..=0xFF5E => char::from_u32(cp - 0xFEE0).unwrap_or(ch),
            // Math Bold A-Z / a-z
            0x1D400..=0x1D419 => char::from_u32(b'a' as u32 + (cp - 0x1D400)).unwrap_or(ch),
            0x1D41A..=0x1D433 => char::from_u32(b'a' as u32 + (cp - 0x1D41A)).unwrap_or(ch),
            // Math Italic A-Z / a-z
            0x1D434..=0x1D44D => char::from_u32(b'a' as u32 + (cp - 0x1D434)).unwrap_or(ch),
            0x1D44E..=0x1D467 => char::from_u32(b'a' as u32 + (cp - 0x1D44E)).unwrap_or(ch),
            // Math Sans A-Z / a-z
            0x1D5A0..=0x1D5B9 => char::from_u32(b'a' as u32 + (cp - 0x1D5A0)).unwrap_or(ch),
            0x1D5BA..=0x1D5D3 => char::from_u32(b'a' as u32 + (cp - 0x1D5BA)).unwrap_or(ch),
            // Math Sans Bold A-Z / a-z
            0x1D5D4..=0x1D5ED => char::from_u32(b'a' as u32 + (cp - 0x1D5D4)).unwrap_or(ch),
            0x1D5EE..=0x1D607 => char::from_u32(b'a' as u32 + (cp - 0x1D5EE)).unwrap_or(ch),
            _ => ch,
        };

        for lc in folded.to_lowercase() {
            let mapped = match lc {
                // Arabic / Persian orthographic unification (alef variants, taa marbuta, alef maksura, kaf/yeh)
                '\u{0622}' | '\u{0623}' | '\u{0625}' | '\u{0671}' => '\u{0627}',
                '\u{0629}' => '\u{0647}',
                '\u{0649}' | '\u{06CC}' => '\u{064A}',
                '\u{06A9}' => '\u{0643}',
                _ if has_latin => match lc {
                    '\u{0430}' | '\u{03B1}' | '@' | '4' => 'a',
                    '\u{0435}' | '\u{03B5}' | '3' => 'e',
                    '\u{043E}' | '\u{03BF}' | '0' => 'o',
                    '\u{0440}' | '\u{03C1}' => 'p',
                    '\u{0441}' => 'c',
                    '\u{0443}' => 'y',
                    '\u{0445}' => 'x',
                    '\u{0456}' | '\u{03B9}' | '1' | '!' | '|' => 'i',
                    '\u{0458}' => 'j',
                    '\u{04BB}' => 'h',
                    '\u{0455}' | '$' | '5' => 's',
                    '\u{043A}' => 'k',
                    '\u{043C}' => 'm',
                    '\u{0442}' | '7' | '+' => 't',
                    // Latin precomposed accents -> base ASCII
                    'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' => 'a',
                    'é' | 'è' | 'ê' | 'ë' => 'e',
                    'í' | 'ì' | 'î' | 'ï' => 'i',
                    'ó' | 'ò' | 'ô' | 'ö' | 'õ' => 'o',
                    'ú' | 'ù' | 'û' | 'ü' => 'u',
                    'ñ' => 'n',
                    'ç' => 'c',
                    _ => lc,
                },
                _ => lc,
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

/// Check if a byte is an ASCII word separator used in spacing evasion (`f u c k`, `s.h.i.t`, `b-i-t-c-h`).
#[inline(always)]
pub fn is_evasion_sep(b: u8) -> bool {
    matches!(b, b' ' | b'.' | b'_' | b'-' | b'*' | b'\t')
}
