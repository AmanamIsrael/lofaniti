//! Text normalizer. Training reads its features through this same code (`lofaniti features`),
//! so the model always sees text exactly as production does.
//!
//! Two stages:
//! 1. `fold_unicode` (skipped for ASCII): drops invisible characters and accents, turns styled
//!    letters (`𝖋`, `ꜰ`, `ⓕ`, `ˢ`) into plain ones, and turns emoji into spaces.
//! 2. `clean_words`: lowercases, decodes leetspeak inside words (`sh1t`, but not `A55` or `5pm`),
//!    repairs words that mix Latin and Cyrillic lookalikes, and limits repeats to two.

use unicode_normalization::char::decompose_compatible;

/// Append normalized `input` to `out`. `folded` is replaced with the stage 1 text, which still
/// has its digits and symbols.
pub(crate) fn normalize_into(input: &str, folded: &mut String, out: &mut Vec<u8>) {
    folded.clear();
    if input.is_ascii() && !input.contains('#') {
        folded.push_str(input);
    } else {
        fold_unicode(input, folded);
    }
    clean_words(folded, out);
}

/// Normalize into a new `String`. For terms and tools, not for the hot path.
pub fn normalize(input: &str) -> String {
    let (mut folded, mut out) = (String::new(), Vec::new());
    normalize_into(input, &mut folded, &mut out);
    String::from_utf8(out).expect("the normalizer writes whole characters")
}

fn fold_unicode(input: &str, out: &mut String) {
    let mut rest = input;
    let mut after_flag_letter = false;
    while let Some(ch) = rest.chars().next() {
        // Decode numeric HTML character entities like `&#117;` or `&#x75;`.
        if ch == '&' && rest.starts_with("&#") {
            if let Some((decoded, consumed)) = decode_html_entity(rest) {
                after_flag_letter = false;
                if decoded.is_ascii() {
                    out.push(decoded);
                } else {
                    fold_char(decoded, out);
                }
                rest = &rest[consumed..];
                continue;
            }
        }
        // Split CamelCase hashtags like `#KillAllMuslims` -> `#Kill All Muslims`.
        if ch == '#' {
            after_flag_letter = false;
            out.push('#');
            rest = &rest[1..];
            let end = rest.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(rest.len());
            let tag = &rest[..end];
            if tag.len() >= 4
                && tag.bytes().any(|b| b.is_ascii_lowercase())
                && tag.bytes().filter(|b| b.is_ascii_uppercase()).count() >= 2
            {
                let mut prev_lower = false;
                for b in tag.bytes() {
                    if prev_lower && b.is_ascii_uppercase() {
                        out.push(' ');
                    }
                    out.push(b as char);
                    prev_lower = b.is_ascii_lowercase();
                }
                rest = &rest[end..];
            }
            continue;
        }
        rest = &rest[ch.len_utf8()..];
        let flag_letter = flag_letter(ch);
        match flag_letter {
            // Two together make a country flag. One alone is a letter used to spell something.
            Some(letter) => {
                let paired = after_flag_letter || rest.chars().next().and_then(self::flag_letter).is_some();
                out.push(if paired { ' ' } else { letter });
            }
            None if ch.is_ascii() => out.push(ch),
            None => fold_char(ch, out),
        }
        after_flag_letter = flag_letter.is_some();
    }
}

fn decode_html_entity(s: &str) -> Option<(char, usize)> {
    let body = s.strip_prefix("&#")?;
    let semi = body.as_bytes().iter().take(24).position(|&b| b == b';')?;
    let digits = &body[..semi];
    let code = if let Some(hex) = digits.strip_prefix('x').or_else(|| digits.strip_prefix('X')) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let trimmed = hex.trim_start_matches('0');
        if trimmed.is_empty() {
            0
        } else {
            u32::from_str_radix(trimmed, 16).ok()?
        }
    } else {
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let trimmed = digits.trim_start_matches('0');
        if trimmed.is_empty() {
            0
        } else {
            trimmed.parse::<u32>().ok()?
        }
    };
    let ch = char::from_u32(code).filter(|c| !c.is_control())?;
    Some((ch, 2 + semi + 1))
}

fn flag_letter(ch: char) -> Option<char> {
    let offset = (ch as u32).checked_sub(0x1F1E6).filter(|o| *o < 26)?;
    Some((b'a' + offset as u8) as char)
}

fn fold_char(ch: char, out: &mut String) {
    if is_invisible(ch) || is_optional_mark(ch) {
        return;
    }
    if let Some(ascii) = latin_lookalike(ch) {
        out.push_str(ascii);
        return;
    }
    match ch as u32 {
        0x2018..=0x201B | 0x02BC => out.push('\''),
        // Accented Latin, dotted Devanagari, superscripts, letterlike symbols, enclosed, mathematical and fullwidth letters.
        0x00C0..=0x024F
        | 0x0958..=0x095F
        | 0x02B0..=0x02FF
        | 0x1D00..=0x1DBF
        | 0x1E00..=0x1EFF
        | 0x2070..=0x209C
        | 0x2100..=0x214F
        | 0x2460..=0x24FF
        | 0xFB00..=0xFB06
        | 0xFF01..=0xFF5E
        | 0x1D400..=0x1D7FF
        | 0x1F100..=0x1F12F => decompose_compatible(ch, |c| {
            if !is_optional_mark(c) {
                out.extend(c.to_lowercase());
            }
        }),
        // White-on-black and squared letters have no decomposition in Unicode.
        cp @ (0x1F130..=0x1F149 | 0x1F150..=0x1F169 | 0x1F170..=0x1F189) => {
            out.push((b'a' + ((cp - 0x1F130) % 32) as u8) as char);
        }
        0x1F595 => out.push_str(" middlefinger "),
        0x00A0 | 0x1680 | 0x2022 | 0x2000..=0x200A | 0x202F | 0x205F | 0x2800 | 0x3000 => out.push(' '),
        0x2010..=0x2015 | 0x2212 => out.push('-'),
        0x201C..=0x201F | 0x00AB | 0x00BB => out.push('"'),
        0x00B7 | 0x2026 | 0x3001 | 0x3002 | 0x0964 | 0x0965 | 0x06D4 | 0x1362 => out.push('.'),
        0x060C | 0x061B | 0x1363..=0x1366 => out.push(','),
        0x00BF | 0x061F | 0x1367 => out.push('?'),
        0x00A1 => out.push('!'),
        0x1361 | 0x2039 | 0x203A => out.push(' '),
        0x05BE => out.push('-'),
        // Arrows, symbols, dingbats and emoji.
        0x2190..=0x2BFF | 0x1F000..=0x1FAFF => out.push(' '),
        _ => out.extend(ch.to_lowercase().filter(|c| !is_optional_mark(*c))),
    }
}

/// Characters that take no space on screen: joiners, direction marks, fillers, variation selectors, tags.
fn is_invisible(ch: char) -> bool {
    matches!(ch as u32,
        0x00AD | 0x034F | 0x061C | 0x115F | 0x1160 | 0x17B4 | 0x17B5 | 0x180B..=0x180F
        | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0x3164 | 0xFE00..=0xFE0F
        | 0xFEFF | 0xFFA0 | 0xFFF0..=0xFFFB | 0x1D173..=0x1D17A | 0xE0000..=0xE0FFF)
}

/// Marks that decorate a word without changing it: accents, Hebrew points, Arabic vowels.
/// Indic vowel signs are not here. They are part of the spelling.
fn is_optional_mark(ch: char) -> bool {
    matches!(ch as u32,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2
        | 0x05C4..=0x05C5 | 0x05C7 | 0x0610..=0x061A | 0x0640 | 0x064B..=0x065F | 0x0670
        | 0x093C | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED
        | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

/// Letters that look Latin but that Unicode does not decompose: small capitals, strokes, hooks, Armenian.
fn latin_lookalike(ch: char) -> Option<&'static str> {
    Some(match ch {
        'ᴀ' | 'ɑ' | 'Ɑ' | 'ⱥ' | 'Ⱥ' => "a",
        'ʙ' | 'ƀ' | 'Ƀ' | 'ɓ' | 'Ɓ' => "b",
        'ᴄ' | 'ƈ' | 'Ƈ' | 'ȼ' | 'Ȼ' | 'ɕ' | 'ϲ' | 'Ϲ' => "c",
        'ᴅ' | 'đ' | 'Đ' | 'ɗ' | 'Ɗ' | 'ɖ' | 'Ɖ' | 'ð' | 'Ð' | 'ԁ' | 'Ԁ' => "d",
        'ᴇ' | 'ɛ' | 'Ɛ' | 'ǝ' | 'Ǝ' | 'ə' | 'Ə' | 'ɇ' | 'Ɇ' => "e",
        'ꜰ' | 'ƒ' | 'Ƒ' => "f",
        'ɢ' | 'ɡ' | 'ɠ' | 'Ɠ' | 'ǥ' | 'Ǥ' | 'ց' => "g",
        'ʜ' | 'ħ' | 'Ħ' | 'ɦ' | 'հ' | 'ի' => "h",
        'ɪ' | 'ı' | 'ɨ' | 'Ɨ' | 'ɩ' => "i",
        'ᴊ' | 'ɉ' | 'ȷ' | 'ϳ' | 'յ' => "j",
        'ᴋ' | 'ƙ' | 'Ƙ' | 'ĸ' => "k",
        'ʟ' | 'ł' | 'Ł' | 'ƚ' | 'ɫ' | 'ɭ' => "l",
        'ᴍ' | 'ɱ' => "m",
        'ɴ' | 'ɲ' | 'Ɲ' | 'ŋ' | 'Ŋ' | 'ƞ' | 'ո' => "n",
        'ᴏ' | 'ø' | 'Ø' | 'ɔ' | 'Ɔ' | 'ɵ' | 'օ' | 'Օ' => "o",
        'ᴘ' | 'ƥ' | 'Ƥ' => "p",
        'ʀ' | 'ɍ' | 'ɾ' | 'ɽ' => "r",
        'ꜱ' | 'ʂ' | 'ȿ' => "s",
        'ᴛ' | 'ŧ' | 'Ŧ' | 'ƭ' | 'ʈ' => "t",
        'ᴜ' | 'ʉ' | 'Ʉ' | 'ս' | 'Ս' => "u",
        'ᴠ' | 'ʋ' | 'Ʋ' | 'ⱱ' => "v",
        'ᴡ' | 'ɯ' | 'ա' => "w",
        'ʏ' | 'ƴ' | 'Ƴ' | 'ɏ' => "y",
        'ᴢ' | 'ƶ' | 'Ƶ' | 'ȥ' => "z",
        'æ' | 'Æ' => "ae",
        'œ' | 'Œ' => "oe",
        _ => return None,
    })
}

/// Cyrillic and Greek letters that look like a Latin letter.
pub fn confusable_to_latin(ch: char) -> Option<u8> {
    Some(match ch {
        'а' | 'α' => b'a',
        'е' | 'ε' => b'e',
        'о' | 'ο' => b'o',
        'р' | 'ρ' => b'p',
        'с' => b'c',
        'у' => b'y',
        'х' | 'χ' => b'x',
        'і' | 'ι' => b'i',
        'ј' => b'j',
        'һ' => b'h',
        'ѕ' => b's',
        'к' | 'κ' => b'k',
        'м' => b'm',
        'т' | 'τ' => b't',
        _ => return None,
    })
}

fn latin_to_cyrillic(ch: char) -> char {
    match ch {
        'a' => 'а',
        'e' => 'е',
        'o' | '0' => 'о',
        'p' => 'р',
        'c' => 'с',
        'y' => 'у',
        'x' => 'х',
        'k' => 'к',
        'm' => 'м',
        't' => 'т',
        'h' => 'н',
        'b' => 'в',
        '3' => 'з',
        _ => ch,
    }
}

pub(crate) fn is_leet_symbol(b: u8) -> bool {
    matches!(b, b'@' | b'$' | b'+' | b'!' | b'|')
}

/// The letter a digit or symbol stands for. `8`, `9`, `2` and `6` have no common reading.
pub(crate) fn leet_letter(b: u8) -> Option<u8> {
    Some(match b {
        b'@' | b'4' => b'a',
        b'3' => b'e',
        b'1' | b'!' | b'|' => b'i',
        b'0' => b'o',
        b'$' | b'5' => b's',
        b'7' | b'+' => b't',
        _ => return None,
    })
}

fn is_word_char(ch: char) -> bool {
    if ch.is_ascii() {
        ch.is_ascii_alphanumeric() || is_leet_symbol(ch as u8)
    } else {
        ch.is_alphanumeric()
    }
}

/// Writes characters and drops the third and later copies in a row (`fuuuuck` -> `fuuck`).
struct Writer<'a> {
    out: &'a mut Vec<u8>,
    last: [char; 2],
}

impl Writer<'_> {
    fn push(&mut self, ch: char) {
        if self.last == [ch, ch] {
            return;
        }
        self.last = [self.last[1], ch];
        if ch.is_ascii() {
            self.out.push(ch as u8);
        } else {
            self.out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
        }
    }
}

fn clean_words(text: &str, out: &mut Vec<u8>) {
    let mut w = Writer { out, last: ['\0'; 2] };
    let mut rest = text;
    while let Some(ch) = rest.chars().next() {
        if !is_word_char(ch) {
            w.push(ch);
            rest = &rest[ch.len_utf8()..];
            continue;
        }
        let end = rest.find(|c| !is_word_char(c)).unwrap_or(rest.len());
        let (word, tail) = rest.split_at(end);
        clean_word(word, &mut w);
        rest = tail;
    }
}

fn clean_word(word: &str, w: &mut Writer<'_>) {
    let has_latin = word.bytes().any(|b| b.is_ascii_alphabetic());
    if !has_latin {
        word.chars().for_each(|ch| w.push(ch));
        return;
    }
    // `наxуй` has letters that only Cyrillic has, so its Latin letters are the fakes.
    let is_cyrillic = !word.is_ascii()
        && word.chars().any(|c| matches!(c, '\u{0400}'..='\u{04FF}') && confusable_to_latin(c).is_none());
    if is_cyrillic {
        word.chars().for_each(|ch| w.push(latin_to_cyrillic(ch.to_ascii_lowercase())));
        return;
    }
    // `f|u|c|k`: the symbols only keep the letters apart.
    let b = word.as_bytes();
    if b.len() >= 5
        && is_leet_symbol(b[1])
        && b.iter().enumerate().all(|(i, c)| (i % 2 == 1 && *c == b[1]) || (i % 2 == 0 && c.is_ascii_alphabetic()))
    {
        word.chars().for_each(|ch| w.push(ch.to_ascii_lowercase()));
        return;
    }
    // Digits and symbols stand for letters only between letters: `sh1t` and `a$$hole`, not `A55` or `7pm`.
    let is_letter = |c: char| c.is_ascii_alphabetic() || confusable_to_latin(c).is_some();
    let first = word.find(is_letter).unwrap_or(0);
    let last = word.rfind(is_letter).unwrap_or(0);
    for (i, ch) in word.char_indices() {
        let mapped = if ch.is_ascii_alphabetic() {
            ch.to_ascii_lowercase()
        } else if ch.is_ascii() {
            let inside = first < i && i < last;
            leet_letter(ch as u8).filter(|_| inside).map_or(ch, char::from)
        } else {
            confusable_to_latin(ch).map_or(ch, char::from)
        };
        w.push(mapped);
    }
}

/// Remove every repeat (`boobies` -> `bobies`, `oloshiii` -> `oloshi`). Returns the length written.
pub fn collapse_repeats_into(tok: &[u8], out: &mut [u8]) -> usize {
    let mut n = 0;
    for &b in tok {
        if (n == 0 || out[n - 1] != b) && n < out.len() {
            out[n] = b;
            n += 1;
        }
    }
    n
}
