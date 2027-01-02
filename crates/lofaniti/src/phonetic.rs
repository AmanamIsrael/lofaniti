//! Finds listed terms that are spelled the way they sound: `phuck u`, `sok ma dik`,
//! `thunda faya ur papa`. Each word becomes a short signature without its vowels.

use crate::hash::ByteMap;
use crate::scratch::Scratch;
use crate::tier0::{is_phrase_gap, Class};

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
    for &ch in &b[..len] {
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

/// One sound for each word.
type Signature = Vec<Box<[u8]>>;

/// Signatures of terms that people spell by ear, by their first word.
#[derive(Clone, Debug, Default)]
pub struct PhoneticEngine {
    by_first: ByteMap<Box<[u8]>, Vec<Signature>>,
}

impl PhoneticEngine {
    /// `signature` holds one or more sounds, for example `sk m dk`.
    pub fn insert(&mut self, signature: &str) {
        let words: Signature = signature.split(' ').map(|w| w.as_bytes().into()).collect();
        self.by_first.entry(words[0].clone()).or_default().push(words);
    }

    /// The first place where the message sounds like a listed term, as (first token, tokens).
    pub fn find(&self, s: &mut Scratch) -> Option<(usize, usize)> {
        s.sounds.clear();
        s.sound_ends.clear();
        let mut buf = [0u8; 64];
        for t in &s.tokens {
            let word = &s.norm[t.start..t.end];
            if !t.exempt && word.iter().all(u8::is_ascii_lowercase) {
                let len = phonetic_token_into(word, &mut buf);
                s.sounds.extend_from_slice(&buf[..len]);
            }
            s.sound_ends.push(s.sounds.len());
        }
        let sound = |i: usize| &s.sounds[if i == 0 { 0 } else { s.sound_ends[i - 1] }..s.sound_ends[i]];
        for (i, token) in s.tokens.iter().enumerate() {
            let word = &s.norm[token.start..token.end];
            let listed = |sig: &[u8], phrases: bool| {
                self.by_first.get(sig).into_iter().flatten().find(|words| match words.len() {
                    1 => word.len() >= 5 && token.class != Some(Class::Allow),
                    n => {
                        phrases
                            && i + n <= s.tokens.len()
                            && s.tokens[i..i + n].windows(2).all(|t| is_phrase_gap(&s.norm[t[0].end..t[1].start]))
                            && (1..n).all(|k| sound(i + k) == &*words[k])
                    }
                })
            };
            if let Some(words) = listed(sound(i), true) {
                return Some((i, words.len()));
            }
            // Plurals: `bloejobs`, `buttplugz`
            if word.len() >= 6 && word.is_ascii() && matches!(word.last(), Some(b's' | b'z')) && !token.exempt {
                let len = phonetic_token_into(&word[..word.len() - 1], &mut buf);
                if len >= 3 && listed(&buf[..len], false).is_some() {
                    return Some((i, 1));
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
