//! Tier 0: word lists, and the tricks people use to hide listed words.
//!
//! `weights/terms.tsv` holds every term with its kind. Terms go through the same normalizer as
//! messages when the engine loads.

use crate::hash::ByteMap;
use crate::normalize::{collapse_repeats_into, confusable_to_latin, leet_letter, normalize};
use crate::phonetic::PhoneticEngine;
use crate::policy::{Severity, Tier};
use crate::scratch::{is_hex_color, is_opaque_url_segment, url_path_after_host, word_spans, Scratch, Token};
use std::collections::BTreeSet;

/// What the word table says about a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    /// A harmless word that contains a bad one (`Scunthorpe`, `cocktail`).
    Allow,
    /// Swearing. Bad manners, but not aimed at anyone by itself.
    Swear,
    /// A slur, threat, curse, sexual harassment or strong insult.
    Severe,
}

impl Class {
    fn severity(self) -> Severity {
        match self {
            Class::Allow => Severity::None,
            Class::Swear => Severity::Moderate,
            Class::Severe => Severity::Severe,
        }
    }
}

pub struct Hit {
    pub tier: Tier,
    pub severity: Severity,
    pub matched: String,
    /// False when the word is too mild for the policy, or when it is quoted (`he called me a ...`).
    pub blocks: bool,
}

type Word = Box<[u8]>;

/// Phrases, found by their first word.
#[derive(Clone, Debug)]
pub struct Phrases<T> {
    by_first: ByteMap<Word, Vec<(Vec<Word>, T)>>,
}

impl<T> Default for Phrases<T> {
    fn default() -> Self {
        Self { by_first: ByteMap::default() }
    }
}

impl<T> Phrases<T> {
    pub fn insert(&mut self, term: &str, value: T) {
        let norm = normalize(term);
        let words: Vec<Word> = word_spans(norm.as_bytes()).map(|(s, e)| norm.as_bytes()[s..e].into()).collect();
        if let Some(first) = words.first() {
            self.by_first.entry(collapse(first).as_slice().into()).or_default().push((words, value));
        }
    }

    fn has_word(&self, word: &[u8]) -> bool {
        self.by_first
            .get(collapse(word).as_slice())
            .into_iter()
            .flatten()
            .any(|(words, _)| words.len() == 1 && *words[0] == *word)
    }

    /// The phrases that start at token `i`, with their length in words.
    pub fn at<'a>(&'a self, s: &'a Scratch, i: usize) -> impl Iterator<Item = (&'a T, usize)> + 'a {
        let first = if self.by_first.is_empty() { &[] } else { s.word(i) };
        let found =
            if has_double(first) { self.by_first.get(collapse(first).as_slice()) } else { self.by_first.get(first) };
        found.into_iter().flatten().filter_map(move |(words, value)| {
            let tokens = s.tokens.get(i..i + words.len())?;
            let joined = tokens.windows(2).all(|t| is_phrase_gap(&s.norm[t[0].end..t[1].start]));
            let same = tokens.iter().zip(words).all(|(t, w)| is_same_word(&s.norm[t.start..t.end], w));
            (joined && same).then_some((value, words.len()))
        })
    }
}

/// Terms that count inside a longer word: `unfuckingbelievable`, 你这个傻逼滚蛋吧.
#[derive(Clone, Debug)]
pub struct Parts<T> {
    /// One bit for each hash of three bytes. Almost every position in a message stops here.
    starts: [u64; 32],
    by_start: ByteMap<[u8; 3], Vec<(Word, T)>>,
}

impl<T> Default for Parts<T> {
    fn default() -> Self {
        Self { starts: [0; 32], by_start: ByteMap::default() }
    }
}

impl<T> Parts<T> {
    fn bit(b: &[u8]) -> (usize, u64) {
        let h = (b[0] as usize).wrapping_mul(7) ^ (b[1] as usize).wrapping_mul(61) ^ (b[2] as usize).wrapping_mul(509);
        ((h >> 6) % 32, 1 << (h % 64))
    }

    /// `term` is normalized and has at least three bytes.
    fn insert(&mut self, term: &[u8], value: T) {
        let (i, bit) = Self::bit(term);
        self.starts[i] |= bit;
        self.by_start.entry([term[0], term[1], term[2]]).or_default().push((term.into(), value));
    }

    fn remove(&mut self, term: &[u8]) {
        self.by_start.values_mut().for_each(|terms| terms.retain(|(t, _)| **t != *term));
    }

    pub fn find<'a>(&'a self, word: &'a [u8]) -> impl Iterator<Item = &'a T> + 'a {
        word.windows(3)
            .enumerate()
            .filter(|(_, three)| {
                let (i, bit) = Self::bit(three);
                self.starts[i] & bit != 0
            })
            .filter_map(|(at, three)| Some((at, self.by_start.get(three)?)))
            .flat_map(move |(at, terms)| terms.iter().filter(move |(t, _)| word[at..].starts_with(t)))
            .map(|(_, value)| value)
    }
}

/// The words and phrases that one tenant always blocks.
#[derive(Default)]
pub struct Blocklist {
    phrases: Phrases<String>,
    parts: Parts<String>,
}

impl Blocklist {
    pub fn insert(&mut self, term: &str) {
        let norm = normalize(term);
        let norm = norm.trim();
        if is_part(norm) {
            self.parts.insert(norm.as_bytes(), term.into());
        } else {
            self.phrases.insert(norm, term.into());
        }
    }

    pub fn find<'a>(&'a self, s: &'a Scratch) -> Option<&'a str> {
        let whole = |i| self.phrases.at(s, i).next().map(|(term, _)| term);
        (0..s.tokens.len()).find_map(|i| whole(i).or_else(|| self.parts.find(s.word(i)).next())).map(String::as_str)
    }
}

#[derive(Clone, Debug)]
pub struct Tier0Engine {
    words: ByteMap<Word, Class>,
    /// The same words, found without their doubled letters. Used for words that have some (`fuuck`).
    stretched: ByteMap<Word, Vec<(Word, Class)>>,
    parts: Parts<Class>,
    phrases: Phrases<(String, Class)>,
    /// Words that people hide with symbols (`f***`), by first letter.
    masked: ByteMap<char, Vec<(Vec<char>, Class)>>,
    phonetic: PhoneticEngine,
    byte_size: usize,
}

impl Tier0Engine {
    /// Read `kind<TAB>term` lines. Kinds: `allow` (before the others), `swear`, `severe`, `swear-part`, `severe-part`,
    /// `masked`, `sound`.
    pub fn from_terms(text: &str) -> Result<Self, String> {
        let mut t = Self {
            words: ByteMap::default(),
            stretched: ByteMap::default(),
            parts: Parts::default(),
            phrases: Phrases::default(),
            masked: ByteMap::default(),
            phonetic: PhoneticEngine::default(),
            byte_size: text.len(),
        };
        let mut masked = Vec::new();
        for (n, line) in text.lines().enumerate().filter(|(_, l)| !l.is_empty() && !l.starts_with('#')) {
            let (kind, term) = line.split_once('\t').ok_or_else(|| format!("terms line {}: no tab", n + 1))?;
            match kind {
                "allow" => t.add(term, Class::Allow),
                "swear" => t.add(term, Class::Swear),
                "severe" => t.add(term, Class::Severe),
                "swear-part" if term.len() >= 3 => t.parts.insert(term.as_bytes(), Class::Swear),
                "severe-part" if term.len() >= 3 => t.parts.insert(term.as_bytes(), Class::Severe),
                "masked" => masked.push(term),
                "sound" => t.phonetic.insert(term),
                _ => return Err(format!("terms line {}: unknown kind {kind:?}", n + 1)),
            }
        }
        for term in masked {
            let class = t.class_of(term.as_bytes()).or_else(|| t.parts.find(term.as_bytes()).max().copied());
            let class = class.ok_or_else(|| format!("masked term {term:?} is not in the word list"))?;
            let letters: Vec<char> = term.chars().collect();
            t.masked.entry(letters[0]).or_default().push((letters, class));
        }
        Ok(t)
    }

    fn add(&mut self, term: &str, class: Class) {
        let norm = normalize(term);
        let norm = norm.trim();
        if word_spans(norm.as_bytes()).nth(1).is_some() {
            self.phrases.insert(norm, (norm.to_string(), class));
        } else if is_part(norm) && class != Class::Allow {
            self.parts.insert(norm.as_bytes(), class);
        } else {
            // A word on both lists is allowed: `k1ke` is a slur, but Kike is a name.
            if self.class_of(norm.as_bytes()) == Some(Class::Allow) {
                return;
            }
            self.words.insert(norm.as_bytes().into(), class);
            let short = collapse(norm.as_bytes());
            if class != Class::Allow && short.as_slice().len() >= 3 {
                self.stretched.entry(short.as_slice().into()).or_default().push((norm.as_bytes().into(), class));
            }
        }
    }

    pub fn byte_size(&self) -> usize {
        self.byte_size
    }

    /// The tenant allows this term.
    pub fn forget(&mut self, term: &str) {
        self.parts.remove(normalize(term).trim().as_bytes());
    }

    #[inline]
    pub fn class_of(&self, word: &[u8]) -> Option<Class> {
        self.words.get(word).copied()
    }

    /// Exact word, or the same word with letters repeated.
    fn look_up(&self, word: &[u8]) -> Option<Class> {
        self.class_of(word).or_else(|| {
            let terms = has_double(word).then(|| self.stretched.get(collapse(word).as_slice())).flatten()?;
            terms.iter().filter(|(term, _)| is_same_word(word, term)).map(|(_, class)| *class).max()
        })
    }

    /// Returns the first hit that blocks, or else the worst one that does not. Tokens of a hit
    /// that does not block become exempt, so the model judges the rest of the message alone.
    pub fn check(&self, s: &mut Scratch, allowed: &Phrases<()>, block_severity: Severity) -> Option<Hit> {
        let mut found = Found { allowed, block_severity, soft: None };
        let scan = self
            .check_tokens(s, &mut found)
            .and_then(|()| self.check_spaced(s, &mut found))
            .and_then(|()| self.check_disguised(s, &mut found))
            .and_then(|()| self.check_sounds(s, &mut found));
        scan.err().or(found.soft)
    }

    fn check_tokens(&self, s: &mut Scratch, found: &mut Found<'_>) -> Result<(), Hit> {
        for i in 0..s.tokens.len() {
            let token = s.tokens[i];
            if token.exempt {
                continue;
            }
            let mut guarded_len = 0;
            let phrase = self.phrases.at(s, i).find(|((text, _), len)| {
                if s.tokens[i..i + len].iter().any(|t| t.exempt) {
                    return false;
                }
                if is_harmless(s, i, *len, text) {
                    guarded_len = guarded_len.max(*len);
                    return false;
                }
                true
            });
            if let Some(((text, class), len)) = phrase {
                if *class != Class::Allow {
                    let quoted = is_quoted(s, i);
                    found.add(Tier::Tier0Phrase, *class, text.as_bytes(), quoted)?;
                }
                s.tokens[i..i + len].iter_mut().for_each(|t| t.exempt = true);
                continue;
            }
            if guarded_len > 0 {
                s.tokens[i..i + guarded_len].iter_mut().for_each(|t| t.exempt = true);
                continue;
            }
            let word = s.word(i);
            if word.len() < 3 {
                continue;
            }
            if token.class == Some(Class::Allow) {
                if is_harmless(s, i, 1, std::str::from_utf8(word).unwrap_or("")) {
                    s.tokens[i].exempt = true;
                }
                continue;
            }
            let Some((tier, class)) = self.judge_word(word, token.class) else { continue };
            if is_harmless(s, i, 1, std::str::from_utf8(word).unwrap_or("")) {
                s.tokens[i].exempt = true;
                continue;
            }
            found.add(tier, class, word, is_quoted(s, i))?;
            s.tokens[i].exempt = true;
        }
        Ok(())
    }

    fn judge_word(&self, word: &[u8], exact: Option<Class>) -> Option<(Tier, Class)> {
        if let Some(class) = exact {
            return Some((Tier::Tier0Word, class));
        }
        if let Some(class) = self.look_up(word).filter(|c| *c != Class::Allow) {
            return Some((Tier::Tier0Obfuscation, class));
        }
        if word.is_ascii() {
            // `bitch2`, `69slut`
            let core = trim(word, |b| b.is_ascii_digit());
            if core.len() >= 4 && core.len() < word.len() {
                match self.class_of(core) {
                    Some(Class::Allow) => return None,
                    Some(class) => return Some((Tier::Tier0Word, class)),
                    None => {}
                }
            }
        } else if let Some(latin) = all_lookalikes(word) {
            // A whole word of Cyrillic letters that look Latin: `тітѕ`
            return self.look_up(&latin).filter(|c| *c != Class::Allow).map(|c| (Tier::Tier0Obfuscation, c));
        }
        if word.len() >= 5 {
            return self.parts.find(word).copied().filter(|c| *c != Class::Allow).max().map(|c| (Tier::Tier0Word, c));
        }
        None
    }

    /// Letters typed one by one: `f u c k`, `s.h.i.t`, `(f)(u)(c)(k)`.
    fn check_spaced(&self, s: &mut Scratch, found: &mut Found<'_>) -> Result<(), Hit> {
        let is_single = |t: &Token| {
            let b = s.norm[t.start];
            !t.exempt && t.end - t.start == if b < 0x80 { 1 } else { 2 }
        };
        let mut i = 0;
        while i < s.tokens.len() {
            let mut end = i;
            while end < s.tokens.len()
                && is_single(&s.tokens[end])
                && (end == i || s.tokens[end].start - s.tokens[end - 1].end <= 3)
            {
                end += 1;
            }
            if end - i >= 3 {
                let joined: Vec<u8> = s.tokens[i..end].iter().flat_map(|t| &s.norm[t.start..t.end]).copied().collect();
                let letters = joined.iter().filter(|b| !b.is_ascii_digit()).count();
                let digits_ok = letters == joined.len() || (letters >= 2 && joined.len() >= 4);
                // `a c l i t`, `i f u c k`
                let after_short_word = matches!(joined[0], b'a' | b'i' | b'u') && joined.len() >= 4;
                let hit = if digits_ok {
                    self.look_up_leet(&joined)
                        .or_else(|| after_short_word.then(|| self.look_up_leet(&joined[1..])).flatten())
                } else {
                    None
                };
                if let Some((word, class)) = hit {
                    found.add(Tier::Tier0Obfuscation, class, &word, is_quoted(s, i))?;
                    s.tokens[i..end].iter_mut().for_each(|t| t.exempt = true);
                }
            }
            i = end.max(i + 1);
        }
        Ok(())
    }

    /// Try every reading of a word with digits or symbols for letters. `1` can be `i` or `l`.
    fn look_up_leet(&self, word: &[u8]) -> Option<(Vec<u8>, Class)> {
        let is_one = |b: &u8| matches!(b, b'1' | b'!' | b'|');
        let ones = word.iter().filter(|b| is_one(b)).count().min(4);
        for reading in 0..1u32 << ones {
            let mut nth = 0;
            let plain: Option<Vec<u8>> = word
                .iter()
                .map(|b| match b {
                    b'a'..=b'z' | 0x80.. => Some(*b),
                    b'8' => Some(b'b'),
                    b'9' => Some(b'g'),
                    b if is_one(b) => {
                        nth += 1;
                        Some(if nth <= ones && reading >> (nth - 1) & 1 == 1 { b'l' } else { b'i' })
                    }
                    b => leet_letter(*b),
                })
                .collect();
            let plain = plain?;
            match self.look_up(&plain) {
                Some(Class::Allow) => return None,
                Some(class) => return Some((plain, class)),
                None => {}
            }
            if let Some(class) = self.parts.find(&plain).max().copied() {
                return Some((plain, class));
            }
        }
        None
    }

    /// Words with symbols in them: `f***`, `s#it`, `c1it`, `$hit`, `b-tch`.
    fn check_disguised(&self, s: &mut Scratch, found: &mut Found<'_>) -> Result<(), Hit> {
        let mut exempt = BTreeSet::new();
        let splits = |c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    ',' | ';'
                        | ':'
                        | '"'
                        | '\''
                        | '('
                        | ')'
                        | '['
                        | ']'
                        | '{'
                        | '}'
                        | '<'
                        | '>'
                        | '/'
                        | '\\'
                        | '?'
                        | '='
                        | '`'
                )
        };
        let mut pos = 0;
        for chunk in s.folded.split(splits) {
            let chunk_start = pos;
            pos += chunk.len() + s.folded[pos + chunk.len()..].chars().next().map_or(0, char::len_utf8);
            let odd = |b: u8| !b.is_ascii_alphabetic() && b < 0x80;
            if chunk.len() < 3 || chunk.len() > 48 || !chunk.bytes().any(odd) || !chunk.bytes().any(|b| !odd(b)) {
                continue;
            }
            if is_hex_color(chunk) || is_in_opaque_url(&s.folded, chunk_start, chunk) {
                continue;
            }
            let word = chunk
                .trim_start_matches('#')
                .trim_matches(|c| matches!(c, '.' | '-' | '_' | '~'))
                .trim_end_matches('!')
                .to_lowercase();
            // Markdown: `*bold*`, `**bold**`
            let mut word = word.as_str();
            while let Some(inner) = word.strip_prefix('*') {
                word = inner.strip_suffix('*').unwrap_or(inner);
            }
            let hit = self.look_up_symbols(word).or_else(|| self.look_up_mask(word));
            if let Some((word, class)) = hit {
                let quoted = is_quoted_folded(&s.folded[..chunk_start]);
                found.add(Tier::Tier0Obfuscation, class, &word, quoted)?;
                let norm = normalize(chunk);
                exempt.extend(word_spans(norm.as_bytes()).map(|(a, b)| norm.as_bytes()[a..b].to_vec()));
            }
        }
        if !exempt.is_empty() {
            let Scratch { norm, tokens, .. } = s;
            tokens.iter_mut().for_each(|t| t.exempt |= exempt.contains(&norm[t.start..t.end]));
        }
        Ok(())
    }

    fn look_up_symbols(&self, word: &str) -> Option<(Vec<u8>, Class)> {
        let b = word.as_bytes();
        let is_leet = |b: u8| b.is_ascii_digit() || leet_letter(b).is_some();
        let letters = b.iter().filter(|b| b.is_ascii_lowercase()).count();
        // The normalizer has decoded everything else. A short code such as `A55` is not a word.
        let undecided = b.iter().any(|b| matches!(b, b'1' | b'!' | b'|' | b'8' | b'9'));
        let digit_edge = b.first()?.is_ascii_digit() || b.last()?.is_ascii_digit();
        let edge = is_leet(b[0]) || is_leet(b[b.len() - 1]);
        if !(undecided || edge) || letters < 1 || b.len() < if digit_edge || undecided { 4 } else { 3 } {
            return None;
        }
        self.look_up_leet(b)
    }

    fn look_up_mask(&self, word: &str) -> Option<(Vec<u8>, Class)> {
        let pattern = read_mask(word)?;
        let words = self.masked.get(&pattern[0])?;
        let (letters, class) = words.iter().find(|(w, _)| mask_hides(&pattern, w))?;
        Some((letters.iter().collect::<String>().into_bytes(), *class))
    }

    /// Words spelled by ear: `phuck`, `sok ma dik`.
    fn check_sounds(&self, s: &mut Scratch, found: &mut Found<'_>) -> Result<(), Hit> {
        let Some((i, len)) = self.phonetic.find(s) else { return Ok(()) };
        let text = s.norm[s.tokens[i].start..s.tokens[i + len - 1].end].to_vec();
        let quoted = is_quoted(s, i);
        found.add(Tier::Tier0Obfuscation, Class::Severe, &text, quoted)?;
        s.tokens[i..i + len].iter_mut().for_each(|t| t.exempt = true);
        Ok(())
    }
}

struct Found<'a> {
    /// Terms of the tenant. The exempt tokens cover plain words, and this covers disguised ones.
    allowed: &'a Phrases<()>,
    block_severity: Severity,
    soft: Option<Hit>,
}

impl Found<'_> {
    /// `Err` carries a hit that blocks, so that `?` stops the scan.
    fn add(&mut self, tier: Tier, class: Class, matched: &[u8], quoted: bool) -> Result<(), Hit> {
        if self.allowed.has_word(matched) {
            return Ok(());
        }
        let severity = class.severity();
        let blocks = severity >= self.block_severity && !quoted;
        let hit = Hit { tier, severity, matched: String::from_utf8_lossy(matched).into_owned(), blocks };
        if blocks {
            return Err(hit);
        }
        if self.soft.as_ref().is_none_or(|s| severity > s.severity) {
            self.soft = Some(hit);
        }
        Ok(())
    }
}

/// Talk about a word, not use of it: `he called me a ...`, `the word ...`, `someone wrote ... on it`.
fn is_quoted(s: &Scratch, i: usize) -> bool {
    let before: Vec<&[u8]> = s.tokens[i.saturating_sub(6)..i]
        .iter()
        .rev()
        .map(|t| &s.norm[t.start..t.end])
        .skip_while(|w| matches!(*w, b"a" | b"an" | b"the"))
        .collect();
    is_quoted_words(&before)
}

fn is_quoted_folded(prefix: &str) -> bool {
    let mut words: Vec<Vec<u8>> = prefix
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .rev()
        .take(6)
        .map(|w| w.to_ascii_lowercase().into_bytes())
        .collect();
    let start = words.iter().position(|w| !matches!(w.as_slice(), b"a" | b"an" | b"the")).unwrap_or(words.len());
    words.drain(..start);
    let refs: Vec<&[u8]> = words.iter().map(Vec::as_slice).collect();
    is_quoted_words(&refs)
}

fn is_quoted_words(before: &[&[u8]]) -> bool {
    match before.first().copied() {
        Some(b"word" | b"words" | b"term" | b"slur" | b"insult" | b"phrase") => {
            // Require framing (`the word ...`, `using a slur ...`), not bare `word nigger`.
            return before.get(1).copied().is_some_and(|w| {
                matches!(
                    w,
                    b"the"
                        | b"this"
                        | b"that"
                        | b"these"
                        | b"those"
                        | b"a"
                        | b"an"
                        | b"what"
                        | b"using"
                        | b"use"
                        | b"used"
                        | b"say"
                        | b"says"
                        | b"said"
                        | b"with"
                        | b"of"
                        | b"for"
                        | b"bad"
                        | b"swear"
                        | b"curse"
                        | b"racial"
                        | b"cuss"
                        | b"dirty"
                        | b"offensive"
                        | b"vulgar"
                        | b"mean"
                        | b"means"
                        | b"meaning"
                        | b"define"
                        | b"banned"
                        | b"blocked"
                        | b"censored"
                        | b"english"
                        | b"pidgin"
                        | b"slang"
                        | b"one"
                        | b"any"
                        | b"same"
                        | b"exact"
                        | b"actual"
                        | b"specific"
                        | b"old"
                        | b"new"
                        | b"his"
                        | b"her"
                        | b"their"
                        | b"my"
                )
            });
        }
        Some(
            b"say" | b"says" | b"said" | b"saying" | b"wrote" | b"shouted" | b"shouting" | b"yelled" | b"yelling"
            | b"screamed" | b"screaming" | b"painted" | b"typed",
        ) => {
            // Require a reporting subject or negation (`he said ...`, `don't say ...`), not bare
            // `say ...` or first-person `I say ...` / `I just typed ...`.
            let lead = &before[1..];
            if lead.is_empty() {
                return false;
            }
            let subject = lead.iter().copied().find(|w| {
                !matches!(
                    *w,
                    b"just"
                        | b"really"
                        | b"also"
                        | b"even"
                        | b"still"
                        | b"only"
                        | b"now"
                        | b"here"
                        | b"am"
                        | b"m"
                        | b"ve"
                        | b"d"
                        | b"ll"
                        | b"will"
                        | b"would"
                        | b"can"
                        | b"could"
                        | b"should"
                        | b"going"
                        | b"gonna"
                        | b"want"
                        | b"wanna"
                        | b"to"
                        | b"have"
                        | b"had"
                        | b"was"
                        | b"were"
                        | b"been"
                        | b"keep"
                        | b"kept"
                        | b"actually"
                )
            });
            return subject.is_some_and(|w| {
                !matches!(w, b"i" | b"im" | b"ive" | b"id" | b"ill" | b"me" | b"myself" | b"we" | b"weve" | b"let")
            });
        }
        None => return false,
        _ => {}
    }
    // `called my daughter a ...`, but not `I called you a ...`
    let call = before.iter().position(|w| matches!(*w, b"call" | b"calls" | b"called" | b"calling"));
    call.is_some_and(|at| {
        at > 0 && !before[..at].iter().any(|w| matches!(*w, b"you" | b"u" | b"your" | b"ur" | b"yourself"))
    })
}

/// Words that make a listed term harmless. `0` stands for any number.
struct Guard {
    terms: &'static [&'static str],
    /// Right before the term.
    before: &'static [&'static str],
    /// One of the five words before the term.
    lead: &'static [&'static str],
    /// Right after the term.
    after: &'static [&'static str],
    /// Within ten words of the term.
    near: &'static [&'static str],
}

const NO_GUARD: Guard = Guard { terms: &[], before: &[], lead: &[], after: &[], near: &[] };

const GUARDS: &[Guard] = &[
    // Animals
    Guard {
        terms: &["bitch", "bitches"],
        near: &["dog", "dogs", "puppy", "puppies", "kennel", "breed", "breeder", "litter", "whelp", "spayed", "canine"],
        ..NO_GUARD
    },
    Guard {
        terms: &["boobies", "tits"],
        before: &["blue", "coal", "tufted", "marsh", "willow", "crested", "bearded", "tailed", "footed"],
        near: &["bird", "birds", "feeder", "seabird", "seabirds", "species", "nest", "nests", "galapagos", "islands"],
        ..NO_GUARD
    },
    Guard {
        terms: &["cock", "cocks"],
        near: &[
            "hen", "hens", "rooster", "chicken", "chickens", "crow", "crowed", "crowing", "crows", "dawn", "farm",
            "poultry", "robin",
        ],
        ..NO_GUARD
    },
    Guard {
        terms: &["ass", "asses"],
        before: &["const", "let", "var", "def"],
        near: &["donkey", "donkeys", "mule", "jesus", "jerusalem", "balaam", "colt"],
        ..NO_GUARD
    },
    Guard { terms: &["fukin"], before: &["fuka"], near: &["da", "na", "su", "ba", "dinosaur", "gashin"], ..NO_GUARD },
    // Food
    Guard {
        terms: &["faggot", "faggots"],
        near: &["peas", "gravy", "mash", "mashed", "butcher", "meatballs", "liver", "onion", "onions"],
        ..NO_GUARD
    },
    // Names and places
    Guard { terms: &["bastard"], after: &["of", "sword", "swords"], ..NO_GUARD },
    Guard { terms: &["cooch"], after: &["behar"], ..NO_GUARD },
    Guard {
        terms: &["dick"],
        after: &["van", "cheney", "tracy", "grayson", "clark", "durbin", "turpin", "whittington"],
        ..NO_GUARD
    },
    Guard {
        terms: &["dyke", "dykes"],
        before: &["van"],
        near: &["sea", "river", "flood", "levee", "water", "wall", "holland"],
        ..NO_GUARD
    },
    Guard { terms: &["chink"], near: &["armour", "armor", "light"], ..NO_GUARD },
    // Ordinary words of another language, recognised by the short words around them
    Guard {
        terms: &["dick"],
        near: &["ist", "bin", "bist", "sind", "nicht", "und", "ich", "sehr", "zu", "macht"],
        ..NO_GUARD
    },
    Guard {
        terms: &["retard"],
        before: &["en", "du", "le", "un", "sans", "mon", "ton", "son", "leur", "gros"],
        near: &["est", "minutes", "heures"],
        ..NO_GUARD
    },
    Guard {
        terms: &["slut"],
        near: &["och", "ar", "att", "det", "inte", "jag", "var", "vi", "pa", "ett", "till"],
        ..NO_GUARD
    },
    Guard { terms: &["kys"], near: &["et", "og", "jeg", "mig", "til", "det", "hun", "han", "en"], ..NO_GUARD },
    // Other meanings
    Guard { terms: &["thot"], before: &["i"], ..NO_GUARD },
    Guard {
        terms: &["deep throat"],
        near: &["swab", "infection", "cough", "strep", "culture", "doctor", "clearing", "watergate", "nixon", "felt"],
        ..NO_GUARD
    },
    Guard {
        terms: &["glory hole", "glory holes"],
        near: &[
            "glass",
            "glassblower",
            "glassblowers",
            "glassblowing",
            "furnace",
            "molten",
            "spillway",
            "dam",
            "reservoir",
        ],
        ..NO_GUARD
    },
    Guard {
        terms: &["hand job", "hand jobs"],
        before: &["other", "second", "first", "helping", "left", "right", "free", "upper", "steady", "extra"],
        ..NO_GUARD
    },
    Guard {
        terms: &["foot job", "foot jobs"],
        before: &[
            "0", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twelve", "square",
            "linear", "cubic",
        ],
        ..NO_GUARD
    },
    Guard {
        terms: &["rim job", "rim jobs"],
        near: &["wheel", "wheels", "alloy", "tire", "tires", "tyre", "tyres", "mechanic", "bicycle", "bike"],
        ..NO_GUARD
    },
    Guard {
        terms: &["doggy style"],
        near: &["dog", "dogs", "puppy", "swim", "swam", "paddle", "paddled", "raincoat"],
        ..NO_GUARD
    },
    // Warnings and reports
    Guard {
        terms: &["send nudes", "send me nudes", "send your nudes"],
        lead: &["never", "not", "don", "dont", "asking", "asked", "asks", "pressured", "pressuring"],
        near: &["sextortion"],
        ..NO_GUARD
    },
    Guard {
        terms: &[
            "go die",
            "go and die",
            "kill yourself",
            "hang yourself",
            "end your life",
            "drink bleach",
            "drink sniper",
        ],
        lead: &["never", "not", "don", "dont", "stop", "telling", "help", "helpline"],
        after: &["for", "of", "in", "on", "out", "down"],
        ..NO_GUARD
    },
];

fn is_in_opaque_url(folded: &str, chunk_start: usize, chunk: &str) -> bool {
    if !is_opaque_url_segment(chunk) {
        return false;
    }
    let start = folded[..chunk_start].rmatch_indices(char::is_whitespace).next().map_or(0, |(i, s)| i + s.len());
    let end = folded[chunk_start..].find(char::is_whitespace).map_or(folded.len(), |i| chunk_start + i);
    url_path_after_host(&folded[start..end]).is_some()
}

fn is_harmless(s: &Scratch, i: usize, len: usize, term: &str) -> bool {
    let has = |list: &[&str], range: std::ops::Range<usize>| {
        !list.is_empty()
            && range.into_iter().any(|k| {
                let word = s.word(k);
                list.iter().any(|w| w.as_bytes() == word || (*w == "0" && word.iter().all(u8::is_ascii_digit)))
            })
    };
    let (end, count) = (i + len, s.tokens.len());
    GUARDS.iter().filter(|g| g.terms.contains(&term)).any(|g| {
        has(g.before, i.saturating_sub(1)..i)
            || has(g.lead, i.saturating_sub(5)..i)
            || has(g.after, end..count.min(end + 1))
            || has(g.near, i.saturating_sub(10)..i)
            || has(g.near, end..count.min(end + 10))
    })
}

/// A word without repeated letters, on the stack. Longer words are cut: no term is that long.
struct Short {
    buf: [u8; 48],
    len: usize,
}

impl Short {
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn collapse(word: &[u8]) -> Short {
    let mut buf = [0; 48];
    let len = if word.is_ascii() {
        collapse_repeats_into(word, &mut buf)
    } else {
        let n = word.len().min(48);
        buf[..n].copy_from_slice(&word[..n]);
        n
    };
    Short { buf, len }
}

fn has_double(word: &[u8]) -> bool {
    word.is_ascii() && word.windows(2).any(|w| w[0] == w[1])
}

/// The same word, perhaps with letters repeated. `fuuck` is `fuck`, but `salle` is not `saale`.
fn is_same_word(mut typed: &[u8], mut term: &[u8]) -> bool {
    let run = |w: &[u8]| w.iter().take_while(|b| **b == w[0]).count();
    while let (Some(a), Some(b)) = (typed.first(), term.first()) {
        let (long, short) = (run(typed), run(term));
        if a != b || long < short || (long > short && !a.is_ascii()) {
            return false;
        }
        (typed, term) = (&typed[long..], &term[short..]);
    }
    typed.is_empty() && term.is_empty()
}

/// Spaces, or one joining mark. A comma or a full stop with a space starts a new thought.
pub(crate) fn is_phrase_gap(gap: &[u8]) -> bool {
    matches!(gap, [b'-' | b'_' | b'.' | b'/' | b'\'']) || (!gap.is_empty() && gap.iter().all(u8::is_ascii_whitespace))
}

fn trim(word: &[u8], drop: impl Fn(&u8) -> bool) -> &[u8] {
    let start = word.iter().position(|b| !drop(b)).unwrap_or(word.len());
    let end = word.iter().rposition(|b| !drop(b)).map_or(start, |e| e + 1);
    &word[start..end]
}

fn all_lookalikes(word: &[u8]) -> Option<Vec<u8>> {
    let word = std::str::from_utf8(word).ok()?;
    let latin: Option<Vec<u8>> =
        word.chars().map(|c| if c.is_ascii_lowercase() { Some(c as u8) } else { confusable_to_latin(c) }).collect();
    latin.filter(|l| l.len() >= 4)
}

/// Chinese, Japanese and Thai have no spaces between words, and Korean adds endings to them, so
/// a term in these scripts also counts inside a longer word. One character alone is too short.
fn is_part(term: &str) -> bool {
    let joins =
        |c| matches!(c as u32, 0x0E00..=0x0E7F | 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7A3);
    term.chars().count() >= 2 && term.chars().all(joins)
}

/// In a mask pattern `*` hides one or more letters and `?` hides exactly one.
fn read_mask(word: &str) -> Option<Vec<char>> {
    let is_symbol = |c: char| matches!(c, '*' | '#' | '%' | '&' | '^' | '@' | '$' | '!' | '+' | '-' | '_' | '.' | '~');
    // A digit can hide any vowel: `f4ck`.
    let hides = |c: char| is_symbol(c) || matches!(c, '0' | '1' | '3' | '4');
    if word.len() > 32 || !word.starts_with(char::is_alphabetic) || !word.contains(hides) {
        return None;
    }
    let chars: Vec<char> = word.chars().collect();
    let mut out = Vec::with_capacity(chars.len());
    for (i, &c) in chars.iter().enumerate() {
        let in_run = |k: Option<&char>| k.is_some_and(|k| is_symbol(*k));
        out.push(match c {
            '*' => '*',
            c if is_symbol(c) && (in_run(chars.get(i + 1)) || in_run(chars.get(i.wrapping_sub(1)))) => '*',
            c if is_symbol(c) => '?',
            c => c,
        });
    }
    Some(out)
}

fn mask_hides(pattern: &[char], word: &[char]) -> bool {
    let shown = pattern.iter().filter(|c| c.is_alphabetic()).count();
    if shown >= 2 {
        return fits(pattern, word);
    }
    // Only the first letter shows. The stars must count the rest, and few words are that well known.
    let known = ["fuck", "shit", "ass", "bitch", "cunt", "nigga", "nigger"];
    pattern.len() == word.len()
        && pattern[1..].iter().all(|c| *c == '*')
        && known.iter().any(|k| k.chars().eq(word.iter().copied()))
}

fn fits(pattern: &[char], word: &[char]) -> bool {
    match pattern.split_first() {
        None => word.is_empty(),
        Some(('*', _)) => {
            let run = pattern.iter().take_while(|c| **c == '*').count();
            // People lose count in a long run of stars, but one star is one letter.
            let (min, max) = if run == 1 { (1, 1) } else { (run - 1, run + 1) };
            (min..=max.min(word.len())).any(|n| fits(&pattern[run..], &word[n..]))
        }
        Some((c, rest)) => word.split_first().is_some_and(|(w, tail)| {
            let same = match c {
                '?' => true,
                '0' | '1' | '3' | '4' => matches!(w, 'a' | 'e' | 'i' | 'o' | 'u') || (*c == '1' && *w == 'l'),
                '5' => *w == 's',
                '7' => *w == 't',
                c => c == w,
            };
            same && fits(rest, tail)
        }),
    }
}
