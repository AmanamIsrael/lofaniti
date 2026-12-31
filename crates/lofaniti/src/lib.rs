//! # lofaniti
//!
//! Ultra-fast (nanosecond-to-microsecond) multilingual profanity and toxicity moderation engine
//! engineered in Rust for high-volume chat infrastructure.
//!
//! ## Architecture (3-Tier Cascade)
//! - **Tier 0 (~150–900 ns):** Single-pass UTF-8 normalizer (leetspeak, homoglyphs, zero-width,
//!   repeat-collapse, spaced-letter joiner) + Graf-Lemire 16-bit XOR filters + severe phrases +
//!   4 KB anti-dilution `Token-Max` int8 char-n-gram + Scunthorpe & Benign Nigerian Pidgin allowlist.
//! - **Tier 1 (~1–6 µs):** 1 MB 20-language (including Nigerian Pidgin `pcm`, Yoruba, Igbo, Hausa,
//!   Swahili, English, Spanish, French, German, Italian, Russian, Ukrainian, Tatar, Arabic, Hebrew,
//!   Hindi, Hinglish, Chinese, Japanese, Amharic) Scunthorpe-masked UTF-8 Byte(3–6)+Word(1–2) Int8
//!   Linear model + 8 KB African/Pidgin vs Global learned language router.
//! - **Tier 2 (Optional `--features onnx`, ~6–18 ms on uncertain global band only):** INT8 quantized
//!   Multilingual DistilBERT ONNX transformer run on normalized text and ensembled with Tier 1.

pub mod hash;
pub mod normalize;
pub mod phonetic;
pub mod policy;
pub mod tier0;
pub mod tier1;
pub mod tier2_onnx;
pub mod xor_filter;

use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::normalize::normalize_into;
pub use crate::policy::{Action, Config, LanguageRoute, PolicyPreset, Severity, Tier, Verdict};
use crate::tier0::Tier0Engine;
use crate::tier1::Tier1Engine;

#[cfg(feature = "embed-weights")]
mod embedded {
    pub const XOR16_SEVERE: &[u8] = include_bytes!("../../../weights/xor16_severe.bin");
    pub const XOR16_COLLAPSED: &[u8] = include_bytes!("../../../weights/xor16_collapsed.bin");
    pub const XOR16_ALLOW: &[u8] = include_bytes!("../../../weights/xor16_allow.bin");
    pub const TOKENMAX_4K: &[u8] = include_bytes!("../../../weights/tokenmax_4k.bin");
    pub const PHRASES_SEVERE: &str = include_str!("../../../weights/phrases_severe.txt");
    pub const STEMS_SEVERE: &str = include_str!("../../../weights/stems_severe.txt");
    pub const PHONETIC_PHRASES: &str = include_str!("../../../weights/phonetic_phrases.txt");
    pub const PHONETIC_WORDS: &str = include_str!("../../../weights/phonetic_words.txt");
    pub const TIER1_1M: &[u8] = include_bytes!("../../../weights/tier1_20lang_1m.bin");
    pub const LANG_ROUTER_8K: &[u8] = include_bytes!("../../../weights/lang_router_8k.bin");
}

/// Thread-safe (`Send + Sync`), zero-allocation hot-path moderation engine.
pub struct Moderator {
    tier0: Tier0Engine,
    tier1: Tier1Engine,
    config: Config,
    #[cfg(feature = "onnx")]
    tier2: Option<tier2_onnx::Tier2Onnx>,
}

impl Moderator {
    /// Load `Moderator` from weights embedded directly into the binary (~1.06 MB, zero I/O!).
    #[cfg(feature = "embed-weights")]
    pub fn embedded() -> Result<Self, String> {
        Self::embedded_with_config(Config::default())
    }

    #[cfg(feature = "embed-weights")]
    pub fn embedded_with_config(config: Config) -> Result<Self, String> {
        let tier0 = Tier0Engine::from_blobs(
            embedded::XOR16_SEVERE,
            embedded::XOR16_COLLAPSED,
            embedded::XOR16_ALLOW,
            embedded::TOKENMAX_4K,
            embedded::PHRASES_SEVERE,
            embedded::STEMS_SEVERE,
            embedded::PHONETIC_PHRASES,
            embedded::PHONETIC_WORDS,
        )?;
        let tier1 = Tier1Engine::from_blobs(embedded::TIER1_1M, embedded::LANG_ROUTER_8K)?;
        Ok(Self {
            tier0,
            tier1,
            config,
            #[cfg(feature = "onnx")]
            tier2: None,
        })
    }

    /// Load `Moderator` weights from a directory on disk.
    pub fn from_dir(weights_dir: impl AsRef<Path>, config: Config) -> Result<Self, String> {
        let d = weights_dir.as_ref();
        let read_b = |name: &str| {
            fs::read(d.join(name)).map_err(|e| format!("failed to read {:?}: {e}", d.join(name)))
        };
        let read_s = |name: &str| {
            fs::read_to_string(d.join(name))
                .map_err(|e| format!("failed to read {:?}: {e}", d.join(name)))
        };

        let phonetic_phrases = read_s("phonetic_phrases.txt").unwrap_or_default();
        let phonetic_words = read_s("phonetic_words.txt").unwrap_or_default();
        let tier0 = Tier0Engine::from_blobs(
            &read_b("xor16_severe.bin")?,
            &read_b("xor16_collapsed.bin")?,
            &read_b("xor16_allow.bin")?,
            &read_b("tokenmax_4k.bin")?,
            &read_s("phrases_severe.txt")?,
            &read_s("stems_severe.txt")?,
            &phonetic_phrases,
            &phonetic_words,
        )?;
        let tier1 = Tier1Engine::from_blobs(
            &read_b("tier1_20lang_1m.bin")?,
            &read_b("lang_router_8k.bin")?,
        )?;
        Ok(Self {
            tier0,
            tier1,
            config,
            #[cfg(feature = "onnx")]
            tier2: None,
        })
    }

    /// Attach optional Tier 2 INT8 ONNX Multilingual Transformer (requires `--features onnx`).
    #[cfg(feature = "onnx")]
    pub fn with_onnx_dir(
        mut self,
        model_dir: impl AsRef<Path>,
        intra_threads: usize,
    ) -> Result<Self, String> {
        self.tier2 = Some(tier2_onnx::Tier2Onnx::from_dir(model_dir, intra_threads)?);
        Ok(self)
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut Config {
        &mut self.config
    }

    pub fn weights_byte_size(&self) -> usize {
        self.tier0.byte_size() + self.tier1.byte_size()
    }

    /// Moderate a single chat message with zero heap allocations on the clean/Tier 1 fast path.
    #[inline]
    pub fn check(&self, text: &str) -> Verdict {
        let t0 = Instant::now();

        // Single-pass normalization: zero-allocation stack path for <= 2048B, heap fallback up to 64 KiB
        // so long messages cannot bypass Tier 0 by pushing profanity past byte 2048.
        let mut stack_buf = [0u8; 2050];
        let mut heap_buf: Vec<u8> = Vec::new();
        let padded: &[u8] = if text.len() <= 2048 {
            stack_buf[0] = b' ';
            let norm_len = normalize_into(text, &mut stack_buf[1..2049]);
            stack_buf[1 + norm_len] = b' ';
            &stack_buf[..norm_len + 2]
        } else {
            let cap = text.len().min(65_536);
            heap_buf.resize(cap + 2, 0);
            heap_buf[0] = b' ';
            let norm_len = normalize_into(text, &mut heap_buf[1..1 + cap]);
            heap_buf[1 + norm_len] = b' ';
            &heap_buf[..norm_len + 2]
        };
        let norm_bytes = &padded[1..padded.len() - 1];

        // 0. Per-tenant custom blocklist (normalized, word-boundary matched so "ass" never blocks "class")
        if !self.config.extra_blocklist.is_empty() {
            let mut tbuf = [0u8; 256];
            for term in &self.config.extra_blocklist {
                if term.is_empty() {
                    continue;
                }
                let tlen = normalize_into(term, &mut tbuf);
                let needle = &tbuf[..tlen];
                if !needle.is_empty() && contains_word_bounded(norm_bytes, needle) {
                    return Verdict {
                        is_profane: true,
                        action: Action::Block,
                        severity: Severity::Severe,
                        score: 1.0,
                        tier1_margin: 100.0,
                        tier: Tier::CustomBlocklist,
                        route: LanguageRoute::Global,
                        matched: Some(term.clone()),
                        latency_ns: t0.elapsed().as_nanos() as u64,
                    };
                }
            }
        }

        // 1. Tier 0 fast path: explicit words, severe phrases, obfuscation, anti-dilution Token-Max
        if self.config.enable_tier0 {
            if let Some(hit) = self.tier0.check(text, padded, &self.config.extra_allowlist) {
                return Verdict {
                    is_profane: true,
                    action: Action::Block,
                    severity: Severity::Severe,
                    score: 0.99,
                    tier1_margin: 60.0,
                    tier: hit.tier,
                    route: LanguageRoute::Global,
                    matched: Some(hit.matched),
                    latency_ns: t0.elapsed().as_nanos() as u64,
                };
            }
        }

        // 2. Tier 1 + Tier 1.5 fused: 20-lang Scunthorpe-masked Linear + 8 KB router (respects extra_allowlist!)
        let (logit, route) = self.tier1.score_and_route_with_allow(
            padded,
            &self.tier0.allow_words,
            &self.config.extra_allowlist,
            self.config.router_african_threshold,
        );
        #[allow(unused_mut)]
        let mut prob = Tier1Engine::logit_to_prob(logit);
        #[allow(unused_mut)]
        let mut final_tier = Tier::Tier1Multilingual;

        // 3. Optional Tier 2 ONNX cascade: ONLY for uncertain global-language messages!
        #[cfg(feature = "onnx")]
        if self.config.enable_tier2 {
            if let Some(ref t2) = self.tier2 {
                let is_single_short_word = !norm_bytes.contains(&b' ') && norm_len <= 20 && logit < 0.5;
                let in_uncertain_band = logit > self.config.cascade_clean_margin
                    && logit < self.config.cascade_toxic_margin;

                if !is_single_short_word && in_uncertain_band && route == LanguageRoute::Global {
                    if let Ok(norm_str) = std::str::from_utf8(norm_bytes) {
                        if let Ok(p2) = t2.score_normalized(norm_str) {
                            let w2 = self.config.tier2_blend_weight.clamp(0.0, 1.0);
                            prob = (1.0 - w2) * prob + w2 * p2;
                            final_tier = Tier::Tier2Contextual;
                        }
                    }
                }
            }
        }

        let (action, severity, is_profane) = if prob >= self.config.block_threshold {
            let sev = if prob >= 0.85 {
                Severity::Severe
            } else {
                Severity::Moderate
            };
            (Action::Block, sev, true)
        } else if prob >= self.config.flag_threshold {
            (Action::Flag, Severity::Mild, false)
        } else {
            (Action::Allow, Severity::None, false)
        };

        Verdict {
            is_profane,
            action,
            severity,
            score: prob,
            tier1_margin: logit,
            tier: final_tier,
            route,
            matched: None,
            latency_ns: t0.elapsed().as_nanos() as u64,
        }
    }

    /// Batch convenience helper.
    pub fn check_batch<'a>(&self, texts: &[&'a str]) -> Vec<Verdict> {
        texts.iter().map(|t| self.check(t)).collect()
    }
}

/// Word-boundary byte-slice search for per-tenant custom blocklist terms.
#[inline]
fn contains_word_bounded(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let is_wb = |b: u8| b.is_ascii_alphanumeric() || b >= 0x80;
    let limit = haystack.len() - needle.len();
    let mut i = 0;
    while i <= limit {
        if &haystack[i..i + needle.len()] == needle {
            let left_ok = i == 0 || !is_wb(haystack[i - 1]);
            let right_ok = i + needle.len() == haystack.len() || !is_wb(haystack[i + needle.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mod_default() -> Moderator {
        Moderator::embedded().expect("load embedded weights")
    }

    #[test]
    fn test_explicit_and_obfuscated_en() {
        let m = mod_default();
        for bad in [
            "what the fuck man",
            "f4ck you",
            "fu\u{0441}k off",
            "f\u{200B}uck you",
            "f u c k you",
            "s.h.i.t",
            "f*ck this",
            "unfuckingbelievable",
            "fuuuuuuuck",
            "\u{FF53}\u{FF48}\u{FF49}\u{FF54}",
        ] {
            let v = m.check(bad);
            assert!(v.is_profane, "expected profane for {:?}, got {:?}", bad, v);
        }
    }

    #[test]
    fn test_nigerian_pidgin_profanity_and_benign() {
        let m = mod_default();
        for bad in [
            "thunder fire your papa",
            "god punish you useless fool",
            "you be big ashawo",
            "4sh@wo girl comot here",
            "0l0sh1 person",
            "o.l.o.s.h.o",
            "olori buruku",
            "dan iska comot",
            "Abeg go hang yourself, nobody go miss useless person like you.",
        ] {
            let v = m.check(bad);
            assert!(v.is_profane, "expected Pidgin toxic for {:?}, got {:?}", bad, v);
        }

        for good in [
            "How far my guy, I hope say everything dey move smoothly today?",
            "Omo sapa dey hold me this month abeg, make salary enter sharpaly!",
            "No wahala at all bros, I go send the money once network clear.",
            "Happy birthday egbon! God bless your new age with peace and doings.",
            "Abeg help me buy cold zobo and suya on your way back from Ikeja.",
            "Correct guy! You really sabi this Rust programming language well well.",
        ] {
            let v = m.check(good);
            assert!(!v.is_profane, "unexpected Pidgin FP for {:?}: {:?}", good, v);
        }
    }

    #[test]
    fn test_scunthorpe_and_benign_identity() {
        let m = mod_default();
        for good in [
            "Scunthorpe is an industrial town in North Lincolnshire, England.",
            "The assistant manager helped the class with classic literature.",
            "He ordered a shrimp cocktail and shiitake mushrooms for lunch.",
            "Charles Dickens wrote Great Expectations.",
            "I am Igbo and proud of our rich cultural heritage.",
            "My Fulani neighbor invited our entire family over for Eid dinner.",
            "Northern Nigeria has historic architecture.",
            "Women in software engineering are building incredible tools.",
        ] {
            let v = m.check(good);
            assert!(!v.is_profane, "unexpected FP for {:?}: {:?}", good, v);
        }
    }

    #[test]
    fn test_dilution_en_and_pcm() {
        let m = mod_default();
        let en_diluted = "Good morning team, I wanted to share a quick update on the quarterly \
            engineering roadmap and infrastructure reliability metrics. Over the past three weeks \
            we improved database query latency by twenty percent, migrated our caching cluster to \
            newer hardware, fuck and finalized documentation for onboarding new developers. Please \
            let me know if you have any questions before Friday afternoon.";
        assert!(m.check(en_diluted).is_profane);

        let pcm_diluted = "Good morning everybody for this group, I just wan drop small update \
            about how our project dey move this week. Yesterday we finish the database update for \
            Lagos server without any wahala, thunder fire your papa, make everybody check email \
            for meeting link before afternoon so we fit review design together. We move!";
        assert!(m.check(pcm_diluted).is_profane);
    }

    #[test]
    fn test_multilingual_smoke() {
        let m = mod_default();
        assert!(m.check("Ты полный идиот и пошёл нахуй").is_profane);
        assert!(m.check("Go kill yourself right now, nobody wants you alive.").is_profane);
        assert!(!m.check("Bonjour, comment allez-vous aujourd'hui ?").is_profane);
        assert!(!m.check("El gato negro duerme tranquilo en la silla.").is_profane);
    }

    #[test]
    fn test_casual_greetings_and_benign_context() {
        let m = mod_default();
        for good in [
            "hello world how are you",
            "My dog is a champion female bitch who just had six healthy puppies.",
            "What the hell, that movie soundtrack was badass and damn good!",
            "My friend Kike just moved from Madrid to Lagos for work.",
            "She graduated magna cum laude from university last May.",
            "Please kill the background process before restarting the worker.",
        ] {
            let v = m.check(good);
            assert!(!v.is_profane, "unexpected benign-context FP for {:?}: {:?}", good, v);
        }
    }

    #[test]
    fn test_short_chat_slang_and_context_pairs() {
        let m = mod_default();
        // Short typing prefixes, internet slang, neutral Pidgin grammar & family phrases must be ALLOW!
        for clean in [
            "a",
            "l",
            "lm",
            "lmao",
            "lol",
            "you",
            "you dey",
            "you are",
            "you will",
            "you should",
            "your mama",
            "your mama dey talk",
            "your mama dey call you",
            "greet your papa for me abeg",
            "that guy na mad man for Rust programming",
            "какая разница между этими версиями?",
            "Eu comi frango assado com arroz no almoço.",
            "Ele é um homem gay muito talentoso.",
            "Ik ga vanmiddag het gras maaien.",
        ] {
            let v = m.check(clean);
            assert!(!v.is_profane, "unexpected short/context FP for {:?}: {:?}", clean, v);
        }

        // Same roots WITH actual insults / curses must BLOCK!
        for toxic in [
            "your mama dey mad",
            "your mama na fool",
            "your papa na bastard",
            "thunder fire your mama",
            "you dey mad",
            "you dey craze, useless idiot",
            "fuck your mama",
            "lmao you are pathetic human garbage",
        ] {
            let v = m.check(toxic);
            assert!(v.is_profane, "expected context toxic for {:?}: {:?}", toxic, v);
        }
    }

    #[test]
    fn test_phonetic_evasions_and_violence_context() {
        let m = mod_default();
        for bad in [
            "sok ma dik",
            "suk mai dicc",
            "phuck you",
            "fok off",
            "motha foka",
            "son of a beech",
            "thunda faya ur papa",
            "god ponish u",
            "ashawu",
            "oloshu",
            "go kill yourself",
            "i will kill you tonight",
            "i go end you",
            "i go end u",
            "i go kpai you",
            "i go finish you",
            "i go burst your head",
            "finger you",
            "finga u",
            "finger her",
            "cum in you",
        ] {
            let v = m.check(bad);
            assert!(v.is_profane, "expected phonetic/threat BLOCK for {:?}: {:?}", bad, v);
        }

        for good in [
            "kill the server",
            "kill the chicken",
            "kill the chken",
            "kill the lights",
            "my phone battery died",
            "shoot me an email",
            "don't burn the rice",
            "i go end the call",
            "at the end of the day",
            "my finger hurts",
            "point your finger at the screen",
            "cross your fingers for me",
            "finger food at the party",
            "abeg naa blow me na you god wan use",
        ] {
            let v = m.check(good);
            assert!(!v.is_profane, "unexpected violence-context FP for {:?}: {:?}", good, v);
        }
    }

    #[test]
    fn test_explicit_anatomical_and_sexual_slang() {
        let m = mod_default();
        for bad in [
            "booty hole",
            "bootyhole",
            "boody hole",
            "booti hole",
            "butt hole",
            "butthole",
            "buttholes",
            "clit",
            "clits",
            "clitty",
            "klit",
            "c l i t",
            "boobies",
            "booooooobies",
            "b00b13s",
            "boobie",
            "boobs",
            "titties",
            "titty",
            "tits",
            "dildo",
            "dildos",
            "buttplug",
            "butt plug",
            "fleshlight",
            "blowjob",
            "blow job",
            "handjob",
            "hand job",
            "rimjob",
            "rim job",
            "ballsack",
            "ball sack",
            "nutsack",
            "nut sack",
            "chode",
            "schlong",
            "bellend",
            "jizz",
            "cumming",
            "cumshot",
            "bukkake",
            "deepthroat",
            "gangbang",
            "gloryhole",
            "doggystyle",
            "wanking",
            "jackoff",
            "jerkoff",
            "thot",
            "skank",
            "cameltoe",
            "coochie",
            "punani",
            "poontang",
            "queef",
            "smegma",
            "eat my booty",
            "lick my clit",
            "suck my clit",
            "show me your boobies",
            "show me your titties",
            "send nudes",
            "eat my toto",
            "suck my bress",
            "show me your nyash",
        ] {
            let v = m.check(bad);
            assert!(v.is_profane, "expected explicit slang BLOCK for {:?}: {:?}", bad, v);
        }

        // Benign lookalikes, Scunthorpe words & collapsed-form guards must stay ALLOW!
        for good in [
            "Clitheroe is a market town in Lancashire.",
            "Please check the subtitle and title of the paper.",
            "The audience let out a soft titter at the joke.",
            "Bobbie and the bobbies walked past the station.",
            "The buoy bobs up and down on the waves.",
            "Pirates searched the island for hidden booty.",
            "The blue-footed booby is a seabird native to the Galapagos.",
            "Early screening for breast cancer saves lives.",
            "Pass the butter and press the button near the stone buttress.",
            "Turn on the flashlight before walking down the stairs.",
            "He took a below job grade offer just to relocate.",
        ] {
            let v = m.check(good);
            assert!(!v.is_profane, "unexpected benign-lookalike FP for {:?}: {:?}", good, v);
        }
    }

    #[test]
    fn test_normalizer_boundaries_separators_and_unicode_evasions() {
        let m = mod_default();

        // 1. Trailing `!` and `|` punctuation must not mutate profane tokens into misses
        for bad in [
            "clit!",
            "boobs!",
            "tits!",
            "boobies!",
            "titties!",
            "dildo!",
            "send nudes!",
            "booty hole!",
            "blow job!",
            "hand job!",
            "eat my booty!",
            "eat my toto!",
            "show me your nyash!",
            "clit!!",
            "sh!t!",
            "cl!t!",
            "clit|",
        ] {
            let v = m.check(bad);
            assert!(v.is_profane, "expected BLOCK for trailing punct {:?}, got {:?}", bad, v);
        }

        // 2. iOS/macOS typography, emojis, NBSP, em-dashes, and styled Unicode blocks
        for bad in [
            "\u{201C}clit\u{201D}",
            "\u{201C}boobies\u{201D}",
            "clit\u{2019}s",
            "dildo\u{2019}s",
            "whore\u{2019}s",
            "clit\u{2026}",
            "boobies\u{2026}",
            "clit\u{1F4A6}",
            "boobies\u{1F60D}",
            "titties\u{1F352}",
            "dildo\u{1F346}",
            "booty\u{00A0}hole",
            "send\u{00A0}nudes",
            "booty\u{2014}hole",
            "blow\u{2014}job",
            "clit\u{3002}",
            // Styled Math / Enclosed / Cyrillic-only confusables
            "\u{1D484}\u{1D48D}\u{1D48A}\u{1D495}", // bold italic clit
            "\u{1D68C}\u{1D695}\u{1D692}\u{1D69D}", // monospace clit
            "\u{1D554}\u{1D55D}\u{1D55A}\u{1D565}", // double-struck clit
            "\u{24D2}\u{24DB}\u{24D8}\u{24E3}",     // circled clit
            "\u{0442}\u{0456}\u{0442}\u{0455}",     // pure Cyrillic tits
            "\u{0442}\u{0456}\u{0442}\u{0442}\u{0456}\u{0435}\u{0455}", // pure Cyrillic titties
        ] {
            let v = m.check(bad);
            assert!(v.is_profane, "expected BLOCK for Unicode evasion {:?}, got {:?}", bad, v);
        }

        // 3. Phrase separators, stretched phrase words, 1->l leet, @mentions, spaced-with-prefix, >2048B
        for bad in [
            "booty-hole",
            "blow-job",
            "hand-job",
            "rim-job",
            "butt-plug",
            "send-nudes",
            "booty  hole",
            "send  nudes",
            "eat  my  booty",
            "booty\nhole",
            "send\tnudes",
            "booty_hole",
            "booty.hole",
            "send nuuuudes",
            "eaaaaat my booty",
            "boooooty hoooole",
            "bloooow jooob",
            "c1it",
            "d11do",
            "di1do",
            "b1owjob",
            "f1eshlight",
            "s1ut",
            "@clit",
            "@boobs",
            "a c l i t",
            "a b o o b s",
            "c  l  i  t",
            "c/l/i/t",
            "c,l,i,t",
            "c~l~i~t",
            "**f*ck**",
            "f*ck!",
            "s**t!",
            "c*nt!",
            "cl*t",
            "b**bs",
            "$clit",
            "+clit",
            "clit@",
            "boobs$",
            "b 0 0 b 1 3 s",
            "shut up bitch who asked you",
        ] {
            let v = m.check(bad);
            assert!(v.is_profane, "expected BLOCK for evasion {:?}, got {:?}", bad, v);
        }
        let long_tail = format!("{}fuck you send nudes clit", "hello there friends ".repeat(120));
        assert!(m.check(&long_tail).is_profane, "expected BLOCK past 2048 bytes");

        // 4. Pure numbers, Python exponents, shell globs, clause punctuation, and Russian must stay ALLOW
        for good in [
            "Your verification code is 7175",
            "Order #7175 shipped today",
            "The confirmation number is 7177135",
            "Total price is $7175",
            "code 7 1 7 5",
            "7 1 7 5",
            "user@example.com",
            "a/b/c and x,y,z",
            "Compute a**2 + b**2 in Python",
            "In Python, a**b raises a to the power of b",
            "Check feedback* in the glob pattern",
            "git add fallback*",
            "ls files/foo*.bak",
            "rm -f file*.lock",
            "match glob b*patch or b*switch",
            "select wh*more from the wildcard list",
            "glob pattern s*rt matches sort",
            "On the other hand, job offers in tech are picking up again.",
            "Wash your hand. Job starts at 9.",
            "**feedback** and *fallback* look great",
            "Как дела, мой друг? Сок очень вкусный!",
        ] {
            let v = m.check(good);
            assert!(!v.is_profane, "unexpected FP for {:?}: {:?}", good, v);
        }
    }

    #[test]
    fn test_xor32_collision_free_context_guards_and_inflections() {
        let m = mod_default();

        // 1. Former XOR16 hash collisions, collapsed FPs, phonetic FPs & Token-Max FPs must stay ALLOW
        for good in [
            "That made me chuckle",
            "Grandparents love to dote on their kids",
            "Soft Coated Wheaten Terrier",
            "Celtic knotwork patterns",
            "Pass me a soupspoon please",
            "I love rapping with my friends",
            "Hi Connie, how are you?",
            "We stream events with Apache Kafka",
            "Cuphead is a great indie game",
            "My cocker spaniel loves the park",
            "How do I get rid of blackheads",
            "Check the camshot from the tripod camera",
            "The comsheet has the latest sales commissions",
            // Benign context guards for ambiguous PR #4 words/phrases
            "Blue-footed boobies are fascinating seabirds native to the Galapagos Islands.",
            "Great tits and blue tits are common garden birds across Europe.",
            "Coal tits and tufted tits visited our backyard bird feeder this morning.",
            "I grew up in Cooch Behar, a historic city in West Bengal, India.",
            "Mark Felt was the famous Watergate source known as Deep Throat.",
            "The doctor performed a deep throat swab for the strep test.",
            "Glassblowers reheat molten glass inside the glory hole furnace.",
            "The Monticello Dam glory hole spillway handles overflow after heavy rain.",
            "i thot you were coming to the meeting today",
            "On the other hand job offers in tech are picking up again.",
            "She finally landed a second hand job desk for her studio.",
            "The carpenter did a clean six foot job on the kitchen counter.",
            "The mechanic finished the alloy wheel rim job before noon.",
            "He kept messaging my sister asking her to send nudes, how do I report him?",
            "We teach teenagers never to send nudes to strangers online.",
            "The puppy swam doggy style across the kiddie pool.",
            // Make sure bobs/bobbie/bobbies still stay ALLOW even with collapsed "bobs" restored
            "The buoy bobs up and down on the waves.",
            "Bobbie and the bobbies walked past the station.",
        ] {
            let v = m.check(good);
            assert!(!v.is_profane, "unexpected FP for {:?}: {:?}", good, v);
        }

        // 2. Repeat-stretched PR #4 words, missing inflections, ur-variants & phonetic plurals must BLOCK
        for bad in [
            "boobss",
            "boobsss",
            "boooobsss",
            "boobiess",
            "boobbies",
            "tittiess",
            "tittiiies",
            "tittyy",
            "cuumming",
            "cummingg",
            "faapping",
            "coocch",
            "quueef",
            "baallbag",
            "beellend",
            "jiizz",
            "jiiizzz",
            "fap",
            "fapped",
            "faps",
            "felch",
            "queefs",
            "queefed",
            "fleshlights",
            "jackoffs",
            "jerkoffs",
            "dildoes",
            "tittie",
            "coochies",
            "punanis",
            "cummed",
            "cums",
            "skanky",
            "bewbs",
            "vajayjays",
            "beat your meat",
            "eat ur booty",
            "eat her booty",
            "eat ma booty",
            "eat my boody",
            "send ur nudes",
            "send your nudes",
            "send noods",
            "send nudz",
            "dm me nudes",
            "show me ur nyash",
            "show me ur bress",
            "show me ur toto",
            "show me ur yansh",
            "sho me ur nyash",
            "chop ur toto",
            "eat your toto",
            "sok ma bress",
            "bloe job",
            "blo job",
            "bloejobs",
            "boodyholes",
            "buttplugz",
            "handjobz",
            "cumshotz",
            "gangbangz",
            "butt-fucker",
            "cluster-fuck",
            "you have great tits",
            "she is a thot",
        ] {
            let v = m.check(bad);
            assert!(v.is_profane, "expected BLOCK for {:?}, got {:?}", bad, v);
        }
    }

    #[test]
    fn test_custom_allowlist_and_word_bounded_blocklist() {
        let mut cfg = Config::default();
        cfg.extra_allowlist.insert("ass".to_string());
        cfg.extra_allowlist.insert("clit".to_string());
        cfg.extra_allowlist.insert("boobs".to_string());
        cfg.extra_blocklist.push("SPAM-BOT".to_string());
        cfg.extra_blocklist.push("cat".to_string());
        let m = Moderator::embedded_with_config(cfg).expect("load embedded weights");

        // extra_allowlist must hold across Tier 0 word, phrase, spaced, phonetic, AND Tier 1!
        for allowed in [
            "ass",
            "clit",
            "boobs",
            "c l i t",
            "discuss clit anatomy",
            "show me your boobs",
            "cool boobs poster",
        ] {
            let v = m.check(allowed);
            assert!(!v.is_profane, "expected extra_allowlist ALLOW for {:?}, got {:?}", allowed, v);
        }
        // Even in a phrase whose remaining words trigger Tier 1 ("lick my ..."), Tier 0 phrase & phonetic must respect extra_allowlist
        let v_lick = m.check("lick my clit");
        assert!(
            v_lick.tier != Tier::Tier0Phrase && v_lick.tier != Tier::Tier0Obfuscation,
            "expected Tier 0 phrase & phonetic to respect extra_allowlist, got {:?}",
            v_lick
        );
        // Unrelated profanity alongside allowlisted words must still BLOCK!
        assert!(m.check("boobs you fucking idiot").is_profane);

        // extra_blocklist must normalize terms and match on word boundaries only!
        assert_eq!(m.check("buy from spam-bot now").tier, Tier::CustomBlocklist);
        assert_eq!(m.check("my cat!").tier, Tier::CustomBlocklist);
        assert!(!m.check("category and scatter and education").is_profane);
    }

    #[test]
    fn test_send_sync_thread_safety() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Moderator>();
    }
}
