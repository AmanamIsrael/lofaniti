//! # lofaniti
//!
//! Finds profanity and abuse in chat messages, in microseconds. It knows Nigerian Pidgin and
//! 20 other languages.
//!
//! ```
//! # #[cfg(feature = "embed-weights")]
//! # {
//! let moderator = lofaniti::Moderator::embedded().unwrap();
//! assert!(moderator.check("thunder fire your papa").is_profane);
//! assert!(!moderator.check("How far my guy, no wahala").is_profane);
//! # }
//! ```
//!
//! A message goes through these steps:
//! 1. The normalizer removes accents, styled letters, invisible characters and leetspeak.
//! 2. Tier 0 looks for listed words and phrases, and for the usual ways to hide them.
//! 3. Tier 1, a 2 MB linear model, scores the whole message.

#![forbid(unsafe_code)]

mod hash;
mod normalize;
mod phonetic;
mod policy;
mod scratch;
mod tier0;
mod tier1;

use std::borrow::Cow;
use std::cell::RefCell;
use std::path::Path;
use std::time::Instant;

pub use normalize::normalize;
pub use policy::{Action, Config, LanguageRoute, PolicyPreset, Severity, Tier, Verdict};
use scratch::Scratch;
use tier0::{Blocklist, Hit, Phrases, Tier0Engine};
use tier1::Tier1Engine;

#[cfg(feature = "embed-weights")]
mod embedded {
    pub const TERMS: &str = include_str!("../weights/terms.tsv");
    pub const TOXICITY: &[u8] = include_bytes!("../weights/tier1_1m.bin");
    pub const ROUTER: &[u8] = include_bytes!("../weights/router_8k.bin");
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// The moderation engine. Share one between threads.
pub struct Moderator {
    tier0: Tier0Engine,
    tier1: Tier1Engine,
    config: Config,
    allow: Phrases<()>,
    block: Blocklist,
}

impl Moderator {
    /// Use the weights inside the binary and the default settings.
    #[cfg(feature = "embed-weights")]
    pub fn embedded() -> Result<Self, String> {
        Self::embedded_with_config(Config::default())
    }

    #[cfg(feature = "embed-weights")]
    pub fn embedded_with_config(config: Config) -> Result<Self, String> {
        Self::new(embedded::TERMS, embedded::TOXICITY.into(), embedded::ROUTER.into(), config)
    }

    /// Read `terms.tsv`, `tier1_1m.bin` and `router_8k.bin` from a directory.
    pub fn from_dir(weights_dir: impl AsRef<Path>, config: Config) -> Result<Self, String> {
        let read = |name: &str| {
            let path = weights_dir.as_ref().join(name);
            std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))
        };
        let terms = String::from_utf8(read("terms.tsv")?).map_err(|e| format!("terms.tsv: {e}"))?;
        Self::new(&terms, read("tier1_1m.bin")?.into(), read("router_8k.bin")?.into(), config)
    }

    fn new(
        terms: &str,
        toxicity: Cow<'static, [u8]>,
        router: Cow<'static, [u8]>,
        config: Config,
    ) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&config.flag_threshold)
            || !(0.0..=1.0).contains(&config.block_threshold)
            || config.flag_threshold > config.block_threshold
        {
            return Err(format!(
                "invalid thresholds: flag_threshold ({}) and block_threshold ({}) must be in 0.0..=1.0 with flag <= block",
                config.flag_threshold, config.block_threshold
            ));
        }
        let mut tier0 = Tier0Engine::from_terms(terms)?;
        let (mut allow, mut block) = (Phrases::default(), Blocklist::default());
        for term in config.extra_allowlist.iter().chain(&config.extra_blocklist) {
            if !normalize(term).contains(char::is_alphanumeric) {
                return Err(format!("the list entry {term:?} has no letters or digits, so it can never match"));
            }
        }
        for term in &config.extra_allowlist {
            allow.insert(term, ());
            tier0.forget(term);
        }
        config.extra_blocklist.iter().for_each(|term| block.insert(term));
        Ok(Self { tier0, tier1: Tier1Engine::from_blobs(toxicity, router)?, config, allow, block })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn weights_byte_size(&self) -> usize {
        self.tier0.byte_size() + self.tier1.byte_size()
    }

    /// Judge one message.
    pub fn check(&self, text: &str) -> Verdict {
        SCRATCH.with_borrow_mut(|s| self.check_with(text, s))
    }

    fn check_with(&self, text: &str, s: &mut Scratch) -> Verdict {
        let started = Instant::now();
        let mut soft = None;
        let decided = match self.prepare(text, s) {
            Some(hit) if hit.blocks => Some(hit),
            hit => {
                soft = hit;
                None
            }
        };
        if let Some(hit) = decided {
            return Verdict {
                is_profane: true,
                action: Action::Block,
                severity: hit.severity,
                score: 0.99,
                tier1_margin: 0.0,
                tier: hit.tier,
                route: LanguageRoute::Global,
                matched: Some(hit.matched),
                latency_ns: started.elapsed().as_nanos() as u64,
            };
        }

        let (logit, route) = self.tier1.score(s);
        let score = tier1::probability(logit);
        let mut verdict = Verdict {
            is_profane: false,
            action: Action::Allow,
            severity: Severity::None,
            score,
            tier1_margin: logit,
            tier: Tier::Tier1Multilingual,
            route,
            matched: None,
            latency_ns: 0,
        };
        if score >= self.config.block_threshold {
            verdict.is_profane = true;
            verdict.action = Action::Block;
            verdict.severity = if score >= 0.85 { Severity::Severe } else { Severity::Moderate };
        } else if let Some(hit) = soft {
            verdict.action = Action::Flag;
            verdict.severity = hit.severity;
            verdict.score = score.max(self.config.flag_threshold);
            verdict.tier = hit.tier;
            verdict.matched = Some(hit.matched);
        } else if score >= self.config.flag_threshold {
            verdict.action = Action::Flag;
            verdict.severity = Severity::Mild;
        }
        verdict.latency_ns = started.elapsed().as_nanos() as u64;
        verdict
    }

    /// Everything before the model: normalize, apply the tenant's lists, run Tier 0.
    fn prepare(&self, text: &str, s: &mut Scratch) -> Option<Hit> {
        s.load(text, &self.tier0);
        if let Some(term) = self.block.find(s) {
            let (tier, severity, matched) = (Tier::CustomBlocklist, Severity::Severe, term.to_string());
            return Some(Hit { tier, severity, matched, blocks: true });
        }
        for i in 0..s.tokens.len() {
            if let Some(len) = self.allow.at(s, i).map(|(_, len)| len).max() {
                s.tokens[i..i + len].iter_mut().for_each(|t| t.exempt = true);
            }
        }
        self.config.enable_tier0.then(|| self.tier0.check(s, &self.allow, self.config.block_severity)).flatten()
    }

    /// Hashes of the features that Tier 1 reads, for training. A feature with weight 2 comes twice.
    #[doc(hidden)]
    pub fn features(&self, text: &str, out: &mut Vec<u64>) {
        SCRATCH.with_borrow_mut(|s| {
            s.load(text, &self.tier0);
            tier1::for_each_feature(s, |_, hash, times| (0..times).for_each(|_| out.push(hash)));
        });
    }

    pub fn check_batch(&self, texts: &[&str]) -> Vec<Verdict> {
        texts.iter().map(|t| self.check(t)).collect()
    }
}
