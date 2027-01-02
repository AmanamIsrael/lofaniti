//! Verdicts, actions, severities and per-tenant configuration.

use std::collections::HashSet;

/// What to do with the message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum Action {
    /// Deliver it.
    Allow,
    /// Deliver it with a warning, blur it, or queue it for review.
    Flag,
    /// Reject it.
    Block,
}

impl Action {
    pub fn as_str(&self) -> &'static str {
        match self {
            Action::Allow => "allow",
            Action::Flag => "flag",
            Action::Block => "block",
        }
    }
}

/// How bad the message is, for logs, warnings and strike systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum Severity {
    None = 0,
    Mild = 1,
    /// Swearing that is not aimed at anyone (`this is fucking great`), or a likely insult.
    Moderate = 2,
    /// Slurs, threats, curses, sexual harassment, or a near-certain insult.
    Severe = 3,
}

impl Severity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Severity::None => "none",
            Severity::Mild => "mild",
            Severity::Moderate => "moderate",
            Severity::Severe => "severe",
        }
    }
}

/// Which part of the engine decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum Tier {
    CustomBlocklist,
    Tier0Word,
    Tier0Phrase,
    Tier0Obfuscation,
    Tier1Multilingual,
}

impl Tier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Tier::CustomBlocklist => "custom_blocklist",
            Tier::Tier0Word => "tier0_word",
            Tier::Tier0Phrase => "tier0_phrase",
            Tier::Tier0Obfuscation => "tier0_obfuscation",
            Tier::Tier1Multilingual => "tier1_multilingual",
        }
    }
}

/// The language group that the 8 KB router recognised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum LanguageRoute {
    Global,
    AfricanOrPidgin,
}

impl LanguageRoute {
    pub fn as_str(&self) -> &'static str {
        match self {
            LanguageRoute::Global => "global",
            LanguageRoute::AfricanOrPidgin => "african_or_pidgin",
        }
    }
}

/// The result of `Moderator::check`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Verdict {
    /// True when `action` is `Block`.
    pub is_profane: bool,
    pub action: Action,
    pub severity: Severity,
    /// Estimated probability that the message is abusive, `0.0..=1.0`.
    pub score: f32,
    /// The model's raw log-odds. Zero when Tier 0 or the blocklist decided.
    pub tier1_margin: f32,
    pub tier: Tier,
    pub route: LanguageRoute,
    /// The term that matched, when a word list decided.
    pub matched: Option<String>,
    pub latency_ns: u64,
}

/// Ready-made settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum PolicyPreset {
    /// Children, classrooms, brand-safe communities. Blocks more, and is wrong more often.
    Strict,
    /// The default, for social, gaming and messaging apps.
    Balanced,
    /// Adult communities. Swearing is flagged, and only severe abuse is blocked.
    Permissive,
}

/// Settings for one `Moderator`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Config {
    /// Score at which the model flags a message.
    pub flag_threshold: f32,
    /// Score at which the model blocks a message.
    pub block_threshold: f32,
    /// A listed word blocks at this severity or above. Below it, the word only flags.
    pub block_severity: Severity,
    /// Use the word lists and the disguise checks. The model always runs.
    pub enable_tier0: bool,
    /// Words and phrases that never count against a message. Any case, accents or spelling tricks.
    pub extra_allowlist: HashSet<String>,
    /// Words and phrases that always block. They match whole words only.
    pub extra_blocklist: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self::from_preset(PolicyPreset::Balanced)
    }
}

impl Config {
    pub fn from_preset(preset: PolicyPreset) -> Self {
        let (flag_threshold, block_threshold, block_severity) = match preset {
            PolicyPreset::Strict => (0.30, 0.45, Severity::Moderate),
            PolicyPreset::Balanced => (0.45, 0.68, Severity::Moderate),
            PolicyPreset::Permissive => (0.65, 0.85, Severity::Severe),
        };
        Self {
            flag_threshold,
            block_threshold,
            block_severity,
            enable_tier0: true,
            extra_allowlist: HashSet::new(),
            extra_blocklist: Vec::new(),
        }
    }
}
