//! Chat-infrastructure policy types, verdicts, actions, severities, and per-tenant configuration.

use std::collections::HashSet;

/// Actionable moderation decision for high-volume chat systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Safe message: deliver normally.
    Allow,
    /// Borderline / moderate toxicity: deliver with warning, blur, or queue for review.
    Flag,
    /// Severe profanity, slur, curse, or high-confidence abuse: block/reject message.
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

/// Graded severity level for downstream logging, UX warnings, and strike systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    None = 0,
    Mild = 1,
    Moderate = 2,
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

/// Which cascade tier resolved the verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    CustomAllowlist,
    CustomBlocklist,
    Tier0Word,
    Tier0Phrase,
    Tier0Obfuscation,
    Tier0TokenMax,
    Tier1Multilingual,
    Tier2Contextual,
}

impl Tier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Tier::CustomAllowlist => "custom_allowlist",
            Tier::CustomBlocklist => "custom_blocklist",
            Tier::Tier0Word => "tier0_word",
            Tier::Tier0Phrase => "tier0_phrase",
            Tier::Tier0Obfuscation => "tier0_obfuscation",
            Tier::Tier0TokenMax => "tier0_token_max",
            Tier::Tier1Multilingual => "tier1_multilingual",
            Tier::Tier2Contextual => "tier2_contextual",
        }
    }
}

/// Learned 8 KB script/language routing group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// Full structured moderation verdict returned by `Moderator::check`.
#[derive(Clone, Debug)]
pub struct Verdict {
    pub is_profane: bool,
    pub action: Action,
    pub severity: Severity,
    /// Calibrated probability in `0.0..=1.0`.
    pub score: f32,
    /// Raw Tier 1 signed margin score (useful for threshold tuning & telemetry).
    pub tier1_margin: f32,
    pub tier: Tier,
    pub route: LanguageRoute,
    /// Optional matched term / phrase / trigger reason for moderator audit logs.
    pub matched: Option<String>,
    /// End-to-end check latency in nanoseconds.
    pub latency_ns: u64,
}

/// Ready-to-use chat moderation presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyPreset {
    /// Strict (kids / classroom / brand-safe communities): lower block/flag thresholds.
    Strict,
    /// Balanced (default for high-volume social, gaming & messaging apps).
    Balanced,
    /// Permissive (adult communities): only blocks severe slurs, explicit curses, or very high toxicity.
    Permissive,
}

/// Runtime configuration for `Moderator`.
#[derive(Clone, Debug)]
pub struct Config {
    /// Probability threshold above which messages are `Flag`ged (default `0.42`).
    pub flag_threshold: f32,
    /// Probability threshold above which messages are `Block`ed (default `0.55`).
    pub block_threshold: f32,
    /// Combined Tier 1+1.5 confident-clean logit below which Tier 2 ONNX is skipped (default `-1.7`).
    pub cascade_clean_margin: f32,
    /// Combined Tier 1+1.5 confident-toxic logit above which Tier 2 ONNX is skipped (default `2.0`).
    pub cascade_toxic_margin: f32,
    /// Learned 8 KB router threshold above which messages stay on African/Pidgin Rust tiers (default `-6.0`).
    pub router_african_threshold: f32,
    /// Blend weight on Tier 2 ONNX when escalated (`0.60` = 40% Tier 1 + 60% Tier 2).
    pub tier2_blend_weight: f32,
    /// Enable Tier 0 word/phrase/obfuscation/token-max fast path (default `true`).
    pub enable_tier0: bool,
    /// Enable Tier 2 ONNX cascade when compiled with `onnx` feature and loaded (default `true`).
    pub enable_tier2: bool,
    /// Allow African/Pidgin routed messages to also escalate to Tier 2 ONNX (default `false` for
    /// legacy DistilBERT; set `true` when using a unified v7 `mmBERT-small` Tier 2 model!).
    pub cascade_african_tier2: bool,
    /// Per-tenant custom lowercase allowlist words (never trigger Tier 0).
    pub extra_allowlist: HashSet<String>,
    /// Per-tenant custom lowercase blocklist words/phrases (always Block).
    pub extra_blocklist: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self::from_preset(PolicyPreset::Balanced)
    }
}

impl Config {
    pub fn from_preset(preset: PolicyPreset) -> Self {
        match preset {
            PolicyPreset::Strict => Self {
                flag_threshold: 0.35,
                block_threshold: 0.48,
                cascade_clean_margin: -2.0,
                cascade_toxic_margin: 1.8,
                router_african_threshold: -3.0,
                tier2_blend_weight: 0.60,
                enable_tier0: true,
                enable_tier2: true,
                cascade_african_tier2: false,
                extra_allowlist: HashSet::new(),
                extra_blocklist: Vec::new(),
            },
            PolicyPreset::Balanced => Self {
                flag_threshold: 0.45,
                block_threshold: 0.50,
                cascade_clean_margin: -1.7,
                cascade_toxic_margin: 2.0,
                router_african_threshold: -3.0,
                tier2_blend_weight: 0.60,
                enable_tier0: true,
                enable_tier2: true,
                cascade_african_tier2: false,
                extra_allowlist: HashSet::new(),
                extra_blocklist: Vec::new(),
            },
            PolicyPreset::Permissive => Self {
                flag_threshold: 0.62,
                block_threshold: 0.78,
                cascade_clean_margin: -1.3,
                cascade_toxic_margin: 2.5,
                router_african_threshold: -3.0,
                tier2_blend_weight: 0.60,
                enable_tier0: true,
                enable_tier2: true,
                cascade_african_tier2: false,
                extra_allowlist: HashSet::new(),
                extra_blocklist: Vec::new(),
            },
        }
    }
}
