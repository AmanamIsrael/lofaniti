mod config;
mod regressions;
mod robustness;
mod scenarios;

use lofaniti::{Config, Moderator};

pub(crate) fn moderator(config: Config) -> Result<Moderator, String> {
    #[cfg(feature = "embed-weights")]
    {
        Moderator::embedded_with_config(config)
    }
    #[cfg(not(feature = "embed-weights"))]
    {
        Moderator::from_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/weights"), config)
    }
}

pub(crate) fn default_moderator() -> Moderator {
    moderator(Config::default()).expect("load weights")
}
