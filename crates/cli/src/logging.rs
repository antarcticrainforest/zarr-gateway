//! Log output on stderr, from errors only to debug.
//!
//! The level comes from, in this order: `-v` (info) or `-vv` (debug) on the
//! command line; `ZARR_GATEWAY_LOG`, a full `tracing` filter for experts;
//! `log_level` in the config file; else `warn`. A level applies to the
//! gateway's own log lines. Libraries stay at `warn` (at `error` when the
//! level is `error`), except the request log, which `debug` turns on.

use std::fmt;
use std::io::IsTerminal;
use std::sync::OnceLock;

use serde::{Deserialize, Deserializer};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Registry, reload};

/// How much the gateway logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
}

impl LogLevel {
    pub const NAMES: &'static str = "error, warn, info or debug";

    /// `-v` is info, `-vv` (or more) debug.
    pub fn from_verbose(count: u8) -> Option<Self> {
        match count {
            0 => None,
            1 => Some(LogLevel::Info),
            _ => Some(LogLevel::Debug),
        }
    }

    /// The `tracing` filter for this level.
    pub fn filter(self) -> String {
        let own = self.to_string();
        let libraries = if self == LogLevel::Error {
            "error"
        } else {
            "warn"
        };
        // Requests are logged by tower-http at debug.
        let requests = if self == LogLevel::Debug {
            "debug"
        } else {
            libraries
        };
        // A target matches every target it is a prefix of, so this covers
        // zarr_gateway_server, zarr_gateway_formats and zarr_gateway_core.
        format!("{libraries},zarr_gateway={own},tower_http={requests}")
    }
}

impl std::str::FromStr for LogLevel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "error" => Ok(LogLevel::Error),
            "warn" | "warning" => Ok(LogLevel::Warn),
            "info" => Ok(LogLevel::Info),
            "debug" => Ok(LogLevel::Debug),
            _ => Err(format!("unknown log level {s:?}: use {}", Self::NAMES)),
        }
    }
}

impl fmt::Display for LogLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            LogLevel::Error => "error",
            LogLevel::Warn => "warn",
            LogLevel::Info => "info",
            LogLevel::Debug => "debug",
        })
    }
}

impl<'de> Deserialize<'de> for LogLevel {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

/// Set while the config file may still choose the level, i.e. when neither
/// `-v` nor `ZARR_GATEWAY_LOG` did.
static FROM_CONFIG: OnceLock<reload::Handle<EnvFilter, Registry>> = OnceLock::new();

/// Start logging, before anything else logs.
pub fn init(verbose: u8) {
    let env = std::env::var("ZARR_GATEWAY_LOG")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let (filter, fixed) = match (LogLevel::from_verbose(verbose), env) {
        (Some(level), _) => (EnvFilter::new(level.filter()), true),
        (None, Some(env)) => match EnvFilter::try_new(&env) {
            Ok(filter) => (filter, true),
            Err(e) => {
                eprintln!("ZARR_GATEWAY_LOG={env:?} is not a valid filter ({e}); logging warnings");
                (EnvFilter::new(LogLevel::Warn.filter()), true)
            }
        },
        (None, None) => (EnvFilter::new(LogLevel::Warn.filter()), false),
    };
    let (filter, handle) = reload::Layer::new(filter);
    tracing_subscriber::registry()
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                // Colours only on a terminal, not in journald or a file.
                .with_ansi(std::io::stderr().is_terminal()),
        )
        .init();
    if !fixed {
        let _ = FROM_CONFIG.set(handle);
    }
}

/// Use the config file's `log_level`, unless `-v` or `ZARR_GATEWAY_LOG`
/// chose one already.
pub fn from_config(level: Option<LogLevel>) {
    if let (Some(level), Some(handle)) = (level, FROM_CONFIG.get()) {
        let _ = handle.reload(EnvFilter::new(level.filter()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels() {
        assert_eq!("ERROR".parse::<LogLevel>(), Ok(LogLevel::Error));
        assert_eq!("Debug".parse::<LogLevel>(), Ok(LogLevel::Debug));
        assert_eq!("warning".parse::<LogLevel>(), Ok(LogLevel::Warn));
        assert!(
            "trace"
                .parse::<LogLevel>()
                .unwrap_err()
                .contains("error, warn, info or debug")
        );
        assert_eq!(LogLevel::from_verbose(0), None);
        assert_eq!(LogLevel::from_verbose(1), Some(LogLevel::Info));
        assert_eq!(LogLevel::from_verbose(3), Some(LogLevel::Debug));
        assert_eq!(
            LogLevel::Error.filter(),
            "error,zarr_gateway=error,tower_http=error"
        );
        assert_eq!(
            LogLevel::Info.filter(),
            "warn,zarr_gateway=info,tower_http=warn"
        );
        assert_eq!(
            LogLevel::Debug.filter(),
            "warn,zarr_gateway=debug,tower_http=debug"
        );
        for level in [
            LogLevel::Error,
            LogLevel::Warn,
            LogLevel::Info,
            LogLevel::Debug,
        ] {
            assert!(EnvFilter::try_new(level.filter()).is_ok());
        }
    }
}
