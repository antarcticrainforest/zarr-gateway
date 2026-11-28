use std::fmt;

/// Errors produced while describing or serving a virtual dataset.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The file uses a feature the gateway cannot (yet) serve.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// The file is malformed or inconsistent.
    #[error("corrupt or unexpected data: {0}")]
    Corrupt(String),
    /// Anything coming from a third-party library.
    #[error("{0}")]
    Other(String),
}

impl Error {
    pub fn unsupported(msg: impl fmt::Display) -> Self {
        Error::Unsupported(msg.to_string())
    }

    pub fn corrupt(msg: impl fmt::Display) -> Self {
        Error::Corrupt(msg.to_string())
    }

    pub fn other(msg: impl fmt::Display) -> Self {
        Error::Other(msg.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
