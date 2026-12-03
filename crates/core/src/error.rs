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
    /// The data lies where the gateway may not read, e.g. a reference to a
    /// file outside the served directories.
    #[error("forbidden: {0}")]
    Forbidden(String),
    /// A file changed since something derived from it was stored, e.g. an
    /// input of an aggregate.
    #[error("changed: {0}")]
    Changed(String),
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

    /// Whether the process (or the system) has no file handles left, as
    /// our own reads report it (EMFILE, ENFILE) or as HDF5 does.
    pub fn is_out_of_files(&self) -> bool {
        match self {
            // EMFILE and ENFILE on Linux and macOS.
            Error::Io(e) => matches!(e.raw_os_error(), Some(23 | 24)),
            Error::Other(msg) => msg.contains("Too many open files"),
            _ => false,
        }
    }

    pub fn other(msg: impl fmt::Display) -> Self {
        Error::Other(msg.to_string())
    }

    pub fn forbidden(msg: impl fmt::Display) -> Self {
        Error::Forbidden(msg.to_string())
    }

    /// A copy of an error that is shared (e.g. by a cache), keeping its kind.
    pub fn duplicate(&self) -> Self {
        match self {
            Error::Io(e) => Error::Io(std::io::Error::new(e.kind(), e.to_string())),
            Error::Unsupported(m) => Error::Unsupported(m.clone()),
            Error::Corrupt(m) => Error::Corrupt(m.clone()),
            Error::Forbidden(m) => Error::Forbidden(m.clone()),
            Error::Changed(m) => Error::Changed(m.clone()),
            Error::Other(m) => Error::Other(m.clone()),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
