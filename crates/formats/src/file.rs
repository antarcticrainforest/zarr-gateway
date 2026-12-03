//! Positioned reads on source files.

use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use zarr_gateway_core::{Error, Result};

/// The most files this process may have open (the soft `RLIMIT_NOFILE`),
/// read once. Caches that keep files open size themselves from it.
pub fn open_file_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit only writes into the struct we pass.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0 {
            limit.rlim_cur
        } else {
            1024
        }
    })
}

/// How many entries a cache of open files may keep: an eighth of the
/// limit, as an HDF5 file takes two handles (ours and the library's) and
/// two such caches, the server's sockets and files being opened must fit
/// next to each other.
pub fn open_file_budget(most: u64) -> u64 {
    (open_file_limit() / 8).clamp(16, most)
}

/// An open source file. Reads use `pread`, so one handle can serve many
/// concurrent chunk requests without locking.
#[derive(Debug)]
pub struct SourceFile {
    file: File,
    path: PathBuf,
    len: u64,
}

impl SourceFile {
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Arc::new(SourceFile {
            file,
            path: path.to_path_buf(),
            len,
        }))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Read exactly `len` bytes at `offset`.
    pub fn read_at(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        if offset.saturating_add(len as u64) > self.len {
            return Err(Error::corrupt(format!(
                "{}: read of {len} bytes at offset {offset} goes past the end of the file ({} bytes)",
                self.path.display(),
                self.len
            )));
        }
        let mut buf = vec![0u8; len];
        self.file.read_exact_at(&mut buf, offset)?;
        Ok(buf)
    }

    /// Read up to `len` bytes at `offset`; shorter if the file ends first.
    pub fn read_at_most(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        if offset >= self.len {
            return Ok(Vec::new());
        }
        let len = len.min((self.len - offset) as usize);
        self.read_at(offset, len)
    }
}

/// What identifies a version of a file: if any of these change, cached
/// descriptions of the file are stale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileIdentity {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i128,
}

impl FileIdentity {
    pub fn of(path: &Path) -> std::io::Result<Self> {
        let m = std::fs::metadata(path)?;
        Ok(FileIdentity {
            dev: m.dev(),
            ino: m.ino(),
            size: m.size(),
            mtime_ns: m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128,
        })
    }

    /// Compact string suitable for an HTTP ETag.
    pub fn tag(&self) -> String {
        format!(
            "{:x}-{:x}-{:x}-{:x}",
            self.dev, self.ino, self.size, self.mtime_ns
        )
    }
}
