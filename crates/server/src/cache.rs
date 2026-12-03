//! Cache of opened datasets.
//!
//! Opening a file reads its metadata only, but that still costs file system
//! round trips, so descriptions are kept and revalidated against the file's
//! identity (device, inode, size, mtime) at most every few seconds.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use zarr_gateway_core::{Dataset, EncodingOptions, Profile, Result, ZarrView};
use zarr_gateway_formats::Allow;
use zarr_gateway_formats::file::FileIdentity;

/// How long a description is trusted before the file is `stat`ed again.
const REVALIDATE_AFTER: Duration = Duration::from_secs(5);

/// Most datasets kept at once; each keeps its file open, so also no more
/// than a quarter of the files the process may have open.
fn capacity() -> usize {
    zarr_gateway_formats::file::open_file_budget(512) as usize
}

pub struct Loaded {
    pub identity: FileIdentity,
    pub dataset: Dataset,
    python: ZarrView,
    browser: ZarrView,
}

impl Loaded {
    /// A dataset with its Zarr views for both profiles.
    pub fn new(identity: FileIdentity, dataset: Dataset, encoding: &EncodingOptions) -> Self {
        Self {
            identity,
            python: ZarrView::build(&dataset, Profile::Python, encoding),
            browser: ZarrView::build(&dataset, Profile::Browser, encoding),
            dataset,
        }
    }

    pub fn view(&self, profile: Profile) -> &ZarrView {
        match profile {
            Profile::Python => &self.python,
            Profile::Browser => &self.browser,
        }
    }
}

struct Entry {
    loaded: Arc<Loaded>,
    checked: Instant,
}

/// Which files the references of the store at a path may read.
type AllowFor = dyn Fn(&Path) -> Allow + Send + Sync;

pub struct DatasetCache {
    entries: Mutex<HashMap<PathBuf, Entry>>,
    encoding: EncodingOptions,
    allow_for: Box<AllowFor>,
}

impl Default for DatasetCache {
    fn default() -> Self {
        Self::new(EncodingOptions::default())
    }
}

impl DatasetCache {
    /// A cache whose views encode re-encoded chunks as `encoding` says, and
    /// whose reference stores may read any file.
    pub fn new(encoding: EncodingOptions) -> Self {
        Self {
            entries: Mutex::default(),
            encoding,
            allow_for: Box::new(|_| Allow::all()),
        }
    }

    /// Restrict the files reference stores may read; `allow_for` gets the
    /// store's own path.
    pub fn with_allow(
        mut self,
        allow_for: impl Fn(&Path) -> Allow + Send + Sync + 'static,
    ) -> Self {
        self.allow_for = Box::new(allow_for);
        self
    }

    pub fn get(&self, path: &Path) -> Result<Arc<Loaded>> {
        if let Some(e) = self.entries.lock().get(path)
            && e.checked.elapsed() < REVALIDATE_AFTER
        {
            return Ok(e.loaded.clone());
        }
        let identity = FileIdentity::of(&zarr_gateway_formats::identity_path(path))?;
        {
            let mut entries = self.entries.lock();
            if let Some(e) = entries.get_mut(path)
                && e.loaded.identity == identity
            {
                e.checked = Instant::now();
                return Ok(e.loaded.clone());
            }
        }
        // Not cached or changed: open it (outside the lock).
        let dataset = zarr_gateway_formats::open_with(path, &(self.allow_for)(path))?;
        let loaded = Arc::new(Loaded::new(identity, dataset, &self.encoding));
        let mut entries = self.entries.lock();
        if entries.len() >= capacity() {
            // Drop the entry checked longest ago.
            if let Some(oldest) = entries
                .iter()
                .min_by_key(|(_, e)| e.checked)
                .map(|(k, _)| k.clone())
            {
                entries.remove(&oldest);
            }
        }
        entries.insert(
            path.to_path_buf(),
            Entry {
                loaded: loaded.clone(),
                checked: Instant::now(),
            },
        );
        Ok(loaded)
    }
}
