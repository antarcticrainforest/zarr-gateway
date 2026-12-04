//! Aggregates over HTTP.
//!
//! A request names files and patterns; the server expands and checks them,
//! answers right away and builds in the background, at most `builds` at
//! once. Built aggregates are stored as `{dir}/{id}.json`, where the id is a
//! hash of the options and the sorted files, so the same request always
//! leads to the same store. Serving an aggregate refreshes its mtime at most
//! once a day; those unused for `keep_unused` days are deleted.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime};

use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use zarr_gateway_core::{EncodingOptions, Result};
use zarr_gateway_formats::Allow;
use zarr_gateway_formats::aggregate::{Aggregate, Options, Problems, build};
use zarr_gateway_formats::file::FileIdentity;

use crate::cache::Loaded;

/// Settings for aggregates.
#[derive(Clone, Debug)]
pub struct AggregateSettings {
    /// Where stored aggregates live; `None` turns aggregates off.
    pub dir: Option<PathBuf>,
    /// Days an aggregate may go unused before it is deleted; 0 keeps them.
    pub keep_unused: f64,
    /// Most files per request, after expanding patterns.
    pub max_files: usize,
    /// Aggregates built at the same time; more wait in line.
    pub builds: usize,
    /// Files one build reads at the same time.
    pub reads: usize,
}

impl Default for AggregateSettings {
    fn default() -> Self {
        Self {
            dir: None,
            keep_unused: 30.0,
            max_files: 10_000,
            builds: 2,
            reads: 8,
        }
    }
}

impl AggregateSettings {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.keep_unused.is_finite() && self.keep_unused >= 0.0,
            "aggregates.keep_unused must be 0 (keep) or a number of days"
        );
        anyhow::ensure!(
            self.max_files >= 1,
            "aggregates.max_files must be at least 1"
        );
        anyhow::ensure!(self.builds >= 1, "aggregates.builds must be at least 1");
        anyhow::ensure!(
            (1..=64).contains(&self.reads),
            "aggregates.reads must be between 1 and 64"
        );
        Ok(())
    }
}

/// A build logs its progress every this many files.
const PROGRESS_EVERY: usize = 100;

/// How long an opened aggregate is trusted before its document is
/// `stat`ed again.
const REVALIDATE_AFTER: Duration = Duration::from_secs(5);
/// Serving refreshes an aggregate's mtime when it is older than this.
const TOUCH_AFTER: Duration = Duration::from_secs(86_400);
/// Failed builds are remembered this long, for status requests.
const KEEP_FAILED: Duration = Duration::from_secs(3_600);
/// Temporary files of builds that died are deleted after this long.
const STALE_TMP: Duration = Duration::from_secs(86_400);
/// The prefix of a signed link's path claim that names an aggregate.
pub const LINK_CLAIM: &str = "aggregate:";

/// The id of the aggregate of `files` (sorted, canonical) joined along
/// `concat_dim`: 32 hex digits.
pub fn aggregate_id(files: &[PathBuf], concat_dim: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(b"zarr-gateway aggregate 1\0");
    hash.update(concat_dim.as_bytes());
    hash.update([0]);
    for file in files {
        hash.update(file.as_os_str().as_encoded_bytes());
        hash.update([0]);
    }
    hash.finalize()[..16]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub fn is_id(text: &str) -> bool {
    text.len() == 32 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

enum Job {
    Building {
        read: Arc<AtomicUsize>,
        total: usize,
    },
    Failed {
        problems: Problems,
        total: usize,
        at: Instant,
    },
}

/// Where an aggregate stands.
pub enum Status {
    Building { read: usize, total: usize },
    Failed { problems: Problems, total: usize },
    Ready(Arc<Opened>),
    Unknown,
}

/// A stored aggregate, opened for serving.
pub struct Opened {
    pub aggregate: Aggregate,
    pub loaded: Arc<Loaded>,
    /// Whether every input lies under a public prefix.
    pub public: bool,
    checked: Mutex<Instant>,
}

impl Opened {
    /// Sizes of the dimensions and the names of the arrays that are not
    /// coordinates, for status answers.
    pub fn summary(&self) -> (std::collections::BTreeMap<String, u64>, Vec<String>) {
        let dataset = &self.loaded.dataset;
        let mut dims = std::collections::BTreeMap::new();
        for array in dataset.arrays.values() {
            for (d, s) in array.dims.iter().zip(&array.shape) {
                dims.entry(d.clone()).or_insert(*s);
            }
        }
        let variables = dataset
            .arrays
            .keys()
            .filter(|name| !dims.contains_key(*name))
            .cloned()
            .collect();
        (dims, variables)
    }
}

/// Whether a path lies under a public prefix.
pub type IsPublic = dyn Fn(&Path) -> bool + Send + Sync;

pub struct Aggregates {
    pub settings: AggregateSettings,
    dir: PathBuf,
    jobs: Mutex<HashMap<String, Job>>,
    permits: Arc<tokio::sync::Semaphore>,
    opened: moka::sync::Cache<String, Arc<Opened>>,
    /// Which input files builds and served aggregates may read.
    allow: Allow,
    is_public: Box<IsPublic>,
    encoding: EncodingOptions,
}

impl Aggregates {
    pub fn new(
        settings: AggregateSettings,
        allow: Allow,
        is_public: Box<IsPublic>,
        encoding: EncodingOptions,
    ) -> anyhow::Result<Self> {
        settings.validate()?;
        let dir = settings
            .dir
            .clone()
            .ok_or_else(|| anyhow::anyhow!("aggregates need a directory"))?;
        if !dir.exists() {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&dir)
                .map_err(|e| anyhow::anyhow!("cannot create {}: {e}", dir.display()))?;
        }
        anyhow::ensure!(dir.is_dir(), "{} is not a directory", dir.display());
        Ok(Self {
            permits: Arc::new(tokio::sync::Semaphore::new(settings.builds)),
            settings,
            dir,
            jobs: Mutex::new(HashMap::new()),
            opened: moka::sync::Cache::builder()
                .max_capacity(256)
                .time_to_idle(Duration::from_secs(600))
                .build(),
            allow,
            is_public,
            encoding,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    /// Where the aggregate `id` stands. Blocking: may read its document.
    pub fn status(&self, id: &str) -> Result<Status> {
        match self.jobs.lock().get(id) {
            Some(Job::Building { read, total }) => {
                return Ok(Status::Building {
                    read: read.load(Ordering::Relaxed),
                    total: *total,
                });
            }
            Some(Job::Failed {
                problems, total, ..
            }) => {
                return Ok(Status::Failed {
                    problems: problems.clone(),
                    total: *total,
                });
            }
            None => {}
        }
        Ok(match self.open(id)? {
            Some(opened) => Status::Ready(opened),
            None => Status::Unknown,
        })
    }

    /// The stored aggregate `id`, if there is one. Blocking.
    fn open(&self, id: &str) -> Result<Option<Arc<Opened>>> {
        let path = self.path(id);
        if let Some(opened) = self.opened.get(id) {
            let mut checked = opened.checked.lock();
            if checked.elapsed() < REVALIDATE_AFTER {
                return Ok(Some(opened.clone()));
            }
            match FileIdentity::of(&path) {
                Ok(now) if same_document(&now, &opened.loaded.identity) => {
                    touch(&path, &now);
                    *checked = Instant::now();
                    return Ok(Some(opened.clone()));
                }
                _ => self.opened.invalidate(id),
            }
        }
        let identity = match FileIdentity::of(&path) {
            Ok(identity) => identity,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let aggregate = Aggregate::read(&path)?;
        let dataset = aggregate.open(self.allow.clone())?;
        let public = aggregate.files.iter().all(|f| (self.is_public)(&f.path));
        touch(&path, &identity);
        let opened = Arc::new(Opened {
            loaded: Arc::new(Loaded::new(identity, dataset, &self.encoding)),
            aggregate,
            public,
            checked: Mutex::new(Instant::now()),
        });
        self.opened.insert(id.to_string(), opened.clone());
        Ok(Some(opened))
    }

    /// Ask for the aggregate of `files` (sorted, canonical, checked): the
    /// stored one if its inputs are unchanged, the one being built, or a
    /// new build. Returns its id and whether a build was started.
    /// Blocking; builds are spawned on `runtime`.
    pub fn request(
        self: &Arc<Self>,
        files: Vec<PathBuf>,
        concat_dim: String,
        runtime: &tokio::runtime::Handle,
    ) -> Result<(String, bool)> {
        let id = aggregate_id(&files, &concat_dim);
        if let Ok(Some(opened)) = self.open(&id)
            && !self.jobs.lock().contains_key(&id)
            && inputs_unchanged(&opened.aggregate)
        {
            return Ok((id, false));
        }
        let read = Arc::new(AtomicUsize::new(0));
        let total = files.len();
        {
            let mut jobs = self.jobs.lock();
            jobs.retain(
                |_, job| !matches!(job, Job::Failed { at, .. } if at.elapsed() > KEEP_FAILED),
            );
            if matches!(jobs.get(&id), Some(Job::Building { .. })) {
                return Ok((id, false));
            }
            jobs.insert(
                id.clone(),
                Job::Building {
                    read: read.clone(),
                    total,
                },
            );
        }
        let this = self.clone();
        let job_id = id.clone();
        runtime.spawn(async move {
            if this.permits.available_permits() == 0 {
                tracing::info!(
                    "aggregate {job_id}: waiting for one of {} builds to finish",
                    this.settings.builds
                );
            }
            let permit = this.permits.clone().acquire_owned().await;
            let worker = this.clone();
            let build_id = job_id.clone();
            let reads = worker.settings.reads;
            let result = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let options = Options { concat_dim };
                let started = Instant::now();
                tracing::info!(
                    "aggregate {build_id}: reading {total} files along {}, {reads} at a time",
                    options.concat_dim
                );
                let progress = |n: usize| {
                    read.store(n, Ordering::Relaxed);
                    if n.is_multiple_of(PROGRESS_EVERY) && n < total {
                        let rate = n as f64 / started.elapsed().as_secs_f64();
                        tracing::info!(
                            "aggregate {build_id}: read {n} of {total} files ({rate:.1} files/s, about {:.0} s left)",
                            (total - n) as f64 / rate
                        );
                    }
                };
                let result = match build(&files, &options, &worker.allow, reads, &progress) {
                    Ok(aggregate) => aggregate
                        .write(&worker.path(&build_id))
                        .map_err(|e| Problems::one(format!("cannot store the aggregate: {e}"))),
                    Err(problems) => Err(problems),
                };
                let secs = started.elapsed().as_secs_f64();
                match &result {
                    Ok(()) => tracing::info!(
                        "aggregate {build_id}: ready after {secs:.1} s ({:.1} files/s)",
                        total as f64 / secs
                    ),
                    Err(problems) => tracing::info!(
                        "aggregate {build_id}: failed after {secs:.1} s with {} problems, the first: {}",
                        problems.len(),
                        problems.list.first().map_or(String::new(), |p| match &p.file {
                            Some(f) => format!("{}: {}", f.display(), p.reason),
                            None => p.reason.clone(),
                        })
                    ),
                }
                result
            })
            .await;
            this.opened.invalidate(&job_id);
            let mut jobs = this.jobs.lock();
            let failed = |problems| Job::Failed {
                problems,
                total,
                at: Instant::now(),
            };
            match result {
                Ok(Ok(())) => {
                    jobs.remove(&job_id);
                }
                Ok(Err(problems)) => {
                    jobs.insert(job_id, failed(problems));
                }
                Err(e) => {
                    let reason = format!("building failed: {e}");
                    jobs.insert(job_id, failed(Problems::one(reason)));
                }
            }
        });
        Ok((id, true))
    }

    /// Keep the stored aggregate at least until `until` (a signed link's
    /// expiry; `None`: for good). Blocking.
    pub fn keep_until(&self, id: &str, until: Option<SystemTime>) {
        let until = until.unwrap_or_else(|| SystemTime::UNIX_EPOCH + Duration::from_secs(1 << 40));
        let path = self.path(id);
        let later = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .is_ok_and(|m| m < until);
        if later {
            let _ = std::fs::File::options()
                .write(true)
                .open(&path)
                .and_then(|f| f.set_modified(until));
        }
    }

    /// Ids being built now; cleanup leaves them alone.
    fn building(&self) -> HashSet<String> {
        self.jobs
            .lock()
            .iter()
            .filter(|(_, job)| matches!(job, Job::Building { .. }))
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Delete what has gone unused too long. Blocking.
    pub fn clean(&self) -> std::io::Result<Vec<String>> {
        if self.settings.keep_unused == 0.0 {
            return Ok(Vec::new());
        }
        let max_age = Duration::from_secs_f64(self.settings.keep_unused * 86_400.0);
        let deleted = cleanup(&self.dir, max_age, SystemTime::now(), &self.building())?;
        for id in &deleted {
            self.opened.invalidate(id);
        }
        Ok(deleted)
    }
}

/// The same stored document: rebuilding writes a new file, while serving
/// only changes the mtime.
fn same_document(a: &FileIdentity, b: &FileIdentity) -> bool {
    (a.dev, a.ino, a.size) == (b.dev, b.ino, b.size)
}

/// Mark a document as used, at most once a day; never moves the mtime back
/// (signed links may have set it into the future).
fn touch(path: &Path, identity: &FileIdentity) {
    let now = SystemTime::now();
    let modified = SystemTime::UNIX_EPOCH
        + Duration::from_nanos(identity.mtime_ns.clamp(0, u64::MAX as i128) as u64);
    if now
        .duration_since(modified)
        .is_ok_and(|age| age > TOUCH_AFTER)
    {
        let _ = std::fs::File::options()
            .write(true)
            .open(path)
            .and_then(|f| f.set_modified(now));
    }
}

/// Whether every input of `aggregate` is still the file it was built from.
fn inputs_unchanged(aggregate: &Aggregate) -> bool {
    aggregate
        .files
        .iter()
        .all(|f| FileIdentity::of(&f.path).is_ok_and(|identity| f.matches(&identity)))
}

/// Delete stored aggregates in `dir` whose mtime is older than `max_age`
/// (except those in `building`), and temporary files of builds that died.
/// Returns the ids deleted.
pub fn cleanup(
    dir: &Path,
    max_age: Duration,
    now: SystemTime,
    building: &HashSet<String>,
) -> std::io::Result<Vec<String>> {
    let mut deleted = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(modified) = entry.metadata().and_then(|m| m.modified()) else {
            continue;
        };
        let age = now.duration_since(modified).unwrap_or_default();
        if let Some(id) = name.strip_suffix(".json.tmp").filter(|id| is_id(id)) {
            if age > STALE_TMP && !building.contains(id) {
                let _ = std::fs::remove_file(entry.path());
            }
        } else if let Some(id) = name.strip_suffix(".json").filter(|id| is_id(id))
            && age > max_age
            && !building.contains(id)
            && std::fs::remove_file(entry.path()).is_ok()
        {
            deleted.push(id.to_string());
        }
    }
    Ok(deleted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids() {
        let files = vec![PathBuf::from("/d/a.nc"), PathBuf::from("/d/b.nc")];
        let id = aggregate_id(&files, "time");
        assert!(is_id(&id));
        assert_eq!(id, aggregate_id(&files, "time"));
        assert_ne!(id, aggregate_id(&files, "member"));
        assert_ne!(id, aggregate_id(&files[..1], "time"));
        assert!(!is_id("../../etc/passwd"));
        assert!(!is_id(&id.to_uppercase()));
    }

    #[test]
    fn cleanup_deletes_only_old_aggregates() {
        let dir = tempfile::tempdir().unwrap();
        let id = |c: char| c.to_string().repeat(32);
        let write = |name: String, age_days: u64| {
            let path = dir.path().join(name);
            std::fs::write(&path, "{}").unwrap();
            let when = SystemTime::now() - Duration::from_secs(age_days * 86_400);
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(when)
                .unwrap();
        };
        write(format!("{}.json", id('a')), 40); // old: goes
        write(format!("{}.json", id('b')), 5); // recent: stays
        write(format!("{}.json", id('c')), 40); // old but being built: stays
        write(format!("{}.json.tmp", id('d')), 2); // dead build: goes
        write("notes.json".into(), 400); // not ours: stays
        let building = HashSet::from([id('c')]);
        let deleted = cleanup(
            dir.path(),
            Duration::from_secs(30 * 86_400),
            SystemTime::now(),
            &building,
        )
        .unwrap();
        assert_eq!(deleted, vec![id('a')]);
        let mut left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(
            left,
            vec![
                format!("{}.json", id('b')),
                format!("{}.json", id('c')),
                "notes.json".to_string()
            ]
        );
    }
}
