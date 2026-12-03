//! Aggregates: many netCDF/HDF5 files served as one Zarr store.
//!
//! Building an aggregate reads the header of every file and checks that they
//! fit together: joined along one dimension (time by default), variables
//! spread over files merged, and nothing missing, overlapping or
//! contradicting. Inputs that don't fit are reported file by file; there is
//! no outer join.
//!
//! The result is stored as a small JSON document: the input files with
//! their size, mtime and place on the joined axis, and the merged metadata
//! of every array. No byte ranges: those come from the input files' headers
//! when their chunks are first needed, so the document grows with the number
//! of files, not with the number of chunks.
//!
//! Joined arrays hand out a file's chunks unchanged where the aggregate's
//! chunks line up with them, and assemble chunks from decoded pieces where
//! they don't (files with 11 and 12 months, say).

pub mod cftime;
mod data;
mod source;

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use zarr_gateway_core::{Array, ArraySource, Dataset, Encoding, Error, Filter, Result};

use crate::file::FileIdentity;
use crate::kerchunk::{parse_dtype, parse_fill};
use crate::{Allow, Format};
use cftime::{Calendar, TimeUnits};
use data::{from_f64s, read_array, to_f64s, values_dtype};
use source::{FileArraySource, JoinedSource, Part, ValuesSource, same_decoding};
pub use source::{FileInputs, Inputs};

/// `format` of the stored document.
pub const FORMAT: &str = "zarr-gateway aggregate";
/// `version` of the stored document this code writes and reads.
pub const VERSION: u32 = 1;

/// Arrays without the joined dimension are compared value by value across
/// files up to this many bytes; larger ones by their metadata only.
pub const COMPARE_LIMIT: usize = 1 << 20;

/// Attributes that change what the values mean: they must be the same in
/// every file. Other attributes that differ are dropped.
const STRICT_ATTRS: &[&str] = &[
    "units",
    "calendar",
    "scale_factor",
    "add_offset",
    "_FillValue",
    "missing_value",
    "_Unsigned",
    "valid_min",
    "valid_max",
    "valid_range",
    "flag_values",
    "flag_masks",
    "flag_meanings",
];

/// The joined time axis is stored in chunks of at most this many steps.
const MAX_AXIS_CHUNK: u64 = 1 << 20;

/// How to join the files.
#[derive(Clone, Debug)]
pub struct Options {
    /// The dimension to join along.
    pub concat_dim: String,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            concat_dim: "time".to_string(),
        }
    }
}

/// Why the files cannot be joined; `file` is `None` for problems that
/// belong to no single file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Problem {
    pub file: Option<PathBuf>,
    pub reason: String,
}

/// Every problem found, not just the first.
#[derive(Clone, Debug, Default)]
pub struct Problems(pub Vec<Problem>);

impl Problems {
    fn file(&mut self, path: &Path, reason: impl Into<String>) {
        self.0.push(Problem {
            file: Some(path.to_path_buf()),
            reason: reason.into(),
        });
    }

    fn general(&mut self, reason: impl Into<String>) {
        self.0.push(Problem {
            file: None,
            reason: reason.into(),
        });
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `Err` with the problems so far, if there are any.
    fn check(&mut self) -> std::result::Result<(), Problems> {
        if self.is_empty() {
            Ok(())
        } else {
            Err(std::mem::take(self))
        }
    }
}

impl fmt::Display for Problems {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const SHOWN: usize = 20;
        for (i, p) in self.0.iter().take(SHOWN).enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            match &p.file {
                Some(path) => write!(f, "{}: {}", path.display(), p.reason)?,
                None => write!(f, "{}", p.reason)?,
            }
        }
        if self.0.len() > SHOWN {
            write!(f, "\nand {} more", self.0.len() - SHOWN)?;
        }
        Ok(())
    }
}

impl std::error::Error for Problems {}

/// An input file as recorded in the aggregate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputFile {
    pub path: PathBuf,
    pub size: u64,
    pub mtime_ns: i64,
    /// First step of this file on the joined axis.
    pub start: u64,
    /// Number of steps in this file.
    pub steps: u64,
}

impl InputFile {
    /// Whether the file on disk is still the one the aggregate was built from.
    pub fn matches(&self, identity: &FileIdentity) -> bool {
        identity.size == self.size && identity.mtime_ns == self.mtime_ns as i128
    }
}

/// The stored aggregate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aggregate {
    pub format: String,
    pub version: u32,
    pub concat_dim: String,
    /// Global attributes identical in all files.
    pub attrs: Map<String, Value>,
    pub files: Vec<InputFile>,
    pub arrays: Vec<ArraySpec>,
    /// Attributes dropped and what the input readers skipped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// One array of the aggregate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArraySpec {
    pub name: String,
    pub dims: Vec<String>,
    pub shape: Vec<u64>,
    pub chunks: Vec<u64>,
    /// Zarr v2 type string, e.g. `<f4`.
    pub dtype: String,
    /// Zarr v2 fill value.
    pub fill_value: Value,
    pub attrs: Map<String, Value>,
    /// The encoding chunks are advertised in; `None`: always decoded.
    pub encoding: Option<EncodingSpec>,
    pub data: DataSpec,
}

/// Where an array's chunks come from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "from", rename_all = "snake_case")]
pub enum DataSpec {
    /// Values worked out while building (the joined axis, converted bounds):
    /// one list of runs per column, i.e. per element of the last dimension
    /// of a two-dimensional array.
    Values { columns: Vec<Vec<Run>> },
    /// As it is in one input file.
    File { file: usize },
    /// Joined from these input files, at their places on the joined axis.
    Files { files: Vec<usize> },
}

/// `count` values `start, start + step, start + 2 * step, ...`, stored as
/// `[start, step, count]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Run(pub f64, pub f64, pub u64);

/// Split `values` into runs that give back exactly the same numbers.
pub fn runs(values: &[f64]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for &v in values {
        if let Some(Run(start, step, count)) = out.last_mut() {
            if *count == 1 {
                *step = v - *start;
                if *start + *step == v {
                    *count = 2;
                    continue;
                }
            } else if *start + *step * *count as f64 == v {
                *count += 1;
                continue;
            }
        }
        out.push(Run(v, 0.0, 1));
    }
    out
}

fn expand(runs: &[Run]) -> Vec<f64> {
    runs.iter()
        .flat_map(|&Run(start, step, count)| (0..count).map(move |i| start + step * i as f64))
        .collect()
}

/// A Zarr v2 encoding as stored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncodingSpec {
    pub filters: Vec<FilterSpec>,
    pub compressor: Option<FilterSpec>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "id", rename_all = "snake_case")]
pub enum FilterSpec {
    Shuffle { elementsize: usize },
    Zlib { level: u32 },
    Fletcher32,
    Lz4,
    Zstd { level: i32 },
}

impl From<&Filter> for FilterSpec {
    fn from(f: &Filter) -> Self {
        match *f {
            Filter::Shuffle { elementsize } => FilterSpec::Shuffle { elementsize },
            Filter::Deflate { level } => FilterSpec::Zlib { level },
            Filter::Fletcher32 => FilterSpec::Fletcher32,
            Filter::Lz4 => FilterSpec::Lz4,
            Filter::Zstd { level } => FilterSpec::Zstd { level },
        }
    }
}

impl From<&FilterSpec> for Filter {
    fn from(f: &FilterSpec) -> Self {
        match *f {
            FilterSpec::Shuffle { elementsize } => Filter::Shuffle { elementsize },
            FilterSpec::Zlib { level } => Filter::Deflate { level },
            FilterSpec::Fletcher32 => Filter::Fletcher32,
            FilterSpec::Lz4 => Filter::Lz4,
            FilterSpec::Zstd { level } => Filter::Zstd { level },
        }
    }
}

impl From<&Encoding> for EncodingSpec {
    fn from(e: &Encoding) -> Self {
        EncodingSpec {
            filters: e.filters.iter().map(FilterSpec::from).collect(),
            compressor: e.compressor.as_ref().map(FilterSpec::from),
        }
    }
}

impl From<&EncodingSpec> for Encoding {
    fn from(e: &EncodingSpec) -> Self {
        Encoding {
            filters: e.filters.iter().map(Filter::from).collect(),
            compressor: e.compressor.as_ref().map(Filter::from),
        }
    }
}

/// Describe a file that may be joined: netCDF3, or netCDF4/HDF5.
pub fn open_input(path: &Path) -> Result<Dataset> {
    match crate::sniff(path)? {
        Some(Format::NetCdf3) => crate::netcdf3::open(path),
        Some(Format::Hdf5) => crate::hdf5_nc4::open(path),
        _ => Err(Error::unsupported(
            "not a netCDF or HDF5 file (GRIB files and kerchunk references cannot be joined yet)",
        )),
    }
}

/// A file read for building.
pub struct Input {
    pub path: PathBuf,
    pub size: u64,
    pub mtime_ns: i64,
    pub dataset: Dataset,
}

impl Input {
    /// Open `path` if `allow` lets us.
    pub fn read(path: &Path, allow: &Allow) -> Result<Self> {
        let resolved = allow.resolve(path)?;
        let identity = FileIdentity::of(&resolved)?;
        Ok(Input {
            path: path.to_path_buf(),
            size: identity.size,
            mtime_ns: identity.mtime_ns as i64,
            dataset: open_input(&resolved)?,
        })
    }
}

/// Read every file and join them. `progress` is called with the number of
/// files read so far.
pub fn build(
    files: &[PathBuf],
    options: &Options,
    allow: &Allow,
    progress: &dyn Fn(usize),
) -> std::result::Result<Aggregate, Problems> {
    let mut problems = Problems::default();
    if files.is_empty() {
        problems.general("no files given");
        return Err(problems);
    }
    let mut sorted: Vec<&PathBuf> = files.iter().collect();
    sorted.sort();
    for pair in sorted.windows(2) {
        if pair[0] == pair[1] {
            problems.file(pair[0], "listed more than once");
        }
    }
    sorted.dedup();
    let mut inputs = Vec::with_capacity(sorted.len());
    for (i, path) in sorted.into_iter().enumerate() {
        match Input::read(path, allow) {
            Ok(input) => inputs.push(input),
            Err(e) => problems.file(path, e.to_string()),
        }
        progress(i + 1);
    }
    problems.check()?;
    build_from(inputs, options)
}

fn attr_str<'a>(attrs: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    attrs.get(key).and_then(Value::as_str)
}

fn dims_text(dims: &[String]) -> String {
    format!("({})", dims.join(", "))
}

/// At most three items, then how many more.
fn some_of(items: &[String]) -> String {
    match items.len() {
        0..=3 => items.join(", "),
        n => format!("{} and {} more", items[..3].join(", "), n - 3),
    }
}

/// The time values of one file, in the units of the aggregate.
struct FileTimes {
    values: Vec<f64>,
    units: Option<TimeUnits>,
}

/// Join already opened inputs (sorted by path, as [`build`] does).
pub fn build_from(
    inputs: Vec<Input>,
    options: &Options,
) -> std::result::Result<Aggregate, Problems> {
    let dim = options.concat_dim.as_str();
    let mut problems = Problems::default();
    if inputs.is_empty() {
        problems.general("no files given");
        return Err(problems);
    }

    // The joined coordinate of every file.
    let mut raw_times: Vec<Option<Vec<f64>>> = Vec::with_capacity(inputs.len());
    for input in &inputs {
        let arrays = &input.dataset.arrays;
        let found = match arrays.get(dim) {
            None if arrays.values().any(|a| a.dims.iter().any(|d| d == dim)) => {
                Err(format!("has no coordinate variable {dim}"))
            }
            None => Err(format!("has no dimension {dim}")),
            Some(c) if c.dims.len() != 1 || c.dims[0] != dim => Err(format!(
                "coordinate {dim} has dimensions {}, expected ({dim})",
                dims_text(&c.dims)
            )),
            Some(c) => read_array(c)
                .and_then(|raw| to_f64s(&raw, &c.dtype))
                .map_err(|e| format!("cannot read {dim}: {e}")),
        };
        match found {
            Ok(values) => raw_times.push(Some(values)),
            Err(reason) => {
                problems.file(&input.path, reason);
                raw_times.push(None);
            }
        }
    }
    problems.check()?;

    // Units: the first file's. Converted only where files differ.
    let first = &inputs[0];
    let coord0 = &first.dataset.arrays[dim];
    let units_of = |input: &Input| {
        let attrs = &input.dataset.arrays[dim].attrs;
        (
            attr_str(attrs, "units").map(str::to_string),
            attr_str(attrs, "calendar").map(str::to_string),
        )
    };
    let (units0, calendar0) = units_of(first);
    let same_units = inputs
        .iter()
        .all(|i| units_of(i) == (units0.clone(), calendar0.clone()));
    let parse = |units: &Option<String>,
                 calendar: &Option<String>|
     -> std::result::Result<TimeUnits, String> {
        let calendar = Calendar::parse(calendar.as_deref())?;
        let units = units.as_deref().ok_or("has no units")?;
        TimeUnits::parse(units, calendar)
    };
    let target = units0
        .as_ref()
        .and_then(|_| parse(&units0, &calendar0).ok());
    let mut times: Vec<FileTimes> = Vec::with_capacity(inputs.len());
    for (input, values) in inputs.iter().zip(raw_times) {
        let values = values.unwrap_or_default();
        let (units, calendar) = units_of(input);
        let own = parse(&units, &calendar).ok();
        if same_units {
            times.push(FileTimes { values, units: own });
            continue;
        }
        let (Some(target), Ok(own)) = (&target, parse(&units, &calendar)) else {
            let shown = |u: &Option<String>| u.clone().unwrap_or_else(|| "no units".into());
            problems.file(
                &input.path,
                format!(
                    "{dim} is in {}, {} in {}; these cannot be converted",
                    shown(&units),
                    shown(&units0),
                    first.path.display()
                ),
            );
            continue;
        };
        if own.calendar != target.calendar {
            problems.file(
                &input.path,
                format!(
                    "calendar {}, but {} in {}",
                    own.calendar,
                    target.calendar,
                    first.path.display()
                ),
            );
            continue;
        }
        let converted: Option<Vec<f64>> = values.iter().map(|&v| own.convert(v, target)).collect();
        match converted {
            Some(values) => times.push(FileTimes {
                values,
                units: Some(own),
            }),
            None => problems.file(
                &input.path,
                format!(
                    "{dim} in {} cannot be converted to {} (months and years have no fixed length)",
                    units.unwrap_or_default(),
                    units0.clone().unwrap_or_default()
                ),
            ),
        }
    }
    problems.check()?;
    let show = |v: f64| match &target {
        Some(t) => t.format(v),
        None => format!("{v}"),
    };
    for (input, t) in inputs.iter().zip(&times) {
        if let Some(v) = t.values.iter().find(|v| !v.is_finite()) {
            problems.file(&input.path, format!("{dim} has the value {v}"));
        } else if let Some(w) = t.values.windows(2).find(|w| w[1] <= w[0]) {
            problems.file(
                &input.path,
                format!(
                    "{dim} is not increasing: {} follows {}",
                    show(w[1]),
                    show(w[0])
                ),
            );
        }
    }
    problems.check()?;

    // The joined axis and where each file's steps go.
    let mut axis: Vec<f64> = times
        .iter()
        .flat_map(|t| t.values.iter().copied())
        .collect();
    axis.sort_by(f64::total_cmp);
    axis.dedup();
    let place = |v: f64| axis.binary_search_by(|a| a.total_cmp(&v)).unwrap_or(0) as u64;
    let positions: Vec<Vec<u64>> = times
        .iter()
        .map(|t| t.values.iter().map(|&v| place(v)).collect())
        .collect();

    // Which arrays there are, in the order they are first seen.
    let mut names: Vec<String> = Vec::new();
    let mut holders: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, input) in inputs.iter().enumerate() {
        for name in input.dataset.arrays.keys() {
            let h = holders.entry(name.clone()).or_default();
            if h.is_empty() {
                names.push(name.clone());
            }
            h.push(i);
        }
    }
    let bounds = attr_str(&coord0.attrs, "bounds")
        .or_else(|| attr_str(&coord0.attrs, "climatology"))
        .filter(|b| holders.contains_key(*b))
        .map(str::to_string);
    let convert_bounds = !same_units && bounds.is_some();
    let joined = |name: &str| -> bool {
        let h = holders[name][0];
        inputs[h].dataset.arrays[name].dims.iter().any(|d| d == dim)
    };

    // Every joined variable covers every step exactly once.
    let mut gap_files: HashSet<usize> = HashSet::new();
    for name in &names {
        if name == dim || !joined(name) {
            continue;
        }
        let mut covered: Vec<Option<usize>> = vec![None; axis.len()];
        for &i in &holders[name] {
            for &p in &positions[i] {
                match covered[p as usize] {
                    Some(other) => problems.file(
                        &inputs[i].path,
                        format!(
                            "{name} at {} is also in {}",
                            show(axis[p as usize]),
                            inputs[other].path.display()
                        ),
                    ),
                    None => covered[p as usize] = Some(i),
                }
            }
        }
        let missing: Vec<u64> = (0..axis.len() as u64)
            .filter(|&p| covered[p as usize].is_none())
            .collect();
        if missing.is_empty() {
            continue;
        }
        // Blame the file whose range the gap lies in, if there is one.
        let mut by_file: Vec<(Option<usize>, Vec<String>)> = Vec::new();
        for p in missing {
            let owner = holders[name].iter().copied().find(|&i| {
                let ps = &positions[i];
                !ps.is_empty() && ps[0] < p && p < ps[ps.len() - 1]
            });
            match by_file.iter_mut().find(|(o, _)| *o == owner) {
                Some((_, steps)) => steps.push(show(axis[p as usize])),
                None => by_file.push((owner, vec![show(axis[p as usize])])),
            }
        }
        for (owner, steps) in by_file {
            match owner {
                Some(i) => {
                    gap_files.insert(i);
                    problems.file(
                        &inputs[i].path,
                        format!(
                            "has no {name} for {}, which other files have",
                            some_of(&steps)
                        ),
                    )
                }
                None => problems.general(format!(
                    "no file has {name} for {}, which other files have",
                    some_of(&steps)
                )),
            }
        }
    }
    // Each file's steps are consecutive on the joined axis.
    for (i, ps) in positions.iter().enumerate() {
        if gap_files.contains(&i) {
            continue;
        }
        if let Some(w) = ps.windows(2).find(|w| w[1] != w[0] + 1) {
            problems.file(
                &inputs[i].path,
                format!(
                    "its {dim} steps are not consecutive: {} from another file lies between {} and {}",
                    show(axis[w[0] as usize + 1]),
                    show(axis[w[0] as usize]),
                    show(axis[w[1] as usize])
                ),
            );
        }
    }
    problems.check()?;

    let mut warnings: Vec<String> = Vec::new();
    let mut seen_warnings: HashSet<String> = HashSet::new();
    for input in &inputs {
        for w in &input.dataset.warnings {
            if seen_warnings.insert(w.clone()) {
                warnings.push(format!("{}: {w}", input.path.display()));
            }
        }
    }

    let mut arrays: Vec<ArraySpec> = Vec::new();
    for name in &names {
        let hs = &holders[name];
        let h0 = hs[0];
        let a0 = &inputs[h0].dataset.arrays[name];
        let path0 = &inputs[h0].path;

        if name == dim {
            arrays.push(values_spec(a0, &[axis.clone()], vec![axis.len() as u64]));
            continue;
        }
        if convert_bounds && Some(name) == bounds.as_ref() {
            match joined_bounds(
                name,
                &inputs,
                &times,
                &positions,
                axis.len(),
                target.as_ref(),
            ) {
                Ok((columns, shape)) => arrays.push(values_spec(a0, &columns, shape)),
                Err((i, reason)) => problems.file(&inputs[i].path, reason),
            }
            continue;
        }

        // Metadata every holder must share.
        let is_joined = joined(name);
        let axis_index = a0.dims.iter().position(|d| d == dim);
        let mut attrs = a0.attrs.clone();
        let mut dropped: Vec<String> = Vec::new();
        let mut encoding = a0.source.native_encoding();
        for &i in &hs[1..] {
            let a = &inputs[i].dataset.arrays[name];
            let path = &inputs[i].path;
            if a.dims != a0.dims {
                problems.file(
                    path,
                    format!(
                        "{name} has dimensions {}, but {} in {}",
                        dims_text(&a.dims),
                        dims_text(&a0.dims),
                        path0.display()
                    ),
                );
                continue;
            }
            let other_dims = |shape: &[u64]| -> Vec<u64> {
                shape
                    .iter()
                    .enumerate()
                    .filter(|(d, _)| Some(*d) != axis_index)
                    .map(|(_, s)| *s)
                    .collect()
            };
            if other_dims(&a.shape) != other_dims(&a0.shape) {
                problems.file(
                    path,
                    format!(
                        "{name} has shape {:?}, but {:?} in {}",
                        a.shape,
                        a0.shape,
                        path0.display()
                    ),
                );
            }
            if (a.dtype.kind, a.dtype.size) != (a0.dtype.kind, a0.dtype.size) {
                problems.file(
                    path,
                    format!(
                        "{name} is {}, but {} in {}",
                        a.dtype.zarr_v2(),
                        a0.dtype.zarr_v2(),
                        path0.display()
                    ),
                );
            }
            // In their Zarr form, where NaN equals NaN.
            if a.fill_value.to_json() != a0.fill_value.to_json() {
                problems.file(
                    path,
                    format!(
                        "{name} has fill value {}, but {} in {}",
                        a.fill_value.to_json(),
                        a0.fill_value.to_json(),
                        path0.display()
                    ),
                );
            }
            for key in STRICT_ATTRS {
                if a.attrs.get(*key) != a0.attrs.get(*key) {
                    let shown = |v: Option<&Value>| v.map_or("none".to_string(), Value::to_string);
                    problems.file(
                        path,
                        format!(
                            "{name}: {key} is {}, but {} in {}",
                            shown(a.attrs.get(*key)),
                            shown(a0.attrs.get(*key)),
                            path0.display()
                        ),
                    );
                }
            }
            for (key, value) in &a0.attrs {
                if !STRICT_ATTRS.contains(&key.as_str())
                    && a.attrs.get(key) != Some(value)
                    && attrs.remove(key).is_some()
                {
                    dropped.push(key.clone());
                }
            }
            if is_joined && other_dims(&a.chunks) != other_dims(&a0.chunks) {
                problems.file(
                    path,
                    format!(
                        "{name} is stored in chunks of {:?}, but {:?} in {}",
                        a.chunks,
                        a0.chunks,
                        path0.display()
                    ),
                );
            }
            if a.dtype != a0.dtype
                || !matches!((&encoding, a.source.native_encoding()),
                             (Some(x), Some(y)) if same_decoding(x, &y))
            {
                encoding = None;
            }
            if !is_joined
                && a.shape == a0.shape
                && a.dtype.size * a.shape.iter().product::<u64>() as usize <= COMPARE_LIMIT
            {
                match (read_array(a), read_array(a0)) {
                    (Ok(x), Ok(y)) if x == y => {}
                    (Ok(_), Ok(_)) => problems.file(
                        path,
                        format!("{name} differs from {name} in {}", path0.display()),
                    ),
                    (Err(e), _) => problems.file(path, format!("cannot read {name}: {e}")),
                    (_, Err(e)) => problems.file(path0, format!("cannot read {name}: {e}")),
                }
            }
        }
        if !dropped.is_empty() {
            warnings.push(format!(
                "{name}: dropped attributes that differ between files: {}",
                dropped.join(", ")
            ));
        }
        let mut spec = ArraySpec {
            name: name.clone(),
            dims: a0.dims.clone(),
            shape: a0.shape.clone(),
            chunks: a0.chunks.clone(),
            dtype: a0.dtype.zarr_v2(),
            fill_value: a0.fill_value.to_json(),
            attrs,
            encoding: encoding.as_ref().map(EncodingSpec::from),
            data: DataSpec::File { file: h0 },
        };
        if let Some(k) = axis_index {
            for &i in hs {
                let a = &inputs[i].dataset.arrays[name];
                if a.shape.get(k) != Some(&(positions[i].len() as u64)) {
                    problems.file(
                        &inputs[i].path,
                        format!(
                            "{name} has {} steps along {dim}, but {dim} has {}",
                            a.shape.get(k).copied().unwrap_or(0),
                            positions[i].len()
                        ),
                    );
                }
            }
            // Chunks along the joined axis: the size most files use, so
            // that most chunks pass through unchanged.
            let mut counts: HashMap<u64, usize> = HashMap::new();
            for &i in hs {
                *counts
                    .entry(inputs[i].dataset.arrays[name].chunks[k])
                    .or_default() += 1;
            }
            let chunk = counts
                .into_iter()
                .max_by_key(|&(c, n)| (n, c))
                .map_or(1, |(c, _)| c);
            spec.chunks[k] = chunk.max(1);
            spec.shape[k] = axis.len() as u64;
            let mut files = hs.clone();
            files.sort_by_key(|&i| positions[i].first().copied().unwrap_or(0));
            spec.data = DataSpec::Files { files };
        }
        arrays.push(spec);
    }
    problems.check()?;

    // Global attributes: those all files agree on.
    let mut attrs = first.dataset.attrs.clone();
    attrs.retain(|k, v| inputs.iter().all(|i| i.dataset.attrs.get(k) == Some(v)));

    let files = inputs
        .iter()
        .zip(&positions)
        .map(|(input, ps)| InputFile {
            path: input.path.clone(),
            size: input.size,
            mtime_ns: input.mtime_ns,
            start: ps.first().copied().unwrap_or(0),
            steps: ps.len() as u64,
        })
        .collect();
    Ok(Aggregate {
        format: FORMAT.to_string(),
        version: VERSION,
        concat_dim: dim.to_string(),
        attrs,
        files,
        arrays,
        warnings,
    })
}

/// An array of worked-out values: type and attributes from `like`.
fn values_spec(like: &Array, columns: &[Vec<f64>], shape: Vec<u64>) -> ArraySpec {
    let all: Vec<f64> = columns.iter().flatten().copied().collect();
    let dtype = values_dtype(&all, &like.dtype);
    let mut chunks = shape.clone();
    chunks[0] = shape[0].clamp(1, MAX_AXIS_CHUNK);
    ArraySpec {
        name: like.name.clone(),
        dims: like.dims.clone(),
        shape,
        chunks,
        dtype: dtype.zarr_v2(),
        fill_value: like.fill_value.to_json(),
        attrs: like.attrs.clone(),
        encoding: Some(EncodingSpec::from(&Encoding::raw())),
        data: DataSpec::Values {
            columns: columns.iter().map(|c| runs(c)).collect(),
        },
    }
}

/// Values as columns (one per element of the last dimension) and the shape.
type Columns = (Vec<Vec<f64>>, Vec<u64>);

/// The time bounds of every file in the aggregate's units, as columns.
fn joined_bounds(
    name: &str,
    inputs: &[Input],
    times: &[FileTimes],
    positions: &[Vec<u64>],
    steps: usize,
    target: Option<&TimeUnits>,
) -> std::result::Result<Columns, (usize, String)> {
    let mut columns: Vec<Vec<f64>> = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        let Some(a) = input.dataset.arrays.get(name) else {
            return Err((i, format!("has no {name}, which other files have")));
        };
        let width = match a.shape.as_slice() {
            [n, w] if *n == positions[i].len() as u64 => *w as usize,
            _ => {
                return Err((
                    i,
                    format!("{name} has shape {:?}, expected [steps, n]", a.shape),
                ));
            }
        };
        if columns.is_empty() {
            columns = vec![vec![f64::NAN; steps]; width];
        } else if columns.len() != width {
            return Err((
                i,
                format!("{name} has {width} columns, other files {}", columns.len()),
            ));
        }
        let values = read_array(a)
            .and_then(|raw| to_f64s(&raw, &a.dtype))
            .map_err(|e| (i, format!("cannot read {name}: {e}")))?;
        let (Some(own), Some(target)) = (&times[i].units, target) else {
            return Err((i, format!("cannot convert {name}")));
        };
        for (row, &p) in positions[i].iter().enumerate() {
            for (col, column) in columns.iter_mut().enumerate() {
                let v = values[row * width + col];
                column[p as usize] = own
                    .convert(v, target)
                    .ok_or_else(|| (i, format!("cannot convert {name}")))?;
            }
        }
    }
    let shape = vec![steps as u64, columns.len() as u64];
    Ok((columns, shape))
}

impl Aggregate {
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("aggregates serialize")
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let agg: Aggregate =
            serde_json::from_str(text).map_err(|e| Error::corrupt(format!("aggregate: {e}")))?;
        if agg.format != FORMAT || agg.version != VERSION {
            return Err(Error::unsupported(format!(
                "aggregate format {:?} version {} (this gateway reads {FORMAT:?} version {VERSION})",
                agg.format, agg.version
            )));
        }
        agg.validate()?;
        Ok(agg)
    }

    /// Write to `path` through a temporary file, so readers never see half
    /// a document.
    pub fn write(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, self.to_json())?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn read(path: &Path) -> Result<Self> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// Check the references between the parts of a document read from disk.
    fn validate(&self) -> Result<()> {
        let bad = |what: String| Err(Error::corrupt(format!("aggregate: {what}")));
        for spec in &self.arrays {
            if spec.shape.len() != spec.dims.len() || spec.chunks.len() != spec.dims.len() {
                return bad(format!(
                    "{}: dims, shape and chunks differ in length",
                    spec.name
                ));
            }
            if spec.chunks.contains(&0) {
                return bad(format!("{}: zero chunk size", spec.name));
            }
            match &spec.data {
                DataSpec::Values { columns } => {
                    let rows = spec.shape.first().copied().unwrap_or(1);
                    let width = spec.shape.get(1).copied().unwrap_or(1);
                    if spec.shape.len() > 2
                        || columns.len() as u64 != width
                        || columns
                            .iter()
                            .any(|c| c.iter().map(|r| r.2).sum::<u64>() != rows)
                    {
                        return bad(format!("{}: values do not match the shape", spec.name));
                    }
                }
                DataSpec::File { file } if *file >= self.files.len() => {
                    return bad(format!("{}: no input file {file}", spec.name));
                }
                DataSpec::File { .. } => {}
                DataSpec::Files { files } => {
                    let Some(axis) = spec.dims.iter().position(|d| *d == self.concat_dim) else {
                        return bad(format!("{}: not along {}", spec.name, self.concat_dim));
                    };
                    let mut end = 0;
                    for &f in files {
                        let Some(input) = self.files.get(f) else {
                            return bad(format!("{}: no input file {f}", spec.name));
                        };
                        if input.start < end || input.start + input.steps > spec.shape[axis] {
                            return bad(format!("{}: input files overlap or overrun", spec.name));
                        }
                        end = input.start + input.steps;
                    }
                }
            }
        }
        Ok(())
    }

    /// The aggregate as a dataset reading the input files on disk, which
    /// must be allowed by `allow` and unchanged since building.
    pub fn open(&self, allow: Allow) -> Result<Dataset> {
        self.dataset(Arc::new(FileInputs {
            files: self.files.clone(),
            allow,
        }))
    }

    /// The aggregate as a dataset reading its inputs from `inputs`.
    pub fn dataset(&self, inputs: Arc<dyn Inputs>) -> Result<Dataset> {
        let mut dataset = Dataset {
            format: "aggregate".to_string(),
            attrs: self.attrs.clone(),
            warnings: self.warnings.clone(),
            ..Default::default()
        };
        for spec in &self.arrays {
            let dtype = parse_dtype(&spec.dtype)
                .map_err(|e| Error::corrupt(format!("aggregate: {}: {e}", spec.name)))?;
            let fill_value = parse_fill(Some(&spec.fill_value), &dtype);
            let encoding = spec.encoding.as_ref().map(Encoding::from);
            let source: Arc<dyn ArraySource> = match &spec.data {
                DataSpec::Values { columns } => {
                    let columns: Vec<Vec<f64>> = columns.iter().map(|c| expand(c)).collect();
                    let rows = spec.shape.first().copied().unwrap_or(1) as usize;
                    let values: Vec<f64> = (0..rows)
                        .flat_map(|r| columns.iter().map(move |c| c[r]))
                        .collect();
                    Arc::new(ValuesSource {
                        raw: from_f64s(&values, &dtype),
                        row_bytes: columns.len() * dtype.size,
                        rows_per_chunk: spec.chunks.first().copied().unwrap_or(1) as usize,
                        label: format!("worked out while joining {} files", self.files.len()),
                    })
                }
                DataSpec::File { file } => Arc::new(FileArraySource {
                    inputs: inputs.clone(),
                    file: *file,
                    name: spec.name.clone(),
                    dtype,
                    encoding,
                    label: format!("as in {}", self.files[*file].path.display()),
                }),
                DataSpec::Files { files } => {
                    let axis = spec
                        .dims
                        .iter()
                        .position(|d| *d == self.concat_dim)
                        .unwrap_or(0);
                    let mut parts: Vec<Part> = files
                        .iter()
                        .map(|&f| Part {
                            file: f,
                            start: self.files[f].start,
                            steps: self.files[f].steps,
                        })
                        .collect();
                    parts.sort_by_key(|p| p.start);
                    Arc::new(JoinedSource {
                        inputs: inputs.clone(),
                        name: spec.name.clone(),
                        axis,
                        shape: spec.shape.clone(),
                        chunks: spec.chunks.clone(),
                        dtype,
                        fill: fill_value
                            .to_raw(&dtype)
                            .unwrap_or_else(|| vec![0; dtype.size]),
                        encoding,
                        label: format!(
                            "joined from {} files along {}",
                            parts.len(),
                            self.concat_dim
                        ),
                        parts,
                    })
                }
            };
            dataset.arrays.insert(
                spec.name.clone(),
                Array {
                    name: spec.name.clone(),
                    dims: spec.dims.clone(),
                    shape: spec.shape.clone(),
                    chunks: spec.chunks.clone(),
                    dtype,
                    fill_value,
                    attrs: spec.attrs.clone(),
                    source,
                },
            );
        }
        Ok(dataset)
    }
}

#[cfg(test)]
mod tests;
