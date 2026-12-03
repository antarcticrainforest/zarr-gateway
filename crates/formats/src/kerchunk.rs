//! kerchunk reference stores: a Zarr v2 store whose chunks are byte ranges
//! of other files, or bytes held in the store itself. Two layouts:
//!
//! - one JSON file (kerchunk, VirtualiZarr, gribscan), version 0 or 1, with
//!   `{{name}}` templates in the URLs;
//! - a directory of Parquet files (fsspec's `LazyReferenceMapper`, written
//!   by `kerchunk.df.refs_to_dataframe`): `.zmetadata` with the Zarr metadata
//!   and `record_size`, then `ARRAY/refs.N.parq` with `record_size` chunk
//!   references each, in C order. These are read lazily, one file at a time.
//!
//! Chunks in codecs the gateway knows (zlib, LZ4, zstd, shuffle, none) are
//! served like netCDF chunks. Whole GRIB messages (kerchunk's `grib` codec,
//! gribscan's `gribscan.rawgrib`) are decoded. Arrays in any other codec are
//! left out, with a warning.
//!
//! Only local files are read, and only those [`Allow`] admits: the server
//! admits files under its directories and nothing else, so a reference file
//! cannot be used to read the gateway's own configuration.

use std::collections::HashMap;
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use indexmap::IndexMap;
use moka::sync::Cache;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field as PqField;
use serde_json::{Map, Value};
use zarr_gateway_core::codec::Filter;
use zarr_gateway_core::dtype::{ByteOrder, Kind};
use zarr_gateway_core::{
    Array, ArraySource, Chunk, DType, Dataset, Encoding, Error, FillValue, Result,
};

use crate::Allow;
use crate::file::{FileIdentity, SourceFile};

/// Upper bound for Parquet reference records kept in memory.
const RECORD_CACHE_BYTES: u64 = 256 * 1024 * 1024;

/// Open files kept per reference store.
const OPEN_FILES: u64 = 256;

/// ecCodes' `missingValue` unless a message sets another; gribscan's codec
/// leaves it in place of masked points, so it is used here too.
const ECCODES_MISSING: f64 = 9999.0;

// ---------------------------------------------------------------------------
// References

/// Where the bytes of one chunk are.
#[derive(Clone, Debug)]
enum Ref {
    /// The bytes themselves, held in the reference store.
    Inline(Arc<[u8]>),
    /// `size` bytes at `offset` of a file.
    Range {
        url: Arc<str>,
        offset: u64,
        size: u64,
    },
    /// A whole file.
    Whole(Arc<str>),
}

impl Ref {
    /// Rough memory use, for the record cache.
    fn weight(&self) -> usize {
        match self {
            Ref::Inline(bytes) => 32 + bytes.len(),
            _ => 40,
        }
    }
}

/// The chunk references of one array, by flat (C-order) chunk index.
trait Refs: Send + Sync {
    fn get(&self, flat: u64) -> Result<Option<Ref>>;
    fn describe(&self) -> String;
}

struct JsonRefs(HashMap<u64, Ref>);

impl Refs for JsonRefs {
    fn get(&self, flat: u64) -> Result<Option<Ref>> {
        Ok(self.0.get(&flat).cloned())
    }

    fn describe(&self) -> String {
        format!("{} references", self.0.len())
    }
}

/// Interns URLs: references repeat the same few files many times.
#[derive(Default)]
struct Urls(HashMap<String, Arc<str>>);

impl Urls {
    fn get(&mut self, url: &str) -> Arc<str> {
        if let Some(found) = self.0.get(url) {
            return found.clone();
        }
        let shared: Arc<str> = Arc::from(url);
        self.0.insert(url.to_string(), shared.clone());
        shared
    }
}

// ---------------------------------------------------------------------------
// Referenced files

/// The files references point to, opened on first use once `allow` has
/// admitted them.
struct Files {
    /// Relative URLs are relative to the reference store's directory.
    base: PathBuf,
    allow: Allow,
    open: Cache<Arc<str>, Arc<SourceFile>>,
}

impl Files {
    fn new(base: PathBuf, allow: Allow) -> Arc<Self> {
        Arc::new(Files {
            base,
            allow,
            open: Cache::builder()
                .max_capacity(OPEN_FILES)
                .time_to_idle(Duration::from_secs(120))
                .build(),
        })
    }

    fn read(&self, reference: &Ref) -> Result<Vec<u8>> {
        match reference {
            Ref::Inline(bytes) => Ok(bytes.to_vec()),
            Ref::Range { url, offset, size } => self.file(url)?.read_at(*offset, *size as usize),
            Ref::Whole(url) => {
                let file = self.file(url)?;
                file.read_at(0, file.len() as usize)
            }
        }
    }

    fn file(&self, url: &Arc<str>) -> Result<Arc<SourceFile>> {
        self.open
            .try_get_with(url.clone(), || {
                let path = local_path(url, &self.base)?;
                self.allow
                    .resolve(&path)
                    .and_then(|path| SourceFile::open(&path))
                    .map_err(|e| match e {
                        // Say which file: the reference names it, not the request.
                        Error::Io(io) => Error::Io(std::io::Error::new(
                            io.kind(),
                            format!("{}: {io}", path.display()),
                        )),
                        other => other,
                    })
            })
            .map_err(|e: Arc<Error>| e.duplicate())
    }
}

/// The local path a reference URL names: an absolute path, `file://`, or a
/// path relative to the reference store.
fn local_path(url: &str, base: &Path) -> Result<PathBuf> {
    if let Some(rest) = url.strip_prefix("file://") {
        return Ok(PathBuf::from(
            rest.strip_prefix("localhost").unwrap_or(rest),
        ));
    }
    if let Some((scheme, _)) = url.split_once("://") {
        return Err(Error::unsupported(format!(
            "{scheme}:// references (only local files are read): {url}"
        )));
    }
    let path = Path::new(url);
    Ok(if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    })
}

// ---------------------------------------------------------------------------
// Codecs

/// How the stored bytes of a chunk become data.
#[derive(Clone, Debug)]
enum Decode {
    /// A Zarr v2 chunk in this encoding, which the gateway can pass on.
    Zarr(Encoding),
    /// One GRIB2 message per chunk; points the bitmap masks become `missing`.
    Grib { missing: f64 },
}

fn codec_id(codec: &Value) -> &str {
    codec.get("id").and_then(Value::as_str).unwrap_or("?")
}

/// The decoding for an array's `filters` and `compressor`, or why the
/// gateway cannot serve it.
fn decode_for(zarray: &Map<String, Value>) -> std::result::Result<Decode, String> {
    let mut codecs: Vec<&Value> = zarray
        .get("filters")
        .and_then(Value::as_array)
        .map(|f| f.iter().collect())
        .unwrap_or_default();
    if let Some(c) = zarray.get("compressor").filter(|c| !c.is_null()) {
        codecs.push(c);
    }
    if let Some(grib) = codecs
        .iter()
        .find(|c| matches!(codec_id(c), "grib" | "gribscan.rawgrib"))
    {
        if codecs.len() != 1 {
            return Err("GRIB codec combined with other codecs".into());
        }
        return match codec_id(grib) {
            "grib" => match grib.get("var").and_then(Value::as_str) {
                Some(var @ ("latitude" | "longitude")) => Err(format!(
                    "GRIB {var} references (coordinates computed by ecCodes) are not supported"
                )),
                _ => Ok(Decode::Grib { missing: f64::NAN }),
            },
            _ => Ok(Decode::Grib {
                missing: ECCODES_MISSING,
            }),
        };
    }
    // Byte shuffles, then at most one compressor, as Zarr v2 would write
    // them. kerchunk puts HDF5's deflate among the filters; that is the same.
    let mut encoding = Encoding::default();
    for (i, codec) in codecs.iter().enumerate() {
        let last = i + 1 == codecs.len();
        let level = codec.get("level").and_then(Value::as_i64);
        match codec_id(codec) {
            "shuffle" if encoding.compressor.is_none() => {
                let size = codec
                    .get("elementsize")
                    .and_then(Value::as_u64)
                    .unwrap_or(4) as usize;
                if size > 1 {
                    encoding.filters.push(Filter::Shuffle { elementsize: size });
                }
            }
            "zlib" if last => {
                encoding.compressor = Some(Filter::Deflate {
                    level: level.unwrap_or(1).clamp(0, 9) as u32,
                })
            }
            "lz4" if last => encoding.compressor = Some(Filter::Lz4),
            "zstd" if last => {
                encoding.compressor = Some(Filter::Zstd {
                    level: level.unwrap_or(1) as i32,
                })
            }
            id => {
                return Err(format!(
                    "codec {id} is not supported (supported: zlib, lz4, zstd, shuffle, grib)"
                ));
            }
        }
    }
    Ok(Decode::Zarr(encoding))
}

// ---------------------------------------------------------------------------
// Zarr metadata

pub(crate) fn parse_dtype(text: &str) -> std::result::Result<DType, String> {
    let unsupported = || format!("dtype {text} is not supported");
    let (order, rest) = match text.chars().next() {
        Some('<') => (ByteOrder::Little, &text[1..]),
        Some('>') => (ByteOrder::Big, &text[1..]),
        Some('|') => (ByteOrder::NotApplicable, &text[1..]),
        Some('=') => (ByteOrder::native(), &text[1..]),
        _ => (ByteOrder::native(), text),
    };
    if rest.len() < 2 || !rest.is_char_boundary(1) {
        return Err(unsupported());
    }
    let (code, size) = rest.split_at(1);
    let size: usize = size.parse().map_err(|_| unsupported())?;
    let kind = match (code, size) {
        ("i", 1 | 2 | 4 | 8) => Kind::Int,
        ("u", 1 | 2 | 4 | 8) => Kind::UInt,
        ("f", 4 | 8) => Kind::Float,
        ("b", 1) => Kind::Bool,
        ("S", 1) => Kind::Char,
        _ => return Err(unsupported()),
    };
    Ok(DType::new(kind, size, order))
}

pub(crate) fn parse_fill(value: Option<&Value>, dtype: &DType) -> FillValue {
    match value {
        None | Some(Value::Null) => FillValue::Null,
        Some(Value::Bool(b)) => FillValue::Bool(*b),
        Some(Value::String(s)) => match s.as_str() {
            "NaN" => FillValue::Float(f64::NAN),
            "Infinity" => FillValue::Float(f64::INFINITY),
            "-Infinity" => FillValue::Float(f64::NEG_INFINITY),
            other if dtype.kind == Kind::Char => BASE64
                .decode(other)
                .map(FillValue::Bytes)
                .unwrap_or(FillValue::Null),
            _ => FillValue::Null,
        },
        Some(Value::Number(n)) => match dtype.kind {
            Kind::Float => n.as_f64().map_or(FillValue::Null, FillValue::Float),
            Kind::Int | Kind::UInt => match (n.as_i64(), n.as_u64(), n.as_f64()) {
                (_, Some(u), _) if dtype.kind == Kind::UInt => FillValue::UInt(u),
                (Some(i), _, _) => FillValue::Int(i),
                (_, _, Some(f)) if f.fract() == 0.0 => FillValue::Int(f as i64),
                _ => FillValue::Null,
            },
            Kind::Bool => FillValue::Bool(n.as_f64() != Some(0.0)),
            Kind::Char => FillValue::Null,
        },
        Some(_) => FillValue::Null,
    }
}

/// `.zarray` and `.zattrs` of one array.
#[derive(Default)]
struct ArrayMeta {
    zarray: Map<String, Value>,
    zattrs: Map<String, Value>,
}

/// One array, ready but for its references.
struct Layout {
    shape: Vec<u64>,
    chunks: Vec<u64>,
    dtype: DType,
    fill: FillValue,
    dims: Vec<String>,
    attrs: Map<String, Value>,
    decode: Decode,
    separator: char,
}

impl Layout {
    fn grid(&self) -> Vec<u64> {
        self.shape
            .iter()
            .zip(&self.chunks)
            .map(|(s, c)| s.div_ceil(*c))
            .collect()
    }

    /// The flat index of a chunk key such as `0.3.1` (or `0/3/1`).
    fn flat_index(&self, key: &str, grid: &[u64]) -> Option<u64> {
        if grid.is_empty() {
            return (key == "0").then_some(0);
        }
        let mut flat = 0u64;
        let mut parts = 0;
        for part in key.split(self.separator) {
            let n = *grid.get(parts)?;
            let i: u64 = part.parse().ok()?;
            if i >= n {
                return None;
            }
            flat = flat * n + i;
            parts += 1;
        }
        (parts == grid.len()).then_some(flat)
    }
}

fn u64_list(value: Option<&Value>) -> Option<Vec<u64>> {
    value?.as_array()?.iter().map(Value::as_u64).collect()
}

fn layout(name: &str, meta: &ArrayMeta) -> std::result::Result<Layout, String> {
    let z = &meta.zarray;
    if z.get("zarr_format").and_then(Value::as_u64).unwrap_or(2) != 2 {
        return Err("not Zarr v2 metadata".into());
    }
    if z.get("order").and_then(Value::as_str).unwrap_or("C") != "C" {
        return Err("Fortran-ordered chunks are not supported".into());
    }
    let shape = u64_list(z.get("shape")).ok_or("bad shape")?;
    let chunks = u64_list(z.get("chunks")).ok_or("bad chunks")?;
    if chunks.len() != shape.len() || chunks.contains(&0) {
        return Err("chunks do not match the shape".into());
    }
    let dtype = parse_dtype(z.get("dtype").and_then(Value::as_str).unwrap_or("?"))?;
    let decode = decode_for(z)?;
    if matches!(decode, Decode::Grib { .. }) && dtype.kind != Kind::Float {
        return Err("GRIB references need a float dtype".into());
    }
    let separator = match z.get("dimension_separator").and_then(Value::as_str) {
        Some("/") => '/',
        _ => '.',
    };
    let mut attrs = meta.zattrs.clone();
    let dims = match attrs.shift_remove("_ARRAY_DIMENSIONS") {
        Some(Value::Array(names)) if names.len() == shape.len() => names
            .iter()
            .map(|n| n.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or("bad _ARRAY_DIMENSIONS")?,
        _ => (0..shape.len())
            .map(|i| format!("{name}_dim_{i}"))
            .collect(),
    };
    Ok(Layout {
        fill: parse_fill(z.get("fill_value"), &dtype),
        shape,
        chunks,
        dtype,
        dims,
        attrs,
        decode,
        separator,
    })
}

/// A metadata document: JSON text (as kerchunk stores it), base64, or an
/// object (as the Parquet layout stores it).
fn metadata_doc(value: &Value) -> Option<Map<String, Value>> {
    match value {
        Value::Object(map) => Some(map.clone()),
        Value::String(text) => {
            let bytes = match text.strip_prefix("base64:") {
                Some(b64) => BASE64.decode(b64).ok()?,
                None => text.as_bytes().to_vec(),
            };
            match serde_json::from_slice(&bytes).ok()? {
                Value::Object(map) => Some(map),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The group attributes and the root arrays' metadata, from the store's
/// metadata keys. Nested groups are left out with a warning.
fn collect_metadata<'a>(
    keys: impl Iterator<Item = (&'a String, &'a Value)>,
    warnings: &mut Vec<String>,
) -> (Map<String, Value>, IndexMap<String, ArrayMeta>) {
    let mut group_attrs = Map::new();
    let mut arrays: IndexMap<String, ArrayMeta> = IndexMap::new();
    let mut nested: Vec<String> = Vec::new();
    for (key, value) in keys {
        let (dir, leaf) = key.rsplit_once('/').unwrap_or(("", key.as_str()));
        if !matches!(leaf, ".zarray" | ".zattrs" | ".zgroup") {
            continue;
        }
        if dir.contains('/') || (!dir.is_empty() && leaf == ".zgroup") {
            let group = dir.split('/').next().unwrap_or(dir).to_string();
            if !nested.contains(&group) {
                nested.push(group);
            }
            continue;
        }
        let Some(doc) = metadata_doc(value) else {
            warnings.push(format!("{key}: not a JSON object, ignored"));
            continue;
        };
        match (dir, leaf) {
            ("", ".zattrs") => group_attrs = doc,
            ("", _) => {}
            (name, ".zarray") => arrays.entry(name.to_string()).or_default().zarray = doc,
            (name, _) => arrays.entry(name.to_string()).or_default().zattrs = doc,
        }
    }
    for group in nested {
        warnings.push(format!("{group}/: nested group, not served"));
    }
    // Attributes without an array are no array.
    arrays.retain(|_, meta| !meta.zarray.is_empty());
    (group_attrs, arrays)
}

// ---------------------------------------------------------------------------
// Arrays

struct RefSource {
    refs: Arc<dyn Refs>,
    files: Arc<Files>,
    grid: Vec<u64>,
    decode: Decode,
    dtype: DType,
    chunk_len: usize,
}

impl RefSource {
    fn grib_chunk(&self, message: &[u8], missing: f64) -> Result<Vec<u8>> {
        let values = crate::grib2::decode_message(message)?;
        if values.len() != self.chunk_len {
            return Err(Error::corrupt(format!(
                "GRIB message holds {} values, the chunk {}",
                values.len(),
                self.chunk_len
            )));
        }
        let big = self.dtype.order == ByteOrder::Big;
        let mut out = Vec::with_capacity(self.chunk_len * self.dtype.size);
        for v in values {
            let v = if v.is_nan() { missing } else { v as f64 };
            match (self.dtype.size, big) {
                (4, false) => out.extend((v as f32).to_le_bytes()),
                (4, true) => out.extend((v as f32).to_be_bytes()),
                (_, false) => out.extend(v.to_le_bytes()),
                (_, true) => out.extend(v.to_be_bytes()),
            }
        }
        Ok(out)
    }
}

impl ArraySource for RefSource {
    fn native_encoding(&self) -> Option<Encoding> {
        match &self.decode {
            Decode::Zarr(encoding) => Some(encoding.clone()),
            Decode::Grib { .. } => None,
        }
    }

    fn fetch(&self, idx: &[u64], prefer_native: bool) -> Result<Chunk> {
        let flat = idx.iter().zip(&self.grid).fold(0u64, |f, (i, n)| f * n + i);
        let Some(reference) = self.refs.get(flat)? else {
            return Ok(Chunk::Missing);
        };
        let bytes = self.files.read(&reference)?;
        match &self.decode {
            Decode::Zarr(_) if prefer_native => Ok(Chunk::Native(bytes)),
            Decode::Zarr(encoding) => Ok(Chunk::Raw(encoding.decode(bytes)?)),
            Decode::Grib { missing } => Ok(Chunk::Raw(self.grib_chunk(&bytes, *missing)?)),
        }
    }

    fn describe(&self) -> String {
        match &self.decode {
            Decode::Zarr(encoding) => {
                format!("{}, {}", self.refs.describe(), encoding.describe())
            }
            Decode::Grib { .. } => {
                format!("{}, GRIB messages decoded on demand", self.refs.describe())
            }
        }
    }
}

/// Assemble the dataset; `refs` gives each array's references.
fn build(
    format: &str,
    group_attrs: Map<String, Value>,
    metas: IndexMap<String, ArrayMeta>,
    files: Arc<Files>,
    mut warnings: Vec<String>,
    mut refs: impl FnMut(&str, &Layout, &[u64]) -> Arc<dyn Refs>,
) -> Dataset {
    let mut dataset = Dataset {
        format: format.to_string(),
        attrs: group_attrs,
        ..Dataset::default()
    };
    for (name, meta) in &metas {
        let layout = match layout(name, meta) {
            Ok(layout) => layout,
            Err(why) => {
                warnings.push(format!("{name}: skipped, {why}"));
                continue;
            }
        };
        let grid = layout.grid();
        let source = RefSource {
            refs: refs(name, &layout, &grid),
            files: files.clone(),
            chunk_len: layout.chunks.iter().product::<u64>() as usize,
            grid,
            decode: layout.decode.clone(),
            dtype: layout.dtype,
        };
        dataset.arrays.insert(
            name.clone(),
            Array {
                name: name.clone(),
                dims: layout.dims,
                shape: layout.shape,
                chunks: layout.chunks,
                dtype: layout.dtype,
                fill_value: layout.fill,
                attrs: layout.attrs,
                source: Arc::new(source),
            },
        );
    }
    dataset.warnings = warnings;
    dataset
}

fn base_dir(path: &Path) -> PathBuf {
    path.parent().map(Path::to_path_buf).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// JSON

/// Open a kerchunk JSON reference file.
pub fn open_json(path: &Path, allow: &Allow) -> Result<Dataset> {
    let not_refs = |why: &str| {
        Error::unsupported(format!(
            "{}: not a kerchunk reference file ({why})",
            path.display()
        ))
    };
    let doc: Value =
        serde_json::from_slice(&std::fs::read(path)?).map_err(|e| not_refs(&e.to_string()))?;
    let Value::Object(mut doc) = doc else {
        return Err(not_refs("not a JSON object"));
    };
    let mut warnings = Vec::new();
    let mut templates: Vec<(String, String)> = Vec::new();
    let refs = if doc.contains_key("refs") {
        if doc
            .get("gen")
            .and_then(Value::as_array)
            .is_some_and(|g| !g.is_empty())
        {
            warnings.push(
                "kerchunk `gen` entries are not supported; the chunks they describe read as \
                 missing"
                    .into(),
            );
        }
        if let Some(Value::Object(t)) = doc.get("templates") {
            templates = t
                .iter()
                .filter_map(|(k, v)| Some((format!("{{{{{k}}}}}"), v.as_str()?.to_string())))
                .collect();
        }
        match doc.remove("refs") {
            Some(Value::Object(refs)) => refs,
            _ => return Err(not_refs("refs is not an object")),
        }
    } else {
        doc
    };
    if !refs.contains_key(".zgroup") && !refs.keys().any(|k| k.ends_with("/.zarray")) {
        return Err(not_refs("no Zarr metadata"));
    }
    let (group_attrs, metas) = collect_metadata(refs.iter(), &mut warnings);

    // Chunk references, sorted by array.
    let mut by_array: HashMap<String, HashMap<u64, Ref>> = HashMap::new();
    let layouts: HashMap<&str, (Layout, Vec<u64>)> = metas
        .iter()
        .filter_map(|(name, meta)| {
            let layout = layout(name, meta).ok()?;
            let grid = layout.grid();
            Some((name.as_str(), (layout, grid)))
        })
        .collect();
    let mut urls = Urls::default();
    let mut stray = 0usize;
    for (key, value) in &refs {
        let Some((name, chunk_key)) = key.split_once('/') else {
            continue;
        };
        if chunk_key
            .rsplit('/')
            .next()
            .is_some_and(|l| l.starts_with('.'))
        {
            continue;
        }
        let Some((layout, grid)) = layouts.get(name) else {
            continue;
        };
        let Some(flat) = layout.flat_index(chunk_key, grid) else {
            stray += 1;
            continue;
        };
        let reference = match value {
            Value::String(text) => match text.strip_prefix("base64:") {
                Some(b64) => match BASE64.decode(b64) {
                    Ok(bytes) => Ref::Inline(bytes.into()),
                    Err(_) => {
                        stray += 1;
                        continue;
                    }
                },
                None => Ref::Inline(text.as_bytes().into()),
            },
            Value::Array(parts) => {
                let Some(mut url) = parts.first().and_then(Value::as_str).map(str::to_string)
                else {
                    stray += 1;
                    continue;
                };
                if url.contains("{{") {
                    for (pattern, value) in &templates {
                        url = url.replace(pattern, value);
                    }
                }
                let url = urls.get(&url);
                match (
                    parts.get(1).and_then(Value::as_u64),
                    parts.get(2).and_then(Value::as_u64),
                ) {
                    (Some(offset), Some(size)) if parts.len() == 3 => {
                        Ref::Range { url, offset, size }
                    }
                    _ if parts.len() == 1 => Ref::Whole(url),
                    _ => {
                        stray += 1;
                        continue;
                    }
                }
            }
            _ => {
                stray += 1;
                continue;
            }
        };
        by_array
            .entry(name.to_string())
            .or_default()
            .insert(flat, reference);
    }
    if stray > 0 {
        warnings.push(format!(
            "{stray} references outside the chunk grids or malformed, ignored"
        ));
    }
    let files = Files::new(base_dir(path), allow.clone());
    Ok(build(
        "kerchunk json",
        group_attrs,
        metas,
        files,
        warnings,
        |name, _, _| Arc::new(JsonRefs(by_array.remove(name).unwrap_or_default())),
    ))
}

// ---------------------------------------------------------------------------
// Parquet

/// Whether `dir` looks like fsspec's Parquet reference layout.
pub fn is_parquet_store(dir: &Path) -> bool {
    let Ok(text) = std::fs::read(dir.join(".zmetadata")) else {
        return false;
    };
    serde_json::from_slice::<Value>(&text).is_ok_and(|doc| {
        doc.get("record_size").is_some_and(Value::is_u64) && doc.get("metadata").is_some()
    })
}

/// Parsed reference records: `record_size` references, `None` for missing
/// chunks. Keyed by store, array and file number.
type Records = Arc<Vec<Option<Ref>>>;
type RecordKey = (FileIdentity, Arc<str>, u64);

fn record_cache() -> &'static Cache<RecordKey, Records> {
    static CACHE: OnceLock<Cache<RecordKey, Records>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Cache::builder()
            .max_capacity(RECORD_CACHE_BYTES)
            .weigher(|_k, records: &Records| {
                let bytes: usize = records
                    .iter()
                    .map(|r| r.as_ref().map_or(8, Ref::weight))
                    .sum();
                bytes.min(u32::MAX as usize) as u32
            })
            .time_to_idle(Duration::from_secs(600))
            .build()
    })
}

struct ParquetRefs {
    dir: PathBuf,
    identity: FileIdentity,
    name: Arc<str>,
    record_size: u64,
    num_chunks: u64,
}

impl Refs for ParquetRefs {
    fn get(&self, flat: u64) -> Result<Option<Ref>> {
        if flat >= self.num_chunks {
            return Ok(None);
        }
        let number = flat / self.record_size;
        let row = (flat % self.record_size) as usize;
        let records = record_cache()
            .try_get_with((self.identity, self.name.clone(), number), || {
                load_records(&self.dir.join(format!("refs.{number}.parq")))
            })
            .map_err(|e: Arc<Error>| e.duplicate())?;
        Ok(records.get(row).cloned().flatten())
    }

    fn describe(&self) -> String {
        format!(
            "Parquet references ({} per file), read on demand",
            self.record_size
        )
    }
}

/// Read one `refs.N.parq`: columns `path`, `offset`, `size` and `raw`.
/// A file that does not exist holds no references.
fn load_records(path: &Path) -> Result<Records> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Arc::new(Vec::new())),
        Err(e) => return Err(e.into()),
    };
    let bad = |e: parquet::errors::ParquetError| Error::corrupt(format!("{}: {e}", path.display()));
    let reader = SerializedFileReader::new(file).map_err(bad)?;
    let rows = reader.metadata().file_metadata().num_rows().max(0) as usize;
    let mut out = Vec::with_capacity(rows);
    let mut urls = Urls::default();
    for row in reader.get_row_iter(None).map_err(bad)? {
        let row = row.map_err(bad)?;
        let mut url: Option<Arc<str>> = None;
        let mut raw: Option<Arc<[u8]>> = None;
        let (mut offset, mut size) = (0u64, 0u64);
        for (column, field) in row.get_column_iter() {
            match (column.as_str(), field) {
                ("path", PqField::Str(s)) => url = Some(urls.get(s)),
                ("path", PqField::Bytes(b)) => {
                    url = std::str::from_utf8(b.data()).ok().map(|s| urls.get(s))
                }
                ("offset", PqField::Long(v)) => offset = (*v).max(0) as u64,
                ("offset", PqField::Int(v)) => offset = (*v).max(0) as u64,
                ("size", PqField::Long(v)) => size = (*v).max(0) as u64,
                ("size", PqField::Int(v)) => size = (*v).max(0) as u64,
                ("raw", PqField::Bytes(b)) => raw = Some(b.data().into()),
                ("raw", PqField::Str(s)) => raw = Some(s.as_bytes().into()),
                _ => {}
            }
        }
        out.push(match (raw, url) {
            (Some(bytes), _) => Some(Ref::Inline(bytes)),
            // fsspec writes a whole-file reference as offset 0, size 0.
            (None, Some(url)) if offset == 0 && size == 0 => Some(Ref::Whole(url)),
            (None, Some(url)) => Some(Ref::Range { url, offset, size }),
            (None, None) => None,
        });
    }
    Ok(Arc::new(out))
}

/// Open a directory of Parquet references.
pub fn open_parquet(dir: &Path, allow: &Allow) -> Result<Dataset> {
    let zmetadata = dir.join(".zmetadata");
    let doc: Value = serde_json::from_slice(&std::fs::read(&zmetadata)?)
        .map_err(|e| Error::corrupt(format!("{}: {e}", zmetadata.display())))?;
    let record_size = doc
        .get("record_size")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0)
        .ok_or_else(|| Error::corrupt(format!("{}: no record_size", zmetadata.display())))?;
    let Some(Value::Object(metadata)) = doc.get("metadata") else {
        return Err(Error::corrupt(format!(
            "{}: no metadata",
            zmetadata.display()
        )));
    };
    let identity = FileIdentity::of(&zmetadata)?;
    let mut warnings = Vec::new();
    let (group_attrs, metas) = collect_metadata(metadata.iter(), &mut warnings);
    // Relative URLs are relative to the directory holding the store.
    let files = Files::new(base_dir(dir), allow.clone());
    Ok(build(
        "kerchunk parquet",
        group_attrs,
        metas,
        files,
        warnings,
        |name, _, grid| {
            Arc::new(ParquetRefs {
                dir: dir.join(name),
                identity,
                name: Arc::from(name),
                record_size,
                num_chunks: grid.iter().product(),
            })
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn zarray(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn codecs_map_to_encodings() {
        // kerchunk keeps HDF5's deflate among the filters.
        let d = decode_for(&zarray(json!({
            "compressor": null,
            "filters": [{"id": "shuffle", "elementsize": 4}, {"id": "zlib", "level": 4}],
        })))
        .unwrap();
        let Decode::Zarr(e) = d else { panic!() };
        assert_eq!(e.filters, vec![Filter::Shuffle { elementsize: 4 }]);
        assert_eq!(e.compressor, Some(Filter::Deflate { level: 4 }));

        let Decode::Zarr(e) = decode_for(&zarray(json!({"compressor": null}))).unwrap() else {
            panic!()
        };
        assert_eq!(e, Encoding::default());

        assert!(matches!(
            decode_for(&zarray(json!({"filters": [{"id": "grib", "var": "t2m"}]}))).unwrap(),
            Decode::Grib { missing } if missing.is_nan()
        ));
        assert!(matches!(
            decode_for(&zarray(json!({"compressor": {"id": "gribscan.rawgrib"}}))).unwrap(),
            Decode::Grib { missing } if missing == ECCODES_MISSING
        ));
        for unsupported in [
            json!({"compressor": {"id": "blosc", "cname": "lz4"}}),
            json!({"filters": [{"id": "fixedscaleoffset"}], "compressor": {"id": "zlib"}}),
            json!({"filters": [{"id": "zlib"}, {"id": "shuffle"}]}),
            json!({"filters": [{"id": "grib", "var": "latitude"}]}),
        ] {
            assert!(
                decode_for(&zarray(unsupported.clone())).is_err(),
                "{unsupported}"
            );
        }
    }

    #[test]
    fn dtypes_and_fill_values() {
        assert_eq!(parse_dtype("<f4").unwrap(), DType::f4_le());
        assert_eq!(parse_dtype(">i2").unwrap().order, ByteOrder::Big);
        assert_eq!(parse_dtype("|u1").unwrap().kind, Kind::UInt);
        for bad in ["<M8[ns]", "|O", "<U10", "<c8", "<f2", ""] {
            assert!(parse_dtype(bad).is_err(), "{bad}");
        }
        let f4 = DType::f4_le();
        assert!(matches!(parse_fill(Some(&json!("NaN")), &f4), FillValue::Float(v) if v.is_nan()));
        assert_eq!(
            parse_fill(Some(&json!(-999)), &f4),
            FillValue::Float(-999.0)
        );
        assert_eq!(
            parse_fill(Some(&json!(-999.0)), &DType::i8_le()),
            FillValue::Int(-999)
        );
        assert_eq!(parse_fill(None, &f4), FillValue::Null);
    }

    #[test]
    fn chunk_keys_and_urls() {
        let meta = ArrayMeta {
            zarray: zarray(json!({"shape": [4, 10], "chunks": [1, 5], "dtype": "<f4"})),
            zattrs: zarray(json!({"_ARRAY_DIMENSIONS": ["time", "x"], "units": "K"})),
        };
        let l = layout("tas", &meta).unwrap();
        assert_eq!(l.dims, ["time", "x"]);
        assert!(!l.attrs.contains_key("_ARRAY_DIMENSIONS"));
        let grid = l.grid();
        assert_eq!(grid, [4, 2]);
        assert_eq!(l.flat_index("3.1", &grid), Some(7));
        assert_eq!(l.flat_index("4.0", &grid), None);
        assert_eq!(l.flat_index("1", &grid), None);
        assert_eq!(l.flat_index("1.0.0", &grid), None);

        let base = Path::new("/refs");
        assert_eq!(
            local_path("file:///data/a.nc", base).unwrap(),
            Path::new("/data/a.nc")
        );
        assert_eq!(
            local_path("/data/a.nc", base).unwrap(),
            Path::new("/data/a.nc")
        );
        assert_eq!(local_path("a.nc", base).unwrap(), Path::new("/refs/a.nc"));
        assert!(matches!(
            local_path("s3://bucket/a.nc", base),
            Err(Error::Unsupported(_))
        ));
    }
}
