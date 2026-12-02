//! Zarr v2 rendering of a virtual dataset for a given client profile.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::str::FromStr;

use serde_json::{Map, Value, json};

use crate::codec::{Codec, Encoding, Filter};
use crate::dtype::{ByteOrder, DType, Kind, byteswap_in_place};
use crate::error::{Error, Result};
use crate::model::{Array, Chunk, Dataset};

/// How chunks are encoded when they are not passed through as stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EncodingOptions {
    /// Compressor for the python profile; zarr-python and xarray read all
    /// of them through numcodecs. The browser profile always uses zlib,
    /// which every Zarr reader in browsers supports.
    pub python: Codec,
    /// What the python profile does with uncompressed data.
    pub python_raw: RawPolicy,
    /// What the python profile does with data stored compressed.
    pub python_native: NativePolicy,
}

/// What to do with data the file stores compressed (zlib, shuffle) for
/// python clients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NativePolicy {
    /// Send the stored chunks untouched; the client decompresses zlib.
    #[default]
    PassThrough,
    /// Decompress on the server and compress with the python codec, so the
    /// client gets LZ4 or zstd, which it decompresses several times faster.
    /// Costs server CPU; pays off when the server has cores to spare. With
    /// `python = zlib` there is nothing to gain and chunks pass through.
    Reencode,
}

impl NativePolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            NativePolicy::PassThrough => "pass-through",
            NativePolicy::Reencode => "reencode",
        }
    }
}

impl fmt::Display for NativePolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for NativePolicy {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pass-through" | "passthrough" => Ok(NativePolicy::PassThrough),
            "reencode" | "re-encode" => Ok(NativePolicy::Reencode),
            other => Err(Error::other(format!(
                "unknown native policy {other:?}; use pass-through or reencode"
            ))),
        }
    }
}

/// What to do with data stored without compression (netCDF3, contiguous or
/// unfiltered HDF5) for python clients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RawPolicy {
    /// Shuffle and compress with the python codec: fewer bytes on the wire
    /// for about a millisecond of LZ4 per MB on the server.
    #[default]
    Compress,
    /// Send the bytes as stored, byte order included: fastest when client
    /// and gateway share a fast network.
    PassThrough,
}

impl RawPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            RawPolicy::Compress => "compress",
            RawPolicy::PassThrough => "pass-through",
        }
    }
}

impl fmt::Display for RawPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RawPolicy {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "compress" => Ok(RawPolicy::Compress),
            "pass-through" | "passthrough" => Ok(RawPolicy::PassThrough),
            other => Err(Error::other(format!(
                "unknown raw policy {other:?}; use compress or pass-through"
            ))),
        }
    }
}

/// What kind of client a link is meant for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Profile {
    /// zarr-python / xarray: understands shuffle and any byte order, so as
    /// much as possible is passed through untouched.
    Python,
    /// Browser clients such as gridlook: zlib only, little-endian, and raw
    /// data compressed because browsers are usually bandwidth-bound.
    Browser,
}

impl Profile {
    pub const ALL: [Profile; 2] = [Profile::Python, Profile::Browser];

    pub fn as_str(&self) -> &'static str {
        match self {
            Profile::Python => "python",
            Profile::Browser => "browser",
        }
    }

    /// Decide how `array` is served to this kind of client.
    pub fn plan(&self, array: &Array, options: &EncodingOptions) -> ServedArray {
        let native = array.source.native_encoding();
        match self {
            Profile::Python => match native {
                // Uncompressed: compressed on the way out, byte order kept.
                Some(encoding)
                    if encoding.is_raw() && options.python_raw == RawPolicy::Compress =>
                {
                    ServedArray {
                        encoding: options.python.encoding(shuffle_size(&array.dtype)),
                        dtype: array.dtype,
                        mode: Mode::Compress,
                    }
                }
                // Stored compressed: re-encoded with the python codec if asked
                // to and if that codec is not zlib anyway.
                Some(encoding)
                    if !encoding.is_raw()
                        && options.python_native == NativePolicy::Reencode
                        && options.python != Codec::Zlib =>
                {
                    ServedArray {
                        encoding: options.python.encoding(shuffle_size(&array.dtype)),
                        dtype: array.dtype,
                        mode: Mode::Transcode,
                    }
                }
                Some(encoding) => ServedArray {
                    encoding,
                    dtype: array.dtype,
                    mode: Mode::PassThrough,
                },
                None => ServedArray {
                    encoding: options.python.encoding(shuffle_size(&array.dtype)),
                    dtype: array.dtype,
                    mode: Mode::Transcode,
                },
            },
            Profile::Browser => {
                // Browsers are usually bandwidth-bound, so raw bytes get
                // compressed rather than passed through.
                let browser_safe = |e: &Encoding| {
                    e.filters.is_empty() && matches!(e.compressor, Some(Filter::Deflate { .. }))
                };
                match native {
                    Some(encoding)
                        if browser_safe(&encoding) && array.dtype.order != ByteOrder::Big =>
                    {
                        ServedArray {
                            encoding,
                            dtype: array.dtype,
                            mode: Mode::PassThrough,
                        }
                    }
                    _ => ServedArray {
                        encoding: Codec::Zlib.encoding(None),
                        dtype: array.dtype.to_little(),
                        mode: Mode::Transcode,
                    },
                }
            }
        }
    }
}

/// Element size to byte-shuffle by before compressing, if that helps.
fn shuffle_size(dtype: &DType) -> Option<usize> {
    (dtype.size > 1 && dtype.kind != Kind::Char).then_some(dtype.size)
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Profile {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "python" => Ok(Profile::Python),
            "browser" => Ok(Profile::Browser),
            other => Err(Error::other(format!("unknown profile {other:?}"))),
        }
    }
}

/// Whether chunks are passed through, compressed, or decoded and re-encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Stored bytes, untouched.
    PassThrough,
    /// Stored uncompressed; compressed on the way out.
    Compress,
    /// Decoded and re-encoded.
    Transcode,
}

impl Mode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Mode::PassThrough => "pass-through",
            Mode::Compress => "compress",
            Mode::Transcode => "transcode",
        }
    }
}

/// How one array is served: advertised encoding and dtype, and the mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedArray {
    pub encoding: Encoding,
    pub dtype: DType,
    pub mode: Mode,
}

/// All Zarr v2 metadata documents of a dataset for one profile.
pub struct ZarrView {
    pub profile: Profile,
    /// Metadata keys (".zgroup", "var/.zarray", ...) and their JSON documents.
    pub documents: BTreeMap<String, Value>,
    pub served: HashMap<String, ServedArray>,
}

impl ZarrView {
    pub fn build(dataset: &Dataset, profile: Profile, options: &EncodingOptions) -> Self {
        let mut documents = BTreeMap::new();
        let mut served = HashMap::new();
        documents.insert(".zgroup".to_string(), json!({"zarr_format": 2}));
        documents.insert(".zattrs".to_string(), Value::Object(dataset.attrs.clone()));
        for (name, array) in &dataset.arrays {
            let plan = profile.plan(array, options);
            documents.insert(format!("{name}/.zarray"), zarray_json(array, &plan));
            let mut attrs: Map<String, Value> = array.attrs.clone();
            attrs.insert(
                "_ARRAY_DIMENSIONS".to_string(),
                Value::from(array.dims.clone()),
            );
            documents.insert(format!("{name}/.zattrs"), Value::Object(attrs));
            served.insert(name.clone(), plan);
        }
        ZarrView {
            profile,
            documents,
            served,
        }
    }

    /// The consolidated `.zmetadata` document.
    pub fn consolidated(&self) -> Value {
        let metadata: Map<String, Value> = self
            .documents
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        json!({"zarr_consolidated_format": 1, "metadata": metadata})
    }

    /// Metadata document for `key`, including `.zmetadata`.
    pub fn document(&self, key: &str) -> Option<Value> {
        if key == ".zmetadata" {
            return Some(self.consolidated());
        }
        self.documents.get(key).cloned()
    }
}

fn zarray_json(array: &Array, plan: &ServedArray) -> Value {
    json!({
        "zarr_format": 2,
        "shape": array.shape,
        "chunks": array.chunks,
        "dtype": plan.dtype.zarr_v2(),
        "compressor": plan.encoding.compressor_json(),
        "filters": plan.encoding.filters_json(),
        "fill_value": array.fill_value.to_json(),
        "order": "C",
        "dimension_separator": ".",
    })
}

/// Produce the bytes of chunk `idx` as advertised by `plan`.
/// Returns `None` when the chunk is missing (served as 404).
pub fn encode_chunk(array: &Array, plan: &ServedArray, idx: &[u64]) -> Result<Option<Vec<u8>>> {
    // Re-encoding stored chunks whose filters match the output's (shuffle by
    // the same element size, typically): only the compressor changes, so
    // the filters are neither undone nor redone.
    if plan.mode == Mode::Transcode
        && !array.dtype.needs_swap_to(plan.dtype.order)
        && let Some(native) = array.source.native_encoding()
        && native.compressor.is_some()
        && native.filters == plan.encoding.filters
    {
        return match array.source.fetch(idx, true)? {
            Chunk::Missing => Ok(None),
            Chunk::Native(bytes) => {
                let filtered = native.decompress(bytes)?;
                check_chunk_len(array, idx, filtered.len())?;
                Ok(Some(plan.encoding.compress(&filtered)?))
            }
            // Not stored with all filters applied (e.g. HDF5 skipped one for
            // this chunk): take the general path.
            Chunk::Raw(raw) => {
                check_chunk_len(array, idx, raw.len())?;
                Ok(Some(plan.encoding.encode(&raw)?))
            }
        };
    }
    let prefer_native = plan.mode == Mode::PassThrough;
    let raw = match array.source.fetch(idx, prefer_native)? {
        Chunk::Missing => return Ok(None),
        Chunk::Native(bytes) if prefer_native => return Ok(Some(bytes)),
        Chunk::Native(bytes) => {
            let native = array.source.native_encoding().ok_or_else(|| {
                Error::other(format!(
                    "{}: source returned native bytes without a native encoding",
                    array.name
                ))
            })?;
            native.decode(bytes)?
        }
        Chunk::Raw(raw) => raw,
    };
    let mut raw = raw;
    check_chunk_len(array, idx, raw.len())?;
    if array.dtype.needs_swap_to(plan.dtype.order) {
        byteswap_in_place(&mut raw, array.dtype.size);
    }
    Ok(Some(plan.encoding.encode(&raw)?))
}

fn check_chunk_len(array: &Array, idx: &[u64], len: usize) -> Result<()> {
    if len == array.chunk_nbytes() {
        return Ok(());
    }
    Err(Error::other(format!(
        "{}: chunk {:?} has {} bytes, expected {}",
        array.name,
        idx,
        len,
        array.chunk_nbytes()
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::fill::FillValue;
    use crate::model::ArraySource;

    struct BigEndianRaw;
    impl ArraySource for BigEndianRaw {
        fn native_encoding(&self) -> Option<Encoding> {
            Some(Encoding::raw())
        }
        fn fetch(&self, _: &[u64], _: bool) -> Result<Chunk> {
            Ok(Chunk::Native(
                [1.5f32, -2.0]
                    .iter()
                    .flat_map(|v| v.to_be_bytes())
                    .collect(),
            ))
        }
        fn describe(&self) -> String {
            "test".into()
        }
    }

    fn array() -> Array {
        Array {
            name: "x".into(),
            dims: vec!["n".into()],
            shape: vec![2],
            chunks: vec![2],
            dtype: DType::new(Kind::Float, 4, ByteOrder::Big),
            fill_value: FillValue::Float(f64::NAN),
            attrs: Map::new(),
            source: Arc::new(BigEndianRaw),
        }
    }

    #[test]
    fn python_passes_big_endian_through() {
        let a = array();
        let options = EncodingOptions {
            python_raw: RawPolicy::PassThrough,
            ..EncodingOptions::default()
        };
        let plan = Profile::Python.plan(&a, &options);
        assert_eq!(plan.mode, Mode::PassThrough);
        assert_eq!(plan.dtype.zarr_v2(), ">f4");
        let bytes = encode_chunk(&a, &plan, &[0]).unwrap().unwrap();
        assert_eq!(
            bytes,
            [1.5f32, -2.0]
                .iter()
                .flat_map(|v| v.to_be_bytes())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn python_compresses_raw_data_by_default_keeping_byte_order() {
        let a = array();
        let plan = Profile::Python.plan(&a, &EncodingOptions::default());
        assert_eq!(plan.mode, Mode::Compress);
        assert_eq!(plan.dtype.zarr_v2(), ">f4");
        assert_eq!(plan.encoding, Codec::Lz4.encoding(Some(4)));
        let bytes = encode_chunk(&a, &plan, &[0]).unwrap().unwrap();
        assert_eq!(
            plan.encoding.decode(bytes).unwrap(),
            [1.5f32, -2.0]
                .iter()
                .flat_map(|v| v.to_be_bytes())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            "passthrough".parse::<RawPolicy>().unwrap(),
            RawPolicy::PassThrough
        );
        assert!("gzip".parse::<RawPolicy>().is_err());
    }

    #[test]
    fn browser_gets_little_endian_zlib() {
        let a = array();
        let plan = Profile::Browser.plan(&a, &EncodingOptions::default());
        assert_eq!(plan.mode, Mode::Transcode);
        assert_eq!(plan.dtype.zarr_v2(), "<f4");
        let bytes = encode_chunk(&a, &plan, &[0]).unwrap().unwrap();
        let raw = plan.encoding.decode(bytes).unwrap();
        assert_eq!(
            raw,
            [1.5f32, -2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn metadata_documents() {
        let mut ds = Dataset::default();
        ds.arrays.insert("x".into(), array());
        let view = ZarrView::build(&ds, Profile::Browser, &EncodingOptions::default());
        let zarray = view.document("x/.zarray").unwrap();
        assert_eq!(zarray["dtype"], "<f4");
        assert_eq!(zarray["fill_value"], "NaN");
        assert_eq!(zarray["compressor"]["id"], "zlib");
        let zattrs = view.document("x/.zattrs").unwrap();
        assert_eq!(zattrs["_ARRAY_DIMENSIONS"][0], "n");
        let consolidated = view.document(".zmetadata").unwrap();
        assert!(consolidated["metadata"]["x/.zarray"].is_object());
        assert!(view.document("y/.zarray").is_none());
    }

    #[test]
    fn python_transcode_uses_the_chosen_codec() {
        // A source without a Zarr equivalent (here: no native encoding) is
        // re-encoded with the configured codec, shuffled by element size.
        struct Opaque;
        impl ArraySource for Opaque {
            fn native_encoding(&self) -> Option<Encoding> {
                None
            }
            fn fetch(&self, _idx: &[u64], _prefer_native: bool) -> Result<Chunk> {
                Ok(Chunk::Raw(
                    [1.5f32, -2.0]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                ))
            }
            fn describe(&self) -> String {
                "opaque".into()
            }
        }
        let mut a = array();
        a.dtype = DType::new(Kind::Float, 4, ByteOrder::Little);
        a.source = Arc::new(Opaque);
        for codec in Codec::ALL {
            let options = EncodingOptions {
                python: codec,
                ..EncodingOptions::default()
            };
            let plan = Profile::Python.plan(&a, &options);
            assert_eq!(plan.encoding, codec.encoding(Some(4)));
            let bytes = encode_chunk(&a, &plan, &[0]).unwrap().unwrap();
            assert_eq!(plan.encoding.decode(bytes).unwrap().len(), 8);
            // The browser profile ignores the setting.
            let browser = Profile::Browser.plan(&a, &options);
            assert_eq!(browser.encoding, Codec::Zlib.encoding(None));
        }
    }

    #[test]
    fn python_reencodes_stored_compression_only_when_asked() {
        // A source stored as shuffle + zlib, like most netCDF4 files.
        struct Deflated(Vec<u8>);
        impl ArraySource for Deflated {
            fn native_encoding(&self) -> Option<Encoding> {
                Some(Encoding::shuffle_zlib(4, 4))
            }
            fn fetch(&self, _idx: &[u64], prefer_native: bool) -> Result<Chunk> {
                Ok(if prefer_native {
                    Chunk::Native(Encoding::shuffle_zlib(4, 4).encode(&self.0)?)
                } else {
                    Chunk::Raw(self.0.clone())
                })
            }
            fn describe(&self) -> String {
                "deflated".into()
            }
        }
        let raw: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut a = array();
        a.dtype = DType::new(Kind::Float, 4, ByteOrder::Little);
        a.source = Arc::new(Deflated(raw.clone()));

        let default = Profile::Python.plan(&a, &EncodingOptions::default());
        assert_eq!(default.mode, Mode::PassThrough);

        let reencode = EncodingOptions {
            python_native: NativePolicy::Reencode,
            ..EncodingOptions::default()
        };
        let plan = Profile::Python.plan(&a, &reencode);
        assert_eq!(plan.mode, Mode::Transcode);
        assert_eq!(plan.encoding, Codec::Lz4.encoding(Some(4)));
        let bytes = encode_chunk(&a, &plan, &[0]).unwrap().unwrap();
        assert_eq!(plan.encoding.decode(bytes).unwrap(), raw);

        // Re-encoding zlib as zlib gains nothing: pass through instead.
        let zlib = EncodingOptions {
            python: Codec::Zlib,
            ..reencode
        };
        assert_eq!(Profile::Python.plan(&a, &zlib).mode, Mode::PassThrough);
        assert_eq!(
            "re-encode".parse::<NativePolicy>().unwrap(),
            NativePolicy::Reencode
        );
        assert!("always".parse::<NativePolicy>().is_err());
    }
}
