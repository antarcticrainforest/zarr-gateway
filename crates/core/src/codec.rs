//! Codecs: the filter pipelines found in source files and the Zarr v2
//! encodings the gateway advertises.

use std::io::{Read, Write};

use serde_json::{Value, json};

use crate::error::{Error, Result};

/// One stage of a filter pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    /// Byte shuffle (HDF5 filter 2, numcodecs `shuffle`).
    Shuffle { elementsize: usize },
    /// zlib/deflate (HDF5 filter 1, numcodecs `zlib`).
    Deflate { level: u32 },
    /// HDF5 Fletcher-32 checksum appended to each chunk.
    Fletcher32,
    /// LZ4 block with its uncompressed size in front (numcodecs `lz4`).
    Lz4,
    /// Zstandard frame (numcodecs `zstd`).
    Zstd { level: i32 },
}

/// Compressor used when the gateway (re-)encodes chunks for a profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Codec {
    /// zlib level 1: smallest of the three, slowest to compress and decompress.
    Zlib,
    /// LZ4: fastest on both ends, somewhat larger.
    #[default]
    Lz4,
    /// Zstandard level 1: about zlib's size at several times its speed.
    Zstd,
}

impl Codec {
    pub const ALL: [Codec; 3] = [Codec::Zlib, Codec::Lz4, Codec::Zstd];

    pub fn as_str(self) -> &'static str {
        match self {
            Codec::Zlib => "zlib",
            Codec::Lz4 => "lz4",
            Codec::Zstd => "zstd",
        }
    }

    fn compressor(self) -> Filter {
        match self {
            Codec::Zlib => Filter::Deflate { level: 1 },
            Codec::Lz4 => Filter::Lz4,
            Codec::Zstd => Filter::Zstd { level: 1 },
        }
    }

    /// This codec, after a byte shuffle of `elementsize` if that is > 1.
    pub fn encoding(self, shuffle_elementsize: Option<usize>) -> Encoding {
        Encoding {
            filters: shuffle_elementsize
                .filter(|&size| size > 1)
                .map(|elementsize| vec![Filter::Shuffle { elementsize }])
                .unwrap_or_default(),
            compressor: Some(self.compressor()),
        }
    }
}

impl std::fmt::Display for Codec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Codec {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Codec::ALL
            .into_iter()
            .find(|c| c.as_str() == s.trim().to_ascii_lowercase())
            .ok_or_else(|| Error::other(format!("unknown codec {s:?}; use zlib, lz4 or zstd")))
    }
}

/// A filter pipeline as stored in a source file, in the order the filters were
/// applied when writing (HDF5 convention).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pipeline(pub Vec<Filter>);

impl Pipeline {
    /// Undo the pipeline. Bit `i` of `filter_mask` set means stage `i` was
    /// skipped for this chunk (HDF5 does that for optional filters).
    pub fn decode(&self, mut data: Vec<u8>, filter_mask: u32) -> Result<Vec<u8>> {
        for (i, filter) in self.0.iter().enumerate().rev() {
            if i < 32 && filter_mask & (1 << i) != 0 {
                continue;
            }
            data = match filter {
                Filter::Deflate { .. } => inflate(&data)?,
                Filter::Lz4 => lz4_decompress(&data)?,
                Filter::Zstd { .. } => zstd_decompress(&data)?,
                Filter::Shuffle { elementsize } => unshuffle(&data, *elementsize),
                Filter::Fletcher32 => {
                    if data.len() < 4 {
                        return Err(Error::corrupt("chunk shorter than its fletcher32 checksum"));
                    }
                    data.truncate(data.len() - 4);
                    data
                }
            };
        }
        Ok(data)
    }

    /// The Zarr v2 encoding equivalent to this pipeline, if there is one:
    /// any number of shuffles followed by at most one deflate.
    pub fn as_zarr_encoding(&self) -> Option<Encoding> {
        let mut enc = Encoding::default();
        for (i, filter) in self.0.iter().enumerate() {
            match filter {
                // A shuffle of one-byte elements changes nothing.
                Filter::Shuffle { elementsize } if *elementsize <= 1 => {}
                Filter::Shuffle { .. } if enc.compressor.is_none() => {
                    enc.filters.push(filter.clone())
                }
                Filter::Deflate { .. } if i == self.0.len() - 1 => {
                    enc.compressor = Some(filter.clone())
                }
                _ => return None,
            }
        }
        Some(enc)
    }
}

/// A Zarr v2 encoding: `filters` applied in order, then `compressor`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Encoding {
    pub filters: Vec<Filter>,
    pub compressor: Option<Filter>,
}

impl Encoding {
    /// Raw bytes, no filters, no compressor.
    pub fn raw() -> Self {
        Encoding::default()
    }

    pub fn zlib(level: u32) -> Self {
        Encoding {
            filters: vec![],
            compressor: Some(Filter::Deflate { level }),
        }
    }

    pub fn shuffle_zlib(elementsize: usize, level: u32) -> Self {
        Encoding {
            filters: vec![Filter::Shuffle { elementsize }],
            compressor: Some(Filter::Deflate { level }),
        }
    }

    pub fn is_raw(&self) -> bool {
        self.filters.is_empty() && self.compressor.is_none()
    }

    pub fn has_shuffle(&self) -> bool {
        self.filters
            .iter()
            .any(|f| matches!(f, Filter::Shuffle { .. }))
    }

    pub fn encode(&self, raw: &[u8]) -> Result<Vec<u8>> {
        let mut data: Option<Vec<u8>> = None;
        for filter in &self.filters {
            let input = data.as_deref().unwrap_or(raw);
            data = Some(match filter {
                Filter::Shuffle { elementsize } => shuffle(input, *elementsize),
                other => return Err(Error::other(format!("{other:?} is not a Zarr v2 filter"))),
            });
        }
        self.compress(data.as_deref().unwrap_or(raw))
    }

    /// Only the compressor stage of `encode`: `filtered` has had the filters
    /// applied already.
    pub fn compress(&self, filtered: &[u8]) -> Result<Vec<u8>> {
        match &self.compressor {
            None => Ok(filtered.to_vec()),
            Some(Filter::Deflate { level }) => deflate(filtered, *level),
            Some(Filter::Lz4) => Ok(lz4_flex::block::compress_prepend_size(filtered)),
            Some(Filter::Zstd { level }) => zstd::bulk::compress(filtered, *level)
                .map_err(|e| Error::other(format!("zstd: {e}"))),
            Some(other) => Err(Error::other(format!(
                "{other:?} is not a Zarr v2 compressor"
            ))),
        }
    }

    /// Only the compressor stage of `decode`: the result still has the
    /// filters applied.
    pub fn decompress(&self, encoded: Vec<u8>) -> Result<Vec<u8>> {
        match &self.compressor {
            None => Ok(encoded),
            Some(Filter::Deflate { .. }) => inflate(&encoded),
            Some(Filter::Lz4) => lz4_decompress(&encoded),
            Some(Filter::Zstd { .. }) => zstd_decompress(&encoded),
            Some(other) => Err(Error::other(format!(
                "{other:?} is not a Zarr v2 compressor"
            ))),
        }
    }

    pub fn decode(&self, encoded: Vec<u8>) -> Result<Vec<u8>> {
        let mut data = self.decompress(encoded)?;
        for filter in self.filters.iter().rev() {
            data = match filter {
                Filter::Shuffle { elementsize } => unshuffle(&data, *elementsize),
                other => return Err(Error::other(format!("{other:?} is not a Zarr v2 filter"))),
            };
        }
        Ok(data)
    }

    pub fn filters_json(&self) -> Value {
        if self.filters.is_empty() {
            return Value::Null;
        }
        Value::Array(
            self.filters
                .iter()
                .map(|f| match f {
                    Filter::Shuffle { elementsize } => {
                        json!({"id": "shuffle", "elementsize": elementsize})
                    }
                    other => json!({"id": format!("{other:?}")}),
                })
                .collect(),
        )
    }

    pub fn compressor_json(&self) -> Value {
        match &self.compressor {
            None => Value::Null,
            Some(Filter::Deflate { level }) => json!({"id": "zlib", "level": level}),
            Some(Filter::Lz4) => json!({"id": "lz4", "acceleration": 1}),
            Some(Filter::Zstd { level }) => {
                json!({"id": "zstd", "level": level, "checksum": false})
            }
            Some(other) => json!({"id": format!("{other:?}")}),
        }
    }

    /// Short human-readable form, used by `inspect`.
    pub fn describe(&self) -> String {
        let mut parts: Vec<String> = self
            .filters
            .iter()
            .map(|f| match f {
                Filter::Shuffle { elementsize } => format!("shuffle({elementsize})"),
                other => format!("{other:?}"),
            })
            .collect();
        match &self.compressor {
            Some(Filter::Deflate { level }) => parts.push(format!("zlib({level})")),
            Some(Filter::Lz4) => parts.push("lz4".into()),
            Some(Filter::Zstd { level }) => parts.push(format!("zstd({level})")),
            _ => {}
        }
        if parts.is_empty() {
            "raw".to_string()
        } else {
            parts.join("+")
        }
    }
}

/// numcodecs LZ4: a little-endian u32 with the uncompressed size, then the block.
fn lz4_decompress(data: &[u8]) -> Result<Vec<u8>> {
    lz4_flex::block::decompress_size_prepended(data)
        .map_err(|e| Error::corrupt(format!("lz4: {e}")))
}

fn zstd_decompress(data: &[u8]) -> Result<Vec<u8>> {
    zstd::stream::decode_all(data).map_err(|e| Error::corrupt(format!("zstd: {e}")))
}

/// HDF5/numcodecs byte shuffle. Trailing bytes that do not fill a whole
/// element are copied unchanged, as both implementations do.
pub fn shuffle(data: &[u8], elementsize: usize) -> Vec<u8> {
    if elementsize <= 1 || data.len() < elementsize {
        return data.to_vec();
    }
    let n = data.len() / elementsize;
    let mut out = vec![0u8; data.len()];
    for (i, element) in data[..n * elementsize]
        .chunks_exact(elementsize)
        .enumerate()
    {
        for (j, byte) in element.iter().enumerate() {
            out[j * n + i] = *byte;
        }
    }
    out[n * elementsize..].copy_from_slice(&data[n * elementsize..]);
    out
}

pub fn unshuffle(data: &[u8], elementsize: usize) -> Vec<u8> {
    if elementsize <= 1 || data.len() < elementsize {
        return data.to_vec();
    }
    let n = data.len() / elementsize;
    let mut out = vec![0u8; data.len()];
    for (i, element) in out[..n * elementsize]
        .chunks_exact_mut(elementsize)
        .enumerate()
    {
        for (j, byte) in element.iter_mut().enumerate() {
            *byte = data[j * n + i];
        }
    }
    out[n * elementsize..].copy_from_slice(&data[n * elementsize..]);
    out
}

pub fn deflate(data: &[u8], level: u32) -> Result<Vec<u8>> {
    let mut encoder = flate2::write::ZlibEncoder::new(
        Vec::with_capacity(data.len() / 2 + 64),
        flate2::Compression::new(level.min(9)),
    );
    encoder.write_all(data)?;
    Ok(encoder.finish()?)
}

pub fn inflate(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() * 3);
    flate2::read::ZlibDecoder::new(data)
        .read_to_end(&mut out)
        .map_err(|e| Error::corrupt(format!("zlib stream: {e}")))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffle_roundtrip_with_tail() {
        let data: Vec<u8> = (0..23).collect();
        let s = shuffle(&data, 4);
        assert_eq!(&s[..5], &[0, 4, 8, 12, 16]);
        assert_eq!(&s[20..], &data[20..]);
        assert_eq!(unshuffle(&s, 4), data);
    }

    #[test]
    fn encoding_roundtrip() {
        let data: Vec<u8> = (0..4000u32)
            .flat_map(|v| (v as f32).to_le_bytes())
            .collect();
        let enc = Encoding::shuffle_zlib(4, 1);
        let packed = enc.encode(&data).unwrap();
        assert!(packed.len() < data.len());
        assert_eq!(enc.decode(packed).unwrap(), data);
    }

    #[test]
    fn pipeline_mapping() {
        let p = Pipeline(vec![
            Filter::Shuffle { elementsize: 4 },
            Filter::Deflate { level: 4 },
        ]);
        assert_eq!(p.as_zarr_encoding(), Some(Encoding::shuffle_zlib(4, 4)));
        let p = Pipeline(vec![
            Filter::Deflate { level: 4 },
            Filter::Shuffle { elementsize: 4 },
        ]);
        assert_eq!(p.as_zarr_encoding(), None);
        let p = Pipeline(vec![
            Filter::Shuffle { elementsize: 4 },
            Filter::Deflate { level: 4 },
            Filter::Fletcher32,
        ]);
        assert_eq!(p.as_zarr_encoding(), None);
    }

    #[test]
    fn pipeline_decode_respects_mask() {
        let data: Vec<u8> = (0..64).collect();
        let shuffled = shuffle(&data, 4);
        let p = Pipeline(vec![
            Filter::Shuffle { elementsize: 4 },
            Filter::Deflate { level: 1 },
        ]);
        // Deflate (stage 1) skipped for this chunk.
        assert_eq!(p.decode(shuffled, 0b10).unwrap(), data);
    }

    #[test]
    fn codecs_round_trip() {
        let raw: Vec<u8> = (0..4000u32)
            .flat_map(|i| ((i / 64) as f32).to_le_bytes())
            .collect();
        for codec in Codec::ALL {
            for shuffle in [None, Some(4)] {
                let enc = codec.encoding(shuffle);
                let packed = enc.encode(&raw).unwrap();
                assert!(packed.len() < raw.len(), "{codec} did not compress");
                assert_eq!(enc.decode(packed).unwrap(), raw, "{codec} {shuffle:?}");
            }
        }
        // numcodecs' LZ4 layout: uncompressed size as little-endian u32 first.
        let packed = Codec::Lz4.encoding(None).encode(&raw).unwrap();
        assert_eq!(
            u32::from_le_bytes(packed[..4].try_into().unwrap()) as usize,
            raw.len()
        );
        assert_eq!("ZSTD".parse::<Codec>().unwrap(), Codec::Zstd);
        assert!("snappy".parse::<Codec>().is_err());
    }
}
