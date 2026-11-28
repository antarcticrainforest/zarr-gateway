//! The virtual dataset model.

use std::sync::Arc;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::codec::Encoding;
use crate::dtype::DType;
use crate::error::Result;
use crate::fill::FillValue;

/// What a source returns for one chunk.
pub enum Chunk {
    /// Bytes already in the source's native Zarr encoding
    /// (see [`ArraySource::native_encoding`]).
    Native(Vec<u8>),
    /// Decoded bytes: the full chunk (edge chunks padded), C order, in the
    /// array's dtype and byte order.
    Raw(Vec<u8>),
    /// The chunk does not exist; clients use the fill value.
    Missing,
}

/// Produces the chunks of one array.
pub trait ArraySource: Send + Sync {
    /// The Zarr encoding of the bytes as stored, when chunks can be served
    /// without decoding them. `None` means chunks always have to be decoded.
    fn native_encoding(&self) -> Option<Encoding>;

    /// Fetch chunk `idx` (chunk-grid coordinates). With `prefer_native` the
    /// source should return [`Chunk::Native`] when it can.
    fn fetch(&self, idx: &[u64], prefer_native: bool) -> Result<Chunk>;

    /// One-line description of where the bytes come from, for `inspect`.
    fn describe(&self) -> String;
}

/// One array of a virtual dataset.
pub struct Array {
    pub name: String,
    pub dims: Vec<String>,
    pub shape: Vec<u64>,
    pub chunks: Vec<u64>,
    pub dtype: DType,
    pub fill_value: FillValue,
    pub attrs: Map<String, Value>,
    pub source: Arc<dyn ArraySource>,
}

impl Array {
    /// Number of chunks along each dimension.
    pub fn chunk_grid(&self) -> Vec<u64> {
        self.shape
            .iter()
            .zip(&self.chunks)
            .map(|(s, c)| if *c == 0 { 0 } else { s.div_ceil(*c) })
            .collect()
    }

    pub fn num_chunks(&self) -> u64 {
        self.chunk_grid().iter().product()
    }

    /// Number of elements in one (full) chunk.
    pub fn chunk_len(&self) -> usize {
        self.chunks.iter().product::<u64>() as usize
    }

    /// Size in bytes of one decoded (full) chunk.
    pub fn chunk_nbytes(&self) -> usize {
        self.chunk_len() * self.dtype.size
    }

    /// Parse a Zarr v2 chunk key ("0.3.1", or "0" for 0-d arrays) and check
    /// that it lies inside the chunk grid.
    pub fn parse_chunk_key(&self, key: &str) -> Option<Vec<u64>> {
        if self.shape.is_empty() {
            return (key == "0").then(Vec::new);
        }
        let idx: Vec<u64> = key
            .split('.')
            .map(|p| p.parse::<u64>().ok())
            .collect::<Option<_>>()?;
        if idx.len() != self.shape.len() {
            return None;
        }
        let grid = self.chunk_grid();
        idx.iter().zip(&grid).all(|(i, n)| i < n).then_some(idx)
    }
}

/// A virtual dataset: global attributes and named arrays.
#[derive(Default)]
pub struct Dataset {
    /// Short name of the source format, e.g. "netcdf4", "netcdf3", "grib2".
    pub format: String,
    pub attrs: Map<String, Value>,
    pub arrays: IndexMap<String, Array>,
    /// Things the adapter skipped or could not map, shown by `inspect`.
    pub warnings: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{ByteOrder, Kind};

    struct Dummy;
    impl ArraySource for Dummy {
        fn native_encoding(&self) -> Option<Encoding> {
            None
        }
        fn fetch(&self, _: &[u64], _: bool) -> Result<Chunk> {
            Ok(Chunk::Missing)
        }
        fn describe(&self) -> String {
            "dummy".into()
        }
    }

    fn array(shape: Vec<u64>, chunks: Vec<u64>) -> Array {
        Array {
            name: "a".into(),
            dims: vec![],
            shape,
            chunks,
            dtype: DType::new(Kind::Float, 4, ByteOrder::Little),
            fill_value: FillValue::Null,
            attrs: Map::new(),
            source: Arc::new(Dummy),
        }
    }

    #[test]
    fn chunk_keys() {
        let a = array(vec![5, 37, 73], vec![2, 16, 32]);
        assert_eq!(a.chunk_grid(), vec![3, 3, 3]);
        assert_eq!(a.parse_chunk_key("2.2.2"), Some(vec![2, 2, 2]));
        assert_eq!(a.parse_chunk_key("3.0.0"), None);
        assert_eq!(a.parse_chunk_key("0.0"), None);
        assert_eq!(a.parse_chunk_key("a.0.0"), None);
        let s = array(vec![], vec![]);
        assert_eq!(s.parse_chunk_key("0"), Some(vec![]));
        assert_eq!(s.parse_chunk_key("1"), None);
    }
}
