//! Small arrays held in memory as one chunk (HDF5 compact datasets,
//! computed coordinates).

use zarr_gateway_core::{ArraySource, Chunk, Encoding, Result};

pub struct InlineSource {
    /// The whole array, C order, in the array's dtype and byte order.
    pub raw: Vec<u8>,
    pub label: String,
}

impl ArraySource for InlineSource {
    fn native_encoding(&self) -> Option<Encoding> {
        Some(Encoding::raw())
    }

    fn fetch(&self, _idx: &[u64], _prefer_native: bool) -> Result<Chunk> {
        Ok(Chunk::Native(self.raw.clone()))
    }

    fn describe(&self) -> String {
        self.label.clone()
    }
}
