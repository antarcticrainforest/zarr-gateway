//! Arrays stored as plain, uncompressed bytes: netCDF3 variables and HDF5
//! datasets with contiguous layout.
//!
//! Such data has no chunks of its own, so the gateway makes them up: chunks
//! split only the first dimension, which keeps every chunk a single
//! contiguous byte range (or, for netCDF3 record variables, a single record).

use std::sync::Arc;

use zarr_gateway_core::{ArraySource, Chunk, Encoding, Result};

use crate::file::SourceFile;

/// Target size of a made-up chunk.
pub const TARGET_CHUNK_BYTES: u64 = 4 * 1024 * 1024;

/// Rows at least this large (typically a 2-D field per time step) get a
/// chunk each, so a viewer showing one step fetches only that step.
pub const ROW_PER_CHUNK_BYTES: u64 = 64 * 1024;

/// What to return for data that was never written to the file.
#[derive(Clone, Debug)]
pub enum Unallocated {
    /// Serve 404, clients fill with the advertised fill value.
    Missing,
    /// Serve a chunk filled with this element (raw bytes, file byte order).
    Fill(Vec<u8>),
}

/// Rows of the first dimension per chunk: one row when rows are large
/// (see [`ROW_PER_CHUNK_BYTES`]), otherwise as many as fit in
/// [`TARGET_CHUNK_BYTES`].
pub fn rows_per_chunk(shape: &[u64], elem_size: usize) -> u64 {
    match shape.split_first() {
        None => 1,
        Some((first, rest)) => {
            let row_bytes = rest.iter().product::<u64>().max(1) * elem_size as u64;
            if row_bytes >= ROW_PER_CHUNK_BYTES {
                1
            } else {
                (TARGET_CHUNK_BYTES / row_bytes).clamp(1, (*first).max(1))
            }
        }
    }
}

/// Chunk shape for an array split along its first dimension.
pub fn first_dim_chunks(shape: &[u64], rows: u64) -> Vec<u64> {
    shape
        .iter()
        .enumerate()
        .map(|(i, s)| if i == 0 { rows } else { (*s).max(1) })
        .collect()
}

pub struct ContiguousSource {
    pub file: Arc<SourceFile>,
    /// File offset of the first row (or of record 0).
    pub base: u64,
    /// Number of rows along the first dimension (1 for 0-d arrays).
    pub nrows: u64,
    pub rows_per_chunk: u64,
    /// Bytes of one row: product of the remaining dimensions times element size.
    pub row_bytes: u64,
    /// Distance between consecutive rows in the file; equals `row_bytes` for
    /// contiguous data, the record size for netCDF3 record variables.
    pub row_stride: u64,
    /// `None` when the data was never allocated in the file.
    pub allocated: bool,
    pub unallocated: Unallocated,
    pub label: String,
}

impl ContiguousSource {
    fn chunk_nbytes(&self) -> usize {
        (self.rows_per_chunk * self.row_bytes) as usize
    }
}

impl ArraySource for ContiguousSource {
    fn native_encoding(&self) -> Option<Encoding> {
        Some(Encoding::raw())
    }

    fn fetch(&self, idx: &[u64], _prefer_native: bool) -> Result<Chunk> {
        let chunk = idx.first().copied().unwrap_or(0);
        let start = chunk * self.rows_per_chunk;
        let rows = self.rows_per_chunk.min(self.nrows.saturating_sub(start));
        if !self.allocated {
            return Ok(match &self.unallocated {
                Unallocated::Missing => Chunk::Missing,
                Unallocated::Fill(element) => {
                    Chunk::Raw(element.repeat(self.chunk_nbytes() / element.len().max(1)))
                }
            });
        }
        let mut out = if self.row_stride == self.row_bytes {
            self.file.read_at(
                self.base + start * self.row_bytes,
                (rows * self.row_bytes) as usize,
            )?
        } else {
            let mut out = Vec::with_capacity(self.chunk_nbytes());
            for r in start..start + rows {
                out.extend(
                    self.file
                        .read_at(self.base + r * self.row_stride, self.row_bytes as usize)?,
                );
            }
            out
        };
        // Zarr chunks always have full size; pad the edge chunk.
        out.resize(self.chunk_nbytes(), 0);
        Ok(Chunk::Native(out))
    }

    fn describe(&self) -> String {
        self.label.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunking() {
        assert_eq!(rows_per_chunk(&[], 8), 1);
        // 2-D fields of 259 kB: one per chunk.
        assert_eq!(rows_per_chunk(&[10, 180, 360], 4), 1);
        // Small rows are grouped up to the target size.
        assert_eq!(rows_per_chunk(&[1_000_000, 10], 4), 104_857);
        assert_eq!(rows_per_chunk(&[50, 10], 4), 50);
        assert_eq!(rows_per_chunk(&[0, 4], 4), 1);
        assert_eq!(first_dim_chunks(&[5, 0, 3], 2), vec![2, 1, 3]);
    }

    #[test]
    fn records_and_padding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        // Three records of 8 bytes (two u32), record stride 12.
        let mut data = vec![];
        for r in 0..3u32 {
            data.extend((r * 10).to_be_bytes());
            data.extend((r * 10 + 1).to_be_bytes());
            data.extend([0xEE; 4]);
        }
        std::fs::write(&path, &data).unwrap();
        let file = SourceFile::open(&path).unwrap();
        let src = ContiguousSource {
            file,
            base: 0,
            nrows: 3,
            rows_per_chunk: 2,
            row_bytes: 8,
            row_stride: 12,
            allocated: true,
            unallocated: Unallocated::Missing,
            label: "test".into(),
        };
        let Chunk::Native(c1) = src.fetch(&[1], true).unwrap() else {
            panic!()
        };
        assert_eq!(c1.len(), 16);
        assert_eq!(&c1[..8], &[0, 0, 0, 20, 0, 0, 0, 21]);
        assert_eq!(&c1[8..], &[0; 8]);
    }
}
