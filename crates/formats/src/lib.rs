//! Format adapters: each turns a file into a [`Dataset`] whose arrays read
//! their chunks straight from the original file.

pub mod contiguous;
pub mod file;
pub mod grib2;
pub mod hdf5_nc4;
pub mod inline;
pub mod netcdf3;

use std::fs::File;
use std::io::Read;
use std::path::Path;

use zarr_gateway_core::{Dataset, Error, Result};

/// File formats the gateway recognises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    NetCdf3,
    Hdf5,
    Grib,
}

impl Format {
    pub fn as_str(&self) -> &'static str {
        match self {
            Format::NetCdf3 => "netcdf3",
            Format::Hdf5 => "netcdf4/hdf5",
            Format::Grib => "grib",
        }
    }
}

const HDF5_MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// Identify a file by its magic bytes.
pub fn sniff(path: &Path) -> Result<Option<Format>> {
    let mut head = [0u8; 8];
    let mut f = File::open(path)?;
    let n = f.read(&mut head)?;
    let head = &head[..n];
    Ok(
        if head.len() >= 4 && &head[..3] == b"CDF" && matches!(head[3], 1 | 2 | 5) {
            Some(Format::NetCdf3)
        } else if head == HDF5_MAGIC {
            Some(Format::Hdf5)
        } else if head.starts_with(b"GRIB") {
            Some(Format::Grib)
        } else {
            None
        },
    )
}

/// Describe `path` as a virtual dataset.
pub fn open(path: &Path) -> Result<Dataset> {
    match sniff(path)? {
        Some(Format::NetCdf3) => netcdf3::open(path),
        Some(Format::Hdf5) => hdf5_nc4::open(path),
        Some(Format::Grib) => grib2::open(path),
        None => Err(Error::unsupported(format!(
            "{}: not a netCDF, HDF5 or GRIB file",
            path.display()
        ))),
    }
}
