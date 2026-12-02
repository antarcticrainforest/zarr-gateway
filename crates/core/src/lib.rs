//! Core building blocks of zarr-gateway.
//!
//! The gateway turns files in their original format (netCDF, HDF5, GRIB, ...)
//! into a *virtual* Zarr dataset. Format adapters describe what they found as a
//! [`Dataset`] made of [`Array`]s; each array knows how to produce its chunks
//! through an [`ArraySource`]. This crate holds that model, the codecs needed
//! to pass chunks through untouched or to transcode them, and the rendering of
//! Zarr v2 metadata for a given client [`Profile`].

pub mod codec;
pub mod dtype;
pub mod error;
pub mod fill;
pub mod model;
pub mod zarr_v2;

pub use codec::{Codec, Encoding, Filter, Pipeline};
pub use dtype::{ByteOrder, DType, Kind};
pub use error::{Error, Result};
pub use fill::FillValue;
pub use model::{Array, ArraySource, Chunk, Dataset};
pub use zarr_v2::{EncodingOptions, Mode, NativePolicy, Profile, RawPolicy, ServedArray, ZarrView};
