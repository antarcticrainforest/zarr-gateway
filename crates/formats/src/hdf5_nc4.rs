//! netCDF4 / HDF5 files.
//!
//! libhdf5 is used only for metadata: attributes, dimension scales and the
//! chunk index. Chunk bytes are read with plain `pread` and either passed
//! through untouched (when the filter pipeline has a Zarr equivalent) or
//! decoded here, so chunk reads never take HDF5's global lock.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use hdf5::dataset::Layout;
use hdf5::filters::Filter as H5Filter;
use hdf5::types::{FloatSize, IntSize, TypeDescriptor, VarLenArray, VarLenAscii, VarLenUnicode};
use hdf5::{Attribute, Location, ObjectReference1, ReferencedObject};
use hdf5_sys::h5a::H5Aread;
use hdf5_sys::h5d::{H5D_fill_value_t, H5Dget_create_plist, H5Dread};
use hdf5_sys::h5p::{H5P_DEFAULT, H5Pclose, H5Pfill_value_defined, H5Pget_fill_value};
use hdf5_sys::h5s::H5S_ALL;
use serde_json::{Map, Value};
use zarr_gateway_core::fill::float_to_json;
use zarr_gateway_core::{
    Array, ArraySource, ByteOrder, Chunk, DType, Dataset, Encoding, Error, FillValue, Filter, Kind,
    Pipeline, Result,
};

use crate::contiguous::{ContiguousSource, Unallocated, first_dim_chunks, rows_per_chunk};
use crate::file::SourceFile;
use crate::inline::InlineSource;

/// Attributes netCDF-C uses internally; never shown to clients.
const HIDDEN_ATTRS: &[&str] = &[
    "CLASS",
    "NAME",
    "DIMENSION_LIST",
    "REFERENCE_LIST",
    "_Netcdf4Dimid",
    "_Netcdf4Coordinates",
    "_NCProperties",
    "_nc3_strict",
    "_FillValue",
];

const NETCDF_DIM_ONLY: &str = "This is a netCDF dimension but not a netCDF variable";

fn h5err(e: hdf5::Error) -> Error {
    Error::other(format!("HDF5: {e}"))
}

pub fn open(path: &Path) -> Result<Dataset> {
    let file = SourceFile::open(path)?;
    let h5 = hdf5::File::open(path).map_err(h5err)?;
    let mut dataset = Dataset {
        format: "netcdf4".to_string(),
        attrs: read_attrs(&h5, &mut Vec::new()),
        ..Default::default()
    };

    let mut datasets = Vec::new();
    for name in h5.member_names().map_err(h5err)? {
        match h5.dataset(&name) {
            Ok(ds) => datasets.push((name, ds)),
            Err(_) => dataset.warnings.push(format!(
                "{name}: groups and other objects are not served yet"
            )),
        }
    }

    // netCDF dimension ids, used for multi-dimensional coordinate variables.
    let dimid_names = dimension_ids(datasets.iter().map(|(name, ds)| {
        let is_scale = attr_string(ds, "CLASS").as_deref() == Some("DIMENSION_SCALE");
        let id = ds
            .attr("_Netcdf4Dimid")
            .ok()
            .and_then(|attr| attr.read_raw::<i32>().ok())
            .and_then(|v| v.first().copied());
        (name.as_str(), is_scale, id)
    }));

    // Dimension lengths come from the dimension scales: on an unlimited
    // dimension a variable's own extent can be shorter than the dimension,
    // and netCDF readers fill the difference.
    let mut dim_lengths: HashMap<String, u64> = HashMap::new();
    for (name, ds) in &datasets {
        if attr_string(ds, "CLASS").as_deref() == Some("DIMENSION_SCALE") && ds.ndim() == 1 {
            dim_lengths.insert(name.clone(), ds.shape()[0] as u64);
        }
    }

    let mut phony = 0usize;
    for (name, ds) in datasets {
        let is_scale = attr_string(&ds, "CLASS").as_deref() == Some("DIMENSION_SCALE");
        if is_scale && attr_string(&ds, "NAME").is_some_and(|n| n.starts_with(NETCDF_DIM_ONLY)) {
            continue; // a dimension without a coordinate variable
        }
        let ndim = ds.ndim();
        let dims = match dimension_names(&h5, &ds, &name, is_scale, &dimid_names) {
            Some(d) if d.len() == ndim => d,
            _ => (0..ndim)
                .map(|_| {
                    phony += 1;
                    format!("phony_dim_{}", phony - 1)
                })
                .collect(),
        };
        match build_array(&file, &ds, &name, dims, &dim_lengths, &mut dataset.warnings) {
            Ok(Some(array)) => {
                dataset.arrays.insert(name, array);
            }
            Ok(None) => {}
            Err(e) => dataset.warnings.push(format!("{name}: {e}")),
        }
    }
    Ok(dataset)
}

/// netCDF dimension ids and the dimensions they name, from (dataset name,
/// is a dimension scale, `_Netcdf4Dimid`). Only dimension scales name
/// dimensions: netCDF-C 4.10 also puts `_Netcdf4Dimid` on other variables
/// (on `tas`, next to `time`, in a file xarray wrote), and which of the two
/// won used to depend on the order the file lists its datasets in.
fn dimension_ids<'a>(
    datasets: impl IntoIterator<Item = (&'a str, bool, Option<i32>)>,
) -> HashMap<i64, String> {
    datasets
        .into_iter()
        .filter_map(|(name, is_scale, id)| {
            Some((i64::from(id.filter(|_| is_scale)?), name.to_string()))
        })
        .collect()
}

fn dimension_names(
    h5: &hdf5::File,
    ds: &hdf5::Dataset,
    name: &str,
    is_scale: bool,
    dimid_names: &HashMap<i64, String>,
) -> Option<Vec<String>> {
    if let Ok(attr) = ds.attr("DIMENSION_LIST") {
        let lists = attr.read_raw::<VarLenArray<ObjectReference1>>().ok()?;
        return lists
            .iter()
            .map(|refs| {
                let r = refs.first()?;
                match h5.dereference(r).ok()? {
                    ReferencedObject::Dataset(d) => {
                        Some(d.name().trim_start_matches('/').to_string())
                    }
                    _ => None,
                }
            })
            .collect();
    }
    if let Ok(attr) = ds.attr("_Netcdf4Coordinates")
        && let Ok(ids) = attr.read_raw::<i32>()
    {
        return ids
            .iter()
            .map(|id| dimid_names.get(&(*id as i64)).cloned())
            .collect();
    }
    if is_scale && ds.ndim() == 1 {
        return Some(vec![name.to_string()]);
    }
    if ds.ndim() == 0 {
        return Some(vec![]);
    }
    None
}

fn map_dtype(dt: &hdf5::Datatype) -> Option<DType> {
    let order = match dt.byte_order() {
        hdf5::datatype::ByteOrder::LittleEndian => ByteOrder::Little,
        hdf5::datatype::ByteOrder::BigEndian => ByteOrder::Big,
        _ => ByteOrder::NotApplicable,
    };
    let int_size = |s: IntSize| s as usize;
    Some(match dt.to_descriptor().ok()? {
        TypeDescriptor::Integer(s) => DType::new(Kind::Int, int_size(s), order),
        TypeDescriptor::Unsigned(s) => DType::new(Kind::UInt, int_size(s), order),
        TypeDescriptor::Float(FloatSize::U4) => DType::new(Kind::Float, 4, order),
        TypeDescriptor::Float(FloatSize::U8) => DType::new(Kind::Float, 8, order),
        TypeDescriptor::FixedAscii(1) | TypeDescriptor::FixedUnicode(1) => {
            DType::new(Kind::Char, 1, ByteOrder::NotApplicable)
        }
        _ => return None,
    })
}

fn map_pipeline(filters: &[H5Filter], elementsize: usize) -> Result<Pipeline> {
    let stages = filters
        .iter()
        .map(|f| match f {
            H5Filter::Deflate(level) => Ok(Filter::Deflate {
                level: *level as u32,
            }),
            H5Filter::Shuffle => Ok(Filter::Shuffle { elementsize }),
            H5Filter::Fletcher32 => Ok(Filter::Fletcher32),
            other => Err(Error::unsupported(format!("HDF5 filter {other:?}"))),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Pipeline(stages))
}

fn build_array(
    file: &Arc<SourceFile>,
    ds: &hdf5::Dataset,
    name: &str,
    dims: Vec<String>,
    dim_lengths: &HashMap<String, u64>,
    warnings: &mut Vec<String>,
) -> Result<Option<Array>> {
    let dt = ds.dtype().map_err(h5err)?;
    let Some(dtype) = map_dtype(&dt) else {
        warnings.push(format!(
            "{name}: element type {:?} is not served yet",
            dt.to_descriptor().ok()
        ));
        return Ok(None);
    };
    let shape: Vec<u64> = ds
        .shape()
        .iter()
        .zip(&dims)
        .map(|(s, d)| (*s as u64).max(dim_lengths.get(d).copied().unwrap_or(0)))
        .collect();
    let attrs = read_attrs(ds, warnings);

    // `_FillValue` present: clients mask with it, unwritten chunks are 404.
    // Absent: no fill value is advertised (as netCDF readers do), and
    // unwritten chunks are served filled with HDF5's fill value.
    let fill_attr = ds
        .attr("_FillValue")
        .ok()
        .and_then(|a| read_attr_raw(&a, &dt))
        .map(|raw| FillValue::from_raw(&raw, &dtype));
    let (fill_value, unallocated) = match fill_attr {
        Some(fv) => (fv, Unallocated::Missing),
        None => (
            FillValue::Null,
            Unallocated::Fill(raw_fill_value(ds, &dt).unwrap_or_else(|| vec![0; dtype.size])),
        ),
    };

    let layout = ds.layout();
    let (chunks, source): (Vec<u64>, Arc<dyn ArraySource>) = match layout {
        Layout::Chunked => {
            let chunk_shape: Vec<u64> = ds
                .chunk()
                .ok_or_else(|| Error::corrupt("chunked dataset without chunk shape"))?
                .iter()
                .map(|c| *c as u64)
                .collect();
            let pipeline = map_pipeline(&ds.filters(), dtype.size)?;
            let native = pipeline.as_zarr_encoding();
            let chunk_nbytes = chunk_shape.iter().product::<u64>() as usize * dtype.size;
            let source = ChunkedSource {
                file: file.clone(),
                dataset: ds.clone(),
                chunk_shape: chunk_shape.clone(),
                pipeline,
                native,
                chunk_nbytes,
                unallocated,
                index: OnceLock::new(),
            };
            (chunk_shape, Arc::new(source))
        }
        Layout::Contiguous => {
            let rows = rows_per_chunk(&shape, dtype.size);
            let row_bytes = if shape.is_empty() {
                dtype.size as u64
            } else {
                shape[1..].iter().product::<u64>() * dtype.size as u64
            };
            let offset = ds.offset();
            let source = ContiguousSource {
                file: file.clone(),
                base: offset.unwrap_or(0),
                nrows: shape.first().copied().unwrap_or(1),
                rows_per_chunk: rows,
                row_bytes,
                row_stride: row_bytes,
                allocated: offset.is_some(),
                unallocated,
                label: match offset {
                    Some(o) => format!("HDF5 contiguous at offset {o}"),
                    None => "HDF5 contiguous, not allocated".to_string(),
                },
            };
            (first_dim_chunks(&shape, rows), Arc::new(source))
        }
        Layout::Compact => {
            // Small data stored in the object header: read it whole.
            // (The product over an empty shape is 1, which covers scalars.)
            let nbytes = shape.iter().product::<u64>() as usize * dtype.size;
            let mut raw = vec![0u8; nbytes];
            if nbytes > 0 {
                let status = hdf5::sync::sync(|| unsafe {
                    H5Dread(
                        ds.id(),
                        dt.id(),
                        H5S_ALL,
                        H5S_ALL,
                        H5P_DEFAULT,
                        raw.as_mut_ptr().cast(),
                    )
                });
                if status < 0 {
                    return Err(Error::other("could not read compact dataset"));
                }
            }
            let chunks: Vec<u64> = shape.iter().map(|s| (*s).max(1)).collect();
            raw.resize(chunks.iter().product::<u64>() as usize * dtype.size, 0);
            (
                chunks,
                Arc::new(InlineSource {
                    raw,
                    label: "HDF5 compact (in object header)".to_string(),
                }),
            )
        }
        #[allow(unreachable_patterns)]
        other => {
            warnings.push(format!("{name}: layout {other:?} is not served yet"));
            return Ok(None);
        }
    };

    Ok(Some(Array {
        name: name.to_string(),
        dims,
        shape,
        chunks,
        dtype,
        fill_value,
        attrs,
        source,
    }))
}

#[derive(Clone, Copy, Debug)]
struct ChunkLoc {
    addr: u64,
    size: u64,
    filter_mask: u32,
}

/// An HDF5 chunked dataset. The chunk index is read lazily, on the first
/// chunk request, so opening a file only costs its metadata.
struct ChunkedSource {
    file: Arc<SourceFile>,
    dataset: hdf5::Dataset,
    chunk_shape: Vec<u64>,
    pipeline: Pipeline,
    native: Option<Encoding>,
    chunk_nbytes: usize,
    unallocated: Unallocated,
    index: OnceLock<std::result::Result<HashMap<Vec<u64>, ChunkLoc>, String>>,
}

impl ChunkedSource {
    fn index(&self) -> Result<&HashMap<Vec<u64>, ChunkLoc>> {
        self.index
            .get_or_init(|| {
                let mut map = HashMap::new();
                let chunk_shape = &self.chunk_shape;
                self.dataset
                    .chunks_visit(|info| {
                        let key: Vec<u64> = info
                            .offset
                            .iter()
                            .zip(chunk_shape)
                            .map(|(o, c)| *o / (*c).max(1))
                            .collect();
                        map.insert(
                            key,
                            ChunkLoc {
                                addr: info.addr,
                                size: info.size,
                                filter_mask: info.filter_mask,
                            },
                        );
                        0
                    })
                    .map_err(|e| format!("reading chunk index: {e}"))?;
                Ok(map)
            })
            .as_ref()
            .map_err(|e| Error::other(e.clone()))
    }
}

impl ArraySource for ChunkedSource {
    fn native_encoding(&self) -> Option<Encoding> {
        self.native.clone()
    }

    fn fetch(&self, idx: &[u64], prefer_native: bool) -> Result<Chunk> {
        let Some(loc) = self.index()?.get(idx).copied() else {
            return Ok(match &self.unallocated {
                Unallocated::Missing => Chunk::Missing,
                Unallocated::Fill(element) => {
                    Chunk::Raw(element.repeat(self.chunk_nbytes / element.len().max(1)))
                }
            });
        };
        let bytes = self.file.read_at(loc.addr, loc.size as usize)?;
        if prefer_native && loc.filter_mask == 0 && self.native.is_some() {
            return Ok(Chunk::Native(bytes));
        }
        let raw = self.pipeline.decode(bytes, loc.filter_mask)?;
        if raw.len() != self.chunk_nbytes {
            return Err(Error::corrupt(format!(
                "chunk {idx:?} decodes to {} bytes, expected {}",
                raw.len(),
                self.chunk_nbytes
            )));
        }
        Ok(Chunk::Raw(raw))
    }

    fn describe(&self) -> String {
        let pipeline: Vec<String> = self.pipeline.0.iter().map(|f| format!("{f:?}")).collect();
        let count = self
            .index()
            .map(|i| i.len().to_string())
            .unwrap_or_else(|e| format!("? ({e})"));
        format!(
            "HDF5 chunked, {count} chunks stored, filters [{}]",
            pipeline.join(", ")
        )
    }
}

/// HDF5's fill value of a dataset, in the file's byte order.
fn raw_fill_value(ds: &hdf5::Dataset, dt: &hdf5::Datatype) -> Option<Vec<u8>> {
    hdf5::sync::sync(|| unsafe {
        let dcpl = H5Dget_create_plist(ds.id());
        if dcpl < 0 {
            return None;
        }
        let mut status = H5D_fill_value_t::H5D_FILL_VALUE_ERROR;
        let mut buf = vec![0u8; dt.size()];
        let ok = H5Pfill_value_defined(dcpl, &mut status) >= 0
            && status != H5D_fill_value_t::H5D_FILL_VALUE_UNDEFINED
            && status != H5D_fill_value_t::H5D_FILL_VALUE_ERROR
            && H5Pget_fill_value(dcpl, dt.id(), buf.as_mut_ptr().cast()) >= 0;
        H5Pclose(dcpl);
        ok.then_some(buf)
    })
}

/// Read an attribute converted to `dt` (typically the dataset's file type).
fn read_attr_raw(attr: &Attribute, dt: &hdf5::Datatype) -> Option<Vec<u8>> {
    let n = attr.space().ok()?.size().max(1);
    let mut buf = vec![0u8; n * dt.size()];
    let status =
        hdf5::sync::sync(|| unsafe { H5Aread(attr.id(), dt.id(), buf.as_mut_ptr().cast()) });
    (status >= 0).then_some(buf)
}

fn attr_string(loc: &Location, name: &str) -> Option<String> {
    let attr = loc.attr(name).ok()?;
    match read_attr(&attr)? {
        Value::String(s) => Some(s),
        _ => None,
    }
}

fn read_attrs(loc: &Location, warnings: &mut Vec<String>) -> Map<String, Value> {
    let mut out = Map::new();
    for name in loc.attr_names().unwrap_or_default() {
        if HIDDEN_ATTRS.contains(&name.as_str()) {
            continue;
        }
        match loc.attr(&name).ok().and_then(|a| read_attr(&a)) {
            Some(v) => {
                out.insert(name, v);
            }
            None => warnings.push(format!("attribute {name}: type not served yet")),
        }
    }
    out
}

fn collapse(values: Vec<Value>) -> Value {
    if values.len() == 1 {
        values.into_iter().next().unwrap()
    } else {
        Value::Array(values)
    }
}

fn read_attr(attr: &Attribute) -> Option<Value> {
    fn nums<T: hdf5::H5Type + Copy>(a: &Attribute, f: impl Fn(T) -> Value) -> Option<Value> {
        Some(collapse(
            a.read_raw::<T>().ok()?.into_iter().map(f).collect(),
        ))
    }
    let dt = attr.dtype().ok()?;
    match dt.to_descriptor().ok()? {
        TypeDescriptor::Integer(IntSize::U1) => nums::<i8>(attr, Value::from),
        TypeDescriptor::Integer(IntSize::U2) => nums::<i16>(attr, Value::from),
        TypeDescriptor::Integer(IntSize::U4) => nums::<i32>(attr, Value::from),
        TypeDescriptor::Integer(IntSize::U8) => nums::<i64>(attr, Value::from),
        TypeDescriptor::Unsigned(IntSize::U1) => nums::<u8>(attr, Value::from),
        TypeDescriptor::Unsigned(IntSize::U2) => nums::<u16>(attr, Value::from),
        TypeDescriptor::Unsigned(IntSize::U4) => nums::<u32>(attr, Value::from),
        TypeDescriptor::Unsigned(IntSize::U8) => nums::<u64>(attr, Value::from),
        TypeDescriptor::Float(FloatSize::U4) => nums::<f32>(attr, |v| float_to_json(v as f64)),
        TypeDescriptor::Float(FloatSize::U8) => nums::<f64>(attr, float_to_json),
        TypeDescriptor::FixedAscii(_) | TypeDescriptor::FixedUnicode(_) => {
            let raw = read_attr_raw(attr, &dt)?;
            let strings: Vec<Value> = raw
                .chunks(dt.size().max(1))
                .map(|s| {
                    let end = s.iter().position(|b| *b == 0).unwrap_or(s.len());
                    Value::from(String::from_utf8_lossy(&s[..end]).into_owned())
                })
                .collect();
            Some(collapse(strings))
        }
        TypeDescriptor::VarLenUnicode => Some(collapse(
            attr.read_raw::<VarLenUnicode>()
                .ok()?
                .iter()
                .map(|s| Value::from(s.as_str()))
                .collect(),
        )),
        TypeDescriptor::VarLenAscii => Some(collapse(
            attr.read_raw::<VarLenAscii>()
                .ok()?
                .iter()
                .map(|s| Value::from(s.as_str()))
                .collect(),
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::dimension_ids;

    #[test]
    fn only_dimension_scales_name_dimensions() {
        // As netCDF-C 4.10 writes xarray's files: the data variable carries
        // the id of its first dimension as well. Either order gives `time`.
        let tas = ("tas", false, Some(0));
        let time = ("time", true, Some(0));
        let lat = ("lat", true, Some(1));
        for datasets in [[tas, time, lat], [time, tas, lat], [lat, time, tas]] {
            let ids = dimension_ids(datasets);
            assert_eq!(ids.len(), 2);
            assert_eq!(ids[&0], "time");
            assert_eq!(ids[&1], "lat");
        }
    }
}
