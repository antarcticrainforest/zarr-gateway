//! netCDF classic (CDF-1), 64-bit offset (CDF-2) and CDF-5 files.
//!
//! Pure Rust: the header is parsed directly, and every variable maps to
//! plain big-endian byte ranges (fixed-size variables are contiguous,
//! record variables are interleaved per record).

use std::path::Path;
use std::sync::Arc;

use serde_json::{Map, Value};
use zarr_gateway_core::fill::float_to_json;
use zarr_gateway_core::{Array, ByteOrder, DType, Dataset, Error, FillValue, Kind, Result};

use crate::contiguous::{ContiguousSource, Unallocated, first_dim_chunks, rows_per_chunk};
use crate::file::SourceFile;

const NC_DIMENSION: u32 = 0x0A;
const NC_VARIABLE: u32 = 0x0B;
const NC_ATTRIBUTE: u32 = 0x0C;

/// Largest read used to gather several records in one go.
const MAX_SPAN_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NcType {
    Byte,
    Char,
    Short,
    Int,
    Float,
    Double,
    UByte,
    UShort,
    UInt,
    Int64,
    UInt64,
}

impl NcType {
    fn from_code(code: u32) -> Result<Self> {
        Ok(match code {
            1 => NcType::Byte,
            2 => NcType::Char,
            3 => NcType::Short,
            4 => NcType::Int,
            5 => NcType::Float,
            6 => NcType::Double,
            7 => NcType::UByte,
            8 => NcType::UShort,
            9 => NcType::UInt,
            10 => NcType::Int64,
            11 => NcType::UInt64,
            other => return Err(Error::corrupt(format!("unknown netCDF type code {other}"))),
        })
    }

    fn size(&self) -> usize {
        match self {
            NcType::Byte | NcType::Char | NcType::UByte => 1,
            NcType::Short | NcType::UShort => 2,
            NcType::Int | NcType::UInt | NcType::Float => 4,
            NcType::Double | NcType::Int64 | NcType::UInt64 => 8,
        }
    }

    fn dtype(&self) -> DType {
        let kind = match self {
            NcType::Byte | NcType::Short | NcType::Int | NcType::Int64 => Kind::Int,
            NcType::UByte | NcType::UShort | NcType::UInt | NcType::UInt64 => Kind::UInt,
            NcType::Float | NcType::Double => Kind::Float,
            NcType::Char => Kind::Char,
        };
        DType::new(kind, self.size(), ByteOrder::Big)
    }
}

struct Dim {
    name: String,
    len: u64,
}

struct Attr {
    name: String,
    nc_type: NcType,
    raw: Vec<u8>,
    nelems: u64,
}

struct Var {
    name: String,
    dimids: Vec<usize>,
    attrs: Vec<Attr>,
    nc_type: NcType,
    begin: u64,
}

struct Header {
    version: u8,
    numrecs: Option<u64>,
    dims: Vec<Dim>,
    attrs: Vec<Attr>,
    vars: Vec<Var>,
}

/// Cursor over the header bytes.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    version: u8,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        if self.pos + n > self.buf.len() {
            return Err(Error::corrupt("netCDF header ends unexpectedly"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }

    /// NON_NEG: 32 bit in CDF-1/2, 64 bit in CDF-5.
    fn non_neg(&mut self) -> Result<u64> {
        if self.version == 5 {
            self.u64()
        } else {
            Ok(self.u32()? as u64)
        }
    }

    /// OFFSET: 32 bit in CDF-1, 64 bit otherwise.
    fn offset(&mut self) -> Result<u64> {
        if self.version == 1 {
            Ok(self.u32()? as u64)
        } else {
            self.u64()
        }
    }

    fn padded(&mut self, n: usize) -> Result<Vec<u8>> {
        let data = self.take(n)?.to_vec();
        self.take((4 - n % 4) % 4)?;
        Ok(data)
    }

    fn name(&mut self) -> Result<String> {
        let n = self.non_neg()? as usize;
        let bytes = self.padded(n)?;
        String::from_utf8(bytes).map_err(|_| Error::corrupt("netCDF name is not UTF-8"))
    }

    /// A list tag and its element count; ABSENT gives zero elements.
    fn list(&mut self, expected: u32) -> Result<u64> {
        let tag = self.u32()?;
        let n = self.non_neg()?;
        if tag == 0 && n == 0 {
            return Ok(0);
        }
        if tag != expected {
            return Err(Error::corrupt(format!(
                "netCDF header: expected list tag {expected:#x}, found {tag:#x}"
            )));
        }
        Ok(n)
    }

    fn attrs(&mut self) -> Result<Vec<Attr>> {
        let n = self.list(NC_ATTRIBUTE)?;
        let mut out = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let name = self.name()?;
            let nc_type = NcType::from_code(self.u32()?)?;
            let nelems = self.non_neg()?;
            let raw = self.padded(nelems as usize * nc_type.size())?;
            out.push(Attr {
                name,
                nc_type,
                raw,
                nelems,
            });
        }
        Ok(out)
    }
}

fn parse_header(file: &SourceFile) -> Result<Header> {
    // Headers are usually tiny; grow the read until parsing succeeds.
    let mut size = 64 * 1024usize;
    loop {
        let buf = file.read_at_most(0, size)?;
        match parse_header_bytes(&buf) {
            Ok(h) => return Ok(h),
            Err(Error::Corrupt(msg))
                if msg.contains("ends unexpectedly") && (buf.len() as u64) < file.len() =>
            {
                size *= 4;
            }
            Err(e) => return Err(e),
        }
    }
}

fn parse_header_bytes(buf: &[u8]) -> Result<Header> {
    if buf.len() < 4 || &buf[..3] != b"CDF" {
        return Err(Error::corrupt("not a netCDF classic file"));
    }
    let version = buf[3];
    if !matches!(version, 1 | 2 | 5) {
        return Err(Error::unsupported(format!(
            "netCDF classic version {version}"
        )));
    }
    let mut r = Reader {
        buf,
        pos: 4,
        version,
    };
    let numrecs = if version == 5 {
        let v = r.u64()?;
        (v != u64::MAX).then_some(v)
    } else {
        let v = r.u32()?;
        (v != u32::MAX).then_some(v as u64)
    };
    let ndims = r.list(NC_DIMENSION)?;
    let mut dims = Vec::with_capacity(ndims as usize);
    for _ in 0..ndims {
        let name = r.name()?;
        let len = r.non_neg()?;
        dims.push(Dim { name, len });
    }
    let attrs = r.attrs()?;
    let nvars = r.list(NC_VARIABLE)?;
    let mut vars = Vec::with_capacity(nvars as usize);
    for _ in 0..nvars {
        let name = r.name()?;
        let nd = r.non_neg()?;
        let mut dimids = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            let id = r.non_neg()? as usize;
            if id >= dims.len() {
                return Err(Error::corrupt(format!(
                    "{name}: dimension id {id} out of range"
                )));
            }
            dimids.push(id);
        }
        let vattrs = r.attrs()?;
        let nc_type = NcType::from_code(r.u32()?)?;
        let _vsize = r.non_neg()?; // recomputed below; it overflows for big variables
        let begin = r.offset()?;
        vars.push(Var {
            name,
            dimids,
            attrs: vattrs,
            nc_type,
            begin,
        });
    }
    Ok(Header {
        version,
        numrecs,
        dims,
        attrs,
        vars,
    })
}

fn attr_value(attr: &Attr) -> Value {
    if attr.nc_type == NcType::Char {
        let end = attr.raw.iter().rposition(|b| *b != 0).map_or(0, |p| p + 1);
        return Value::from(String::from_utf8_lossy(&attr.raw[..end]).into_owned());
    }
    let size = attr.nc_type.size();
    let values: Vec<Value> = attr
        .raw
        .chunks_exact(size)
        .take(attr.nelems as usize)
        .map(|b| match attr.nc_type {
            NcType::Byte => Value::from(b[0] as i8),
            NcType::UByte => Value::from(b[0]),
            NcType::Short => Value::from(i16::from_be_bytes([b[0], b[1]])),
            NcType::UShort => Value::from(u16::from_be_bytes([b[0], b[1]])),
            NcType::Int => Value::from(i32::from_be_bytes(b.try_into().unwrap())),
            NcType::UInt => Value::from(u32::from_be_bytes(b.try_into().unwrap())),
            NcType::Int64 => Value::from(i64::from_be_bytes(b.try_into().unwrap())),
            NcType::UInt64 => Value::from(u64::from_be_bytes(b.try_into().unwrap())),
            NcType::Float => float_to_json(f32::from_be_bytes(b.try_into().unwrap()) as f64),
            NcType::Double => float_to_json(f64::from_be_bytes(b.try_into().unwrap())),
            NcType::Char => unreachable!(),
        })
        .collect();
    if values.len() == 1 {
        values.into_iter().next().unwrap()
    } else {
        Value::Array(values)
    }
}

fn attrs_to_map(attrs: &[Attr], skip_fill: bool) -> Map<String, Value> {
    attrs
        .iter()
        .filter(|a| !(skip_fill && a.name == "_FillValue"))
        .map(|a| (a.name.clone(), attr_value(a)))
        .collect()
}

pub fn open(path: &Path) -> Result<Dataset> {
    let file = SourceFile::open(path)?;
    let header = parse_header(&file)?;
    let record_dim = header.dims.iter().position(|d| d.len == 0);
    let is_record_var = |v: &Var| record_dim.is_some() && v.dimids.first().copied() == record_dim;
    let per_record_bytes = |v: &Var| -> u64 {
        v.dimids
            .iter()
            .skip(usize::from(is_record_var(v)))
            .map(|d| header.dims[*d].len)
            .product::<u64>()
            * v.nc_type.size() as u64
    };
    let record_vars: Vec<&Var> = header.vars.iter().filter(|v| is_record_var(v)).collect();
    // Records are padded to 4 bytes per variable, except when there is
    // exactly one record variable.
    let recsize: u64 = if record_vars.len() == 1 {
        per_record_bytes(record_vars[0])
    } else {
        record_vars
            .iter()
            .map(|v| per_record_bytes(v).div_ceil(4) * 4)
            .sum()
    };
    let numrecs = match header.numrecs {
        Some(n) => n,
        None => {
            // Streaming file: derive the record count from the file size.
            let first = record_vars.iter().map(|v| v.begin).min().unwrap_or(0);
            file.len()
                .saturating_sub(first)
                .checked_div(recsize)
                .unwrap_or(0)
        }
    };

    let format = match header.version {
        1 => "netcdf3-classic",
        2 => "netcdf3-64bit-offset",
        _ => "netcdf3-cdf5",
    };
    let mut dataset = Dataset {
        format: format.to_string(),
        attrs: attrs_to_map(&header.attrs, false),
        ..Default::default()
    };

    for var in &header.vars {
        let dtype = var.nc_type.dtype();
        let record = is_record_var(var);
        let shape: Vec<u64> = var
            .dimids
            .iter()
            .map(|d| {
                if Some(*d) == record_dim {
                    numrecs
                } else {
                    header.dims[*d].len
                }
            })
            .collect();
        let dims: Vec<String> = var
            .dimids
            .iter()
            .map(|d| header.dims[*d].name.clone())
            .collect();
        let row_bytes = if shape.is_empty() {
            dtype.size as u64
        } else {
            shape[1..].iter().product::<u64>() * dtype.size as u64
        };
        let mut rows = rows_per_chunk(&shape, dtype.size);
        let row_stride = if record { recsize } else { row_bytes };
        if record && rows * row_stride > MAX_SPAN_BYTES {
            rows = (MAX_SPAN_BYTES / row_stride.max(1)).max(1);
        }
        let fill_value = var
            .attrs
            .iter()
            .find(|a| a.name == "_FillValue")
            .map(|a| FillValue::from_raw(&a.raw, &dtype))
            .unwrap_or(FillValue::Null);
        let source = ContiguousSource {
            file: file.clone(),
            base: var.begin,
            nrows: shape.first().copied().unwrap_or(1),
            rows_per_chunk: rows,
            row_bytes,
            row_stride,
            allocated: true,
            unallocated: Unallocated::Missing,
            label: format!(
                "{} at offset {}{}",
                if record { "records" } else { "contiguous" },
                var.begin,
                if record {
                    format!(", record size {recsize}")
                } else {
                    String::new()
                }
            ),
        };
        dataset.arrays.insert(
            var.name.clone(),
            Array {
                name: var.name.clone(),
                dims,
                chunks: first_dim_chunks(&shape, rows),
                shape,
                dtype,
                fill_value,
                attrs: attrs_to_map(&var.attrs, true),
                source: Arc::new(source),
            },
        );
    }
    Ok(dataset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zarr_gateway_core::Chunk;

    /// Hand-written CDF-1 file: dims time (record) and x=3; variables
    /// `x(x)` int and `t(time, x)` short with two records, plus a global
    /// attribute and a `_FillValue`.
    fn sample() -> Vec<u8> {
        fn name(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u32).to_be_bytes());
            out.extend(s.as_bytes());
            out.resize(out.len() + (4 - s.len() % 4) % 4, 0);
        }
        let mut h = b"CDF\x01".to_vec();
        h.extend(2u32.to_be_bytes()); // numrecs
        h.extend(NC_DIMENSION.to_be_bytes());
        h.extend(2u32.to_be_bytes());
        name(&mut h, "time");
        h.extend(0u32.to_be_bytes());
        name(&mut h, "x");
        h.extend(3u32.to_be_bytes());
        // global attributes
        h.extend(NC_ATTRIBUTE.to_be_bytes());
        h.extend(1u32.to_be_bytes());
        name(&mut h, "title");
        h.extend(2u32.to_be_bytes());
        h.extend(5u32.to_be_bytes());
        h.extend(b"hello\0\0\0");
        // variables
        h.extend(NC_VARIABLE.to_be_bytes());
        h.extend(2u32.to_be_bytes());
        name(&mut h, "x");
        h.extend(1u32.to_be_bytes());
        h.extend(1u32.to_be_bytes()); // dimid x
        h.extend([0u8; 8]); // ABSENT attrs
        h.extend(4u32.to_be_bytes()); // NC_INT
        h.extend(12u32.to_be_bytes()); // vsize
        let x_begin_pos = h.len();
        h.extend(0u32.to_be_bytes()); // begin, patched below
        name(&mut h, "t");
        h.extend(2u32.to_be_bytes());
        h.extend(0u32.to_be_bytes());
        h.extend(1u32.to_be_bytes());
        h.extend(NC_ATTRIBUTE.to_be_bytes());
        h.extend(1u32.to_be_bytes());
        name(&mut h, "_FillValue");
        h.extend(3u32.to_be_bytes());
        h.extend(1u32.to_be_bytes());
        h.extend((-1i16).to_be_bytes());
        h.extend([0u8; 2]);
        h.extend(3u32.to_be_bytes()); // NC_SHORT
        h.extend(8u32.to_be_bytes()); // vsize (6 padded to 8)
        let t_begin_pos = h.len();
        h.extend(0u32.to_be_bytes());
        let x_begin = h.len() as u32;
        h[x_begin_pos..x_begin_pos + 4].copy_from_slice(&x_begin.to_be_bytes());
        for v in [10i32, 20, 30] {
            h.extend(v.to_be_bytes());
        }
        let t_begin = h.len() as u32;
        h[t_begin_pos..t_begin_pos + 4].copy_from_slice(&t_begin.to_be_bytes());
        // Single record variable: records are not padded (6 bytes each).
        for v in [1i16, 2, 3, 4, 5, 6] {
            h.extend(v.to_be_bytes());
        }
        h
    }

    #[test]
    fn parses_and_reads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.nc");
        std::fs::write(&path, sample()).unwrap();
        let ds = open(&path).unwrap();
        assert_eq!(ds.format, "netcdf3-classic");
        assert_eq!(ds.attrs["title"], "hello");
        let t = &ds.arrays["t"];
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.dims, vec!["time", "x"]);
        assert_eq!(t.dtype.zarr_v2(), ">i2");
        assert_eq!(t.fill_value, FillValue::Int(-1));
        assert!(!t.attrs.contains_key("_FillValue"));
        let Chunk::Native(bytes) = t.source.fetch(&[0, 0], true).unwrap() else {
            panic!()
        };
        let values: Vec<i16> = bytes[..12]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_be_bytes(*b))
            .collect();
        assert_eq!(values, vec![1, 2, 3, 4, 5, 6]);
        let x = &ds.arrays["x"];
        let Chunk::Native(bytes) = x.source.fetch(&[0], true).unwrap() else {
            panic!()
        };
        assert_eq!(&bytes[..12], &[0, 0, 0, 10, 0, 0, 0, 20, 0, 0, 0, 30]);
    }
}
