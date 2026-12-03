//! Reading whole arrays and converting their values, for the checks done
//! while building an aggregate.

use zarr_gateway_core::dtype::byteswap_in_place;
use zarr_gateway_core::{Array, ByteOrder, Chunk, DType, Error, Kind, Result};

/// The decoded bytes of chunk `idx`, in `target` byte order, or `None` if
/// the chunk does not exist.
pub fn decoded_chunk(array: &Array, idx: &[u64], target: ByteOrder) -> Result<Option<Vec<u8>>> {
    let mut raw = match array.source.fetch(idx, false)? {
        Chunk::Missing => return Ok(None),
        Chunk::Raw(raw) => raw,
        Chunk::Native(bytes) => {
            let encoding = array.source.native_encoding().ok_or_else(|| {
                Error::other(format!(
                    "{}: native bytes without a native encoding",
                    array.name
                ))
            })?;
            encoding.decode(bytes)?
        }
    };
    if raw.len() != array.chunk_nbytes() {
        return Err(Error::corrupt(format!(
            "{}: chunk {idx:?} has {} bytes, expected {}",
            array.name,
            raw.len(),
            array.chunk_nbytes()
        )));
    }
    if array.dtype.needs_swap_to(target) {
        byteswap_in_place(&mut raw, array.dtype.size);
    }
    Ok(Some(raw))
}

/// One element of the array's fill value in `order`, or zeros.
pub fn fill_element(array: &Array, order: ByteOrder) -> Vec<u8> {
    let dtype = DType::new(array.dtype.kind, array.dtype.size, order);
    array
        .fill_value
        .to_raw(&dtype)
        .unwrap_or_else(|| vec![0; array.dtype.size])
}

/// The whole array decoded, C order, little-endian. Missing chunks are
/// filled with the fill value.
pub fn read_array(array: &Array) -> Result<Vec<u8>> {
    let size = array.dtype.size;
    let total: u64 = array.shape.iter().product();
    let mut out = fill_element(array, ByteOrder::Little).repeat(total as usize);
    if total == 0 {
        return Ok(out);
    }
    let grid = array.chunk_grid();
    let mut idx = vec![0u64; grid.len()];
    loop {
        if let Some(chunk) = decoded_chunk(array, &idx, ByteOrder::Little)? {
            let origin: Vec<u64> = idx.iter().zip(&array.chunks).map(|(i, c)| i * c).collect();
            let count: Vec<u64> = origin
                .iter()
                .zip(&array.shape)
                .zip(&array.chunks)
                .map(|((o, s), c)| (*c).min(s - o))
                .collect();
            let zeros = vec![0; idx.len()];
            copy_box(
                &chunk,
                &array.chunks,
                &zeros,
                &mut out,
                &array.shape,
                &origin,
                &count,
                size,
            );
        }
        // Next chunk index, last dimension fastest.
        let mut d = grid.len();
        loop {
            if d == 0 {
                return Ok(out);
            }
            d -= 1;
            idx[d] += 1;
            if idx[d] < grid[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// Copy the box of `count` elements per dimension from `src` (C order,
/// shape `src_shape`) at `src_origin` into `dst` (shape `dst_shape`) at
/// `dst_origin`. `size` is the element size in bytes.
#[allow(clippy::too_many_arguments)]
pub fn copy_box(
    src: &[u8],
    src_shape: &[u64],
    src_origin: &[u64],
    dst: &mut [u8],
    dst_shape: &[u64],
    dst_origin: &[u64],
    count: &[u64],
    size: usize,
) {
    let n = count.len();
    if n == 0 {
        dst[..size].copy_from_slice(&src[..size]);
        return;
    }
    if count.contains(&0) {
        return;
    }
    let strides = |shape: &[u64]| {
        let mut s = vec![1u64; n];
        for d in (0..n - 1).rev() {
            s[d] = s[d + 1] * shape[d + 1];
        }
        s
    };
    let (ss, ds) = (strides(src_shape), strides(dst_shape));
    let run = count[n - 1] as usize * size;
    let mut idx = vec![0u64; n - 1];
    loop {
        let offset = |origin: &[u64], strides: &[u64]| -> usize {
            let mut o = origin[n - 1] * strides[n - 1];
            for d in 0..n - 1 {
                o += (origin[d] + idx[d]) * strides[d];
            }
            o as usize * size
        };
        let (s, t) = (offset(src_origin, &ss), offset(dst_origin, &ds));
        dst[t..t + run].copy_from_slice(&src[s..s + run]);
        let mut d = n - 1;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            idx[d] += 1;
            if idx[d] < count[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// Little-endian elements of a numeric type as f64.
pub fn to_f64s(raw: &[u8], dtype: &DType) -> Result<Vec<f64>> {
    let size = dtype.size;
    let convert = |b: &[u8]| -> Option<f64> {
        Some(match (dtype.kind, size) {
            (Kind::Float, 4) => f32::from_le_bytes(b.try_into().ok()?) as f64,
            (Kind::Float, 8) => f64::from_le_bytes(b.try_into().ok()?),
            (Kind::Int, 1) => b[0] as i8 as f64,
            (Kind::Int, 2) => i16::from_le_bytes(b.try_into().ok()?) as f64,
            (Kind::Int, 4) => i32::from_le_bytes(b.try_into().ok()?) as f64,
            (Kind::Int, 8) => i64::from_le_bytes(b.try_into().ok()?) as f64,
            (Kind::UInt, 1) => b[0] as f64,
            (Kind::UInt, 2) => u16::from_le_bytes(b.try_into().ok()?) as f64,
            (Kind::UInt, 4) => u32::from_le_bytes(b.try_into().ok()?) as f64,
            (Kind::UInt, 8) => u64::from_le_bytes(b.try_into().ok()?) as f64,
            _ => return None,
        })
    };
    raw.chunks_exact(size)
        .map(|b| {
            convert(b).ok_or_else(|| {
                Error::unsupported(format!("time values of type {}", dtype.zarr_v2()))
            })
        })
        .collect()
}

/// The narrowest of `preferred` (the input's type, little-endian) and
/// `<f8` that holds every value exactly.
pub fn values_dtype(values: &[f64], preferred: &DType) -> DType {
    let fits = |v: f64| -> bool {
        match (preferred.kind, preferred.size) {
            (Kind::Float, 8) => true,
            (Kind::Float, 4) => (v as f32) as f64 == v,
            (Kind::Int, n) if n <= 8 => {
                let max = 2f64.powi(8 * n as i32 - 1);
                v.fract() == 0.0 && v >= -max && v < max && v.abs() < 2f64.powi(53)
            }
            (Kind::UInt, n) if n <= 8 => {
                v.fract() == 0.0 && v >= 0.0 && v < 2f64.powi(8 * n as i32) && v < 2f64.powi(53)
            }
            _ => false,
        }
    };
    if values.iter().all(|v| fits(*v)) {
        preferred.to_little()
    } else {
        DType::f8_le()
    }
}

/// Encode values in `dtype` (little-endian; `values_dtype` checked they fit).
pub fn from_f64s(values: &[f64], dtype: &DType) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * dtype.size);
    for &v in values {
        match (dtype.kind, dtype.size) {
            (Kind::Float, 4) => out.extend((v as f32).to_le_bytes()),
            (Kind::Float, _) => out.extend(v.to_le_bytes()),
            (Kind::Int, n) => out.extend(&(v as i64).to_le_bytes()[..n]),
            (_, n) => out.extend(&(v as u64).to_le_bytes()[..n]),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes() {
        // 2x3 source into a 3x4 destination at (1, 1).
        let src: Vec<u8> = (1..=6).collect();
        let mut dst = vec![0u8; 12];
        copy_box(
            &src,
            &[2, 3],
            &[0, 0],
            &mut dst,
            &[3, 4],
            &[1, 1],
            &[2, 3],
            1,
        );
        assert_eq!(dst, vec![0, 0, 0, 0, 0, 1, 2, 3, 0, 4, 5, 6]);
        // Middle column of the source only, with two-byte elements.
        let src: Vec<u8> = (0..12).collect();
        let mut dst = vec![0u8; 4];
        copy_box(
            &src,
            &[2, 3],
            &[0, 1],
            &mut dst,
            &[2, 1],
            &[0, 0],
            &[2, 1],
            2,
        );
        assert_eq!(dst, vec![2, 3, 8, 9]);
    }

    #[test]
    fn value_types() {
        let i4 = DType::new(Kind::Int, 4, ByteOrder::Big);
        assert_eq!(
            values_dtype(&[0.0, 31.0, -5.0], &i4),
            DType::new(Kind::Int, 4, ByteOrder::Little)
        );
        assert_eq!(values_dtype(&[0.5], &i4), DType::f8_le());
        let raw = from_f64s(&[1.0, -2.0], &DType::new(Kind::Int, 4, ByteOrder::Little));
        assert_eq!(
            to_f64s(&raw, &DType::new(Kind::Int, 4, ByteOrder::Little)).unwrap(),
            vec![1.0, -2.0]
        );
        let f4 = DType::new(Kind::Float, 4, ByteOrder::Little);
        assert_eq!(values_dtype(&[0.1], &f4), DType::f8_le());
        assert_eq!(values_dtype(&[0.5], &f4), f4);
    }
}
