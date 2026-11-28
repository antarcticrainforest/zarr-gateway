//! Fill values.

use serde_json::Value;

use crate::dtype::{ByteOrder, DType, Kind};

/// The fill value of an array, as advertised in `.zarray`.
#[derive(Clone, Debug, PartialEq)]
pub enum FillValue {
    /// No fill value (`null`): every chunk is served with real bytes.
    Null,
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    /// Character data (base64 in Zarr v2; we only use it for `|S1`).
    Bytes(Vec<u8>),
}

impl FillValue {
    /// JSON representation following the Zarr v2 spec (`"NaN"`, `"Infinity"`, ...).
    pub fn to_json(&self) -> Value {
        match self {
            FillValue::Null => Value::Null,
            FillValue::Int(v) => Value::from(*v),
            FillValue::UInt(v) => Value::from(*v),
            FillValue::Bool(v) => Value::from(*v),
            FillValue::Float(v) => float_to_json(*v),
            FillValue::Bytes(b) => {
                // Zarr v2 encodes fixed-length bytes fill values as base64.
                Value::from(base64_encode(b))
            }
        }
    }

    /// Interpret `raw` (one element in `dtype`'s byte order) as a fill value.
    pub fn from_raw(raw: &[u8], dtype: &DType) -> FillValue {
        if raw.len() < dtype.size {
            return FillValue::Null;
        }
        let mut b = raw[..dtype.size].to_vec();
        if dtype.order == ByteOrder::Big {
            b.reverse();
        }
        // `b` is now little-endian.
        match (dtype.kind, dtype.size) {
            (Kind::Int, 1) => FillValue::Int(b[0] as i8 as i64),
            (Kind::Int, 2) => FillValue::Int(i16::from_le_bytes([b[0], b[1]]) as i64),
            (Kind::Int, 4) => FillValue::Int(i32::from_le_bytes(b[..4].try_into().unwrap()) as i64),
            (Kind::Int, 8) => FillValue::Int(i64::from_le_bytes(b[..8].try_into().unwrap())),
            (Kind::UInt, 1) => FillValue::UInt(b[0] as u64),
            (Kind::UInt, 2) => FillValue::UInt(u16::from_le_bytes([b[0], b[1]]) as u64),
            (Kind::UInt, 4) => {
                FillValue::UInt(u32::from_le_bytes(b[..4].try_into().unwrap()) as u64)
            }
            (Kind::UInt, 8) => FillValue::UInt(u64::from_le_bytes(b[..8].try_into().unwrap())),
            (Kind::Float, 4) => {
                FillValue::Float(f32::from_le_bytes(b[..4].try_into().unwrap()) as f64)
            }
            (Kind::Float, 8) => FillValue::Float(f64::from_le_bytes(b[..8].try_into().unwrap())),
            (Kind::Bool, _) => FillValue::Bool(b[0] != 0),
            (Kind::Char, _) => FillValue::Bytes(b),
            _ => FillValue::Null,
        }
    }

    /// One element of this fill value encoded in `dtype`, if representable.
    pub fn to_raw(&self, dtype: &DType) -> Option<Vec<u8>> {
        let mut le: Vec<u8> = match (self, dtype.kind, dtype.size) {
            (FillValue::Null, _, _) => return None,
            (FillValue::Int(v), Kind::Int | Kind::UInt, n) => v.to_le_bytes()[..n].to_vec(),
            (FillValue::UInt(v), Kind::Int | Kind::UInt, n) => v.to_le_bytes()[..n].to_vec(),
            (FillValue::Float(v), Kind::Float, 4) => (*v as f32).to_le_bytes().to_vec(),
            (FillValue::Float(v), Kind::Float, 8) => v.to_le_bytes().to_vec(),
            (FillValue::Bool(v), Kind::Bool, _) => vec![*v as u8],
            (FillValue::Bytes(b), Kind::Char, n) => {
                let mut out = b.clone();
                out.resize(n, 0);
                out
            }
            _ => return None,
        };
        if dtype.order == ByteOrder::Big {
            le.reverse();
        }
        Some(le)
    }
}

/// JSON for a float that may be non-finite. Plain JSON has no NaN, so we use
/// the strings Zarr v2 defines; this also keeps the output valid for browsers.
pub fn float_to_json(v: f64) -> Value {
    if v.is_nan() {
        Value::from("NaN")
    } else if v.is_infinite() {
        Value::from(if v > 0.0 { "Infinity" } else { "-Infinity" })
    } else {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    }
}

fn base64_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_float_big_endian() {
        let dt = DType::new(Kind::Float, 4, ByteOrder::Big);
        let fv = FillValue::Float(-999.0);
        let raw = fv.to_raw(&dt).unwrap();
        assert_eq!(raw, (-999.0f32).to_be_bytes());
        assert_eq!(FillValue::from_raw(&raw, &dt), fv);
    }

    #[test]
    fn json_special_values() {
        assert_eq!(FillValue::Float(f64::NAN).to_json(), Value::from("NaN"));
        assert_eq!(FillValue::Int(-1).to_json(), Value::from(-1));
        assert_eq!(
            FillValue::Bytes(b"a".to_vec()).to_json(),
            Value::from("YQ==")
        );
    }
}
