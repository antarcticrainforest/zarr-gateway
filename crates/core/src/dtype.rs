//! Element types and byte order.

/// Byte order of multi-byte elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    Little,
    Big,
    /// Single-byte types have no byte order.
    NotApplicable,
}

impl ByteOrder {
    /// Byte order of the machine running the gateway.
    pub fn native() -> Self {
        if cfg!(target_endian = "little") {
            ByteOrder::Little
        } else {
            ByteOrder::Big
        }
    }
}

/// Kind of scalar element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Int,
    UInt,
    Float,
    Bool,
    /// Fixed-size character data (netCDF `char`), served as `|S1`.
    Char,
}

/// An element type: kind, size in bytes and byte order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DType {
    pub kind: Kind,
    pub size: usize,
    pub order: ByteOrder,
}

impl DType {
    pub fn new(kind: Kind, size: usize, order: ByteOrder) -> Self {
        let order = if size <= 1 {
            ByteOrder::NotApplicable
        } else {
            order
        };
        DType { kind, size, order }
    }

    pub fn f4_le() -> Self {
        DType::new(Kind::Float, 4, ByteOrder::Little)
    }

    pub fn f8_le() -> Self {
        DType::new(Kind::Float, 8, ByteOrder::Little)
    }

    pub fn i8_le() -> Self {
        DType::new(Kind::Int, 8, ByteOrder::Little)
    }

    /// Zarr v2 / numpy type string, e.g. `<f4`, `>i2`, `|u1`, `|S1`.
    pub fn zarr_v2(&self) -> String {
        let prefix = match self.order {
            ByteOrder::Little => '<',
            ByteOrder::Big => '>',
            ByteOrder::NotApplicable => '|',
        };
        let code = match self.kind {
            Kind::Int => 'i',
            Kind::UInt => 'u',
            Kind::Float => 'f',
            Kind::Bool => 'b',
            Kind::Char => 'S',
        };
        format!("{prefix}{code}{}", self.size)
    }

    /// The same type in little-endian order.
    pub fn to_little(self) -> Self {
        DType::new(self.kind, self.size, ByteOrder::Little)
    }

    /// Whether data in this type needs swapping to end up in `target` order.
    pub fn needs_swap_to(&self, target: ByteOrder) -> bool {
        self.size > 1
            && self.order != ByteOrder::NotApplicable
            && target != ByteOrder::NotApplicable
            && self.order != target
    }
}

/// Reverse the bytes of every `size`-byte element in place.
pub fn byteswap_in_place(buf: &mut [u8], size: usize) {
    if size <= 1 {
        return;
    }
    for element in buf.chunks_exact_mut(size) {
        element.reverse();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zarr_strings() {
        assert_eq!(
            DType::new(Kind::Float, 4, ByteOrder::Little).zarr_v2(),
            "<f4"
        );
        assert_eq!(DType::new(Kind::Int, 2, ByteOrder::Big).zarr_v2(), ">i2");
        assert_eq!(DType::new(Kind::UInt, 1, ByteOrder::Big).zarr_v2(), "|u1");
        assert_eq!(
            DType::new(Kind::Char, 1, ByteOrder::Little).zarr_v2(),
            "|S1"
        );
    }

    #[test]
    fn swap() {
        let mut b = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        byteswap_in_place(&mut b, 4);
        assert_eq!(b, vec![4, 3, 2, 1, 8, 7, 6, 5]);
        let big = DType::new(Kind::Float, 4, ByteOrder::Big);
        assert!(big.needs_swap_to(ByteOrder::Little));
        assert!(!big.to_little().needs_swap_to(ByteOrder::Little));
    }
}
