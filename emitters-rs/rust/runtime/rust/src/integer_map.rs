//! Randomly seeded integer hashing for generated typed maps.
//!
//! The integer mixer avoids `SipHash` on every lookup and update. Each map still
//! receives a seed from `RandomState`, so its bucket pattern is not fixed across
//! maps or processes; this is not a cryptographic authentication primitive.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};

/// A standard map with fast, randomly seeded hashing for native integer keys.
///
/// Equality, mutation, allocation, and unspecified iteration order remain those
/// of [`HashMap`]. Construct this alias with `default`, not `HashMap::new`.
pub type IntegerMap<K, V> = HashMap<K, V, IntegerBuildHasher>;

#[derive(Clone, Debug)]
pub struct IntegerBuildHasher {
    seed: u64,
}

impl Default for IntegerBuildHasher {
    fn default() -> Self {
        Self {
            seed: RandomState::new().hash_one(0_u64),
        }
    }
}

impl BuildHasher for IntegerBuildHasher {
    type Hasher = IntegerHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        IntegerHasher { state: self.seed }
    }
}

#[derive(Clone, Debug)]
pub struct IntegerHasher {
    state: u64,
}

impl IntegerHasher {
    #[inline]
    fn mix(mut value: u64) -> u64 {
        value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    #[inline]
    fn write_word(&mut self, value: u64) {
        self.state = Self::mix(self.state ^ value);
    }
}

// Integer writes are bit-preserving widening or two's-complement conversions. The
// 128-bit halves and byte fallback keep the public hasher correct for other
// `Hash` implementations; generated integer keys use the one-word methods.
impl Hasher for IntegerHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_word(u64::from(*byte));
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.write_word(u64::from(value));
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.write_word(u64::from(value));
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.write_word(u64::from(value));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.write_word(value);
    }

    #[inline]
    fn write_u128(&mut self, value: u128) {
        let bytes = value.to_le_bytes();
        let low = u64::from_le_bytes(
            bytes[..8]
                .try_into()
                .expect("u128 has a low 64-bit half"),
        );
        let high = u64::from_le_bytes(
            bytes[8..]
                .try_into()
                .expect("u128 has a high 64-bit half"),
        );
        self.write_word(low);
        self.write_word(high);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_word(u64::try_from(value).expect("usize fits in u64"));
    }

    #[inline]
    fn write_i8(&mut self, value: i8) {
        self.write_i64(i64::from(value));
    }

    #[inline]
    fn write_i16(&mut self, value: i16) {
        self.write_i64(i64::from(value));
    }

    #[inline]
    fn write_i32(&mut self, value: i32) {
        self.write_i64(i64::from(value));
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        self.write_word(value.cast_unsigned());
    }

    #[inline]
    fn write_i128(&mut self, value: i128) {
        self.write_u128(value.cast_unsigned());
    }

    #[inline]
    fn write_isize(&mut self, value: isize) {
        self.write_i64(i64::try_from(value).expect("isize fits in i64"));
    }
}
