//! Faber `ascii<N>` runtime carrier: length plus `N` bytes.
//!
//! Distinct from unbounded [`crate::Ascii`]. Runtime `len` is `0..=N`; spare
//! `len..N` is unreadable. Overflow on append/grow fails closed — no truncate,
//! no silent realloc. `AsciiN<1>` is always inline [`Copy`] and is what
//! [`AsciiN<1>::from_byte`] constructs.

use crate::Ascii;

/// Recoverable overflow when a payload would exceed declared `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsciiNOverflow {
    /// Declared capacity `N`.
    pub capacity: usize,
    /// Attempted total length that did not fit.
    pub attempted: usize,
}

/// Bounded ASCII cord `ascii<N>`: `len` plus `N` bytes.
///
/// `N` is type identity. [`AsciiN<1>`] is [`Copy`]; other `N` are [`Clone`]
/// only. Unbounded [`Ascii`] is a different type.
///
/// ```
/// fn needs_copy<T: Copy>() {}
/// needs_copy::<faber::AsciiN<1>>();
/// ```
#[derive(Clone)]
pub struct AsciiN<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

impl Copy for AsciiN<1> {}

impl<const N: usize> PartialEq for AsciiN<N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl<const N: usize> Eq for AsciiN<N> {}

/// `Debug` is the double-quoted text (`"abc"`), matching how every other Faber
/// text prints inside a composite (pr4); never the representation or `N`.
impl<const N: usize> std::fmt::Debug for AsciiN<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl<const N: usize> AsciiN<N> {
    /// Empty value: `len == 0`. Spare `0..N` stays unreadable.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            bytes: [0u8; N],
            len: 0,
        }
    }

    /// Build from an ASCII payload of length `≤ N`.
    ///
    /// Returns [`Err`] if `value.len() > N` (overflow uses declared `N`; no
    /// truncate).
    ///
    /// # Panics
    ///
    /// Panics if `value` is not ASCII.
    ///
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn new(value: &str) -> Result<Self, AsciiNOverflow> {
        assert!(
            value.is_ascii(),
            "ascii payload must be ASCII (0x00..=0x7f), got non-ASCII input"
        );
        Self::from_ascii_bytes(value.as_bytes())
    }

    fn from_ascii_bytes(payload: &[u8]) -> Result<Self, AsciiNOverflow> {
        if payload.len() > N {
            return Err(AsciiNOverflow {
                capacity: N,
                attempted: payload.len(),
            });
        }
        let mut bytes = [0u8; N];
        bytes[..payload.len()].copy_from_slice(payload);
        Ok(Self {
            bytes,
            len: payload.len(),
        })
    }

    /// Append one ASCII byte. Fails closed when `len == N`.
    ///
    /// # Panics
    ///
    /// Panics if `byte` is not ASCII.
    ///
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn appende(&mut self, byte: u8) -> Result<(), AsciiNOverflow> {
        assert!(
            byte.is_ascii(),
            "ascii byte must be in 0x00..=0x7f, got 0x{byte:02x}"
        );
        if self.len >= N {
            return Err(AsciiNOverflow {
                capacity: N,
                attempted: self.len.saturating_add(1),
            });
        }
        self.bytes[self.len] = byte;
        self.len += 1;
        Ok(())
    }

    /// Runtime `len`, never `N`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// `longitudo` — same as [`Self::len`], as `i64`.
    ///
    /// # Panics
    ///
    /// Panics when the declared capacity permits a length above [`i64::MAX`].
    #[must_use]
    pub fn longitudo(&self) -> i64 {
        i64::try_from(self.len).expect("ASCII payload length must fit in i64")
    }

    /// Whether `len == 0`.
    #[must_use]
    pub fn vacua(&self) -> bool {
        self.len == 0
    }

    /// Rust empty predicate. Same as [`Self::vacua`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vacua()
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        // Every constructor stores only ASCII, a subset of UTF-8.
        std::str::from_utf8(self.as_bytes()).unwrap_or_else(|_| {
            unreachable!("AsciiN invariant violated: payload must be valid UTF-8")
        })
    }

    /// Scalar `[i]` → `ascii<1>`. Spare `len..N` is not a readable index.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<AsciiN<1>> {
        self.as_bytes().get(i).copied().map(AsciiN::<1>::from_byte)
    }

    /// Bounded → unbounded: copy the valid prefix.
    #[must_use]
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn to_ascii(&self) -> Ascii {
        Ascii::new(self.as_str())
    }

    /// Unbounded → bounded: fail closed when `len > N`.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn try_from_ascii(ascii: &Ascii) -> Result<Self, AsciiNOverflow> {
        Self::new(ascii.as_ref())
    }

    /// Bounded → text: the widening read every cord method below starts
    /// from (the bounded-cord methods run on the widened text, like the
    /// MIR runner's).
    #[must_use]
    pub fn to_textus(&self) -> String {
        self.as_str().to_owned()
    }

    /// `continet`: does the widened text contain the needle.
    #[must_use]
    pub fn continet(&self, needle: String) -> bool {
        self.as_str().contains(&needle)
    }

    /// `initium`: does the widened text start with the needle.
    #[must_use]
    pub fn initium(&self, needle: String) -> bool {
        self.as_str().starts_with(&needle)
    }

    /// `finis`: does the widened text end with the needle.
    #[must_use]
    pub fn finis(&self, needle: String) -> bool {
        self.as_str().ends_with(&needle)
    }

    /// `sectio(lo, hi)`: scalar range `[lo, hi)` of the widened text, a
    /// `String` — the slice widens like every cord method. ASCII stores one
    /// byte per scalar, so the payload indices are scalar indices.
    /// # Panics
    /// When the range is out of bounds for the payload (the runner traps).
    #[must_use]
    pub fn sectio(&self, lo: i64, hi: i64) -> String {
        let payload = self.as_str();
        let len = payload.len();
        let lo = usize::try_from(lo).unwrap_or(usize::MAX);
        let hi = usize::try_from(hi).unwrap_or(usize::MAX);
        if lo > hi || hi > len {
            panic!("ascii slice [{lo}, {hi}) is out of range for the payload");
        }
        payload[lo..hi].to_owned()
    }

    /// `maiuscula`: the widened text in ASCII upper case, a `String`.
    #[must_use]
    pub fn maiuscula(&self) -> String {
        self.as_str().to_ascii_uppercase()
    }
}

impl<const N: usize> PartialOrd for AsciiN<N> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Text order: the payload bytes, byte-for-byte — the same order the
/// widened text compares in.
impl<const N: usize> Ord for AsciiN<N> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

impl AsciiN<1> {
    /// Construct a one-byte `ascii<1>` with no allocation — the scalar-index
    /// return path.
    ///
    /// # Panics
    ///
    /// Panics if `byte >= 0x80`.
    #[must_use]
    pub fn from_byte(byte: u8) -> Self {
        assert!(
            byte.is_ascii(),
            "ascii byte must be in 0x00..=0x7f, got 0x{byte:02x}"
        );
        Self {
            bytes: [byte],
            len: 1,
        }
    }

    /// The single byte of a one-byte value, or `None` for empty.
    #[must_use]
    pub fn to_byte(&self) -> Option<u8> {
        match self.as_bytes() {
            [byte] => Some(*byte),
            _ => None,
        }
    }
}

impl<const N: usize> From<&AsciiN<N>> for Ascii {
    fn from(value: &AsciiN<N>) -> Self {
        value.to_ascii()
    }
}

impl<const N: usize> From<AsciiN<N>> for Ascii {
    fn from(value: AsciiN<N>) -> Self {
        value.to_ascii()
    }
}

impl<const N: usize> TryFrom<&Ascii> for AsciiN<N> {
    type Error = AsciiNOverflow;

    fn try_from(value: &Ascii) -> Result<Self, Self::Error> {
        Self::try_from_ascii(value)
    }
}

impl<const N: usize> std::fmt::Display for AsciiN<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(crate::display::text_payload(self.as_str()))
    }
}

impl<const N: usize> std::ops::Deref for AsciiN<N> {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl<const N: usize> AsRef<str> for AsciiN<N> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

#[cfg(test)]
#[path = "ascii_bounded_test.rs"]
mod tests;
