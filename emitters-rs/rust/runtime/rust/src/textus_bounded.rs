//! Faber `textus<N>` runtime carrier: length plus `N` Unicode scalars, with
//! an inline UTF-8 mirror of the live prefix.
//!
//! Distinct from unbounded `textus` (`String`). Storage is scalar-addressable
//! (UTF-32 equivalent): `[char; N]`, so `[i]` is O(1). Capacity `N` is
//! scalars; the byte budget is `4N`. Runtime `len` is `0..=N`; spare `len..N`
//! is unreadable. Overflow on append/grow fails closed — no truncate, no
//! silent realloc, no UTF-8 heap with a max-length sticker.
//!
//! Beside the scalar slots the value carries `N` inline 4-byte slots holding
//! the packed UTF-8 encoding of the live prefix, plus its byte length. The
//! mirror is written at construction and by every successful mutation, so
//! [`TextusN::as_bytes`] only borrows the initialized prefix: it never
//! copies, allocates or transcodes. The mirror changes the Rust carrier
//! footprint, not Faber capacity, indexing or value semantics.

use crate::AsciiN;

/// Recoverable overflow when a payload would exceed declared `N` scalars.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextusNOverflow {
    /// Declared capacity `N` in Unicode scalars.
    pub capacity: usize,
    /// Attempted total scalar length that did not fit.
    pub attempted: usize,
}

/// Bounded Unicode cord `textus<N>`: `len` plus `N` scalar slots.
///
/// `N` is type identity. Unbounded `textus` (`String`) is a different type.
/// Indexing a stored ASCII scalar returns [`AsciiN<1>`]; a non-ASCII scalar
/// traps.
#[derive(Clone)]
pub struct TextusN<const N: usize> {
    scalars: [char; N],
    len: usize,
    /// Packed UTF-8 mirror of `scalars[..len]`: `4N` contiguous inline
    /// bytes. One scalar's encoding starts right after the previous one, so
    /// it may straddle two slots; `0..byte_len` is live, the rest is spare.
    bytes: [[u8; 4]; N],
    /// Live length of the UTF-8 mirror in bytes, at most `4N`.
    byte_len: usize,
}

/// Write `scalar`'s UTF-8 encoding into the mirror right after the live
/// `byte_len` bytes — packed across slot boundaries, never padded — and
/// return the new live byte length.
///
/// The caller keeps `byte_len <= 4 * len` before the write, so a scalar of
/// at most four bytes always fits inside the `4N` mirror.
fn encode_into(bytes: &mut [[u8; 4]], byte_len: usize, scalar: char) -> usize {
    let mut buffer = [0u8; 4];
    let encoded = scalar.encode_utf8(&mut buffer);
    for (offset, byte) in encoded.bytes().enumerate() {
        let index = byte_len + offset;
        bytes[index / 4][index % 4] = byte;
    }
    byte_len + encoded.len()
}

impl From<char> for TextusN<1> {
    fn from(scalar: char) -> Self {
        let mut bytes = [[0; 4]];
        let byte_len = scalar.encode_utf8(&mut bytes[0]).len();
        Self {
            scalars: [scalar],
            len: 1,
            bytes,
            byte_len,
        }
    }
}

impl<const N: usize> PartialEq for TextusN<N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_scalars() == other.as_scalars()
    }
}

impl<const N: usize> Eq for TextusN<N> {}

impl<const N: usize> std::fmt::Debug for TextusN<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextusN")
            .field("n", &N)
            .field("payload", &self.to_textus())
            .finish()
    }
}

impl<const N: usize> TextusN<N> {
    /// Empty value: `len == 0`. Spare `0..N` stays unreadable.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            scalars: ['\0'; N],
            len: 0,
            bytes: [[0; 4]; N],
            byte_len: 0,
        }
    }

    /// Build from a UTF-8 payload of scalar length `≤ N`.
    ///
    /// Returns [`Err`] if the Unicode scalar count exceeds `N` (overflow uses
    /// declared `N`; no truncate). `N` counts scalars, not UTF-8 bytes.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn new(value: &str) -> Result<Self, TextusNOverflow> {
        let attempted = value.chars().count();
        if attempted > N {
            return Err(TextusNOverflow {
                capacity: N,
                attempted,
            });
        }
        let mut scalars = ['\0'; N];
        let mut bytes = [[0u8; 4]; N];
        let mut byte_len = 0;
        for (i, ch) in value.chars().enumerate() {
            scalars[i] = ch;
            byte_len = encode_into(&mut bytes, byte_len, ch);
        }
        Ok(Self {
            scalars,
            len: attempted,
            bytes,
            byte_len,
        })
    }

    /// Append one Unicode scalar. Fails closed when `len == N`.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn appende(&mut self, scalar: char) -> Result<(), TextusNOverflow> {
        if self.len >= N {
            return Err(TextusNOverflow {
                capacity: N,
                attempted: self.len.saturating_add(1),
            });
        }
        self.scalars[self.len] = scalar;
        self.byte_len = encode_into(&mut self.bytes, self.byte_len, scalar);
        self.len += 1;
        Ok(())
    }

    /// Runtime `len` in scalars, never `N`.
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
        i64::try_from(self.len).expect("text payload length must fit in i64")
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

    /// Initialized scalar prefix. Direct slot access is O(1); spare `len..N`
    /// is not in this slice.
    #[must_use]
    pub fn as_scalars(&self) -> &[char] {
        &self.scalars[..self.len]
    }

    /// Packed UTF-8 bytes of the live prefix, borrowed from the inline
    /// mirror.
    ///
    /// O(1): no copy, no allocation, no transcode. The borrow is tied to
    /// `&self`; only `0..byte_len` is in this slice, spare mirror bytes are
    /// not.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `[[u8; 4]; N]` is `4N` contiguous bytes with no padding,
        // all of them live for as long as `self` is borrowed.
        let mirror =
            unsafe { core::slice::from_raw_parts(self.bytes.as_ptr().cast::<u8>(), 4 * N) };
        &mirror[..self.byte_len]
    }

    /// Scalar `[i]` → `ascii<1>`. Spare `len..N` is not a readable index.
    ///
    /// Direct slot, not a UTF-8 walk.
    ///
    /// # Panics
    ///
    /// Panics if the stored scalar is not ASCII (live non-ASCII trap;
    /// `ascii<1>` cannot carry it).
    #[must_use]
    pub fn get(&self, i: usize) -> Option<AsciiN<1>> {
        let ch = *self.as_scalars().get(i)?;
        let code = u32::from(ch);
        assert!(
            code <= 0x7F,
            "text scalar index traps on non-ASCII scalar U+{code:04X}"
        );
        Some(AsciiN::<1>::from_byte(
            u8::try_from(code).expect("validated ASCII scalar must fit in u8"),
        ))
    }

    /// Bounded → unbounded: copy the valid prefix.
    #[must_use]
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn to_textus(&self) -> String {
        self.as_scalars().iter().collect()
    }

    /// Unbounded → bounded: fail closed when scalar `len > N`.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn try_from_textus(value: &str) -> Result<Self, TextusNOverflow> {
        Self::new(value)
    }

    /// `muta`: every `from` replaced by `to` in the widened text — the
    /// result widens like every cord method.
    #[must_use]
    pub fn replace(&self, from: &str, to: &str) -> String {
        self.to_textus().replace(from, to)
    }

    /// `divide`: the widened text split on the separator, one owned `String`
    /// per piece, as an iterator (the emitted consumers map and collect it).
    /// A separator wider than the text yields the whole text; an empty
    /// separator yields no pieces (the store never splits on nothing).
    #[must_use]
    pub fn split(&self, separator: &str) -> std::vec::IntoIter<String> {
        let pieces = if separator.is_empty() {
            Vec::new()
        } else {
            self.to_textus()
                .split(separator)
                .map(str::to_owned)
                .collect()
        };
        pieces.into_iter()
    }

    /// `recide`: the widened text without surrounding whitespace, a
    /// `String`.
    #[must_use]
    pub fn trim(&self) -> String {
        self.to_textus().trim().to_owned()
    }
}

impl<const N: usize> std::ops::Add for TextusN<N> {
    type Output = TextusN<N>;

    /// Concatenate at the bounded store: the sum is a `textus<N>` and the
    /// capacity applies once there, failing closed on overflow (the same
    /// law every bounded append follows).
    /// # Panics
    /// When the concatenation exceeds `N`.
    fn add(self, other: Self) -> Self::Output {
        let mut sum = self;
        for scalar in other.as_scalars() {
            sum.appende(*scalar).unwrap_or_else(|overflow| {
                panic!(
                    "text concatenation needs {} scalars, capacity is {}",
                    overflow.attempted, overflow.capacity
                )
            });
        }
        sum
    }
}

impl<const N: usize> PartialOrd for TextusN<N> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Text order: the widened texts compare, code point by code point.
impl<const N: usize> Ord for TextusN<N> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_scalars().cmp(other.as_scalars())
    }
}

impl<const N: usize> From<&TextusN<N>> for String {
    fn from(value: &TextusN<N>) -> Self {
        value.to_textus()
    }
}

impl<const N: usize> From<TextusN<N>> for String {
    fn from(value: TextusN<N>) -> Self {
        value.to_textus()
    }
}

impl<const N: usize> TryFrom<&str> for TextusN<N> {
    type Error = TextusNOverflow;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::try_from_textus(value)
    }
}

impl<const N: usize> TryFrom<&String> for TextusN<N> {
    type Error = TextusNOverflow;

    fn try_from(value: &String) -> Result<Self, Self::Error> {
        Self::try_from_textus(value)
    }
}

impl<const N: usize> std::fmt::Display for TextusN<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(crate::display::text_payload(&self.to_textus()))
    }
}

#[cfg(test)]
#[path = "textus_bounded_test.rs"]
mod tests;
