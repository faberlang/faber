//! Faber `octeti<N>` runtime carrier: length plus `N` bytes.
//!
//! Distinct from unbounded `Vec<u8>` (bare `octeti`). Runtime `len` is `0..=N`;
//! spare `len..N` is unreadable. Overflow on append/grow fails closed — no
//! truncate, no silent realloc. No ASCII-byte invariant: any `u8` is a legal
//! payload. `[i]` is the live byte return.

/// Recoverable overflow when a payload would exceed declared `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OctetiNOverflow {
    /// Declared capacity `N`.
    pub capacity: usize,
    /// Attempted total length that did not fit.
    pub attempted: usize,
}

/// Bounded byte buffer `octeti<N>`: `len` plus `N` bytes.
///
/// `N` is type identity. [`OctetiN<1>`] is [`Copy`]; other `N` are [`Clone`]
/// only. Unbounded `Vec<u8>` is a different type.
///
/// ```
/// fn needs_copy<T: Copy>() {}
/// needs_copy::<faber::OctetiN<1>>();
/// ```
#[derive(Clone)]
pub struct OctetiN<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

impl Copy for OctetiN<1> {}

impl<const N: usize> PartialEq for OctetiN<N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl<const N: usize> Eq for OctetiN<N> {}

impl<const N: usize> std::fmt::Debug for OctetiN<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OctetiN")
            .field("n", &N)
            .field("payload", &self.as_bytes())
            .finish()
    }
}

/// A bounded byte buffer prints as its live bytes in hex — `[0x01, 0x02]` —
/// the form every target prints for a `list<b8>` value.
impl<const N: usize> std::fmt::Display for OctetiN<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[")?;
        for (index, byte) in self.as_bytes().iter().enumerate() {
            if index > 0 {
                f.write_str(", ")?;
            }
            write!(f, "0x{byte:02x}")?;
        }
        f.write_str("]")
    }
}

impl<const N: usize> OctetiN<N> {
    /// Empty value: `len == 0`. Spare `0..N` stays unreadable.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            bytes: [0u8; N],
            len: 0,
        }
    }

    /// Build from a byte payload of length `≤ N`.
    ///
    /// Returns [`Err`] if `value.len() > N` (overflow uses declared `N`; no
    /// truncate). Any byte value is legal — there is no ASCII check.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn new(value: &[u8]) -> Result<Self, OctetiNOverflow> {
        if value.len() > N {
            return Err(OctetiNOverflow {
                capacity: N,
                attempted: value.len(),
            });
        }
        let mut bytes = [0u8; N];
        bytes[..value.len()].copy_from_slice(value);
        Ok(Self {
            bytes,
            len: value.len(),
        })
    }

    /// Append one byte. Fails closed when `len == N`.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn appende(&mut self, byte: u8) -> Result<(), OctetiNOverflow> {
        if self.len >= N {
            return Err(OctetiNOverflow {
                capacity: N,
                attempted: self.len.saturating_add(1),
            });
        }
        self.bytes[self.len] = byte;
        self.len += 1;
        Ok(())
    }

    /// Remove and return the last byte, restoring its slot to typed zero.
    #[must_use]
    pub fn pop(&mut self) -> Option<u8> {
        let index = self.len.checked_sub(1)?;
        let byte = std::mem::replace(&mut self.bytes[index], 0);
        self.len = index;
        Some(byte)
    }

    /// Remove and return the byte at `index`, keeping only the live prefix.
    #[must_use]
    pub fn remove(&mut self, index: usize) -> Option<u8> {
        if index >= self.len {
            return None;
        }
        let old_len = self.len;
        let byte = self.bytes[index];
        self.bytes.copy_within(index + 1..old_len, index);
        self.bytes[old_len - 1] = 0;
        self.len = old_len - 1;
        Some(byte)
    }

    /// Remove and return the first byte.
    #[must_use]
    pub fn remove_first(&mut self) -> Option<u8> {
        self.remove(0)
    }

    /// Remove and return the last byte.
    #[must_use]
    pub fn remove_last(&mut self) -> Option<u8> {
        self.pop()
    }

    /// Empty the buffer and zero every slot.
    pub fn clear(&mut self) {
        self.bytes.fill(0);
        self.len = 0;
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
        i64::try_from(self.len).expect("octet payload length must fit in i64")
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

    /// Initialized prefix only. Spare `len..N` is not in this slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    /// Mutably borrow only initialized bytes; spare `len..N` remains inaccessible.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes[..self.len]
    }

    /// Byte `[i]`. Spare `len..N` is not a readable index.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<u8> {
        self.as_bytes().get(i).copied()
    }

    /// Bounded → unbounded: copy the valid prefix.
    #[must_use]
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn to_octeti(&self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }

    /// Unbounded → bounded: fail closed when `len > N`.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn try_from_octeti(bytes: &[u8]) -> Result<Self, OctetiNOverflow> {
        Self::new(bytes)
    }
}

impl OctetiN<1> {
    /// Construct a one-byte `octeti<1>` with no allocation.
    #[must_use]
    pub fn from_byte(byte: u8) -> Self {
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

impl<const N: usize> From<&OctetiN<N>> for Vec<u8> {
    fn from(value: &OctetiN<N>) -> Self {
        value.to_octeti()
    }
}

impl<const N: usize> From<OctetiN<N>> for Vec<u8> {
    fn from(value: OctetiN<N>) -> Self {
        value.to_octeti()
    }
}

impl<const N: usize> TryFrom<&[u8]> for OctetiN<N> {
    type Error = OctetiNOverflow;

    fn try_from(value: &[u8]) -> Result<Self, Self::Error> {
        Self::try_from_octeti(value)
    }
}

impl<const N: usize> TryFrom<&Vec<u8>> for OctetiN<N> {
    type Error = OctetiNOverflow;

    fn try_from(value: &Vec<u8>) -> Result<Self, Self::Error> {
        Self::try_from_octeti(value)
    }
}

impl<const N: usize> std::ops::Deref for OctetiN<N> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

impl<const N: usize> AsRef<[u8]> for OctetiN<N> {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

#[cfg(test)]
#[path = "octeti_bounded_test.rs"]
mod tests;
