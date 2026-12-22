//! Faber `ascii` runtime newtype.

/// Inline SSO bucket for short [`Ascii`] values.
///
/// Representation only — not a type identity and not a constructor limit.
/// Payloads longer than this go to the heap. `from_byte` always stays here.
const INLINE: usize = 23;

#[derive(Clone, Debug)]
enum Repr {
    Inline { bytes: [u8; INLINE], len: u8 },
    Heap(Box<str>),
}

/// ASCII-only text carrier for Faber `ascii`.
///
/// Unbounded growable cord: `Clone`, not `Copy`. Short payloads stay inline
/// (zero-alloc); longer payloads own a heap buffer. Every constructor
/// enforces an ASCII payload (a strict subset of UTF-8) in debug and release
/// builds, so the stored bytes always form a valid UTF-8 string.
///
/// ```compile_fail
/// fn needs_copy<T: Copy>() {}
/// needs_copy::<faber::Ascii>();
/// ```
#[derive(Clone)]
pub struct Ascii {
    repr: Repr,
}

/// `Debug` is the double-quoted text (`"abc"`), matching how every other Faber
/// text prints inside a composite (pr4); never the representation.
impl std::fmt::Debug for Ascii {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl PartialEq for Ascii {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for Ascii {}

impl PartialOrd for Ascii {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ascii {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl Ascii {
    /// Build an [`Ascii`] value from a string payload of any length.
    ///
    /// # Panics
    ///
    /// Panics if `value` is not ASCII (any byte `>= 0x80`). The ASCII check
    /// is unconditional — in debug *and* release — so a non-ASCII payload is
    /// trapped at the host boundary instead of producing an [`Ascii`] value
    /// that violates its invariant.
    #[must_use]
    pub fn new(value: &str) -> Self {
        assert!(
            value.is_ascii(),
            "ascii payload must be ASCII (0x00..=0x7f), got non-ASCII input"
        );
        Self::from_ascii_bytes(value.as_bytes())
    }

    #[must_use]
    pub fn try_from_textus(text: &str) -> Option<Self> {
        text.is_ascii().then(|| Self::new(text))
    }

    /// WHY: `octeti ↦ ascii` conversio needs a direct bytes→ascii path that fails
    /// on any byte ≥ 128, independent of UTF-8 validity. Going through `textus`
    /// first would conflate ASCII validity with UTF-8 validity. This validates
    /// ASCII directly and constructs the carrier.
    ///
    /// # Panics
    ///
    /// Panics if the byte slice is ASCII-valid but not valid UTF-8. This should
    /// never happen because ASCII is a strict subset of UTF-8.
    #[must_use]
    pub fn try_from_bytes(bytes: &[u8]) -> Option<Self> {
        if !bytes.is_ascii() {
            return None;
        }
        // SAFETY: ASCII is a strict subset of UTF-8, so any ASCII byte
        // sequence is valid UTF-8.
        let text = std::str::from_utf8(bytes).expect("ascii byte slice must be valid utf-8");
        Some(Self::new(text))
    }

    /// Construct a single-byte value with no allocation — the scalar-index
    /// return path (e.g. `Ascii::from_byte(0x61)` yields the `'a'` value).
    ///
    /// # Panics
    ///
    /// Panics if `byte >= 0x80`. The trap fires before construction, so an
    /// [`Ascii`] value can never carry a non-ASCII byte — a value built here
    /// is always valid UTF-8 at `as_str` time.
    #[must_use]
    pub fn from_byte(byte: u8) -> Self {
        assert!(
            byte.is_ascii(),
            "ascii byte must be in 0x00..=0x7f, got 0x{byte:02x}"
        );
        let mut bytes = [0u8; INLINE];
        bytes[0] = byte;
        Self {
            repr: Repr::Inline { bytes, len: 1 },
        }
    }

    /// Construct the one-character value a `textus` scalar index yields: the
    /// i-th Unicode character, carried whole (operator ruling 2026-10-10, need
    /// 6fea2977; the MIR runner's `ascii<1>` cell holds it the same way). Unlike
    /// [`Ascii::new`] and [`Ascii::from_byte`] this accepts any scalar; the
    /// stored bytes are the character's UTF-8 form, so `as_str` stays valid.
    /// Zero-alloc: a scalar is at most four bytes.
    #[must_use]
    pub fn from_char(c: char) -> Self {
        let mut bytes = [0u8; INLINE];
        let len = c.encode_utf8(&mut bytes).len();
        Self {
            repr: Repr::Inline {
                bytes,
                len: u8::try_from(len).expect("a scalar's UTF-8 form fits in u8"),
            },
        }
    }

    /// The single byte of a one-byte value, or `None` for empty/multi-byte.
    #[must_use]
    pub fn to_byte(&self) -> Option<u8> {
        match self.as_bytes() {
            [byte] => Some(*byte),
            _ => None,
        }
    }

    #[must_use]
    pub fn to_textus(&self) -> String {
        self.as_str().to_owned()
    }

    fn from_ascii_bytes(payload: &[u8]) -> Self {
        if payload.len() <= INLINE {
            let mut bytes = [0u8; INLINE];
            bytes[..payload.len()].copy_from_slice(payload);
            Self {
                repr: Repr::Inline {
                    bytes,
                    len: u8::try_from(payload.len())
                        .expect("inline ASCII payload length must fit in u8"),
                },
            }
        } else {
            let text = std::str::from_utf8(payload).expect("ascii payload must be valid utf-8");
            Self {
                repr: Repr::Heap(text.into()),
            }
        }
    }

    /// Borrow the initialized UTF-8 bytes of this ASCII value without copying.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.repr {
            Repr::Inline { bytes, len } => &bytes[..*len as usize],
            Repr::Heap(text) => text.as_bytes(),
        }
    }

    fn as_str(&self) -> &str {
        // SAFETY: every constructor guarantees an ASCII payload, which is a
        // strict subset of UTF-8, so the stored slice is always valid UTF-8.
        match &self.repr {
            Repr::Inline { bytes, len } => std::str::from_utf8(&bytes[..*len as usize])
                .expect("ascii payload must be valid utf-8"),
            Repr::Heap(text) => text,
        }
    }
}

impl std::fmt::Display for Ascii {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(crate::display::text_payload(self.as_ref()))
    }
}

impl std::ops::Deref for Ascii {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for Ascii {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

#[cfg(test)]
#[path = "ascii_test.rs"]
mod tests;
