//! Ruled two-component native interop layout for `complex<T>`.
//!
//! Complex values cross a native boundary as one contiguous `{ T re; T im; }` struct: the real
//! component at byte offset `0`, the imaginary component at `sizeof(T)`, size and stride
//! `2 * sizeof(T)`, and alignment `alignof(T)`. That image matches C99 `_Complex`, a Rust
//! `#[repr(C)]` pair, Metal `float2`, cuFFT, and Accelerate vDSP for a component `T` with the same
//! width and alignment.
//!
//! [`ComplexAbiLayout::new`] fails closed: a component format that is not byte aligned (such as
//! `float[4, 7]`) has no carrier here, and a component whose native carrier alignment is not
//! established on the target is refused rather than given a guessed alignment. The caller must
//! refuse the path rather than assume a host ABI. Alignment comes from the actual carrier
//! (`alignof(f32)`, `alignof(f64)`, ...), not from the component byte width. The packed byte
//! image keeps the same `[re, im]` order and applies `le` or `be` independently to each component,
//! matching the `via le|be` bulk codecs.
//!
//! Reading these types performs no allocation beyond an explicit encode output and no I/O.

use radix_types::FloatFormat;

/// Components in one packed complex element, in layout order: real, then imaginary.
pub const COMPONENT_COUNT: usize = 2;

/// Byte width of one component when the format is byte aligned, or `None` when it is not.
///
/// The ruled carrier accepts the byte-aligned float widths `8`, `16`, `32`, and `64` bits; other
/// total widths have no contiguous component boundary.
#[must_use]
pub const fn component_width(format: FloatFormat) -> Option<usize> {
    let bits = format.total_bits() as usize;
    if !bits.is_multiple_of(8) {
        return None;
    }
    match bits / 8 {
        1 | 2 | 4 | 8 => Some(bits / 8),
        _ => None,
    }
}

/// `alignof(T)` in bytes for the native carrier of an admitted component width.
///
/// Derives the alignment from the actual carrier type instead of assuming it equals
/// `sizeof(T)`: on 32-bit x86, for example, `f64` is four-byte aligned even though it is eight
/// bytes wide. Returns `None` for a width with no established carrier.
#[must_use]
pub const fn carrier_alignment(component_bytes: usize) -> Option<usize> {
    match component_bytes {
        1 => Some(core::mem::align_of::<u8>()),
        2 => Some(core::mem::align_of::<u16>()),
        4 => Some(core::mem::align_of::<f32>()),
        8 => Some(core::mem::align_of::<f64>()),
        _ => None,
    }
}

/// Ruled `{ T re; T im; }` layout for one byte-aligned component format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComplexAbiLayout {
    format: FloatFormat,
    component_bytes: usize,
    alignment: usize,
}

impl ComplexAbiLayout {
    /// Layout for `format`, or `None` for a component with no byte-aligned carrier.
    ///
    /// Fails closed when the component has no established native carrier alignment on this
    /// target, rather than reporting a guessed alignment.
    #[must_use]
    pub const fn new(format: FloatFormat) -> Option<Self> {
        let component_bytes = match component_width(format) {
            Some(component_bytes) => component_bytes,
            None => return None,
        };
        let alignment = match carrier_alignment(component_bytes) {
            Some(alignment) => alignment,
            None => return None,
        };
        Some(Self {
            format,
            component_bytes,
            alignment,
        })
    }

    /// Component format this layout describes.
    #[must_use]
    pub const fn format(self) -> FloatFormat {
        self.format
    }

    /// `sizeof(T)` in bytes.
    #[must_use]
    pub const fn component_bytes(self) -> usize {
        self.component_bytes
    }

    /// Byte offset of the real component, always `0`.
    #[must_use]
    pub const fn real_offset(self) -> usize {
        0
    }

    /// Byte offset of the imaginary component, `sizeof(T)`.
    #[must_use]
    pub const fn imag_offset(self) -> usize {
        self.component_bytes
    }

    /// `sizeof({ T re; T im; })`, `2 * sizeof(T)`.
    #[must_use]
    pub const fn size(self) -> usize {
        COMPONENT_COUNT * self.component_bytes
    }

    /// Element stride; equal to [`Self::size`] because the layout is packed.
    #[must_use]
    pub const fn stride(self) -> usize {
        self.size()
    }

    /// `alignof(T)` in bytes, derived from the native carrier of the component.
    #[must_use]
    pub const fn alignment(self) -> usize {
        self.alignment
    }
}

/// `#[repr(C)]` two-component carrier for a native interop boundary.
///
/// Field order is the ruled `[re, im]` order, so a Rust consumer and a C `_Complex` of the same
/// component type agree on offsets, size, and alignment. `T` must be the native carrier of the
/// component (for example `f32` or `f64`, or `u16` holding `f16`/`bf16` bits).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexAbi<T> {
    /// Real component at offset `0`.
    pub re: T,
    /// Imaginary component at offset `sizeof(T)`.
    pub im: T,
}

impl<T> ComplexAbi<T> {
    /// Build the carrier from its components in `[re, im]` order.
    #[must_use]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

/// Decode one component from an exact-width chunk, applying `big_endian` to that component.
///
/// Returns `None` for a non-byte-aligned format or a chunk that is not exactly the component
/// width.
#[must_use]
pub fn decode_component(chunk: &[u8], format: FloatFormat, big_endian: bool) -> Option<f64> {
    let width = component_width(format)?;
    if chunk.len() != width {
        return None;
    }
    let mut raw: u64 = 0;
    if big_endian {
        for &byte in chunk {
            raw = (raw << 8) | u64::from(byte);
        }
    } else {
        for (i, &byte) in chunk.iter().enumerate() {
            raw |= u64::from(byte) << (i * 8);
        }
    }
    Some(format.decode_to_f64(raw))
}

/// Encode one component into `out`, applying `big_endian` to that component.
///
/// Appends exactly `sizeof(T)` bytes and returns that width, or appends nothing and returns `None`
/// for a non-byte-aligned format.
pub fn encode_component(
    value: f64,
    format: FloatFormat,
    big_endian: bool,
    out: &mut Vec<u8>,
) -> Option<usize> {
    let width = component_width(format)?;
    let raw = format.encode_f64(value);
    if big_endian {
        for i in (0..width).rev() {
            out.push(((raw >> (i * 8)) & 0xFF) as u8);
        }
    } else {
        for i in 0..width {
            out.push(((raw >> (i * 8)) & 0xFF) as u8);
        }
    }
    Some(width)
}

/// Decode exactly one packed `[re, im]` element, requiring `layout.size()` bytes.
///
/// Returns `None` on a wrong length so a caller can fail closed instead of reading a partial pair.
#[must_use]
pub fn decode_packed(
    bytes: &[u8],
    layout: ComplexAbiLayout,
    big_endian: bool,
) -> Option<(f64, f64)> {
    if bytes.len() != layout.size() {
        return None;
    }
    let re = decode_component(
        &bytes[..layout.component_bytes()],
        layout.format(),
        big_endian,
    )?;
    let im = decode_component(
        &bytes[layout.component_bytes()..],
        layout.format(),
        big_endian,
    )?;
    Some((re, im))
}

/// Append one packed `[re, im]` element, applying `big_endian` independently to each component.
///
/// Returns the appended byte count (`layout.size()`), or `None` for a layout with no carrier.
pub fn encode_packed(
    re: f64,
    im: f64,
    layout: ComplexAbiLayout,
    big_endian: bool,
    out: &mut Vec<u8>,
) -> Option<usize> {
    let start = out.len();
    encode_component(re, layout.format(), big_endian, out)?;
    encode_component(im, layout.format(), big_endian, out)?;
    Some(out.len() - start)
}

#[cfg(test)]
#[path = "complex_abi_test.rs"]
mod tests;
