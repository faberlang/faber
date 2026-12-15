//! One bound constants block per stage: the layout, as data.
//!
//! A stage may bind one aligned constants block instead of a separate
//! parameter for each constant ([`BindingSource::Constants`], which is this
//! module's type). The block is a printer's binding contract, not part of the
//! KIR program: [`ConstantSlot`](crate::param::ConstantSlot) and
//! [`Param::Constants`] still describe what a body reads, and this type says
//! where each value lands in the buffer the dispatcher binds.
//!
//! # Layout
//!
//! [`ConstantsBlock::layout`] fills the block in one fixed order:
//!
//! 1. the slots of any [`Param::Constants`], at
//!    [`constant_slot_offset`] so [`Kernel::constant_offset`] stays true;
//! 2. then `Range`, `SlabOrigin`, `Extent` and `Scalar` parameters, in
//!    parameter order, each at the next offset aligned to its [`align`].
//!
//! A buffer is bound as a pointer and a record scalar as its own bytes, so
//! neither is in the block. An extent is one `u32` (four bytes); a window is two `u32` words
//! and a slab origin is two `u64` words (both aligned to eight); a scalar is
//! its [`ScalarType::size_bytes`], used as its alignment too. The block's size
//! is rounded up to eight. A scalar bool is one byte, `0` for false and `1` for true;
//! this is also the encoding for a separately bound scalar bool.
//!
//! [`align`]: ConstantValue::align

use crate::param::{Param, constant_slot_offset};
use crate::types::ScalarType;
use std::fmt;

/// One value in a stage's constants block.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ConstantValue {
    /// A logical extent, one little-endian `u32`.
    Extent { buffer: String, axis: u8 },
    /// A by-value scalar, including a one-byte boolean.
    Scalar { name: String, ty: ScalarType },
    /// The lane window, two little-endian `u32` words `[first, end)`.
    Window(String),
    /// Partition-local slab addressing, two little-endian `u64` words
    /// `[origin, stride]`.
    SlabOrigin { buffer: String },
}

impl ConstantValue {
    /// The value's size in bytes.
    pub fn size(&self) -> u32 {
        match self {
            Self::Extent { .. } => 4,
            Self::Scalar { ty, .. } => ty.size_bytes(),
            Self::Window(_) => 8,
            Self::SlabOrigin { .. } => 16,
        }
    }

    /// The value's alignment in bytes. A scalar is aligned to its own size,
    /// so an eight-byte scalar always lands on an eight-aligned offset.
    pub fn align(&self) -> u32 {
        match self {
            Self::Extent { .. } => 4,
            Self::Scalar { ty, .. } => ty.size_bytes(),
            Self::Window(_) | Self::SlabOrigin { .. } => 8,
        }
    }

    /// What the value is called, for a refusal by name.
    pub fn name(&self) -> &str {
        match self {
            Self::Extent { buffer, .. } | Self::SlabOrigin { buffer } => buffer,
            Self::Scalar { name, .. } => name,
            Self::Window(name) => name,
        }
    }
}

/// One value and its byte offset in the block.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConstantEntry {
    pub offset: u32,
    pub value: ConstantValue,
}

/// The constants block one stage binds: its name, its entries in offset
/// order, and its total size in bytes.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConstantsBlock {
    pub name: String,
    pub entries: Vec<ConstantEntry>,
    pub size: u32,
}

/// Why a constants block has no layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    /// A value's offset or the block's size does not fit in 32 bits.
    Overflow { name: String },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow { name } => {
                write!(f, "constants block `{name}` does not fit in 32 bits")
            }
        }
    }
}

impl std::error::Error for LayoutError {}

/// Round `offset` up to `align`, refusing a `u32` overflow by `name`.
fn align_up(offset: u32, align: u32, name: &str) -> Result<u32, LayoutError> {
    let remainder = offset % align;
    if remainder == 0 {
        return Ok(offset);
    }
    offset
        .checked_add(align - remainder)
        .ok_or_else(|| LayoutError::Overflow {
            name: name.to_owned(),
        })
}

impl ConstantsBlock {
    /// Lay out the block `name` over `params`.
    ///
    /// # Errors
    ///
    /// [`LayoutError::Overflow`] when an offset or the size does not fit in
    /// 32 bits.
    pub fn layout(name: &str, params: &[Param]) -> Result<Self, LayoutError> {
        let mut entries: Vec<ConstantEntry> = Vec::new();
        let mut size = 0u32;
        // The program's own constants slots come first, at the offsets
        // `Kernel::constant_offset` states for them.
        for param in params {
            let Param::Constants { slots, .. } = param else {
                continue;
            };
            for (index, slot) in slots.iter().enumerate() {
                let offset =
                    constant_slot_offset(slots, index).ok_or_else(|| LayoutError::Overflow {
                        name: name.to_owned(),
                    })?;
                let value = match slot {
                    crate::param::ConstantSlot::Window(window) => {
                        ConstantValue::Window(window.clone())
                    }
                    crate::param::ConstantSlot::SlabOrigin { buffer } => {
                        ConstantValue::SlabOrigin {
                            buffer: buffer.clone(),
                        }
                    }
                };
                let end =
                    offset
                        .checked_add(value.size())
                        .ok_or_else(|| LayoutError::Overflow {
                            name: name.to_owned(),
                        })?;
                entries.push(ConstantEntry { offset, value });
                size = size.max(end);
            }
        }
        // Then the remaining inline values, in parameter order.
        let mut place = |value: ConstantValue, size: &mut u32| -> Result<(), LayoutError> {
            let offset = align_up(*size, value.align(), name)?;
            let end = offset
                .checked_add(value.size())
                .ok_or_else(|| LayoutError::Overflow {
                    name: name.to_owned(),
                })?;
            entries.push(ConstantEntry { offset, value });
            *size = end;
            Ok(())
        };
        for param in params {
            match param {
                Param::Range { name: window } => {
                    place(ConstantValue::Window(window.clone()), &mut size)?;
                }
                Param::SlabOrigin { buffer } => {
                    place(
                        ConstantValue::SlabOrigin {
                            buffer: buffer.clone(),
                        },
                        &mut size,
                    )?;
                }
                Param::Extent { buffer, axis } => {
                    place(
                        ConstantValue::Extent {
                            buffer: buffer.clone(),
                            axis: *axis,
                        },
                        &mut size,
                    )?;
                }
                Param::Scalar { name, ty } => {
                    if let crate::types::Type::Scalar(ty) = ty {
                        place(
                            ConstantValue::Scalar {
                                name: name.clone(),
                                ty: *ty,
                            },
                            &mut size,
                        )?;
                    }
                }
                Param::Buffer { .. } | Param::Constants { .. } => {}
            }
        }
        let size = align_up(size, 8, name)?;
        Ok(Self {
            name: name.to_owned(),
            entries,
            size,
        })
    }

    /// Pack into reusable caller-owned storage, clearing and zero-filling the block first.
    /// Each resolver receives the exact byte range required by its entry.
    pub fn pack_into<E>(
        &self,
        out: &mut Vec<u8>,
        mut resolve: impl FnMut(&ConstantValue, &mut [u8]) -> Result<(), E>,
    ) -> Result<(), PackError<E>> {
        out.clear();
        out.resize(self.size as usize, 0);
        for entry in &self.entries {
            let len = entry.value.size() as usize;
            let start = entry.offset as usize;
            let end = start.checked_add(len);
            let Some(end) = end.filter(|end| *end <= out.len()) else {
                return Err(PackError::Bounds {
                    name: entry.value.name().to_owned(),
                    offset: entry.offset,
                    len,
                    size: self.size,
                });
            };
            resolve(&entry.value, &mut out[start..end]).map_err(PackError::Resolve)?;
        }
        Ok(())
    }

    /// The block's bytes: zeroed, with each value written at its offset by
    /// `resolve`.
    ///
    /// # Errors
    ///
    /// [`PackError::Resolve`] when `resolve` refuses a value, and
    /// [`PackError::Length`] when a resolved value's length is not its
    /// [`size`](ConstantValue::size).
    pub fn pack<E>(
        &self,
        mut resolve: impl FnMut(&ConstantValue) -> Result<Vec<u8>, E>,
    ) -> Result<Vec<u8>, PackError<E>> {
        // target: a block is u32 bytes; the length is a host allocation
        let mut bytes = vec![0u8; self.size as usize];
        for entry in &self.entries {
            let value = resolve(&entry.value).map_err(PackError::Resolve)?;
            let expected = entry.value.size();
            if value.len() != expected as usize {
                return Err(PackError::Length {
                    name: entry.value.name().to_owned(),
                    expected,
                    found: value.len(),
                });
            }
            let start = entry.offset as usize;
            let end = start + value.len();
            if end > bytes.len() {
                return Err(PackError::Bounds {
                    name: entry.value.name().to_owned(),
                    offset: entry.offset,
                    len: value.len(),
                    size: self.size,
                });
            }
            bytes[start..end].copy_from_slice(&value);
        }
        Ok(bytes)
    }
}

/// Why a constants block did not pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError<E> {
    /// The resolver refused a value.
    Resolve(E),
    /// A resolved value's length is not the size its entry states.
    Length {
        name: String,
        expected: u32,
        found: usize,
    },
    /// A value runs past the block's size.
    Bounds {
        name: String,
        offset: u32,
        len: usize,
        size: u32,
    },
}

impl<E: fmt::Display> fmt::Display for PackError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Resolve(error) => write!(f, "{error}"),
            Self::Length {
                name,
                expected,
                found,
            } => write!(
                f,
                "constants value `{name}` is {found} bytes, not its {expected}"
            ),
            Self::Bounds {
                name,
                offset,
                len,
                size,
            } => write!(
                f,
                "constants value `{name}` at {offset} runs {len} bytes past the {size}-byte block"
            ),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for PackError<E> {}

#[cfg(test)]
#[path = "constants_block_test.rs"]
mod tests;
