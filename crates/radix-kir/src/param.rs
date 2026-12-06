//! Kernel parameters, access facts and the extent mapping table.
//!
//! * **`Buffer`:** a bound global buffer with an element type, an [`Access`]
//!   and an [`AlignFact`].
//! * **`Extent { buffer, axis }`:** the bound tensor's *logical* extent. An
//!   extent names its buffer and axis; it is never a string such as
//!   `b0_in_extent2[0]`.
//! * **`Scalar`:** a by-value scalar.
//! * **`Range`:** the lane window used by spanning and partitions.
//!
//! The [`ExtentMap`] is the artifact's mapping table from each logical extent
//! to the binding the dispatcher fills. It covers the resident-transpose case,
//! where the bound buffer is physically `[N, K]` and the body reads logical
//! `[K, N]`: the logical axis and the physical axis differ. With the table the
//! dispatcher computes every launch from bound shapes without replaying
//! planner logic.
//!
//! During migration the parameter order and spaces are pinned to the MIR
//! kernel signature so artifacts stay loadable. Lowering pins a KIR-owned
//! projection of that signature, independently of the emitted parameters.

use crate::types::{ElemType, Type};

/// How a kernel touches a buffer.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
}

impl Access {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::ReadWrite => "read_write",
        }
    }
}

/// What is proven about the alignment of an access. A load never assumes
/// alignment the fact does not prove.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum AlignFact {
    /// Aligned to the element type only.
    Element,
    /// Proven aligned to this many bytes (derived from `Size` divisibility).
    Bytes(u32),
}

/// A logical entry in the shared, eight-aligned constants block.
#[derive(
    Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ConstantSlot {
    /// The lane window `[first, end)`.
    Window(String),
    /// Partition-local slab addressing `[origin, stride]` for a buffer.
    SlabOrigin { buffer: String },
}

impl ConstantSlot {
    /// Number of bytes occupied by this eight-aligned slot.
    pub fn size(&self) -> u32 {
        match self {
            Self::Window(_) => 8,
            Self::SlabOrigin { .. } => 16,
        }
    }
}

/// Byte offset of an existing slot in the constants block.
pub fn constant_slot_offset(slots: &[ConstantSlot], index: usize) -> Option<u32> {
    slots.get(index)?;
    slots[..index]
        .iter()
        .try_fold(0u32, |offset, slot| offset.checked_add(slot.size()))
}

/// A kernel parameter.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Param {
    /// A bound global buffer.
    Buffer {
        name: String,
        elem: ElemType,
        access: Access,
        align: AlignFact,
    },
    /// The logical extent of axis `axis` of the tensor bound to `buffer`.
    Extent {
        buffer: String,
        axis: u8,
    },
    Scalar {
        name: String,
        ty: Type,
    },
    /// The window for spanning and partitions: two `u32` words `[first,
    /// end)`, bound as 8 inline bytes (see [`crate::ir::Expr::RangeOf`]).
    Range {
        name: String,
    },
    /// Partition-local slab addressing for `buffer`: two little-endian `u64`
    /// words `[origin, stride]`, bound as 16 inline bytes (see
    /// [`crate::ir::Expr::SlabOriginOf`]). `[0, 0]` leaves the buffer
    /// globally addressed as a replica.
    SlabOrigin {
        buffer: String,
    },
    /// One aligned constants buffer containing the listed eight-aligned slots.
    Constants {
        name: String,
        slots: Vec<ConstantSlot>,
    },
}

impl Param {
    pub fn buffer(name: &str, elem: impl Into<ElemType>, access: Access) -> Self {
        Self::Buffer {
            name: name.to_owned(),
            elem: elem.into(),
            access,
            align: AlignFact::Element,
        }
    }

    pub fn extent(buffer: &str, axis: u8) -> Self {
        Self::Extent {
            buffer: buffer.to_owned(),
            axis,
        }
    }

    pub fn slab_origin(buffer: &str) -> Self {
        Self::SlabOrigin {
            buffer: buffer.to_owned(),
        }
    }
}

/// The kernel parameters a printer binds as call arguments: a bound global
/// buffer or a by-value record scalar. Extents, the window, slab addressing
/// and the block itself are folded parameters: they ride the stage's constants block
/// ([`BindingSource::Constants`](crate::printer::BindingSource::Constants)),
/// never a per-parameter binding.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BoundParam {
    /// A bound global buffer.
    Buffer {
        name: String,
        elem: ElemType,
        access: Access,
        align: AlignFact,
    },
    /// A by-value record scalar.
    Scalar {
        name: String,
        record: crate::types::Record,
    },
}

impl BoundParam {
    pub fn buffer(name: &str, elem: impl Into<ElemType>, access: Access) -> Self {
        Self::Buffer {
            name: name.to_owned(),
            elem: elem.into(),
            access,
            align: AlignFact::Element,
        }
    }

    pub fn scalar(name: &str, record: crate::types::Record) -> Self {
        Self::Scalar {
            name: name.to_owned(),
            record,
        }
    }

    /// The parameter's bound name.
    pub fn name(&self) -> &str {
        match self {
            Self::Buffer { name, .. } | Self::Scalar { name, .. } => name,
        }
    }

    /// The bound form of a kernel parameter, or `None` for a folded
    /// parameter (numeric `Scalar`, `Extent`, `Range`, `SlabOrigin`, `Constants`)
    /// or an unsupported non-record scalar: folded parameters are
    /// carried by the stage's constants block, never a per-parameter
    /// binding.
    pub fn of(param: &Param) -> Option<Self> {
        match param {
            Param::Buffer {
                name,
                elem,
                access,
                align,
            } => Some(Self::Buffer {
                name: name.clone(),
                elem: elem.clone(),
                access: *access,
                align: *align,
            }),
            Param::Scalar {
                name,
                ty: Type::Record(record),
            } => Some(Self::Scalar {
                name: name.clone(),
                record: record.clone(),
            }),
            Param::Scalar { .. } => None,
            Param::Extent { .. }
            | Param::Range { .. }
            | Param::SlabOrigin { .. }
            | Param::Constants { .. } => None,
        }
    }
}

/// One logical extent and the physical binding axis the dispatcher reads for
/// it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ExtentBinding {
    /// The logical `(buffer, axis)` the body reads.
    pub logical: (String, u8),
    /// The physical binding (by buffer name) and axis the dispatcher fills it
    /// from. Differs from `logical` for a resident-transpose binding.
    pub physical: (String, u8),
}

/// The artifact's mapping table from logical extents to dispatcher bindings.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExtentMap {
    pub entries: Vec<ExtentBinding>,
}

impl ExtentMap {
    fn upsert(&mut self, logical: (String, u8), physical: (String, u8)) {
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|entry| entry.logical == logical)
        {
            existing.physical = physical;
        } else {
            self.entries.push(ExtentBinding { logical, physical });
        }
    }

    /// A map entry for `buffer`'s logical axis read straight from the same
    /// axis of the same binding. Replaces any prior mapping for the same
    /// logical `(buffer, axis)`.
    #[must_use]
    pub fn identity(mut self, buffer: &str, axis: u8) -> Self {
        self.upsert((buffer.to_owned(), axis), (buffer.to_owned(), axis));
        self
    }

    /// A map entry whose physical source differs from its logical axis.
    /// Replaces any prior mapping for the same logical `(buffer, axis)`.
    #[must_use]
    pub fn remapped(mut self, logical: (&str, u8), physical: (&str, u8)) -> Self {
        self.upsert(
            (logical.0.to_owned(), logical.1),
            (physical.0.to_owned(), physical.1),
        );
        self
    }

    pub fn binding(&self, buffer: &str, axis: u8) -> Option<&ExtentBinding> {
        self.entries
            .iter()
            .find(|entry| entry.logical.0 == buffer && entry.logical.1 == axis)
    }
}

#[cfg(test)]
#[path = "param_test.rs"]
mod tests;
