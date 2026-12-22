//! Target-specific mapping from register tuples to hardware register units.
use crate::reg::{Bank, PReg, Special};
use crate::target::{AccumAlias, TargetProfile};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum File {
    Scalar,
    Vector,
    Accum,
    Special(Special),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Unit(File, u32);

/// Shared-pool AGPR indices are relative to the aligned end of the VGPR file.
/// Allocation can use the profile's worst-case end; verification uses the actual
/// reported end the descriptor would use. Special units never enter either pool.
pub(crate) struct Layout {
    accum_offset: Option<u32>,
}
impl Layout {
    pub(crate) fn new(profile: &TargetProfile, vgprs: u16) -> Self {
        let accum_offset = profile.accum.and_then(|accum| match accum.alias {
            AccumAlias::Separate => None,
            AccumAlias::SharedPool {
                offset_alignment,
                minimum_offset,
                ..
            } => {
                let alignment = u32::from(offset_alignment);
                Some(
                    (u32::from(vgprs).div_ceil(alignment) * alignment)
                        .max(u32::from(minimum_offset)),
                )
            }
        });
        Self { accum_offset }
    }

    /// Source-level units are bank-local, independent of reported allocation.
    pub(crate) fn bank_units(reg: PReg) -> impl Iterator<Item = Unit> {
        Self { accum_offset: None }.units(reg)
    }

    pub(crate) fn units(&self, reg: PReg) -> impl Iterator<Item = Unit> + use<> {
        let (file, index, width) = match reg {
            PReg::Special(s) => (File::Special(s), 0, 1),
            PReg::General { bank, index, width } => {
                let (file, base) = match bank {
                    Bank::Scalar => (File::Scalar, 0),
                    Bank::Vector => (File::Vector, 0),
                    Bank::Accum => self
                        .accum_offset
                        .map_or((File::Accum, 0), |base| (File::Vector, base)),
                };
                (file, base + u32::from(index), u32::from(width))
            }
        };
        (index..index + width).map(move |i| Unit(file, i))
    }
}
