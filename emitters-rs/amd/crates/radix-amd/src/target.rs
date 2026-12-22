//! Wave-machine resources and allocation constraints.
use crate::reg::{Bank as RegisterBank, Operand, Register};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveWidth {
    Wave32,
    Wave64,
}
impl WaveWidth {
    pub const fn mask_words(self) -> u8 {
        match self {
            Self::Wave32 => 1,
            Self::Wave64 => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Accumulator and vector namespaces are distinct, or occupy a shared pool.
pub enum AccumAlias {
    Separate,
    SharedPool {
        offset_alignment: u16,
        minimum_offset: u16,
        ceiling: u16,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bank {
    pub count: u16,
    pub granule: u16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccumBank {
    pub bank: Bank,
    pub alias: AccumAlias,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetProfile {
    pub name: &'static str,
    pub wave: WaveWidth,
    pub sgpr: Bank,
    pub vgpr: Bank,
    pub accum: Option<AccumBank>,
    pub special: SpecialUnits,
    pub valu_sgpr_ports: u8,
    pub valu_literal_ports: u8,
    /// Shared limit on explicit SGPR and immediate sources combined.
    pub valu_constant_bus_ports: u8,
    /// Supported tuple widths; each tuple is aligned to its width.
    pub tuple_widths: &'static [u8],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialUnits {
    pub exec: bool,
    pub vcc: bool,
    pub scc: bool,
    pub m0: bool,
}
impl TargetProfile {
    pub fn gfx942() -> Self {
        Self {
            name: "gfx942",
            wave: WaveWidth::Wave64,
            sgpr: Bank {
                count: 102,
                granule: 8,
            },
            vgpr: Bank {
                count: 256,
                granule: 8,
            },
            accum: Some(AccumBank {
                bank: Bank {
                    count: 256,
                    granule: 8,
                },
                alias: AccumAlias::SharedPool {
                    offset_alignment: 4,
                    minimum_offset: 4,
                    ceiling: 512,
                },
            }),
            special: SpecialUnits {
                exec: true,
                vcc: true,
                scc: true,
                m0: true,
            },
            valu_sgpr_ports: 1,
            valu_literal_ports: 1,
            valu_constant_bus_ports: 1,
            tuple_widths: &[1, 2, 4, 8, 16],
        }
    }
    #[cfg(test)]
    pub(crate) fn wave32() -> Self {
        Self {
            name: "synthetic-wave32",
            wave: WaveWidth::Wave32,
            accum: None,
            ..Self::gfx942()
        }
    }
}

/// The port model shared by legalization and verification; only explicit reads
/// use these ports. Inline constants and literal words both use the constant bus.
#[derive(Clone, Copy, Default)]
pub(crate) struct PortUse {
    sgpr: usize,
    literal: usize,
}
impl PortUse {
    pub(crate) fn add(&mut self, operand: &Operand) {
        if operand.implicit || !operand.access.reads() {
            return;
        }
        if matches!(operand.reg, Register::Literal(_)) {
            self.literal += 1;
        } else if operand.ty.tuple().0 == RegisterBank::Scalar {
            self.sgpr += 1;
        }
    }

    pub(crate) fn fits(self, profile: &TargetProfile) -> bool {
        self.sgpr <= usize::from(profile.valu_sgpr_ports)
            && self.literal <= usize::from(profile.valu_literal_ports)
            && self.sgpr + self.literal <= usize::from(profile.valu_constant_bus_ports)
    }
}
