//! Register types and operand constraints.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bank {
    Scalar,
    Vector,
    Accum,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Special {
    Exec,
    Vcc,
    Scc,
    M0,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PReg {
    General { bank: Bank, index: u16, width: u8 },
    Special(Special),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    /// A register tuple, in 32-bit words.
    Reg { bank: Bank, width: u8 },
    /// Wave-wide lane predicate, in 32-bit SGPR words.
    LaneMask { words: u8 },
    /// A uniform one-bit condition, distinct from a lane mask.
    ScalarBool,
}
impl Type {
    /// The general-purpose backing tuple (special registers are modeled separately).
    pub(crate) fn tuple(self) -> (Bank, u8) {
        match self {
            Self::Reg { bank, width } => (bank, width),
            Self::LaneMask { words } => (Bank::Scalar, words),
            Self::ScalarBool => (Bank::Scalar, 1),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Register {
    Virtual(VReg),
    Physical(PReg),
    /// An immediate source operand: inline constant or a 32-bit literal word.
    Literal(u32),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Virtual definitions are SSA; UseDef is for physical read-modify-write
/// operands. Virtual two-address operations use separate tied def/use values.
pub enum Access {
    Use,
    Def,
    UseDef,
}
impl Access {
    pub(crate) fn reads(self) -> bool {
        self != Self::Def
    }
    pub(crate) fn writes(self) -> bool {
        self != Self::Use
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Operand {
    pub reg: Register,
    pub ty: Type,
    pub access: Access,
    pub fixed: Option<PReg>,
    /// Index of the operand that must share its assigned register.
    pub tied: Option<usize>,
    /// An implicit special-register definition denotes a clobber.
    pub implicit: bool,
}
impl Operand {
    pub fn virtual_reg(id: u32, ty: Type, access: Access) -> Self {
        Self {
            reg: Register::Virtual(VReg(id)),
            ty,
            access,
            fixed: None,
            tied: None,
            implicit: false,
        }
    }
}
