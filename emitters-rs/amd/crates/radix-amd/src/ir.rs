//! Control-flow graph and semantic wave operations.
use crate::reg::{Bank, Operand, Register, Type};
use crate::target::TargetProfile;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Module {
    pub stage: Stage,
    pub profile: TargetProfile,
    pub kernels: Vec<Kernel>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Virtual registers are SSA; physical operands may precolor values.
    Virtual,
    /// All registers are physical; use `verify_phys` to check allocation liveness.
    Physical,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kernel {
    pub name: String,
    pub blocks: Vec<Block>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);
#[derive(Clone, Debug, PartialEq, Eq)]
/// Entry parameters are live-ins; other parameters receive values on each edge.
/// Physical parameters make the same CFG usable after register allocation.
pub struct Param {
    pub reg: Register,
    pub ty: Type,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub id: BlockId,
    pub params: Vec<Param>,
    pub instructions: Vec<Inst>,
    pub terminator: Option<Terminator>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressSpace {
    Kernarg,
    Global,
    Lds,
    /// Per-lane scratch memory.
    Private,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Wave,
    Workgroup,
    Device,
    System,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryEffect {
    Read,
    Write,
    ReadWrite,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    Loads,
    Stores,
    All,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOrder {
    Acquire,
    Release,
    AcquireRelease,
    SequentiallyConsistent,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    ShiftLeft,
    ShiftRight,
    Compare,
    FloatAdd,
    FloatMul,
}
/// Semantic vector operations affect only active EXEC lanes; scalar operations
/// do not grant permission to execute side effects for an empty EXEC mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    SaveExec,
    MaskAnd,
    MaskAndNot,
    RestoreExec,
    Constant(u64),
    /// Load a 64-bit pointer from the kernarg segment at this byte offset.
    KernargPointer {
        offset: u32,
    },
    /// Per-lane workitem id in the X dimension.
    ThreadIdX,
    /// X workgroup id, broadcast to active lanes.
    GroupIdX,
    /// Zero-extend a 32-bit lane value to a 64-bit tuple.
    ZeroExtend32,
    /// Add a uniform 64-bit base pointer and a per-lane 64-bit byte offset.
    GlobalAddress,
    /// IEEE f32 addition, with permission to contract only when requested.
    FloatAdd {
        contract: bool,
    },
    Arithmetic(Arithmetic),
    /// Opaque selected operation, before or after physical allocation. Its only
    /// special-register roles are implicit effect operands; the target-specific
    /// selector is responsible for choosing those effects for its instruction.
    /// VALU mnemonics use the `v_` prefix; their unconstrained scalar/immediate
    /// sources must admit EXEC-predicated VGPR operands for port legalization.
    Selected(String),
    /// EXEC-predicated VGPR copy, one `v_mov_b32` per tuple word.
    VMov,
    Address(AddressSpace),
    /// Vector memory operations execute only for lanes enabled in EXEC.
    Memory {
        space: AddressSpace,
        effect: MemoryEffect,
    },
    Wait {
        completion: Completion,
        space: AddressSpace,
    },
    Fence {
        scope: Scope,
        effect: MemoryEffect,
        order: MemoryOrder,
    },
    WorkgroupBarrier,
}
/// Reads happen before writes; all writes happen simultaneously.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inst {
    pub op: Op,
    pub operands: Vec<Operand>,
}
impl Inst {
    pub(crate) fn is_valu(&self) -> bool {
        match &self.op {
            Op::VMov => true,
            Op::Selected(name) => name.starts_with("v_"),
            Op::Arithmetic(_) => self.operands.iter().any(|o| o.ty.tuple().0 != Bank::Scalar),
            _ => false,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
/// Arguments are simultaneous transfers to the destination parameters.
pub struct Edge {
    pub target: BlockId,
    pub args: Vec<Operand>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Terminator {
    Branch(Edge),
    BranchIf {
        condition: Operand,
        then_edge: Edge,
        else_edge: Edge,
    },
    BranchExecZero {
        zero: Edge,
        nonzero: Edge,
    },
    Return,
}
impl Terminator {
    pub(crate) fn edges(&self) -> Vec<&Edge> {
        match self {
            Self::Branch(e) => vec![e],
            Self::BranchIf {
                then_edge,
                else_edge,
                ..
            } => vec![then_edge, else_edge],
            Self::BranchExecZero { zero, nonzero } => vec![zero, nonzero],
            Self::Return => vec![],
        }
    }
}
