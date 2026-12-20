//! Program container: functions, stack slots, read-only data, imports, and entries.

use crate::ir::{Block, DataId, FuncId, ImportId, SlotId};
use crate::types::Sig;
use serde::{Deserialize, Serialize};

/// A compiled LIR module. It names no target: consumers check
/// [`crate::capability::report`] against their own [`crate::target::Target`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub name: String,
    pub data: Vec<DataObject>,
    pub imports: Vec<Import>,
    pub functions: Vec<Function>,
    pub entries: Vec<Entry>,
}

impl Program {
    /// Look up an internal function by [`FuncId`].
    pub fn function(&self, id: FuncId) -> Option<&Function> {
        self.functions.iter().find(|f| f.id == id)
    }

    /// Look up an external import by [`ImportId`].
    pub fn import(&self, id: ImportId) -> Option<&Import> {
        self.imports.iter().find(|i| i.id == id)
    }

    /// Look up a read-only data object by [`DataId`].
    pub fn data_object(&self, id: DataId) -> Option<&DataObject> {
        self.data.iter().find(|d| d.id == id)
    }
}

/// Read-only static data (string literals, display tables, shape wire blobs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataObject {
    pub id: DataId,
    pub name: String,
    pub align: u32,
    pub readonly: bool,
    /// Optional **authored** linker-section placement obligation (e.g., `".isr_vector"`).
    ///
    /// Canonical lowering leaves this `None`. Compiler-injected optimization or layout
    /// sections do not belong in canonical LIR. When present, must be non-empty printable
    /// non-whitespace ASCII (`0x21..=0x7E`); consumers must honor the placement or
    /// explicitly refuse if unsupported.
    pub section: Option<String>,
    pub bytes: Vec<u8>,
}

/// External runtime import (`faber-rt-v1`).
///
/// Unlike `radix-mir-clif::abi::RuntimeSymbol`, any required `arena: Ptr` parameter
/// is already explicit in `sig.params`. Canonical lowering always emits
/// [`crate::types::CallConv::PlatformC`] for external C/runtime imports; schema 1
/// caps import returns at 1 regardless of `sig.cc`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Import {
    pub id: ImportId,
    pub name: String,
    pub sig: Sig,
}

/// Role of a function-local [`StackSlot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SlotKind {
    /// Ordinary aggregate, union, or address-taken local storage.
    Local,
    /// Caller-allocated buffer passed as an explicit pointer for wide `⇥` returns.
    OutParam,
}

impl SlotKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::OutParam => "out-param",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "local" => Some(Self::Local),
            "out-param" => Some(Self::OutParam),
            _ => None,
        }
    }
}

/// Function-local stack frame allocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackSlot {
    pub id: SlotId,
    pub size: u32,
    pub align: u32,
    pub kind: SlotKind,
}

/// One LIR function in SSA form.
///
/// `blocks[0]` must be `BlockId(0)` and its `params` must match `sig.params` in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Function {
    pub id: FuncId,
    pub name: String,
    pub sig: Sig,
    /// Optional **authored** linker-section placement obligation (e.g., `".ramfunc"`).
    ///
    /// Canonical lowering leaves this `None`. Compiler-injected ELF optimization sections
    /// (such as `".text.hot"` or `".text.unlikely"`) do not belong in canonical LIR. When
    /// present, must be non-empty printable non-whitespace ASCII (`0x21..=0x7E`); consumers
    /// must honor the placement or explicitly refuse if unsupported.
    pub section: Option<String>,
    pub slots: Vec<StackSlot>,
    pub blocks: Vec<Block>,
}

impl Function {
    /// Look up a stack slot by [`SlotId`].
    pub fn slot(&self, id: SlotId) -> Option<&StackSlot> {
        self.slots.iter().find(|s| s.id == id)
    }

    /// Look up a basic block by [`crate::ir::BlockId`].
    pub fn block(&self, id: crate::ir::BlockId) -> Option<&Block> {
        self.blocks.iter().find(|b| b.id == id)
    }
}

/// Exported entry point role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EntryKind {
    Main,
    Test,
    Export,
}

impl EntryKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Test => "test",
            Self::Export => "export",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "main" => Some(Self::Main),
            "test" => Some(Self::Test),
            "export" => Some(Self::Export),
            _ => None,
        }
    }
}

/// Named entry point exported by a [`Program`].
///
/// Faber-facing entries (`Main`, `Test`, `Export`) may reference functions using
/// [`crate::types::CallConv::FaberFast`] (e.g., 2-value `⇥` returns); C-ABI export shims
/// use [`crate::types::CallConv::PlatformC`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub func: FuncId,
    pub kind: EntryKind,
}
