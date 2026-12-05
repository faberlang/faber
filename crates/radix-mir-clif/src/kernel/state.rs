//! Pure state machines for `KernelLowerer`.
//!
//! Each machine owns one discipline the kernel lowerer used to keep in
//! scattered fields, with transitions that consume the old state and return
//! the new one, so `lower_proof_test.rs` can exercise every path without
//! Cranelift.
//!
//! The kernel executor's entry shape is fixed once its block parameters are bound: a chunk
//! executor carries a lane interval, descriptor base and status pointer; an internal scalar
//! helper carries a status pointer and, when it reads captured tensors, the same descriptor
//! base. The machine below binds that shape in one transition, so a lowerer can never observe
//! a half-bound entry, and keeps its handle type generic so `lower_proof_test.rs` can exercise
//! every transition without Cranelift.

use super::Carrier;

/// Bound entry-parameter shape of one kernel lowerer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum EntryAbi<V> {
    /// The chunk executor: lane loop, descriptor rows, and status exits.
    Chunk {
        /// Exclusive end of this chunk's lane interval.
        lane_end: V,
        /// Base of the packed launch-argument descriptor rows.
        args: V,
        /// Status-record out-pointer.
        status: V,
    },
    /// An internal scalar helper (a reduction term function).
    Internal {
        /// Base of the chunk's descriptor rows. A helper that takes no captured tensors has no
        /// descriptor argument.
        args: Option<V>,
        /// Fault-status out-pointer.
        status: V,
    },
}

impl<V: Copy> EntryAbi<V> {
    /// Base of the packed launch-argument descriptor rows, when present.
    pub(super) fn args(self) -> Option<V> {
        match self {
            Self::Chunk { args, .. } => Some(args),
            Self::Internal { args, .. } => args,
        }
    }

    /// Status-record out-pointer.
    pub(super) fn status(self) -> V {
        match self {
            Self::Chunk { status, .. } | Self::Internal { status, .. } => status,
        }
    }
}

/// One-shot binding state for [`EntryAbi`].
///
/// Starts [`Self::Unbound`] and transitions exactly once to a bound shape; binding an already
/// bound entry is an explicit error rather than an overwrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(super) enum EntryBinding<V> {
    /// Entry parameters have not been bound yet.
    #[default]
    Unbound,
    /// Entry parameters are bound to their fixed shape.
    Bound(EntryAbi<V>),
}

impl<V: Copy> EntryBinding<V> {
    /// Bind the chunk executor's entry parameters.
    pub(super) fn bind_chunk(self, lane_end: V, args: V, status: V) -> Result<Self, String> {
        match self {
            Self::Unbound => Ok(Self::Bound(EntryAbi::Chunk {
                lane_end,
                args,
                status,
            })),
            Self::Bound(_) => Err("kernel entry parameters are already bound".to_owned()),
        }
    }

    /// Bind an internal scalar helper's entry parameters.
    pub(super) fn bind_internal(self, args: Option<V>, status: V) -> Result<Self, String> {
        match self {
            Self::Unbound => Ok(Self::Bound(EntryAbi::Internal { args, status })),
            Self::Bound(_) => Err("kernel entry parameters are already bound".to_owned()),
        }
    }

    /// Bind the trailing internal ABI parameters without indexing an absent descriptor.
    pub(super) fn bind_internal_params(
        self,
        params: &[V],
        takes_args: bool,
    ) -> Result<Self, String> {
        let (status, prefix) = params
            .split_last()
            .ok_or_else(|| "kernel internal entry has no status argument".to_owned())?;
        let args = if takes_args {
            Some(
                *prefix
                    .last()
                    .ok_or_else(|| "kernel internal entry has no descriptor argument".to_owned())?,
            )
        } else {
            None
        };
        self.bind_internal(args, *status)
    }

    /// The bound entry shape, if binding has happened.
    pub(super) fn abi(self) -> Option<EntryAbi<V>> {
        match self {
            Self::Unbound => None,
            Self::Bound(abi) => Some(abi),
        }
    }
}

/// Block-scope map of one lowering pass: MIR block id to emitted block handle.
///
/// A body's blocks are declared once in the pre-pass. Duplicate declarations
/// and reads of undeclared branch targets or body entries return errors.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct BlockScope<M, B> {
    /// MIR block id to emitted block, in declaration order.
    blocks: Vec<(M, B)>,
}

impl<M: Copy + Eq, B: Copy> BlockScope<M, B> {
    /// An empty scope.
    pub(super) fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    /// Declare the emitted handle of one MIR block; a second declaration is
    /// an error rather than a silent rebinding.
    pub(super) fn declare(&mut self, id: M, block: B) -> Result<(), String> {
        if self.blocks.iter().any(|(declared, _)| *declared == id) {
            return Err("MIR block is declared twice".to_owned());
        }
        self.blocks.push((id, block));
        Ok(())
    }

    /// Look up a block, refusing malformed MIR targets.
    pub(super) fn declared(&self, id: M) -> Result<B, String> {
        self.blocks
            .iter()
            .find(|(declared, _)| *declared == id)
            .map(|(_, block)| *block)
            .ok_or_else(|| "MIR block target is not declared".to_owned())
    }
}

/// Scalar-slot binding table of one lowering pass: a local or temp slot to its
/// carrier variable.
///
/// Declaration is idempotent — a body may name the same slot twice (a
/// parameter also listed as a local) and the first binding wins — and reads go
/// through typed accessors instead of raw map gets, so a slot that carries no
/// scalar (a tensor parameter, an aggregate) is `None`, never a panic.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct SlotTable<K, V> {
    /// Declared slots by their key, first binding wins.
    slots: Vec<(K, (V, Carrier))>,
}

impl<K: Copy + Eq, V: Copy> SlotTable<K, V> {
    /// An empty table.
    pub(super) fn new() -> Self {
        Self { slots: Vec::new() }
    }

    /// Bind one slot to its carrier variable; re-declaring a slot keeps the
    /// first binding.
    pub(super) fn ensure_declared(&mut self, key: K, variable: V, carrier: Carrier) {
        if !self.slots.iter().any(|(declared, _)| *declared == key) {
            self.slots.push((key, (variable, carrier)));
        }
    }

    /// The slot's variable and carrier, when the slot carries a scalar.
    pub(super) fn binding(&self, key: K) -> Option<(V, Carrier)> {
        self.slots
            .iter()
            .find(|(declared, _)| *declared == key)
            .map(|(_, binding)| *binding)
    }

    /// Whether any slot is declared.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Live-bucket discipline of the grouped-reduction helpers.
///
/// A grouped reduction allocates a bucket set (`grouped.new`) and every exit
/// frees whatever is still live (`grouped.free` accepts the null of an
/// already-released state). The machine types the one silent hazard: entering
/// while a bucket set is still live would leak the first one, so that
/// transition is an explicit error; releasing is total and idempotent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(super) enum GroupedScope {
    /// No bucket set is live (or the last one was released).
    #[default]
    Idle,
    /// A bucket set from `grouped.new` is live.
    Live,
}

impl GroupedScope {
    /// Record that a reduction allocated its bucket set; a still-live bucket
    /// set is a leak, so entering twice is an error.
    pub(super) fn enter(self) -> Result<Self, String> {
        match self {
            Self::Idle => Ok(Self::Live),
            Self::Live => Err("grouped reduction state is already live".to_owned()),
        }
    }

    /// Release the live bucket set before an exit; releasing an idle scope is
    /// the ordinary no-bucket case and stays legal.
    pub(super) fn release(self) -> Self {
        match self {
            Self::Idle | Self::Live => Self::Idle,
        }
    }

    /// Whether a bucket set is live.
    #[cfg(test)]
    pub(super) fn is_live(self) -> bool {
        matches!(self, Self::Live)
    }
}

#[cfg(test)]
#[path = "lower_proof_test.rs"]
mod lower_proof_test;
