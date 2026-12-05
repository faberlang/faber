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

/// Read policy for scratch-backed tensor bindings, fixed for a kernel entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ScratchPolicy {
    /// A sequential whole-call body observes its own writes.
    WholeCall,
    /// Lanes see their own row stripes, and otherwise the launch snapshot.
    /// Each `(stride, offset)` bounds writes to `[offset + lane * stride,
    /// offset + (lane + 1) * stride)`.
    Lane {
        stripes: handroll::FxHashMap<usize, (i64, i64)>,
    },
}

impl ScratchPolicy {
    pub(super) fn new(
        reads_own_writes: bool,
        stripes: handroll::FxHashMap<usize, (i64, i64)>,
    ) -> Self {
        if reads_own_writes {
            Self::WholeCall
        } else {
            Self::Lane { stripes }
        }
    }

    pub(super) fn reads_own_writes(&self) -> bool {
        matches!(self, Self::WholeCall)
    }

    pub(super) fn stripe(&self, binding: usize) -> Option<(i64, i64)> {
        match self {
            Self::WholeCall => None,
            Self::Lane { stripes } => stripes.get(&binding).copied(),
        }
    }
}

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

/// Tensor-binding state of one lowering pass: which locals name launch
/// bindings, which locals are recorded rebinds of them, and which sinks a
/// bulk result is copy-elided into.
///
/// The machine owns the pass's whole tensor map — bound parameters, rebind
/// records, bulk sinks and the whole-call output buffer — with transitions
/// that validate before they mutate, so the lowerer can never overwrite a
/// binding or drop a rebind: binding one parameter twice is an explicit
/// error (the internal-capture and chunk-seed construction paths were
/// already exclusive), aliasing a parameter is refused (a parameter is a
/// launch binding, not a name), and rebinding one local to two different
/// parameters is refused. The ABI facts of one binding are the generic
/// payload `T`, so `lower_proof_test.rs` walks every reachable state with
/// small handles and no Cranelift.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct TensorBindings<L, M, T> {
    /// Bound tensor parameters by base local, in binding order.
    parameters: Vec<(L, T)>,
    /// Recorded rebinds: an alias local to the parameter local it names.
    aliases: Vec<(L, L)>,
    /// The binding each bulk result is copy-elided into, by result temp.
    bulk_targets: Vec<(M, T)>,
    /// The fresh output buffer of a whole-call kernel that returns a value.
    output: Option<T>,
}

impl<L: Copy + Eq, M: Copy + Eq, T: Clone> TensorBindings<L, M, T> {
    /// An empty binding state.
    pub(super) fn new() -> Self {
        Self {
            parameters: Vec::new(),
            aliases: Vec::new(),
            bulk_targets: Vec::new(),
            output: None,
        }
    }

    /// Bind one tensor parameter; a second binding of one local is a
    /// request error rather than a silent overwrite, and a local that
    /// already carries a rebind record is a name, not a binding.
    pub(super) fn bind_parameter(&mut self, local: L, binding: T) -> Result<(), String> {
        if self.parameter(local).is_some() {
            return Err("tensor parameter is bound twice".to_owned());
        }
        if self.aliases.iter().any(|(aliased, _)| *aliased == local) {
            return Err("tensor rebind local is bound as a parameter".to_owned());
        }
        self.parameters.push((local, binding));
        Ok(())
    }

    /// Record a rebind: `destination` names the parameter `resolved` names.
    /// Aliasing a bound parameter is refused (assigning to a parameter moves
    /// data into the buffer the host reads back, which an alias would drop);
    /// rebinding one local to another parameter is refused; the same rebind
    /// again is a no-op.
    pub(super) fn rebind(&mut self, destination: L, resolved: L) -> Result<(), String> {
        if self.parameter(destination).is_some() {
            return Err("kernel tensor assignment to a parameter".to_owned());
        }
        if let Some((_, previous)) = self
            .aliases
            .iter()
            .find(|(aliased, _)| *aliased == destination)
            && *previous != resolved
        {
            return Err("kernel tensor rebind to another binding".to_owned());
        }
        if self.resolve(destination) != resolved {
            self.aliases.push((destination, resolved));
        }
        Ok(())
    }

    /// The parameter local this local names: its rebind record, or itself.
    pub(super) fn resolve(&self, local: L) -> L {
        self.aliases
            .iter()
            .find(|(aliased, _)| *aliased == local)
            .map_or(local, |(_, resolved)| *resolved)
    }

    /// The launch binding this local names, after rebinds.
    pub(super) fn binding_of(&self, local: L) -> Option<&T> {
        self.parameter(self.resolve(local))
    }

    /// The launch binding this local names as a parameter, without following
    /// rebinds: a rebind records a name, not a write target.
    pub(super) fn parameter(&self, local: L) -> Option<&T> {
        self.parameters
            .iter()
            .find(|(bound, _)| *bound == local)
            .map(|(_, binding)| binding)
    }

    /// The recorded rebind target of one local, when it has one.
    #[cfg(test)]
    pub(super) fn aliases_of(&self, local: L) -> Option<L> {
        self.aliases
            .iter()
            .find(|(aliased, _)| *aliased == local)
            .map(|(_, resolved)| *resolved)
    }

    /// The bulk sink a result temp is copy-elided into.
    pub(super) fn bulk_target(&self, temp: M) -> Option<&T> {
        self.bulk_targets
            .iter()
            .find(|(sink, _)| *sink == temp)
            .map(|(_, binding)| binding)
    }

    /// Record the bulk sink of one result temp; a planning pass names each
    /// temp once, and a second record for one temp replaces it.
    pub(super) fn declare_bulk_target(&mut self, temp: M, binding: T) {
        if let Some(sink) = self.bulk_targets.iter_mut().find(|(sink, _)| *sink == temp) {
            sink.1 = binding;
        } else {
            self.bulk_targets.push((temp, binding));
        }
    }

    /// Every bulk sink, in planning order.
    pub(super) fn bulk_targets(&self) -> impl Iterator<Item = &T> + '_ {
        self.bulk_targets.iter().map(|(_, binding)| binding)
    }

    /// The fresh output buffer of a whole-call kernel that returns a value.
    pub(super) fn output(&self) -> Option<&T> {
        self.output.as_ref()
    }

    /// Bind the whole-call output buffer; at most one launch binding is the
    /// output, and rebinding replaces it.
    pub(super) fn bind_output(&mut self, binding: T) {
        self.output = Some(binding);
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
