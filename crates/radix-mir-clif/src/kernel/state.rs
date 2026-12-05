//! Pure entry-state machine for `KernelLowerer`.
//!
//! The kernel executor's entry shape is fixed once its block parameters are bound: a chunk
//! executor carries a lane interval, descriptor base and status pointer; an internal scalar
//! helper carries a status pointer and, when it reads captured tensors, the same descriptor
//! base. The machine below binds that shape in one transition, so a lowerer can never observe
//! a half-bound entry, and keeps its handle type generic so `lower_proof_test.rs` can exercise
//! every transition without Cranelift.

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

#[cfg(test)]
#[path = "lower_proof_test.rs"]
mod lower_proof_test;
