//! Descriptive tensor placement and explicit-transfer policy for MIR consumers.
//!
//! Rows distinguish descriptor representation from reserved transfer operations and the
//! refusal of implicit movement. `layout` owns the host-materialized/device-handle view
//! descriptors; this module neither allocates buffers nor copies, reads back, or synchronizes
//! them. An operation enum value is a policy name, not a provider implementation. The actual
//! copy/dispatch/sync/readback protocol is defined by `crate::placement::PlacementHost`; this
//! table is not that protocol's state machine or a registry of host implementations.
//!
//! Accessors expose immutable static slices to reporting and policy tests, with no errors,
//! diagnostics, or I/O. Missing rows supply no permission to move data. Evidence strings are
//! retained as text, not checked source links; some refer to absent source paths. Runtime
//! compliance is not verified by reading the rows. Execution and provider capability checks
//! belong at the consuming runtime boundary.

/// One placement facet and its recorded policy status; not an executable transfer rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorPlacementPolicyRow {
    /// Descriptor, transfer, or movement policy being described.
    pub facet: TensorPlacementFacet,
    /// Whether the facet is represented, reserved, or refused in this policy table.
    pub status: TensorPlacementStatus,
    /// Uninterpreted source/test reference associated with the policy, not an executed proof.
    pub evidence: &'static str,
}

/// Placement and movement concerns tracked separately to avoid equating a handle with a copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorPlacementFacet {
    /// Descriptor facts for tensor data materialized in host storage.
    HostMaterializedPlacement,
    /// Descriptor facts for tensor storage identified by an opaque device handle.
    DeviceHandlePlacement,
    /// An explicit transfer from host storage into device storage.
    CopyIn,
    /// An explicit transfer from device storage back to host storage.
    Readback,
    /// An explicit synchronization boundary for device work.
    Sync,
    /// Unrequested host/device movement, which the table marks as refused.
    ImplicitMovement,
}

impl TensorPlacementFacet {
    /// Return the fixed placement facet label used for reporting.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::HostMaterializedPlacement => "host materialized placement",
            Self::DeviceHandlePlacement => "device handle placement",
            Self::CopyIn => "copy-in transfer",
            Self::Readback => "readback transfer",
            Self::Sync => "sync",
            Self::ImplicitMovement => "implicit movement",
        }
    }
}

/// Policy strength; descriptor support must not be read as transfer execution support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorPlacementStatus {
    /// The placement can be represented by descriptor facts.
    DescriptorSupported,
    /// The policy names an explicit operation but does not deliver its execution here.
    /// This does not assert that every host lacks an implementation; hosts are not probed here.
    ReservedExplicitOperation,
    /// The policy requires refusal rather than silently moving data.
    FailClosed,
}

impl TensorPlacementStatus {
    /// Return the fixed policy status label used for reporting.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::DescriptorSupported => "descriptor-supported",
            Self::ReservedExplicitOperation => "reserved explicit operation",
            Self::FailClosed => "fail-closed",
        }
    }
}

/// Named explicit movement operations, without buffer operands or execution machinery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorPlacementOperation {
    /// Copy host data into device storage; a name only, not a transfer implementation.
    CopyIn,
    /// Read device data into host storage; a name only, not a transfer implementation.
    Readback,
    /// Wait at an explicit device synchronization boundary; no work is launched here.
    Sync,
}

impl TensorPlacementOperation {
    /// Return the fixed explicit operation label used for reporting.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::CopyIn => "copy-in",
            Self::Readback => "readback",
            Self::Sync => "sync",
        }
    }
}

/// Explicit operation vocabulary in reporting order: copy-in, readback, then synchronization.
///
/// Inclusion reserves a policy concept; it does not imply a provider supports the operation.
/// Dispatch is not part of this vocabulary: it is work submission rather than a movement or
/// synchronization facet. The order of this slice does not prescribe a legal call sequence.
pub const TENSOR_PLACEMENT_OPERATIONS: &[TensorPlacementOperation] = &[
    TensorPlacementOperation::CopyIn,
    TensorPlacementOperation::Readback,
    TensorPlacementOperation::Sync,
];

/// Recorded descriptor and transfer policy, in presentation order.
///
/// The descriptor-supported rows do not imply host/device movement. Consult the status of
/// the corresponding transfer facet separately; no row authorizes implicit movement. A
/// `FailClosed` row records a policy requirement but does not itself reject a MIR program.
pub const TENSOR_PLACEMENT_POLICY_ROWS: &[TensorPlacementPolicyRow] = &[
    TensorPlacementPolicyRow {
        facet: TensorPlacementFacet::HostMaterializedPlacement,
        status: TensorPlacementStatus::DescriptorSupported,
        evidence: "crates/radix-mir/src/layout.rs::MirDeviceViewLayout::materialized_row_major",
    },
    TensorPlacementPolicyRow {
        facet: TensorPlacementFacet::DeviceHandlePlacement,
        status: TensorPlacementStatus::DescriptorSupported,
        evidence: "crates/radix-mir/src/layout.rs::MirDeviceViewLayout::device_handle_row_major",
    },
    TensorPlacementPolicyRow {
        facet: TensorPlacementFacet::CopyIn,
        status: TensorPlacementStatus::ReservedExplicitOperation,
        evidence: "crates/radix-mir/src/tensor_placement.rs::TensorPlacementOperation::CopyIn",
    },
    TensorPlacementPolicyRow {
        facet: TensorPlacementFacet::Readback,
        status: TensorPlacementStatus::ReservedExplicitOperation,
        evidence: "crates/radix-mir/src/tensor_placement.rs::TensorPlacementOperation::Readback",
    },
    TensorPlacementPolicyRow {
        facet: TensorPlacementFacet::Sync,
        status: TensorPlacementStatus::ReservedExplicitOperation,
        evidence: "crates/radix-mir/src/tensor_placement.rs::TensorPlacementOperation::Sync",
    },
    TensorPlacementPolicyRow {
        facet: TensorPlacementFacet::ImplicitMovement,
        status: TensorPlacementStatus::FailClosed,
        evidence: "crates/radix/src/mir/abi_test.rs::tensor_placement_rejects_implicit_host_to_device_movement",
    },
];

/// Borrow the declared explicit-operation vocabulary without probing providers.
#[must_use]
pub fn tensor_placement_operations() -> &'static [TensorPlacementOperation] {
    TENSOR_PLACEMENT_OPERATIONS
}

/// Borrow all recorded placement policy rows in declared order without enforcing them.
#[must_use]
pub fn tensor_placement_policy_rows() -> &'static [TensorPlacementPolicyRow] {
    TENSOR_PLACEMENT_POLICY_ROWS
}
