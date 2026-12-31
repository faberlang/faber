//! Bounded scalar field view binding, writeback, buffer swap, and snapshot
//! safety over [`SessionKernelDispatcher`] (`#4459`).
//!
//! Layers validated [`radix_kir_lower::ScalarFieldViewDescriptor`] metadata on
//! top of the existing tensor residency and CPU KIR launch paths without
//! adding host reads inside the hot loop or exposing live pointers in
//! descriptors.

use super::session_residency::upload_encoded;
use super::{
    BufferState, ElementKind, KernelUnit, KirClass, LaunchSlot, Residency, ScalarKind,
    SessionKernelDispatcher, Span, TransferStats, device_error, missing_fact, not_yet,
};
use crate::device::element;
use radix_device_core::error::{E_DEVICE_INVALID_HANDLE, E_DEVICE_UNSUPPORTED, E_INVALID_ARGS};
use radix_device_core::runtime::Layout;
use radix_device_core::session::SessionHandle;
use radix_device_core::session_backing::{
    BackingSource, BindingTransfer, FieldBindingError, FieldResidencyStamp, FieldViewDescriptor,
    FieldViewLayoutKind, MappingPayloadContract, ResidentBinding, ScalarFieldElem,
};
use radix_device_core::stream::StreamOutcome;
use radix_kir_lower::ScalarFieldViewDescriptor;
use radix_mir::MirFunctionId;
use radix_mir_values::RunnerError;
use radix_mir_values::dense::DenseCell;
use radix_mir_values::kernel_dispatch::DeviceToken;
use radix_mir_values::value::TensorValue;
use radix_types::{CompactScalarFieldKind, FieldLayout};
use std::borrow::Cow;
use std::cell::RefCell;
use std::rc::Rc;

/// Bound field parameter passed to [`SessionKernelDispatcher::dispatch_field_kir`].
pub struct FieldLaunchArg<'a> {
    pub descriptor: &'a ScalarFieldViewDescriptor,
    pub backing: &'a Rc<RefCell<TensorValue>>,
    /// Optional runtime validity mask checked on first binding of a `Masked` view.
    pub valid_mask: Option<&'a [bool]>,
    /// When `true`, reject a field that has no live resident backing yet instead
    /// of uploading it on first use.
    pub require_resident: bool,
}

/// Result of binding one validated scalar field view through the device session ABI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundFieldView {
    pub field_id: u64,
    pub token: DeviceToken,
    pub handle: SessionHandle,
    pub byte_len: u64,
    pub stamp: FieldResidencyStamp,
    pub reused_mirror: bool,
}

/// Outcome of one CPU KIR dispatch over bound scalar field views.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDispatchOutcome {
    pub bindings: Vec<BoundFieldView>,
    pub updated_descriptors: Vec<ScalarFieldViewDescriptor>,
    pub stream: Option<StreamOutcome>,
}

/// Owning immutable snapshot of a field view captured independently of later
/// writes or buffer swaps on the source field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldViewSnapshot {
    pub stamp: FieldResidencyStamp,
    pub mask_bits: Option<Vec<u8>>,
    pub values_bytes: Vec<u8>,
}

impl FieldViewSnapshot {
    /// Semantic version captured when this snapshot was taken.
    #[must_use]
    pub const fn semantic_version(&self) -> u64 {
        self.stamp.semantic_version
    }

    /// Reinterpret captured little-endian `f32` bytes for verification.
    ///
    /// # Errors
    /// Returns `None` if the snapshot element kind is not `F32` or byte length is misaligned.
    #[must_use]
    pub fn as_f32_values(&self) -> Option<Vec<f32>> {
        if self.stamp.elem != ScalarFieldElem::F32 || !self.values_bytes.len().is_multiple_of(4) {
            return None;
        }
        Some(
            self.values_bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
        )
    }

    /// Reinterpret captured little-endian `i32` bytes for verification.
    #[must_use]
    pub fn as_i32_values(&self) -> Option<Vec<i32>> {
        if self.stamp.elem != ScalarFieldElem::I32 || !self.values_bytes.len().is_multiple_of(4) {
            return None;
        }
        Some(
            self.values_bytes
                .chunks_exact(4)
                .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
        )
    }

    /// Reinterpret captured `u8` bytes for verification.
    #[must_use]
    pub fn as_u8_values(&self) -> Option<Vec<u8>> {
        (self.stamp.elem == ScalarFieldElem::U8).then(|| self.values_bytes.clone())
    }

    /// Reinterpret captured little-endian `u32` bytes for verification.
    #[must_use]
    pub fn as_u32_values(&self) -> Option<Vec<u32>> {
        if self.stamp.elem != ScalarFieldElem::U32 || !self.values_bytes.len().is_multiple_of(4) {
            return None;
        }
        Some(
            self.values_bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
        )
    }

    /// Reinterpret captured little-endian `u64` bytes for verification.
    #[must_use]
    pub fn as_u64_values(&self) -> Option<Vec<u64>> {
        if self.stamp.elem != ScalarFieldElem::U64 || !self.values_bytes.len().is_multiple_of(8) {
            return None;
        }
        Some(
            self.values_bytes
                .chunks_exact(8)
                .map(|chunk| {
                    u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                })
                .collect(),
        )
    }

    /// Check whether rectangular position `pos` was admitted in the captured mask.
    #[must_use]
    pub fn is_active_position(&self, pos: u64) -> bool {
        if pos >= self.stamp.shape.iter().product::<u64>() {
            return false;
        }
        match &self.mask_bits {
            None => true,
            Some(bits) => usize::try_from(pos)
                .ok()
                .and_then(|idx| bits.get(idx >> 3).map(|b| (b >> (idx & 7)) & 1 == 1))
                .unwrap_or(false),
        }
    }
}

/// Convert a compiler-side descriptor to the std-only `radix-device-core` ABI descriptor.
#[must_use]
pub fn to_core_field_descriptor(desc: &ScalarFieldViewDescriptor) -> FieldViewDescriptor {
    FieldViewDescriptor {
        field_id: desc.field_id,
        domain_digest: desc.domain_digest,
        layout: match desc.layout {
            FieldLayout::Compact => FieldViewLayoutKind::Compact,
            FieldLayout::Masked => FieldViewLayoutKind::Masked,
        },
        elem: match desc.kind {
            CompactScalarFieldKind::F32 => ScalarFieldElem::F32,
            CompactScalarFieldKind::F64 => ScalarFieldElem::F64,
            CompactScalarFieldKind::I32 => ScalarFieldElem::I32,
            CompactScalarFieldKind::I64 => ScalarFieldElem::I64,
            CompactScalarFieldKind::U8 => ScalarFieldElem::U8,
            CompactScalarFieldKind::U32 => ScalarFieldElem::U32,
            CompactScalarFieldKind::U64 => ScalarFieldElem::U64,
            CompactScalarFieldKind::Bool => ScalarFieldElem::Bool,
        },
        shape: desc.shape.clone(),
        active_count: desc.active_count,
        mask_digest: desc.mask_digest,
        mapping_payload: desc.mapping_payload.map(|p| MappingPayloadContract {
            payload_digest: p.payload_digest,
            cardinality_limit: p.cardinality_limit,
            input_count: p.input_count,
            output_radix: p.output_radix,
        }),
        semantic_version: desc.semantic_version,
        writable: desc.writable,
    }
}

fn scalar_kind_of_field(elem: ScalarFieldElem) -> ScalarKind {
    match elem {
        ScalarFieldElem::F32 => ScalarKind::F32,
        ScalarFieldElem::F64 => ScalarKind::F64,
        ScalarFieldElem::I32 => ScalarKind::I32,
        ScalarFieldElem::I64 => ScalarKind::I64,
        ScalarFieldElem::U8 => ScalarKind::U8,
        ScalarFieldElem::U32 => ScalarKind::U32,
        ScalarFieldElem::U64 => ScalarKind::U64,
        ScalarFieldElem::Bool => ScalarKind::Bool,
    }
}

fn element_kind_of_field(elem: ScalarFieldElem) -> ElementKind {
    ElementKind {
        scalar: scalar_kind_of_field(elem),
        lanes: None,
    }
}

fn field_binding_error(span: Span, error: FieldBindingError) -> RunnerError {
    let code = match &error {
        FieldBindingError::MissingBacking { .. } => E_DEVICE_INVALID_HANDLE,
        FieldBindingError::ReadOnlyWrite { .. }
        | FieldBindingError::UnsupportedMappingCarrier { .. } => E_DEVICE_UNSUPPORTED,
        _ => E_INVALID_ARGS,
    };
    let mut err = missing_fact(span, code, format!("field session binding: {error:?}"));
    let reason = match error {
        FieldBindingError::InvalidLayout(_) => "invalid_field_layout",
        FieldBindingError::MissingBacking { .. } => "missing_field_backing",
        FieldBindingError::FieldIdMismatch { .. } => "field_id_mismatch",
        FieldBindingError::DomainMismatch => "field_domain_mismatch",
        FieldBindingError::LayoutMismatch { .. } => "field_layout_mismatch",
        FieldBindingError::ElementMismatch { .. } => "field_element_mismatch",
        FieldBindingError::ShapeMismatch { .. } => "field_shape_mismatch",
        FieldBindingError::ActiveCountMismatch { .. } => "field_active_count_mismatch",
        FieldBindingError::MaskMismatch => "field_mask_mismatch",
        FieldBindingError::PayloadMismatch => "field_payload_mismatch",
        FieldBindingError::UnsupportedMappingCarrier { .. } => "unsupported_mapping_carrier",
        FieldBindingError::NonCanonicalPayload { .. } => "noncanonical_mapping_payload",
        FieldBindingError::AlignmentMismatch { .. } => "field_alignment_mismatch",
        FieldBindingError::ByteLengthMismatch { .. } => "field_byte_length_mismatch",
        FieldBindingError::StaleDescriptor { .. } => "stale_field_descriptor",
        FieldBindingError::ReadOnlyWrite { .. } => "readonly_field_write",
        FieldBindingError::VersionOverflow { .. } => "field_version_overflow",
    };
    err.args.push(("reason".to_owned(), reason.to_owned()));
    err
}

struct FieldDenseBacking<'a> {
    data: &'a DenseCell,
    kind: ElementKind,
    bytes: u64,
    align: u64,
}

impl BackingSource for FieldDenseBacking<'_> {
    fn byte_len(&self) -> u64 {
        self.bytes
    }

    fn is_deferred_zeros(&self) -> bool {
        self.data.is_deferred_zeros()
    }

    fn byte_align(&self) -> Option<u64> {
        Some(self.align)
    }

    fn with_typed_bytes<R>(&self, use_bytes: impl FnOnce(Cow<'_, [u8]>) -> R) -> Option<R> {
        if !element::backing_is_typed_for(self.kind, self.data) {
            return None;
        }
        self.data.with_le_bytes(0..self.data.len(), use_bytes)
    }
}

impl SessionKernelDispatcher {
    /// Validate a scalar field descriptor and its backing tensor without allocating,
    /// uploading, or launching anything.
    fn preflight_field_arg(
        &self,
        arg: &FieldLaunchArg<'_>,
        span: Span,
    ) -> Result<
        (
            FieldViewDescriptor,
            u64,
            Option<(DeviceToken, SessionHandle)>,
        ),
        RunnerError,
    > {
        let core = to_core_field_descriptor(arg.descriptor);
        core.validate()
            .map_err(|err| field_binding_error(span, err))?;
        let tensor = arg.backing.borrow();
        if !tensor.is_contiguous() {
            return Err(not_yet(
                span,
                "device scalar field view backing must be contiguous",
            ));
        }
        if tensor.offset != 0 {
            return Err(missing_fact(
                span,
                E_DEVICE_UNSUPPORTED,
                "device scalar field view backing must start at element zero",
            ));
        }
        if tensor.data.packed_facts().is_some() {
            return Err(missing_fact(
                span,
                E_DEVICE_UNSUPPORTED,
                "packed-word field backing conflicts remain rejected (#4458)",
            ));
        }
        let found_shape: Option<Vec<u64>> = tensor
            .shape
            .iter()
            .map(|&dim| u64::try_from(dim).ok())
            .collect();
        let Some(found_shape) = found_shape else {
            return Err(missing_fact(
                span,
                E_INVALID_ARGS,
                "device scalar field view backing has negative extent",
            ));
        };
        arg.descriptor
            .validate_backing_shape(&found_shape)
            .map_err(|err| {
                let mut runner_err = missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!("field shape mismatch: {err:?}"),
                );
                runner_err
                    .args
                    .push(("reason".to_owned(), "field_shape_mismatch".to_owned()));
                runner_err
            })?;
        let kind = element_kind_of_field(core.elem);
        if !element::backing_is_typed_for(kind, &tensor.data) {
            let mut err = missing_fact(
                span,
                E_INVALID_ARGS,
                format!(
                    "field session binding: backing storage kind {:?} does not match expected {:?}",
                    tensor.data.kind(),
                    core.elem
                ),
            );
            err.args
                .push(("reason".to_owned(), "field_element_mismatch".to_owned()));
            return Err(err);
        }
        let backing_bytes = (tensor.data.len() as u64)
            .checked_mul(kind.width() as u64)
            .ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "device scalar field backing byte length overflows u64",
                )
            })?;
        let expected_bytes = core.byte_len().ok_or_else(|| {
            field_binding_error(
                span,
                FieldBindingError::InvalidLayout("backing byte length overflows u64"),
            )
        })?;
        if backing_bytes != expected_bytes {
            return Err(field_binding_error(
                span,
                FieldBindingError::ByteLengthMismatch {
                    expected: expected_bytes,
                    found: backing_bytes,
                },
            ));
        }
        if let Some(valid_mask) = arg.valid_mask {
            arg.descriptor
                .validate_mask_bools(valid_mask)
                .map_err(|err| {
                    let mut runner_err = missing_fact(
                        span,
                        E_INVALID_ARGS,
                        format!("field mask validation failed: {err:?}"),
                    );
                    runner_err
                        .args
                        .push(("reason".to_owned(), "field_mask_mismatch".to_owned()));
                    runner_err
                })?;
        }
        // Validate semantic version and layout stamp independently of physical residency.
        let existing = if let Some(stamp) = self.field_stamps.get(&core.field_id) {
            core.validate_against_resident(stamp, backing_bytes)
                .map_err(|err| field_binding_error(span, err))?;
            let Some(&token) = self.field_tokens.get(&core.field_id) else {
                return Err(field_binding_error(
                    span,
                    FieldBindingError::MissingBacking {
                        field_id: core.field_id,
                    },
                ));
            };
            let Some((_, Residency::Resident(state))) = self.residency.get_resolved(token.0) else {
                return Err(field_binding_error(
                    span,
                    FieldBindingError::MissingBacking {
                        field_id: core.field_id,
                    },
                ));
            };
            Some((token, state.handle))
        } else if arg.require_resident {
            return Err(field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core.field_id,
                },
            ));
        } else {
            None
        };
        // Reject noncanonical mapping-point ordinals during preflight (before any
        // field in a multi-arg dispatch allocates or uploads). Already-current
        // resident mirrors skip the host scan to preserve zero hot-loop reads.
        let already_current = existing.is_some_and(|(token, _)| match tensor.device_residency() {
            Some((tok, is_current)) if tok == token => is_current,
            _ => true,
        });
        if let Some(payload) = core.mapping_payload
            && !already_current
            && !tensor.data.is_deferred_zeros()
            && payload.cardinality_limit != 0
        {
            let check = tensor
                .data
                .with_le_bytes(0..tensor.data.len(), |bytes| {
                    payload.validate_payload_bytes(core.elem, &bytes)
                })
                .ok_or_else(|| {
                    field_binding_error(
                        span,
                        FieldBindingError::InvalidLayout(
                            "mapping payload requires typed bytes for canonicality check",
                        ),
                    )
                })?;
            check.map_err(|err| field_binding_error(span, err))?;
        }
        Ok((core, backing_bytes, existing))
    }

    /// Bind a validated bounded scalar field view over existing tensor backing,
    /// reusing live resident mirrors without re-uploading or reading back.
    ///
    /// # Errors
    /// Rejects stale descriptors, missing required backings, shape/rank/domain/mask
    /// mismatches, packed-word backings, and element mismatches before allocating or
    /// modifying session state.
    pub fn bind_field_view(
        &mut self,
        arg: &FieldLaunchArg<'_>,
        span: Span,
    ) -> Result<BoundFieldView, RunnerError> {
        let (core, backing_bytes, existing) = self.preflight_field_arg(arg, span)?;
        let kind = element_kind_of_field(core.elem);
        let layout = Layout::replica();
        let hook = self.hook(span)?;
        let tensor = arg.backing.borrow();
        let existing_stamp = self.field_stamps.get(&core.field_id).cloned();
        let existing_marker = existing.map(|(token, _)| {
            let current = match tensor.device_residency() {
                Some((tok, is_current)) if tok == token => is_current,
                _ => true,
            };
            (token.0, current)
        });
        let existing_resident = existing.map(|(_, handle)| (handle, layout.kind()));
        let len = tensor.data.len();
        let write_api_before = self.transfer_timing.write_api_ns;
        let bound = self.backing_transfer().bind_field(
            &core,
            existing_stamp.as_ref(),
            ResidentBinding {
                layout: &layout,
                marker: existing_marker,
                resolve: |_| existing_resident,
            },
            Some(&FieldDenseBacking {
                data: &tensor.data,
                kind,
                bytes: backing_bytes,
                align: core.elem.elem_align(),
            }),
            |id| tensor.mark_device_resident(DeviceToken(id), hook.clone(), true),
            |err| field_binding_error(span, err),
            |err| device_error(span, err),
            |transfer, handle, shares| {
                upload_encoded(transfer, handle, kind, &tensor.data, shares, span)
            },
        )?;
        let token = DeviceToken(bound.handle.id());
        let reused_mirror = match bound.transfer {
            BindingTransfer::Reused => true,
            BindingTransfer::Reuploaded { typed } => {
                self.count_transfer(backing_bytes, typed, false);
                false
            }
            BindingTransfer::FirstUse { typed, cleared } => {
                self.count_first_use(backing_bytes, typed, cleared, write_api_before);
                self.residency.insert(
                    token.0,
                    Residency::Resident(BufferState::new_field(
                        bound.handle,
                        kind,
                        len,
                        std::sync::Arc::downgrade(&tensor.data),
                        layout.kind(),
                    )),
                );
                tensor.data.watch_release(&self.releases, token.0);
                false
            }
        };
        self.field_tokens.insert(core.field_id, token);
        self.field_stamps.insert(core.field_id, bound.stamp.clone());
        Ok(BoundFieldView {
            field_id: core.field_id,
            token,
            handle: bound.handle,
            byte_len: backing_bytes,
            stamp: bound.stamp,
            reused_mirror,
        })
    }

    /// Execute one CPU KIR kernel over validated scalar field views.
    ///
    /// All descriptors, semantic versions, shapes, masks, and resident handles
    /// are validated **before** binding or launching. On success, every writable
    /// field's semantic version advances monotonically with zero host reads.
    ///
    /// # Errors
    /// Rejects stale descriptors, missing backings, shape/domain/mask mismatches,
    /// and launch errors before any version advance.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_field_kir(
        &mut self,
        function: MirFunctionId,
        unit: &KernelUnit,
        classes: &[KirClass],
        shapes: &[Vec<u64>],
        fields: &[FieldLaunchArg<'_>],
        extra_slots: &[LaunchSlot],
        span: Span,
    ) -> Result<FieldDispatchOutcome, RunnerError> {
        // Phase 1: preflight every field argument and precompute post-write
        // descriptors before mutating state or launching, so version overflow
        // never partially advances stamps.
        let mut updated_descriptors = Vec::with_capacity(fields.len());
        for arg in fields {
            self.preflight_field_arg(arg, span)?;
            if arg.descriptor.writable {
                let next_desc = arg.descriptor.next_version().map_err(|_| {
                    field_binding_error(
                        span,
                        FieldBindingError::VersionOverflow {
                            field_id: arg.descriptor.field_id,
                        },
                    )
                })?;
                updated_descriptors.push(next_desc);
            } else {
                updated_descriptors.push(arg.descriptor.clone());
            }
        }
        // Phase 2: bind / reuse resident mirrors without host reads.
        let mut bound_fields = Vec::with_capacity(fields.len());
        let mut slots = Vec::with_capacity(fields.len() + extra_slots.len());
        for arg in fields {
            let bound = self.bind_field_view(arg, span)?;
            slots.push(LaunchSlot::Buffer {
                id: bound.handle.id(),
                offset: 0,
                span_bytes: bound.byte_len,
            });
            bound_fields.push(bound);
        }
        slots.extend_from_slice(extra_slots);
        // Phase 3: dispatch through the real CPU KIR launch pipeline.
        let mut extents = std::mem::take(&mut self.kir_extents);
        let mut scratch_slots = std::mem::take(&mut self.kir_scratch_slots);
        scratch_slots.clear();
        let launch_result = self.launch_kir_bound_streamed(
            function,
            unit,
            classes,
            shapes,
            &slots,
            span,
            &mut extents,
            &mut scratch_slots,
            None,
        );
        self.kir_extents = extents;
        self.kir_scratch_slots = scratch_slots;
        let stream = launch_result?;
        // Phase 4: advance semantic versions for writable fields (no host readback).
        let hook = self.hook(span)?;
        for ((arg, bound), next_desc) in fields
            .iter()
            .zip(bound_fields.iter())
            .zip(updated_descriptors.iter())
        {
            if arg.descriptor.writable {
                let next_core = to_core_field_descriptor(next_desc);
                self.field_stamps.insert(bound.field_id, next_core.stamp());
                arg.backing
                    .borrow()
                    .mark_device_resident(bound.token, hook.clone(), false);
            }
        }
        Ok(FieldDispatchOutcome {
            bindings: bound_fields,
            updated_descriptors,
            stream,
        })
    }

    /// Swap the resident device backing handles of two compatible writable fields
    /// and advance both semantic versions monotonically with zero copies or host reads.
    ///
    /// # Errors
    /// Rejects read-only descriptors, stale descriptors, missing backings, and
    /// domain/layout/element/shape/mask mismatches without modifying either field.
    pub fn swap_field_views(
        &mut self,
        a: &ScalarFieldViewDescriptor,
        b: &ScalarFieldViewDescriptor,
        span: Span,
    ) -> Result<(ScalarFieldViewDescriptor, ScalarFieldViewDescriptor), RunnerError> {
        let core_a = to_core_field_descriptor(a);
        let core_b = to_core_field_descriptor(b);
        core_a
            .validate()
            .map_err(|err| field_binding_error(span, err))?;
        core_b
            .validate()
            .map_err(|err| field_binding_error(span, err))?;
        if !core_a.writable {
            return Err(field_binding_error(
                span,
                FieldBindingError::ReadOnlyWrite {
                    field_id: core_a.field_id,
                },
            ));
        }
        if !core_b.writable {
            return Err(field_binding_error(
                span,
                FieldBindingError::ReadOnlyWrite {
                    field_id: core_b.field_id,
                },
            ));
        }
        if core_a.domain_digest != core_b.domain_digest {
            return Err(field_binding_error(span, FieldBindingError::DomainMismatch));
        }
        if core_a.layout != core_b.layout {
            return Err(field_binding_error(
                span,
                FieldBindingError::LayoutMismatch {
                    expected: core_a.layout,
                    found: core_b.layout,
                },
            ));
        }
        if core_a.elem != core_b.elem {
            return Err(field_binding_error(
                span,
                FieldBindingError::ElementMismatch {
                    expected: core_a.elem,
                    found: core_b.elem,
                },
            ));
        }
        if core_a.shape != core_b.shape {
            return Err(field_binding_error(
                span,
                FieldBindingError::ShapeMismatch {
                    expected: core_a.shape,
                    found: core_b.shape,
                },
            ));
        }
        if core_a.mask_digest != core_b.mask_digest {
            return Err(field_binding_error(span, FieldBindingError::MaskMismatch));
        }
        if core_a.mapping_payload != core_b.mapping_payload {
            return Err(field_binding_error(
                span,
                FieldBindingError::PayloadMismatch,
            ));
        }
        let byte_len = core_a.byte_len().ok_or_else(|| {
            field_binding_error(
                span,
                FieldBindingError::InvalidLayout("backing byte length overflows u64"),
            )
        })?;
        let stamp_a = self.field_stamps.get(&core_a.field_id).ok_or_else(|| {
            field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core_a.field_id,
                },
            )
        })?;
        let stamp_b = self.field_stamps.get(&core_b.field_id).ok_or_else(|| {
            field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core_b.field_id,
                },
            )
        })?;
        core_a
            .validate_against_resident(stamp_a, byte_len)
            .map_err(|err| field_binding_error(span, err))?;
        core_b
            .validate_against_resident(stamp_b, byte_len)
            .map_err(|err| field_binding_error(span, err))?;
        let token_a = *self.field_tokens.get(&core_a.field_id).ok_or_else(|| {
            field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core_a.field_id,
                },
            )
        })?;
        let token_b = *self.field_tokens.get(&core_b.field_id).ok_or_else(|| {
            field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core_b.field_id,
                },
            )
        })?;
        if self.residency.get_resolved(token_a.0).is_none() {
            return Err(field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core_a.field_id,
                },
            ));
        }
        if self.residency.get_resolved(token_b.0).is_none() {
            return Err(field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core_b.field_id,
                },
            ));
        }
        let next_a = a.next_version().map_err(|_| {
            field_binding_error(
                span,
                FieldBindingError::VersionOverflow {
                    field_id: core_a.field_id,
                },
            )
        })?;
        let next_b = b.next_version().map_err(|_| {
            field_binding_error(
                span,
                FieldBindingError::VersionOverflow {
                    field_id: core_b.field_id,
                },
            )
        })?;
        self.field_tokens.insert(core_a.field_id, token_b);
        self.field_tokens.insert(core_b.field_id, token_a);
        self.field_stamps
            .insert(core_a.field_id, to_core_field_descriptor(&next_a).stamp());
        self.field_stamps
            .insert(core_b.field_id, to_core_field_descriptor(&next_b).stamp());
        Ok((next_a, next_b))
    }

    /// Capture an owning immutable snapshot of `desc`'s current device backing.
    ///
    /// Subsequent writes or buffer swaps on `desc` never mutate the returned
    /// snapshot, and the snapshot preserves its captured `semantic_version`.
    ///
    /// # Errors
    /// Rejects stale descriptors or missing backings before reading.
    pub fn snapshot_field_view(
        &mut self,
        desc: &ScalarFieldViewDescriptor,
        span: Span,
    ) -> Result<FieldViewSnapshot, RunnerError> {
        let core = to_core_field_descriptor(desc);
        let byte_len = core.byte_len().ok_or_else(|| {
            field_binding_error(
                span,
                FieldBindingError::InvalidLayout("backing byte length overflows u64"),
            )
        })?;
        let stamp = self
            .field_stamps
            .get(&core.field_id)
            .cloned()
            .ok_or_else(|| {
                field_binding_error(
                    span,
                    FieldBindingError::MissingBacking {
                        field_id: core.field_id,
                    },
                )
            })?;
        core.validate_against_resident(&stamp, byte_len)
            .map_err(|err| field_binding_error(span, err))?;
        let token = *self.field_tokens.get(&core.field_id).ok_or_else(|| {
            field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core.field_id,
                },
            )
        })?;
        let Some((_, Residency::Resident(state))) = self.residency.get_resolved(token.0) else {
            return Err(field_binding_error(
                span,
                FieldBindingError::MissingBacking {
                    field_id: core.field_id,
                },
            ));
        };
        let handle = state.handle;
        let read_started = std::time::Instant::now();
        let read = self.session.read(handle, 0, byte_len);
        self.transfer_timing.read_api_ns = self
            .transfer_timing
            .read_api_ns
            .saturating_add(u64::try_from(read_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let values_bytes = self.settled_result(read, span)?;
        self.transfers.downloads += 1;
        self.transfers.downloaded_bytes += byte_len;
        self.transfers.downloaded_elements += desc.capacity;
        Ok(FieldViewSnapshot {
            stamp,
            mask_bits: desc.mask_bits.clone(),
            values_bytes,
        })
    }

    /// Read back the current device bytes of a validated field view (call outside
    /// hot loops to preserve zero in-loop host reads).
    ///
    /// # Errors
    /// Rejects stale descriptors or missing backings before reading.
    pub fn read_field_view_bytes(
        &mut self,
        desc: &ScalarFieldViewDescriptor,
        span: Span,
    ) -> Result<Vec<u8>, RunnerError> {
        Ok(self.snapshot_field_view(desc, span)?.values_bytes)
    }

    /// Current live transfer counters (uploads, downloads, bytes).
    #[must_use]
    pub const fn field_transfer_stats(&self) -> TransferStats {
        self.transfers
    }

    /// Drop a registered field's resident backing handle to test missing-backing rejection.
    #[cfg(test)]
    pub(super) fn drop_field_backing_for_test(&mut self, field_id: u64) {
        if let Some(token) = self.field_tokens.remove(&field_id) {
            if let Some(Residency::Resident(state)) = self.residency.remove(token.0) {
                let _ = self.session.release(state.handle);
            }
        }
    }
}

#[cfg(all(test, feature = "mir-clif"))]
#[path = "field_session_test.rs"]
mod field_session_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "automaton_ring_kir_test.rs"]
mod automaton_ring_kir_test;
