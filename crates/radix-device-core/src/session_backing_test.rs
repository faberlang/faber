use super::{Failure, session};
use crate::error::{E_INVALID_ARGS, HostError};
use crate::runtime::Layout;
use crate::session::{DeviceSession, SessionHandle};
use crate::session_backing::{BackingSource, BackingTransfer, BindingTransfer, ResidentBinding};
use std::borrow::Cow;
use std::cell::Cell;

struct TypedBytes([u8; 4]);

impl BackingSource for TypedBytes {
    fn byte_len(&self) -> u64 {
        self.0.len() as u64
    }

    fn is_deferred_zeros(&self) -> bool {
        false
    }

    fn with_typed_bytes<R>(&self, use_bytes: impl FnOnce(Cow<'_, [u8]>) -> R) -> Option<R> {
        Some(use_bytes(Cow::Borrowed(&self.0)))
    }
}

#[test]
fn session_backing_publishes_only_successful_uploads() {
    let (mut session, injector) = session();
    let layout = Layout::Replica {
        forced_by: Some("unbounded read".into()),
    };
    let marker = Cell::new(None);
    let mut write_ns = 0;
    let mut staging = 0;
    let mut settled = true;
    let mut bind = |session: &mut DeviceSession, resident: Option<SessionHandle>, bytes| {
        BackingTransfer {
            session,
            write_api_ns: &mut write_ns,
            peak_staging_bytes: &mut staging,
            settlement_proven: &mut settled,
        }
        .bind(
            ResidentBinding {
                layout: &layout,
                marker: marker.get(),
                resolve: |token| {
                    resident
                        .filter(|handle| handle.id() == token)
                        .map(|handle| (handle, layout.kind()))
                },
            },
            &TypedBytes(bytes),
            |token| marker.set(Some((token, true))),
            HostError::clone,
            |_, _, _| panic!("all backings use whole typed bytes"),
        )
    };

    injector.arm(Failure::CopyIn, HostError::invalid_args("first-use write"));
    let Err(error) = bind(&mut session, None, [1; 4]) else {
        panic!("write failure must propagate");
    };
    assert_eq!(error.code, E_INVALID_ARGS);
    assert!(marker.get().is_none());
    assert_eq!(session.live_handle_count(), 0);

    let (handle, transfer) = bind(&mut session, None, [1; 4]).unwrap();
    assert!(matches!(
        transfer,
        BindingTransfer::FirstUse {
            typed: true,
            cleared: false
        }
    ));
    assert_eq!(marker.get(), Some((handle.id(), true)));
    assert_eq!(session.read(handle, 0, 4).unwrap(), [1; 4]);

    marker.set(Some((handle.id(), false)));
    injector.arm(Failure::CopyIn, HostError::invalid_args("stale write"));
    let Err(error) = bind(&mut session, Some(handle), [2; 4]) else {
        panic!("failed re-upload must propagate");
    };
    assert_eq!(error.code, E_INVALID_ARGS);
    assert_eq!(marker.get(), Some((handle.id(), false)));
    assert_eq!(session.live_handle_count(), 1);
    assert_eq!(session.read(handle, 0, 4).unwrap(), [1; 4]);

    let (rebound, transfer) = bind(&mut session, Some(handle), [2; 4]).unwrap();
    assert!(matches!(
        transfer,
        BindingTransfer::Reuploaded { typed: true }
    ));
    assert_eq!(rebound, handle);
    assert_eq!(marker.get(), Some((handle.id(), true)));
    assert_eq!(session.read(handle, 0, 4).unwrap(), [2; 4]);
}

#[test]
fn bind_field_reuses_resident_mirror_and_rejects_stale_or_missing_before_alloc() {
    use crate::session_backing::{
        FieldBindingError, FieldViewDescriptor, FieldViewLayoutKind, ScalarFieldElem,
    };

    let (mut session, _injector) = session();
    let layout = Layout::Replica { forced_by: None };
    let domain_digest = [0x11u8; 32];
    let mask_digest = [0x22u8; 32];
    let desc_v1 = FieldViewDescriptor {
        field_id: 7,
        domain_digest,
        layout: FieldViewLayoutKind::Masked,
        elem: ScalarFieldElem::F32,
        shape: vec![2, 2],
        active_count: 3,
        mask_digest: Some(mask_digest),
        mapping_payload: None,
        semantic_version: 1,
        writable: true,
    };
    let desc_v2 = desc_v1.advance_version().unwrap();
    assert_eq!(desc_v2.semantic_version, 2);

    let marker = Cell::new(None);
    let mut write_ns = 0;
    let mut staging = 0;
    let mut settled = true;
    let bytes = [0u8; 16];
    let source = TypedBytes16(bytes);

    // Missing backing rejects before any allocation.
    let err = BackingTransfer {
        session: &mut session,
        write_api_ns: &mut write_ns,
        peak_staging_bytes: &mut staging,
        settlement_proven: &mut settled,
    }
    .bind_field(
        &desc_v1,
        None,
        ResidentBinding {
            layout: &layout,
            marker: marker.get(),
            resolve: |_| None,
        },
        None::<&TypedBytes16>,
        |_| panic!("missing backing must not mark current"),
        |e| e,
        |e| panic!("unexpected device error: {e}"),
        |_, _, _| panic!("missing backing must not invoke fallback"),
    )
    .err()
    .expect("missing backing must fail");
    assert_eq!(err, FieldBindingError::MissingBacking { field_id: 7 });
    assert_eq!(session.live_handle_count(), 0);

    // First bind uploads once and records stamp v1.
    let bound = BackingTransfer {
        session: &mut session,
        write_api_ns: &mut write_ns,
        peak_staging_bytes: &mut staging,
        settlement_proven: &mut settled,
    }
    .bind_field(
        &desc_v1,
        None,
        ResidentBinding {
            layout: &layout,
            marker: marker.get(),
            resolve: |_| None,
        },
        Some(&source),
        |token| marker.set(Some((token, true))),
        |e| panic!("unexpected field error: {e:?}"),
        |e| panic!("unexpected device error: {e}"),
        |_, _, _| panic!("typed bytes used"),
    )
    .expect("first bind succeeds");
    assert!(matches!(
        bound.transfer,
        BindingTransfer::FirstUse {
            typed: true,
            cleared: false
        }
    ));
    let handle = bound.handle;
    let stamp_v1 = bound.stamp;
    assert_eq!(session.live_handle_count(), 1);

    // Matching descriptor + live resident mirror reuses without re-uploading.
    let reused = BackingTransfer {
        session: &mut session,
        write_api_ns: &mut write_ns,
        peak_staging_bytes: &mut staging,
        settlement_proven: &mut settled,
    }
    .bind_field(
        &desc_v1,
        Some(&stamp_v1),
        ResidentBinding {
            layout: &layout,
            marker: marker.get(),
            resolve: |token| (token == handle.id()).then_some((handle, layout.kind())),
        },
        Some(&source),
        |_| panic!("same current handle must not overwrite marker"),
        |e| panic!("unexpected field error: {e:?}"),
        |e| panic!("unexpected device error: {e}"),
        |_, _, _| panic!("must not upload on reuse"),
    )
    .expect("reuse succeeds");
    assert!(matches!(reused.transfer, BindingTransfer::Reused));
    assert_eq!(reused.handle, handle);

    // Stale descriptor is rejected even though physical handle is live and current.
    let stamp_v2 = desc_v2.stamp();
    let stale_err = BackingTransfer {
        session: &mut session,
        write_api_ns: &mut write_ns,
        peak_staging_bytes: &mut staging,
        settlement_proven: &mut settled,
    }
    .bind_field(
        &desc_v1,
        Some(&stamp_v2),
        ResidentBinding {
            layout: &layout,
            marker: marker.get(),
            resolve: |token| (token == handle.id()).then_some((handle, layout.kind())),
        },
        Some(&source),
        |_| panic!("stale descriptor must not update marker"),
        |e| e,
        |e| panic!("unexpected device error: {e}"),
        |_, _, _| panic!("stale descriptor must not upload"),
    )
    .err()
    .expect("stale descriptor must fail");
    assert_eq!(
        stale_err,
        FieldBindingError::StaleDescriptor {
            expected: 2,
            found: 1
        }
    );

    // Shape mismatch with equal capacity [4, 1] vs [2, 2] is rejected.
    let mut wrong_shape = desc_v1.clone();
    wrong_shape.shape = vec![4, 1];
    assert_eq!(
        wrong_shape.validate_against_resident(&stamp_v1, 16),
        Err(FieldBindingError::ShapeMismatch {
            expected: vec![2, 2],
            found: vec![4, 1],
        })
    );

    // Domain mismatch with identical extents is rejected.
    let mut wrong_domain = desc_v1.clone();
    wrong_domain.domain_digest = [0x99u8; 32];
    assert_eq!(
        wrong_domain.validate_against_resident(&stamp_v1, 16),
        Err(FieldBindingError::DomainMismatch)
    );

    // Mask mismatch is rejected.
    let mut wrong_mask = desc_v1.clone();
    wrong_mask.mask_digest = Some([0x77u8; 32]);
    assert_eq!(
        wrong_mask.validate_against_resident(&stamp_v1, 16),
        Err(FieldBindingError::MaskMismatch)
    );

    // Byte-length mismatch is rejected.
    assert_eq!(
        desc_v1.validate_against_resident(&stamp_v1, 8),
        Err(FieldBindingError::ByteLengthMismatch {
            expected: 16,
            found: 8,
        })
    );

    // Element mismatch is rejected.
    let mut wrong_elem = desc_v1.clone();
    wrong_elem.elem = ScalarFieldElem::I32;
    assert_eq!(
        wrong_elem.validate_against_resident(&stamp_v1, 16),
        Err(FieldBindingError::ElementMismatch {
            expected: ScalarFieldElem::F32,
            found: ScalarFieldElem::I32,
        })
    );

    // Read-only view rejects version advance for writeback.
    let mut ro = desc_v1.clone();
    ro.writable = false;
    assert_eq!(
        ro.advance_version(),
        Err(FieldBindingError::ReadOnlyWrite { field_id: 7 })
    );

    // Version overflow is rejected cleanly.
    let mut max_ver = desc_v1;
    max_ver.semantic_version = u64::MAX;
    assert_eq!(
        max_ver.advance_version(),
        Err(FieldBindingError::VersionOverflow { field_id: 7 })
    );
}

struct TypedBytes16([u8; 16]);

impl BackingSource for TypedBytes16 {
    fn byte_len(&self) -> u64 {
        self.0.len() as u64
    }

    fn is_deferred_zeros(&self) -> bool {
        false
    }

    fn with_typed_bytes<R>(&self, use_bytes: impl FnOnce(Cow<'_, [u8]>) -> R) -> Option<R> {
        Some(use_bytes(Cow::Borrowed(&self.0)))
    }
}

struct AlignedBytes<'a> {
    bytes: &'a [u8],
    align: u64,
}

impl BackingSource for AlignedBytes<'_> {
    fn byte_len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn is_deferred_zeros(&self) -> bool {
        false
    }

    fn byte_align(&self) -> Option<u64> {
        Some(self.align)
    }

    fn with_typed_bytes<R>(&self, use_bytes: impl FnOnce(Cow<'_, [u8]>) -> R) -> Option<R> {
        Some(use_bytes(Cow::Borrowed(self.bytes)))
    }
}

#[test]
fn mapping_payload_contract_validates_canonicality_carrier_alignment_and_digest() {
    use crate::session_backing::{
        FieldBindingError, FieldViewDescriptor, FieldViewLayoutKind, MappingPayloadContract,
        ScalarFieldElem,
    };

    let (mut session, _injector) = session();
    let layout = Layout::Replica { forced_by: None };
    let marker = Cell::new(None);
    let mut write_ns = 0;
    let mut staging = 0;
    let mut settled = true;

    // TriMap: 3^3 = 27 valid ordinals in u8 (27..=255 are noncanonical).
    let tri_payload = MappingPayloadContract {
        payload_digest: [0xA1; 32],
        cardinality_limit: 27,
        input_count: 3,
        output_radix: 3,
    };
    let tri_desc = FieldViewDescriptor {
        field_id: 42,
        domain_digest: [0x33; 32],
        layout: FieldViewLayoutKind::Compact,
        elem: ScalarFieldElem::U8,
        shape: vec![4],
        active_count: 4,
        mask_digest: None,
        mapping_payload: Some(tri_payload),
        semantic_version: 1,
        writable: true,
    };

    // Noncanonical byte (27) rejected before allocation or upload.
    let bad_bytes = [0u8, 12, 26, 27];
    let bad_src = AlignedBytes {
        bytes: &bad_bytes,
        align: 1,
    };
    let err = BackingTransfer {
        session: &mut session,
        write_api_ns: &mut write_ns,
        peak_staging_bytes: &mut staging,
        settlement_proven: &mut settled,
    }
    .bind_field(
        &tri_desc,
        None,
        ResidentBinding {
            layout: &layout,
            marker: marker.get(),
            resolve: |_| None,
        },
        Some(&bad_src),
        |_| panic!("noncanonical payload must not mark resident"),
        |e| e,
        |e| panic!("unexpected device error: {e}"),
        |_, _, _| panic!("must not invoke fallback"),
    )
    .err()
    .expect("noncanonical ordinal must fail");
    assert_eq!(
        err,
        FieldBindingError::NonCanonicalPayload {
            index: 3,
            value: 27,
            limit: 27,
        }
    );
    assert_eq!(session.live_handle_count(), 0);

    // Valid ordinals bind cleanly.
    let good_bytes = [0u8, 1, 13, 26];
    let good_src = AlignedBytes {
        bytes: &good_bytes,
        align: 1,
    };
    let bound = BackingTransfer {
        session: &mut session,
        write_api_ns: &mut write_ns,
        peak_staging_bytes: &mut staging,
        settlement_proven: &mut settled,
    }
    .bind_field(
        &tri_desc,
        None,
        ResidentBinding {
            layout: &layout,
            marker: marker.get(),
            resolve: |_| None,
        },
        Some(&good_src),
        |token| marker.set(Some((token, true))),
        |e| panic!("unexpected field error: {e:?}"),
        |e| panic!("unexpected device error: {e}"),
        |_, _, _| panic!("typed bytes used"),
    )
    .expect("canonical TriMap binds");
    assert_eq!(session.live_handle_count(), 1);
    assert_eq!(session.read(bound.handle, 0, 4).unwrap(), good_bytes);

    // Payload digest mismatch against resident stamp is rejected.
    let mut wrong_payload = tri_desc.clone();
    wrong_payload.mapping_payload = Some(MappingPayloadContract {
        payload_digest: [0xB2; 32],
        ..tri_payload
    });
    assert_eq!(
        wrong_payload.validate_against_resident(&bound.stamp, 4),
        Err(FieldBindingError::PayloadMismatch)
    );

    // Unsupported mapping carriers (f32, i32, bool) are rejected.
    for bad_elem in [
        ScalarFieldElem::F32,
        ScalarFieldElem::F64,
        ScalarFieldElem::I32,
        ScalarFieldElem::I64,
        ScalarFieldElem::Bool,
    ] {
        let mut bad_desc = tri_desc.clone();
        bad_desc.elem = bad_elem;
        assert_eq!(
            bad_desc.validate(),
            Err(FieldBindingError::UnsupportedMappingCarrier { elem: bad_elem })
        );
    }

    // cardinality_limit >= carrier capacity is rejected.
    let mut bad_limit = tri_desc;
    bad_limit.mapping_payload = Some(MappingPayloadContract {
        cardinality_limit: 256,
        ..tri_payload
    });
    assert!(matches!(
        bad_limit.validate(),
        Err(FieldBindingError::InvalidLayout(_))
    ));

    // Under-aligned u32 mapping carrier backing is rejected before allocation.
    let nine_payload = MappingPayloadContract {
        payload_digest: [0xC3; 32],
        cardinality_limit: 512,
        input_count: 9,
        output_radix: 2,
    };
    let u32_desc = FieldViewDescriptor {
        field_id: 43,
        domain_digest: [0x44; 32],
        layout: FieldViewLayoutKind::Compact,
        elem: ScalarFieldElem::U32,
        shape: vec![2],
        active_count: 2,
        mask_digest: None,
        mapping_payload: Some(nine_payload),
        semantic_version: 1,
        writable: true,
    };
    let raw_u32 = [0u8; 8];
    let unaligned_src = AlignedBytes {
        bytes: &raw_u32,
        align: 2,
    };
    let align_err = BackingTransfer {
        session: &mut session,
        write_api_ns: &mut write_ns,
        peak_staging_bytes: &mut staging,
        settlement_proven: &mut settled,
    }
    .bind_field(
        &u32_desc,
        None,
        ResidentBinding {
            layout: &layout,
            marker: None,
            resolve: |_| None,
        },
        Some(&unaligned_src),
        |_| panic!("unaligned backing must not mark resident"),
        |e| e,
        |e| panic!("unexpected device error: {e}"),
        |_, _, _| panic!("must not invoke fallback"),
    )
    .err()
    .expect("under-aligned backing must fail");
    assert_eq!(
        align_err,
        FieldBindingError::AlignmentMismatch {
            expected: 4,
            found: 2,
        }
    );

    // Full-range u8 (Board = 256 boards, limit = 0) accepts all 256 bytes 0..=255.
    let board_payload = MappingPayloadContract {
        payload_digest: [0xD4; 32],
        cardinality_limit: 0,
        input_count: 8,
        output_radix: 2,
    };
    let all_boards: Vec<u8> = (0u8..=255).collect();
    assert!(
        board_payload
            .validate_payload_bytes(ScalarFieldElem::U8, &all_boards)
            .is_ok()
    );
}
