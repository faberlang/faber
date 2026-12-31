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
