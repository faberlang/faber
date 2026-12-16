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
