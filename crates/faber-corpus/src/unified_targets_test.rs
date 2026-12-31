use super::{RefusalClass, TargetPrep, decode_clif_child_status};

#[test]
fn child_setup_status_is_distinct_from_user_exit_and_preserves_refusals() {
    // The running marker means the process exit, including 125, belongs to the program.
    assert!(decode_clif_child_status(b"running").is_none());
    assert!(matches!(
        decode_clif_child_status(
            br#"{"kind":"failed","phase":"setup","diagnostics":"setup failed"}"#
        ),
        Some(TargetPrep::Failed { phase: "setup", .. })
    ));
    assert!(matches!(
        decode_clif_child_status(
            br#"{"kind":"refused","phase":"jit","class":"not-yet","diagnostics":"declined"}"#
        ),
        Some(TargetPrep::Refused {
            phase: "jit",
            class: RefusalClass::NotYet,
            ..
        })
    ));
}

#[test]
fn status_pipe_drains_large_messages_without_unbounded_capture() {
    use std::io::Write;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::time::{Duration, Instant};

    let mut descriptors = [0; 2];
    // SAFETY: the array holds both descriptors returned by pipe.
    assert_eq!(unsafe { libc::pipe(descriptors.as_mut_ptr()) }, 0);
    // SAFETY: pipe returned two unique, owned descriptors.
    let (mut reader, mut writer) = unsafe {
        (
            std::fs::File::from_raw_fd(descriptors[0]),
            std::fs::File::from_raw_fd(descriptors[1]),
        )
    };
    // SAFETY: the reader descriptor is valid for both fcntl operations.
    let flags = unsafe { libc::fcntl(reader.as_raw_fd(), libc::F_GETFL) };
    assert!(flags >= 0);
    assert_eq!(
        unsafe { libc::fcntl(reader.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) },
        0
    );
    let child = std::thread::spawn(move || writer.write_all(&vec![b'x'; 1024 * 1024 + 1]));
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut bytes = Vec::new();
    let mut overflow = false;
    let mut error = None;
    while !child.is_finished() {
        super::drain_clif_child_status(&mut reader, &mut bytes, &mut overflow, &mut error);
        assert!(Instant::now() < deadline, "status writer stalled");
        std::thread::yield_now();
    }
    child.join().expect("writer thread").expect("write status");
    super::drain_clif_child_status(&mut reader, &mut bytes, &mut overflow, &mut error);
    assert!(error.is_none());
    assert!(overflow);
    assert_eq!(bytes.len(), 1024 * 1024);
}

#[cfg(all(
    unix,
    feature = "mir-clif",
    feature = "run",
    feature = "device-runtime"
))]
#[test]
fn clif_jit_child_scopes_admitted_cpu_capability_provider() {
    use faber_leaf::Reply;
    use std::io::Read;
    use std::os::fd::FromRawFd;

    fn cpu_device_count_and_reason() -> (usize, Option<String>) {
        let Reply::Map(fields) = faber_leaf::serve("faber:machine/capability", &[])
            .expect("route exists")
            .expect("serve succeeds")
        else {
            panic!("expected capability map");
        };
        let (_, backends) = fields
            .iter()
            .find(|(k, _)| k == "backends")
            .expect("backends field");
        let Reply::List(rows) = backends else {
            panic!("expected backends list");
        };
        let Reply::Map(cpu) = &rows[0] else {
            panic!("expected cpu row");
        };
        let (_, devices) = cpu
            .iter()
            .find(|(k, _)| k == "devices")
            .expect("devices field");
        let (_, unavailable) = cpu
            .iter()
            .find(|(k, _)| k == "unavailable")
            .expect("unavailable field");
        let count = match devices {
            Reply::List(items) => items.len(),
            _ => 0,
        };
        let reason = match unavailable {
            Reply::Str(s) => Some(s.clone()),
            _ => None,
        };
        (count, reason)
    }

    fn status_pipe() -> (std::fs::File, Option<std::fs::File>) {
        let mut descriptors = [0; 2];
        // SAFETY: the array holds both descriptors returned by pipe.
        assert_eq!(unsafe { libc::pipe(descriptors.as_mut_ptr()) }, 0);
        // SAFETY: pipe returned two unique, owned descriptors.
        unsafe {
            (
                std::fs::File::from_raw_fd(descriptors[0]),
                Some(std::fs::File::from_raw_fd(descriptors[1])),
            )
        }
    }

    thread_local! {
        static OBSERVED: std::cell::RefCell<Option<(usize, Option<String>)>> =
            const { std::cell::RefCell::new(None) };
    }

    unsafe extern "C" fn capture_capability(_arena: *const std::ffi::c_void) -> i32 {
        OBSERVED.with(|slot| *slot.borrow_mut() = Some(cpu_device_count_and_reason()));
        0
    }

    let cpu = faber_cli_core::device_cli::clif_device::open_case_cpu_session(
        std::path::Path::new("unified-capability-case.fab"),
        std::num::NonZeroU32::new(1),
        std::num::NonZeroU32::MIN,
        false,
        false,
    )
    .expect("CPU admission succeeds");
    assert!(cpu.capability_provider.is_some());

    // Admitted CPU provider is visible during child execution and cleared afterward.
    let (mut reader, mut writer) = status_pipe();
    let prep = super::run_clif_jit_child(
        Vec::new(),
        capture_capability,
        cpu.capability_provider,
        &mut writer,
    );
    assert!(matches!(
        prep,
        TargetPrep::Completed {
            exit_code: Some(0),
            ..
        }
    ));
    let mut marker = String::new();
    reader.read_to_string(&mut marker).expect("read status");
    assert_eq!(marker, "running");
    assert_eq!(
        OBSERVED.with(|slot| slot.borrow_mut().take()),
        Some((1, None))
    );
    assert_eq!(
        cpu_device_count_and_reason(),
        (0, Some("no capability provider installed".into()))
    );

    // Tensor and host paths pass None and observe no installed provider.
    let (mut reader, mut writer) = status_pipe();
    let prep = super::run_clif_jit_child(Vec::new(), capture_capability, None, &mut writer);
    assert!(matches!(
        prep,
        TargetPrep::Completed {
            exit_code: Some(0),
            ..
        }
    ));
    let mut marker = String::new();
    reader.read_to_string(&mut marker).expect("read status");
    assert_eq!(marker, "running");
    assert_eq!(
        OBSERVED.with(|slot| slot.borrow_mut().take()),
        Some((0, Some("no capability provider installed".into())))
    );
    assert_eq!(
        cpu_device_count_and_reason(),
        (0, Some("no capability provider installed".into()))
    );
}
