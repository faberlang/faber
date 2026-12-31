use super::Slot;
#[cfg(feature = "mir-clif")]
use super::{close_in_child, register_worker};
#[cfg(feature = "mir-clif")]
use std::os::fd::{AsRawFd, FromRawFd};

#[test]
fn registration_is_exclusive_and_reusable() {
    static TEST: Slot = Slot::new();
    let guard = TEST.register(10, 11).expect("registration");
    assert!(TEST.register(12, 13).is_err());
    drop(guard);
    assert!(TEST.register(12, 13).is_ok());
    assert!(TEST.register(0, 13).is_err());
}

#[cfg(feature = "mir-clif")]
#[test]
fn fork_child_closes_control_fds_but_keeps_status_pipe() {
    let mut controls = [0; 2];
    let mut status = [0; 2];
    // SAFETY: each array holds the two descriptors returned by pipe.
    assert_eq!(unsafe { libc::pipe(controls.as_mut_ptr()) }, 0);
    assert_eq!(unsafe { libc::pipe(status.as_mut_ptr()) }, 0);
    // SAFETY: every descriptor is uniquely owned in the parent.
    let (control_read, control_write, status_read, status_write) = unsafe {
        (
            std::fs::File::from_raw_fd(controls[0]),
            std::fs::File::from_raw_fd(controls[1]),
            std::fs::File::from_raw_fd(status[0]),
            std::fs::File::from_raw_fd(status[1]),
        )
    };
    let _registration =
        register_worker(controls[0], controls[1]).expect("register worker descriptors");
    // The child performs only async-signal-safe descriptor operations and _exit.
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0);
    if pid == 0 {
        close_in_child();
        let closed = unsafe { libc::fcntl(controls[0], libc::F_GETFD) } == -1
            && unsafe { libc::fcntl(controls[1], libc::F_GETFD) } == -1;
        let byte = [u8::from(closed)];
        let written = unsafe { libc::write(status_write.as_raw_fd(), byte.as_ptr().cast(), 1) };
        unsafe { libc::_exit(if written == 1 { 0 } else { 1 }) };
    }
    let mut byte = [0_u8];
    // SAFETY: status_read is a valid descriptor and the byte array is writable.
    assert_eq!(
        unsafe { libc::read(status_read.as_raw_fd(), byte.as_mut_ptr().cast(), 1) },
        1
    );
    let mut status_code = 0;
    // SAFETY: pid is our child and status_code is writable.
    assert_eq!(unsafe { libc::waitpid(pid, &mut status_code, 0) }, pid);
    assert!(libc::WIFEXITED(status_code));
    assert_eq!(libc::WEXITSTATUS(status_code), 0);
    assert_eq!(byte, [1]);
    // Closing descriptors in the child must not affect the parent.
    assert!(unsafe { libc::fcntl(control_read.as_raw_fd(), libc::F_GETFD) } >= 0);
    assert!(unsafe { libc::fcntl(control_write.as_raw_fd(), libc::F_GETFD) } >= 0);
}
