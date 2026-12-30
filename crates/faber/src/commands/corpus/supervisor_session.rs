//! Terminate members of a dedicated whole-case worker session.

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) fn available() -> bool {
    process_ids().is_some()
}

/// Observe exit without reaping, so the kernel cannot reuse the session leader's PID before
/// all remaining members have been signaled.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) fn exited_unreaped(leader: u32) -> std::io::Result<bool> {
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    let result = unsafe {
        libc::waitid(
            libc::P_PID,
            leader,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        )
    };
    if result == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { info.si_pid() } != 0)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn exited_unreaped(_leader: u32) -> std::io::Result<bool> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "session wait unavailable",
    ))
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn available() -> bool {
    false
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(super) fn terminate(leader: u32) {
    let Ok(session) = i32::try_from(leader) else {
        return;
    };
    // Kill the leader first so it cannot create further target groups. Its unreaped PID
    // reserves the session identity while the remaining members are enumerated.
    unsafe {
        if libc::getsid(session) == session {
            libc::kill(session, libc::SIGKILL);
        }
    }
    for _ in 0..4 {
        let Some(pids) = process_ids() else {
            eprintln!("unified worker session {session}: cannot enumerate descendants");
            return;
        };
        let mut found = false;
        for pid in pids {
            if pid == session {
                continue;
            }
            // Only signal a process observed in this session, never an unverified group.
            unsafe {
                if libc::getsid(pid) == session {
                    found = true;
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        }
        if !found {
            return;
        }
    }
}

#[cfg(target_os = "linux")]
fn process_ids() -> Option<Vec<i32>> {
    Some(
        std::fs::read_dir("/proc")
            .ok()?
            .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse::<i32>().ok())
            .filter(|pid| *pid > 0)
            .collect(),
    )
}

#[cfg(target_os = "macos")]
fn process_ids() -> Option<Vec<i32>> {
    #[link(name = "proc")]
    unsafe extern "C" {
        fn proc_listallpids(buffer: *mut libc::c_void, buffersize: i32) -> i32;
    }
    // libproc's count may grow between calls; retry rather than silently omit members.
    for _ in 0..4 {
        let count = unsafe { proc_listallpids(std::ptr::null_mut(), 0) };
        if count <= 0 {
            return None;
        }
        let mut pids = vec![0_i32; usize::try_from(count).ok()?.checked_add(256)?];
        let bytes = i32::try_from(pids.len().checked_mul(std::mem::size_of::<i32>())?).ok()?;
        let got = unsafe { proc_listallpids(pids.as_mut_ptr().cast(), bytes) };
        if got < 0 {
            return None;
        }
        let got = usize::try_from(got).ok()?;
        if got < pids.len() {
            pids.truncate(got);
            pids.retain(|pid| *pid > 0);
            return Some(pids);
        }
    }
    None
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn terminate(_leader: u32) {
    eprintln!("unified worker descendant cleanup is unavailable on this platform");
}
