//! Race-resistant, descriptor-relative document reads for package transports.
use super::{Arg, FsError, Reply, expect_int, expect_str};

pub(super) const ROUTE: &str = "package_fs:read";
pub(super) const SHA256_MATCHES_ROUTE: &str = "package_fs:sha256_matches";

fn expect_usize(
    route: &'static str,
    args: &[Arg],
    index: usize,
    name: &str,
) -> Result<usize, FsError> {
    let raw = expect_int(route, args, index, name)?;
    usize::try_from(raw)
        .map_err(|_| FsError::invalid_argument(route, format!("{name} must be non-negative")))
}

/// Compute SHA-256 over `data[start1..start1+len1] || data[start2..start2+len2]` and compare
/// against the 32-byte digest at `data[expected_pos..expected_pos+32]`.
pub(super) fn sha256_matches(args: &[Arg]) -> Result<Reply, FsError> {
    let route = SHA256_MATCHES_ROUTE;
    let data = super::expect_bytes(route, args, 0)?;
    let start1 = expect_usize(route, args, 1, "start1")?;
    let len1 = expect_usize(route, args, 2, "len1")?;
    let start2 = expect_usize(route, args, 3, "start2")?;
    let len2 = expect_usize(route, args, 4, "len2")?;
    let expected_pos = expect_usize(route, args, 5, "expected_pos")?;
    let end1 = start1
        .checked_add(len1)
        .filter(|&end| end <= data.len())
        .ok_or_else(|| FsError::invalid_argument(route, "range 1 out of bounds"))?;
    let end2 = start2
        .checked_add(len2)
        .filter(|&end| end <= data.len())
        .ok_or_else(|| FsError::invalid_argument(route, "range 2 out of bounds"))?;
    let expected_end = expected_pos
        .checked_add(32)
        .filter(|&end| end <= data.len())
        .ok_or_else(|| FsError::invalid_argument(route, "expected digest out of bounds"))?;
    let mut hasher = crate::sha256::Sha256::new();
    if len1 > 0 {
        hasher.update(&data[start1..end1]);
    }
    if len2 > 0 {
        hasher.update(&data[start2..end2]);
    }
    let digest = hasher.finalize();
    Ok(Reply::Bool(digest == data[expected_pos..expected_end]))
}

pub(super) fn read(args: &[Arg]) -> Result<Reply, FsError> {
    let root = expect_str(ROUTE, args, 0, "root")?;
    let path = expect_str(ROUTE, args, 1, "document")?;
    let max = expect_int(ROUTE, args, 2, "max")?;
    if max < 0
        || path.is_empty()
        || path.contains(['\\', ':', '\0'])
        || path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(FsError::invalid_argument(
            ROUTE,
            "invalid document path or limit",
        ));
    }
    read_inner(root, path, max as u64)
}

#[cfg(unix)]
fn read_inner(root: &str, path: &str, max: u64) -> Result<Reply, FsError> {
    use std::ffi::CString;
    use std::io::Read;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::OpenOptionsExt;

    let error = |e: std::io::Error| FsError::from_io(ROUTE, path, &e);
    // Trailing slashes or `/.` make the kernel follow a final symlink even
    // with O_NOFOLLOW. Strip those suffixes, preserving the filesystem root.
    let mut root_path = root;
    loop {
        let trimmed = root_path.trim_end_matches('/');
        root_path = if trimmed.is_empty() && !root_path.is_empty() {
            "/"
        } else {
            trimmed
        };
        if let Some(parent) = root_path.strip_suffix("/.") {
            root_path = if parent.is_empty() { "/" } else { parent };
        } else {
            break;
        }
    }
    let mut dir = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(root_path)
        .map_err(&error)?;
    let mut parts = path.split('/').peekable();
    while let Some(part) = parts.next() {
        let name = CString::new(part)
            .map_err(|_| FsError::invalid_argument(ROUTE, "invalid document path"))?;
        let flags = libc::O_RDONLY
            | libc::O_NOFOLLOW
            | libc::O_CLOEXEC
            | libc::O_NONBLOCK
            | if parts.peek().is_some() {
                libc::O_DIRECTORY
            } else {
                0
            };
        // SAFETY: the name is NUL terminated and dir is an open directory; a
        // successful descriptor becomes exclusively owned by File immediately.
        let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags) };
        if fd < 0 {
            return Err(error(std::io::Error::last_os_error()));
        }
        // SAFETY: openat returned a new owned descriptor.
        dir = unsafe { std::fs::File::from_raw_fd(fd) };
    }
    if !dir.metadata().map_err(&error)?.is_file() {
        return Err(FsError::invalid_argument(
            ROUTE,
            "document is not a regular file",
        ));
    }
    let mut bytes = Vec::new();
    dir.take(max.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(error)?;
    if bytes.len() as u64 > max {
        return Err(FsError::invalid_argument(ROUTE, "document exceeds limit"));
    }
    Ok(Reply::Bytes(bytes))
}

#[cfg(not(unix))]
fn read_inner(_root: &str, _path: &str, _max: u64) -> Result<Reply, FsError> {
    Err(FsError::invalid_argument(
        ROUTE,
        "confined reads unavailable on this platform",
    ))
}
