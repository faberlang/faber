//! Persistent, explicitly closed filesystem reader handles.
use super::{FsError, expect_int, expect_str};
use crate::value::{Arg, Reply};
use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, OnceLock};

struct Reader {
    file: File,
    path: String,
}

static NEXT: AtomicI64 = AtomicI64::new(1);
static READERS: OnceLock<Mutex<HashMap<i64, Reader>>> = OnceLock::new();

fn readers() -> &'static Mutex<HashMap<i64, Reader>> {
    READERS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn open(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "file_reader:open";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let file = File::open(path).map_err(|err| FsError::from_io(ROUTE, path, &err))?;
    let id = NEXT
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| FsError::unavailable(ROUTE, "reader handles exhausted"))?;
    readers()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            id,
            Reader {
                file,
                path: path.to_owned(),
            },
        );
    Ok(Reply::Int(id))
}

pub(super) fn next(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "file_reader:next";
    let id = expect_int(ROUTE, args, 0, "reader")?;
    let size = expect_int(ROUTE, args, 1, "max_bytes")?;
    let mut table = readers()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let reader = table
        .get_mut(&id)
        .ok_or_else(|| FsError::closed(ROUTE, "reader closed"))?;
    if size < 1 {
        return Err(FsError::invalid_argument(
            ROUTE,
            "max_bytes must be positive",
        ));
    }
    // A bound is a maximum, not a demand to allocate the entire request.
    let size = usize::try_from(size).unwrap_or(usize::MAX).min(64 * 1024);
    let mut bytes = vec![0; size];
    let count = loop {
        match reader.file.read(&mut bytes) {
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(FsError::from_io(ROUTE, &reader.path, &err)),
            Ok(count) => break count,
        }
    };
    bytes.truncate(count);
    if count == 0 {
        table.remove(&id);
    }
    Ok(Reply::Bytes(bytes))
}

pub(super) fn close(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "file_reader:close";
    let id = expect_int(ROUTE, args, 0, "reader")?;
    readers()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&id);
    Ok(Reply::Unit)
}

pub(super) fn reset() {
    readers()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}
