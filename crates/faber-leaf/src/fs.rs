//! Blocking filesystem effects for the `solum:*` and `file_reader:*` routes.
//!
//! Positional `Arg` values become owned `Reply` values or structured `FsError` failures; no
//! compiler arenas cross this boundary; reader handles index a persistent side table. Paths use
//! host filesystem rules and relative paths use the process working directory. Async-named
//! aliases run the same blocking handlers. The runtime adapters own value conversion and frame
//! delivery; Norma turns the `solum:status` map into `FileStatus`.
//!
//! Operations access real files without sandboxing or rollback. Most I/O errors propagate;
//! predicates deliberately collapse lookup/open failures to `false`, and path resolution has a
//! best-effort fallback. Text file reads require UTF-8; returned host paths use lossy conversion.
//! Range reads have a separate allocation ceiling. Whole-file digesting reads fixed-size blocks;
//! memory mapping is not routed here. See `crate::serve` for dispatch and `fs_test.rs` for focused
//! filesystem contracts.

#[cfg(test)]
#[path = "fs_test.rs"]
mod tests;

#[path = "fs_confined.rs"]
mod confined;

#[path = "fs_reader.rs"]
mod reader;

pub(crate) fn reset_readers() {
    reader::reset();
}

use crate::error::FsError;
use crate::sha256::{Sha256, hex};
use crate::value::{Arg, Reply};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

/// Maximum requested length of one `solum:partem` read, in bytes (512 MiB).
///
/// Requests above this implementation ceiling fail before opening or allocating the file buffer.
/// `solum:inveni` shares the range reader and this limit; whole-file reads do not use it.
pub const MAX_RANGE_READ_BYTES: usize = 512 * 1024 * 1024;

const APPEND_ASYNC_ROUTE: &str = "solum:apponet";

/// Route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[
    "seratura:acquire",
    "seratura:release",
    "solum:lege",
    "solum:hauri",
    confined::ROUTE,
    confined::SHA256_MATCHES_ROUTE,
    "solum:hauriet",
    "solum:digere",
    "solum:partem",
    "file_reader:open",
    "file_reader:next",
    "file_reader:close",
    "solum:inveni",
    "solum:carpe",
    "solum:carpiet",
    "solum:scribe",
    "solum:scribet",
    "solum:funde",
    "solum:conde",
    "solum:appone",
    APPEND_ASYNC_ROUTE,
    "solum:exstat",
    "solum:exstabit",
    "solum:directoriumne",
    "solum:regularene",
    "solum:legibilene",
    "solum:vinculumne",
    "solum:mensura",
    "solum:modus",
    "solum:status",
    "solum:status_async",
    "solum:sequere",
    "solum:sequetur",
    "solum:vincula",
    "solum:dele",
    "solum:delet",
    "solum:copy",
    "solum:copy_async",
    "solum:renomina",
    "solum:renominabit",
    "solum:tange",
    "solum:tanget",
    "solum:modum",
    "solum:crea",
    "solum:creabit",
    "solum:enumera",
    "solum:enumerabit",
    "solum:amputa",
    "solum:amputabit",
    "solum:iunge",
    "solum:parens",
    "solum:nomen",
    "solum:suffixum",
    "solum:absolve",
    "solum:domus",
    "solum:temporarium",
    "solum:crea_temporarium",
];

/// Resolve an operation name under `faber:fs/<op>` to its registered legacy route string.
#[must_use]
pub(crate) fn legacy_route_for_op(op: &str) -> Option<&'static str> {
    ROUTES.iter().copied().find(|route| {
        let Some((prefix, suffix)) = route.split_once(':') else {
            return false;
        };
        suffix == op && prefix != "seratura" && prefix != "package_fs" && prefix != "file_reader"
    })
}

/// Test exact route membership without validating arguments or touching the filesystem.
///
/// Returns `false` for unknown names, including unregistered names with the `solum:` prefix.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Execute one registered filesystem operation synchronously on the calling thread.
///
/// Returns `None` for an unknown route without examining `args`. `Some(Ok(reply))` is an owned
/// result; mutations generally return `Reply::Unit`. Async-named aliases have identical behavior
/// and report the canonical handler's route in failures. Most handlers read only their required
/// positional slots and ignore trailing arguments; `domus` and `temporarium` require no arguments.
///
/// Read/write operations take a path string first, followed by data where needed. `hauri` accepts
/// an optional nonnegative metadata size ceiling; `partem` takes a nonnegative byte offset and
/// length bounded by [`MAX_RANGE_READ_BYTES`]. Short range reads, including beyond EOF, succeed.
/// `inveni(path, pattern, offset, length)` searches UTF-8 pattern bytes within that range and
/// returns an absolute byte offset or `-1`; an empty pattern returns the supplied offset.
/// `digere(path)` streams the file through SHA-256 and returns lowercase hexadecimal text.
/// `file_reader:open(path)` returns an owned handle; `file_reader:next(handle, max_bytes)`
/// returns up to the bound, or empty bytes at EOF and releases the handle. `file_reader:close`
/// releases a handle early and is idempotent. Execution reset also releases readers.
/// `carpe` returns lines without line endings. `funde` requires bytes; `conde` accepts text or
/// bytes and stages a replacement before renaming it over the destination.
///
/// Metadata predicates return booleans, suppressing host lookup failures. `status` inspects the
/// link itself, whereas `mensura`, `modus`, and regular-file/directory predicates follow links.
/// The status map contains `mode`, `link_count`, `owner`, `group`, `byte_length`, `modified`,
/// `is_directory`, and `is_symlink`. Modification time is epoch milliseconds, or zero when
/// unavailable/unrepresentable; sizes/counts saturate at `i64::MAX`. Non-Unix mode/owner/group are
/// zero and link count is one. Unix mode retains permission/special bits, not file-type bits.
/// `copy`, `renomina`, and `vincula` take source/destination strings; `modum` takes path and mode.
/// `crea` creates ancestors, `amputa` recursively removes a directory, `dele` removes a file/link,
/// and `tange` updates modification time or creates an empty missing file without truncating it.
/// `enumera` returns entry names in host iteration order, not sorted paths. `iunge` accepts either
/// one string list (an empty list yields an empty path) or individual string arguments. Missing
/// parent/name/suffix components become empty strings; a present suffix includes its dot.
/// `absolve` need not name an existing file and is not guaranteed absolute if reading the working
/// directory fails. `domus` uses `HOME`, falling back to `/`; `temporarium` uses the host temporary
/// directory.
///
/// # Errors
///
/// `Some(Err(error))` reports missing or mistyped required arguments, invalid numeric ranges,
/// unsupported Unix-only mode/symlink operations, invalid UTF-8 text, or host I/O failure.
/// Errors carry a kind, canonical route, and path where available, not compiler diagnostics.
/// A mutation may have taken effect before an error; in particular, a directory sync failure
/// after a durable replacement's rename does not restore the old file.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, FsError>> {
    let result = match route {
        "seratura:acquire" => crate::fs_lock::acquire(args),
        "seratura:release" => crate::fs_lock::release(args),
        "solum:lege" => read_text(args).map(Reply::Str),
        "solum:hauri" | "solum:hauriet" => read_bytes(args),
        confined::ROUTE => confined::read(args),
        confined::SHA256_MATCHES_ROUTE => confined::sha256_matches(args),
        "solum:digere" => digest_file(args),
        "solum:partem" => read_range(args),
        "file_reader:open" => reader::open(args),
        "file_reader:next" => reader::next(args),
        "file_reader:close" => reader::close(args),
        "solum:inveni" => find(args),
        "solum:carpe" | "solum:carpiet" => read_lines(args),
        "solum:scribe" | "solum:scribet" => write_text(args),
        "solum:funde" => write_bytes(args),
        "solum:conde" => write_durably(args),
        "solum:appone" => append_text(args),
        "solum:apponet" => match args.get(1) {
            Some(Arg::Str(_)) => append_text(args),
            _ => append_bytes(args),
        },
        "solum:exstat" | "solum:exstabit" => exists(args),
        "solum:directoriumne" => is_directory(args),
        "solum:regularene" => is_regular(args),
        "solum:legibilene" => is_readable(args),
        "solum:vinculumne" => is_symlink(args),
        "solum:mensura" => byte_length(args),
        "solum:modus" => mode(args),
        "solum:status" | "solum:status_async" => file_status(args),
        "solum:sequere" | "solum:sequetur" => read_link(args),
        "solum:vincula" => create_link(args),
        "solum:dele" | "solum:delet" => delete_file(args),
        "solum:copy" | "solum:copy_async" => copy_file(args),
        "solum:renomina" | "solum:renominabit" => rename_path(args),
        "solum:tange" | "solum:tanget" => touch(args),
        "solum:modum" => set_mode(args),
        "solum:crea" | "solum:creabit" => create_dir(args),
        "solum:enumera" | "solum:enumerabit" => list_dir(args),
        "solum:amputa" | "solum:amputabit" => remove_tree(args),
        "solum:iunge" => join(args),
        "solum:parens" => parent(args),
        "solum:nomen" => file_name(args),
        "solum:suffixum" => extension(args),
        "solum:absolve" => resolve(args),
        "solum:domus" => home(args),
        "solum:temporarium" => temp_dir(args),
        "solum:crea_temporarium" => create_temp_dir(args),
        _ => return None,
    };
    Some(result)
}

/// Borrow a required positional string without coercion; missing and mistyped slots are errors.
fn expect_str<'a>(
    route: &'static str,
    args: &'a [Arg],
    index: usize,
    name: &str,
) -> Result<&'a str, FsError> {
    match args.get(index) {
        Some(Arg::Str(value)) => Ok(value),
        Some(_) => Err(FsError::invalid_argument(
            route,
            format!("{name} must be textus"),
        )),
        None => Err(FsError::invalid_argument(route, format!("missing {name}"))),
    }
}

/// Require a signed integer slot; each operation separately checks its meaningful range.
fn expect_int(route: &'static str, args: &[Arg], index: usize, name: &str) -> Result<i64, FsError> {
    match args.get(index) {
        Some(Arg::Int(value)) => Ok(*value),
        Some(_) => Err(FsError::invalid_argument(
            route,
            format!("{name} must be numerus"),
        )),
        None => Err(FsError::invalid_argument(route, format!("missing {name}"))),
    }
}

/// Borrow binary data only from `Arg::Bytes`; lists and strings are not implicitly converted here.
fn expect_bytes<'a>(
    route: &'static str,
    args: &'a [Arg],
    index: usize,
) -> Result<&'a [u8], FsError> {
    match args.get(index) {
        Some(Arg::Bytes(value)) => Ok(value),
        Some(_) => Err(FsError::invalid_argument(route, "data must be list<b8>")),
        None => Err(FsError::invalid_argument(route, "missing data")),
    }
}

/// Accept one string list or a nonempty sequence of string arguments; preserve component order.
/// An empty string list is valid, but an absent argument list is not.
fn join_parts(route: &'static str, args: &[Arg]) -> Result<Vec<String>, FsError> {
    match args {
        [Arg::Strs(value)] => Ok(value.clone()),
        [] => Err(FsError::invalid_argument(route, "missing parts")),
        other => other
            .iter()
            .map(|arg| match arg {
                Arg::Str(value) => Ok(value.clone()),
                _ => Err(FsError::invalid_argument(
                    route,
                    "parts must be lista<textus>",
                )),
            })
            .collect(),
    }
}

/// Enforce the exact empty opener used by environment-derived directory queries.
fn empty_ok(route: &'static str, args: &[Arg]) -> Result<(), FsError> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(FsError::invalid_argument(route, "unexpected arguments"))
    }
}

/// Read a whole file as UTF-8, refusing directories first for a stable error kind.
fn read_text(args: &[Arg]) -> Result<String, FsError> {
    const ROUTE: &str = "solum:lege";
    let path = expect_str(ROUTE, args, 0, "path")?;
    refuse_directory(ROUTE, path)?;
    fs::read_to_string(path).map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Read all bytes, optionally rejecting a metadata length above the caller's ceiling.
/// The metadata check is not a bounded read: a concurrently growing file can exceed the ceiling.
fn read_bytes(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:hauri";
    let path = expect_str(ROUTE, args, 0, "path")?;
    refuse_directory(ROUTE, path)?;
    if args.len() > 1 {
        let max = expect_int(ROUTE, args, 1, "max")?;
        let max = u64::try_from(max)
            .map_err(|_| FsError::invalid_argument(ROUTE, "max must be non-negative"))?;
        let size = fs::metadata(path)
            .map(|meta| meta.len())
            .map_err(|err| FsError::from_io(ROUTE, path, &err))?;
        if size > max {
            return Err(FsError::invalid_argument(
                ROUTE,
                format!("file is {size} bytes, exceeding the {max}-byte ceiling"),
            ));
        }
    }
    fs::read(path)
        .map(Reply::Bytes)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Stream a file through the fixed-state SHA-256 engine without materializing its contents.
fn digest_file(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:digere";
    const BLOCK_BYTES: usize = 64 * 1024;
    let path = expect_str(ROUTE, args, 0, "path")?;
    let mut file = File::open(path).map_err(|err| FsError::from_io(ROUTE, path, &err))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; BLOCK_BYTES];
    loop {
        let count = match file.read(&mut buffer) {
            Ok(count) => count,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(FsError::from_io(ROUTE, path, &err)),
        };
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(Reply::Str(hex(&hasher.finalize())))
}

/// Wrap the shared range reader in the binary reply used by `solum:partem`.
fn read_range(args: &[Arg]) -> Result<Reply, FsError> {
    read_range_bytes(args).map(Reply::Bytes)
}

/// Read at most the requested byte range, capped before allocation; EOF is a successful short read.
/// Regular-file metadata shrinks the allocation to the apparent remaining size. Metadata failure
/// or a nonregular file leaves the requested bound in force; seeking and reading can still fail.
fn read_range_bytes(args: &[Arg]) -> Result<Vec<u8>, FsError> {
    const ROUTE: &str = "solum:partem";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let start = expect_int(ROUTE, args, 1, "offset")?;
    let length = expect_int(ROUTE, args, 2, "length")?;
    let start = u64::try_from(start)
        .map_err(|_| FsError::invalid_argument(ROUTE, "offset must be non-negative"))?;
    let length = usize::try_from(length)
        .map_err(|_| FsError::invalid_argument(ROUTE, "length must be non-negative"))?;
    if length > MAX_RANGE_READ_BYTES {
        return Err(FsError::invalid_argument(
            ROUTE,
            format!("length must be at most {MAX_RANGE_READ_BYTES} bytes"),
        ));
    }
    let mut file = File::open(path).map_err(|err| FsError::from_io(ROUTE, path, &err))?;
    // Metadata is only an allocation hint: the file can shrink after it is inspected, so only
    // bytes actually filled by the loop belong in the reply.
    let wanted = match file.metadata() {
        Ok(meta) if meta.is_file() => {
            length.min(usize::try_from(meta.len().saturating_sub(start)).unwrap_or(usize::MAX))
        }
        Ok(meta) if meta.is_dir() => return Err(FsError::is_a_directory(ROUTE, path)),
        _ => length,
    };
    file.seek(SeekFrom::Start(start))
        .map_err(|err| FsError::from_io(ROUTE, path, &err))?;
    let mut bytes = vec![0_u8; wanted];
    let mut filled = 0;
    while filled < wanted {
        match file.read(&mut bytes[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            // WHY: a signal without `SA_RESTART` interrupts the read with no
            // bytes transferred, so the range is still whole and the call
            // retries rather than reporting a spurious `io` failure.
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(FsError::from_io(ROUTE, path, &err)),
        }
    }
    bytes.truncate(filled);
    Ok(bytes)
}

/// Search one bounded range for literal UTF-8 bytes, not characters or a regular expression.
/// Return `-1` on absence or offset overflow; range-read failures keep the `solum:partem` route.
fn find(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:inveni";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let pattern = expect_str(ROUTE, args, 1, "pattern")?;
    let offset = expect_int(ROUTE, args, 2, "offset")?;
    let length = expect_int(ROUTE, args, 3, "length")?;
    let bytes = read_range_bytes(&[
        Arg::Str(path.to_owned()),
        Arg::Int(offset),
        Arg::Int(length),
    ])?;
    let needle = pattern.as_bytes();
    // WHY: `windows(0)` panics; an empty pattern matches at the range start.
    if needle.is_empty() {
        return Ok(Reply::Int(offset));
    }
    let found = bytes
        .windows(needle.len())
        .position(|window| window == needle)
        .and_then(|pos| offset.checked_add(i64::try_from(pos).ok()?));
    Ok(Reply::Int(found.unwrap_or(-1)))
}

/// Split a UTF-8 whole-file read with Rust line rules; empty files produce no lines.
/// Read failures use `solum:lege`, since this operation delegates to the text reader.
fn read_lines(args: &[Arg]) -> Result<Reply, FsError> {
    let text = read_text(args)?;
    Ok(Reply::Strs(text.lines().map(str::to_owned).collect()))
}

/// Create or truncate a file with UTF-8 bytes; success does not imply an explicit disk sync.
fn write_text(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:scribe";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let data = expect_str(ROUTE, args, 1, "data")?;
    fs::write(path, data)
        .map(|()| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Create or truncate a file with uninterpreted bytes, without an explicit disk sync.
fn write_bytes(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:funde";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let data = expect_bytes(ROUTE, args, 1)?;
    fs::write(path, data)
        .map(|()| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Accept text or binary data and delegate replacement ordering to `replace_durably`.
fn write_durably(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:conde";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let data = match args.get(1) {
        Some(Arg::Str(text)) => text.as_bytes(),
        Some(Arg::Bytes(bytes)) => bytes.as_slice(),
        Some(_) => {
            return Err(FsError::invalid_argument(
                ROUTE,
                "data must be textus or list<b8>",
            ));
        }
        None => return Err(FsError::invalid_argument(ROUTE, "missing data")),
    };
    replace_durably(ROUTE, Path::new(path), data)?;
    Ok(Reply::Unit)
}

/// Stage a whole-file replacement in a hidden sibling, sync it, close it, and rename it.
/// On Unix, open the parent before staging and sync it after rename so directory-access errors
/// happen before replacement where possible and the new directory entry is explicitly flushed.
/// Other platforms perform no directory sync. Staging in the same directory avoids a cross-device
/// rename; overwrite behavior remains the host's. The new file does not inherit target metadata.
///
/// Observed failures trigger best-effort temporary removal. Before rename, the old target is
/// untouched; after rename, a directory sync failure still returns an error with the new target
/// in place. Process death can leave a temporary behind. Crash durability across filesystems and
/// platforms is not verified here; the enforced contract is this ordering of host operations.
fn replace_durably(route: &'static str, target: &Path, data: &[u8]) -> Result<(), FsError> {
    let parent = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let name = target
        .file_name()
        .ok_or_else(|| FsError::invalid_argument(route, "path has no file name"))?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let temp = parent.join(format!(
        ".{}.faber-conde-{}-{}",
        name.to_string_lossy(),
        std::process::id(),
        nanos
    ));
    let path_text = target.to_string_lossy().into_owned();
    #[cfg(unix)]
    let directory =
        File::open(parent).map_err(|err| FsError::from_io(route, path_text.clone(), &err))?;

    let mut owns_temp = false;
    let staged = (|| -> Result<(), FsError> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|err| FsError::from_io(route, path_text.clone(), &err))?;
        owns_temp = true;
        file.write_all(data)
            .map_err(|err| FsError::from_io(route, path_text.clone(), &err))?;
        file.sync_all()
            .map_err(|err| FsError::from_io(route, path_text.clone(), &err))?;
        drop(file);
        fs::rename(&temp, target)
            .map_err(|err| FsError::from_io(route, path_text.clone(), &err))?;
        #[cfg(unix)]
        directory
            .sync_all()
            .map_err(|err| FsError::from_io(route, path_text.clone(), &err))?;
        Ok(())
    })();
    if let Err(error) = staged {
        // WHY: staging cleanup is best-effort; the staging error is the
        // actionable outcome and a failed removal is not. Never remove a
        // pre-existing path when exclusive creation failed.
        if owns_temp {
            drop(fs::remove_file(&temp));
        }
        return Err(error);
    }
    Ok(())
}

/// Append UTF-8 bytes, creating a missing file but not inserting a newline or syncing it.
fn append_text(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:appone";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let data = expect_str(ROUTE, args, 1, "data")?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))?;
    file.write_all(data.as_bytes())
        .map(|()| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Append a byte chunk without reading the existing file. An error may leave a partial chunk.
fn append_bytes(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = APPEND_ASYNC_ROUTE;
    let path = expect_str(ROUTE, args, 0, "path")?;
    let data = match args.get(1) {
        // Generic adapters represent an empty nested list as an empty string list.
        Some(Arg::Strs(items)) if items.is_empty() => &[][..],
        _ => expect_bytes(ROUTE, args, 1)?,
    };
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))?;
    append_chunk(&mut file, data)
        .map(|()| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

fn append_chunk(writer: &mut impl Write, data: &[u8]) -> std::io::Result<()> {
    writer.write_all(data)
}

/// Follow links for existence; inaccessible paths and dangling links both report `false`.
fn exists(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:exstat";
    let path = expect_str(ROUTE, args, 0, "path")?;
    Ok(Reply::Bool(Path::new(path).exists()))
}

/// Follow links and report directory metadata; any lookup failure becomes `false`.
fn is_directory(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:directoriumne";
    let path = expect_str(ROUTE, args, 0, "path")?;
    Ok(Reply::Bool(
        fs::metadata(path).is_ok_and(|meta| meta.is_dir()),
    ))
}

/// Follow links and report regular-file metadata; any lookup failure becomes `false`.
fn is_regular(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:regularene";
    let path = expect_str(ROUTE, args, 0, "path")?;
    Ok(Reply::Bool(
        fs::metadata(path).is_ok_and(|meta| meta.is_file()),
    ))
}

/// Probe a regular file by actually opening it; this is not a permission-bit prediction.
/// Metadata and open failures become `false`; the probe does not guarantee a later open succeeds.
fn is_readable(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:legibilene";
    let path = expect_str(ROUTE, args, 0, "path")?;
    if !Path::new(path).metadata().is_ok_and(|meta| meta.is_file()) {
        return Ok(Reply::Bool(false));
    }
    Ok(Reply::Bool(File::open(path).is_ok()))
}

/// Inspect the directory entry without following its final symlink; lookup failures become `false`.
fn is_symlink(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:vinculumne";
    let path = expect_str(ROUTE, args, 0, "path")?;
    Ok(Reply::Bool(
        fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()),
    ))
}

/// Return the link's own status map, with byte length/link count saturated at `i64::MAX`.
/// `modified` is milliseconds since the Unix epoch, or zero for unavailable, pre-epoch, or
/// unrepresentable timestamps. Unix mode keeps the low `0o7777` bits; other ownership defaults
/// come from `unix_status_fields`. A symlink's directory flag describes the link, not its target.
fn file_status(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:status";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let meta = fs::symlink_metadata(path).map_err(|err| FsError::from_io(ROUTE, path, &err))?;
    let modified_ms = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .and_then(|elapsed| i64::try_from(elapsed.as_millis()).ok())
        .unwrap_or(0);
    let (mode, link_count, owner, group) = unix_status_fields(&meta);
    Ok(Reply::Map(vec![
        ("mode".to_owned(), Reply::Int(mode)),
        ("link_count".to_owned(), Reply::Int(link_count)),
        ("owner".to_owned(), Reply::Int(owner)),
        ("group".to_owned(), Reply::Int(group)),
        (
            "byte_length".to_owned(),
            Reply::Int(i64::try_from(meta.len()).unwrap_or(i64::MAX)),
        ),
        ("modified".to_owned(), Reply::Int(modified_ms)),
        ("is_directory".to_owned(), Reply::Bool(meta.is_dir())),
        (
            "is_symlink".to_owned(),
            Reply::Bool(meta.file_type().is_symlink()),
        ),
    ]))
}

#[cfg(unix)]
/// Extract permission/special bits, link count, uid, and gid from Unix metadata.
fn unix_status_fields(meta: &fs::Metadata) -> (i64, i64, i64, i64) {
    (
        i64::from(meta.mode() & 0o7777),
        i64::try_from(meta.nlink()).unwrap_or(i64::MAX),
        i64::from(meta.uid()),
        i64::from(meta.gid()),
    )
}

#[cfg(not(unix))]
/// Supply mode/uid/gid zero and link count one where Unix metadata is unavailable.
fn unix_status_fields(_meta: &fs::Metadata) -> (i64, i64, i64, i64) {
    (0, 1, 0, 0)
}

/// Follow links and report metadata length in bytes, saturating at `i64::MAX`.
fn byte_length(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:mensura";
    let path = expect_str(ROUTE, args, 0, "path")?;
    fs::metadata(path)
        .map(|meta| Reply::Int(i64::try_from(meta.len()).unwrap_or(i64::MAX)))
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Follow links for low `0o7777` Unix mode bits; other platforms return `InvalidArgument`.
fn mode(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:modus";
    let path = expect_str(ROUTE, args, 0, "path")?;
    #[cfg(unix)]
    {
        fs::metadata(path)
            .map(|meta| Reply::Int(i64::from(meta.mode() & 0o7777)))
            .map_err(|err| FsError::from_io(ROUTE, path, &err))
    }
    #[cfg(not(unix))]
    {
        Err(FsError::invalid_argument(
            ROUTE,
            format!("mode is unix-only ({path})"),
        ))
    }
}

/// Return a link's stored target, not a canonical destination; host path text may be lossy.
fn read_link(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:sequere";
    let path = expect_str(ROUTE, args, 0, "path")?;
    fs::read_link(path)
        .map(|target| Reply::Str(target.to_string_lossy().into_owned()))
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Create a Unix symbolic link from destination to the source spelling without resolving it.
/// Non-Unix hosts reject the operation; host creation errors identify the destination path.
fn create_link(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:vincula";
    let source = expect_str(ROUTE, args, 0, "source")?;
    let destination = expect_str(ROUTE, args, 1, "destination")?;
    #[cfg(unix)]
    {
        symlink(source, destination)
            .map(|()| Reply::Unit)
            .map_err(|err| FsError::from_io(ROUTE, destination, &err))
    }
    #[cfg(not(unix))]
    {
        Err(FsError::invalid_argument(
            ROUTE,
            format!("create_link is unix-only ({source} -> {destination})"),
        ))
    }
}

/// Remove a file or a symlink, refusing an actual directory without following the final link.
fn delete_file(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:dele";
    let path = expect_str(ROUTE, args, 0, "path")?;
    if Path::new(path)
        .symlink_metadata()
        .is_ok_and(|meta| meta.is_dir())
    {
        return Err(FsError::is_a_directory(ROUTE, path));
    }
    fs::remove_file(path)
        .map(|()| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Copy file contents with host overwrite/permission behavior; discard the copied-byte count.
/// Host failures identify the source even when the destination caused the failure.
fn copy_file(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:copy";
    let source = expect_str(ROUTE, args, 0, "source")?;
    let destination = expect_str(ROUTE, args, 1, "destination")?;
    fs::copy(source, destination)
        .map(|_| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, source, &err))
}

/// Rename using host replacement rules; cross-filesystem moves are not emulated by copying.
fn rename_path(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:renomina";
    let source = expect_str(ROUTE, args, 0, "source")?;
    let destination = expect_str(ROUTE, args, 1, "destination")?;
    fs::rename(source, destination)
        .map(|()| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, source, &err))
}

/// Open an existing path with the minimal handle access required by `File::set_modified`.
/// On Windows, `SetFileInformationByHandle(FileBasicInfo)` requires `FILE_WRITE_ATTRIBUTES`
/// (which `File::open` omits, and which succeeds even on read-only files unlike `GENERIC_WRITE`).
fn open_for_touch(path: &str) -> std::io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
        OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .open(path)
    }
    #[cfg(not(windows))]
    {
        File::open(path)
    }
}

/// Update modification time without truncating an existing path, or create an empty missing file.
/// The existence probe and later open/create are separate host operations, not an atomic decision.
fn touch(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:tange";
    let path = expect_str(ROUTE, args, 0, "path")?;
    if Path::new(path).exists() {
        open_for_touch(path)
            .and_then(|file| file.set_modified(std::time::SystemTime::now()))
            .map(|()| Reply::Unit)
            .map_err(|err| FsError::from_io(ROUTE, path, &err))
    } else {
        fs::write(path, "")
            .map(|()| Reply::Unit)
            .map_err(|err| FsError::from_io(ROUTE, path, &err))
    }
}

/// Set Unix permissions from a checked `u32` value; do not mask the supplied bits here.
/// Non-Unix hosts reject this operation after argument validation.
fn set_mode(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:modum";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let mode = expect_int(ROUTE, args, 1, "mode")?;
    let mode = u32::try_from(mode)
        .map_err(|_| FsError::invalid_argument(ROUTE, "mode must be non-negative"))?;
    #[cfg(unix)]
    {
        fs::set_permissions(path, fs::Permissions::from_mode(mode))
            .map(|()| Reply::Unit)
            .map_err(|err| FsError::from_io(ROUTE, path, &err))
    }
    #[cfg(not(unix))]
    {
        Err(FsError::invalid_argument(
            ROUTE,
            format!("set_mode is unix-only ({path}, {mode})"),
        ))
    }
}

/// Create a directory and missing ancestors; an already-existing directory is successful.
fn create_dir(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:crea";
    let path = expect_str(ROUTE, args, 0, "path")?;
    fs::create_dir_all(path)
        .map(|()| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Return unsorted immediate entry names, using lossy host-path conversion.
/// Iteration failure aborts the whole reply; distinguish a non-directory from other open failures.
fn list_dir(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:enumera";
    let path = expect_str(ROUTE, args, 0, "path")?;
    let entries = fs::read_dir(path).map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            FsError::from_io(ROUTE, path, &err)
        } else if Path::new(path).metadata().is_ok_and(|meta| !meta.is_dir()) {
            FsError::not_a_directory(ROUTE, path)
        } else {
            FsError::from_io(ROUTE, path, &err)
        }
    })?;
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| FsError::from_io(ROUTE, path, &err))?;
        names.push(entry.file_name().to_string_lossy().into_owned());
    }
    Ok(Reply::Strs(names))
}

/// Recursively remove a directory tree through the host API; partial deletion is not rolled back.
fn remove_tree(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:amputa";
    let path = expect_str(ROUTE, args, 0, "path")?;
    fs::remove_dir_all(path)
        .map(|()| Reply::Unit)
        .map_err(|err| FsError::from_io(ROUTE, path, &err))
}

/// Join components lexically with host `PathBuf` rules; an absolute component can replace a prefix.
fn join(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:iunge";
    let parts = join_parts(ROUTE, args)?;
    let mut path = PathBuf::new();
    for part in parts {
        path.push(part);
    }
    Ok(Reply::Str(path.to_string_lossy().into_owned()))
}

/// Return the lexical parent, or an empty string when none exists; perform no filesystem lookup.
fn parent(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:parens";
    let path = expect_str(ROUTE, args, 0, "path")?;
    Ok(Reply::Str(
        Path::new(path)
            .parent()
            .map(|parent| parent.to_string_lossy().into_owned())
            .unwrap_or_default(),
    ))
}

/// Return the lexical final filename, or an empty string when the path has none.
fn file_name(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:nomen";
    let path = expect_str(ROUTE, args, 0, "path")?;
    Ok(Reply::Str(
        Path::new(path)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
    ))
}

/// Return the lexical extension prefixed with a dot; no extension yields an empty string.
fn extension(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:suffixum";
    let path = expect_str(ROUTE, args, 0, "path")?;
    Ok(Reply::Str(
        Path::new(path)
            .extension()
            .map(|ext| format!(".{}", ext.to_string_lossy()))
            .unwrap_or_default(),
    ))
}

/// Prefer host canonicalization, but suppress all its failures in favor of a lexical fallback.
/// Success therefore establishes neither existence nor symlink resolution.
fn resolve(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:absolve";
    let path = expect_str(ROUTE, args, 0, "path")?;
    Ok(Reply::Str(
        fs::canonicalize(path)
            .unwrap_or_else(|_| fallback_absolute(Path::new(path)))
            .to_string_lossy()
            .into_owned(),
    ))
}

/// `resolve` fallback when canonicalization fails (e.g. the path does not
/// exist yet): keep an absolute path as-is, otherwise join it onto the
/// current working directory as a best effort.
fn fallback_absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
}

/// Read `HOME` (or `USERPROFILE` on Windows when `HOME` is unset or empty) without validating its
/// path; an unset or non-Unicode value falls back to `/`.
fn home(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:domus";
    empty_ok(ROUTE, args)?;
    let home = std::env::var("HOME").ok().filter(|value| !value.is_empty());
    #[cfg(windows)]
    let home = home.or_else(|| {
        std::env::var("USERPROFILE")
            .ok()
            .filter(|value| !value.is_empty())
    });
    Ok(Reply::Str(home.unwrap_or_else(|| "/".to_owned())))
}

/// Return the host temporary directory, canonicalized when possible and without a trailing
/// separator except for a filesystem root. No directory is created or reserved for the caller.
fn temp_dir(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:temporarium";
    empty_ok(ROUTE, args)?;
    let raw = std::env::temp_dir();
    // WHY: the platform temp dir may be a symlinked path with a trailing
    // separator (macOS `/var/folders/xx/T/`); `processus:sedes` reports the
    // canonical working directory, so the two must agree after a chdir.
    let path = std::fs::canonicalize(&raw).unwrap_or(raw);
    let text = path.to_string_lossy().into_owned();
    // A filesystem root has no parent and must keep its separator; trimming
    // would leave an empty string.
    if path.parent().is_none() {
        return Ok(Reply::Str(text));
    }
    let trimmed = text.trim_end_matches(std::path::is_separator);
    Ok(Reply::Str(trimmed.to_owned()))
}

static TEMP_DIR_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Create a unique temporary directory under `parent` (or the host temporary directory when
/// `parent` is empty) with a caller-supplied single-segment `prefix`, returning its path.
fn create_temp_dir(args: &[Arg]) -> Result<Reply, FsError> {
    const ROUTE: &str = "solum:crea_temporarium";
    const MAX_ATTEMPTS: u32 = 64;
    let parent = expect_str(ROUTE, args, 0, "parent")?;
    let prefix = expect_str(ROUTE, args, 1, "prefix")?;
    if prefix.contains('/')
        || prefix.contains('\\')
        || prefix.contains('\0')
        || prefix.contains("..")
    {
        return Err(FsError::invalid_argument(
            ROUTE,
            "prefix must be a single path segment without separators or '..'",
        ));
    }
    let base = if parent.is_empty() {
        std::env::temp_dir()
    } else {
        PathBuf::from(parent)
    };
    let pid = std::process::id();
    for _ in 0..MAX_ATTEMPTS {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let seq = TEMP_DIR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = if prefix.is_empty() {
            format!("{pid}-{nanos}-{seq}")
        } else {
            format!("{prefix}-{pid}-{nanos}-{seq}")
        };
        let candidate = base.join(name);
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(Reply::Str(candidate.to_string_lossy().into_owned())),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(err) => {
                let candidate_str = candidate.to_string_lossy().into_owned();
                return Err(FsError::from_io(ROUTE, candidate_str, &err));
            }
        }
    }
    Err(FsError::from_io(
        ROUTE,
        base.to_string_lossy().into_owned(),
        &std::io::Error::new(
            ErrorKind::AlreadyExists,
            "exhausted unique temporary directory attempts",
        ),
    ))
}

/// Give directories a consistent error kind; leave other metadata failures for the actual read.
/// This check follows links and does not prevent a concurrent path replacement.
fn refuse_directory(route: &'static str, path: &str) -> Result<(), FsError> {
    if Path::new(path).metadata().is_ok_and(|meta| meta.is_dir()) {
        Err(FsError::is_a_directory(route, path))
    } else {
        Ok(())
    }
}
