//! Lifetime-bound executable adapter for shell scripts expecting FABER_BIN.
use std::path::{Path, PathBuf};

pub(super) struct Adapter {
    path: PathBuf,
    _directory: Option<tempfile::TempDir>,
}

impl Adapter {
    pub(super) fn new(invocation: &crate::CliReentry) -> Result<Self, String> {
        if invocation.prefix.is_empty() {
            return Ok(Self {
                path: invocation.executable.clone(),
                _directory: None,
            });
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            use std::os::unix::fs::PermissionsExt;
            let directory = tempfile::Builder::new()
                .prefix("faber-perf-reentry-")
                .tempdir()
                .map_err(|e| e.to_string())?;
            let path = directory.path().join("faber");
            let mut script = b"#!/bin/sh\nexec".to_vec();
            for arg in std::iter::once(invocation.executable.as_os_str())
                .chain(invocation.prefix.iter().map(std::ffi::OsString::as_os_str))
            {
                let bytes = arg.as_bytes();
                if bytes.contains(&0) {
                    return Err("compiler reentry argument contains NUL".into());
                }
                script.extend_from_slice(b" '");
                for &byte in bytes {
                    if byte == b'\'' {
                        script.extend_from_slice(b"'\\''");
                    } else {
                        script.push(byte);
                    }
                }
                script.push(b'\'');
            }
            script.extend_from_slice(b" \"$@\"\n");
            std::fs::write(&path, script).map_err(|e| e.to_string())?;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))
                .map_err(|e| e.to_string())?;
            Ok(Self {
                path,
                _directory: Some(directory),
            })
        }
        #[cfg(not(unix))]
        {
            Err("prefixed compiler reentry in perf shell commands requires Unix".into())
        }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(all(test, unix))]
#[path = "perf_reentry_test.rs"]
mod tests;
