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
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStringExt;
    use std::process::Command;

    #[test]
    fn adapter_preserves_os_arguments_and_status() {
        let dir = tempfile::tempdir().unwrap();
        let executable = dir.path().join("shell path with 'quote'");
        std::fs::copy("/bin/sh", &executable).unwrap();
        let config = crate::CliReentry {
            executable,
            prefix: vec![
                "-c".into(),
                "printf '%s\\n' \"$@\"; exit 19".into(),
                "host".into(),
                "a 'quoted' value".into(),
                std::ffi::OsString::from_vec(b"nonutf-\xff".to_vec()),
            ],
        };
        let adapter = Adapter::new(&config).unwrap();
        let output = Command::new(adapter.path())
            .arg("path with spaces")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(19));
        assert_eq!(
            output.stdout,
            b"a 'quoted' value\nnonutf-\xff\npath with spaces\n"
        );
        let path = adapter.path().to_owned();
        drop(adapter);
        assert!(!path.exists());
    }

    #[test]
    fn empty_prefix_keeps_executable_path() {
        let config = crate::CliReentry {
            executable: "/tmp/a path".into(),
            prefix: vec![],
        };
        let adapter = Adapter::new(&config).unwrap();
        assert_eq!(adapter.path(), config.executable.as_path());
    }
}
