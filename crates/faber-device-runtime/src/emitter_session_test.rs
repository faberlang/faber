//! Unit tests for session-scoped emitter capability caching.

use std::path::Path;

use super::{EmitterBackend, EmitterSession, ensure_capabilities};
use crate::receipt::KirEmitterMetrics;

#[cfg(unix)]
fn write_exec(path: &Path, content: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, content).expect("write executable");
    let mut perms = std::fs::metadata(path).expect("metadata").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms).expect("chmod");
}

#[cfg(not(unix))]
fn write_exec(path: &Path, content: &str) {
    std::fs::write(path, content).expect("write executable");
}

#[test]
fn session_scopes_bindings_by_backend_replay_profile_and_lifetime() {
    let dir = tempfile::tempdir().expect("tempdir");
    let exe = dir.path().join("faber-emit-test");
    write_exec(&exe, "#!/bin/sh\nexit 0\n");

    let mut session = EmitterSession::default();
    let mut metrics = KirEmitterMetrics::default();
    let mut calls = 0u64;

    // First call validates and caches CUDA non-replay binding.
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &exe,
        false,
        "nvptx-sm80",
        &mut metrics,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("first cuda validate");
    assert_eq!(calls, 1);
    assert_eq!(metrics.capability_processes, 1);

    // Identical scope hits cache without calling validate.
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &exe,
        false,
        "nvptx-sm80",
        &mut metrics,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("cached cuda validate");
    assert_eq!(calls, 1);
    assert_eq!(metrics.capability_processes, 1);

    // Metal slot is independent of CUDA slot.
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Metal,
        &exe,
        false,
        "metal",
        &mut metrics,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("metal validate");
    assert_eq!(calls, 2);
    assert_eq!(metrics.capability_processes, 2);

    // CUDA binding is still cached after Metal validation.
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &exe,
        false,
        "nvptx-sm80",
        &mut metrics,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("cuda still cached");
    assert_eq!(calls, 2);
    assert_eq!(metrics.capability_processes, 2);

    // Replay selection is isolated from non-replay bindings.
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &exe,
        true,
        "nvptx-sm80",
        &mut metrics,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("replay cuda validate");
    assert_eq!(calls, 3);
    assert_eq!(metrics.capability_processes, 3);

    // Switching target profile re-validates.
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Metal,
        &exe,
        false,
        "metal4",
        &mut metrics,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("metal4 validate");
    assert_eq!(calls, 4);
    assert_eq!(metrics.capability_processes, 4);

    // Failed validation clears the slot so the prior profile is not reused.
    let err = ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Metal,
        &exe,
        false,
        "vulkan",
        &mut metrics,
        || {
            calls += 1;
            Err("incompatible profile".to_owned())
        },
    );
    assert_eq!(
        err.as_ref().map_err(String::as_str),
        Err("incompatible profile")
    );
    assert_eq!(calls, 5);
    assert_eq!(metrics.capability_processes, 5);

    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Metal,
        &exe,
        false,
        "metal4",
        &mut metrics,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("metal4 re-validates after failure");
    assert_eq!(calls, 6);
    assert_eq!(metrics.capability_processes, 6);

    // A fresh session starts empty (no global leak).
    let mut fresh = EmitterSession::default();
    let mut fresh_metrics = KirEmitterMetrics::default();
    ensure_capabilities(
        Some(&mut fresh),
        EmitterBackend::Metal,
        &exe,
        false,
        "metal4",
        &mut fresh_metrics,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("fresh session validates");
    assert_eq!(calls, 7);
    assert_eq!(fresh_metrics.capability_processes, 1);

    // Standalone call (no session) always validates.
    let mut standalone = KirEmitterMetrics::default();
    ensure_capabilities(
        None,
        EmitterBackend::Metal,
        &exe,
        false,
        "metal4",
        &mut standalone,
        || {
            calls += 1;
            Ok::<_, String>(())
        },
    )
    .expect("standalone validates");
    assert_eq!(calls, 8);
    assert_eq!(standalone.capability_processes, 1);
}

#[cfg(unix)]
#[test]
fn session_invalidates_on_rename_overwrite_symlink_chmod_and_delete() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let target_a = dir.path().join("target_a");
    let target_b = dir.path().join("target_b");
    let link = dir.path().join("faber-emit-link");
    write_exec(&target_a, "#!/bin/sh\n# a\nexit 0\n");
    write_exec(&target_b, "#!/bin/sh\n# b\nexit 0\n");
    std::os::unix::fs::symlink(&target_a, &link).expect("symlink");

    let mut session = EmitterSession::default();
    let mut metrics = KirEmitterMetrics::default();
    let mut validate_count = || -> Result<(), String> { Ok(()) };

    // Initial validation via symlink.
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &link,
        false,
        "nvptx-sm80",
        &mut metrics,
        &mut validate_count,
    )
    .expect("initial");
    assert_eq!(metrics.capability_processes, 1);

    // Unchanged symlink hits cache.
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &link,
        false,
        "nvptx-sm80",
        &mut metrics,
        &mut validate_count,
    )
    .expect("hit");
    assert_eq!(metrics.capability_processes, 1);

    // Retarget symlink -> cache miss.
    std::fs::remove_file(&link).expect("unlink symlink");
    std::os::unix::fs::symlink(&target_b, &link).expect("relink");
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &link,
        false,
        "nvptx-sm80",
        &mut metrics,
        &mut validate_count,
    )
    .expect("after symlink retarget");
    assert_eq!(metrics.capability_processes, 2);

    // Atomic rename replacement -> cache miss.
    let replacement = dir.path().join("replacement");
    write_exec(&replacement, "#!/bin/sh\n# c\nexit 0\n");
    std::fs::rename(&replacement, &target_b).expect("atomic rename");
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &link,
        false,
        "nvptx-sm80",
        &mut metrics,
        &mut validate_count,
    )
    .expect("after atomic rename");
    assert_eq!(metrics.capability_processes, 3);

    // In-place overwrite -> cache miss.
    write_exec(
        &target_b,
        "#!/bin/sh\n# overwritten content longer\nexit 0\n",
    );
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &link,
        false,
        "nvptx-sm80",
        &mut metrics,
        &mut validate_count,
    )
    .expect("after overwrite");
    assert_eq!(metrics.capability_processes, 4);

    // Permission mode change -> cache miss.
    let mut perms = std::fs::metadata(&target_b)
        .expect("metadata")
        .permissions();
    perms.set_mode(0o750);
    std::fs::set_permissions(&target_b, perms).expect("chmod 750");
    ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &link,
        false,
        "nvptx-sm80",
        &mut metrics,
        &mut validate_count,
    )
    .expect("after chmod");
    assert_eq!(metrics.capability_processes, 5);

    // Deletion -> fails closed without caching.
    std::fs::remove_file(&target_b).expect("delete target_b");
    let err = ensure_capabilities(
        Some(&mut session),
        EmitterBackend::Cuda,
        &link,
        false,
        "nvptx-sm80",
        &mut metrics,
        || Err("missing executable".to_owned()),
    );
    assert_eq!(
        err.as_ref().map_err(String::as_str),
        Err("missing executable")
    );
    assert_eq!(metrics.capability_processes, 6);
}
