//! Staging, store-backed activation, toolchain synchronization, and removal for scoped packages.
//!
//! Supports both versioned toolchain directories (`<home>/toolchains/<id>/{emitters,devices,libraries}`
//! linking into the shared `<home>/store/packages/` cache) and legacy flat `<home>/{emitters,devices,libraries}`
//! installations.

use std::fs;
use std::path::{Path, PathBuf};

use handroll::sha256_hex;
use semver::Version;

use super::{
    EXE_SUFFIX, FaberCompatibility, InstallOptions, InstallSummary, InstalledVersionRecord,
    PackageRole, PackageSyncReport, PackageSyncStatus, RegistryTransport, ReleaseIdentity,
    ReleaseReceipt, ResolveOutcome, ResolvedRelease, SCHEMA_VERSION, ScopedInstallOutcome,
    ScopedSpec, check_release_compatibility, device_active_name, device_versioned_name,
    emitter_active_name, emitter_versioned_name, extract_archive_binary, extract_library_archive,
    has_dev_link, has_device_dev_link, host_triple, list_installed, parse_checksum,
    parse_hex_digest, parse_identity_receipt, point_relative_symlink, read_active_target,
    read_receipt, receipt_path, remove_active_slot, resolve_scoped, sha256_file_hex,
    strip_exe_suffix, valid_identifier, validate_device_target, validate_emitter_target,
    validate_library_provider, write_receipt,
};
use crate::package::toolchain;

/// Target directory family for package activation.
#[derive(Clone, Copy)]
pub(super) enum ActivationTarget<'a> {
    /// Legacy flat `<home>/{emitters,devices,libraries}` layout.
    Legacy,
    /// Versioned toolchain `<tc_dir>/{emitters,devices,libraries}` linking into `<home>/store/packages/`.
    Toolchain(&'a Path),
}

/// Destination slot for an emitter, device plugin, or scoped library.
#[derive(Clone, Copy)]
enum ActivationSlot<'a> {
    Emitter { target: &'a str },
    Device { target: &'a str },
    Library { owner: &'a str, package: &'a str },
}

/// Active link path for `receipt` under `target`.
pub(super) fn active_path_for(
    home: &Path,
    target: ActivationTarget<'_>,
    receipt: &ReleaseReceipt,
) -> Option<PathBuf> {
    let base = match target {
        ActivationTarget::Legacy => home,
        ActivationTarget::Toolchain(tc_dir) => tc_dir,
    };
    receipt.active_path(base)
}

/// Immutable versioned artifact path for `receipt` at `version` under `target`.
fn artifact_path_for(
    home: &Path,
    target: ActivationTarget<'_>,
    receipt: &ReleaseReceipt,
    version: &str,
) -> Option<PathBuf> {
    match target {
        ActivationTarget::Legacy => receipt.versioned_path(home, version),
        ActivationTarget::Toolchain(_) => match receipt.role {
            PackageRole::Emitter => receipt
                .target
                .as_deref()
                .map(|t| toolchain::store_emitter_binary(home, t, version)),
            PackageRole::Device => receipt
                .target
                .as_deref()
                .map(|t| toolchain::store_device_binary(home, t, version)),
            PackageRole::Library => Some(toolchain::store_library_dir(
                home,
                &receipt.owner,
                &receipt.name,
                version,
            )),
        },
    }
}

/// Expected relative link target string for `receipt` at `version` under `target`.
fn link_target_for(
    target: ActivationTarget<'_>,
    receipt: &ReleaseReceipt,
    version: &str,
) -> Option<String> {
    match target {
        ActivationTarget::Legacy => receipt.relative_target_name(version),
        ActivationTarget::Toolchain(_) => match receipt.role {
            PackageRole::Emitter => receipt
                .target
                .as_deref()
                .map(|t| toolchain::emitter_store_relative_target(t, version)),
            PackageRole::Device => receipt
                .target
                .as_deref()
                .map(|t| toolchain::device_store_relative_target(t, version)),
            PackageRole::Library => Some(toolchain::library_store_relative_target(
                &receipt.owner,
                &receipt.name,
                version,
            )),
        },
    }
}

/// Copy a verified legacy flat artifact into `<home>/store/packages/` when migrating offline into a
/// versioned toolchain. Returns `true` if the store artifact now exists and is valid.
fn migrate_legacy_artifact_to_store(
    home: &Path,
    receipt: &ReleaseReceipt,
    record: &InstalledVersionRecord,
    store_path: &Path,
) -> bool {
    let Some(legacy_path) = receipt.versioned_path(home, &record.version) else {
        return false;
    };
    match receipt.role {
        PackageRole::Emitter | PackageRole::Device => {
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return false;
            };
            if !legacy_path.is_file()
                || sha256_file_hex(&legacy_path).ok().as_deref() != Some(expected_sha)
            {
                return false;
            }
            let Some(parent) = store_path.parent() else {
                return false;
            };
            if fs::create_dir_all(parent).is_err() {
                return false;
            }
            if fs::hard_link(&legacy_path, store_path).is_err()
                && fs::copy(&legacy_path, store_path).is_err()
            {
                return false;
            }
            drop(super::set_executable(store_path));
            store_path.is_file()
        }
        PackageRole::Library => {
            if !legacy_path.is_dir() || !legacy_path.join("faber.toml").is_file() {
                return false;
            }
            copy_dir_all(&legacy_path, store_path).is_ok()
                && store_path.join("faber.toml").is_file()
        }
    }
}

/// Copy a directory tree recursively without following symlinks.
fn copy_dir_all(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|err| format!("cannot create {}: {err}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|err| format!("cannot read {}: {err}", src.display()))? {
        let entry = entry.map_err(|err| format!("cannot read {}: {err}", src.display()))?;
        let file_type = entry
            .file_type()
            .map_err(|err| format!("cannot inspect {}: {err}", entry.path().display()))?;
        let dest = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_all(&entry.path(), &dest)?;
        } else if file_type.is_file() {
            fs::copy(entry.path(), &dest)
                .map_err(|err| format!("cannot copy {}: {err}", dest.display()))?;
        }
    }
    Ok(())
}

/// Check destination collision rules before activating an emitter, device, or library symlink.
fn check_activation_destination(
    home: &Path,
    activation: ActivationTarget<'_>,
    slot: ActivationSlot<'_>,
    package: &str,
    force: bool,
) -> Result<(), String> {
    let active_root = match activation {
        ActivationTarget::Legacy => home,
        ActivationTarget::Toolchain(tc_dir) => tc_dir,
    };
    let (role, active_dir, link_name, display_slot) = match slot {
        ActivationSlot::Emitter { target } => {
            if has_dev_link(home, target) {
                return Err(format!(
                    "cannot activate emitter `{target}`: a development link is active at {}; remove it first with `faber library remove faber-emit-{target}`",
                    home.join("development-links")
                        .join(format!("faber-emit-{target}"))
                        .display()
                ));
            }
            (
                PackageRole::Emitter,
                active_root.join("emitters"),
                emitter_active_name(target),
                target.to_owned(),
            )
        }
        ActivationSlot::Device { target } => {
            if has_device_dev_link(home, target) {
                return Err(format!(
                    "cannot activate device `{target}`: a development link is active at {}; remove it first with `faber library remove faber-device-{target}`",
                    home.join("development-links")
                        .join(format!("faber-device-{target}"))
                        .display()
                ));
            }
            (
                PackageRole::Device,
                active_root.join("devices"),
                device_active_name(target),
                target.to_owned(),
            )
        }
        ActivationSlot::Library {
            owner,
            package: pkg,
        } => (
            PackageRole::Library,
            active_root.join("libraries").join(format!("@{owner}")),
            pkg.to_owned(),
            format!("@{owner}/{pkg}"),
        ),
    };

    for existing in list_installed(home)? {
        if existing.package == package {
            continue;
        }
        let same_slot = match (slot, existing.role) {
            (ActivationSlot::Emitter { target }, PackageRole::Emitter)
            | (ActivationSlot::Device { target }, PackageRole::Device) => {
                existing.target.as_deref() == Some(target)
            }
            (
                ActivationSlot::Library {
                    owner,
                    package: pkg,
                },
                PackageRole::Library,
            ) => existing.owner == owner && existing.name == pkg,
            _ => false,
        };
        if same_slot && !force {
            return Err(format!(
                "{} `{display_slot}` is already managed by `{}`; pass `--force` to replace it or remove it first",
                role.as_str(),
                existing.package
            ));
        }
    }

    let active = active_dir.join(&link_name);
    match fs::symlink_metadata(&active) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("cannot inspect {}: {err}", active.display())),
        Ok(meta) => {
            #[cfg(unix)]
            let target = {
                if !meta.file_type().is_symlink() {
                    return Err(format!(
                        "destination already exists and is not a managed symlink: {}",
                        active.display()
                    ));
                }
                fs::read_link(&active)
                    .map_err(|err| format!("cannot read symlink {}: {err}", active.display()))?
            };
            #[cfg(not(unix))]
            let target = {
                let _meta = meta;
                let Some(recorded) = read_active_target(&active) else {
                    return Err(format!(
                        "destination already exists and is not a managed package installation: {}",
                        active.display()
                    ));
                };
                recorded
            };
            let dev_links = home.join("development-links");
            if target.starts_with(&dev_links) {
                return Err(format!(
                    "cannot overwrite active development link at {}",
                    active.display()
                ));
            }
            let local_packages = home.join("library-packages");
            if target.starts_with(&local_packages) {
                return Err(format!(
                    "destination {} is managed by a local/source package installation; remove it first with `faber library remove {display_slot}`",
                    active.display()
                ));
            }
            let expected_prefix = format!("{}-", strip_exe_suffix(&link_name));
            let is_managed_release_link = match activation {
                ActivationTarget::Legacy => {
                    target.components().count() == 1
                        && target
                            .to_str()
                            .map(strip_exe_suffix)
                            .and_then(|s| s.strip_prefix(&expected_prefix))
                            .is_some_and(|ver| Version::parse(ver).is_ok())
                }
                ActivationTarget::Toolchain(_) => {
                    toolchain::is_managed_store_target(&target, &expected_prefix)
                }
            };
            if !is_managed_release_link {
                return Err(format!(
                    "destination {} points to unmanaged target `{}`",
                    active.display(),
                    target.display()
                ));
            }
            Ok(())
        }
    }
}

/// Validate an unpacked library snapshot's manifest and package layout, returning its provider name.
fn validate_library_snapshot(
    snapshot_dir: &Path,
    expected_provider: Option<&str>,
) -> Result<String, String> {
    let manifest_path = snapshot_dir.join("faber.toml");
    let meta = fs::symlink_metadata(&manifest_path)
        .map_err(|err| format!("cannot inspect library manifest: {err}"))?;
    if !meta.file_type().is_file() || meta.len() > 1024 * 1024 {
        return Err("library manifest must be a regular file of at most 1 MiB".to_owned());
    }
    let manifest = crate::package::read_manifest(&manifest_path)
        .map_err(|err| format!("invalid library manifest: {err:?}"))?;
    crate::package::validate_manifest(&manifest, &manifest_path)
        .map_err(|err| format!("invalid library manifest: {err:?}"))?;
    let library = manifest
        .library
        .as_ref()
        .ok_or("library release manifest declares no `[library]` section")?;
    validate_library_provider(&library.provider)?;
    if let Some(expected) = expected_provider
        && library.provider != expected
    {
        return Err(format!(
            "library manifest provider `{}` does not match catalog provider `{expected}`",
            library.provider
        ));
    }
    radix::program::discovery::discover_package(snapshot_dir)
        .map_err(|err| format!("invalid library package layout: {err:?}"))?;
    if !snapshot_dir.join(&manifest.paths.source).is_dir() {
        return Err("library source directory does not exist".to_owned());
    }
    Ok(library.provider.clone())
}

/// Stage, verify, and atomically activate an emitter binary.
fn stage_and_activate_emitter(
    home: &Path,
    activation: ActivationTarget<'_>,
    resolved: &ResolvedRelease,
    archive_bytes: &[u8],
    expected_binary_sha: &str,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<(Option<String>, Option<String>, PathBuf, PathBuf), String> {
    let target = resolved
        .target
        .as_deref()
        .ok_or("emitter release is missing `target`")?;
    let (dest_dir, versioned_path) = match activation {
        ActivationTarget::Legacy => {
            let emitters_dir = home.join("emitters");
            let versioned_name = emitter_versioned_name(target, &resolved.release.version);
            let path = emitters_dir.join(&versioned_name);
            (emitters_dir, path)
        }
        ActivationTarget::Toolchain(_) => {
            let store_dir = toolchain::store_emitter_dir(home, target, &resolved.release.version);
            let path = toolchain::store_emitter_binary(home, target, &resolved.release.version);
            (store_dir, path)
        }
    };
    fs::create_dir_all(&dest_dir)
        .map_err(|err| format!("cannot create {}: {err}", dest_dir.display()))?;
    let staged_dir = tempfile::Builder::new()
        .prefix(".stage-")
        .tempdir_in(&dest_dir)
        .map_err(|err| format!("cannot create staging directory: {err}"))?;
    let staged_bin = staged_dir
        .path()
        .join(format!("{}{EXE_SUFFIX}", resolved.component));
    let actual_binary_sha =
        extract_archive_binary(archive_bytes, &resolved.component, &staged_bin)?;
    if actual_binary_sha != expected_binary_sha {
        return Err(format!(
            "extracted binary SHA-256 mismatch for `{}`: identity says {expected_binary_sha}, got {actual_binary_sha}",
            resolved.spec.canonical_name()
        ));
    }
    verify_emitter(&staged_bin, target)
        .map_err(|err| format!("emitter capabilities verification failed: {err}"))?;
    if versioned_path.exists() {
        fs::remove_file(&versioned_path)
            .map_err(|err| format!("cannot replace {}: {err}", versioned_path.display()))?;
    }
    fs::rename(&staged_bin, &versioned_path)
        .map_err(|err| format!("cannot install {}: {err}", versioned_path.display()))?;
    let active_path = match activation {
        ActivationTarget::Legacy => {
            let link_name = emitter_active_name(target);
            let versioned_name = emitter_versioned_name(target, &resolved.release.version);
            point_relative_symlink(&dest_dir, &link_name, &versioned_name)?;
            dest_dir.join(&link_name)
        }
        ActivationTarget::Toolchain(tc_dir) => {
            toolchain::link_emitter_in_toolchain(home, tc_dir, target, &resolved.release.version)?
        }
    };
    Ok((None, Some(target.to_owned()), active_path, versioned_path))
}

/// Stage, verify, and atomically activate a device runtime binary.
fn stage_and_activate_device(
    home: &Path,
    activation: ActivationTarget<'_>,
    resolved: &ResolvedRelease,
    archive_bytes: &[u8],
    expected_binary_sha: &str,
) -> Result<(Option<String>, Option<String>, PathBuf, PathBuf), String> {
    let target = resolved
        .target
        .as_deref()
        .ok_or("device release is missing `target`")?;
    let (dest_dir, versioned_path) = match activation {
        ActivationTarget::Legacy => {
            let devices_dir = home.join("devices");
            let versioned_name = device_versioned_name(target, &resolved.release.version);
            let path = devices_dir.join(&versioned_name);
            (devices_dir, path)
        }
        ActivationTarget::Toolchain(_) => {
            let store_dir = toolchain::store_device_dir(home, target, &resolved.release.version);
            let path = toolchain::store_device_binary(home, target, &resolved.release.version);
            (store_dir, path)
        }
    };
    fs::create_dir_all(&dest_dir)
        .map_err(|err| format!("cannot create {}: {err}", dest_dir.display()))?;
    let staged_dir = tempfile::Builder::new()
        .prefix(".stage-")
        .tempdir_in(&dest_dir)
        .map_err(|err| format!("cannot create staging directory: {err}"))?;
    let staged_bin = staged_dir
        .path()
        .join(format!("{}{EXE_SUFFIX}", resolved.component));
    let actual_binary_sha =
        extract_archive_binary(archive_bytes, &resolved.component, &staged_bin)?;
    if actual_binary_sha != expected_binary_sha {
        return Err(format!(
            "extracted binary SHA-256 mismatch for `{}`: identity says {expected_binary_sha}, got {actual_binary_sha}",
            resolved.spec.canonical_name()
        ));
    }
    if versioned_path.exists() {
        fs::remove_file(&versioned_path)
            .map_err(|err| format!("cannot replace {}: {err}", versioned_path.display()))?;
    }
    fs::rename(&staged_bin, &versioned_path)
        .map_err(|err| format!("cannot install {}: {err}", versioned_path.display()))?;
    let active_path = match activation {
        ActivationTarget::Legacy => {
            let link_name = device_active_name(target);
            let versioned_name = device_versioned_name(target, &resolved.release.version);
            point_relative_symlink(&dest_dir, &link_name, &versioned_name)?;
            dest_dir.join(&link_name)
        }
        ActivationTarget::Toolchain(tc_dir) => {
            toolchain::link_device_in_toolchain(home, tc_dir, target, &resolved.release.version)?
        }
    };
    Ok((None, Some(target.to_owned()), active_path, versioned_path))
}

/// Stage, validate, and atomically activate a scoped library archive.
fn stage_and_activate_library(
    home: &Path,
    activation: ActivationTarget<'_>,
    resolved: &ResolvedRelease,
    archive_bytes: &[u8],
    force: bool,
) -> Result<(Option<String>, Option<String>, PathBuf, PathBuf), String> {
    let owner_dir = match activation {
        ActivationTarget::Legacy => home
            .join("libraries")
            .join(format!("@{}", resolved.spec.owner)),
        ActivationTarget::Toolchain(_) => {
            toolchain::store_packages_dir(home).join(format!("@{}", resolved.spec.owner))
        }
    };
    fs::create_dir_all(&owner_dir)
        .map_err(|err| format!("cannot create {}: {err}", owner_dir.display()))?;
    let staged_dir = tempfile::Builder::new()
        .prefix(".stage-")
        .tempdir_in(&owner_dir)
        .map_err(|err| format!("cannot create staging directory: {err}"))?;
    let extracted_dir = extract_library_archive(archive_bytes, staged_dir.path())?;
    let provider = validate_library_snapshot(&extracted_dir, resolved.provider.as_deref())?;
    check_activation_destination(
        home,
        activation,
        ActivationSlot::Library {
            owner: &resolved.spec.owner,
            package: &resolved.spec.package,
        },
        &resolved.spec.canonical_name(),
        force,
    )?;
    let versioned_name = format!("{}-{}", resolved.spec.package, resolved.release.version);
    let versioned_path = owner_dir.join(&versioned_name);
    if versioned_path.exists() {
        fs::remove_dir_all(&versioned_path)
            .map_err(|err| format!("cannot replace {}: {err}", versioned_path.display()))?;
    }
    fs::rename(&extracted_dir, &versioned_path)
        .map_err(|err| format!("cannot install {}: {err}", versioned_path.display()))?;
    let active_path = match activation {
        ActivationTarget::Legacy => {
            point_relative_symlink(&owner_dir, &resolved.spec.package, &versioned_name)?;
            owner_dir.join(&resolved.spec.package)
        }
        ActivationTarget::Toolchain(tc_dir) => toolchain::link_library_in_toolchain(
            home,
            tc_dir,
            &resolved.spec.owner,
            &resolved.spec.package,
            &resolved.release.version,
        )?,
    };
    Ok((Some(provider), None, active_path, versioned_path))
}

/// Validate a downloaded `.identity.json` against the resolved release and active `faber`.
fn verify_identity(
    identity: &ReleaseIdentity,
    resolved: &ResolvedRelease,
    compat: &FaberCompatibility,
) -> Result<(String, Option<String>), String> {
    if identity.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported identity schemaVersion {} (expected {SCHEMA_VERSION})",
            identity.schema_version
        ));
    }
    if identity.package != resolved.spec.canonical_name() {
        return Err(format!(
            "identity package `{}` does not match `{}`",
            identity.package,
            resolved.spec.canonical_name()
        ));
    }
    if identity.component != resolved.component || !valid_identifier(&identity.component) {
        return Err(format!(
            "identity component `{}` does not match `{}`",
            identity.component, resolved.component
        ));
    }
    if identity.version != resolved.release.version {
        return Err(format!(
            "identity version `{}` does not match release `{}`",
            identity.version, resolved.release.version
        ));
    }
    if identity.role != resolved.role {
        return Err(format!(
            "identity role `{}` does not match expected `{}`",
            identity.role.as_str(),
            resolved.role.as_str()
        ));
    }
    if identity.target != resolved.target {
        return Err(format!(
            "identity target `{:?}` does not match expected `{:?}`",
            identity.target, resolved.target
        ));
    }
    if identity.archive != resolved.asset.archive {
        return Err(format!(
            "identity archive `{}` does not match expected `{}`",
            identity.archive, resolved.asset.archive
        ));
    }
    if identity.target_triple != resolved.selected_triple {
        return Err(format!(
            "identity receipt `{}` has target_triple `{}`, expected `{}`",
            resolved.asset.identity, identity.target_triple, resolved.selected_triple
        ));
    }
    let version = Version::parse(&identity.version)
        .map_err(|err| format!("invalid identity version `{}`: {err}", identity.version))?;
    if let Err(reasons) = check_release_compatibility(
        identity.role,
        &version,
        &identity.faber,
        identity.protocol_version,
        &identity.schema_versions,
        compat,
    ) {
        return Err(format!(
            "identity receipt for {}@{} is incompatible with {}: {}",
            identity.package,
            identity.version,
            compat.summary(),
            reasons.join("; ")
        ));
    }
    let archive_sha256 = parse_hex_digest(&identity.archive_sha256, "identity archiveSha256")?;
    let binary_sha256 = match identity.role {
        PackageRole::Emitter | PackageRole::Device => {
            let kind = identity.role.as_str();
            let raw = identity
                .binary_sha256
                .as_deref()
                .ok_or_else(|| format!("{kind} identity receipt is missing `binarySha256`"))?;
            Some(parse_hex_digest(raw, "identity binarySha256")?)
        }
        PackageRole::Library => match identity.binary_sha256.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                Some(parse_hex_digest(raw, "identity binarySha256")?)
            }
            _ => None,
        },
    };
    Ok((archive_sha256, binary_sha256))
}

/// Download, verify, stage, and activate a resolved release (emitter, device, or library).
fn install_resolved_locked(
    home: &Path,
    activation: ActivationTarget<'_>,
    resolved: &ResolvedRelease,
    compat: &FaberCompatibility,
    force: bool,
    transport: &mut dyn RegistryTransport,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<InstallSummary, String> {
    let existing = read_receipt(home, &resolved.spec.owner, &resolved.spec.package)?;
    let previous_version = existing.as_ref().map(|r| r.active_version.clone());

    if resolved.role == PackageRole::Emitter {
        let target = resolved
            .target
            .as_deref()
            .ok_or("emitter release is missing `target`")?;
        validate_emitter_target(target)?;
        check_activation_destination(
            home,
            activation,
            ActivationSlot::Emitter { target },
            &resolved.spec.canonical_name(),
            force,
        )?;
    } else if resolved.role == PackageRole::Device {
        let target = resolved
            .target
            .as_deref()
            .ok_or("device release is missing `target`")?;
        validate_device_target(target)?;
        check_activation_destination(
            home,
            activation,
            ActivationSlot::Device { target },
            &resolved.spec.canonical_name(),
            force,
        )?;
    }

    if let Some(summary) = try_reuse_local_version(
        home,
        activation,
        existing.as_ref(),
        resolved,
        force,
        verify_emitter,
    )? {
        return Ok(summary);
    }

    let identity = match &resolved.prefetched_identity {
        Some(identity) => identity.clone(),
        None => {
            let identity_url = format!(
                "{}/{}/{}",
                resolved.download_base, resolved.release.tag, resolved.asset.identity
            );
            let raw = transport
                .fetch_bytes(&identity_url)
                .map_err(|err| format!("cannot fetch identity receipt `{identity_url}`: {err}"))?;
            parse_identity_receipt(
                &raw,
                &resolved.asset.identity,
                &identity_url,
                &resolved.selected_triple,
            )?
        }
    };
    let (identity_archive_sha, identity_binary_sha) = verify_identity(&identity, resolved, compat)?;

    let archive_url = format!(
        "{}/{}/{}",
        resolved.download_base, resolved.release.tag, resolved.asset.archive
    );
    let checksum_url = format!(
        "{}/{}/{}",
        resolved.download_base, resolved.release.tag, resolved.asset.sha256
    );
    let archive_bytes = transport
        .fetch_bytes(&archive_url)
        .map_err(|err| format!("cannot download `{archive_url}`: {err}"))?;
    let checksum_bytes = transport
        .fetch_bytes(&checksum_url)
        .map_err(|err| format!("cannot download `{checksum_url}`: {err}"))?;
    let expected_checksum = parse_checksum(&checksum_bytes)?;
    let actual_archive_sha = sha256_hex(&archive_bytes);
    if actual_archive_sha != expected_checksum {
        return Err(format!(
            "checksum mismatch for `{archive_url}`: expected {expected_checksum}, got {actual_archive_sha}"
        ));
    }
    if actual_archive_sha != identity_archive_sha {
        return Err(format!(
            "archive digest mismatch against identity receipt for `{archive_url}`: identity says {identity_archive_sha}, archive is {actual_archive_sha}"
        ));
    }

    let (provider, target, active_path, versioned_path) = match resolved.role {
        PackageRole::Emitter => {
            let expected_binary_sha = identity_binary_sha
                .as_deref()
                .ok_or("emitter identity receipt is missing `binarySha256`")?;
            stage_and_activate_emitter(
                home,
                activation,
                resolved,
                &archive_bytes,
                expected_binary_sha,
                verify_emitter,
            )?
        }
        PackageRole::Device => {
            let expected_binary_sha = identity_binary_sha
                .as_deref()
                .ok_or("device identity receipt is missing `binarySha256`")?;
            stage_and_activate_device(
                home,
                activation,
                resolved,
                &archive_bytes,
                expected_binary_sha,
            )?
        }
        PackageRole::Library => {
            stage_and_activate_library(home, activation, resolved, &archive_bytes, force)?
        }
    };

    let version_record = InstalledVersionRecord {
        version: resolved.release.version.clone(),
        tag: resolved.release.tag.clone(),
        faber: identity.faber.clone(),
        protocol_version: identity.protocol_version,
        schema_versions: identity.schema_versions.clone(),
        commit: (!identity.commit.trim().is_empty()).then(|| identity.commit.trim().to_owned()),
        target_triple: resolved.selected_triple.clone(),
        archive_sha256: actual_archive_sha,
        binary_sha256: identity_binary_sha,
    };
    let receipt = build_updated_receipt(existing, resolved, target, provider, version_record)?;
    write_receipt(home, &receipt)?;

    Ok(InstallSummary {
        package: resolved.spec.canonical_name(),
        role: resolved.role,
        version: resolved.release.version.clone(),
        previous_version,
        active_path,
        versioned_path,
        reused_local: false,
    })
}

/// Reuse an already-installed versioned artifact on disk when its integrity and capabilities pass.
fn try_reuse_local_version(
    home: &Path,
    activation: ActivationTarget<'_>,
    existing: Option<&ReleaseReceipt>,
    resolved: &ResolvedRelease,
    force: bool,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<Option<InstallSummary>, String> {
    let Some(receipt) = existing else {
        return Ok(None);
    };
    let Some(record) = receipt
        .installed_versions
        .iter()
        .find(|item| item.version == resolved.release.version && item.tag == resolved.release.tag)
        .cloned()
    else {
        return Ok(None);
    };
    let Some(versioned_path) = artifact_path_for(home, activation, receipt, &record.version) else {
        return Ok(None);
    };
    if matches!(activation, ActivationTarget::Toolchain(_)) && !versioned_path.exists() {
        migrate_legacy_artifact_to_store(home, receipt, &record, &versioned_path);
    }
    let Some(active_path) = active_path_for(home, activation, receipt) else {
        return Ok(None);
    };

    match receipt.role {
        PackageRole::Emitter => {
            if !versioned_path.is_file() {
                return Ok(None);
            }
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return Ok(None);
            };
            if sha256_file_hex(&versioned_path).ok().as_deref() != Some(expected_sha) {
                return Ok(None);
            }
            let Some(target) = receipt.target.as_deref() else {
                return Ok(None);
            };
            if verify_emitter(&versioned_path, target).is_err() {
                return Ok(None);
            }
            check_activation_destination(
                home,
                activation,
                ActivationSlot::Emitter { target },
                &receipt.package,
                force,
            )?;
            activate_existing_slot(home, activation, receipt, &record.version)?;
        }
        PackageRole::Device => {
            if !versioned_path.is_file() {
                return Ok(None);
            }
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return Ok(None);
            };
            if sha256_file_hex(&versioned_path).ok().as_deref() != Some(expected_sha) {
                return Ok(None);
            }
            let Some(target) = receipt.target.as_deref() else {
                return Ok(None);
            };
            check_activation_destination(
                home,
                activation,
                ActivationSlot::Device { target },
                &receipt.package,
                force,
            )?;
            activate_existing_slot(home, activation, receipt, &record.version)?;
        }
        PackageRole::Library => {
            if !versioned_path.is_dir() || !versioned_path.join("faber.toml").is_file() {
                return Ok(None);
            }
            check_activation_destination(
                home,
                activation,
                ActivationSlot::Library {
                    owner: &receipt.owner,
                    package: &receipt.name,
                },
                &receipt.package,
                force,
            )?;
            activate_existing_slot(home, activation, receipt, &record.version)?;
        }
    }

    let previous_version = Some(receipt.active_version.clone());
    let updated = build_updated_receipt(
        Some(receipt.clone()),
        resolved,
        receipt.target.clone(),
        receipt.provider.clone(),
        record,
    )?;
    write_receipt(home, &updated)?;
    Ok(Some(InstallSummary {
        package: updated.package,
        role: updated.role,
        version: updated.active_version,
        previous_version,
        active_path,
        versioned_path,
        reused_local: true,
    }))
}

/// Link an already-stored/versioned artifact into `activation`'s active slot.
fn activate_existing_slot(
    home: &Path,
    activation: ActivationTarget<'_>,
    receipt: &ReleaseReceipt,
    version: &str,
) -> Result<(), String> {
    match activation {
        ActivationTarget::Legacy => {
            let relative_target = receipt
                .relative_target_name(version)
                .ok_or("invalid receipt target/provider")?;
            match receipt.role {
                PackageRole::Emitter => {
                    let target = receipt.target.as_deref().ok_or("missing emitter target")?;
                    point_relative_symlink(
                        &home.join("emitters"),
                        &emitter_active_name(target),
                        &relative_target,
                    )
                }
                PackageRole::Device => {
                    let target = receipt.target.as_deref().ok_or("missing device target")?;
                    point_relative_symlink(
                        &home.join("devices"),
                        &device_active_name(target),
                        &relative_target,
                    )
                }
                PackageRole::Library => {
                    let owner_dir = home.join("libraries").join(format!("@{}", receipt.owner));
                    point_relative_symlink(&owner_dir, &receipt.name, &relative_target)
                }
            }
        }
        ActivationTarget::Toolchain(tc_dir) => match receipt.role {
            PackageRole::Emitter => {
                let target = receipt.target.as_deref().ok_or("missing emitter target")?;
                toolchain::link_emitter_in_toolchain(home, tc_dir, target, version).map(|_| ())
            }
            PackageRole::Device => {
                let target = receipt.target.as_deref().ok_or("missing device target")?;
                toolchain::link_device_in_toolchain(home, tc_dir, target, version).map(|_| ())
            }
            PackageRole::Library => toolchain::link_library_in_toolchain(
                home,
                tc_dir,
                &receipt.owner,
                &receipt.name,
                version,
            )
            .map(|_| ()),
        },
    }
}

/// Merge a newly activated version record into an existing (or fresh) [`ReleaseReceipt`].
fn build_updated_receipt(
    existing: Option<ReleaseReceipt>,
    resolved: &ResolvedRelease,
    target: Option<String>,
    provider: Option<String>,
    record: InstalledVersionRecord,
) -> Result<ReleaseReceipt, String> {
    let mut versions = existing
        .map(|receipt| receipt.installed_versions)
        .unwrap_or_default();
    versions.retain(|item| item.version != record.version);
    versions.push(record.clone());
    versions.sort_by(|a, b| {
        let va = Version::parse(&a.version).ok();
        let vb = Version::parse(&b.version).ok();
        va.cmp(&vb).then_with(|| a.version.cmp(&b.version))
    });
    let installed_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|err| err.to_string())?
        .as_secs();
    Ok(ReleaseReceipt {
        schema_version: SCHEMA_VERSION,
        package: resolved.spec.canonical_name(),
        owner: resolved.spec.owner.clone(),
        name: resolved.spec.package.clone(),
        component: resolved.component.clone(),
        role: resolved.role,
        target,
        provider,
        active_version: record.version,
        origin: resolved.origin,
        release_repo: resolved.release_repo.clone(),
        tag: record.tag,
        faber: record.faber,
        protocol_version: record.protocol_version,
        schema_versions: record.schema_versions,
        installed_versions: versions,
        installed_at,
    })
}

/// Install a scoped `@owner/package[@ver]` release package into `activation`.
pub(super) fn install_scoped_with_target(
    home: &Path,
    activation: ActivationTarget<'_>,
    spec: &ScopedSpec,
    compat: &FaberCompatibility,
    options: &InstallOptions<'_>,
    transport: &mut dyn RegistryTransport,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<ScopedInstallOutcome, String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".to_owned());
    }
    let _lock = crate::package::local_install::mutation_lock(home)?;
    let triple: Option<&str> = options.host_triple.or(host_triple());
    match resolve_scoped(spec, compat, triple, options.base_url, transport)? {
        ResolveOutcome::FallbackToSource(github_spec) => {
            Ok(ScopedInstallOutcome::FallbackToSource(github_spec))
        }
        ResolveOutcome::Release(resolved) => {
            let summary = install_resolved_locked(
                home,
                activation,
                &resolved,
                compat,
                options.force,
                transport,
                verify_emitter,
            )?;
            Ok(ScopedInstallOutcome::Installed(summary))
        }
    }
}

/// Update one installed scoped package to the highest release compatible with `compat`.
pub(super) fn update_scoped_with_target(
    home: &Path,
    activation: ActivationTarget<'_>,
    package: &str,
    compat: &FaberCompatibility,
    options: &InstallOptions<'_>,
    transport: &mut dyn RegistryTransport,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<InstallSummary, String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".to_owned());
    }
    let _lock = crate::package::local_install::mutation_lock(home)?;
    let spec = ScopedSpec::parse(package)?;
    let existing = read_receipt(home, &spec.owner, &spec.package)?.ok_or_else(|| {
        format!(
            "scoped package `{}` is not installed",
            spec.canonical_name()
        )
    })?;
    let unpinned = ScopedSpec {
        owner: existing.owner,
        package: existing.name,
        version: None,
    };
    let triple: Option<&str> = options.host_triple.or(host_triple());
    match resolve_scoped(&unpinned, compat, triple, options.base_url, transport)? {
        ResolveOutcome::Release(resolved) => install_resolved_locked(
            home,
            activation,
            &resolved,
            compat,
            true,
            transport,
            verify_emitter,
        ),
        ResolveOutcome::FallbackToSource(_) => Err(format!(
            "cannot update `{}`: no release catalog or identity-backed releases found",
            unpinned.canonical_name()
        )),
    }
}

/// Remove a scoped release package from `activation`, unlinking active slots and pruning unused
/// artifacts.
pub(super) fn remove_scoped_with_target(
    home: &Path,
    activation: ActivationTarget<'_>,
    package: &str,
) -> Result<(), String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".to_owned());
    }
    let _lock = crate::package::local_install::mutation_lock(home)?;
    let spec = ScopedSpec::parse(package)?;
    let receipt = read_receipt(home, &spec.owner, &spec.package)?.ok_or_else(|| {
        format!(
            "scoped package `{}` is not installed",
            spec.canonical_name()
        )
    })?;

    match activation {
        ActivationTarget::Legacy => {
            unlink_if_owned(home, ActivationTarget::Legacy, &receipt)?;
            remove_legacy_versions(home, &receipt)?;
            remove_receipt_file(home, &receipt)?;
        }
        ActivationTarget::Toolchain(tc_dir) => {
            unlink_if_owned(home, ActivationTarget::Toolchain(tc_dir), &receipt)?;
            // Also unlink from any other installed toolchains when explicitly removing the package
            // via `faber library remove <pkg>`, then prune unreferenced store artifacts.
            for id in toolchain::installed_toolchains(home) {
                let other = toolchain::toolchain_dir(home, &id);
                if other != tc_dir {
                    unlink_if_owned(home, ActivationTarget::Toolchain(&other), &receipt)?;
                }
            }
            unlink_if_owned(home, ActivationTarget::Legacy, &receipt)?;
            remove_legacy_versions(home, &receipt)?;
            toolchain::prune_unreferenced_store_packages(home)?;
            remove_receipt_file(home, &receipt)?;
        }
    }
    Ok(())
}

/// Unlink an active slot if it points to a target owned by `receipt`.
fn unlink_if_owned(
    home: &Path,
    activation: ActivationTarget<'_>,
    receipt: &ReleaseReceipt,
) -> Result<(), String> {
    if let Some(active) = active_path_for(home, activation, receipt)
        && let Some(link_target) = read_active_target(&active)
    {
        let owned = receipt.installed_versions.iter().any(|item| {
            link_target_for(activation, receipt, &item.version)
                .is_some_and(|expected| link_target == Path::new(&expected))
        }) || link_target_for(activation, receipt, &receipt.active_version)
            .is_some_and(|expected| link_target == Path::new(&expected));
        if owned {
            remove_active_slot(&active)?;
        }
    }
    Ok(())
}

/// Remove legacy flat versioned files/directories recorded in `receipt`.
fn remove_legacy_versions(home: &Path, receipt: &ReleaseReceipt) -> Result<(), String> {
    let mut versions: Vec<String> = receipt
        .installed_versions
        .iter()
        .map(|item| item.version.clone())
        .collect();
    if !versions.contains(&receipt.active_version) {
        versions.push(receipt.active_version.clone());
    }
    for version in versions {
        let Some(path) = receipt.versioned_path(home, &version) else {
            continue;
        };
        match fs::symlink_metadata(&path) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("cannot inspect {}: {err}", path.display())),
            Ok(meta) => {
                if meta.file_type().is_dir() {
                    fs::remove_dir_all(&path)
                        .map_err(|err| format!("cannot remove {}: {err}", path.display()))?;
                } else {
                    fs::remove_file(&path)
                        .map_err(|err| format!("cannot remove {}: {err}", path.display()))?;
                }
            }
        }
    }
    if receipt.role == PackageRole::Library {
        let owner_lib_dir = home.join("libraries").join(format!("@{}", receipt.owner));
        drop(fs::remove_dir(&owner_lib_dir));
    }
    Ok(())
}

/// Delete a package receipt file and prune its empty parent directory best-effort.
fn remove_receipt_file(home: &Path, receipt: &ReleaseReceipt) -> Result<(), String> {
    let receipt_file = receipt_path(home, &receipt.owner, &receipt.name);
    match fs::remove_file(&receipt_file) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(format!("cannot remove {}: {err}", receipt_file.display())),
    }
    if let Some(owner_dir) = receipt_file.parent() {
        drop(fs::remove_dir(owner_dir));
    }
    Ok(())
}

/// Prune removed store package keys from receipts under `<home>/packages/` after uninstall GC.
///
/// Leaves any version still present in `store/packages/` or legacy flat directories untouched.
pub(super) fn prune_receipts_after_gc(home: &Path, removed_keys: &[String]) -> Result<(), String> {
    if removed_keys.is_empty() {
        return Ok(());
    }
    let _lock = crate::package::local_install::mutation_lock(home)?;
    for mut receipt in list_installed(home)? {
        let before = receipt.installed_versions.len();
        let kept: Vec<InstalledVersionRecord> = receipt
            .installed_versions
            .iter()
            .filter(|item| {
                let store_key = match receipt.role {
                    PackageRole::Emitter => receipt
                        .target
                        .as_deref()
                        .map(|t| format!("faber-emit-{t}-{}", item.version)),
                    PackageRole::Device => receipt
                        .target
                        .as_deref()
                        .map(|t| format!("faber-device-{t}-{}", item.version)),
                    PackageRole::Library => Some(format!(
                        "@{}/{}-{}",
                        receipt.owner, receipt.name, item.version
                    )),
                };
                let was_pruned = store_key
                    .as_deref()
                    .is_some_and(|key| removed_keys.iter().any(|removed| removed == key));
                if !was_pruned {
                    return true;
                }
                // Keep the record if a legacy flat artifact still exists on disk.
                receipt
                    .versioned_path(home, &item.version)
                    .is_some_and(|p| p.exists())
            })
            .cloned()
            .collect();
        receipt.installed_versions = kept;
        if receipt.installed_versions.len() == before {
            continue;
        }
        if receipt.installed_versions.is_empty() {
            remove_receipt_file(home, &receipt)?;
        } else {
            if !receipt
                .installed_versions
                .iter()
                .any(|item| item.version == receipt.active_version)
                && let Some(last) = receipt.installed_versions.last().cloned()
            {
                receipt.active_version = last.version;
                receipt.tag = last.tag;
                receipt.faber = last.faber;
                receipt.protocol_version = last.protocol_version;
                receipt.schema_versions = last.schema_versions;
            }
            write_receipt(home, &receipt)?;
        }
    }
    Ok(())
}

/// Synchronize all installed scoped packages to a version compatible with `compat` in `activation`.
pub(super) fn sync_installed_packages_with_target(
    home: &Path,
    activation: ActivationTarget<'_>,
    compat: &FaberCompatibility,
    options: &InstallOptions<'_>,
    transport: &mut dyn RegistryTransport,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<Vec<PackageSyncReport>, String> {
    if !home.is_absolute() {
        return Err("library home must be absolute".to_owned());
    }
    let _lock = crate::package::local_install::mutation_lock(home)?;
    let receipts = list_installed(home)?;
    let triple: Option<&str> = options.host_triple.or(host_triple());
    let mut reports = Vec::with_capacity(receipts.len());

    for receipt in receipts {
        if receipt.role == PackageRole::Emitter
            && let Some(target) = receipt.target.as_deref()
            && has_dev_link(home, target)
        {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: PackageSyncStatus::SkippedDevLink {
                    target: target.to_owned(),
                },
            });
            continue;
        }
        if receipt.role == PackageRole::Emitter
            && let Some(target) = receipt.target.as_deref()
            && receipt.package == format!("@faberlang/faber-emit-{target}")
            && compat.in_process_emitters.contains(target)
        {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: PackageSyncStatus::BuiltIn {
                    target: target.to_owned(),
                },
            });
            continue;
        }
        if receipt.role == PackageRole::Emitter
            && let Some(target) = receipt.target.as_deref()
            && has_bundled_toolchain_emitter(activation, target)
        {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: PackageSyncStatus::UpToDate {
                    version: compat.version.to_string(),
                },
            });
            continue;
        }
        if receipt.role == PackageRole::Device
            && let Some(target) = receipt.target.as_deref()
            && has_device_dev_link(home, target)
        {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: PackageSyncStatus::SkippedDevLink {
                    target: target.to_owned(),
                },
            });
            continue;
        }
        if is_active_version_compatible(home, activation, &receipt, compat, verify_emitter) {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: PackageSyncStatus::UpToDate {
                    version: receipt.active_version,
                },
            });
            continue;
        }
        if let Ok(switched) =
            try_offline_local_switch(home, activation, &receipt, compat, verify_emitter)
        {
            reports.push(PackageSyncReport {
                package: receipt.package,
                status: switched,
            });
            continue;
        }
        let spec = ScopedSpec {
            owner: receipt.owner.clone(),
            package: receipt.name.clone(),
            version: None,
        };
        let status = match resolve_scoped(&spec, compat, triple, options.base_url, transport) {
            Ok(ResolveOutcome::Release(resolved)) => {
                match install_resolved_locked(
                    home,
                    activation,
                    &resolved,
                    compat,
                    true,
                    transport,
                    verify_emitter,
                ) {
                    Ok(summary) => classify_sync_summary(&receipt.active_version, &summary),
                    Err(reason) => PackageSyncStatus::Failed { reason },
                }
            }
            Ok(ResolveOutcome::FallbackToSource(_)) => PackageSyncStatus::Failed {
                reason: format!(
                    "package `{}` has no published release catalog or identity-backed releases",
                    receipt.package
                ),
            },
            Err(remote_err) => PackageSyncStatus::Failed { reason: remote_err },
        };
        reports.push(PackageSyncReport {
            package: receipt.package,
            status,
        });
    }
    Ok(reports)
}

/// Classify a successful sync activation into `UpToDate`, `SwitchedLocal`, or `Updated`.
fn classify_sync_summary(previous: &str, summary: &InstallSummary) -> PackageSyncStatus {
    if summary.reused_local {
        if previous == summary.version {
            PackageSyncStatus::UpToDate {
                version: summary.version.clone(),
            }
        } else {
            PackageSyncStatus::SwitchedLocal {
                from: previous.to_owned(),
                to: summary.version.clone(),
            }
        }
    } else {
        PackageSyncStatus::Updated {
            from: previous.to_owned(),
            to: summary.version.clone(),
        }
    }
}

/// Check whether `receipt.active_version` is already compatible with `compat`, intact on disk,
/// and pointed to by its managed active link inside `activation`.
fn is_active_version_compatible(
    home: &Path,
    activation: ActivationTarget<'_>,
    receipt: &ReleaseReceipt,
    compat: &FaberCompatibility,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> bool {
    let Some(record) = receipt
        .installed_versions
        .iter()
        .find(|item| item.version == receipt.active_version)
    else {
        return false;
    };
    let Ok(ver) = Version::parse(&record.version) else {
        return false;
    };
    if check_release_compatibility(
        receipt.role,
        &ver,
        &record.faber,
        record.protocol_version,
        &record.schema_versions,
        compat,
    )
    .is_err()
    {
        return false;
    }
    let Some(versioned_path) = artifact_path_for(home, activation, receipt, &record.version) else {
        return false;
    };
    let Some(active_path) = active_path_for(home, activation, receipt) else {
        return false;
    };
    let Some(expected_target) = link_target_for(activation, receipt, &record.version) else {
        return false;
    };
    if read_active_target(&active_path).as_deref() != Some(Path::new(&expected_target)) {
        return false;
    }
    match receipt.role {
        PackageRole::Emitter => {
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return false;
            };
            let Some(target) = receipt.target.as_deref() else {
                return false;
            };
            versioned_path.is_file()
                && sha256_file_hex(&versioned_path).ok().as_deref() == Some(expected_sha)
                && verify_emitter(&versioned_path, target).is_ok()
        }
        PackageRole::Device => {
            let Some(expected_sha) = record.binary_sha256.as_deref() else {
                return false;
            };
            versioned_path.is_file()
                && sha256_file_hex(&versioned_path).ok().as_deref() == Some(expected_sha)
        }
        PackageRole::Library => {
            versioned_path.is_dir() && versioned_path.join("faber.toml").is_file()
        }
    }
}

/// Offline fallback during sync: link the highest compatible already-installed local version.
fn try_offline_local_switch(
    home: &Path,
    activation: ActivationTarget<'_>,
    receipt: &ReleaseReceipt,
    compat: &FaberCompatibility,
    verify_emitter: &dyn Fn(&Path, &str) -> Result<(), String>,
) -> Result<PackageSyncStatus, String> {
    let mut best: Option<(Version, InstalledVersionRecord)> = None;
    for record in &receipt.installed_versions {
        let Ok(ver) = Version::parse(&record.version) else {
            continue;
        };
        if check_release_compatibility(
            receipt.role,
            &ver,
            &record.faber,
            record.protocol_version,
            &record.schema_versions,
            compat,
        )
        .is_err()
        {
            continue;
        }
        let Some(versioned_path) = artifact_path_for(home, activation, receipt, &record.version)
        else {
            continue;
        };
        if matches!(activation, ActivationTarget::Toolchain(_)) && !versioned_path.exists() {
            migrate_legacy_artifact_to_store(home, receipt, record, &versioned_path);
        }
        match receipt.role {
            PackageRole::Emitter => {
                let Some(expected_sha) = record.binary_sha256.as_deref() else {
                    continue;
                };
                if !versioned_path.is_file()
                    || sha256_file_hex(&versioned_path).ok().as_deref() != Some(expected_sha)
                {
                    continue;
                }
                let Some(target) = receipt.target.as_deref() else {
                    continue;
                };
                if verify_emitter(&versioned_path, target).is_err() {
                    continue;
                }
            }
            PackageRole::Device => {
                let Some(expected_sha) = record.binary_sha256.as_deref() else {
                    continue;
                };
                if !versioned_path.is_file()
                    || sha256_file_hex(&versioned_path).ok().as_deref() != Some(expected_sha)
                {
                    continue;
                }
            }
            PackageRole::Library => {
                if !versioned_path.is_dir() || !versioned_path.join("faber.toml").is_file() {
                    continue;
                }
            }
        }
        if best.as_ref().is_none_or(|(current, _)| ver > *current) {
            best = Some((ver, record.clone()));
        }
    }
    let Some((_, selected)) = best else {
        return Err(format!(
            "no locally cached compatible version of `{}` for {}",
            receipt.package,
            compat.summary()
        ));
    };
    match receipt.role {
        PackageRole::Emitter => {
            let target = receipt.target.as_deref().ok_or("missing emitter target")?;
            check_activation_destination(
                home,
                activation,
                ActivationSlot::Emitter { target },
                &receipt.package,
                true,
            )?;
        }
        PackageRole::Device => {
            let target = receipt.target.as_deref().ok_or("missing device target")?;
            check_activation_destination(
                home,
                activation,
                ActivationSlot::Device { target },
                &receipt.package,
                true,
            )?;
        }
        PackageRole::Library => {
            check_activation_destination(
                home,
                activation,
                ActivationSlot::Library {
                    owner: &receipt.owner,
                    package: &receipt.name,
                },
                &receipt.package,
                true,
            )?;
        }
    }
    activate_existing_slot(home, activation, receipt, &selected.version)?;

    let previous = receipt.active_version.clone();
    let mut updated = receipt.clone();
    updated.active_version.clone_from(&selected.version);
    updated.tag.clone_from(&selected.tag);
    updated.faber.clone_from(&selected.faber);
    updated.protocol_version = selected.protocol_version;
    updated
        .schema_versions
        .clone_from(&selected.schema_versions);
    write_receipt(home, &updated)?;
    if previous == selected.version {
        Ok(PackageSyncStatus::UpToDate {
            version: selected.version,
        })
    } else {
        Ok(PackageSyncStatus::SwitchedLocal {
            from: previous,
            to: selected.version,
        })
    }
}

/// Whether `activation` targets a versioned toolchain that already carries a bundled
/// `emitters/faber-emit-<target>[.exe]` regular file (as opposed to a store-managed symlink or
/// Windows `.active` slot). Bundled emitters ship at the compiler's exact commit and must not be
/// clobbered by catalog sync.
fn has_bundled_toolchain_emitter(activation: ActivationTarget<'_>, target: &str) -> bool {
    let ActivationTarget::Toolchain(tc_dir) = activation else {
        return false;
    };
    let dir = toolchain::toolchain_emitters_dir(tc_dir);
    let file_name = format!("faber-emit-{target}{}", std::env::consts::EXE_SUFFIX);
    let path = dir.join(&file_name);
    let Ok(meta) = fs::symlink_metadata(&path) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    !dir.join(format!(".{file_name}.active")).is_file()
}
