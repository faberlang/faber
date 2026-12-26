//! Versioned toolchain staging, atomic activation, inventory, and store-GC uninstall for `update`.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use faber_cli::package::release_registry;
use faber_cli::package::toolchain::{self, ToolchainId};
use handroll::sha256_hex;
use semver::Version;

use super::{
    EdgeInstallOutcome, EdgeRelease, RollingChannel, UninstallArgs, UpdateError,
    active_rolling_target, edge_binary_matches, extract_bin, extract_bin_with_digest,
    fetch_location, fetch_location_with_progress, installed_rolling_builds, installed_versions,
    parse_checksum, parse_version, release_binary_file_name, rolling_binary_file_name,
    set_executable,
};

/// Resolve the managed prefix (`~/.faber`) from an explicit `--prefix` or a resolved `bin_dir`.
pub(super) fn resolve_prefix(
    prefix: Option<&Path>,
    bin_dir: &Path,
) -> Result<PathBuf, UpdateError> {
    if let Some(prefix) = prefix {
        return Ok(faber_cli::package::absolutize_path(prefix));
    }
    if bin_dir.file_name().and_then(|s| s.to_str()) == Some("bin")
        && let Some(parent) = bin_dir.parent()
    {
        return Ok(faber_cli::package::absolutize_path(parent));
    }
    if let Some(home) = faber_cli::library::user_home_dir()
        && home.is_absolute()
    {
        return Ok(home.join(".faber"));
    }
    Err("cannot determine faber install prefix".to_owned().into())
}

/// Copy or hard-link an existing verified executable into `dest` atomically.
fn copy_or_link_file(src: &Path, dest: &Path) -> Result<(), UpdateError> {
    let parent = dest
        .parent()
        .ok_or_else(|| format!("invalid target path {}", dest.display()))?;
    fs::create_dir_all(parent).map_err(|err| {
        UpdateError::cant_create(format!("cannot create {}: {err}", parent.display()))
    })?;
    let name = dest.file_name().and_then(|s| s.to_str()).unwrap_or("faber");
    let staged = parent.join(format!(".{name}.tmp.{}", std::process::id()));
    drop(fs::remove_file(&staged));
    if fs::hard_link(src, &staged).is_err() {
        fs::copy(src, &staged).map_err(|err| {
            UpdateError::cant_create(format!("cannot stage {}: {err}", dest.display()))
        })?;
        set_executable(&staged)?;
    }
    if let Err(err) = fs::rename(&staged, dest) {
        drop(fs::remove_file(&staged));
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            dest.display()
        )));
    }
    Ok(())
}

/// Stage a semver release binary into `<prefix>/toolchains/<version>/bin/faber[.exe]` without
/// flipping `<prefix>/current`.
///
/// Returns `(toolchain_id, toolchain_dir, binary_path, already_installed)`.
pub(super) fn stage_release_toolchain(
    base: &str,
    version: &Version,
    triple: &str,
    prefix: &Path,
    bin_dir: &Path,
) -> Result<(ToolchainId, PathBuf, PathBuf, bool), UpdateError> {
    let id = ToolchainId::Release(version.clone());
    let tc_dir = toolchain::toolchain_dir(prefix, &id);
    let tc_bin = toolchain::toolchain_faber_path(&tc_dir);

    if tc_bin.is_file() {
        toolchain::ensure_toolchain_fsh(&tc_dir).map_err(UpdateError::cant_create)?;
        return Ok((id, tc_dir, tc_bin, true));
    }

    // Migrate an existing legacy flat binary offline when present.
    let legacy_bin = bin_dir.join(release_binary_file_name(version));
    if legacy_bin.is_file() {
        copy_or_link_file(&legacy_bin, &tc_bin)?;
        toolchain::ensure_toolchain_fsh(&tc_dir).map_err(UpdateError::cant_create)?;
        return Ok((id, tc_dir, tc_bin, true));
    }

    let archive_name = format!("faber-v{version}-{triple}.tar.gz");
    let archive_url = format!("{base}/faber-v{version}/{archive_name}");
    let checksum_url = format!("{archive_url}.sha256");
    println!("  download: {archive_url}");
    let archive = fetch_location_with_progress(&archive_url)?;
    let checksum = fetch_location(&checksum_url)?;
    let expected = parse_checksum(&checksum)?;
    let actual = sha256_hex(&archive);
    if actual != expected {
        return Err(format!(
            "checksum mismatch for {archive_url}\n  expected: {expected}\n  actual:   {actual}\n  the downloaded archive was not installed"
        )
        .into());
    }

    let tc_bin_dir = toolchain::toolchain_bin_dir(&tc_dir);
    fs::create_dir_all(&tc_bin_dir).map_err(|err| {
        UpdateError::cant_create(format!("cannot create {}: {err}", tc_bin_dir.display()))
    })?;
    let staged = tc_bin_dir.join(format!(".faber-{version}.tmp.{}", std::process::id()));
    drop(fs::remove_file(&staged));
    extract_bin(&archive, &staged)?;
    if let Err(err) = fs::rename(&staged, &tc_bin) {
        drop(fs::remove_file(&staged));
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            tc_bin.display()
        )));
    }
    extract_bundled_emitters(&archive, &toolchain::toolchain_emitters_dir(&tc_dir))?;
    toolchain::ensure_toolchain_fsh(&tc_dir).map_err(UpdateError::cant_create)?;
    Ok((id, tc_dir, tc_bin, false))
}

/// Stage a rolling build (`edge` or `danger-zone`) into
/// `<prefix>/toolchains/<channel>-<sha256-12>/bin/faber[.exe]` without flipping `<prefix>/current`.
pub(super) fn stage_rolling_toolchain(
    base: &str,
    edge: &EdgeRelease,
    prefix: &Path,
    bin_dir: &Path,
) -> Result<(ToolchainId, PathBuf, PathBuf, EdgeInstallOutcome), UpdateError> {
    let channel = edge.channel;
    let id =
        ToolchainId::from_rolling_sha(channel.label(), &edge.binary_sha256).ok_or_else(|| {
            format!(
                "invalid {} binary SHA-256 `{}`",
                channel.label(),
                edge.binary_sha256
            )
        })?;
    let tc_dir = toolchain::toolchain_dir(prefix, &id);
    let tc_bin = toolchain::toolchain_faber_path(&tc_dir);
    let expected_hash = id.rolling_parts().map(|(_, h)| h);

    if edge_binary_matches(&tc_bin, &edge.binary_sha256) {
        toolchain::ensure_toolchain_fsh(&tc_dir).map_err(UpdateError::cant_create)?;
        let already_slot = toolchain::active_rolling_toolchain_hash(prefix, channel.label())
            .as_deref()
            == expected_hash;
        let outcome = if already_slot {
            EdgeInstallOutcome::AlreadyUpToDate
        } else {
            EdgeInstallOutcome::SwitchedLocal
        };
        return Ok((id, tc_dir, tc_bin, outcome));
    }

    // Reuse a verified legacy flat rolling build offline if present.
    let legacy_cached = bin_dir.join(rolling_binary_file_name(channel, &edge.binary_sha256));
    if edge_binary_matches(&legacy_cached, &edge.binary_sha256) {
        copy_or_link_file(&legacy_cached, &tc_bin)?;
        toolchain::ensure_toolchain_fsh(&tc_dir).map_err(UpdateError::cant_create)?;
        return Ok((id, tc_dir, tc_bin, EdgeInstallOutcome::SwitchedLocal));
    }

    let archive_url = format!("{base}/{}/{}", edge.tag, edge.archive_name);
    let checksum_url = format!("{base}/{}/{}", edge.tag, edge.checksum_name);
    println!("  download: {archive_url}");
    let archive = fetch_location_with_progress(&archive_url)?;
    let checksum = fetch_location(&checksum_url)?;
    let expected = parse_checksum(&checksum)?;
    let actual = sha256_hex(&archive);
    if actual != expected {
        return Err(format!(
            "checksum mismatch for {archive_url}\n  expected: {expected}\n  actual:   {actual}\n  the downloaded archive was not installed"
        )
        .into());
    }
    if actual != edge.archive_sha256 {
        return Err(format!(
            "{} release {} rotated during download for {archive_url}\n  identity: {}\n  actual:   {actual}\n  retry faber update {}",
            channel.label(),
            edge.tag,
            edge.archive_sha256,
            channel.flag()
        )
        .into());
    }

    let tc_bin_dir = toolchain::toolchain_bin_dir(&tc_dir);
    fs::create_dir_all(&tc_bin_dir).map_err(|err| {
        UpdateError::cant_create(format!("cannot create {}: {err}", tc_bin_dir.display()))
    })?;
    let staged = tc_bin_dir.join(format!(
        ".faber-{}.tmp.{}",
        id.dir_name(),
        std::process::id()
    ));
    drop(fs::remove_file(&staged));
    let actual_binary = extract_bin_with_digest(&archive, &staged)?;
    if actual_binary != edge.binary_sha256 {
        drop(fs::remove_file(&staged));
        return Err(format!(
            "extracted binary digest mismatch for {archive_url}\n  expected: {}\n  actual:   {actual_binary}\n  the downloaded archive was not installed",
            edge.binary_sha256
        )
        .into());
    }
    if let Err(err) = fs::rename(&staged, &tc_bin) {
        drop(fs::remove_file(&staged));
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            tc_bin.display()
        )));
    }
    extract_bundled_emitters(&archive, &toolchain::toolchain_emitters_dir(&tc_dir))?;
    toolchain::ensure_toolchain_fsh(&tc_dir).map_err(UpdateError::cant_create)?;
    Ok((id, tc_dir, tc_bin, EdgeInstallOutcome::Installed))
}

/// Validate a release archive entry path as a bundled `emitters/faber-emit-<target>[.exe]` file
/// and return the safe single-segment basename.
fn bundled_emitter_file_name(raw: &str) -> Option<&str> {
    let normalized = raw.strip_prefix("./").unwrap_or(raw);
    let file_name = normalized.strip_prefix("emitters/")?;
    if file_name.contains('/') || file_name.contains('\\') || file_name.contains("..") {
        return None;
    }
    let stem = file_name
        .strip_suffix(".exe")
        .or_else(|| file_name.strip_suffix(".EXE"))
        .unwrap_or(file_name);
    let target = stem.strip_prefix("faber-emit-")?;
    faber_emitter_protocol::valid_name(target).then_some(file_name)
}

/// Extract any bundled `emitters/faber-emit-*` executables from a `.tar.gz` or `.zip` release
/// archive into `emitters_dir`. Older archives without an `emitters/` tree return `Ok(0)`.
pub(super) fn extract_bundled_emitters(
    archive: &[u8],
    emitters_dir: &Path,
) -> Result<usize, UpdateError> {
    if archive.starts_with(b"PK\x03\x04") {
        return extract_zip_bundled_emitters(archive, emitters_dir);
    }
    let decoder = flate2::read::GzDecoder::new(std::io::Cursor::new(archive));
    let mut tar = tar::Archive::new(decoder);
    let entries = tar
        .entries()
        .map_err(|err| format!("cannot read the release archive: {err}"))?;
    let mut extracted = 0_usize;
    let mut buf = [0_u8; 64 * 1024];
    for entry in entries {
        let mut entry = entry.map_err(|err| format!("cannot read the release archive: {err}"))?;
        let path = entry
            .path()
            .map_err(|err| format!("bad path in the release archive: {err}"))?
            .into_owned();
        let Some(raw) = path.to_str() else {
            continue;
        };
        let Some(file_name) = bundled_emitter_file_name(raw) else {
            continue;
        };
        if !entry.header().entry_type().is_file() {
            continue;
        }
        write_bundled_emitter_entry(emitters_dir, file_name, &mut entry, &mut buf)?;
        extracted += 1;
    }
    Ok(extracted)
}

fn extract_zip_bundled_emitters(archive: &[u8], emitters_dir: &Path) -> Result<usize, UpdateError> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(archive))
        .map_err(|err| format!("cannot read the release zip archive: {err}"))?;
    let mut extracted = 0_usize;
    let mut buf = [0_u8; 64 * 1024];
    for index in 0..zip.len() {
        let mut entry = zip
            .by_index(index)
            .map_err(|err| format!("cannot read the release zip archive: {err}"))?;
        let name = entry.name().to_owned();
        let Some(file_name) = bundled_emitter_file_name(&name) else {
            continue;
        };
        if !entry.is_file() {
            continue;
        }
        write_bundled_emitter_entry(emitters_dir, file_name, &mut entry, &mut buf)?;
        extracted += 1;
    }
    Ok(extracted)
}

fn write_bundled_emitter_entry(
    emitters_dir: &Path,
    file_name: &str,
    reader: &mut dyn Read,
    buf: &mut [u8],
) -> Result<(), UpdateError> {
    fs::create_dir_all(emitters_dir).map_err(|err| {
        UpdateError::cant_create(format!("cannot create {}: {err}", emitters_dir.display()))
    })?;
    let dest = emitters_dir.join(file_name);
    let staged = emitters_dir.join(format!(".{file_name}.tmp.{}", std::process::id()));
    drop(fs::remove_file(&staged));
    let mut file = fs::File::create(&staged).map_err(|err| {
        UpdateError::cant_create(format!("cannot create {}: {err}", staged.display()))
    })?;
    loop {
        let count = reader.read(buf).map_err(|err| {
            UpdateError::cant_create(format!("cannot extract emitters/{file_name}: {err}"))
        })?;
        if count == 0 {
            break;
        }
        file.write_all(&buf[..count]).map_err(|err| {
            UpdateError::cant_create(format!("cannot extract emitters/{file_name}: {err}"))
        })?;
    }
    drop(file);
    set_executable(&staged)?;
    if let Err(err) = fs::rename(&staged, &dest) {
        drop(fs::remove_file(&staged));
        return Err(UpdateError::cant_create(format!(
            "cannot install {}: {err}",
            dest.display()
        )));
    }
    Ok(())
}

/// Format `faber versions` output across versioned toolchains under `<prefix>/toolchains/` and
/// any remaining legacy flat binaries in `bin_dir`.
pub(super) fn format_versioned_lines(bin_dir: &Path) -> Option<Vec<String>> {
    if bin_dir.file_name().and_then(|s| s.to_str()) != Some("bin") {
        return None;
    }
    let prefix = bin_dir.parent()?;
    let toolchains = toolchain::installed_toolchains(prefix);
    let active_tc = toolchain::active_toolchain_id(prefix);
    if toolchains.is_empty() && active_tc.is_none() {
        return None;
    }

    let mut edge_hashes = BTreeSet::new();
    let mut dz_hashes = BTreeSet::new();
    let mut releases = BTreeSet::new();
    for id in &toolchains {
        match id {
            ToolchainId::Edge(h) => {
                edge_hashes.insert(h.clone());
            }
            ToolchainId::DangerZone(h) => {
                dz_hashes.insert(h.clone());
            }
            ToolchainId::Release(v) => {
                releases.insert(v.clone());
            }
        }
    }
    for h in installed_rolling_builds(bin_dir, RollingChannel::Edge) {
        edge_hashes.insert(h);
    }
    for h in installed_rolling_builds(bin_dir, RollingChannel::DangerZone) {
        dz_hashes.insert(h);
    }
    for v in installed_versions(bin_dir) {
        releases.insert(v);
    }

    let mut lines = Vec::new();
    for (channel, hashes) in [
        (RollingChannel::Edge, &edge_hashes),
        (RollingChannel::DangerZone, &dz_hashes),
    ] {
        let active_hash = toolchain::active_rolling_toolchain_hash(prefix, channel.label())
            .or_else(|| {
                active_rolling_target(bin_dir, channel)
                    .and_then(|t| super::parse_rolling_cached_hash(channel, &t).map(str::to_owned))
            });
        if let Some(ref hash) = active_hash {
            let is_active = match (&active_tc, channel) {
                (Some(ToolchainId::Edge(h)), RollingChannel::Edge) => h == hash,
                (Some(ToolchainId::DangerZone(h)), RollingChannel::DangerZone) => h == hash,
                _ => false,
            };
            let mark = if is_active { "*" } else { " " };
            lines.push(format!(
                "{mark} {} -> {}-{hash}",
                channel.label(),
                channel.label()
            ));
        }
        for hash in hashes {
            if active_hash.as_deref() == Some(hash.as_str()) {
                continue;
            }
            let is_active = match (&active_tc, channel) {
                (Some(ToolchainId::Edge(h)), RollingChannel::Edge) => h == hash,
                (Some(ToolchainId::DangerZone(h)), RollingChannel::DangerZone) => h == hash,
                _ => false,
            };
            let mark = if is_active { "*" } else { " " };
            lines.push(format!("{mark} {}-{hash}", channel.label()));
        }
    }

    for version in releases.into_iter().rev() {
        let is_active = active_tc.as_ref() == Some(&ToolchainId::Release(version.clone()));
        let mark = if is_active { "*" } else { " " };
        lines.push(format!("{mark} {version}"));
    }
    Some(lines)
}

/// Remove versioned toolchains (and any coexisting legacy binaries), update `current`, and prune
/// unreferenced entries from `<prefix>/store/packages/`.
///
/// Returns `Ok(true)` if the prefix contains versioned toolchains or a `current` link (so the
/// versioned uninstall path handled removal), or `Ok(false)` to fall back to pure legacy uninstall.
pub(super) fn try_run_versioned_uninstall(
    args: &UninstallArgs,
    bin_dir: &Path,
) -> Result<bool, UpdateError> {
    let prefix = resolve_prefix(args.prefix.as_deref(), bin_dir)?;
    let has_versioned = toolchain::toolchains_dir(&prefix).is_dir()
        || fs::symlink_metadata(toolchain::current_link_path(&prefix)).is_ok()
        || toolchain::current_marker_path(&prefix).is_file();
    if !has_versioned {
        return Ok(false);
    }

    let active_tc = toolchain::active_toolchain_id(&prefix);
    let installed = toolchain::installed_toolchains(&prefix);

    let targets: Vec<ToolchainId> = if args.all {
        installed.clone()
    } else if let Some(channel) = args.rolling_channel() {
        installed
            .iter()
            .filter(|id| {
                id.rolling_parts()
                    .is_some_and(|(l, _)| l == channel.label())
            })
            .cloned()
            .collect()
    } else if let Some(raw) = args.version.as_deref() {
        vec![ToolchainId::Release(parse_version(raw)?)]
    } else if let Some(ref active) = active_tc {
        match active.rolling_parts() {
            Some((label, _)) => installed
                .iter()
                .filter(|id| id.rolling_parts().is_some_and(|(l, _)| l == label))
                .cloned()
                .collect(),
            None => vec![active.clone()],
        }
    } else {
        return Err(
            "no active faber version to remove; pass --version <VERSION>, --edge, --danger-zone, or --all"
                .to_owned()
                .into(),
        );
    };

    let mut removed_current = false;
    for id in &targets {
        let tc_dir = toolchain::toolchain_dir(&prefix, id);
        if tc_dir.exists() {
            fs::remove_dir_all(&tc_dir)
                .map_err(|err| format!("cannot remove toolchain {}: {err}", tc_dir.display()))?;
            println!("removed {}", tc_dir.display());
        } else {
            println!("missing {}", tc_dir.display());
        }
        // Clean up any matching legacy flat binary if it still sits in `bin_dir`.
        match id {
            ToolchainId::Release(ver) => {
                drop(fs::remove_file(bin_dir.join(release_binary_file_name(ver))));
            }
            ToolchainId::Edge(hash) => {
                drop(fs::remove_file(
                    bin_dir.join(rolling_binary_file_name(RollingChannel::Edge, hash)),
                ));
            }
            ToolchainId::DangerZone(hash) => {
                drop(fs::remove_file(bin_dir.join(rolling_binary_file_name(
                    RollingChannel::DangerZone,
                    hash,
                ))));
            }
        }
        if active_tc.as_ref() == Some(id) && !removed_current {
            remove_current_link(&prefix)?;
            removed_current = true;
        }
    }

    // Remove channel slots when uninstalling a rolling channel or `--all`.
    let channels_to_clear: Vec<RollingChannel> = if args.all {
        RollingChannel::ALL.to_vec()
    } else if let Some(channel) = args.rolling_channel() {
        vec![channel]
    } else if let Some(ref active) = active_tc {
        match active {
            ToolchainId::Edge(_) => vec![RollingChannel::Edge],
            ToolchainId::DangerZone(_) => vec![RollingChannel::DangerZone],
            ToolchainId::Release(_) => Vec::new(),
        }
    } else {
        Vec::new()
    };
    for channel in channels_to_clear {
        let slot = bin_dir.join(channel.slot_file_name());
        if fs::symlink_metadata(&slot).is_ok() {
            fs::remove_file(&slot)
                .map_err(|err| format!("cannot remove {}: {err}", slot.display()))?;
            println!("removed {}", slot.display());
        }
        drop(fs::remove_file(
            bin_dir.join(format!(".{}-toolchain", channel.binary_name())),
        ));
        drop(fs::remove_file(
            bin_dir.join(format!(".{}-active", channel.binary_name())),
        ));
        for hash in installed_rolling_builds(bin_dir, channel) {
            drop(fs::remove_file(
                bin_dir.join(rolling_binary_file_name(channel, &hash)),
            ));
        }
    }

    if args.all {
        if !removed_current {
            remove_current_link(&prefix)?;
        }
        // Remove any legacy flat binaries as well.
        for ver in installed_versions(bin_dir) {
            drop(fs::remove_file(
                bin_dir.join(release_binary_file_name(&ver)),
            ));
        }
        for (name, targets) in [
            ("faber", &["faber-full", "../current/bin/faber"][..]), // radix-self-contained: allow(relative symlink inside installed PREFIX)
            ("fsh", &["faber", "../current/bin/fsh"][..]), // radix-self-contained: allow(relative symlink inside installed PREFIX)
        ] {
            let link = bin_dir.join(name);
            if fs::read_link(&link).ok().is_some_and(|target| {
                targets.iter().any(|expected| target == Path::new(expected))
                    || (name == "faber"
                        && target.to_str().is_some_and(|target| {
                            target.strip_prefix("faber-").is_some_and(|suffix| {
                                ToolchainId::parse(suffix).is_some()
                                    || suffix == "edge"
                                    || suffix == "danger-zone"
                            })
                        }))
            }) {
                fs::remove_file(&link)
                    .map_err(|err| format!("cannot remove {}: {err}", link.display()))?;
                println!("removed {}", link.display());
            }
        }
        let full = bin_dir.join("faber-full");
        if fs::read_link(&full).ok().as_deref() == Some(Path::new("../current/bin/faber")) {
            // radix-self-contained: allow(relative symlink inside installed PREFIX)
            fs::remove_file(&full)
                .map_err(|err| format!("cannot remove {}: {err}", full.display()))?;
        }
        #[cfg(windows)]
        if bin_dir.join(".faber-active").is_file() {
            for name in ["faber.exe"] {
                let path = bin_dir.join(name);
                if path.exists() {
                    fs::remove_file(&path)
                        .map_err(|err| format!("cannot remove {}: {err}", path.display()))?;
                }
            }
        }
        #[cfg(windows)]
        if bin_dir.join(".faber-full-managed").is_file() {
            drop(fs::remove_file(bin_dir.join("faber-full.exe")));
            drop(fs::remove_file(bin_dir.join(".faber-full-managed")));
        }
        drop(fs::remove_file(bin_dir.join(".faber-active")));
    }

    // Prune unreferenced entries in `<prefix>/store/packages/` and clean receipts.
    let pruned = toolchain::prune_unreferenced_store_packages(&prefix)?;
    if !pruned.is_empty() {
        release_registry::prune_receipts_for_removed_store_keys(&prefix, &pruned)?;
        for key in &pruned {
            println!("pruned store/{key}");
        }
    }

    let remaining = toolchain::installed_toolchains(&prefix);
    if targets.is_empty() && remaining.is_empty() {
        println!("no installed faber versions in {}", prefix.display());
    } else if remaining.is_empty() {
        println!("no installed faber versions remain");
    } else {
        let names: Vec<String> = remaining.iter().map(ToolchainId::dir_name).collect();
        println!("remaining: {}", names.join(", "));
        if removed_current {
            println!("no active version; run `faber update --version <VERSION>` to activate one");
        }
    }
    Ok(true)
}

/// Format a clear, non-fatal warning when a package has no compatible release or fails to sync.
pub(super) fn format_sync_warning(
    package: &str,
    faber_version: &Version,
    reason: &str,
    is_new_install: bool,
) -> String {
    let command = if is_new_install {
        format!("faber library install {package}")
    } else {
        format!("faber library update {package}")
    };
    if reason.contains("no compatible release") || reason.contains("incompatible") {
        format!(
            "{package} has no release compatible with faber {faber_version} ({reason}); run '{command}' once published"
        )
    } else {
        format!(
            "could not sync {package} for faber {faber_version} ({reason}); run '{command}' once published"
        )
    }
}

/// Print post-activation sync status lines to stdout and non-fatal warnings to stderr.
pub(super) fn print_sync_outcome(outcome: &super::PostUpdateSyncOutcome) {
    for report in &outcome.reports {
        match &report.status {
            release_registry::PackageSyncStatus::UpToDate { version } => {
                println!("  package:  {} {version} (up to date)", report.package);
            }
            release_registry::PackageSyncStatus::SwitchedLocal { from, to } => {
                println!("  package:  {} {from} -> {to} (cached)", report.package);
            }
            release_registry::PackageSyncStatus::Updated { from, to } => {
                println!("  package:  {} {from} -> {to} (updated)", report.package);
            }
            release_registry::PackageSyncStatus::Installed { version } => {
                println!("  package:  {} {version} (installed)", report.package);
            }
            release_registry::PackageSyncStatus::SkippedDevLink { target } => {
                println!(
                    "  package:  {} skipped (active development link for `{target}`)",
                    report.package
                );
            }
            release_registry::PackageSyncStatus::BuiltIn { target } => {
                println!(
                    "  package:  {} built into faber (`{target}`); legacy package can be removed with `faber library remove {}`",
                    report.package, report.package
                );
            }
            release_registry::PackageSyncStatus::Failed { .. } => {}
        }
    }
    for warning in &outcome.warnings {
        eprintln!("warning: {warning}");
    }
}

/// Remove `<prefix>/current` symlink and `<prefix>/.faber-current` marker if present.
fn remove_current_link(prefix: &Path) -> Result<(), UpdateError> {
    let link = toolchain::current_link_path(prefix);
    match fs::symlink_metadata(&link) {
        Ok(meta) if meta.file_type().is_symlink() => {
            fs::remove_file(&link)
                .map_err(|err| format!("cannot remove {}: {err}", link.display()))?;
            println!("removed {}", link.display());
        }
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(format!("cannot inspect {}: {err}", link.display()).into()),
    }
    drop(fs::remove_file(toolchain::current_marker_path(prefix)));
    Ok(())
}

#[cfg(test)]
#[path = "update_toolchain_test.rs"]
mod tests;
