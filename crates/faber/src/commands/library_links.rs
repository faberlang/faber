//! Managed links for explicitly selected local development plugins.
//!
//! These are live links, not screened or pinned package installations. A link can change after
//! installation; the user is explicitly trusting the local executable and its future edits.

use std::path::{Path, PathBuf};

use faber_cli::package::{local_install, release_registry};

#[derive(clap::Args, Debug)]
pub(crate) struct InstallArgs {
    /// Local package directory, scoped `@owner/package[@ver]`, or GitHub package spec.
    spec: Option<String>,
    /// Replace a managed package of the same identity from the same source.
    #[arg(long)]
    force: bool,
    /// Approve Norma leaves beyond stdio and fs for executable packages (comma-separated).
    #[arg(long, value_name = "LEAVES", default_value = "")]
    allow_leaves: String,
    /// Install each role's prebuilt binary from TAG instead of compiling the source.
    /// Assets use the executable name (e.g. faber-emit-odin), with a .sha256 companion.
    #[arg(long, value_name = "TAG")]
    prebuilt: Option<String>,
    /// Select a declared member of a local workspace.
    #[arg(long)]
    member: Option<String>,
    /// Executable local development plugin, named faber-emit-NAME[.fab], faber-device-NAME, or faber-lift-NAME[.fab].
    #[arg(long)]
    link: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct UpdateArgs {
    /// Package or plugin name; omit to update all managed installations.
    name: Option<String>,
}

#[derive(clap::Args, Debug)]
pub(crate) struct RemoveArgs {
    /// Package or plugin name to remove.
    name: String,
}

fn home() -> Result<PathBuf, String> {
    let home =
        faber_cli::library::user_home_dir().ok_or("HOME (or USERPROFILE on Windows) is not set")?;
    if !home.is_absolute() {
        return Err("HOME must be an absolute path".into());
    }
    Ok(home.join(".faber"))
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Role {
    Emitter,
    Device,
    Lifter,
}

impl Role {
    fn prefix(self) -> &'static str {
        match self {
            Self::Emitter => "faber-emit-",
            Self::Device => "faber-device-",
            Self::Lifter => "faber-lift-",
        }
    }
    fn directory(self) -> &'static str {
        match self {
            Self::Emitter => "emitters",
            Self::Device => "devices",
            Self::Lifter => "lifters",
        }
    }
}

fn plugin_name(path: &Path) -> Result<(Role, &str), String> {
    let file = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("invalid plugin filename")?;
    let (role, name) = if let Some(name) = file.strip_prefix("faber-emit-") {
        (Role::Emitter, name)
    } else if let Some(name) = file.strip_prefix("faber-device-") {
        (Role::Device, name)
    } else if let Some(name) = file.strip_prefix("faber-lift-") {
        (Role::Lifter, name)
    } else {
        return Err(
            "link filename must start with faber-emit-, faber-device-, or faber-lift-".into(),
        );
    };
    let name = name.strip_suffix(".fab").unwrap_or(name);
    if !valid_name(name) {
        return Err("invalid plugin name".into());
    }
    if role == Role::Emitter
        && matches!(name, "clif" | "clif-jit" | "faber" | "hir" | "mir" | "kir")
    {
        return Err(format!("cannot shadow built-in target `{name}`"));
    }
    Ok((role, name))
}

#[cfg(unix)]
fn install_link(home: &Path, source: &Path) -> Result<(), String> {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let (role, name) = plugin_name(source)?;
    let source = source
        .canonicalize()
        .map_err(|e| format!("cannot resolve link source: {e}"))?;
    let meta = source.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.permissions().mode() & 0o111 == 0 {
        return Err("link source must be an executable regular file".into());
    }
    let registry = home.join("development-links");
    let use_versioned_override = role != Role::Lifter
        && (faber_cli::package::toolchain::current_link_path(home).exists()
            || faber_cli::package::toolchain::current_marker_path(home).is_file());
    let emitters = home.join(role.directory());
    std::fs::create_dir_all(&registry).map_err(|e| e.to_string())?;
    if !use_versioned_override {
        std::fs::create_dir_all(&emitters).map_err(|e| e.to_string())?;
    }
    let file = format!("{}{name}", role.prefix());
    let record = registry.join(&file);
    let active = emitters.join(&file);
    // Refuse collisions before executing the candidate's capabilities command.
    let check_paths: &[&Path] = if use_versioned_override {
        &[&record]
    } else {
        &[&record, &active]
    };
    for path in check_paths {
        match std::fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(format!(
                    "plugin destination already exists: {}",
                    path.display()
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot inspect {}: {e}", path.display())),
        }
    }
    if role == Role::Emitter {
        super::emitter_plugin::capabilities(&source, name).map_err(|e| e.to_string())?;
    }
    // symlink() is create-new: neither unmanaged files nor another installation are replaced.
    symlink(&source, &record).map_err(|e| format!("cannot register `{name}`: {e}"))?;
    if !use_versioned_override && let Err(e) = symlink(&record, &active) {
        if let Err(cleanup) = std::fs::remove_file(&record) {
            return Err(format!(
                "cannot activate `{name}`: {e}; cannot remove registration: {cleanup}"
            ));
        }
        return Err(format!("cannot activate `{name}`: {e}"));
    }
    Ok(())
}

#[cfg(not(unix))]
fn install_link(_home: &Path, _source: &Path) -> Result<(), String> {
    Err("development links are only supported on Unix".into())
}

fn records(home: &Path) -> Result<Vec<(String, String, PathBuf)>, String> {
    let registry = home.join("development-links");
    let entries = match std::fs::read_dir(&registry) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.to_string()),
    };
    let mut result = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if !entry.file_type().map_err(|e| e.to_string())?.is_symlink() {
            continue;
        }
        let Ok((role, name)) = plugin_name(&path) else {
            continue;
        };
        if entry.file_name() != std::ffi::OsStr::new(&format!("{}{name}", role.prefix())) {
            continue;
        }
        result.push((
            name.to_string(),
            role.prefix().to_string(),
            std::fs::read_link(&path).map_err(|e| e.to_string())?,
        ));
    }
    result.sort();
    Ok(result)
}

fn remove_link(home: &Path, name: &str) -> Result<(), String> {
    if !valid_name(name) {
        return Err("invalid plugin name".into());
    }
    let matches: Vec<_> = records(home)?
        .into_iter()
        .filter(|(n, prefix, _)| n == name || format!("{prefix}{n}") == name)
        .collect();
    if matches.is_empty() {
        return Err("no such managed development link".into());
    }
    if matches.len() > 1 {
        return Err(
            "name identifies more than one link; use faber-emit-NAME or faber-lift-NAME".into(),
        );
    }
    // Validate every active link before removing any of them.
    let mut links = Vec::new();
    for (name, prefix, _) in matches {
        let role = if prefix == Role::Emitter.prefix() {
            Role::Emitter
        } else if prefix == Role::Device.prefix() {
            Role::Device
        } else {
            Role::Lifter
        };
        let file = format!("{prefix}{name}");
        let record = home.join("development-links").join(&file);
        let active = home.join(role.directory()).join(&file);
        let remove_active = match std::fs::symlink_metadata(&active) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(format!("cannot inspect active link: {e}")),
            Ok(_) => {
                let target = std::fs::read_link(&active)
                    .map_err(|e| format!("cannot read active link: {e}"))?;
                if target != record {
                    return Err("active plugin no longer points to the managed link".into());
                }
                true
            }
        };
        links.push((remove_active.then_some(active), record));
    }
    for (active, record) in links {
        if let Some(active) = active {
            std::fs::remove_file(&active).map_err(|e| e.to_string())?;
        }
        std::fs::remove_file(&record).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn report(result: Result<(), String>) {
    if let Err(error) = result {
        eprintln!("faber library: {error}");
        std::process::exit(1);
    }
}

fn options(
    force: bool,
    allow_leaves: &str,
    build: local_install::Build,
) -> Result<local_install::Options, String> {
    Ok(local_install::Options {
        force,
        allow_leaves: faber_cli::package::leaf_screen::parse_allow(allow_leaves)?,
        build,
        // The command layer applies the full descriptor check the dispatcher uses.
        verify: Some(Box::new(|binary, target| {
            super::emitter_plugin::capabilities(binary, target)
                .map(|_| ())
                .map_err(|e| e.to_string())
        })),
    })
}

/// Each role a package serves, with the emitter target or lifter language it provides.
fn roles(package: &faber_cli::package::local_install::Listed) -> String {
    let mut roles = Vec::new();
    for role in &package.roles {
        let identity = match role.as_str() {
            "emitter" => package.emitter.as_deref(),
            "lifter" => package.lifter.as_deref(),
            _ => None,
        };
        roles.push(match identity {
            Some(identity) => format!("{role}:{identity}"),
            None => role.clone(),
        });
    }
    roles.join(",")
}

/// Format the role column for a scoped release-installed package.
fn release_role(receipt: &release_registry::ReleaseReceipt) -> String {
    match receipt.role {
        release_registry::PackageRole::Emitter => match receipt.target.as_deref() {
            Some(target) => format!("emitter:{target}"),
            None => "emitter".to_owned(),
        },
        release_registry::PackageRole::Device => match receipt.target.as_deref() {
            Some(target) => format!("device:{target}"),
            None => "device".to_owned(),
        },
        release_registry::PackageRole::Library => match receipt.provider.as_deref() {
            Some(provider) => format!("library:{provider}"),
            None => "library".to_owned(),
        },
    }
}

/// Full dispatcher capabilities verifier shared by `install` and `update` for scoped emitters.
fn verify_emitter_plugin(binary: &Path, target: &str) -> Result<(), String> {
    let caps =
        super::emitter_plugin::capabilities(binary, target).map_err(|err| err.to_string())?;
    let compat = release_registry::FaberCompatibility::current()?;
    for request in &caps.input_tiers {
        if request.tier.spelling() == "air" {
            compat.check_schema("air", request.schema_version)?;
        }
    }
    Ok(())
}

pub(crate) fn install(args: InstallArgs) {
    report((|| {
        if let Some(spec) = args.spec {
            if args.link.is_some() {
                return Err("spec and --link cannot be combined".into());
            }
            if release_registry::ScopedSpec::is_scoped(&spec) {
                if args.member.is_some() {
                    return Err("--member requires a local workspace path".into());
                }
                if args.prebuilt.is_some() {
                    return Err(
                        "--prebuilt is not used with scoped @owner/package installs; release artifacts are resolved automatically"
                            .into(),
                    );
                }
                let scoped = release_registry::ScopedSpec::parse(&spec)?;
                let compat = release_registry::FaberCompatibility::current()?;
                let home_dir = home()?;
                let active_tc = faber_cli::package::toolchain::active_toolchain_dir(
                    &home_dir,
                    std::env::current_exe().ok().as_deref(),
                );
                let mut transport = release_registry::LiveTransport::new();
                let install_options = release_registry::InstallOptions {
                    force: args.force,
                    host_triple: None,
                    base_url: None,
                };
                let outcome = match active_tc.as_deref() {
                    Some(tc_dir) => release_registry::install_scoped_in_toolchain(
                        &home_dir,
                        tc_dir,
                        &scoped,
                        &compat,
                        &install_options,
                        &mut transport,
                        &verify_emitter_plugin,
                    )?,
                    None => release_registry::install_scoped(
                        &home_dir,
                        &scoped,
                        &compat,
                        &install_options,
                        &mut transport,
                        &verify_emitter_plugin,
                    )?,
                };
                return match outcome {
                    release_registry::ScopedInstallOutcome::Installed(summary) => {
                        println!(
                            "installed {} {} -> {}",
                            summary.package,
                            summary.version,
                            summary.active_path.display()
                        );
                        Ok(())
                    }
                    release_registry::ScopedInstallOutcome::FallbackToSource(github_spec) => {
                        faber_cli::package::local_install::install_github_using_with(
                            &home_dir,
                            &github_spec,
                            options(
                                args.force,
                                &args.allow_leaves,
                                local_install::Build::Compile,
                            )?,
                            faber_cli::package::github_install::request,
                        )
                    }
                };
            }
            if let Some(tag) = &args.prebuilt {
                if tag.is_empty() {
                    return Err("--prebuilt requires a release tag".into());
                }
            }
            let path = Path::new(&spec);
            if !path.is_dir() {
                if args.member.is_some() {
                    return Err("--member requires a local workspace path".into());
                }
                let (force, allow_leaves, tag) =
                    (args.force, args.allow_leaves.clone(), args.prebuilt.clone());
                return faber_cli::package::github_install::resolve_and_install(&spec, |source| {
                    let build = match &tag {
                        None => local_install::Build::Compile,
                        Some(tag) => local_install::Build::Prebuilt { tag: tag.clone() },
                    };
                    faber_cli::package::local_install::install_github_using_with(
                        &home()?,
                        source,
                        options(force, &allow_leaves, build)?,
                        faber_cli::package::github_install::request,
                    )
                });
            }
            if args.force || args.prebuilt.is_some() {
                return Err("--force and --prebuilt are only supported for GitHub packages".into());
            }
            return match args.member {
                Some(member) => faber_cli::package::local_install::install_workspace_with(
                    &home()?,
                    path,
                    &member,
                    options(false, &args.allow_leaves, local_install::Build::Compile)?,
                ),
                None => faber_cli::package::local_install::install_with(
                    &home()?,
                    path,
                    options(false, &args.allow_leaves, local_install::Build::Compile)?,
                ),
            };
        }
        if args.force || args.prebuilt.is_some() {
            return Err("--force and --prebuilt are only supported for GitHub packages".into());
        }
        if args.member.is_some() {
            return Err("--member requires a local workspace path".into());
        }
        let path = args
            .link
            .ok_or("install requires a package path or --link PATH")?;
        eprintln!(
            "warning: a development link trusts executable local code and future edits; effects are not screened"
        );
        install_link(&home()?, &path)
    })());
}

pub(crate) fn list() {
    report((|| {
        let home = home()?;
        for package in faber_cli::package::local_install::list(&home)? {
            let source = package.source.display().to_string();
            let origin = if source.starts_with("github:") {
                source
            } else {
                format!("local:{source}")
            };
            println!(
                "{}\t{}\t{}\t{}\troles={}\tleaves={}\t{}",
                package.key,
                package.name,
                package.version,
                origin,
                roles(&package),
                package.leaves.join(","),
                package.path.display()
            );
        }
        let active_tc = faber_cli::package::toolchain::active_toolchain_dir(
            &home,
            std::env::current_exe().ok().as_deref(),
        );
        for receipt in release_registry::list_installed(&home)? {
            let active = active_tc
                .as_deref()
                .and_then(|tc_dir| receipt.active_path(tc_dir))
                .filter(|path| std::fs::symlink_metadata(path).is_ok())
                .or_else(|| receipt.active_path(&home))
                .map_or_else(|| "-".to_owned(), |path| path.display().to_string());
            println!(
                "{}\t{}\t{}\trelease:{}@{}\troles={}\tfaber={}\t{}",
                receipt.package,
                receipt.component,
                receipt.active_version,
                receipt.release_repo,
                receipt.tag,
                release_role(&receipt),
                receipt.faber,
                active
            );
        }
        for (name, prefix, source) in records(&home)? {
            println!("{name}\t{prefix}\tdevelopment link\t{}", source.display());
        }
        Ok(())
    })());
}

pub(crate) fn update(args: UpdateArgs) {
    report((|| {
        let home = home()?;
        let links = records(&home)?;
        let packages = faber_cli::package::local_install::list(&home)?;
        let releases = release_registry::list_installed(&home)?;
        let selected: Vec<_> = packages
            .iter()
            .filter(|package| {
                args.name
                    .as_ref()
                    .is_none_or(|n| n == &package.key || n == &package.name)
            })
            .collect();
        let selected_releases: Vec<_> = releases
            .iter()
            .filter(|receipt| {
                args.name
                    .as_ref()
                    .is_none_or(|n| receipt.matches_selector(n))
            })
            .collect();
        let selected_links: Vec<_> = links
            .iter()
            .filter(|(name, prefix, _)| {
                args.name
                    .as_ref()
                    .is_none_or(|n| n == name || n == &format!("{prefix}{name}"))
            })
            .collect();
        if args.name.is_some()
            && selected.len() + selected_releases.len() + selected_links.len() != 1
        {
            return Err("name is missing or ambiguous".into());
        }
        for package in selected {
            // Updates meet the same capabilities check as installations.
            faber_cli::package::local_install::update_with(
                &home,
                &package.key,
                options(false, "", local_install::Build::Compile)?,
            )?;
            println!("{}: updated", package.key);
        }
        if !selected_releases.is_empty() {
            let compat = release_registry::FaberCompatibility::current()?;
            let mut transport = release_registry::LiveTransport::new();
            let install_options = release_registry::InstallOptions::default();
            let active_tc = faber_cli::package::toolchain::active_toolchain_dir(
                &home,
                std::env::current_exe().ok().as_deref(),
            );
            for receipt in selected_releases {
                let summary = match active_tc.as_deref() {
                    Some(tc_dir) => release_registry::update_scoped_in_toolchain(
                        &home,
                        tc_dir,
                        &receipt.package,
                        &compat,
                        &install_options,
                        &mut transport,
                        &verify_emitter_plugin,
                    )?,
                    None => release_registry::update_scoped(
                        &home,
                        &receipt.package,
                        &compat,
                        &install_options,
                        &mut transport,
                        &verify_emitter_plugin,
                    )?,
                };
                if summary.previous_version.as_deref() == Some(summary.version.as_str()) {
                    println!("{}: up to date ({})", summary.package, summary.version);
                } else {
                    println!(
                        "{}: updated ({} -> {})",
                        summary.package,
                        summary.previous_version.as_deref().unwrap_or("none"),
                        summary.version
                    );
                }
            }
        }
        for (name, prefix, source) in selected_links {
            if prefix == Role::Emitter.prefix() {
                super::emitter_plugin::capabilities(source, name).map_err(|e| e.to_string())?;
            } else if !source.is_file() {
                return Err(format!("lifter source is missing: {}", source.display()));
            }
            println!("{name}: live link, no update needed");
        }
        Ok(())
    })());
}

pub(crate) fn remove(args: RemoveArgs) {
    report((|| {
        let home = home()?;
        let packages = faber_cli::package::local_install::list(&home)?;
        let selected: Vec<_> = packages
            .iter()
            .filter(|package| args.name == package.key || args.name == package.name)
            .collect();
        let selected_releases = release_registry::find_matching_receipts(&home, &args.name)?;
        let links = records(&home)?;
        let count = links
            .iter()
            .filter(|(name, prefix, _)| {
                args.name == *name || args.name == format!("{prefix}{name}")
            })
            .count();
        if selected.len() + selected_releases.len() + count > 1 {
            return Err("name identifies more than one installation".into());
        }
        if let Some(package) = selected.first() {
            faber_cli::package::local_install::remove(&home, &package.key)
        } else if let Some(receipt) = selected_releases.first() {
            let active_tc = faber_cli::package::toolchain::active_toolchain_dir(
                &home,
                std::env::current_exe().ok().as_deref(),
            );
            match active_tc.as_deref() {
                Some(tc_dir) => {
                    release_registry::remove_scoped_in_toolchain(&home, tc_dir, &receipt.package)
                }
                None => release_registry::remove_scoped(&home, &receipt.package),
            }
        } else {
            remove_link(&home, &args.name)
        }
    })());
}

#[cfg(test)]
#[path = "library_links_test.rs"]
mod tests;
