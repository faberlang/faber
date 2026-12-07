//! Managed links for explicitly selected local development plugins.
//!
//! These are live links, not screened or pinned package installations. A link can change after
//! installation; the user is explicitly trusting the local executable and its future edits.

use std::path::{Path, PathBuf};

#[derive(clap::Args, Debug)]
pub(crate) struct InstallArgs {
    /// Local source-library directory or GitHub package spec.
    spec: Option<String>,
    /// Replace a managed GitHub library of the same identity.
    #[arg(long)]
    force: bool,
    /// Select a declared member of a local workspace.
    #[arg(long)]
    member: Option<String>,
    /// Executable local development plugin, named faber-emit-NAME[.fab] or faber-lift-NAME[.fab].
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
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or("HOME is not set")?;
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
    Lifter,
}

impl Role {
    fn prefix(self) -> &'static str {
        match self {
            Self::Emitter => "faber-emit-",
            Self::Lifter => "faber-lift-",
        }
    }
    fn directory(self) -> &'static str {
        match self {
            Self::Emitter => "emitters",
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
    } else if let Some(name) = file.strip_prefix("faber-lift-") {
        (Role::Lifter, name)
    } else {
        return Err("link filename must start with faber-emit- or faber-lift-".into());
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
    let emitters = home.join(role.directory());
    std::fs::create_dir_all(&registry).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&emitters).map_err(|e| e.to_string())?;
    let file = format!("{}{name}", role.prefix());
    let record = registry.join(&file);
    let active = emitters.join(&file);
    // Refuse collisions before executing the candidate's capabilities command.
    for path in [&record, &active] {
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
    if let Err(e) = symlink(&record, &active) {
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
        } else {
            Role::Lifter
        };
        let file = format!("{prefix}{name}");
        let record = home.join("development-links").join(&file);
        let active = home.join(role.directory()).join(&file);
        let target =
            std::fs::read_link(&active).map_err(|e| format!("cannot read active link: {e}"))?;
        if target != record {
            return Err("active plugin no longer points to the managed link".into());
        }
        links.push((active, record));
    }
    for (active, record) in links {
        std::fs::remove_file(&active).map_err(|e| e.to_string())?;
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

pub(crate) fn install(args: InstallArgs) {
    report((|| {
        if let Some(spec) = args.spec {
            if args.link.is_some() {
                return Err("spec and --link cannot be combined".into());
            }
            let path = Path::new(&spec);
            if !path.is_dir() {
                if args.member.is_some() {
                    return Err("--member requires a local workspace path".into());
                }
                return faber_cli::package::github_install::resolve_and_install(&spec, |source| {
                    faber_cli::package::local_install::install_github_with_force(
                        &home()?,
                        source,
                        args.force,
                    )
                });
            }
            if args.force {
                return Err("--force is only supported for GitHub libraries".into());
            }
            return match args.member {
                Some(member) => {
                    faber_cli::package::local_install::install_workspace(&home()?, path, &member)
                }
                None => faber_cli::package::local_install::install(&home()?, path),
            };
        }
        if args.force {
            return Err("--force is only supported for GitHub libraries".into());
        }
        if args.member.is_some() {
            return Err("--member requires a workspace path".into());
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
        for (provider, name, version, source) in faber_cli::package::local_install::list(&home)? {
            let source = source.display().to_string();
            let origin = if source.starts_with("github:") {
                source
            } else {
                format!("local:{source}")
            };
            println!(
                "{name}\tlibrary:{provider}\t{version}\t{origin}\t{}",
                home.join("libraries").join(&provider).display()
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
        let libraries = faber_cli::package::local_install::list(&home)?;
        let selected_libs: Vec<_> = libraries
            .iter()
            .filter(|(provider, name, _, _)| {
                args.name
                    .as_ref()
                    .is_none_or(|n| n == provider || n == name)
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
        if args.name.is_some() && selected_libs.len() + selected_links.len() != 1 {
            return Err("name is missing or ambiguous".into());
        }
        for (provider, _, _, _) in selected_libs {
            faber_cli::package::local_install::update(&home, provider)?;
            println!("{provider}: updated");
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
        let libraries = faber_cli::package::local_install::list(&home)?;
        let selected: Vec<_> = libraries
            .iter()
            .filter(|(provider, name, _, _)| &args.name == provider || &args.name == name)
            .collect();
        let links = records(&home)?;
        let count = links
            .iter()
            .filter(|(name, prefix, _)| {
                args.name == *name || args.name == format!("{prefix}{name}")
            })
            .count();
        if selected.len() + count > 1 {
            return Err("name identifies more than one installation".into());
        }
        if let Some((provider, _, _, _)) = selected.first() {
            faber_cli::package::local_install::remove(&home, provider)
        } else {
            remove_link(&home, &args.name)
        }
    })());
}

#[cfg(test)]
#[path = "library_links_test.rs"]
mod tests;
