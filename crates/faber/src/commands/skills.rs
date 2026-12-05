//! Embedded skill discovery and installation without a source checkout.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

include!(concat!(env!("OUT_DIR"), "/skills_embedded.rs"));

#[derive(clap::Args, Debug)]
pub struct SkillArgs {
    #[command(subcommand)]
    command: SkillCommand,
}

#[derive(clap::Subcommand, Debug)]
enum SkillCommand {
    /// List the embedded skills
    List,
    /// Print a skill's SKILL.md or one of its bundled files
    Read {
        name: String,
        #[arg(default_value = "SKILL.md")]
        file: String,
    },
    /// Install one skill or all skills into a skills directory
    ///
    /// canonical-faber also installs its faber and faberlang dependencies.
    Install {
        /// Skill name, or "all" for every skill
        name: String,
        /// Destination skills directory (each skill gets its own subdirectory)
        #[arg(long)]
        dest: PathBuf,
    },
}

fn skills() -> Vec<(&'static str, &'static str)> {
    EMBEDDED_SKILLS
        .iter()
        .filter_map(|(path, _, _)| {
            let dir = path.strip_suffix("/SKILL.md")?;
            Some((dir.rsplit('/').next()?, dir))
        })
        .collect()
}

fn skill_dir(name: &str) -> Result<&'static str, String> {
    skills()
        .into_iter()
        .find_map(|(n, path)| (n == name).then_some(path))
        .ok_or_else(|| format!("unknown skill: {name}"))
}

fn files_for(dir: &str) -> impl Iterator<Item = (&'static str, &'static [u8], bool)> + '_ {
    EMBEDDED_SKILLS
        .iter()
        .filter_map(move |(path, bytes, executable)| {
            let relative = path.strip_prefix(dir)?.strip_prefix('/')?;
            // A nested SKILL.md defines a separate skill, not a resource of its parent.
            let nested = skills().into_iter().any(|(_, other)| {
                other != dir
                    && other.starts_with(&format!("{dir}/"))
                    && path.starts_with(&format!("{other}/"))
            });
            (!nested).then_some((relative, *bytes, *executable))
        })
}

fn content(dir: &str, path: &str, bytes: &[u8]) -> Vec<u8> {
    if dir != "faber/canonical-faber" {
        return bytes.to_vec();
    }
    let text = String::from_utf8_lossy(bytes);
    if path == "SKILL.md" {
        text.replace("../../faberlang/", "../faberlang/")
            .replace("../SKILL.md", "../faber/SKILL.md")
            .replace("../references/", "../faber/references/")
            .into_bytes()
    } else if path == "references/patterns.md" {
        text.replace("../../references/", "../../faber/references/")
            .into_bytes()
    } else {
        bytes.to_vec()
    }
}

fn install(name: &str, dest: &Path) -> Result<(), String> {
    let selected: Vec<_> = if name == "all" {
        skills()
    } else if name == "canonical-faber" {
        skills()
            .into_iter()
            .filter(|(name, _)| ["faber", "faberlang", "canonical-faber"].contains(name))
            .collect()
    } else {
        vec![(name, skill_dir(name)?)]
    };
    // Refuse all conflicts before creating anything, including dangling symlinks.
    for (skill, _) in &selected {
        let path = dest.join(skill);
        if path.symlink_metadata().is_ok() {
            return Err(format!("destination already exists: {}", path.display()));
        }
    }
    std::fs::create_dir_all(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    for (skill, dir) in selected {
        let root = dest.join(skill);
        std::fs::create_dir(&root).map_err(|e| format!("{}: {e}", root.display()))?;
        for (relative, bytes, _executable) in files_for(dir) {
            let path = root.join(relative);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(&path, content(dir, relative, bytes))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            #[cfg(unix)]
            if _executable {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
        }
        println!("Installed {}", root.display());
    }
    Ok(())
}

pub fn run(args: SkillArgs) {
    let result = match args.command {
        SkillCommand::List => {
            for (name, _) in skills() {
                println!("{name}");
            }
            Ok(())
        }
        SkillCommand::Read { name, file } => skill_dir(&name).and_then(|dir| {
            let bytes = files_for(dir)
                .find_map(|(path, bytes, _)| (path == file).then_some(bytes))
                .ok_or_else(|| format!("unknown file in skill {name}: {file}"))?;
            io::stdout()
                .write_all(&content(dir, &file, bytes))
                .map_err(|e| e.to_string())
        }),
        SkillCommand::Install { name, dest } => install(&name, &dest),
    };
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
#[path = "skills_test.rs"]
mod tests;
