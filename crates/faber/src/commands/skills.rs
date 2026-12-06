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
    /// List the embedded skills with their descriptions
    List {
        /// Print structured metadata instead of a table
        #[arg(long)]
        json: bool,
    },
    /// Print a skill's SKILL.md or one of its bundled files
    Read {
        name: String,
        #[arg(default_value = "SKILL.md")]
        file: String,
    },
    /// Install one skill or all skills into a skills directory
    ///
    /// canonical-faber also installs its faber dependency.
    Install {
        /// Skill name, or "all" for every skill
        name: String,
        /// Destination skills directory (each skill gets its own subdirectory)
        #[arg(long)]
        dest: PathBuf,
    },
}

/// One embedded skill and the metadata read from its `SKILL.md` frontmatter.
#[derive(Debug, serde::Serialize)]
struct Skill {
    /// Frontmatter `name`, falling back to the skill directory name.
    name: String,
    /// Embedded directory the skill lives in; the lookup key.
    #[serde(skip)]
    dir: &'static str,
    /// Frontmatter `description`, empty when the skill has none.
    description: String,
    /// Relative paths of the files bundled with this skill.
    files: Vec<&'static str>,
    /// Total embedded bytes of this skill's files.
    bytes: usize,
}

/// Reads a string field from a `---`-delimited YAML header.
fn frontmatter_field(source: &str, key: &str) -> Option<String> {
    let mut lines = source.lines();
    if lines.next()?.trim_end() != "---" {
        return None;
    }
    let mut block = Vec::new();
    let mut closed = false;
    for line in lines {
        if line.trim_end() == "---" {
            closed = true;
            break;
        }
        block.push(line);
    }
    if !closed {
        return None;
    }
    let yaml: serde_yaml::Value = serde_yaml::from_str(&block.join("\n")).ok()?;
    yaml.get(key)?.as_str().map(str::to_owned)
}

/// Name and directory of each embedded skill, without scanning their files.
fn skill_dirs() -> Vec<(&'static str, &'static str)> {
    EMBEDDED_SKILLS
        .iter()
        .filter_map(|(path, _, _)| {
            let dir = path.strip_suffix("/SKILL.md")?;
            Some((dir.rsplit('/').next()?, dir))
        })
        .collect()
}

fn files_for(dir: &str) -> impl Iterator<Item = (&'static str, &'static [u8], bool)> + '_ {
    EMBEDDED_SKILLS
        .iter()
        .filter_map(move |(path, bytes, executable)| {
            let relative = path.strip_prefix(dir)?.strip_prefix('/')?;
            // A nested SKILL.md defines a separate skill, not a resource of its parent.
            let nested = skill_dirs().into_iter().any(|(_, other)| {
                other != dir
                    && other.starts_with(&format!("{dir}/"))
                    && path.starts_with(&format!("{other}/"))
            });
            (!nested).then_some((relative, *bytes, *executable))
        })
}

fn read_skill(dir: &'static str) -> Skill {
    let mut files = Vec::new();
    let mut bytes = 0;
    let mut source = "";
    for (path, content, _) in files_for(dir) {
        files.push(path);
        bytes += content.len();
        if path == "SKILL.md" {
            source = std::str::from_utf8(content).unwrap_or_default();
        }
    }
    let name = frontmatter_field(source, "name").unwrap_or_default();
    Skill {
        name: if name.is_empty() {
            dir.rsplit('/').next().unwrap_or(dir).to_string()
        } else {
            name
        },
        dir,
        description: frontmatter_field(source, "description").unwrap_or_default(),
        files,
        bytes,
    }
}

/// Every embedded skill, `faber` first and then domain skills alphabetically.
fn skills() -> Vec<Skill> {
    let mut skills: Vec<_> = skill_dirs()
        .into_iter()
        .map(|(_, dir)| read_skill(dir))
        .collect();
    skills.sort_by(|a, b| (a.name != "faber", &a.name).cmp(&(b.name != "faber", &b.name)));
    skills
}

#[cfg(test)]
pub(crate) fn embedded_skill_names() -> Vec<String> {
    skills().into_iter().map(|skill| skill.name).collect()
}

fn skill_dir(name: &str) -> Result<&'static str, String> {
    skills()
        .into_iter()
        .find_map(|skill| (skill.name == name || skill.dir == name).then_some(skill.dir))
        .ok_or_else(|| {
            let available: Vec<_> = skills().into_iter().map(|skill| skill.name).collect();
            format!(
                "unknown skill: {name}\navailable skills: {}",
                available.join(", ")
            )
        })
}

/// Resolves a requested file to an embedded resource of one skill.
///
/// An exact relative path wins, then a matching file name, then a bare stem, so
/// `references/idioms.md` can be read as `idioms`.
fn resolve_file(dir: &'static str, file: &str) -> Result<&'static [u8], String> {
    let files: Vec<_> = files_for(dir).collect();
    let stem = |path: &'static str| -> &'static str {
        let name = path.rsplit('/').next().unwrap_or(path);
        name.rsplit_once('.').map_or(name, |(stem, _)| stem)
    };
    files
        .iter()
        .find(|(path, _, _)| *path == file)
        .or_else(|| {
            files
                .iter()
                .find(|(path, _, _)| path.rsplit('/').next().is_some_and(|name| name == file))
        })
        .or_else(|| files.iter().find(|(path, _, _)| stem(path) == file))
        .map(|(_, bytes, _)| *bytes)
        .ok_or_else(|| {
            let available: Vec<_> = files.iter().map(|(path, _, _)| *path).collect();
            format!(
                "unknown file in skill {dir}: {file}\navailable files:\n{}",
                available
                    .iter()
                    .map(|path| format!("  {path}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        })
}

fn install(name: &str, dest: &Path) -> Result<(), String> {
    let selected: Vec<_> = if name == "all" {
        skill_dirs()
    } else if name == "canonical-faber" {
        vec![
            ("faber", skill_dir("faber")?),
            ("canonical-faber", skill_dir("canonical-faber")?),
        ]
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
            std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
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

fn render_list(skills: &[Skill], json: bool) -> Result<String, String> {
    if json {
        return serde_json::to_string_pretty(skills).map_err(|e| e.to_string());
    }
    let width = skills
        .iter()
        .map(|skill| skill.name.len())
        .max()
        .unwrap_or(0);
    Ok(skills
        .iter()
        .map(|skill| {
            if skill.description.is_empty() {
                skill.name.clone()
            } else {
                format!("{:width$}  {}", skill.name, skill.description)
            }
        })
        .collect::<Vec<_>>()
        .join("\n"))
}

fn list(json: bool) -> Result<(), String> {
    println!("{}", render_list(&skills(), json)?);
    Ok(())
}

pub fn run(args: SkillArgs) {
    let result = match args.command {
        SkillCommand::List { json } => list(json),
        SkillCommand::Read { name, file } => skill_dir(&name)
            .and_then(|dir| resolve_file(dir, &file))
            .and_then(|bytes| io::stdout().write_all(bytes).map_err(|e| e.to_string())),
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
