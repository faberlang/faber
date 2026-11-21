//! Corpus-wide equivalence gate for the kernel declaration head (operator
//! ruling 2026-10-30): every `.fab` file under `corpus/` (including product,
//! simulations and, in the device build, acceptance exempla) that authors a kernel with the
//! `@ kernel` / `@ nucleum` annotation is rewritten to the head form
//! (`kernel name(…) [mode] …`), and both forms must agree:
//!
//! 1. `faber check --no-diagnostics` exits with the same status and the same
//!    `CODE:issue` identity multiset (locations shift by the removed
//!    annotation line, identities must not);
//! 2. for single-file cases, where the annotation form formats, each form
//!    formats and survives its own formatter — the formatter preserves the
//!    authored head, never normalizes it — and the explicit
//!    `--normalize-kernel-heads` pass over the annotation form is
//!    byte-identical to the head form's formatted document;
//! 3. the formatted documents check identically.
//!
//! The fixture tests below pin the surface behaviors themselves: keyword-head
//! preservation, annotation-head preservation, explicit normalization
//! (tiers, fragments, methods, stacked annotations), per-target emit parity,
//! and convert round trips in every locale.
//!
//! Standalone files are checked in file mode; package members are checked by
//! copying the whole package and rewriting the copies in place, so relative
//! imports resolve in both runs.
//!
//! Identity assertions never match rendered prose.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

const FAMILY_WORDS: [&str; 2] = ["kernel", "nucleum"];
const MODE_WORDS: [&str; 5] = ["relaxed", "unsafe", "laxus", "intutus", "fragment"];
const FN_HEAD_WORDS: [&str; 2] = ["fn", "functio"];
const MODIFIER_WORDS: [&str; 12] = [
    "errata",
    "errors",
    "exitus",
    "exit",
    "immutata",
    "readonly",
    "iacit",
    "throws",
    "optiones",
    "options",
    "argumenta",
    "args",
];
const MODIFIERS_WITH_ARGUMENT: [&str; 8] = [
    "errata",
    "errors",
    "exitus",
    "exit",
    "optiones",
    "options",
    "argumenta",
    "args",
];

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.stdin(std::process::Stdio::null());
    command
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// One annotation-form kernel site.
struct KernelSite {
    marker_line: usize,
    family_word: String,
    mode: Option<String>,
}

enum Rewrite {
    /// The file carries no annotation-form kernel site.
    NoSite,
    /// The file carries a site this rewriter refuses (its own diagnostics
    /// exempla: an unknown or doubled tier word, a lane binding, a tier on a
    /// non-function declaration, …).
    Refused,
    /// The rewritten source and the number of sites rewritten.
    Done { source: String, sites: usize },
}

/// Classify one annotation line as a kernel marker line.
fn marker_on_line(trimmed: &str) -> Option<Result<(String, Option<String>), ()>> {
    let rest = trimmed.strip_prefix('@')?.trim_start();
    let family = FAMILY_WORDS.iter().find(|word| {
        rest.starts_with(*word)
            && !rest[(*word).len()..]
                .chars()
                .next()
                .is_some_and(is_word_char)
    })?;
    let tail = rest[family.len()..].trim_start();
    if tail.is_empty() {
        return Some(Ok(((*family).to_owned(), None)));
    }
    if tail.starts_with('#') {
        // A trailing comment rides the annotation line; keep the site
        // untouched rather than guess where the comment belongs.
        return Some(Err(()));
    }
    if let Some(braced) = tail.strip_prefix('{') {
        let Some(body_end) = braced.find('}') else {
            return Some(Err(()));
        };
        let mode = match braced[..body_end].trim() {
            "" => None,
            "fragment = verum" | "fragment = true" => Some("fragment".to_owned()),
            "fragment = falsum" | "fragment = false" => None,
            _ => return Some(Err(())),
        };
        let after = braced[body_end + 1..].trim();
        if !after.is_empty() && !after.starts_with('#') {
            return Some(Err(()));
        }
        return Some(Ok(((*family).to_owned(), mode)));
    }
    let word_len = tail
        .find(|ch: char| !is_word_char(ch))
        .unwrap_or(tail.len());
    let word = &tail[..word_len];
    let after = tail[word_len..].trim_start();
    if !after.is_empty() && !after.starts_with('#') {
        return Some(Err(()));
    }
    if MODE_WORDS.contains(&word) {
        return Some(Ok(((*family).to_owned(), Some(word.to_owned()))));
    }
    Some(Err(()))
}

/// The line index of the `fn`/`functio` head the marker at `marker_line`
/// annotates, walking past stacked annotations and comments.
fn head_line_of(lines: &[&str], marker_line: usize) -> Option<usize> {
    let mut k = marker_line + 1;
    loop {
        let line = *lines.get(k)?;
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('@') {
            k += 1;
            continue;
        }
        break;
    }
    let head = lines[k].trim_start();
    let is_head = FN_HEAD_WORDS.iter().any(|word| {
        head.starts_with(word)
            && !head[(*word).len()..]
                .chars()
                .next()
                .is_some_and(is_word_char)
    });
    is_head.then_some(k)
}

/// Rewrite every annotation-form kernel site of `source` into the head form.
fn rewrite_kernel_annotations(source: &str) -> Rewrite {
    let lines: Vec<&str> = source.lines().collect();
    let mut sites: Vec<KernelSite> = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with('@') {
            continue;
        }
        match marker_on_line(trimmed) {
            None => continue,
            Some(Err(())) => return Rewrite::Refused,
            Some(Ok((family_word, mode))) => sites.push(KernelSite {
                marker_line: index,
                family_word,
                mode,
            }),
        }
    }
    if sites.is_empty() {
        return Rewrite::NoSite;
    }

    // Head line -> (family word, mode): the site's marker claims it.
    let mut heads: BTreeMap<usize, (String, Option<String>)> = BTreeMap::new();
    for site in &sites {
        let Some(head) = head_line_of(&lines, site.marker_line) else {
            return Rewrite::Refused;
        };
        // `@ ad` is a function-only declaration annotation: after converting the function to a
        // keyword head, the parser correctly refuses the old annotation stack before analysis.
        // Keep this semantic-negative exemplum on the annotation side rather than manufacture a
        // different language construct in the equivalence gate.
        if lines[site.marker_line + 1..head]
            .iter()
            .any(|line| line.trim_start().starts_with("@ ad "))
        {
            return Rewrite::Refused;
        }
        if heads
            .insert(head, (site.family_word.clone(), site.mode.clone()))
            .is_some()
        {
            return Rewrite::Refused;
        }
    }

    let line_start =
        |line: usize| -> usize { lines[..line].iter().map(|line| line.len() + 1).sum() };

    // Edits: the head word swap, and the mode word in its signature slot.
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for (&head, (family, mode)) in &heads {
        let head_line_text = lines[head];
        let indent = head_line_text.len() - head_line_text.trim_start().len();
        let head_start = line_start(head) + indent;
        let head_len = FN_HEAD_WORDS
            .iter()
            .find_map(|word| source[head_start..].starts_with(word).then(|| word.len()))
            .expect("head word");
        edits.push((head_start, head_start + head_len, family.clone()));
        if let Some(mode) = mode {
            let Some(insert_at) = mode_insert_offset(source, &lines, head) else {
                return Rewrite::Refused;
            };
            edits.push((insert_at, insert_at, format!(" {mode}")));
        }
    }

    // Apply the edits back-to-front; none of them touches a newline.
    edits.sort_by(|left, right| right.0.cmp(&left.0));
    let mut text = source.to_owned();
    for (start, end, replacement) in edits {
        text.replace_range(start..end, &replacement);
    }

    // Drop the marker lines: the edits left every line index unchanged.
    let mut dropped: Vec<usize> = sites.iter().map(|site| site.marker_line).collect();
    dropped.sort_unstable();
    let mut drop_next = dropped.iter().copied().peekable();
    let mut out = String::with_capacity(source.len());
    let mut first = true;
    for (index, line) in text.lines().enumerate() {
        if drop_next.peek().is_some_and(|drop| *drop == index) {
            drop_next.next();
            continue;
        }
        if !first {
            out.push('\n');
        }
        out.push_str(line);
        first = false;
    }
    if source.ends_with('\n') {
        out.push('\n');
    }
    Rewrite::Done {
        source: out,
        sites: sites.len(),
    }
}

/// Offset of the mode slot: just past the parameter list and its modifier
/// run, per the head grammar `")" func_modifier* kernel_mode?`.
fn mode_insert_offset(source: &str, lines: &[&str], head: usize) -> Option<usize> {
    let head_line_text = lines[head];
    let indent = head_line_text.len() - head_line_text.trim_start().len();
    let mut offset = lines[..head]
        .iter()
        .map(|line| line.len() + 1)
        .sum::<usize>()
        + indent;
    let mut rest = &source[offset..];
    let head_len = FN_HEAD_WORDS
        .iter()
        .find_map(|word| rest.starts_with(word).then(|| word.len()))?;
    rest = &rest[head_len..];
    offset += head_len;
    let skip_ws = |rest: &mut &str, offset: &mut usize| {
        let skipped = rest.len() - rest.trim_start().len();
        *rest = &rest[skipped..];
        *offset += skipped;
    };
    skip_ws(&mut rest, &mut offset);
    // The declaration name.
    let name_len = rest
        .find(|ch: char| !is_word_char(ch))
        .unwrap_or(rest.len());
    rest = &rest[name_len..];
    offset += name_len;
    skip_ws(&mut rest, &mut offset);
    // Optional generic parameter list.
    if rest.starts_with('<')
        && let Some(close) = balanced(rest, '<', '>')
    {
        rest = &rest[close..];
        offset += close;
        skip_ws(&mut rest, &mut offset);
    }
    if !rest.starts_with('(') {
        return None;
    }
    let close = balanced(rest, '(', ')')?;
    rest = &rest[close..];
    offset += close;
    // The modifier run stays on the parameter list's own line.
    loop {
        let same_line = rest.split('\n').next().unwrap_or("");
        let trimmed = same_line.trim_start();
        if trimmed.is_empty() {
            break;
        }
        let word_len = trimmed
            .find(|ch: char| !is_word_char(ch))
            .unwrap_or(trimmed.len());
        let word = &trimmed[..word_len];
        if !MODIFIER_WORDS.contains(&word) {
            break;
        }
        let consumed = same_line.len() - trimmed.len() + word_len;
        rest = &rest[consumed..];
        offset += consumed;
        if MODIFIERS_WITH_ARGUMENT.contains(&word) {
            skip_ws(&mut rest, &mut offset);
            let arg_line = rest.split('\n').next().unwrap_or("");
            if !arg_line.trim().is_empty() {
                let arg_len = arg_line
                    .find(|ch: char| !is_word_char(ch))
                    .unwrap_or(arg_line.len());
                rest = &rest[arg_len..];
                offset += arg_len;
            }
        }
    }
    Some(offset)
}

/// Length of the span from `open` to its balanced `close` (inclusive).
fn balanced(text: &str, open: char, close: char) -> Option<usize> {
    let mut depth = 0isize;
    for (index, ch) in text.char_indices() {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(index + ch.len_utf8());
            }
        }
    }
    None
}

fn collect_fab_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<_> = entries
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .collect();
    entries.sort();
    for path in entries {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if path.is_dir() {
            if name == ".git" || name == "node_modules" || name == "target" {
                continue;
            }
            collect_fab_files(&path, out);
        } else if name.ends_with(".fab") {
            out.push(path);
        }
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The nearest ancestor directory holding a `faber.toml`.
fn package_root(path: &Path) -> Option<PathBuf> {
    let mut dir = path.parent();
    while let Some(current) = dir {
        if current.join("faber.toml").is_file() {
            return Some(current.to_path_buf());
        }
        dir = current.parent();
    }
    None
}

/// `faber check --no-diagnostics` identity: exit status plus the sorted
/// multiset of `CODE:issue` labels from the compact rows.
fn check_identity(path: &Path) -> (Option<i32>, Vec<String>) {
    let output = faber()
        .arg("check")
        .arg("--no-diagnostics")
        .arg(path)
        .output()
        .expect("run faber check");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let mut labels: Vec<String> = Vec::new();
    for line in text.lines() {
        let Some(open) = line.find('[') else {
            continue;
        };
        let Some(close) = line[open..].find(']').map(|index| open + index) else {
            continue;
        };
        labels.push(line[open + 1..close].to_owned());
    }
    labels.sort();
    (output.status.code(), labels)
}

fn format_document(path: &Path) -> Result<String, Option<i32>> {
    let output = faber()
        .arg("format")
        .arg("--stdout")
        .arg(path)
        .output()
        .expect("run faber format");
    if !output.status.success() {
        return Err(output.status.code());
    }
    Ok(String::from_utf8(output.stdout).expect("utf8 stdout"))
}

/// `faber format --stdout [--normalize-kernel-heads]` on one path.
fn format_document_normalized(path: &Path) -> Result<String, Option<i32>> {
    let output = faber()
        .arg("format")
        .arg("--stdout")
        .arg("--normalize-kernel-heads")
        .arg(path)
        .output()
        .expect("run faber format --normalize-kernel-heads");
    if !output.status.success() {
        return Err(output.status.code());
    }
    Ok(String::from_utf8(output.stdout).expect("utf8 stdout"))
}

/// Annotation-form kernel sites: lines whose first word is the kernel marker
/// with any tier or braced tail (`@ kernel`, `@ nucleum laxus`, …). The en
/// and la packs spell every corpus kernel site with one of these two words.
fn kernel_marker_lines(source: &str) -> usize {
    source
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix('@') else {
                return false;
            };
            let rest = rest.trim_start();
            FAMILY_WORDS.iter().any(|word| {
                rest.starts_with(word)
                    && !rest[word.len()..].chars().next().is_some_and(is_word_char)
            })
        })
        .count()
}

/// Keyword-form kernel declaration heads: lines that open with the kernel
/// word followed by a declaration name (`kernel saxpy(…)`, …).
fn kernel_head_lines(source: &str) -> usize {
    source
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            FAMILY_WORDS.iter().any(|word| {
                trimmed.starts_with(word)
                    && trimmed[word.len()..]
                        .chars()
                        .next()
                        .is_some_and(char::is_whitespace)
                    && trimmed[word.len()..]
                        .trim_start()
                        .chars()
                        .next()
                        .is_some_and(is_word_char)
            })
        })
        .count()
}

/// A single-file case: check identity parity, and — where the annotation
/// form formats — source-form preservation in both spellings plus the
/// explicit normalization witness. Both forms live at the same file name in
/// sibling directories so no output names a path.
fn single_file_equivalence(label: &str, original: &str, rewritten: &str) -> Result<(), String> {
    let original_dir = TempDir::new("faber-kernel-head", "annotation");
    let head_dir = TempDir::new("faber-kernel-head", "head");
    let original_path = original_dir.join("case.fab");
    let head_path = head_dir.join("case.fab");
    fs::write(&original_path, original).map_err(|err| err.to_string())?;
    fs::write(&head_path, rewritten).map_err(|err| err.to_string())?;

    let (original_status, original_ids) = check_identity(&original_path);
    let (head_status, head_ids) = check_identity(&head_path);
    if original_status != head_status {
        return Err(format!(
            "{label}: check exit status {original_status:?} vs {head_status:?}"
        ));
    }
    if original_ids != head_ids {
        return Err(format!(
            "{label}: check identities {original_ids:?} vs {head_ids:?}"
        ));
    }

    // The rewrite converted every annotation site: the head document carries
    // no marker line and one more keyword head per converted site.
    let original_markers = kernel_marker_lines(original);
    let original_heads = kernel_head_lines(original);
    let (head_markers, head_heads) = (kernel_marker_lines(rewritten), kernel_head_lines(rewritten));
    if head_markers != 0 || head_heads != original_markers + original_heads {
        return Err(format!(
            "{label}: rewrite census {head_markers} markers / {head_heads} heads, \
             expected 0 / {}",
            original_markers + original_heads
        ));
    }

    // Where the annotation form fails to format (its own negative exempla),
    // there is no formatted document to compare.
    let Ok(formatted_annotation) = format_document(&original_path) else {
        return Ok(());
    };
    let formatted_head = format_document(&head_path)
        .map_err(|code| format!("{label}: head form must format (exit {code:?})"))?;
    let normalized = format_document_normalized(&original_path)
        .map_err(|code| format!("{label}: normalization must format (exit {code:?})"))?;

    // Source-form preservation: each spelling survives its own formatter
    // byte-for-byte, and the annotation spelling keeps every marker line —
    // ordinary formatting never normalizes.
    let annotation_round = formatted_dir_document(&original_dir, &formatted_annotation)?;
    if annotation_round != formatted_annotation {
        return Err(format!(
            "{label}: the annotation head does not survive formatting\n--- first ---\n\
             {formatted_annotation}--- again ---\n{annotation_round}"
        ));
    }
    let head_round = formatted_dir_document(&head_dir, &formatted_head)?;
    if head_round != formatted_head {
        return Err(format!(
            "{label}: the keyword head does not survive formatting\n--- first ---\n\
             {formatted_head}--- again ---\n{head_round}"
        ));
    }
    if kernel_marker_lines(&formatted_annotation) != original_markers
        || kernel_head_lines(&formatted_annotation) != original_heads
    {
        return Err(format!(
            "{label}: formatted annotation form lost its spelling census \
             ({} markers / {} heads, expected {original_markers} / {original_heads})",
            kernel_marker_lines(&formatted_annotation),
            kernel_head_lines(&formatted_annotation)
        ));
    }
    if kernel_marker_lines(&formatted_head) != 0
        || kernel_head_lines(&formatted_head) != original_markers + original_heads
    {
        return Err(format!(
            "{label}: formatted keyword form lost its spelling census"
        ));
    }

    // Explicit normalization: the annotation form passed through
    // `--normalize-kernel-heads` is byte-identical to the keyword form's own
    // formatted document — one canonical text per kernel shape.
    if normalized != formatted_head {
        return Err(format!(
            "{label}: normalized annotation form differs from the keyword form\n\
             --- normalized ---\n{normalized}--- keyword ---\n{formatted_head}"
        ));
    }

    // The formatted documents check identically: layout differs, semantics
    // do not.
    let annotation_doc = original_dir.join("formatted.fab");
    let head_doc = head_dir.join("formatted.fab");
    fs::write(&annotation_doc, &formatted_annotation).map_err(|err| err.to_string())?;
    fs::write(&head_doc, &formatted_head).map_err(|err| err.to_string())?;
    let (annotation_status, annotation_ids) = check_identity(&annotation_doc);
    let (head_doc_status, head_doc_ids) = check_identity(&head_doc);
    if annotation_status != head_doc_status || annotation_ids != head_doc_ids {
        return Err(format!(
            "{label}: formatted documents check differently \
             ({annotation_status:?}/{annotation_ids:?} vs \
             {head_doc_status:?}/{head_doc_ids:?})"
        ));
    }
    Ok(())
}

/// Format one document text: written beside `dir` so package-free files keep
/// their shape. The round document must format (preservation runs only where
/// the first pass already produced canonical output).
fn formatted_dir_document(dir: &TempDir, formatted: &str) -> Result<String, String> {
    let path = dir.join("round.fab");
    fs::write(&path, formatted).map_err(|err| err.to_string())?;
    format_document(&path).map_err(|code| format!("formatted document must format (exit {code:?})"))
}

/// Copy the package tree (sources, manifests and goldens only) into `to`.
fn copy_package(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            if ["node_modules", "target", ".git"].contains(&name) {
                continue;
            }
            copy_package(&path, &to.join(name))?;
        } else if ["fab", "toml", "expected", "json"]
            .iter()
            .any(|extension| name.ends_with(extension))
        {
            fs::copy(&path, to.join(name))?;
        }
    }
    Ok(())
}

/// A package case: copy the tree, check it, rewrite the copies in place,
/// check again, and compare identities. Relative imports resolve the same
/// way in both runs because the paths never move.
fn package_equivalence(root: &Path, sources: &[(PathBuf, String, String)]) -> Result<(), String> {
    let label = root.display().to_string();
    let temp = TempDir::new("faber-kernel-head", "package");
    let copy_root = temp.join("pkg");
    copy_package(root, &copy_root).map_err(|err| format!("{label}: copy: {err}"))?;

    let (first_status, first_ids) = check_identity(&copy_root);

    for (relative, _, rewritten) in sources {
        let target = copy_root.join(relative);
        fs::write(&target, rewritten)
            .map_err(|err| format!("{label}: rewrite {}: {err}", relative.display()))?;
    }

    let (second_status, second_ids) = check_identity(&copy_root);
    if first_status != second_status {
        return Err(format!(
            "{label}: check exit status {first_status:?} vs {second_status:?}"
        ));
    }
    if first_ids != second_ids {
        return Err(format!(
            "{label}: check identities {:?} vs {:?}",
            first_ids, second_ids
        ));
    }
    Ok(())
}

/// Run `tasks` on a small worker pool; each task reports its own failure.
fn run_parallel<T, F>(tasks: Vec<T>, run: F)
where
    T: Send,
    F: Fn(&T) -> Result<(), String> + Sync,
{
    let queue = Mutex::new(tasks);
    let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism()
        .map(|count| count.get().min(16))
        .unwrap_or(4);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let next = queue.lock().expect("task queue").pop();
                    let Some(task) = next else {
                        break;
                    };
                    if let Err(message) = run(&task) {
                        failures.lock().expect("failure list").push(message);
                    }
                }
            });
        }
    });
    let failures = failures.into_inner().expect("failure list");
    assert!(
        failures.is_empty(),
        "{} equivalence failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

enum Case {
    SingleFile {
        label: String,
        original: String,
        rewritten: String,
    },
    Package {
        root: PathBuf,
        sources: Vec<(PathBuf, String, String)>,
    },
}

#[test]
#[ignore = "corpus-wide sweep; run with scripta/corpus-sweeps kernel-heads"]
fn corpus_and_acceptance_kernel_cases_agree_between_both_heads() {
    let root = repo_root();
    let mut files = Vec::new();
    collect_fab_files(&root.join("corpus"), &mut files);

    let mut single: Vec<Case> = Vec::new();
    let mut packages: BTreeMap<PathBuf, Vec<(PathBuf, String, String)>> = BTreeMap::new();
    let (mut sites, mut files_rewritten) = (0usize, 0usize);
    for path in &files {
        let Ok(source) = fs::read_to_string(path) else {
            panic!("read {}", path.display());
        };
        let label = path
            .strip_prefix(&root)
            .expect("repo-relative path")
            .to_string_lossy()
            .replace('\\', "/");
        let Rewrite::Done {
            source: head_source,
            sites: site_count,
        } = rewrite_kernel_annotations(&source)
        else {
            // `NoSite` files carry no kernel; `Refused` files are the
            // annotation form's own negative exempla (an unknown or doubled
            // tier word, a lane binding, a tier on a non-function), whose
            // authored shape is the point of the case.
            continue;
        };
        sites += site_count;
        files_rewritten += 1;
        if let Some(package) = package_root(path)
            && package.starts_with(&root)
        {
            let relative = path
                .strip_prefix(&package)
                .expect("package-relative path")
                .to_path_buf();
            packages
                .entry(package)
                .or_default()
                .push((relative, source, head_source));
        } else {
            single.push(Case::SingleFile {
                label,
                original: source,
                rewritten: head_source,
            });
        }
    }

    let mut cases = single;
    for (package, sources) in packages {
        cases.push(Case::Package {
            root: package,
            sources,
        });
    }

    // The corpus consolidation and kernel-head sweep moved acceptance under `corpus/` and
    // intentionally converted most legacy markers. Keep a non-vacuity floor below the current
    // private corpus census; all remaining cases are still visited below.
    let (floor_files, floor_sites) = if cfg!(feature = "device") {
        (80, 160)
    } else {
        (20, 40)
    };
    assert!(
        files_rewritten >= floor_files && sites >= floor_sites,
        "the gate must cover the corpus and acceptance kernel cases \
         (rewrote {files_rewritten} files, {sites} sites)"
    );

    run_parallel(cases, |case| match case {
        Case::SingleFile {
            label,
            original,
            rewritten,
        } => single_file_equivalence(label, original, rewritten),
        Case::Package { root, sources } => package_equivalence(root, sources),
    });
}

// FIXTURE TESTS
// ============
//
// The corpus gate proves the whole kernel corpus agrees between the heads;
// these fixtures pin the surface behaviors themselves on hand-written
// sources, where the expected spelling is known exactly.

/// A scalar kernel in both spellings: small enough that every default target
/// either emits it or refuses it by name. The frontmatter locale pins the
/// source surface so conversion round trips land on the same document.
const SCALAR_ANNOTATION: &str = "\
+++
locale = \"en\"
+++
@ kernel
fn scale(f32 x, f32 factor) → f32 {
    return x * factor
}
";

const SCALAR_HEAD: &str = "\
+++
locale = \"en\"
+++
kernel scale(f32 x, f32 factor) → f32 {
    return x * factor
}
";

/// Tier word in both spellings: the mode slot sits after the parameter list.
const TIER_ANNOTATION: &str = "\
@ kernel relaxed
fn soften(f32 x) → f32 {
    return x
}
";

const TIER_HEAD: &str = "\
kernel soften(f32 x) relaxed → f32 {
    return x
}
";

/// Fragment mode in both spellings: a fragment kernel is a shader entry and
/// carries an empty body.
const FRAGMENT_ANNOTATION: &str = "\
@ kernel fragment
fn shade() → void {
}
";

const FRAGMENT_HEAD: &str = "\
kernel shade() fragment → void {
}
";

fn write_fixture(dir: &TempDir, name: &str, source: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, source).expect("write fixture");
    path
}

/// The formatter keeps the keyword declaration head exactly as authored:
/// the kernel marker rides the head word, no `@ kernel` line remains, and
/// the document is stable under a second format pass.
#[cfg(feature = "hir-faber")]
#[test]
fn keyword_head_format_preserves_keyword_head() {
    let dir = TempDir::new("faber-kernel-head", "fixture-keyword");
    let path = write_fixture(&dir, "case.fab", SCALAR_HEAD);

    let formatted = format_document(&path).expect("keyword head must format");
    assert_eq!(kernel_marker_lines(&formatted), 0);
    assert_eq!(kernel_head_lines(&formatted), 1);
    let head_line = formatted
        .lines()
        .find(|line| line.trim_start().starts_with("kernel"))
        .expect("keyword head line survives formatting");
    assert!(
        head_line.trim_start().starts_with("kernel scale("),
        "keyword head must open the declaration, got: {head_line}"
    );

    let round = formatted_dir_document(&dir, &formatted).expect("second format pass");
    assert_eq!(
        round, formatted,
        "the keyword head must be stable under formatting"
    );
}

/// The annotation form is preserved the same way: ordinary formatting keeps
/// the `@ kernel` line and the `functio` head it annotates.
#[cfg(feature = "hir-faber")]
#[test]
fn annotation_head_format_preserves_annotation_head() {
    let dir = TempDir::new("faber-kernel-head", "fixture-annotation");
    let path = write_fixture(&dir, "case.fab", SCALAR_ANNOTATION);

    let formatted = format_document(&path).expect("annotation head must format");
    assert_eq!(
        kernel_marker_lines(&formatted),
        1,
        "the kernel marker line must survive formatting"
    );
    assert_eq!(kernel_head_lines(&formatted), 0);

    let round = formatted_dir_document(&dir, &formatted).expect("second format pass");
    assert_eq!(
        round, formatted,
        "the annotation head must be stable under formatting"
    );
}

/// The explicit normalization rewrites annotation-form kernels to the
/// keyword head — plain, tiered, fragment, under a stacked annotation, and
/// as a genus method — while ordinary formatting leaves them authored.
#[cfg(feature = "hir-faber")]
#[test]
fn explicit_normalization_rewrites_annotation_kernels_to_keyword_heads() {
    let cases: [(&str, &str, &str); 4] = [
        ("plain", SCALAR_ANNOTATION, SCALAR_HEAD),
        ("tier", TIER_ANNOTATION, TIER_HEAD),
        ("fragment", FRAGMENT_ANNOTATION, FRAGMENT_HEAD),
        (
            "stacked",
            // Canonical marker-first stack: the keyword head fronts its
            // synthesized marker, so the authored marker leads here too and
            // the normalized document means the same thing.
            "@ kernel\n@ public\nfn scale(f32 x) → f32 {\n    return x\n}\n",
            "@ public\nkernel scale(f32 x) → f32 {\n    return x\n}\n",
        ),
    ];
    for (label, annotation, expected_head) in cases {
        let dir = TempDir::new("faber-kernel-head", "fixture-normalize");
        let path = write_fixture(&dir, "case.fab", annotation);

        // Ordinary formatting keeps the authored head…
        let formatted = format_document(&path).expect("must format");
        assert_eq!(
            kernel_marker_lines(&formatted),
            1,
            "{label}: ordinary formatting must keep the marker line"
        );

        // …the explicit normalization flips it.
        let normalized = format_document_normalized(&path).expect("must normalize");
        let expected = format_document(&write_fixture(&dir, "head.fab", expected_head))
            .unwrap_or_else(|code| panic!("{label}: head twin must format (exit {code:?})"));
        assert_eq!(
            normalized, expected,
            "{label}: normalized document must equal the keyword head's format"
        );
    }
}

/// The explicit normalization reaches genus methods: the keyword method head
/// re-emits inside the class body, the annotation method keeps its line.
#[cfg(feature = "hir-faber")]
#[test]
fn normalization_covers_class_methods() {
    let annotation = "\
class Grid {
    @ kernel
    fn scale(mut tensor<f32, [4]> buf) → void {
        buf ⇇ buf * 2.0
    }
}
";
    let head = "\
class Grid {
    kernel scale(mut tensor<f32, [4]> buf) → void {
        buf ⇇ buf * 2.0
    }
}
";
    let dir = TempDir::new("faber-kernel-head", "fixture-method");
    let normalized = format_document_normalized(&write_fixture(&dir, "case.fab", annotation))
        .expect("method normalization must format");
    let expected = format_document(&write_fixture(&dir, "head.fab", head))
        .expect("method head twin must format");
    assert_eq!(normalized, expected);
}

/// Targets that emit the scalar kernel produce byte-identical output for
/// both heads; targets that refuse the kernel refuse by the same named
/// diagnostic. The emitting side must really emit (exit 0, non-empty), so
/// the identity is never two shared refusals.
///
/// Targets are gated by the compiled build: `faber targets` reports each
/// row's availability for the binary under test, and a target whose emitter
/// feature is not compiled is skipped — a reduced build must skip the
/// pairing, not fail it.
#[test]
fn both_heads_agree_on_every_default_target() {
    const EMITTING: [&str; 3] = ["rust", "wasm-text", "sexp"];
    const REFUSING: [&str; 7] = [
        "ts",
        "go",
        "python",
        "haskell",
        "c",
        "metal-text",
        "wgsl-text",
    ];

    let availability = compiled_target_availability();
    let annotation_dir = TempDir::new("faber-kernel-head", "emit-annotation");
    let head_dir = TempDir::new("faber-kernel-head", "emit-head");
    let annotation_path = write_fixture(&annotation_dir, "case.fab", SCALAR_ANNOTATION);
    let head_path = write_fixture(&head_dir, "case.fab", SCALAR_HEAD);

    for target in EMITTING {
        if availability.get(target) != Some(&true) {
            continue;
        }
        let output = faber()
            .arg("emit")
            .arg("--target")
            .arg(target)
            .arg(&annotation_path)
            .output()
            .expect("run faber emit");
        assert!(
            output.status.success(),
            "{target}: the annotation form must emit, stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let annotation_code = String::from_utf8(output.stdout).expect("utf8 stdout");
        assert!(
            !annotation_code.trim().is_empty(),
            "{target}: emission must not be empty"
        );
        let head_output = faber()
            .arg("emit")
            .arg("--target")
            .arg(target)
            .arg(&head_path)
            .output()
            .expect("run faber emit");
        assert!(
            head_output.status.success(),
            "{target}: the keyword form must emit, stderr: {}",
            String::from_utf8_lossy(&head_output.stderr)
        );
        assert_eq!(
            annotation_code,
            String::from_utf8(head_output.stdout).expect("utf8 stdout"),
            "{target}: both heads must emit identical text"
        );
    }

    for target in REFUSING {
        if availability.get(target) != Some(&true) {
            continue;
        }
        let refusal = |path: &Path| {
            let output = faber()
                .arg("emit")
                .arg("--target")
                .arg(target)
                .arg(path)
                .output()
                .expect("run faber emit");
            assert!(
                !output.status.success(),
                "{target}: expected a named refusal for {}",
                path.display()
            );
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let mut labels: Vec<String> = text
                .lines()
                .filter_map(|line| {
                    let start = line.find("error[")? + "error".len();
                    let close = line[start..].find(']')? + start;
                    Some(line[start + 1..close].to_owned())
                })
                .collect();
            labels.sort();
            labels
        };
        let annotation_refusal = refusal(&annotation_path);
        assert!(
            !annotation_refusal.is_empty(),
            "{target}: the refusal identity must carry an error[code] label"
        );
        assert_eq!(
            annotation_refusal,
            refusal(&head_path),
            "{target}: both heads must refuse by the same identity"
        );
    }
}

/// Each emit target's availability for the binary under test, from
/// `faber targets` (the product's own capability surface): rows print
/// `name available=yes|no …`. A target missing from the table is never
/// silently paired.
fn compiled_target_availability() -> BTreeMap<String, bool> {
    let output = faber().arg("targets").output().expect("run faber targets");
    assert!(
        output.status.success(),
        "faber targets must succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| {
            let mut columns = line.split_whitespace();
            let name = columns.next()?.to_owned();
            let available = columns.next()?.strip_prefix("available=")? == "yes";
            Some((name, available))
        })
        .collect::<BTreeMap<_, _>>()
}

#[test]
fn target_availability_table_lists_the_primary_backend() {
    // A render change that emptied the table would silently skip every
    // pairing above; the primary backend row must always be present.
    assert!(
        compiled_target_availability().contains_key("rust"),
        "faber targets must report the rust row"
    );
}

/// Reader-locale conversion keeps the authored head in every embedded pack:
/// the keyword head re-emits with the pack's kernel word, the annotation
/// line with the pack's marker word, and the round trip back to `en` is the
/// canonical document at the source's own locale.
#[cfg(feature = "hir-faber")]
#[test]
fn convert_round_trip_preserves_the_kernel_head_in_every_locale() {
    // The `nucleum` row of every embedded reader pack (locale/*/pack.toml);
    // en and la change together, the rest follow as proposals.
    const HEAD_WORDS: [(&str, &str); 8] = [
        ("en", "kernel"),
        ("la", "nucleum"),
        ("ar", "نواة"),
        ("hi", "कर्नेल"),
        ("th-TH", "เคอร์เนล"),
        ("vi", "hạt_nhân"),
        ("zh-Hans", "内核"),
        ("zh-Hant", "內核"),
    ];
    let cases: [(&str, &str); 2] = [
        ("keyword head", SCALAR_HEAD),
        ("annotation head", SCALAR_ANNOTATION),
    ];

    for (label, source) in cases {
        let dir = TempDir::new("faber-kernel-head", "fixture-convert");
        let path = write_fixture(&dir, "case.fab", source);
        let canonical = format_document(&path).expect("source must format");

        for (locale, head_word) in HEAD_WORDS {
            let output = faber()
                .arg("convert")
                .arg("--stdout")
                .arg("--to")
                .arg(locale)
                .arg(&path)
                .output()
                .expect("run faber convert");
            assert!(
                output.status.success(),
                "{label}: convert to {locale} failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let converted = String::from_utf8(output.stdout).expect("utf8 stdout");
            if source == SCALAR_HEAD {
                let head_line = converted
                    .lines()
                    .find(|line| line.trim_start().starts_with(head_word))
                    .unwrap_or_else(|| {
                        panic!("{label}: {locale} output lost the keyword head:\n{converted}")
                    });
                assert!(
                    head_line
                        .trim_start()
                        .starts_with(&format!("{head_word} scale(")),
                    "{label}: {locale} head line must open the declaration: {head_line}"
                );
                assert_eq!(
                    kernel_marker_lines(&converted),
                    0,
                    "{label}: {locale} conversion must not add a marker line"
                );
            } else {
                let marker_line = converted
                    .lines()
                    .find(|line| line.trim_start().starts_with('@'))
                    .unwrap_or_else(|| {
                        panic!("{label}: {locale} output lost the marker line:\n{converted}")
                    });
                assert!(
                    marker_line.trim() == format!("@ {head_word}"),
                    "{label}: {locale} must keep the annotation marker, got: {marker_line}"
                );
            }

            // …and the trip back is the canonical document again.
            let back = faber()
                .arg("convert")
                .arg("--stdin")
                .arg("--from")
                .arg(locale)
                .arg("--to")
                .arg("en")
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .and_then(|mut child| {
                    use std::io::Write;
                    child
                        .stdin
                        .as_mut()
                        .expect("piped stdin")
                        .write_all(converted.as_bytes())?;
                    let output = child.wait_with_output()?;
                    Ok(output)
                })
                .expect("run faber convert --stdin");
            assert!(
                back.status.success(),
                "{label}: convert {locale} → en failed: {}",
                String::from_utf8_lossy(&back.stderr)
            );
            assert_eq!(
                String::from_utf8(back.stdout).expect("utf8 stdout"),
                canonical,
                "{label}: {locale} round trip must return the canonical document"
            );
        }
    }
}

/// Both heads on one declaration stay a named parse error through the check service.
#[test]
fn double_head_stays_a_named_error() {
    let cases = [
        (
            "plain marker",
            "@ kernel\nkernel scale(f32 x) → f32 {\n    return x\n}\n",
        ),
        (
            "tiered marker",
            "@ kernel relaxed\nkernel scale(f32 x) → f32 {\n    return x\n}\n",
        ),
    ];
    for (label, source) in cases {
        let result =
            radix::services::check_diagnostics_for_source("double-head.fab", source, false);
        assert!(
            !result.success,
            "{label}: a declaration with both heads must not check"
        );
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.issue() == Some("nucleum_double_head"))
            .unwrap_or_else(|| {
                panic!(
                    "{label}: missing double-head diagnostic: {:?}",
                    result.diagnostics
                )
            });
        assert_eq!(diagnostic.code, Some("PARSE018"), "{label}");
        assert_eq!(diagnostic.issue(), Some("nucleum_double_head"), "{label}");
        assert_eq!(
            diagnostic.args,
            vec![radix::diagnostics::DiagnosticArg::new(
                "issue",
                "nucleum_double_head",
            )],
            "{label}"
        );
    }
}
