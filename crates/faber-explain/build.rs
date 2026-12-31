//! Embed the `faber explain` reference exempla, EBNF grammar catalog, and opt-in
//! public corpus archive at build time.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "build_support/corpus_embed.rs"]
mod corpus_embed;
#[path = "build_support/corpus_frontmatter.rs"]
mod corpus_frontmatter;
#[path = "src/corpus_index.rs"]
mod corpus_index;
#[path = "build_support/corpus_policy.rs"]
mod corpus_policy;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let locale_root = manifest_dir.join("../../locale");
    let registry_path = locale_root.join("registry.toml");
    println!("cargo:rerun-if-changed={}", registry_path.display());
    let registry_source = fs::read_to_string(&registry_path)
        .unwrap_or_else(|err| panic!("read {}: {err}", registry_path.display()));
    let registry = radix_locale::load_locale_registry_from_str(&registry_source)
        .unwrap_or_else(|err| panic!("locale registry {}: {err}", registry_path.display()));
    let locale_ids = registry.all_ids();

    embed_reference(&manifest_dir.join("../../corpus/reference"), &out_dir);
    embed_grammar(
        &manifest_dir.join("../../grammar/sources/grammar.jsonl"),
        &out_dir,
    );
    corpus_embed::embed_corpus(&manifest_dir.join("../.."), &out_dir, &locale_ids);
}

fn write_if_changed(path: &Path, bytes: &[u8]) {
    if let Ok(existing) = fs::read(path)
        && existing == bytes
    {
        return;
    }
    fs::write(path, bytes).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
}

fn stamp_matches(stamp_path: &Path, expected: &str) -> bool {
    fs::read_to_string(stamp_path).is_ok_and(|stored| stored == expected)
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn feed(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn feed_len_bytes(&mut self, bytes: &[u8]) {
        self.feed(&(bytes.len() as u64).to_le_bytes());
        self.feed(bytes);
    }

    fn feed_file_contents(&mut self, path: &Path) {
        self.feed_len_bytes(path.to_string_lossy().as_bytes());
        if let Ok(bytes) = fs::read(path) {
            self.feed_len_bytes(&bytes);
        } else {
            self.feed(&[0xff]);
        }
    }

    fn feed_build_script_identity(&mut self) {
        self.feed(b"build-script-v1");
        if let Ok(exe) = env::current_exe()
            && let Ok(meta) = fs::metadata(&exe)
        {
            self.feed(&meta.len().to_le_bytes());
            if let Ok(modified) = meta.modified()
                && let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH)
            {
                self.feed(&dur.as_nanos().to_le_bytes());
            }
        }
    }

    fn finish_hex(self) -> String {
        format!("{:016x}", self.0)
    }
}

fn collect_runtime_files(dir: &Path, files: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| {
        panic!("read {}: {err}", dir.display());
    });
    for entry in entries {
        let path = entry
            .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
            .path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            if !matches!(name, "target" | "node_modules" | ".git") {
                collect_runtime_files(&path, files);
            }
        } else if path.is_file() {
            files.push(path);
        }
    }
}

fn embed_reference(corpus: &Path, out_dir: &Path) {
    println!("cargo:rerun-if-changed={}", corpus.display());
    let corpus = corpus.canonicalize().unwrap_or_else(|err| {
        panic!("corpus {}: {err}", corpus.display());
    });
    let mut files = Vec::new();
    collect_explaining_exempla(&corpus, &mut files);
    files.sort();

    let mut generated = String::from("static EMBEDDED_EXEMPLA: &[(&str, &str)] = &[\n");
    for file in &files {
        let relative = file
            .strip_prefix(&corpus)
            .expect("exemplum under corpus")
            .to_str()
            .expect("utf-8 corpus path")
            .replace('\\', "/");
        writeln!(
            generated,
            "    ({relative:?}, include_str!({:?})),",
            file.to_str().expect("utf-8 corpus path")
        )
        .expect("write to String");
    }
    generated.push_str("];\n");
    writeln!(
        generated,
        "static EMBEDDED_LEGACY_REDIRECTS: &str = include_str!({:?});",
        corpus
            .join("legacy-redirects.toml")
            .to_str()
            .expect("utf-8 corpus path")
    )
    .expect("write to String");

    let target = out_dir.join("reference_embedded.rs");
    write_if_changed(&target, generated.as_bytes());
}

fn embed_grammar(grammar_jsonl: &Path, out_dir: &Path) {
    println!("cargo:rerun-if-changed={}", grammar_jsonl.display());
    let canonical = grammar_jsonl.canonicalize().unwrap_or_else(|err| {
        panic!("grammar {}: {err}", grammar_jsonl.display());
    });
    let generated = format!(
        "static EMBEDDED_GRAMMAR_JSONL: &str = include_str!({:?});\n",
        canonical.to_str().expect("utf-8 grammar path")
    );
    let target = out_dir.join("grammar_embedded.rs");
    write_if_changed(&target, generated.as_bytes());
}

fn collect_explaining_exempla(dir: &Path, files: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| {
        panic!("read {}: {err}", dir.display());
    });
    for entry in entries {
        let path = entry
            .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
            .path();
        if path.is_dir() {
            collect_explaining_exempla(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "fab") && declares_explains(&path) {
            files.push(path);
        }
    }
}

fn declares_explains(path: &Path) -> bool {
    let text = fs::read_to_string(path).unwrap_or_else(|err| {
        panic!("read {}: {err}", path.display());
    });
    let mut lines = text.lines();
    if !matches!(lines.next(), Some("+++" | "+++ toml")) {
        return false;
    }
    lines
        .take_while(|line| !line.starts_with("+++"))
        .any(|line| line.starts_with("explains ="))
}
