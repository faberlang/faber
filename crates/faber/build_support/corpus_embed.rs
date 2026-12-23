//! Build-time collection and archive generation for the embedded opt-in corpus.

use crate::corpus_frontmatter::{
    CorpusFrontmatter, derive_package_grammar, derive_summary, extract_norma_imports,
    load_known_grammar_ids, load_package_manifest_meta, parse_corpus_frontmatter,
    validate_grammar_ids,
};
use crate::corpus_index;
use crate::corpus_policy::{PUBLIC_CORPUS_SUITES, PublicCorpusPolicy};
use flate2::Compression;
use flate2::write::GzEncoder;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;

/// Write `corpus_index.postcard`, `corpus_archive.postcard.gz`, and
/// `corpus_embedded.rs` from opt-in (`embed = true` or `explains = [...]`)
/// public corpus entries.
pub fn embed_corpus(repo_root: &Path, out_dir: &Path, known_locales: &[&str]) {
    let policy = PublicCorpusPolicy::load(repo_root);
    let known_grammar_ids = load_known_grammar_ids(repo_root);
    let corpus_root = repo_root.join("corpus");
    if !corpus_root.is_dir() {
        write_empty_corpus(out_dir);
        return;
    }
    let corpus_root = corpus_root.canonicalize().unwrap_or_else(|err| {
        panic!("corpus {}: {err}", corpus_root.display());
    });

    for suite in PUBLIC_CORPUS_SUITES {
        let suite_dir = corpus_root.join(suite);
        if suite_dir.is_dir() {
            println!("cargo:rerun-if-changed={}", suite_dir.display());
        }
    }

    let corpus_stamp = compute_corpus_stamp(repo_root, &corpus_root, known_locales);
    let stamp_path = out_dir.join(".corpus.stamp");
    if crate::stamp_matches(&stamp_path, &corpus_stamp)
        && out_dir.join("corpus_index.postcard").is_file()
        && out_dir.join("corpus_archive.postcard.gz").is_file()
        && out_dir.join("corpus_embedded.rs").is_file()
    {
        return;
    }

    let mut collector = CorpusCollector {
        corpus_root: &corpus_root,
        policy: &policy,
        known_locales,
        known_grammar_ids: &known_grammar_ids,
        entries: Vec::new(),
        archived_files: BTreeMap::new(),
        active_suites: BTreeSet::new(),
    };

    for suite in PUBLIC_CORPUS_SUITES {
        let suite_dir = corpus_root.join(suite);
        if !suite_dir.is_dir() {
            continue;
        }
        collector.collect_dir(&suite_dir, suite);
    }

    for suite in &collector.active_suites {
        let manifest_path = corpus_root.join(suite).join("corpus.toml");
        if manifest_path.is_file() {
            let rel = format!("{suite}/corpus.toml");
            if policy.allows(&rel) {
                let bytes = fs::read(&manifest_path).unwrap_or_else(|err| {
                    panic!("read {}: {err}", manifest_path.display());
                });
                collector.archived_files.insert(rel, bytes);
            }
        }
    }

    collector.entries.sort_by(|a, b| a.id.cmp(&b.id));
    write_corpus_artifacts(out_dir, &collector.entries, collector.archived_files);
    crate::write_if_changed(&stamp_path, corpus_stamp.as_bytes());
}

fn compute_corpus_stamp(repo_root: &Path, corpus_root: &Path, known_locales: &[&str]) -> String {
    let mut hasher = crate::Fnv1a64::new();
    hasher.feed_build_script_identity();
    for locale in known_locales {
        hasher.feed_len_bytes(locale.as_bytes());
    }
    hasher.feed_file_contents(&repo_root.join("grammar/sources/grammar.jsonl"));
    hasher.feed_file_contents(&repo_root.join("scripta/export-public/paths.txt"));
    let mut paths = Vec::new();
    for suite in PUBLIC_CORPUS_SUITES {
        let suite_dir = corpus_root.join(suite);
        if suite_dir.is_dir() {
            collect_corpus_meta_paths(&suite_dir, &mut paths);
        }
    }
    paths.sort();
    for path in paths {
        let rel = path
            .strip_prefix(corpus_root)
            .unwrap_or(&path)
            .to_string_lossy();
        hasher.feed_len_bytes(rel.as_bytes());
        if let Ok(meta) = fs::metadata(&path) {
            hasher.feed(&meta.len().to_le_bytes());
            if let Ok(modified) = meta.modified()
                && let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH)
            {
                hasher.feed(&dur.as_nanos().to_le_bytes());
            }
        }
    }
    hasher.finish_hex()
}

fn collect_corpus_meta_paths(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            if !matches!(name, "target" | "node_modules" | ".git") {
                collect_corpus_meta_paths(&path, out);
            }
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn write_corpus_artifacts(
    out_dir: &Path,
    entries: &[corpus_index::CorpusEntryMeta],
    archived_files: BTreeMap<String, Vec<u8>>,
) {
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            digest ^= u64::from(*byte);
            digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut files = Vec::with_capacity(archived_files.len());
    for (path, bytes) in archived_files {
        feed(path.as_bytes());
        feed(&[0]);
        feed(&(bytes.len() as u64).to_le_bytes());
        feed(&bytes);
        files.push(corpus_index::CorpusArchiveEntry { path, bytes });
    }
    let digest_hex = format!("{digest:016x}");
    let archive = corpus_index::CorpusArchive {
        digest: digest_hex.clone(),
        files,
    };

    let index_bytes = postcard::to_allocvec(entries).expect("serialize corpus index");
    fs::write(out_dir.join("corpus_index.postcard"), index_bytes)
        .expect("write corpus_index.postcard");

    let archive_bytes = postcard::to_allocvec(&archive).expect("serialize corpus archive");
    let mut gz = GzEncoder::new(Vec::new(), Compression::best());
    gz.write_all(&archive_bytes)
        .expect("compress corpus archive");
    let compressed = gz.finish().expect("finish corpus archive gzip");
    fs::write(out_dir.join("corpus_archive.postcard.gz"), compressed)
        .expect("write corpus_archive.postcard.gz");

    let generated = format!(
        "static EMBEDDED_CORPUS_INDEX_BYTES: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/corpus_index.postcard\"));\n\
         static EMBEDDED_CORPUS_ARCHIVE_GZ: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/corpus_archive.postcard.gz\"));\n\
         const EMBEDDED_CORPUS_DIGEST: &str = {digest_hex:?};\n"
    );
    fs::write(out_dir.join("corpus_embedded.rs"), generated).expect("write corpus_embedded.rs");
}

fn write_empty_corpus(out_dir: &Path) {
    let entries: Vec<corpus_index::CorpusEntryMeta> = Vec::new();
    let archive = corpus_index::CorpusArchive {
        digest: "0000000000000000".to_owned(),
        files: Vec::new(),
    };
    fs::write(
        out_dir.join("corpus_index.postcard"),
        postcard::to_allocvec(&entries).expect("serialize empty corpus index"),
    )
    .expect("write empty corpus_index.postcard");
    let mut gz = GzEncoder::new(Vec::new(), Compression::best());
    gz.write_all(&postcard::to_allocvec(&archive).expect("serialize empty corpus archive"))
        .expect("compress empty corpus archive");
    fs::write(
        out_dir.join("corpus_archive.postcard.gz"),
        gz.finish().expect("finish empty corpus archive gzip"),
    )
    .expect("write empty corpus_archive.postcard.gz");
    let generated = "\
        static EMBEDDED_CORPUS_INDEX_BYTES: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/corpus_index.postcard\"));\n\
        static EMBEDDED_CORPUS_ARCHIVE_GZ: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/corpus_archive.postcard.gz\"));\n\
        const EMBEDDED_CORPUS_DIGEST: &str = \"0000000000000000\";\n";
    fs::write(out_dir.join("corpus_embedded.rs"), generated).expect("write corpus_embedded.rs");
}

struct CorpusCollector<'a> {
    corpus_root: &'a Path,
    policy: &'a PublicCorpusPolicy,
    known_locales: &'a [&'a str],
    known_grammar_ids: &'a BTreeSet<String>,
    entries: Vec<corpus_index::CorpusEntryMeta>,
    archived_files: BTreeMap<String, Vec<u8>>,
    active_suites: BTreeSet<String>,
}

impl CorpusCollector<'_> {
    fn rel_path(&self, path: &Path) -> String {
        path.strip_prefix(self.corpus_root)
            .expect("path under corpus root")
            .to_str()
            .expect("utf-8 corpus path")
            .replace('\\', "/")
    }

    fn collect_dir(&mut self, dir: &Path, suite: &str) {
        let is_case_dir = dir != self.corpus_root.join(suite)
            && (dir.join("faber.toml").is_file() || dir.join("case.toml").is_file());
        if is_case_dir {
            self.collect_package_case(dir, suite);
            return;
        }

        let mut children = fs::read_dir(dir)
            .unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
            .map(|e| {
                e.unwrap_or_else(|err| panic!("read {}: {err}", dir.display()))
                    .path()
            })
            .collect::<Vec<_>>();
        children.sort();

        for path in children {
            if path.is_dir() {
                self.collect_dir(&path, suite);
            } else if path.extension().is_some_and(|ext| ext == "fab") {
                self.collect_file_case(&path, suite);
            }
        }
    }

    fn collect_package_case(&mut self, dir: &Path, suite: &str) {
        let manifest_meta = load_package_manifest_meta(dir);
        let Some(entry_path) = manifest_meta.entry_path else {
            assert!(
                manifest_meta.frontmatter.embed != Some(true),
                "embedded package {} sets embed = true but has no entry .fab file",
                self.rel_path(dir)
            );
            return;
        };
        let mut fm = parse_corpus_frontmatter(&entry_path).unwrap_or_default();
        fm.merge_fallback(manifest_meta.frontmatter);
        if fm.embed != Some(true) {
            return;
        }
        let dir_rel = self.rel_path(dir);
        let entry_rel = self.rel_path(&entry_path);
        assert!(
            self.policy.allows(&entry_rel),
            "open-core boundary violation: {entry_rel} is excluded from public export but sets embed = true"
        );
        let mut pkg_files = Vec::new();
        crate::collect_runtime_files(dir, &mut pkg_files);
        let mut norma_imports = Vec::new();
        let mut package_sources = Vec::new();
        for file in pkg_files {
            let rel = self.rel_path(&file);
            assert!(
                self.policy.allows(&rel),
                "open-core boundary violation: package file {rel} is excluded from public export"
            );
            let bytes = fs::read(&file).unwrap_or_else(|err| {
                panic!("read {}: {err}", file.display());
            });
            if file.extension().is_some_and(|ext| ext == "fab")
                && let Ok(text) = std::str::from_utf8(&bytes)
            {
                for module in extract_norma_imports(text) {
                    if !norma_imports.iter().any(|existing| existing == &module) {
                        norma_imports.push(module);
                    }
                }
                package_sources.push(text.to_owned());
            }
            self.archived_files.insert(rel, bytes);
        }
        let entry_source = fs::read_to_string(&entry_path).unwrap_or_else(|err| {
            panic!("read {}: {err}", entry_path.display());
        });
        if fm.grammar.is_empty() {
            fm.grammar = derive_package_grammar(&package_sources, self.known_grammar_ids);
        }
        let entry = self.build_entry_meta(
            fm,
            EntryContext {
                id: dir_rel,
                entry_file: entry_rel,
                suite,
                source_text: &entry_source,
                norma_imports: &norma_imports,
                is_package: true,
            },
        );
        self.entries.push(entry);
        self.active_suites.insert(suite.to_owned());
    }

    fn collect_file_case(&mut self, path: &Path, suite: &str) {
        let Some(fm) = parse_corpus_frontmatter(path) else {
            return;
        };
        let opted_in =
            fm.embed == Some(true) || (!fm.explains.is_empty() && fm.embed != Some(false));
        if !opted_in {
            return;
        }
        let rel = self.rel_path(path);
        if fm.embed == Some(true) {
            assert!(
                self.policy.allows(&rel),
                "open-core boundary violation: {rel} is excluded from public export but sets embed = true"
            );
        } else if !self.policy.allows(&rel) {
            return;
        }
        let bytes = fs::read(path).unwrap_or_else(|err| {
            panic!("read {}: {err}", path.display());
        });
        let source_text = std::str::from_utf8(&bytes).unwrap_or_else(|err| {
            panic!("embedded corpus entry {rel} is not valid UTF-8: {err}");
        });
        let norma_imports = extract_norma_imports(source_text);
        let entry = self.build_entry_meta(
            fm,
            EntryContext {
                id: rel.clone(),
                entry_file: rel.clone(),
                suite,
                source_text,
                norma_imports: &norma_imports,
                is_package: false,
            },
        );
        self.archived_files.insert(rel, bytes);
        self.entries.push(entry);
        self.active_suites.insert(suite.to_owned());
    }

    fn build_entry_meta(
        &self,
        fm: CorpusFrontmatter,
        ctx: EntryContext<'_>,
    ) -> corpus_index::CorpusEntryMeta {
        let explicit_embed = fm.embed == Some(true);
        let term = fm.term.as_deref().unwrap_or("").trim().to_owned();
        let category = fm.category.as_deref().unwrap_or("").trim().to_owned();
        let locale = fm.locale.as_deref().unwrap_or("").trim().to_owned();
        let entry_file = ctx.entry_file;
        if explicit_embed {
            assert!(
                !term.is_empty() && !category.is_empty(),
                "embedded corpus entry {entry_file} must declare non-empty term and category"
            );
            assert!(
                !locale.is_empty() && self.known_locales.contains(&locale.as_str()),
                "embedded corpus entry {entry_file} must declare a valid locale from locale/registry.toml (got {locale:?})"
            );
        }
        if let Err(err) = validate_grammar_ids(
            &entry_file,
            &fm.grammar,
            explicit_embed,
            self.known_grammar_ids,
        ) {
            panic!("{err}");
        }
        let locale = if locale.is_empty() {
            "en".to_owned()
        } else {
            locale
        };
        let diagnostics = fm.merged_diagnostics();
        let is_reject = fm.is_reject(&diagnostics);
        let summary = fm
            .summary
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(
                || derive_summary(ctx.source_text, &term, &category, &diagnostics, is_reject),
                str::to_owned,
            );
        assert!(
            !summary.is_empty(),
            "embedded corpus entry {entry_file} resolved an empty summary"
        );
        let mut related = fm.related;
        for module in ctx.norma_imports {
            if !related.iter().any(|existing| existing == module) {
                related.push(module.clone());
            }
        }
        corpus_index::CorpusEntryMeta {
            id: ctx.id,
            suite: ctx.suite.to_owned(),
            term,
            kind: fm.kind.unwrap_or_else(|| "case".to_owned()),
            category,
            grammar: fm.grammar,
            related,
            summary,
            locale,
            canonical: fm.canonical.unwrap_or(true),
            diagnostics,
            is_reject,
            is_package: ctx.is_package,
            entry_file,
        }
    }
}

struct EntryContext<'a> {
    id: String,
    entry_file: String,
    suite: &'a str,
    source_text: &'a str,
    norma_imports: &'a [String],
    is_package: bool,
}
