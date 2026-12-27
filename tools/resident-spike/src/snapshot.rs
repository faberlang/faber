//! Local snapshot experiment. Requires the same binary, target configuration
//! and trusted standalone fixture cohort. No fallback to source on replay.
use super::{analyze, diag, fs, Instant, Path, PathBuf, Result, ViewRequirements};
use radix::module::locale::LocalePack;
use radix::program::discovery::PackageSpec;
use radix_hir_fhir as hir;
use std::{cell::RefCell, collections::BTreeMap};

fn msg(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
fn digest(bytes: &[u8]) -> String {
    handroll::sha256_hex(bytes)
}
fn store(path: &Path, bytes: &[u8]) -> Result<String> {
    fs::write(path, bytes).map_err(msg)?;
    Ok(digest(bytes))
}
fn checked(path: &Path, key: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path).map_err(msg)?;
    if digest(&bytes) != key {
        return Err(format!("snapshot mismatch: {}", path.display()));
    }
    Ok(bytes)
}
thread_local! {
 static READERS:RefCell<BTreeMap<String,LocalePack>>=RefCell::new(BTreeMap::new());
}
fn load_reader(dir: &Path, key: &str) -> Result<LocalePack> {
    READERS.with(|cache| {
        if let Some(reader) = cache.borrow().get(key) {
            return Ok(reader.clone());
        }
        let data = checked(&dir.parent().unwrap().join(format!("{key}.reader")), key)?;
        let reader = LocalePack::from_postcard(&data).map_err(msg)?;
        cache.borrow_mut().insert(key.into(), reader.clone());
        Ok(reader)
    })
}
// Identical out-of-band context for the two codecs. Scaled contraction proofs
// and axis maps are keyed by the original expression IDs. Only accept the exact
// snapshot paired with them, never a reanalyzed tree.
type Metadata = (
    u8,
    String,
    Vec<String>,
    String,
    String,
    Vec<u8>,
    String,
    String,
    Vec<u8>,
    Vec<u8>,
);
pub fn save(
    dir: &Path,
    path: &str,
    source: &str,
    graph: &analyze::AnalyzedProgram,
    views: &ViewRequirements,
) -> Result<()> {
    let started = Instant::now();
    let entry = &graph.nodes[graph.entry.as_ref().ok_or("no entry")?];
    let pack = entry
        .locale_pack
        .as_ref()
        .or(graph.locale_pack.as_ref())
        .ok_or("missing reader")?;
    let reader = postcard::to_allocvec(&pack.to_image()).map_err(msg)?;
    let reader_key = digest(&reader);
    let reader_path = dir.parent().unwrap().join(format!("{reader_key}.reader"));
    if !reader_path.exists() {
        let tmp = dir.join("reader.tmp");
        fs::write(&tmp, &reader).map_err(msg)?;
        fs::rename(tmp, reader_path).map_err(msg)?;
    }
    let hash = digest(source.as_bytes());
    let mut artifact = radix::module::hir::serialize::from_analyzed(&entry.analysis, &hash, path);
    artifact.analysis_stamp = 0;
    hir::validate_hir_artifact(&artifact).map_err(msg)?;
    let ready = started.elapsed();
    let now = Instant::now();
    let compact = hir::encode_canonical_sexp_compact(&artifact).map_err(msg)?;
    let text_time = now.elapsed();
    let now = Instant::now();
    let binary = hir::encode_canonical_bfab(&artifact).map_err(msg)?;
    let bin_time = now.elapsed();
    let text_key = store(&dir.join("compact"), compact.as_bytes())?;
    let bin_key = store(&dir.join("bfab"), &binary)?;
    let metadata: Metadata = (
        1,
        path.to_owned(),
        entry.module_segments.clone(),
        hash,
        reader_key,
        views.snapshot().map_err(msg)?,
        text_key,
        bin_key,
        postcard::to_allocvec(
            &entry
                .analysis
                .types
                .scaled_contractions
                .iter()
                .collect::<BTreeMap<_, _>>(),
        )
        .map_err(msg)?,
        postcard::to_allocvec(
            &entry
                .analysis
                .types
                .tensor_permutations
                .iter()
                .collect::<BTreeMap<_, _>>(),
        )
        .map_err(msg)?,
    );
    let bytes = postcard::to_allocvec(&metadata).map_err(msg)?;
    let key = store(&dir.join("context"), &bytes)?;
    fs::write(dir.join("key"), key).map_err(msg)?;
    fs::write(
        dir.join("write.tsv"),
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            compact.len(),
            binary.len(),
            bytes.len(),
            ready.as_micros(),
            text_time.as_micros(),
            bin_time.as_micros(),
            started.elapsed().as_micros()
        ),
    )
    .map_err(msg)
}
pub fn load(
    dir: &Path,
    path: &str,
    input: PathBuf,
    mode: &str,
    report: &Path,
) -> Result<(analyze::AnalyzedProgram, ViewRequirements)> {
    let t = Instant::now();
    let key =
        fs::read_to_string(dir.join("key")).map_err(|e| format!("snapshot not published: {e}"))?;
    let raw = checked(&dir.join("context"), &key)?;
    let (
        version,
        name,
        segments,
        hash,
        reader_key,
        evidence,
        text_key,
        bin_key,
        scaled,
        permutations,
    ): Metadata = postcard::from_bytes(&raw).map_err(msg)?;
    if version != 1 || name != path {
        return Err("snapshot identity mismatch".into());
    }
    // Optional source-keyed invalidation control. Snapshot-only replay uses no source.
    if std::env::var_os("FOUR_VERIFY_SOURCE").is_some() {
        let current = fs::read(path).map_err(msg)?;
        if digest(&current) != hash {
            return Err("source changed".into());
        }
    }
    let reader = load_reader(dir, &reader_key)?;
    let views = ViewRequirements::restore(&evidence).map_err(msg)?;
    let bytes = checked(
        &dir.join(mode),
        if mode == "compact" {
            &text_key
        } else {
            &bin_key
        },
    )?;
    let validate = t.elapsed();
    let now = Instant::now();
    let doc = match mode {
        "compact" => hir::decode_canonical_sexp(std::str::from_utf8(&bytes).map_err(msg)?),
        "bfab" => hir::decode_canonical_bfab(&bytes),
        _ => return Err("unknown format".into()),
    }
    .map_err(msg)?;
    let decode = now.elapsed();
    let now = Instant::now();
    if doc.artifact.source_identity.content_hash != hash
        || doc.artifact.source_identity.relative_path != path
    {
        return Err("source identity mismatch".into());
    }
    let mut unit = radix::module::hir::artifact::load_canonical_snapshot(doc).map_err(msg)?;
    if std::env::var_os("FOUR_OMIT_PROOFS").is_none() {
        unit.types.scaled_contractions = postcard::from_bytes(&scaled).map_err(msg)?;
        unit.types.tensor_permutations = postcard::from_bytes(&permutations).map_err(msg)?;
    }
    let mut graph = standalone(input, segments, reader, unit);
    let reconstruct = now.elapsed();
    let now = Instant::now();
    analyze::link_snapshot_entry(&mut graph).map_err(diag)?;
    fs::write(
        report,
        format!(
            "{}\t{}\t{}\t{}\t{}\n",
            validate.as_micros(),
            decode.as_micros(),
            reconstruct.as_micros(),
            now.elapsed().as_micros(),
            t.elapsed().as_micros()
        ),
    )
    .map_err(msg)?;
    Ok((graph, views))
}

// The carried control rebuilds the provider graph from a live module without
// serializing it. This separates graph and provider effects from codec effects.
pub fn standalone(
    input: PathBuf,
    segments: Vec<String>,
    reader: LocalePack,
    unit: radix::module::driver::AnalyzedModule,
) -> analyze::AnalyzedProgram {
    let root = input.parent().unwrap().to_owned();
    let spec = PackageSpec {
        package_root: root.clone(),
        source_root: root,
        entry: input.clone(),
        templates: BTreeMap::new(),
        manifest_backed: false,
        explicit_file_input: true,
        entry_import_dir: None,
    };
    let id = analyze::ModuleId::for_spec(&spec, segments.clone());
    let mut graph = analyze::AnalyzedProgram::from_spec(spec);
    graph.locale_pack = Some(reader.clone());
    graph.entry = Some(id.clone());
    graph.roots.push(id.clone());
    graph.nodes.insert(
        id,
        analyze::AnalyzedProgramNode {
            path: input,
            module_segments: segments,
            is_entry: true,
            analysis: unit,
            file_interface: Default::default(),
            export_names: vec![],
            namespace_exports: BTreeMap::new(),
            portable_hir_import_digests: None,
            expanded_library_imports: vec![],
            locale_pack: Some(reader),
        },
    );
    graph
}
