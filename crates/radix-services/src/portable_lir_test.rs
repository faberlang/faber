#![cfg(feature = "private-tests")]
//! Service tests for schema-1 LIR document emission, stamped `--cache` refresh,
//! fresh-cache reuse without re-lowering, and driver analysis classification.

use std::sync::Mutex;

use radix_lir::Target;
use radix_lir::sexp::decode;
use radix_lir::validate;
use radix_sexp::sexp::{self, Sexp};

use super::{
    emit_portable_lir_document, portable_lir_freshness_stamp, portable_lir_freshness_stamp_for,
    refresh_portable_lir_cache, take_lir_section_cache_hits,
};
use crate::driver::{
    AnalyzeRequest, Config, Session, SexpIrAnalysisRole, SexpIrKind, analyze_source,
    splice_lir_section, split_frontmatter,
};

static CACHE_HIT_TEST_LOCK: Mutex<()> = Mutex::new(());

fn config() -> Config {
    Config::default().with_dev_locale_root()
}

fn scalar_source() -> &'static str {
    "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio saluta() {}\n"
}

fn minimal_valid_lir_payload(fn_name: &str) -> String {
    let program = radix_lir::Program {
        name: fn_name.to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![radix_lir::Function {
            id: radix_lir::FuncId(0),
            name: fn_name.to_owned(),
            sig: radix_lir::Sig {
                params: vec![],
                rets: vec![],
                cc: radix_lir::CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![radix_lir::Block {
                id: radix_lir::BlockId(0),
                hint: radix_lir::BlockHint::Normal,
                params: vec![],
                insts: vec![],
                term: radix_lir::Term::Return { vals: vec![] },
            }],
        }],
    };
    validate(&program).expect("sentinel LIR validates");
    let mut encoded = radix_lir::sexp::encode(&program).to_string_pretty();
    if !encoded.ends_with('\n') {
        encoded.push('\n');
    }
    encoded
}

#[test]
fn portable_lir_emits_schema_v1_document_that_round_trips() {
    let output =
        emit_portable_lir_document("main.fab", scalar_source(), config()).expect("emit LIR");
    assert!(output.text.starts_with("+++ sexp lir\n"), "{}", output.text);
    let sexp = output.text.strip_prefix("+++ sexp lir\n").expect("marker");
    assert!(sexp.contains("lir"), "{sexp}");
    assert!(sexp.contains("schema"), "{sexp}");
    assert!(sexp.contains('1'), "{sexp}");
    let program = decode(sexp).expect("decode printed sexp");
    validate(&program).expect("re-validate");
    let again =
        emit_portable_lir_document("main.fab", scalar_source(), config()).expect("second emit");
    assert_eq!(output.text, again.text);
}

/// Same structural contract as the standalone CLI check: no target field, a
/// decoded and validated function, and rejection of a legacy target field or
/// an empty program.
#[test]
fn portable_lir_emit_is_target_free_and_rejects_legacy_and_empty() {
    let output =
        emit_portable_lir_document("main.fab", scalar_source(), config()).expect("emit LIR");
    assert!(output.text.starts_with("+++ sexp lir\n"), "{}", output.text);
    assert!(output.text.contains("(schema 1)"), "{}", output.text);
    assert_target_free_lir(&output.text).expect("emitted document");

    let legacy = output
        .text
        .replacen("(schema 1)", "(schema 1) (target clif-host)", 1);
    assert_ne!(legacy, output.text, "fixture must contain (schema 1)");
    let legacy_err = assert_target_free_lir(&legacy).expect_err("legacy target");
    assert!(legacy_err.contains("target"), "{legacy_err}");

    let mut empty =
        decode(output.text.strip_prefix("+++ sexp lir\n").expect("header")).expect("decode");
    empty.functions.clear();
    empty.entries.clear();
    validate(&empty).expect("empty program is otherwise valid");
    let empty_doc = radix_lir::sexp::format_section(&empty);
    let empty_err = assert_target_free_lir(&empty_doc).expect_err("empty program");
    assert!(empty_err.contains("function"), "{empty_err}");
}

fn assert_target_free_lir(stdout: &str) -> Result<(), String> {
    let payload = stdout
        .strip_prefix("+++ sexp lir\n")
        .ok_or("standalone LIR header")?;
    let root = sexp::parse(payload).map_err(|err| err.to_string())?;
    let Sexp::List(fields) = root else {
        return Err("LIR root must be a list".to_owned());
    };
    if fields.iter().any(|field| {
        matches!(field, Sexp::List(items)
            if matches!(items.first(), Some(Sexp::Symbol(name)) if name == "target"))
    }) {
        return Err("LIR root must not contain a target field".to_owned());
    }
    let program = decode(payload).map_err(|err| err.to_string())?;
    validate(&program).map_err(|errors| {
        errors
            .iter()
            .map(|error| error.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    if program.functions.is_empty() {
        return Err("fixture must produce a function".to_owned());
    }
    Ok(())
}

#[test]
fn portable_lir_refuses_unsupported_mir_without_a_document() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn keep(set<signed> items) → set<signed> {\n    return items\n}\n";
    let error = emit_portable_lir_document("main.fab", source, config())
        .expect_err("set is not lowered to LIR");
    let joined = error.join("\n");
    assert!(
        joined.contains("unsupported MIR feature") && joined.contains('`'),
        "{joined}"
    );
    assert!(!joined.contains("+++ sexp lir"), "{joined}");
}

#[test]
fn portable_lir_lowers_main_option_string_and_panic_end_to_end() {
    let source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "fn label(string ∪ none name) → string {\n",
        "    return name coalesce \"guest\"\n",
        "}\n",
        "\n",
        "main {\n",
        "    let string ∪ none who ← \"faber\"\n",
        "    let string a ← label(who)\n",
        "    let string b ← label(null)\n",
        "    if false {\n",
        "        panic a\n",
        "    }\n",
        "    if false {\n",
        "        panic b\n",
        "    }\n",
        "}\n",
    );
    let output = emit_portable_lir_document("main.fab", source, config()).expect("emit LIR");
    let payload = output.text.strip_prefix("+++ sexp lir\n").expect("header");
    let program = decode(payload).expect("decode emitted LIR");
    validate(&program).expect("validate emitted LIR");
    assert!(
        program
            .entries
            .iter()
            .any(|e| e.kind == radix_lir::EntryKind::Main),
        "expected EntryKind::Main in {:?}",
        program.entries
    );
    assert!(
        program
            .entries
            .iter()
            .any(|e| e.kind == radix_lir::EntryKind::Export && e.name == "label"),
        "expected EntryKind::Export for label in {:?}",
        program.entries
    );
    assert!(
        program.data.len() >= 2,
        "expected static DataObjects for string literals, got {:?}",
        program.data
    );
    assert!(
        program
            .imports
            .iter()
            .any(|imp| imp.name == "__faber_rt_v1_trap"),
        "expected __faber_rt_v1_trap import, got {:?}",
        program.imports
    );
}

#[test]
fn portable_lir_fuses_plain_int_fib_without_i128_and_lowers_chained_int_with_i128() {
    let fib_source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "fn fib(signed n) → signed {\n",
        "    if n ≼ 1 {\n",
        "        return n\n",
        "    }\n",
        "    return fib(n - 1) + fib(n - 2)\n",
        "}\n",
    );
    let fib_out =
        emit_portable_lir_document("fib.fab", fib_source, config()).expect("emit fib LIR");
    let fib_prog =
        decode(fib_out.text.strip_prefix("+++ sexp lir\n").expect("header")).expect("decode");
    validate(&fib_prog).expect("validate fib LIR");
    let fib_features = radix_lir::capability::required(&fib_prog);
    assert!(
        !fib_features
            .iter()
            .any(|r| r.feature == radix_lir::Feature::I128Arith),
        "single-step signed ops in fib must fuse to 64-bit IntBinOvf without I128: {fib_features:?}"
    );

    let chain_source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "fn mix(signed x, u64 y) → signed {\n",
        "    return x + y\n",
        "}\n",
    );
    let chain_out =
        emit_portable_lir_document("chain.fab", chain_source, config()).expect("emit chain LIR");
    let chain_prog = decode(
        chain_out
            .text
            .strip_prefix("+++ sexp lir\n")
            .expect("header"),
    )
    .expect("decode");
    validate(&chain_prog).expect("validate chain LIR");
    let chain_features = radix_lir::capability::required(&chain_prog);
    assert!(
        chain_features
            .iter()
            .any(|r| r.feature == radix_lir::Feature::I128Arith),
        "mixed i64 + u64 (SignedBits(128)) should use I128Arith: {chain_features:?}"
    );
}

#[test]
fn portable_lir_keeps_analysis_diagnostics_on_success() {
    let output = emit_portable_lir_document("main.fab", scalar_source(), config()).expect("emit");
    assert!(
        output
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error())
    );
    assert!(!output.text.is_empty());
}

#[test]
fn portable_lir_freshness_stamp_covers_schema_target_body_and_digests() {
    let a = vec!["a".to_owned(), "b".to_owned()];
    let b = vec!["b".to_owned(), "a".to_owned()];
    let base = portable_lir_freshness_stamp("main {}\n", &a);
    assert_eq!(
        base,
        portable_lir_freshness_stamp("main {}\n", &b),
        "digest order must not matter"
    );
    assert_ne!(
        base,
        portable_lir_freshness_stamp("main { let signed x ← 1 }\n", &a),
        "stamp must change with authored body"
    );
    assert_ne!(
        base,
        portable_lir_freshness_stamp("main {}\n", &["ab".to_owned()]),
        "digests must be length-prefixed against concatenation"
    );
    assert_ne!(
        base,
        portable_lir_freshness_stamp_for(
            radix_lir::sexp::SCHEMA_VERSION + 1,
            "clif-host",
            "main {}\n",
            &a
        ),
        "stamp must change with schema version"
    );
    assert_ne!(
        base,
        portable_lir_freshness_stamp_for(
            radix_lir::sexp::SCHEMA_VERSION,
            "aarch64-apple-darwin",
            "main {}\n",
            &a
        ),
        "stamp must change with target profile"
    );

    let default_profile = super::PortableLirProfile::clif_host();
    assert_eq!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&default_profile, "main {}\n", &a),
        "default helper must match explicit clif-host profile"
    );

    let mut ptr4 = default_profile.clone();
    ptr4.ptr_bytes = 4;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&ptr4, "main {}\n", &a)
    );

    let mut big_endian = default_profile.clone();
    big_endian.endian = radix_lir::Endian::Big;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&big_endian, "main {}\n", &a)
    );

    let mut align32 = default_profile.clone();
    align32.stack_align = 32;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&align32, "main {}\n", &a)
    );

    let mut red_zone = default_profile.clone();
    red_zone.red_zone_bytes = 128;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&red_zone, "main {}\n", &a)
    );

    let mut simd32 = default_profile.clone();
    simd32.simd_bytes = 32;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&simd32, "main {}\n", &a)
    );

    let mut max_rets = default_profile.clone();
    max_rets.max_fast_returns = 1;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&max_rets, "main {}\n", &a)
    );

    let mut cc_c = default_profile.clone();
    cc_c.call_conv = radix_lir::CallConv::PlatformC.name();
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&cc_c, "main {}\n", &a)
    );

    let mut layout2 = default_profile.clone();
    layout2.layout_version = 2;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&layout2, "main {}\n", &a)
    );

    let mut less_features = default_profile.clone();
    less_features.features.retain(|f| *f != "fma");
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&less_features, "main {}\n", &a)
    );

    let mut arena = default_profile.clone();
    arena.thread_arena = !arena.thread_arena;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&arena, "main {}\n", &a)
    );

    let mut inline_rt = default_profile.clone();
    inline_rt.inline_host_rt = !inline_rt.inline_host_rt;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&inline_rt, "main {}\n", &a)
    );

    let mut helpers = default_profile;
    helpers.infer_kernel_helpers = !helpers.infer_kernel_helpers;
    assert_ne!(
        base,
        super::portable_lir_freshness_stamp_for_profile(&helpers, "main {}\n", &a)
    );
    #[cfg(feature = "hir-fhir")]
    assert_ne!(
        base,
        crate::driver::portable_hir_freshness_stamp("main {}\n", &a),
        "LIR stamp must be domain-separated from HIR stamp"
    );
}

#[test]
fn portable_lir_cache_splice_append_replace_and_byte_identical_on_fresh() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dual.fab");
    let original = concat!(
        "+++ toml\r\n",
        "# keep metadata comment\r\n",
        "locale = \"la\"\r\n",
        "\r\n",
        "+++ faber\r\n",
        "functio saluta() {}\r\n",
        "\r\n",
        "+++ faber test\r\n",
        "probatio \"keep\" {\r\n",
        "    adfirma 1 ≡ 1\r\n",
        "}\r\n",
    );
    std::fs::write(&path, original).expect("write");

    let _ = take_lir_section_cache_hits();
    let first = refresh_portable_lir_cache(&config(), &path, original).expect("first cache");
    assert_eq!(take_lir_section_cache_hits(), 0, "first refresh must lower");
    assert!(
        first.text.starts_with(original),
        "preserve prefix bytes verbatim"
    );
    let split = split_frontmatter(&first.text).expect("split");
    let lir = split.lir_section().expect("lir section");
    let first_stamp = lir.digest.expect("stamp").to_owned();
    assert!(lir.content.contains("(schema 1)"), "{}", lir.content);
    let program = decode(lir.content).expect("decode cached LIR");
    validate(&program).expect("validate cached LIR");

    // Second refresh on fresh cache must hit cache and remain byte-identical.
    let second = refresh_portable_lir_cache(&config(), &path, &first.text).expect("second cache");
    assert_eq!(
        take_lir_section_cache_hits(),
        1,
        "fresh cache must not re-lower"
    );
    assert_eq!(
        second.text, first.text,
        "fresh section must stay byte-identical"
    );

    // A fresh custom-formatted valid LIR section with matching stamp is also left byte-identical.
    let sentinel = format!("  {}", minimal_valid_lir_payload("sentinel_keep_me"));
    let fresh_custom =
        splice_lir_section(original, Some(&first_stamp), &sentinel).expect("splice custom");
    let kept =
        refresh_portable_lir_cache(&config(), &path, &fresh_custom).expect("keep fresh custom");
    assert_eq!(
        take_lir_section_cache_hits(),
        1,
        "fresh custom LIR must hit cache"
    );
    assert_eq!(
        kept.text, fresh_custom,
        "fresh section must be left byte-identical"
    );

    // Stale stamp is dropped and re-emitted with a fresh stamp.
    let stale_stamp = "ab".repeat(32);
    let stale_doc =
        splice_lir_section(&first.text, Some(&stale_stamp), &sentinel).expect("splice stale");
    let refreshed =
        refresh_portable_lir_cache(&config(), &path, &stale_doc).expect("refresh stale");
    assert_eq!(
        take_lir_section_cache_hits(),
        0,
        "stale section must re-lower"
    );
    let split_ref = split_frontmatter(&refreshed.text).expect("split refreshed");
    assert_eq!(
        split_ref
            .ir_sections()
            .into_iter()
            .filter(|s| s.kind == SexpIrKind::Lir)
            .count(),
        1
    );
    assert_eq!(
        split_ref.lir_section().expect("lir").digest,
        Some(first_stamp.as_str())
    );
    assert!(
        !split_ref
            .lir_section()
            .expect("lir")
            .content
            .contains("sentinel_keep_me")
    );

    // Unstamped `+++ sexp lir` is treated as stale and replaced with a stamped section.
    let bare_doc = splice_lir_section(original, None, &sentinel).expect("splice bare");
    let from_bare = refresh_portable_lir_cache(&config(), &path, &bare_doc).expect("refresh bare");
    assert_eq!(
        take_lir_section_cache_hits(),
        0,
        "unstamped section must re-lower"
    );
    let split_bare = split_frontmatter(&from_bare.text).expect("split bare");
    assert_eq!(
        split_bare.lir_section().expect("lir").digest,
        Some(first_stamp.as_str())
    );

    // Matching stamp with malformed payload is dropped and re-emitted.
    let broken_doc = splice_lir_section(original, Some(&first_stamp), "(not-valid-lir)\n")
        .expect("splice broken");
    let repaired =
        refresh_portable_lir_cache(&config(), &path, &broken_doc).expect("repair broken");
    assert_eq!(
        take_lir_section_cache_hits(),
        0,
        "malformed section must re-lower"
    );
    let split_rep = split_frontmatter(&repaired.text).expect("split repaired");
    assert_eq!(
        split_rep.lir_section().expect("lir").digest,
        Some(first_stamp.as_str())
    );
    assert!(decode(split_rep.lir_section().expect("lir").content).is_ok());
}

#[test]
fn portable_lir_cache_splices_ahead_of_lean_sections_and_handles_no_trailing_newline() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");

    let lean_path = dir.path().join("with_lean.fab");
    let lean_hex = "b".repeat(64);
    let with_lean = format!(
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio saluta() {{}}\n\n+++ lean model sha256:{lean_hex}\ndef saluta : Unit := ()\n\n+++ lean proof\ntheorem ok : True := by trivial\n"
    );
    std::fs::write(&lean_path, &with_lean).expect("write");
    let _ = take_lir_section_cache_hits();
    let spliced =
        refresh_portable_lir_cache(&config(), &lean_path, &with_lean).expect("cache before lean");
    let split = split_frontmatter(&spliced.text).expect("split");
    let lir = split.lir_section().expect("lir");
    let model = split.lean_model_section().expect("lean model");
    let proof = split.lean_proof_section().expect("lean proof");
    assert!(
        lir.byte_offset < model.byte_offset,
        "LIR must splice ahead of lean model"
    );
    assert!(
        model.byte_offset < proof.byte_offset,
        "lean model must stay ahead of lean proof"
    );

    let no_nl_path = dir.path().join("no_nl.fab");
    let no_nl = "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio saluta() {}";
    std::fs::write(&no_nl_path, no_nl).expect("write");
    let first = refresh_portable_lir_cache(&config(), &no_nl_path, no_nl).expect("first no_nl");
    let _ = take_lir_section_cache_hits();
    let second =
        refresh_portable_lir_cache(&config(), &no_nl_path, &first.text).expect("second no_nl");
    assert_eq!(
        take_lir_section_cache_hits(),
        1,
        "no-trailing-newline stamp must be immediately fresh"
    );
    assert_eq!(second.text, first.text);
}

#[test]
fn portable_lir_cache_stamp_tracks_imported_interface_digests() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let provider_path = dir.path().join("provider.fab");
    let path = dir.path().join("dual.fab");
    std::fs::write(
        &provider_path,
        "@ public\nfn double(signed x) → signed {\n    return x + x\n}\n",
    )
    .expect("write provider");
    let original = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"./provider\" let provider\n",
        "fn compute() → signed {\n",
        "    return 42\n",
        "}\n",
    );
    std::fs::write(&path, original).expect("write");
    let stamp_of = |text: &str| {
        split_frontmatter(text)
            .expect("split")
            .lir_section()
            .expect("lir section")
            .digest
            .expect("stamp")
            .to_owned()
    };

    let _ = take_lir_section_cache_hits();
    let first = refresh_portable_lir_cache(&config(), &path, original).expect("first cache");
    let initial = stamp_of(&first.text);

    // Provider body-only refactor keeps exports identical, so the stamp does not move
    // and the cached LIR section is left byte-identical without re-lowering.
    std::fs::write(
        &provider_path,
        "# body-only refactor\n\n@ public\nfn double(signed x) → signed {\n    let signed y ← x * 2\n    return y\n}\n",
    )
    .expect("rewrite provider");
    let second = refresh_portable_lir_cache(&config(), &path, &first.text).expect("second cache");
    assert_eq!(
        take_lir_section_cache_hits(),
        1,
        "body-only provider edit must stay fresh"
    );
    assert_eq!(stamp_of(&second.text), initial);
    assert_eq!(second.text, first.text);

    // Adding a public export changes the imported-interface digest, so the stamp moves
    // and the stale section is dropped and re-emitted.
    std::fs::write(
        &provider_path,
        "@ public\nfn double(signed x) → signed {\n    return x + x\n}\n\n@ public\nfn extra() → signed {\n    return 1\n}\n",
    )
    .expect("rewrite provider");
    let third = refresh_portable_lir_cache(&config(), &path, &second.text).expect("third cache");
    assert_eq!(
        take_lir_section_cache_hits(),
        0,
        "interface change must invalidate cache"
    );
    assert_ne!(stamp_of(&third.text), initial);
}

#[test]
fn portable_lir_cache_refuses_unproven_imports_and_source_less_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dual.fab");
    let unproven = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"./unproven\" let gone\n",
        "fn compute() → signed {\n",
        "    return 1\n",
        "}\n",
    );
    std::fs::write(&path, unproven).expect("write");
    let errors = refresh_portable_lir_cache(&config(), &path, unproven)
        .err()
        .expect("unproven import must refuse refresh");
    assert_eq!(
        errors,
        vec![format!(
            "error: `{}` cannot compute a portable LIR freshness stamp for imports outside the portable contract",
            path.display()
        )]
    );

    let source_less = "+++ sexp lir\n(lir (schema 1))\n";
    let errors = refresh_portable_lir_cache(&config(), &path, source_less)
        .err()
        .expect("source-less file must refuse refresh");
    assert!(errors[0].contains("no authored Faber source"), "{errors:?}");
}

#[test]
fn portable_lir_emit_skips_relowering_when_section_is_fresh() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("cached.fab");
    std::fs::write(&path, scalar_source()).expect("write");

    let cached_doc = refresh_portable_lir_cache(&config(), &path, scalar_source()).expect("cache");
    let _ = take_lir_section_cache_hits();
    let emitted = emit_portable_lir_document(path.to_str().unwrap(), &cached_doc.text, config())
        .expect("emit from fresh cache");
    assert_eq!(
        take_lir_section_cache_hits(),
        1,
        "emit on fresh LIR section must not re-lower"
    );
    let fresh_emitted =
        emit_portable_lir_document("fresh.fab", scalar_source(), config()).expect("emit fresh");
    assert_eq!(emitted.text, fresh_emitted.text);

    // Behavioral proof that lowering is genuinely bypassed: the authored body uses
    // `set<int>`, which passes analysis cleanly but `radix-lir-lower` refuses. With a
    // matching fresh stamp and a valid target-free LIR payload, `emit_portable_lir_document`
    // returns the cached payload without invoking MIR or LIR lowering.
    let unsupported_body_doc = "+++ toml\nlocale = \"en\"\n\n+++ faber\nfn keep(set<signed> items) → set<signed> {\n    return items\n}\n";
    let split = split_frontmatter(unsupported_body_doc).expect("split");
    let stamp = portable_lir_freshness_stamp(split.body, &[]);
    let sentinel_payload = minimal_valid_lir_payload("cached_without_lowering");
    let stamped_doc =
        splice_lir_section(unsupported_body_doc, Some(&stamp), &sentinel_payload).expect("splice");

    let _ = take_lir_section_cache_hits();
    let reused = emit_portable_lir_document("bypass.fab", &stamped_doc, config())
        .expect("fresh section must bypass unsupported MIR/LIR lowering");
    assert_eq!(take_lir_section_cache_hits(), 1);
    assert!(
        reused.text.contains("cached_without_lowering"),
        "{}",
        reused.text
    );

    // Once the body changes (stale stamp), emit falls back to lowering and refuses `set<int>`.
    let edited = stamped_doc.replace("return items", "return items ");
    let err = emit_portable_lir_document("bypass.fab", &edited, config())
        .expect_err("stale stamp must fall back to lowering and refuse unsupported MIR");
    assert_eq!(take_lir_section_cache_hits(), 0);
    assert!(
        err.join("\n").contains("unsupported MIR feature"),
        "{err:?}"
    );
}

#[test]
fn analysis_classifies_present_lir_section_as_ignored_like_other_non_hir_tiers() {
    assert_eq!(SexpIrKind::Lir.analysis_role(), SexpIrAnalysisRole::Ignored);
    assert_eq!(SexpIrKind::Air.analysis_role(), SexpIrAnalysisRole::Ignored);
    assert_eq!(SexpIrKind::Mir.analysis_role(), SexpIrAnalysisRole::Ignored);
    assert_eq!(SexpIrKind::Kir.analysis_role(), SexpIrAnalysisRole::Ignored);
    assert_eq!(SexpIrKind::Hir.analysis_role(), SexpIrAnalysisRole::Used);

    let session = Session::new(config());
    let bare = analyze_source(
        &session,
        "main.fab",
        scalar_source(),
        AnalyzeRequest::default(),
    )
    .expect("bare source analyzes");

    // Dual document with a valid stamped LIR section OR a stale/malformed LIR section
    // analyzes the authored body identically because analysis ignores LIR sections.
    let fake_stamp = "e".repeat(64);
    for doc in [
        splice_lir_section(
            scalar_source(),
            Some(&fake_stamp),
            &minimal_valid_lir_payload("ignored"),
        )
        .expect("valid stamped"),
        splice_lir_section(scalar_source(), Some(&fake_stamp), "(malformed lir)\n")
            .expect("malformed stamped"),
        splice_lir_section(scalar_source(), None, "(unstamped lir)\n").expect("unstamped"),
    ] {
        let analyzed = analyze_source(&session, "main.fab", &doc, AnalyzeRequest::default())
            .expect("present LIR section must be ignored by source analysis");
        assert_eq!(analyzed.hir.items.len(), bare.hir.items.len());
    }

    // Source-less LIR-only document is rejected just like source-less AIR/MIR/KIR.
    let lir_only = format!("+++ sexp lir\n{}", minimal_valid_lir_payload("only"));
    let Err(diagnostics) =
        analyze_source(&session, "only.fab", &lir_only, AnalyzeRequest::default())
    else {
        panic!("source-less LIR document must not analyze as an empty program");
    };
    assert!(!diagnostics.is_empty());
}

#[test]
fn portable_lir_rejects_matching_stamp_invalid_memory_alignment() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("invalid_align.fab");
    std::fs::write(&path, scalar_source()).expect("write");

    let split = split_frontmatter(scalar_source()).expect("split");
    let stamp = portable_lir_freshness_stamp(split.body, &[]);
    let fresh_emitted =
        emit_portable_lir_document("fresh.fab", scalar_source(), config()).expect("emit fresh");

    let encode_payload = |program: &radix_lir::Program| {
        let mut encoded = radix_lir::sexp::encode(program).to_string_pretty();
        if !encoded.ends_with('\n') {
            encoded.push('\n');
        }
        encoded
    };
    let poisoned_store = radix_lir::Program {
        name: "poison_invalid_align_store".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![radix_lir::Function {
            id: radix_lir::FuncId(0),
            name: "poison_invalid_align_store".to_owned(),
            sig: radix_lir::Sig {
                params: vec![radix_lir::Ty::Ptr, radix_lir::Ty::I32],
                rets: vec![],
                cc: radix_lir::CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![radix_lir::Block {
                id: radix_lir::BlockId(0),
                hint: radix_lir::BlockHint::Normal,
                params: vec![
                    (radix_lir::ValId(0), radix_lir::Ty::Ptr),
                    (radix_lir::ValId(1), radix_lir::Ty::I32),
                ],
                insts: vec![radix_lir::Inst {
                    results: vec![],
                    op: radix_lir::Op::Store {
                        addr: radix_lir::ValId(0),
                        offset: 0,
                        val: radix_lir::ValId(1),
                        flags: radix_lir::MemFlags::volatile(radix_lir::AlignFact::Bytes(3)),
                    },
                }],
                term: radix_lir::Term::Return { vals: vec![] },
            }],
        }],
    };
    let poisoned_load = radix_lir::Program {
        name: "poison_invalid_align_load".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![radix_lir::Function {
            id: radix_lir::FuncId(0),
            name: "poison_invalid_align_load".to_owned(),
            sig: radix_lir::Sig {
                params: vec![radix_lir::Ty::Ptr],
                rets: vec![radix_lir::Ty::I32],
                cc: radix_lir::CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![radix_lir::Block {
                id: radix_lir::BlockId(0),
                hint: radix_lir::BlockHint::Normal,
                params: vec![(radix_lir::ValId(0), radix_lir::Ty::Ptr)],
                insts: vec![radix_lir::Inst {
                    results: vec![(radix_lir::ValId(1), radix_lir::Ty::I32)],
                    op: radix_lir::Op::Load {
                        addr: radix_lir::ValId(0),
                        offset: 0,
                        ty: radix_lir::Ty::I32,
                        flags: radix_lir::MemFlags {
                            align: radix_lir::AlignFact::Bytes(0),
                            volatile: false,
                        },
                    },
                }],
                term: radix_lir::Term::Return {
                    vals: vec![radix_lir::ValId(1)],
                },
            }],
        }],
    };

    for (poisoned, expected_align) in [(poisoned_store, 3_u32), (poisoned_load, 0_u32)] {
        let payload = encode_payload(&poisoned);
        let decoded = decode(&payload).expect("codec accepts invalid explicit align");
        let errs = validate(&decoded).expect_err("validator must reject invalid explicit align");
        assert!(errs.iter().any(|err| matches!(
            err,
            radix_lir::ValidationError::InvalidMemAlign { align, .. } if *align == expected_align
        )));

        let poisoned_doc =
            splice_lir_section(scalar_source(), Some(&stamp), &payload).expect("splice poisoned");

        // Matching stamp with invalid alignment must not hit cache and must lower fresh on emit.
        let _ = take_lir_section_cache_hits();
        let emitted = emit_portable_lir_document(path.to_str().unwrap(), &poisoned_doc, config())
            .expect("emit must fall back to fresh lowering");
        assert_eq!(
            take_lir_section_cache_hits(),
            0,
            "invalid explicit alignment must produce zero cache hits on emit"
        );
        assert_eq!(
            emitted.text, fresh_emitted.text,
            "emit must return freshly lowered LIR"
        );
        assert!(
            !emitted.text.contains("poison_invalid_align"),
            "{}",
            emitted.text
        );

        // Matching stamp with invalid alignment must produce zero hits and be replaced on refresh.
        let _ = take_lir_section_cache_hits();
        let refreshed = refresh_portable_lir_cache(&config(), &path, &poisoned_doc)
            .expect("refresh must replace invalid cache");
        assert_eq!(
            take_lir_section_cache_hits(),
            0,
            "invalid explicit alignment must produce zero cache hits on refresh"
        );
        let split_ref = split_frontmatter(&refreshed.text).expect("split refreshed");
        let lir_ref = split_ref.lir_section().expect("refreshed lir section");
        assert_eq!(lir_ref.digest, Some(stamp.as_str()));
        assert!(
            !lir_ref.content.contains("poison_invalid_align"),
            "{}",
            lir_ref.content
        );
        let refreshed_program = decode(lir_ref.content).expect("decode refreshed LIR");
        validate(&refreshed_program).expect("refreshed LIR must validate");

        // The replaced section is now valid and fresh on the next refresh.
        let _ = take_lir_section_cache_hits();
        let reused = refresh_portable_lir_cache(&config(), &path, &refreshed.text)
            .expect("reuse replaced cache");
        assert_eq!(
            take_lir_section_cache_hits(),
            1,
            "replaced cache must be fresh"
        );
        assert_eq!(reused.text, refreshed.text);
    }
}

#[test]
fn portable_lir_replaces_legacy_target_field_once_under_matching_stamp() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("legacy_target.fab");
    std::fs::write(&path, scalar_source()).expect("write");

    let fresh_emitted =
        emit_portable_lir_document("fresh.fab", scalar_source(), config()).expect("emit fresh");
    let fresh_cached =
        refresh_portable_lir_cache(&config(), &path, scalar_source()).expect("seed fresh cache");
    let fresh_split = split_frontmatter(&fresh_cached.text).expect("split fresh");
    let fresh_lir = fresh_split.lir_section().expect("fresh lir section");
    let stamp = fresh_lir.digest.expect("stamp").to_owned();

    // Inject the retired `(target "clif-host")` field into an otherwise valid schema-1 payload
    // while keeping the exact matching freshness stamp.
    let legacy_payload =
        fresh_lir
            .content
            .replacen("(schema 1)", "(schema 1) (target \"clif-host\")", 1);
    assert_ne!(
        legacy_payload, fresh_lir.content,
        "fixture must contain (schema 1)"
    );
    assert_eq!(
        decode(&legacy_payload),
        Err(radix_lir::sexp::CodecError::LegacyTargetField),
        "decoder must refuse legacy (target ...) envelope"
    );
    let stripped = legacy_payload.replacen(" (target \"clif-host\")", "", 1);
    validate(&decode(&stripped).expect("payload without legacy target decodes"))
        .expect("payload without legacy target validates");

    let legacy_doc =
        splice_lir_section(scalar_source(), Some(&stamp), &legacy_payload).expect("splice legacy");
    assert_eq!(
        split_frontmatter(&legacy_doc)
            .expect("split legacy")
            .lir_section()
            .expect("legacy lir section")
            .digest,
        Some(stamp.as_str())
    );

    // Emit ignores the legacy payload (0 cache hits) and emits clean target-free schema-1 LIR.
    let _ = take_lir_section_cache_hits();
    let emitted = emit_portable_lir_document(path.to_str().unwrap(), &legacy_doc, config())
        .expect("emit must fall back to fresh lowering on legacy target field");
    assert_eq!(
        take_lir_section_cache_hits(),
        0,
        "legacy (target ...) payload must produce zero cache hits on emit"
    );
    assert_eq!(emitted.text, fresh_emitted.text);
    assert!(!emitted.text.contains("(target"), "{}", emitted.text);
    assert_target_free_lir(&emitted.text).expect("emitted LIR must be target-free");

    // First refresh replaces the legacy section once with clean target-free schema-1 LIR.
    let _ = take_lir_section_cache_hits();
    let refreshed = refresh_portable_lir_cache(&config(), &path, &legacy_doc)
        .expect("refresh must replace legacy target payload");
    assert_eq!(
        take_lir_section_cache_hits(),
        0,
        "legacy (target ...) payload must produce zero cache hits on refresh"
    );
    let split_ref = split_frontmatter(&refreshed.text).expect("split refreshed");
    let lir_ref = split_ref.lir_section().expect("refreshed lir section");
    assert_eq!(lir_ref.digest, Some(stamp.as_str()));
    assert!(!lir_ref.content.contains("(target"), "{}", lir_ref.content);
    assert_eq!(refreshed.text, fresh_cached.text);
    validate(&decode(lir_ref.content).expect("decode refreshed LIR"))
        .expect("validate refreshed LIR");

    // Subsequent refresh and emit hit cache cleanly without re-lowering.
    let _ = take_lir_section_cache_hits();
    let reused = refresh_portable_lir_cache(&config(), &path, &refreshed.text)
        .expect("reuse replaced cache");
    assert_eq!(
        take_lir_section_cache_hits(),
        1,
        "replaced cache must be fresh on refresh"
    );
    assert_eq!(reused.text, refreshed.text);

    let _ = take_lir_section_cache_hits();
    let emitted_after =
        emit_portable_lir_document(path.to_str().unwrap(), &refreshed.text, config())
            .expect("emit from replaced cache");
    assert_eq!(
        take_lir_section_cache_hits(),
        1,
        "replaced cache must be fresh on emit"
    );
    assert_eq!(emitted_after.text, fresh_emitted.text);
}

#[test]
fn portable_lir_lowers_and_runs_enums_payload_unions_shared_fields_and_type_patterns() {
    let source = r#"+++ toml
locale = "en"

+++ faber
enum Color {
    Red,
    Green,
    Blue
}

union Expr {
    @ shared
    signed weight

    Num {
        signed value
    },
    Add {
        signed left
        signed right
    }
}

class Formal {
    let signed code
}

class Casual {
    let signed code
}

fn color_score(Color c) → signed {
    if c ≡ Color.Green {
        return 20
    }
    match all c {
        case Red {
            return 10
        }
        case Green {
            return 99
        }
        case Blue {
            return 30
        }
    }
}

fn eval_expr(Expr e) → signed {
    let signed w ← e.weight
    match all e {
        case Num let weight, value {
            let signed s ← w + weight
            return s + value
        }
        case Add let weight, left, right {
            let signed s1 ← w + weight
            let signed s2 ← left + right
            return s1 + s2
        }
    }
}

fn classify(Formal ∪ Casual u) → signed {
    match u {
        case Formal let f {
            return f.code * 10
        }
        case Casual let c {
            return c.code + 1
        }
    }
}

fn answer() → signed {
    let signed c1 ← color_score(Color.Red)
    let signed c2 ← color_score(Color.Green)
    let signed c3 ← color_score(Color.Blue)
    let Expr e1 ← variant Num { weight ← 5, value ← 7 }
    let Expr e2 ← variant Add { weight ← 3, left ← 11, right ← 13 }
    let Formal f ← Formal { code ← 4 }
    let Casual k ← Casual { code ← 6 }
    let signed cs ← c1 + c2
    let signed cs2 ← cs + c3
    let signed es ← eval_expr(e1) + eval_expr(e2)
    let signed us ← classify(f) + classify(k)
    let signed tot ← cs2 + es
    return tot + us
}
"#;
    let output = emit_portable_lir_document("adt.fab", source, config())
        .expect("enum/union/type-pattern program lowers cleanly to portable LIR");
    let payload = output
        .text
        .strip_prefix("+++ sexp lir\n")
        .expect("standalone LIR header");
    let program = decode(payload).expect("decode LIR");
    validate(&program).expect("validate decoded LIR");

    for expected_name in ["color_score", "eval_expr", "classify", "answer"] {
        assert!(
            program.entries.iter().any(|e| e.name == expected_name),
            "missing exported entry `{expected_name}` in {:?}",
            program.entries
        );
    }
    assert!(
        !output.text.contains("i128"),
        "expected pure <=64-bit LIR without i128:\n{}",
        output.text
    );
}
