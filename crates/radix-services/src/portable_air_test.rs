//! Service tests for portable AIR document emission.

use std::sync::Mutex;

use super::{
    AIR_TRANSFORM_SEQUENCE, PortableAirProfile, emit_portable_air_document,
    portable_air_freshness_stamp, portable_air_freshness_stamp_for_profile,
    refresh_portable_air_cache, take_air_section_cache_hits,
};
use crate::driver::{Config, splice_air_section, split_frontmatter};

static CACHE_HIT_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn portable_air_emits_schema_v1_document_for_primal() {
    let source = r#"+++
locale = "en"
+++
@ faber { lane = "air" }
fn scale_sum(tf32[2] x) → f32 {
    return (x + x).sum()
}

main {
    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]
    let _ out ← scale_sum(x)
}
"#;
    let output = emit_portable_air_document(
        "primal.fab",
        source,
        Config::default().with_dev_locale_root(),
    )
    .expect("emit AIR document");
    assert!(output.text.starts_with("+++ sexp air\n"), "{}", output.text);
    assert!(output.text.contains("(schema 1)"), "{}", output.text);
    assert!(output.text.contains("functions"), "{}", output.text);
    assert!(output.text.contains("scale_sum"), "{}", output.text);
}

#[test]
fn portable_air_emits_companions_for_backward() {
    let source = r#"+++
locale = "en"
+++
@ faber { lane = "air" }
@ faber backward "f_bwd"
fn f(tf32[2] x) → f32 {
    return x.sum()
}

main {
    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]
    let _ grads ← f_bwd(x, 1.0)
}
"#;
    let output = emit_portable_air_document(
        "backward.fab",
        source,
        Config::default().with_dev_locale_root(),
    )
    .expect("emit AIR with companions");
    assert!(output.text.contains("companions"), "{}", output.text);
    assert!(output.text.contains("f_bwd"), "{}", output.text);
    assert!(output.text.contains("tuple"), "{}", output.text);
}

#[test]
fn portable_air_cache_splice_append_replace_idempotent() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dual.fab");
    let original = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "@ faber { lane = \"air\" }\n",
        "fn scale_sum(tf32[2] x) → f32 {\n",
        "    return (x + x).sum()\n",
        "}\n",
        "\n",
        "main {\n",
        "    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\n",
        "    let _ out ← scale_sum(x)\n",
        "}\n",
        "\n",
        "+++ faber test\n",
        "test \"keep\" {\n",
        "    assert 1 ≡ 1\n",
        "}\n",
    );
    std::fs::write(&path, original).expect("write");
    let config = Config::default().with_dev_locale_root();
    let _ = take_air_section_cache_hits();
    let first = refresh_portable_air_cache(&config, &path, original).expect("first cache");
    assert_eq!(take_air_section_cache_hits(), 0, "first refresh must lower");
    assert!(first.text.starts_with(original), "preserve prefix");
    let split = split_frontmatter(&first.text).expect("split");
    let air = split.air_section().expect("air section");
    let stamp = air.digest.expect("stamp").to_owned();
    assert!(!air.content.trim().is_empty());

    let second = refresh_portable_air_cache(&config, &path, &first.text).expect("second cache");
    assert_eq!(
        take_air_section_cache_hits(),
        1,
        "second refresh must hit cache"
    );
    assert_eq!(second.text, first.text, "idempotent");

    let fake_stamp = "ab".repeat(32);
    let spliced = splice_air_section(&first.text, Some(&fake_stamp), "(air (schema 1))\n")
        .expect("manual replace");
    let split_replaced = split_frontmatter(&spliced).expect("split replaced");
    assert_eq!(split_replaced.ir_sections().len(), 1);
    assert_eq!(
        split_replaced.air_section().expect("air").digest,
        Some(fake_stamp.as_str())
    );
    assert_ne!(stamp, fake_stamp);
}

#[test]
fn portable_air_cache_stamp_tracks_imported_interface_digests() {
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
        "    return provider.double(21)\n",
        "}\n",
        "\n",
        "@ faber { lane = \"air\" }\n",
        "fn scale_sum(tf32[2] x) → f32 {\n",
        "    return (x + x).sum()\n",
        "}\n",
        "\n",
        "main {\n",
        "    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\n",
        "    let _ out ← scale_sum(x)\n",
        "    let _ n ← compute()\n",
        "}\n",
    );
    std::fs::write(&path, original).expect("write");
    let config = Config::default().with_dev_locale_root();
    let stamp_of = |text: &str| {
        split_frontmatter(text)
            .expect("split")
            .air_section()
            .expect("air section")
            .digest
            .expect("stamp")
            .to_owned()
    };
    let _ = take_air_section_cache_hits();
    let first = refresh_portable_air_cache(&config, &path, original).expect("first cache");
    let initial = stamp_of(&first.text);
    assert_eq!(
        take_air_section_cache_hits(),
        0,
        "initial refresh must lower"
    );

    // Provider body-only refactor: exports unchanged, so the normalized
    // imported interface and the stamp over it must not move.
    std::fs::write(
        &provider_path,
        "# body-only refactor with extra lines\n\n@ public\nfn double(signed x) → signed {\n    let signed y ← x * 2\n    return y\n}\n",
    )
    .expect("rewrite provider");
    let second = refresh_portable_air_cache(&config, &path, &first.text).expect("second cache");
    assert_eq!(
        take_air_section_cache_hits(),
        1,
        "body-only provider edit must hit cache"
    );
    assert_eq!(
        stamp_of(&second.text),
        initial,
        "body-only provider edit must keep the stamp"
    );
    assert_eq!(
        second.text, first.text,
        "body-only provider edit must stay byte-identical"
    );

    // A new public export changes the imported interface digest, so the stamp
    // must move even though the authored body is byte-identical.
    std::fs::write(
        &provider_path,
        "@ public\nfn double(signed x) → signed {\n    return x + x\n}\n\n@ public\nfn extra() → signed {\n    return 1\n}\n",
    )
    .expect("rewrite provider");
    let third = refresh_portable_air_cache(&config, &path, &second.text).expect("third cache");
    assert_eq!(
        take_air_section_cache_hits(),
        0,
        "imported-interface change must miss cache"
    );
    assert_ne!(
        stamp_of(&third.text),
        initial,
        "imported-interface change must move the stamp"
    );
}

#[test]
fn portable_air_freshness_stamp_changes_with_body() {
    let a = portable_air_freshness_stamp("main {}\n", &[]);
    let b = portable_air_freshness_stamp("main { let signed x ← 1 }\n", &[]);
    assert_ne!(a, b);
    assert_eq!(a, portable_air_freshness_stamp("main {}\n", &[]));
}

#[test]
fn portable_air_cache_refuses_unproven_imports() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let provider_path = dir.path().join("provider.fab");
    std::fs::write(
        &provider_path,
        "@ public\nfn double(signed x) → signed {\n    return x + x\n}\n",
    )
    .expect("write provider");
    let path = dir.path().join("dual.fab");
    // WHY: a direct import the contract cannot prove (here: no resolvable
    // provider, so no installed interface) still passes analysis when its
    // binding stays unused. The stamp step is then the only guard against
    // splicing a stamp that silently ignores the import, so the refresh must
    // refuse; the same program with a proven sibling import still refreshes.
    let document = |import: &str| {
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n{import}@ faber {{ lane = \"air\" }}\nfn scale_sum(tf32[2] x) → f32 {{\n    return (x + x).sum()\n}}\n\nmain {{\n    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\n    let _ out ← scale_sum(x)\n}}\n"
        )
    };
    let config = Config::default().with_dev_locale_root();

    let unproven = document("import from \"./unproven\" let gone\n");
    std::fs::write(&path, &unproven).expect("write");
    let errors = refresh_portable_air_cache(&config, &path, &unproven)
        .err()
        .expect("an unproven import must refuse the refresh");
    assert_eq!(
        errors,
        vec![format!(
            "error: `{}` cannot compute a portable AIR freshness stamp for imports outside the portable contract",
            path.display()
        )],
        "the refusal must name the file and fire instead of splicing a stamp"
    );

    let proven = document("import from \"./provider\" let provider\n");
    std::fs::write(&path, &proven).expect("rewrite");
    let refreshed = refresh_portable_air_cache(&config, &path, &proven)
        .expect("a proven import still refreshes");
    assert!(refreshed.text.contains("sha256:"), "{}", refreshed.text);
}

#[test]
fn portable_air_mixed_companion_order() {
    use crate::air::{AirFunctionId, AirOriginRole, AirValueId};
    let source = r#"+++
locale = "en"
+++
@ faber { lane = "air" }
fn g(tf32[2] x) → f32 { return x.sum() }
@ faber { lane = "air" }
@ faber backward "f_bwd"
fn f(tf32[2] x) → f32 { return g(x) }
main {}
"#;
    let output = emit_portable_air_document(
        "mixed.fab",
        source,
        Config::default().with_dev_locale_root(),
    )
    .expect("emit mixed companions");
    let split = split_frontmatter(&output.text).expect("split output");
    let mut interner = radix_lexer::Interner::new();
    let doc = crate::air::sexp::decode_document_validated(
        split.air_section().expect("AIR section").content,
        &mut interner,
    )
    .expect("decode emitted AIR");
    let names: Vec<_> = doc
        .program
        .functions
        .iter()
        .map(|f| interner.resolve(f.name))
        .collect();
    assert_eq!(names, ["g", "f", "__backward_callee_1", "f_bwd"]);
    for (primal, backward) in [(0, 2), (1, 3)] {
        assert!(
            doc.companions
                .iter()
                .any(|link| link.primal == AirFunctionId(primal)
                    && link.backward == AirFunctionId(backward))
        );
        let body = &doc.program.functions[backward as usize].body;
        assert!(
            body.bindings.iter().any(|binding| binding.role
                == AirOriginRole::Vjp {
                    primal_fn: AirFunctionId(primal),
                    primal_bind: AirValueId(1)
                }),
            "missing VJP for f{primal} v1"
        );
    }
}

#[test]
fn portable_air_exact_materialize() {
    use crate::air::sexp::AirType;
    use crate::air::{AirExpr, AirLiteral};
    use radix_types::NumericWidth;
    let source = r#"+++
locale = "en"
+++
@ faber { lane = "air" }
fn decimal() → f32 { let f32 x ← 0.1 + 0.2 return x }
@ faber { lane = "air" }
fn symbolic() → f32 { let f32 x ← 2.0 * π return x }
main {}
"#;
    let output = emit_portable_air_document(
        "exact.fab",
        source,
        Config::default().with_dev_locale_root(),
    )
    .expect("emit exact AIR");
    let split = split_frontmatter(&output.text).unwrap();
    let mut interner = radix_lexer::Interner::new();
    let doc = crate::air::sexp::decode_document_validated(
        split.air_section().unwrap().content,
        &mut interner,
    )
    .unwrap();
    for function in &doc.program.functions {
        let bindings = &function.body.bindings;
        assert!(
            bindings
                .iter()
                .any(|b| matches!(b.expr, AirExpr::Literal(AirLiteral::ExactDec(_))))
        );
        let mat = bindings
            .iter()
            .find(|b| matches!(b.expr, AirExpr::Materialize { .. }))
            .expect("materialize");
        let AirExpr::Materialize { width, value } = mat.expr else {
            unreachable!()
        };
        assert_eq!(width, NumericWidth::F32);
        assert_eq!(
            doc.types[mat.ty.0 as usize],
            AirType::Width(NumericWidth::F32)
        );
        let operand = bindings.iter().find(|b| b.value == value).unwrap();
        assert!(matches!(operand.expr, AirExpr::Binary { .. }));
        assert_eq!(doc.types[operand.ty.0 as usize], AirType::Exact);
        for b in bindings
            .iter()
            .filter(|b| matches!(&b.expr, AirExpr::Literal(l) if l.is_exact()))
        {
            assert_eq!(doc.types[b.ty.0 as usize], AirType::Exact);
        }
    }
    assert!(
        doc.program
            .functions
            .iter()
            .flat_map(|f| &f.body.bindings)
            .any(|b| matches!(b.expr, AirExpr::Literal(AirLiteral::SymConst(_))))
    );
}

#[test]
fn portable_air_exact_materialize_nested() {
    use crate::air::{AirExpr, AirLiteral};
    use radix_types::TypeId;
    let source = r#"
@ radix lane "air"
functio pick(bivalens flag) → f32 {
    elige flag {
        casu verum { redde 0.1 + 0.2 }
        ceterum { redde 2.0 * π }
    }
}
"#;
    let pack = crate::locale::latin_locale_pack();
    let mut parse = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    let program = parse.program.expect("parse");
    let mut config = crate::semantic::PassConfig::for_target(crate::codegen::Target::MirWasm);
    config.locale_pack = Some(pack);
    config.fold_literal_floats = false;
    let result = crate::semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "{:?}", result.diagnostics);
    let mut air = crate::air::lower_program_with_origins(
        result.hir.as_ref().unwrap(),
        &result.radix_lanes,
        &parse.interner,
        &result.types,
        &result.air_forward_origins,
    )
    .expect("lower AIR");
    let exact = TypeId(u32::MAX);
    super::project_exact_block(&mut air.functions[0].body, &mut Default::default(), exact);
    let arms = air.functions[0]
        .body
        .bindings
        .iter()
        .find_map(|binding| match &binding.expr {
            AirExpr::Match { arms, .. } => Some(arms),
            _ => None,
        })
        .expect("match");
    for arm in arms {
        let mut block = &arm.body;
        while let Some(inner) = block
            .bindings
            .iter()
            .find_map(|binding| match &binding.expr {
                AirExpr::Block(inner) => Some(inner.as_ref()),
                _ => None,
            })
        {
            block = inner;
        }
        let bindings = &block.bindings;
        let mat = bindings
            .iter()
            .find(|binding| matches!(binding.expr, AirExpr::Materialize { .. }))
            .unwrap();
        let AirExpr::Materialize { value, .. } = mat.expr else {
            unreachable!()
        };
        let operand = bindings
            .iter()
            .find(|binding| binding.value == value)
            .unwrap();
        assert!(matches!(operand.expr, AirExpr::Binary { .. }));
        assert_eq!(operand.ty, exact);
        assert_ne!(mat.ty, exact);
        for leaf in bindings.iter().filter(|binding| {
            matches!(
                &binding.expr,
                AirExpr::Literal(AirLiteral::ExactDec(_) | AirLiteral::SymConst(_))
            )
        }) {
            assert_eq!(leaf.ty, exact);
        }
    }
}

#[test]
fn standalone_air_preserves_source_boundary() {
    let source = "@ faber lane \"air\"\nfn f(i32 x) → i32 { return x }\n";
    for extra in ["main {}", "fn host(i32 n) → i32 { return n }"] {
        let text = format!("{source}{extra}");
        let config = Config::default().with_dev_locale_root();
        emit_portable_air_document("mixed.fab", &text, config.clone()).unwrap();
        let errors = super::emit_standalone_air_document("mixed.fab", &text, config).unwrap_err();
        let codes: Vec<_> = errors
            .iter()
            .filter_map(|line| {
                line.strip_prefix("error[")?
                    .split_once(']')
                    .map(|(code, _)| code)
            })
            .collect();
        assert_eq!(codes, ["E1765"]);
    }
}

#[test]
fn standalone_air_projects_nested_records_and_companions() {
    let source = r#"type Weights = record<w: tf32[2], b: tf32[2]>
type Model = record<enc: Weights, step: int>
@ faber { lane = "air" }
@ faber backward "loss_bwd"
fn loss(Model m) → f32 {
    return (m.enc.w + m.enc.b).sum()
}"#;
    let config = Config::default().with_dev_locale_root();
    let standalone =
        super::emit_standalone_air_document("model.fab", source, config.clone()).unwrap();
    let portable = emit_portable_air_document("model.fab", source, config).unwrap();
    assert_eq!(
        standalone.text, portable.text,
        "canonical AIR must be byte-identical across portable and standalone routes"
    );
    assert!(standalone.text.contains("loss_bwd"));
    assert!(standalone.text.contains("(record "), "{}", standalone.text);
    assert!(
        standalone.text.contains("(field \"enc\")"),
        "{}",
        standalone.text
    );
    assert!(
        standalone.text.contains("(field \"w\")"),
        "{}",
        standalone.text
    );
    assert!(
        standalone.text.contains("(field \"b\")"),
        "{}",
        standalone.text
    );
    assert!(
        standalone.text.contains("(device false)"),
        "{}",
        standalone.text
    );
}

#[test]
fn canonical_air_is_byte_identical_across_portable_and_standalone() {
    let sources = [
        (
            "exact.fab",
            r#"+++
locale = "en"
+++
@ faber { lane = "air" }
fn decimal() → f32 { let f32 x ← 0.1 + 0.2 return x }
@ faber { lane = "air" }
fn symbolic() → f32 { let f32 x ← 2.0 * π return x }
"#,
        ),
        (
            "norms.fab",
            r#"+++
locale = "en"
+++
@ faber { lane = "air" }
fn normalize(tf32[3, 4] data, tf32[4] scale) → tf32[3, 4] {
    return data.rms_norm(axis 1, 1e-5, scale)
}
@ faber { lane = "air" }
fn affine(tf32[3, 4] data, tf32[4] gain, tf32[4] bias) → tf32[3, 4] {
    return data.layer_norm(axis 1, 1e-5, gain, bias)
}
@ faber { lane = "air" }
fn attn(tf32[2, 2, 3, 4] q, tf32[2, 3, 4] k, tf32[2, 3, 4] v) → tf32[3, 16] {
    return q.attention<via causal>(k, v, 0.5)
}
"#,
        ),
        (
            "record.fab",
            r#"+++
locale = "en"
+++
type Weights = record<w: tf32[2], b: tf32[2]>
@ faber { lane = "air" }
fn sum_weights(Weights w) → f32 {
    return (w.w + w.b).sum()
}
"#,
        ),
    ];
    for (name, source) in sources {
        let config = Config::default().with_dev_locale_root();
        let portable = emit_portable_air_document(name, source, config.clone())
            .unwrap_or_else(|e| panic!("{name} portable failed: {e:?}"));
        let standalone = super::emit_standalone_air_document(name, source, config)
            .unwrap_or_else(|e| panic!("{name} standalone failed: {e:?}"));
        assert_eq!(
            portable.text, standalone.text,
            "{name}: emit_portable_air_document and emit_standalone_air_document must match byte-for-byte"
        );
        assert!(
            portable.text.contains("(device false)"),
            "{}",
            portable.text
        );
    }
}

#[test]
fn standalone_air_library_selects_air_and_keeps_strict_default() {
    let source = r#"+++
locale = "en"
+++
fn host(i32 x) → i32 { return x }
@ faber { lane = "air" }
fn selected(tf32[2] x) → tf32[2] { return x + x }
main { let i32 x ← host(1) }
"#;
    let config = Config::default().with_dev_locale_root();
    let errors =
        super::emit_standalone_air_document("library.fab", source, config.clone()).unwrap_err();
    assert_eq!(errors[0].split_once(':').unwrap().0, "error[E1765]");
    let output =
        super::emit_standalone_air_library_document("library.fab", source, config.clone()).unwrap();
    assert!(output.text.contains("selected"), "{}", output.text);
    assert!(!output.text.contains("host"), "{}", output.text);
    assert!(super::emit_standalone_air_library_document("empty.fab", "main {}", config).is_err());
}

#[test]
fn standalone_air_library_rejects_host_helper_dependency() {
    let source = r#"+++
locale = "en"
+++
fn host(tf32[2] x) → tf32[2] { return x + x }
@ faber { lane = "air" }
fn selected(tf32[2] x) → tf32[2] { return host(x) }
"#;
    let result = super::emit_standalone_air_library_document(
        "library.fab",
        source,
        Config::default().with_dev_locale_root(),
    );
    let errors = result.expect_err("host dependency must not escape into standalone AIR");
    let code = errors.iter().find_map(|line| {
        line.strip_prefix("error[")?
            .split_once(']')
            .map(|(code, _)| code)
    });
    assert_eq!(code, Some("E1610"), "{errors:?}");
}

#[test]
fn portable_air_freshness_stamp_covers_flags_sequence_schema_body_and_digests() {
    let digests_ab = vec!["a".to_owned(), "b".to_owned()];
    let digests_ba = vec!["b".to_owned(), "a".to_owned()];
    let base = portable_air_freshness_stamp("main {}\n", &digests_ab);
    assert_eq!(
        base,
        portable_air_freshness_stamp_for_profile(
            &PortableAirProfile::default(),
            "main {}\n",
            &digests_ab
        ),
        "default helper must match explicit default profile"
    );
    assert_eq!(
        base,
        portable_air_freshness_stamp("main {}\n", &digests_ba),
        "digest order must not matter"
    );
    assert_ne!(
        base,
        portable_air_freshness_stamp("main {}\n", &["ab".to_owned()]),
        "digests must be length-prefixed against concatenation"
    );
    assert_ne!(
        base,
        portable_air_freshness_stamp("main { let signed x ← 1 }\n", &digests_ab),
        "stamp must change with authored body"
    );

    let default_profile = PortableAirProfile::default();

    let mut no_fuse = default_profile.clone();
    no_fuse.no_fuse = true;
    assert_ne!(
        base,
        portable_air_freshness_stamp_for_profile(&no_fuse, "main {}\n", &digests_ab),
        "stamp must change with no_fuse"
    );

    let mut deterministic = default_profile.clone();
    deterministic.deterministic_kernels = true;
    assert_ne!(
        base,
        portable_air_freshness_stamp_for_profile(&deterministic, "main {}\n", &digests_ab),
        "stamp must change with deterministic_kernels"
    );

    let mut deny_tiers = default_profile.clone();
    deny_tiers.deny_kernel_tiers = true;
    assert_ne!(
        base,
        portable_air_freshness_stamp_for_profile(&deny_tiers, "main {}\n", &digests_ab),
        "stamp must change with deny_kernel_tiers"
    );

    let mut schema2 = default_profile.clone();
    schema2.schema_version = crate::air::sexp::SCHEMA_VERSION + 1;
    assert_ne!(
        base,
        portable_air_freshness_stamp_for_profile(&schema2, "main {}\n", &digests_ab),
        "stamp must change with schema_version"
    );

    let mut shorter_seq = default_profile.clone();
    shorter_seq.transform_sequence = &AIR_TRANSFORM_SEQUENCE[1..];
    assert_ne!(
        base,
        portable_air_freshness_stamp_for_profile(&shorter_seq, "main {}\n", &digests_ab),
        "stamp must change with transform_sequence"
    );

    let mut reordered_seq = default_profile;
    reordered_seq.transform_sequence = &[
        "validate_primal_air",
        "lower_air_with_origins",
        "synthesize_backward_companions",
        "validate_companion_air",
        "dense_type_id_remap",
        "project_air_types",
        "project_exact_values",
        "assemble_validate_sexp_document",
    ];
    assert_ne!(
        base,
        portable_air_freshness_stamp_for_profile(&reordered_seq, "main {}\n", &digests_ab),
        "stamp must change with transform_sequence order"
    );

    #[cfg(feature = "lir")]
    assert_ne!(
        base,
        crate::portable_lir_freshness_stamp("main {}\n", &digests_ab),
        "AIR stamp must be domain-separated from LIR stamp"
    );
    #[cfg(feature = "hir-fhir")]
    assert_ne!(
        base,
        crate::driver::portable_hir_freshness_stamp("main {}\n", &digests_ab),
        "AIR stamp must be domain-separated from HIR stamp"
    );
}

#[test]
fn portable_air_cache_hits_on_matching_flags_and_misses_on_flag_change() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("flags.fab");
    let original = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "@ faber { lane = \"air\" }\n",
        "fn scale_sum(tf32[2] x) → f32 {\n",
        "    return (x + x).sum()\n",
        "}\n",
        "\n",
        "main {\n",
        "    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\n",
        "    let _ out ← scale_sum(x)\n",
        "}\n",
    );
    std::fs::write(&path, original).expect("write");
    let base_config = Config::default().with_dev_locale_root();

    let _ = take_air_section_cache_hits();
    let fresh_emitted =
        emit_portable_air_document("flags.fab", original, base_config.clone()).expect("emit fresh");
    assert_eq!(take_air_section_cache_hits(), 0);

    let cached = refresh_portable_air_cache(&base_config, &path, original).expect("first cache");
    assert_eq!(take_air_section_cache_hits(), 0, "first refresh must lower");
    let split = split_frontmatter(&cached.text).expect("split");
    let base_stamp = split
        .air_section()
        .expect("air section")
        .digest
        .expect("stamp")
        .to_owned();

    // Matching source + flags hit cache on both refresh and emit.
    let kept = refresh_portable_air_cache(&base_config, &path, &cached.text).expect("second cache");
    assert_eq!(
        take_air_section_cache_hits(),
        1,
        "matching refresh must hit cache"
    );
    assert_eq!(kept.text, cached.text);

    let emitted =
        emit_portable_air_document(path.to_str().unwrap(), &cached.text, base_config.clone())
            .expect("emit cached");
    assert_eq!(
        take_air_section_cache_hits(),
        1,
        "matching emit must hit cache"
    );
    assert_eq!(emitted.text, fresh_emitted.text);

    // Behavioral proof that lowering is genuinely bypassed: a valid sentinel payload
    // under the matching stamp is returned verbatim without re-lowering.
    let sentinel_payload = fresh_emitted
        .text
        .strip_prefix("+++ sexp air\n")
        .expect("header")
        .replacen("scale_sum", "sentinel_cached_fn", 1);
    assert!(sentinel_payload.contains("sentinel_cached_fn"));
    let sentinel_doc = splice_air_section(original, Some(&base_stamp), &sentinel_payload)
        .expect("splice sentinel");

    let _ = take_air_section_cache_hits();
    let bypassed_emit =
        emit_portable_air_document("bypass.fab", &sentinel_doc, base_config.clone())
            .expect("emit bypassed");
    assert_eq!(
        take_air_section_cache_hits(),
        1,
        "emit must bypass lowering on valid fresh cache"
    );
    assert!(
        bypassed_emit.text.contains("sentinel_cached_fn"),
        "{}",
        bypassed_emit.text
    );

    let bypassed_refresh =
        refresh_portable_air_cache(&base_config, &path, &sentinel_doc).expect("refresh bypassed");
    assert_eq!(
        take_air_section_cache_hits(),
        1,
        "refresh must bypass lowering on valid fresh cache"
    );
    assert_eq!(bypassed_refresh.text, sentinel_doc);

    // Editing the authored body invalidates the stamp and misses cleanly on both emit and refresh.
    let edited_doc = sentinel_doc.replace("let _ out ← scale_sum(x)", "let _ out ← scale_sum(x) ");
    assert_ne!(edited_doc, sentinel_doc);
    let _ = take_air_section_cache_hits();
    let emitted_edited = emit_portable_air_document("bypass.fab", &edited_doc, base_config.clone())
        .expect("emit edited");
    assert_eq!(
        take_air_section_cache_hits(),
        0,
        "body edit: emit must miss cache when authored body changes"
    );
    assert!(
        !emitted_edited.text.contains("sentinel_cached_fn"),
        "body edit: emit must re-lower instead of returning stale sentinel"
    );

    let refreshed_edited =
        refresh_portable_air_cache(&base_config, &path, &edited_doc).expect("refresh edited");
    assert_eq!(
        take_air_section_cache_hits(),
        0,
        "body edit: refresh must miss cache when authored body changes"
    );
    let edited_split = split_frontmatter(&refreshed_edited.text).expect("split edited");
    let edited_air = edited_split.air_section().expect("edited air");
    assert_ne!(
        edited_air.digest.expect("edited stamp"),
        base_stamp,
        "body edit: stamp must change when authored body changes"
    );
    assert!(!edited_air.content.contains("sentinel_cached_fn"));

    // Changing any semantic/transform flag invalidates the stamp and misses cleanly on both emit and refresh.
    for (label, flagged_config) in [
        ("no_fuse", base_config.clone().with_no_fuse()),
        (
            "deterministic_kernels",
            base_config.clone().with_deterministic_kernels(),
        ),
        ("deny_kernel_tiers", base_config.clone().with_safe_kernels()),
    ] {
        let _ = take_air_section_cache_hits();
        let emitted_flagged =
            emit_portable_air_document("bypass.fab", &sentinel_doc, flagged_config.clone())
                .expect("emit flagged");
        assert_eq!(
            take_air_section_cache_hits(),
            0,
            "{label}: emit must miss cache when flag differs"
        );
        assert!(
            !emitted_flagged.text.contains("sentinel_cached_fn"),
            "{label}: emit must re-lower instead of returning stale sentinel"
        );

        let refreshed_flagged = refresh_portable_air_cache(&flagged_config, &path, &sentinel_doc)
            .expect("refresh flagged");
        assert_eq!(
            take_air_section_cache_hits(),
            0,
            "{label}: refresh must miss cache when flag differs"
        );
        let flagged_split = split_frontmatter(&refreshed_flagged.text).expect("split flagged");
        let flagged_air = flagged_split.air_section().expect("flagged air");
        let flagged_stamp = flagged_air.digest.expect("flagged stamp");
        assert_ne!(
            flagged_stamp, base_stamp,
            "{label}: stamp must differ from default flags"
        );
        assert!(!flagged_air.content.contains("sentinel_cached_fn"));

        // Re-running with the same changed flag hits cache cleanly.
        let reused_flagged =
            refresh_portable_air_cache(&flagged_config, &path, &refreshed_flagged.text)
                .expect("reuse flagged");
        assert_eq!(
            take_air_section_cache_hits(),
            1,
            "{label}: re-running with matching flag must hit cache"
        );
        assert_eq!(reused_flagged.text, refreshed_flagged.text);
    }
}

#[test]
fn portable_air_cache_refuses_corrupt_and_invalid_payloads_and_replaces_once() {
    let _guard = CACHE_HIT_TEST_LOCK.lock().expect("lock");
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("poisoned.fab");
    let source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "@ faber { lane = \"air\" }\n",
        "@ faber backward \"f_bwd\"\n",
        "fn f(tf32[2] x) → f32 {\n",
        "    return x.sum()\n",
        "}\n",
        "\n",
        "main {\n",
        "    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\n",
        "    let _ grads ← f_bwd(x, 1.0)\n",
        "}\n",
    );
    std::fs::write(&path, source).expect("write");
    let config = Config::default().with_dev_locale_root();

    let _ = take_air_section_cache_hits();
    let fresh_emitted =
        emit_portable_air_document("poisoned.fab", source, config.clone()).expect("emit fresh");
    let valid_payload = fresh_emitted
        .text
        .strip_prefix("+++ sexp air\n")
        .expect("header")
        .to_owned();
    let split_src = split_frontmatter(source).expect("split source");
    let stamp = portable_air_freshness_stamp(split_src.body, &[]);

    let missing_device = valid_payload.replacen("(device false)\n", "", 1);
    assert_ne!(
        missing_device, valid_payload,
        "fixture must contain (device false)"
    );
    let invalid_origin = valid_payload.replacen("(origin o0)", "(origin o99)", 1);
    assert_ne!(
        invalid_origin, valid_payload,
        "fixture must contain (origin o0)"
    );
    let invalid_companion = valid_payload.replacen("(backward f1)", "(backward f99)", 1);
    assert_ne!(
        invalid_companion, valid_payload,
        "fixture must contain (backward f1)"
    );

    for (label, bad_payload) in [
        ("malformed_sexp", "(not-valid-air\n".to_owned()),
        (
            "wrong_schema",
            "(air (schema 99) (types) (origins) (functions) (companions))\n".to_owned(),
        ),
        ("missing_device", missing_device),
        ("invalid_origin", invalid_origin),
        ("invalid_companion", invalid_companion),
    ] {
        let poisoned_doc =
            splice_air_section(source, Some(&stamp), &bad_payload).expect("splice poisoned");

        // Emit must refuse corrupt/invalid payload even when stamp matches and re-lower cleanly.
        let _ = take_air_section_cache_hits();
        let emitted =
            emit_portable_air_document(path.to_str().unwrap(), &poisoned_doc, config.clone())
                .expect("emit repair");
        assert_eq!(
            take_air_section_cache_hits(),
            0,
            "{label}: emit must produce zero cache hits for invalid payload"
        );
        assert_eq!(
            emitted.text, fresh_emitted.text,
            "{label}: emit must return freshly lowered AIR"
        );

        // Refresh must refuse corrupt/invalid payload, replace it once with valid AIR under the matching stamp.
        let _ = take_air_section_cache_hits();
        let refreshed =
            refresh_portable_air_cache(&config, &path, &poisoned_doc).expect("refresh repair");
        assert_eq!(
            take_air_section_cache_hits(),
            0,
            "{label}: refresh must produce zero cache hits for invalid payload"
        );
        let split_ref = split_frontmatter(&refreshed.text).expect("split refreshed");
        let air_ref = split_ref.air_section().expect("refreshed air section");
        assert_eq!(
            air_ref.digest,
            Some(stamp.as_str()),
            "{label}: refreshed stamp must match"
        );
        let mut interner = radix_lexer::Interner::new();
        crate::air::sexp::decode_document_validated(air_ref.content, &mut interner)
            .unwrap_or_else(|error| panic!("{label}: refreshed AIR must validate: {error}"));

        // Next refresh and emit must hit cache cleanly.
        let _ = take_air_section_cache_hits();
        let reused =
            refresh_portable_air_cache(&config, &path, &refreshed.text).expect("reuse replaced");
        assert_eq!(
            take_air_section_cache_hits(),
            1,
            "{label}: replaced cache must hit on next refresh"
        );
        assert_eq!(reused.text, refreshed.text);

        let reused_emit =
            emit_portable_air_document(path.to_str().unwrap(), &refreshed.text, config.clone())
                .expect("emit replaced");
        assert_eq!(
            take_air_section_cache_hits(),
            1,
            "{label}: replaced cache must hit on next emit"
        );
        assert_eq!(reused_emit.text, fresh_emitted.text);
    }
}
