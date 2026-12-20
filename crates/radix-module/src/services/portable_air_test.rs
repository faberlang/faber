//! Service tests for portable AIR document emission.

use super::{emit_portable_air_document, portable_air_freshness_stamp, refresh_portable_air_cache};
use crate::driver::{Config, splice_air_section, split_frontmatter};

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
    let output = emit_portable_air_document("primal.fab", source, Config::default().with_dev_locale_root())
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
    let output = emit_portable_air_document("backward.fab", source, Config::default().with_dev_locale_root())
        .expect("emit AIR with companions");
    assert!(output.text.contains("companions"), "{}", output.text);
    assert!(output.text.contains("f_bwd"), "{}", output.text);
    assert!(output.text.contains("tuple"), "{}", output.text);
}

#[test]
fn portable_air_cache_splice_append_replace_idempotent() {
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
    let first = refresh_portable_air_cache(&config, &path, original).expect("first cache");
    assert!(first.text.starts_with(original), "preserve prefix");
    let split = split_frontmatter(&first.text).expect("split");
    let air = split.air_section().expect("air section");
    let stamp = air.digest.expect("stamp").to_owned();
    assert!(!air.content.trim().is_empty());

    let second = refresh_portable_air_cache(&config, &path, &first.text).expect("second cache");
    assert_eq!(second.text, first.text, "idempotent");

    let fake_stamp = "ab".repeat(32);
    let spliced = splice_air_section(&first.text, Some(&fake_stamp), "(air (schema 1))\n").expect("manual replace");
    let split_replaced = split_frontmatter(&spliced).expect("split replaced");
    assert_eq!(split_replaced.ir_sections().len(), 1);
    assert_eq!(split_replaced.air_section().expect("air").digest, Some(fake_stamp.as_str()));
    assert_ne!(stamp, fake_stamp);
}

#[test]
fn portable_air_cache_stamp_tracks_imported_interface_digests() {
    let dir = tempfile::tempdir().expect("tempdir");
    let provider_path = dir.path().join("provider.fab");
    let path = dir.path().join("dual.fab");
    std::fs::write(&provider_path, "@ public\nfn double(int x) → int {\n    return x + x\n}\n")
        .expect("write provider");
    let original = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"./provider\" let provider\n",
        "fn compute() → int {\n",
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
    let first = refresh_portable_air_cache(&config, &path, original).expect("first cache");
    let initial = stamp_of(&first.text);

    // Provider body-only refactor: exports unchanged, so the normalized
    // imported interface and the stamp over it must not move.
    std::fs::write(
        &provider_path,
        "# body-only refactor with extra lines\n\n@ public\nfn double(int x) → int {\n    let int y ← x * 2\n    return y\n}\n",
    )
    .expect("rewrite provider");
    let second = refresh_portable_air_cache(&config, &path, &first.text).expect("second cache");
    assert_eq!(stamp_of(&second.text), initial, "body-only provider edit must keep the stamp");

    // A new public export changes the imported interface digest, so the stamp
    // must move even though the authored body is byte-identical.
    std::fs::write(
        &provider_path,
        "@ public\nfn double(int x) → int {\n    return x + x\n}\n\n@ public\nfn extra() → int {\n    return 1\n}\n",
    )
    .expect("rewrite provider");
    let third = refresh_portable_air_cache(&config, &path, &second.text).expect("third cache");
    assert_ne!(stamp_of(&third.text), initial, "imported-interface change must move the stamp");
}

#[test]
fn portable_air_freshness_stamp_changes_with_body() {
    let a = portable_air_freshness_stamp("main {}\n", &[]);
    let b = portable_air_freshness_stamp("main { let int x ← 1 }\n", &[]);
    assert_ne!(a, b);
    assert_eq!(a, portable_air_freshness_stamp("main {}\n", &[]));
}

#[test]
fn portable_air_cache_refuses_unproven_imports() {
    let dir = tempfile::tempdir().expect("tempdir");
    let provider_path = dir.path().join("provider.fab");
    std::fs::write(&provider_path, "@ public\nfn double(int x) → int {\n    return x + x\n}\n")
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
    let refreshed = refresh_portable_air_cache(&config, &path, &proven).expect("a proven import still refreshes");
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
    let output = emit_portable_air_document("mixed.fab", source, Config::default().with_dev_locale_root())
        .expect("emit mixed companions");
    let split = split_frontmatter(&output.text).expect("split output");
    let mut interner = radix_lexer::Interner::new();
    let doc =
        crate::air::sexp::decode_document_validated(split.air_section().expect("AIR section").content, &mut interner)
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
                .any(|link| link.primal == AirFunctionId(primal) && link.backward == AirFunctionId(backward))
        );
        let body = &doc.program.functions[backward as usize].body;
        assert!(
            body.bindings.iter().any(|binding| binding.role
                == AirOriginRole::Vjp { primal_fn: AirFunctionId(primal), primal_bind: AirValueId(1) }),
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
    let output = emit_portable_air_document("exact.fab", source, Config::default().with_dev_locale_root())
        .expect("emit exact AIR");
    let split = split_frontmatter(&output.text).unwrap();
    let mut interner = radix_lexer::Interner::new();
    let doc = crate::air::sexp::decode_document_validated(split.air_section().unwrap().content, &mut interner).unwrap();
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
        assert_eq!(doc.types[mat.ty.0 as usize], AirType::Width(NumericWidth::F32));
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
    let standalone = super::emit_standalone_air_document("model.fab", source, config.clone()).unwrap();
    let portable = emit_portable_air_document("model.fab", source, config).unwrap();
    assert_eq!(
        standalone.text, portable.text,
        "canonical AIR must be byte-identical across portable and standalone routes"
    );
    assert!(standalone.text.contains("loss_bwd"));
    assert!(standalone.text.contains("(record "), "{}", standalone.text);
    assert!(standalone.text.contains("(field \"enc\")"), "{}", standalone.text);
    assert!(standalone.text.contains("(field \"w\")"), "{}", standalone.text);
    assert!(standalone.text.contains("(field \"b\")"), "{}", standalone.text);
    assert!(standalone.text.contains("(device false)"), "{}", standalone.text);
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
        assert!(portable.text.contains("(device false)"), "{}", portable.text);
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
    let errors = super::emit_standalone_air_document("library.fab", source, config.clone()).unwrap_err();
    assert_eq!(errors[0].split_once(':').unwrap().0, "error[E1765]");
    let output = super::emit_standalone_air_library_document("library.fab", source, config.clone()).unwrap();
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
    let result =
        super::emit_standalone_air_library_document("library.fab", source, Config::default().with_dev_locale_root());
    let errors = result.expect_err("host dependency must not escape into standalone AIR");
    let code = errors.iter().find_map(|line| {
        line.strip_prefix("error[")?
            .split_once(']')
            .map(|(code, _)| code)
    });
    assert_eq!(code, Some("E1610"), "{errors:?}");
}
