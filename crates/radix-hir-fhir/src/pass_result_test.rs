//! Comprehensive unit and adversarial tests for [`crate::pass_result`].

use radix_hir::{
    HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirIntLiteralText,
    HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirParam, HirParamMode, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::{CallablePosture, GenericParamKind};
use radix_types::{
    DefId, IntPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable, TypeTableSnapshot,
    USER_DEF_ID_BASE,
};

use crate::artifact::{
    EligibilityReasonWire, EligibilityStatusWire, FileExportSnapshot, FileInterfaceSnapshot,
    FunctionEligibilityWire, FunctionFactTableWire, FunctionFactWire, FunctionProvenanceTableWire,
    FunctionProvenanceWire, GpuBuiltinWire, HirArtifact, InterfaceLibraryIdentityWire,
    KernelEligibilityWire, KernelRequirementWire, KernelRequirementsWire, LocalConstantFactWire,
    ProviderCarriageEntryWire, RadixLaneEntryWire, RadixLaneWire, RegionRelationshipWire,
    ResolvedUseKeyWire, ResolvedUseKindWire, ResolvedUseWire, ReturnedBorrowWire, SCHEMA_VERSION,
    ShapeFunctionObligationsWire, ShapeRelationBoundaryWire, ShapeRelationWire, SourceIdentity,
};
use crate::pass_result::{
    AdmittedPassDelta, PassResultError, PassResultErrorKind, PassResultInput, PassStageContext,
    validate_pass_result, validate_pass_result_artifact, validate_pass_result_sexp,
};
use crate::test_support::text_stub_artifact;
use crate::{ExternalDefExpectation, ExternalDefKind, ExternalDefinitionMap};
use crate::{decode_sexp, encode_sexp, loaded, wire_shape_hash};

fn push_type(snapshot: &TypeTableSnapshot, ty: Type) -> (TypeTableSnapshot, TypeId) {
    let mut types = snapshot.types().to_vec();
    let id = TypeId(u32::try_from(types.len()).expect("type table fits u32"));
    types.push(ty);
    let updated = TypeTableSnapshot::from_parts(
        types,
        snapshot.indices().to_vec(),
        snapshot.unspecified_shape(),
        snapshot.next_index_var(),
        snapshot.authored_bits(),
        snapshot.authored_page_width(),
    )
    .with_assoc_size_value_indices(snapshot.assoc_size_value_indices().to_vec())
    .with_forwarded_builtin_policy_words(snapshot.forwarded_builtin_policy_words().to_vec());
    (updated, id)
}

fn scalar_return_artifact(ret_type: Type, initial_literal: HirExpressionKind) -> HirArtifact {
    let mut artifact = text_stub_artifact();
    artifact.source_identity = SourceIdentity {
        content_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_owned(),
        relative_path: "src/scalar_fn.fab".to_owned(),
    };
    let (types, ret_ty) = push_type(&artifact.types, ret_type);
    artifact.types = types;
    let fn_span = Span::new(10, 48);
    let stmt_span = Span::new(24, 44);
    let expr_span = Span::new(31, 43);
    artifact.hir.items[0].span = fn_span;
    let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind else {
        panic!("expected function item");
    };
    func.ret_ty = Some(ret_ty);
    func.body = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(10),
            kind: HirStatementKind::Return(Some(HirExpression {
                id: HirId(11),
                kind: initial_literal,
                ty: Some(ret_ty),
                span: expr_span,
            })),
            span: stmt_span,
        }],
        None,
        Span::new(20, 47),
    ));
    artifact
}

fn tail_return_artifact(ret_type: Type, initial_literal: HirExpressionKind) -> HirArtifact {
    let mut artifact = text_stub_artifact();
    artifact.source_identity = SourceIdentity {
        content_hash: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".to_owned(),
        relative_path: "src/tail_fn.fab".to_owned(),
    };
    let (types, ret_ty) = push_type(&artifact.types, ret_type);
    artifact.types = types;
    artifact.hir.items[0].span = Span::new(0, 35);
    let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind else {
        panic!("expected function item");
    };
    func.ret_ty = Some(ret_ty);
    func.body = Some(HirBlock::simple(
        Vec::new(),
        Some(Box::new(HirExpression {
            id: HirId(21),
            kind: initial_literal,
            ty: Some(ret_ty),
            span: Span::new(15, 25),
        })),
        Span::new(10, 34),
    ));
    artifact
}

fn neg_int_expr_kind(
    inner_id: HirId,
    mag: u64,
    ty: Option<TypeId>,
    span: Span,
) -> HirExpressionKind {
    HirExpressionKind::Unary(
        HirUnOp::Neg,
        Box::new(HirExpression {
            id: inner_id,
            kind: HirExpressionKind::Literal(HirLiteral::Int(mag)),
            ty,
            span,
        }),
    )
}

fn set_return_expr_kind(artifact: &mut HirArtifact, new_kind: HirExpressionKind) {
    let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind else {
        panic!("expected function item");
    };
    let body = func.body.as_mut().expect("body");
    if let Some(stmt) = body.statements.first_mut()
        && let HirStatementKind::Return(Some(expr)) = &mut stmt.kind
    {
        expr.kind = new_kind;
        return;
    }
    if let Some(tail) = body.expr.as_mut() {
        tail.kind = new_kind;
        return;
    }
    panic!("expected return or tail expression");
}

fn stage_ctx() -> PassStageContext {
    PassStageContext::for_stage(2, "const-tuner", "external:/usr/local/bin/faber-pass-tuner")
}

fn assert_error_preserves_context(
    err: &PassResultError,
    expected_path: &str,
    expected_span: Option<Span>,
    expected_stage: &PassStageContext,
) {
    assert_eq!(err.source_path, expected_path);
    assert_eq!(err.span, expected_span);
    assert_eq!(err.stage.as_ref(), Some(expected_stage));
    let rendered = err.to_string();
    assert!(
        rendered.contains(expected_path),
        "error `{rendered}` missing source path `{expected_path}`"
    );
    if let Some(span) = expected_span {
        let span_text = format!("{}..{}", span.start, span.end);
        assert!(
            rendered.contains(&span_text),
            "error `{rendered}` missing span `{span_text}`"
        );
    }
    assert!(
        rendered.contains("stage 2")
            && rendered.contains("const-tuner")
            && rendered.contains("faber-pass-tuner"),
        "error `{rendered}` missing stage context"
    );
    assert!(
        rendered.contains(err.delta_kind),
        "error `{rendered}` missing delta_kind `{}`",
        err.delta_kind
    );
}

#[test]
fn pass_result_identity_round_trips_sexp_and_in_process() {
    let previous = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(42)),
    );
    let previous_snapshot = previous.clone();
    let stage = stage_ctx();

    let sexp = encode_sexp(&previous).expect("encode sexp");
    let framed = format!("+++ toml\npass = \"id\"\n+++ sexp hir\n{sexp}\n");

    for input in [
        PassResultInput::Sexp(&framed),
        PassResultInput::Sexp(&sexp),
        PassResultInput::Artifact(previous.clone()),
    ] {
        let validated =
            validate_pass_result(&previous, input, None, Some(&stage)).expect("identity validates");
        assert_eq!(validated.delta, AdmittedPassDelta::Identity);
        assert_eq!(validated.artifact.source_identity, previous.source_identity);
        assert_eq!(
            validated.loaded.artifact.source_identity,
            previous.source_identity
        );
        let reencoded = encode_sexp(&validated.artifact).expect("re-encode");
        let redecoded = decode_sexp(&reencoded).expect("re-decode");
        assert_eq!(redecoded, previous);
        let reloaded = loaded::reconstruct(redecoded).expect("re-reconstruct");
        assert_eq!(reloaded.artifact.source_identity, previous.source_identity);
    }
    assert_eq!(previous, previous_snapshot);
}

#[test]
fn pass_result_scalar_int_return_edits_validate_and_round_trip() {
    let cases = [
        (
            "i8_max",
            Type::SizedNumeric(Primitive::Int, NumericWidth::I8),
            HirExpressionKind::Literal(HirLiteral::Int(1)),
            HirExpressionKind::Literal(HirLiteral::Int(127)),
            "1",
            "127",
        ),
        (
            "i16",
            Type::SizedNumeric(Primitive::Int, NumericWidth::I16),
            HirExpressionKind::Literal(HirLiteral::Int(10)),
            HirExpressionKind::Literal(HirLiteral::Int(32767)),
            "10",
            "32767",
        ),
        (
            "i32",
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
            HirExpressionKind::Literal(HirLiteral::Int(7)),
            HirExpressionKind::Literal(HirLiteral::Int(2_000_000)),
            "7",
            "2000000",
        ),
        (
            "i64",
            Type::SizedNumeric(Primitive::Int, NumericWidth::I64),
            HirExpressionKind::Literal(HirLiteral::Int(0)),
            HirExpressionKind::Literal(HirLiteral::Int(i64::MAX as u64)),
            "0",
            "9223372036854775807",
        ),
        (
            "u8_max",
            Type::SizedNumeric(Primitive::Int, NumericWidth::U8),
            HirExpressionKind::Literal(HirLiteral::Int(0)),
            HirExpressionKind::Literal(HirLiteral::Int(255)),
            "0",
            "255",
        ),
        (
            "u16",
            Type::SizedNumeric(Primitive::Int, NumericWidth::U16),
            HirExpressionKind::Literal(HirLiteral::Int(1)),
            HirExpressionKind::Literal(HirLiteral::Int(65535)),
            "1",
            "65535",
        ),
        (
            "u32",
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32),
            HirExpressionKind::Literal(HirLiteral::Int(1)),
            HirExpressionKind::Literal(HirLiteral::Int(u64::from(u32::MAX))),
            "1",
            "4294967295",
        ),
        (
            "u64",
            Type::SizedNumeric(Primitive::Int, NumericWidth::U64),
            HirExpressionKind::Literal(HirLiteral::Int(5)),
            HirExpressionKind::Literal(HirLiteral::Int(u64::MAX)),
            "5",
            "18446744073709551615",
        ),
        (
            "signed",
            Type::Primitive(Primitive::Signed),
            HirExpressionKind::Literal(HirLiteral::Int(10)),
            HirExpressionKind::Literal(HirLiteral::Int(999)),
            "10",
            "999",
        ),
        (
            "unsigned_size",
            Type::Primitive(Primitive::Unsigned),
            HirExpressionKind::Literal(HirLiteral::Int(10)),
            HirExpressionKind::Literal(HirLiteral::Int(4096)),
            "10",
            "4096",
        ),
        (
            "inf_bigint",
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf),
            HirExpressionKind::Literal(HirLiteral::Int(1)),
            HirExpressionKind::Literal(HirLiteral::BigInt("999999999999999999999".into())),
            "1",
            "999999999999999999999",
        ),
    ];

    for (label, ty, prev_kind, next_kind, prev_str, next_str) in cases {
        let mut previous = scalar_return_artifact(ty.clone(), prev_kind);
        // Trivial settled provenance and clean function_facts must not block ordinary scalar edits.
        previous
            .capability_provenance
            .functions
            .push(FunctionProvenanceWire {
                function: previous.hir.items[0].def_id,
                returned_borrow: ReturnedBorrowWire::None,
                required_regions: Vec::new(),
                last_uses: Vec::new(),
            });
        previous.function_facts.entries.push((
            previous.hir.items[0].def_id,
            FunctionFactWire {
                has_direct_failure: false,
                may_fail: false,
                is_async: false,
                is_generator: false,
                requires_await: false,
                call_edges: Vec::new(),
                captures: Vec::new(),
                param_modes: Vec::new(),
                err_ty: None,
            },
        ));

        let mut proposed = previous.clone();
        set_return_expr_kind(&mut proposed, next_kind);
        let framed = format!(
            "+++ sexp hir\n{}\n",
            encode_sexp(&proposed).expect("encode proposed")
        );

        let via_sexp = validate_pass_result_sexp(&previous, &framed, None, Some(&stage_ctx()))
            .unwrap_or_else(|e| panic!("{label} sexp failed: {e}"));
        let via_artifact =
            validate_pass_result_artifact(&previous, proposed, None, Some(&stage_ctx()))
                .unwrap_or_else(|e| panic!("{label} artifact failed: {e}"));

        assert_eq!(via_sexp.artifact, via_artifact.artifact, "{label}");
        assert_eq!(via_sexp.delta, via_artifact.delta, "{label}");
        assert_eq!(
            via_sexp.artifact.source_identity.relative_path, previous.source_identity.relative_path,
            "{label}"
        );
        assert_ne!(
            via_sexp.artifact.source_identity.content_hash, previous.source_identity.content_hash,
            "{label}"
        );
        assert_eq!(
            via_sexp.artifact.source_identity.content_hash.len(),
            64,
            "{label}"
        );
        assert!(
            via_sexp
                .artifact
                .source_identity
                .content_hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "{label}"
        );
        let AdmittedPassDelta::ScalarIntReturnLiteralEdits(edits) = &via_sexp.delta else {
            panic!("{label} expected ScalarIntReturnLiteralEdits");
        };
        assert_eq!(edits.len(), 1, "{label}");
        assert_eq!(edits[0].previous_value, prev_str, "{label}");
        assert_eq!(edits[0].new_value, next_str, "{label}");

        // Round-trip validated result through S-exp codec and loaded::reconstruct.
        let encoded = encode_sexp(&via_sexp.artifact).expect("encode validated");
        let decoded = decode_sexp(&encoded).expect("decode validated");
        assert_eq!(decoded, via_sexp.artifact, "{label}");
        let reloaded = loaded::reconstruct(decoded).expect("reconstruct validated");
        assert_eq!(
            reloaded.artifact.source_identity, via_sexp.artifact.source_identity,
            "{label}"
        );
    }
}

#[test]
fn pass_result_admits_negated_i8_min_and_tail_expression_returns() {
    // 1. Negated i8::MIN (-128) in return statement.
    let inner_span = Span::new(32, 43);
    let expr_span = Span::new(31, 43);
    let previous = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8),
        neg_int_expr_kind(HirId(12), 5, None, inner_span),
    );
    let mut proposed = previous.clone();
    set_return_expr_kind(
        &mut proposed,
        neg_int_expr_kind(HirId(12), 128, None, inner_span),
    );
    let res = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&proposed).expect("encode"),
        None,
        None,
    )
    .expect("i8::MIN validates");
    let AdmittedPassDelta::ScalarIntReturnLiteralEdits(edits) = &res.delta else {
        panic!("expected edits");
    };
    assert_eq!(edits[0].previous_value, "-5");
    assert_eq!(edits[0].new_value, "-128");
    assert_eq!(edits[0].span, expr_span);

    // 2. Direct tail expression in `size`/unsigned function.
    let tail_prev = tail_return_artifact(
        Type::Primitive(Primitive::Unsigned),
        HirExpressionKind::Literal(HirLiteral::Int(16)),
    );
    let mut tail_next = tail_prev.clone();
    set_return_expr_kind(
        &mut tail_next,
        HirExpressionKind::Literal(HirLiteral::Int(64)),
    );
    let tail_res = validate_pass_result_artifact(&tail_prev, tail_next, None, None)
        .expect("tail expression edit validates");
    assert_eq!(
        tail_res.artifact.source_identity.relative_path,
        tail_prev.source_identity.relative_path
    );
    assert_ne!(
        tail_res.artifact.source_identity.content_hash,
        tail_prev.source_identity.content_hash
    );
}

#[test]
fn pass_result_rejects_wrong_schema_and_shape_hash() {
    let previous = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let previous_before = previous.clone();
    let stage = stage_ctx();

    let mut bad_schema = previous.clone();
    bad_schema.schema_version = SCHEMA_VERSION + 1;
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&bad_schema).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("wrong schema must fail");
    assert_eq!(err.kind, PassResultErrorKind::IncompatibleSchemaOrShape);
    assert_eq!(err.delta_kind, "schema_version");
    assert_error_preserves_context(&err, "src/scalar_fn.fab", None, &stage);

    let mut bad_shape = previous.clone();
    bad_shape.shape_hash = wire_shape_hash() ^ 0xdead_beef;
    let err_in_proc = validate_pass_result_artifact(&previous, bad_shape, None, Some(&stage))
        .expect_err("wrong shape hash must fail");
    assert_eq!(
        err_in_proc.kind,
        PassResultErrorKind::IncompatibleSchemaOrShape
    );
    assert_eq!(err_in_proc.delta_kind, "wire_shape_hash");
    assert_error_preserves_context(&err_in_proc, "src/scalar_fn.fab", None, &stage);
    assert_eq!(previous, previous_before);
}

#[test]
fn pass_result_rejects_document_framing_errors() {
    let previous = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let sexp = encode_sexp(&previous).expect("encode");
    let stage = stage_ctx();

    for (doc, expected_delta) in [
        ("   \n\t", "empty_document"),
        ("+++ toml\npass = \"x\"\n", "missing_hir_section"),
        ("+++ sexp hir\n   \n", "empty_hir_section"),
        (
            &format!("+++ sexp hir\n{sexp}\n+++ sexp hir\n{sexp}\n"),
            "duplicate_hir_section",
        ),
        (
            &format!("+++ sexp mir\n(mir)\n+++ sexp hir\n{sexp}\n"),
            "unsupported_section",
        ),
    ] {
        let err = validate_pass_result_sexp(&previous, doc, None, Some(&stage))
            .expect_err("bad framing must fail");
        assert_eq!(err.kind, PassResultErrorKind::InvalidDocumentFraming);
        assert_eq!(err.delta_kind, expected_delta);
        assert_error_preserves_context(&err, "src/scalar_fn.fab", None, &stage);
    }
}

#[test]
fn pass_result_rejects_bad_types_symbols_interner_and_spans() {
    let previous = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let stage = stage_ctx();

    // 1. Bad TypeId on expression (both S-exp decode and in-process artifact).
    let mut bad_type = previous.clone();
    if let HirItemKind::Function(func) = &mut bad_type.hir.items[0].kind
        && let Some(body) = &mut func.body
        && let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind
    {
        expr.ty = Some(TypeId(9999));
    }
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&bad_type).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("dangling TypeId in sexp must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);
    assert_eq!(err.delta_kind, "malformed_snapshot");

    let err_art = validate_pass_result_artifact(&previous, bad_type, None, Some(&stage))
        .expect_err("dangling TypeId in artifact must fail");
    assert_eq!(err_art.kind, PassResultErrorKind::ArtifactIntegrity);
    assert_eq!(err_art.delta_kind, "dangling_index");

    // 1b. Mutated types table and mutated expr.ty.
    let mut mutated_types = previous.clone();
    let (expanded_types, other_ty) = push_type(
        &mutated_types.types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I64),
    );
    mutated_types.types = expanded_types;
    let err = validate_pass_result_artifact(&previous, mutated_types, None, Some(&stage))
        .expect_err("mutated types table must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_types");

    let mut prev_with_other = previous.clone();
    let (expanded_types, other_ty_2) = push_type(
        &prev_with_other.types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I64),
    );
    prev_with_other.types = expanded_types;
    assert_eq!(other_ty, other_ty_2);
    let mut mutated_expr_ty = prev_with_other.clone();
    if let HirItemKind::Function(func) = &mut mutated_expr_ty.hir.items[0].kind
        && let Some(body) = &mut func.body
        && let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind
    {
        expr.ty = Some(other_ty);
    }
    let err = validate_pass_result_artifact(&prev_with_other, mutated_expr_ty, None, Some(&stage))
        .expect_err("mutated expr.ty must fail");
    assert_eq!(err.kind, PassResultErrorKind::IncompatibleReturnType);
    assert_eq!(err.delta_kind, "mutated_expr_type");

    // 2. Bad Symbol on function name.
    let mut bad_sym = previous.clone();
    if let HirItemKind::Function(func) = &mut bad_sym.hir.items[0].kind {
        func.name = Symbol(9999);
    }
    let err = validate_pass_result_artifact(&previous, bad_sym, None, Some(&stage))
        .expect_err("dangling Symbol must fail");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);
    assert_eq!(err.delta_kind, "dangling_index");

    // 3. Interner mutation (extra or renamed symbol).
    let mut mutated_interner = previous.clone();
    mutated_interner.interner.push("forged_symbol".to_owned());
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&mutated_interner).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("mutated interner must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_interner");

    // 4. Out-of-bounds / reversed span (`start > end`) on both S-exp and in-process paths.
    let mut reversed_span = previous.clone();
    let bad_span = Span { start: 50, end: 10 };
    if let HirItemKind::Function(func) = &mut reversed_span.hir.items[0].kind
        && let Some(body) = &mut func.body
        && let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind
    {
        expr.span = bad_span;
    }
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&reversed_span).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("reversed span in sexp must fail");
    assert_eq!(err.kind, PassResultErrorKind::SpanViolation);
    assert_eq!(err.delta_kind, "invalid_span");
    assert_error_preserves_context(&err, "src/scalar_fn.fab", None, &stage);

    let err_art = validate_pass_result_artifact(&previous, reversed_span, None, Some(&stage))
        .expect_err("reversed span in artifact must fail");
    assert_eq!(err_art.kind, PassResultErrorKind::SpanViolation);
    assert_eq!(err_art.delta_kind, "invalid_span");
    assert_error_preserves_context(&err_art, "src/scalar_fn.fab", Some(bad_span), &stage);

    // 5. Mutated valid span (`start <= end`, but altered from previous).
    let mut mutated_span = previous.clone();
    let moved_span = Span::new(31, 44);
    if let HirItemKind::Function(func) = &mut mutated_span.hir.items[0].kind
        && let Some(body) = &mut func.body
        && let HirStatementKind::Return(Some(expr)) = &mut body.statements[0].kind
    {
        expr.span = moved_span;
    }
    let err = validate_pass_result_artifact(&previous, mutated_span, None, Some(&stage))
        .expect_err("mutated span must fail");
    assert_eq!(err.kind, PassResultErrorKind::SpanViolation);
    assert_eq!(err.delta_kind, "mutated_span");
    assert_error_preserves_context(&err, "src/scalar_fn.fab", Some(moved_span), &stage);
}

#[test]
fn pass_result_rejects_forged_source_identity() {
    let previous = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let stage = stage_ctx();

    let mut forged_path = previous.clone();
    forged_path.source_identity.relative_path = "forged/other.fab".to_owned();
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&forged_path).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("forged source path must fail");
    assert_eq!(err.kind, PassResultErrorKind::SourceIdentityViolation);
    assert_eq!(err.delta_kind, "forged_source_path");
    assert_error_preserves_context(&err, "src/scalar_fn.fab", None, &stage);

    let mut forged_hash = previous.clone();
    forged_hash.source_identity.content_hash = "deadbeef".to_owned();
    let err = validate_pass_result_artifact(&previous, forged_hash, None, Some(&stage))
        .expect_err("forged hash on identity pass must fail");
    assert_eq!(err.kind, PassResultErrorKind::SourceIdentityViolation);
    assert_eq!(err.delta_kind, "forged_content_hash");
}

#[test]
fn pass_result_rejects_out_of_range_literals_and_wrong_return_types() {
    let stage = stage_ctx();
    let expr_span = Span::new(31, 43);

    // 1. i8 overflow (128).
    let prev_i8 = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let mut bad_i8 = prev_i8.clone();
    set_return_expr_kind(
        &mut bad_i8,
        HirExpressionKind::Literal(HirLiteral::Int(128)),
    );
    let err = validate_pass_result_sexp(
        &prev_i8,
        &encode_sexp(&bad_i8).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("i8 overflow must fail");
    assert_eq!(err.kind, PassResultErrorKind::IntegerLiteralOutOfRange);
    assert_eq!(err.delta_kind, "out_of_range_integer_literal");
    assert_error_preserves_context(&err, "src/scalar_fn.fab", Some(expr_span), &stage);

    // 2. Negated i8 underflow (-129).
    let prev_neg_i8 = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8),
        neg_int_expr_kind(HirId(12), 1, None, expr_span),
    );
    let mut bad_neg_i8 = prev_neg_i8.clone();
    set_return_expr_kind(
        &mut bad_neg_i8,
        neg_int_expr_kind(HirId(12), 129, None, expr_span),
    );
    let err = validate_pass_result_artifact(&prev_neg_i8, bad_neg_i8, None, Some(&stage))
        .expect_err("i8 underflow must fail");
    assert_eq!(err.kind, PassResultErrorKind::IntegerLiteralOutOfRange);

    // 3. Negative value for u8 and `unsigned`/`size`.
    for unsigned_ty in [
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8),
        Type::Primitive(Primitive::Unsigned),
    ] {
        let prev_u =
            scalar_return_artifact(unsigned_ty, HirExpressionKind::Literal(HirLiteral::Int(1)));
        let mut neg_u = prev_u.clone();
        set_return_expr_kind(&mut neg_u, neg_int_expr_kind(HirId(12), 1, None, expr_span));
        let err = validate_pass_result_sexp(
            &prev_u,
            &encode_sexp(&neg_u).expect("encode"),
            None,
            Some(&stage),
        )
        .expect_err("negative literal for unsigned/size must fail");
        assert_eq!(err.kind, PassResultErrorKind::IntegerLiteralOutOfRange);
        assert_error_preserves_context(&err, "src/scalar_fn.fab", Some(expr_span), &stage);
    }

    // 4. u8 overflow (256).
    let unsigned_prev = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let mut unsigned_bad = unsigned_prev.clone();
    set_return_expr_kind(
        &mut unsigned_bad,
        HirExpressionKind::Literal(HirLiteral::Int(256)),
    );
    let err = validate_pass_result_artifact(&unsigned_prev, unsigned_bad, None, Some(&stage))
        .expect_err("u8 overflow must fail");
    assert_eq!(err.kind, PassResultErrorKind::IntegerLiteralOutOfRange);

    // 5. Trapping ranged integer out of bounds.
    let prev_ranged = scalar_return_artifact(
        Type::RangedInt {
            policy: IntPolicy::Trapping,
            width: NumericWidth::I8,
            lo: 0,
            hi: 10,
        },
        HirExpressionKind::Literal(HirLiteral::Int(3)),
    );
    let mut bad_ranged = prev_ranged.clone();
    set_return_expr_kind(
        &mut bad_ranged,
        HirExpressionKind::Literal(HirLiteral::Int(11)),
    );
    let err = validate_pass_result_artifact(&prev_ranged, bad_ranged, None, Some(&stage))
        .expect_err("ranged int overflow must fail");
    assert_eq!(err.kind, PassResultErrorKind::IntegerLiteralOutOfRange);

    // 6. Wrong return types (`bool`, `f64`, `b8`, missing `ret_ty`).
    for bad_ty in [
        Type::Primitive(Primitive::Bool),
        Type::Primitive(Primitive::Float),
        Type::Bits(radix_types::BitsWidth::B8),
    ] {
        let prev_bad =
            scalar_return_artifact(bad_ty, HirExpressionKind::Literal(HirLiteral::Int(1)));
        let mut next_bad = prev_bad.clone();
        set_return_expr_kind(
            &mut next_bad,
            HirExpressionKind::Literal(HirLiteral::Int(2)),
        );
        let err = validate_pass_result_artifact(&prev_bad, next_bad, None, Some(&stage))
            .expect_err("non-integer return type must fail");
        assert_eq!(err.kind, PassResultErrorKind::IncompatibleReturnType);
        assert_eq!(err.delta_kind, "wrong_return_type");
    }

    // 7. Non-ordinary function (`is_kernel = true`).
    let mut prev_kernel = unsigned_prev.clone();
    if let HirItemKind::Function(func) = &mut prev_kernel.hir.items[0].kind {
        func.is_kernel = true;
    }
    let mut next_kernel = prev_kernel.clone();
    set_return_expr_kind(
        &mut next_kernel,
        HirExpressionKind::Literal(HirLiteral::Int(2)),
    );
    let err = validate_pass_result_artifact(&prev_kernel, next_kernel, None, Some(&stage))
        .expect_err("kernel function return literal edit must fail");
    assert_eq!(err.kind, PassResultErrorKind::IncompatibleReturnType);
    assert_eq!(err.delta_kind, "non_ordinary_function");
}

#[test]
fn pass_result_rejects_mutated_retained_analysis_facts() {
    let mut previous = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let fn_def = previous.hir.items[0].def_id;
    let stage = stage_ctx();

    // Seed valid baseline entries so mutations are valid artifacts that fail the pass boundary.
    previous
        .gpu_builtins
        .push((fn_def, GpuBuiltinWire::GlobalInvocationX));
    previous.radix_lanes.push(RadixLaneEntryWire {
        def_id: fn_def,
        lane: RadixLaneWire::Mir,
        backward: None,
    });
    previous.resolved_uses.push(ResolvedUseWire {
        key: ResolvedUseKeyWire::Local(fn_def),
        kind: ResolvedUseKindWire::Call,
        enclosing: None,
        local: Some(fn_def),
    });

    // Mutated local_constant_facts
    let mut bad_lcf = previous.clone();
    let local_def = DefId(USER_DEF_ID_BASE + 77);
    if let HirItemKind::Function(func) = &mut bad_lcf.hir.items[0].kind {
        func.type_params.push(radix_hir::HirTypeParam {
            def_id: DefId(USER_DEF_ID_BASE + 78),
            name: Symbol(0),
            kind: GenericParamKind::Type,
            span: Span::default(),
            constraint: radix_hir::HirTypeParamConstraint::Signed,
            default: None,
            domain: None,
        });
        func.body.as_mut().unwrap().statements.insert(
            0,
            HirStatement {
                id: HirId(99),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: local_def,
                    name: Symbol(1),
                    ty: Some(TypeId(1)),
                    init: Some(HirExpression {
                        id: HirId(100),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                        ty: Some(TypeId(1)),
                        span: Span::default(),
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span: Span::default(),
            },
        );
    }
    let mut prev_with_local = bad_lcf.clone();
    bad_lcf.local_constant_facts.push(LocalConstantFactWire {
        owner: fn_def,
        local: local_def,
        dependencies: Vec::new(),
        deferred: true,
    });
    let err = validate_pass_result_artifact(&prev_with_local, bad_lcf, None, Some(&stage))
        .expect_err("mutated local_constant_facts must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_local_constant_facts");

    // Mutated function_facts
    let mut bad_ff = previous.clone();
    bad_ff.function_facts = FunctionFactTableWire {
        entries: vec![(
            fn_def,
            FunctionFactWire {
                has_direct_failure: true,
                may_fail: true,
                is_async: false,
                is_generator: false,
                requires_await: false,
                call_edges: Vec::new(),
                captures: Vec::new(),
                param_modes: Vec::new(),
                err_ty: None,
            },
        )],
        entry: None,
    };
    let err = validate_pass_result_sexp(
        &previous,
        &encode_sexp(&bad_ff).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("mutated function_facts must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_function_facts");

    // Mutated shape_obligations
    let mut bad_shape = previous.clone();
    bad_shape.shape_obligations.proven_indexes.push(HirId(11));
    let err = validate_pass_result_artifact(&previous, bad_shape, None, Some(&stage))
        .expect_err("mutated shape_obligations must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_shape_obligations");

    // Mutated resolver
    let mut bad_resolver = previous.clone();
    bad_resolver.resolver.used_namespaces.push(Symbol(1));
    let err = validate_pass_result_artifact(&previous, bad_resolver, None, Some(&stage))
        .expect_err("mutated resolver must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_resolver");

    // Mutated capability_provenance
    let mut bad_prov = previous.clone();
    bad_prov.capability_provenance = FunctionProvenanceTableWire {
        functions: vec![FunctionProvenanceWire {
            function: fn_def,
            returned_borrow: ReturnedBorrowWire::Definition(fn_def),
            required_regions: vec![RegionRelationshipWire {
                from: fn_def,
                to: fn_def,
            }],
            last_uses: Vec::new(),
        }],
    };
    let err = validate_pass_result_artifact(&previous, bad_prov, None, Some(&stage))
        .expect_err("mutated provenance must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_provenance");

    // Mutated kernel_eligibility
    let mut bad_elig = previous.clone();
    bad_elig.kernel_eligibility = KernelEligibilityWire {
        functions: vec![(
            fn_def,
            FunctionEligibilityWire {
                status: EligibilityStatusWire::Proven,
                reasons: Vec::new(),
                dependencies: Vec::new(),
            },
        )],
    };
    let err = validate_pass_result_artifact(&previous, bad_elig, None, Some(&stage))
        .expect_err("mutated kernel_eligibility must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_kernel_eligibility");

    // Mutated kernel_requirements
    let mut bad_kreq = previous.clone();
    bad_kreq.kernel_requirements = KernelRequirementsWire {
        kernels: vec![KernelRequirementWire {
            def_id: fn_def,
            name: "main".to_owned(),
            target_reports: Vec::new(),
            carried_intermediates: Vec::new(),
        }],
    };
    let err = validate_pass_result_artifact(&previous, bad_kreq, None, Some(&stage))
        .expect_err("mutated kernel_requirements must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_kernel_requirements");

    // Mutated tensor_edge_policies
    let mut bad_tep = previous.clone();
    bad_tep
        .tensor_edge_policies
        .word_routes
        .push(crate::WordRouteWire {
            site: HirId(11),
            route: radix_hir::WordRouteFact {
                policy: radix_hir::WordDivisionPolicy::Modular,
                width: NumericWidth::U32,
            },
        });
    let err = validate_pass_result_artifact(&previous, bad_tep, None, Some(&stage))
        .expect_err("mutated tensor_edge_policies must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_tensor_edge_policies");

    // Mutated presentation
    let mut bad_pres = previous.clone();
    bad_pres
        .presentation
        .exprs
        .mark(HirId(11), radix_hir::HirExprMarkKind::ParenthesizedCall);
    let err = validate_pass_result_artifact(&previous, bad_pres, None, Some(&stage))
        .expect_err("mutated presentation must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_presentation");

    // Mutated providers
    let mut bad_prov_units = previous.clone();
    bad_prov_units.provider_units.insert(
        "dep".to_owned(),
        ProviderCarriageEntryWire::Failed {
            message: "injected".to_owned(),
        },
    );
    let err = validate_pass_result_artifact(&previous, bad_prov_units, None, Some(&stage))
        .expect_err("mutated provider_units must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_providers");

    // Mutated gpu_builtins / radix_lanes / resolved_uses / discard_binding_exprs
    prev_with_local.discard_binding_exprs.clear();
    let mut bad_discard = previous.clone();
    bad_discard.discard_binding_exprs.push(HirId(11));
    let err = validate_pass_result_artifact(&previous, bad_discard, None, Some(&stage))
        .expect_err("mutated discard_binding_exprs must fail");
    assert_eq!(err.kind, PassResultErrorKind::RetainedFactMutation);
    assert_eq!(err.delta_kind, "mutated_discard_exprs");
}

#[test]
fn pass_result_rejects_editing_literal_with_dependent_retained_fact() {
    let base = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let fn_def = base.hir.items[0].def_id;
    let stage = stage_ctx();
    let expr_span = Span::new(31, 43);

    // 1. Dependent shape_obligations on function.
    let mut prev_shape = base.clone();
    let idx = prev_shape.types.indices().len();
    let mut indices = prev_shape.types.indices().to_vec();
    indices.push(radix_types::IndexExpr::Literal(4));
    prev_shape.types = TypeTableSnapshot::from_parts(
        prev_shape.types.types().to_vec(),
        indices,
        prev_shape.types.unspecified_shape(),
        prev_shape.types.next_index_var(),
        prev_shape.types.authored_bits(),
        prev_shape.types.authored_page_width(),
    );
    prev_shape
        .shape_obligations
        .functions
        .push(ShapeFunctionObligationsWire {
            function: fn_def,
            relations: vec![ShapeRelationWire {
                left: radix_types::IndexId(u32::try_from(idx).expect("u32")),
                right: radix_types::IndexId(u32::try_from(idx).expect("u32")),
                span: expr_span,
                boundary: ShapeRelationBoundaryWire::FunctionReturn,
            }],
        });
    let mut next_shape = prev_shape.clone();
    set_return_expr_kind(
        &mut next_shape,
        HirExpressionKind::Literal(HirLiteral::Int(2)),
    );
    let err = validate_pass_result_artifact(&prev_shape, next_shape, None, Some(&stage))
        .expect_err("dependent shape_obligations must block edit");
    assert_eq!(err.kind, PassResultErrorKind::DependentFactInvalidated);
    assert_eq!(err.delta_kind, "dependent_shape_obligations");
    assert_error_preserves_context(&err, "src/scalar_fn.fab", Some(expr_span), &stage);

    // 2. Dependent capability_provenance (returned borrow).
    let mut prev_prov = base.clone();
    prev_prov.capability_provenance = FunctionProvenanceTableWire {
        functions: vec![FunctionProvenanceWire {
            function: fn_def,
            returned_borrow: ReturnedBorrowWire::Definition(fn_def),
            required_regions: Vec::new(),
            last_uses: Vec::new(),
        }],
    };
    let mut next_prov = prev_prov.clone();
    set_return_expr_kind(
        &mut next_prov,
        HirExpressionKind::Literal(HirLiteral::Int(2)),
    );
    let err = validate_pass_result_artifact(&prev_prov, next_prov, None, Some(&stage))
        .expect_err("dependent provenance must block edit");
    assert_eq!(err.kind, PassResultErrorKind::DependentFactInvalidated);
    assert_eq!(err.delta_kind, "dependent_provenance");

    // 3. Dependent function_facts (may_fail: true).
    let mut prev_ff = base.clone();
    prev_ff.function_facts = FunctionFactTableWire {
        entries: vec![(
            fn_def,
            FunctionFactWire {
                has_direct_failure: false,
                may_fail: true,
                is_async: false,
                is_generator: false,
                requires_await: false,
                call_edges: Vec::new(),
                captures: Vec::new(),
                param_modes: Vec::new(),
                err_ty: None,
            },
        )],
        entry: None,
    };
    let mut next_ff = prev_ff.clone();
    set_return_expr_kind(&mut next_ff, HirExpressionKind::Literal(HirLiteral::Int(2)));
    let err = validate_pass_result_artifact(&prev_ff, next_ff, None, Some(&stage))
        .expect_err("dependent function_facts must block edit");
    assert_eq!(err.kind, PassResultErrorKind::DependentFactInvalidated);
    assert_eq!(err.delta_kind, "dependent_function_facts");

    // 4. Dependent tensor_edge_policies on expression.
    let mut prev_tep = base.clone();
    prev_tep
        .tensor_edge_policies
        .word_routes
        .push(crate::WordRouteWire {
            site: HirId(11),
            route: radix_hir::WordRouteFact {
                policy: radix_hir::WordDivisionPolicy::Modular,
                width: NumericWidth::I32,
            },
        });
    let mut next_tep = prev_tep.clone();
    set_return_expr_kind(
        &mut next_tep,
        HirExpressionKind::Literal(HirLiteral::Int(2)),
    );
    let err = validate_pass_result_artifact(&prev_tep, next_tep, None, Some(&stage))
        .expect_err("dependent tensor_edge_policies must block edit");
    assert_eq!(err.kind, PassResultErrorKind::DependentFactInvalidated);
    assert_eq!(err.delta_kind, "dependent_tensor_edge_policies");

    // 5. Dependent presentation IntLiteralText payload on expression.
    let mut prev_pres = base.clone();
    prev_pres
        .presentation
        .exprs
        .push_int_literal_text(HirIntLiteralText {
            expr: HirId(11),
            text: Symbol(0),
        });
    let mut next_pres = prev_pres.clone();
    set_return_expr_kind(
        &mut next_pres,
        HirExpressionKind::Literal(HirLiteral::Int(2)),
    );
    let err = validate_pass_result_artifact(&prev_pres, next_pres, None, Some(&stage))
        .expect_err("dependent presentation witness must block edit");
    assert_eq!(err.kind, PassResultErrorKind::DependentFactInvalidated);
    assert_eq!(err.delta_kind, "dependent_presentation_witness");
}

#[test]
fn pass_result_rejects_unsupported_semantic_deltas() {
    let base = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let stage = stage_ctx();

    // 1. Changing binary operator in return expression.
    let mut prev_bin = base.clone();
    let bin_expr = |op| {
        HirExpressionKind::Binary(
            op,
            Box::new(HirExpression {
                id: HirId(12),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: None,
                span: Span::new(31, 32),
            }),
            Box::new(HirExpression {
                id: HirId(13),
                kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                ty: None,
                span: Span::new(35, 36),
            }),
        )
    };
    set_return_expr_kind(&mut prev_bin, bin_expr(HirBinOp::Add));
    let mut next_bin = prev_bin.clone();
    set_return_expr_kind(&mut next_bin, bin_expr(HirBinOp::Sub));
    let err = validate_pass_result_sexp(
        &prev_bin,
        &encode_sexp(&next_bin).expect("encode"),
        None,
        Some(&stage),
    )
    .expect_err("changed binary operator must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "changed_operator");

    // 2. Changing function signature (adding parameter / changing is_pure).
    let mut bad_sig = base.clone();
    if let HirItemKind::Function(func) = &mut bad_sig.hir.items[0].kind {
        func.is_pure = true;
    }
    let err = validate_pass_result_artifact(&base, bad_sig, None, Some(&stage))
        .expect_err("changed function signature must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "changed_function_signature");

    let mut bad_param = base.clone();
    bad_param.types = TypeTable::new().snapshot();
    let (types, p_ty) = push_type(
        &bad_param.types,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
    );
    bad_param.types = types;
    let prev_param = bad_param.clone();
    if let HirItemKind::Function(func) = &mut bad_param.hir.items[0].kind {
        func.params.push(HirParam {
            def_id: DefId(USER_DEF_ID_BASE + 55),
            name: Symbol(1),
            ty: p_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::new(12, 16),
        });
    }
    let err = validate_pass_result_artifact(&prev_param, bad_param, None, Some(&stage))
        .expect_err("added parameter must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "changed_function_signature");

    // 3. Adding or removing a statement.
    let mut added_stmt = base.clone();
    if let HirItemKind::Function(func) = &mut added_stmt.hir.items[0].kind {
        func.body.as_mut().unwrap().statements.push(HirStatement {
            id: HirId(90),
            kind: HirStatementKind::Pass,
            span: Span::new(44, 46),
        });
    }
    let err = validate_pass_result_artifact(&base, added_stmt, None, Some(&stage))
        .expect_err("added statement must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "added_or_removed_statement");

    // 4. Adding or removing a function/item.
    let mut added_fn = base.clone();
    let extra_def = DefId(USER_DEF_ID_BASE + 99);
    added_fn.hir.items.push(HirItem {
        id: HirId(200),
        def_id: extra_def,
        annotations: Vec::new(),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(1),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: None,
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: Span::new(50, 60),
    });
    added_fn.kernel_eligibility.functions.push((
        extra_def,
        FunctionEligibilityWire {
            status: EligibilityStatusWire::Unproven,
            reasons: vec![EligibilityReasonWire::MissingBody],
            dependencies: Vec::new(),
        },
    ));
    let err = validate_pass_result_artifact(&base, added_fn, None, Some(&stage))
        .expect_err("added function must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "added_or_removed_item");

    // 5. Editing a literal in a non-return local statement.
    let mut prev_local = base.clone();
    let local_def = DefId(USER_DEF_ID_BASE + 44);
    let local_stmt = |val: u64| HirStatement {
        id: HirId(50),
        kind: HirStatementKind::Local(HirLocal {
            def_id: local_def,
            name: Symbol(1),
            ty: None,
            init: Some(HirExpression {
                id: HirId(51),
                kind: HirExpressionKind::Literal(HirLiteral::Int(val)),
                ty: None,
                span: Span::new(21, 22),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: Span::new(18, 23),
    };
    if let HirItemKind::Function(func) = &mut prev_local.hir.items[0].kind {
        func.body
            .as_mut()
            .unwrap()
            .statements
            .insert(0, local_stmt(1));
    }
    let mut next_local = prev_local.clone();
    if let HirItemKind::Function(func) = &mut next_local.hir.items[0].kind {
        func.body.as_mut().unwrap().statements[0] = local_stmt(2);
    }
    let err = validate_pass_result_artifact(&prev_local, next_local, None, Some(&stage))
        .expect_err("non-return local literal edit must fail");
    assert_eq!(err.kind, PassResultErrorKind::UnsupportedSemanticDelta);
    assert_eq!(err.delta_kind, "mutated_statement");
}

#[test]
fn pass_result_supports_external_definition_map_for_package_mode() {
    let ext_struct = DefId(USER_DEF_ID_BASE + 500);
    let mut previous = scalar_return_artifact(
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32),
        HirExpressionKind::Literal(HirLiteral::Int(1)),
    );
    let ns_sym = Symbol(1);
    let (types, struct_ty) = push_type(&previous.types, Type::Struct(ext_struct));
    previous.types = types;
    previous.resolver.file_interfaces.push((
        ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![(
                Symbol(0),
                FileExportSnapshot::Function(radix_types::FuncSig {
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret: struct_ty,
                    err: None,
                    is_async: false,
                    is_generator: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                }),
            )],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "prov".to_owned(),
                package: Some("pkg".to_owned()),
                module_path: vec!["point".to_owned()],
            }),
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));

    let mut proposed = previous.clone();
    set_return_expr_kind(
        &mut proposed,
        HirExpressionKind::Literal(HirLiteral::Int(77)),
    );
    let sexp = encode_sexp(&proposed).expect("encode");

    // Without external_defs, standalone decode fails closed.
    let err = validate_pass_result_sexp(&previous, &sexp, None, None)
        .expect_err("standalone validation must reject unresolved external DefId");
    assert_eq!(err.kind, PassResultErrorKind::ArtifactIntegrity);
    assert_eq!(err.delta_kind, "dangling_index");

    // With verified external_defs, package mode validates and round-trips cleanly.
    let mut external_defs = ExternalDefinitionMap::new();
    external_defs
        .insert(
            ext_struct,
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "pkg::point".to_owned(),
                target: "struct:Point".to_owned(),
            },
        )
        .expect("insert external struct");

    let validated = validate_pass_result_sexp(&previous, &sexp, Some(&external_defs), None)
        .expect("package-scoped pass result validates");
    assert_eq!(
        validated.artifact.source_identity.relative_path,
        previous.source_identity.relative_path
    );
    assert_ne!(
        validated.artifact.source_identity.content_hash,
        previous.source_identity.content_hash
    );

    let via_artifact =
        validate_pass_result_artifact(&previous, proposed, Some(&external_defs), None)
            .expect("package-scoped in-process pass result validates");
    assert_eq!(via_artifact.artifact, validated.artifact);
}
