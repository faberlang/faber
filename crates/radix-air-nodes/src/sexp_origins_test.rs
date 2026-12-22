use super::{
    AirOriginEntry, OriginCodecError, OriginTableBuilder, collect_origins, decode_companions,
    decode_origins, encode_companions, encode_origins, validate_companions, validate_origins,
};
use crate::nodes::{
    AirBinding, AirBlock, AirCompanionLink, AirExpr, AirFunction, AirFunctionId, AirOriginRole,
    AirParam, AirProgram, AirValueId,
};
use crate::sexp::{assemble_document, parse_document_sections};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_sexp::sexp::Sexp;
use radix_types::TypeId;

fn span(start: u32, end: u32) -> Span {
    Span { start, end }
}

fn round_trip_origins(entries: &[AirOriginEntry]) -> Vec<AirOriginEntry> {
    let body = encode_origins(entries).expect("encode");
    decode_origins(&body).expect("decode")
}

fn sample_program() -> AirProgram {
    let x = AirValueId(0);
    let y = AirValueId(1);
    let sum = AirValueId(2);
    let cot = AirValueId(3);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: Symbol(1),
        params: vec![
            AirParam {
                value: x,
                source: DefId(11),
                name: Some(Symbol(2)),
                ty: TypeId(1),
                mode: radix_hir::HirParamMode::Owned,
                span: span(10, 20),
            },
            AirParam {
                value: y,
                source: DefId(12),
                name: Some(Symbol(3)),
                ty: TypeId(1),
                mode: radix_hir::HirParamMode::Owned,
                span: span(21, 30),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: sum,
                expr: AirExpr::Copy(x),
                ty: TypeId(1),
                span: span(40, 50),
                role: AirOriginRole::Primal,
            }],
            Some(sum),
            span(35, 55),
        ),
        return_ty: TypeId(1),
        span: span(1, 60),
        device: false,
        role: AirOriginRole::Primal,
    };
    let backward = AirFunction {
        id: AirFunctionId(1),
        source: DefId(20),
        name: Symbol(4),
        params: vec![],
        body: AirBlock::new(
            vec![AirBinding {
                value: cot,
                expr: AirExpr::Copy(x),
                ty: TypeId(1),
                span: span(100, 120),
                role: AirOriginRole::Vjp {
                    primal_fn: AirFunctionId(0),
                    primal_bind: sum,
                },
            }],
            Some(cot),
            span(90, 130),
        ),
        return_ty: TypeId(1),
        span: span(80, 140),
        device: false,
        role: AirOriginRole::Primal,
    };
    AirProgram {
        functions: vec![primal, backward],
    }
}

#[test]
fn sexp_origins_round_trip_all_four_roles() {
    let entries = vec![
        AirOriginEntry {
            def: DefId(12),
            span: span(100, 240),
            role: AirOriginRole::Primal,
        },
        AirOriginEntry {
            def: DefId(12),
            span: span(210, 245),
            role: AirOriginRole::Unroll {
                loop_span_start: 210,
                iter: 0,
            },
        },
        AirOriginEntry {
            def: DefId(40),
            span: span(300, 320),
            role: AirOriginRole::Lifted {
                closure_span_start: 300,
            },
        },
        AirOriginEntry {
            def: DefId(20),
            span: span(400, 450),
            role: AirOriginRole::Vjp {
                primal_fn: AirFunctionId(0),
                primal_bind: AirValueId(2),
            },
        },
    ];
    assert_eq!(round_trip_origins(&entries), entries);

    let body = encode_origins(&entries).unwrap();
    let text = Sexp::List(
        std::iter::once(Sexp::Symbol("origins".into()))
            .chain(body)
            .collect(),
    )
    .to_string_compact();
    assert!(text.contains("(role primal)"));
    assert!(text.contains("(unroll (loop 210) (iter 0))"));
    assert!(text.contains("(lifted (closure 300))"));
    assert!(text.contains("(vjp (primal_fn f0) (primal_bind v2))"));
}

#[test]
fn sexp_origins_deduplicates_identical_rows() {
    let mut builder = OriginTableBuilder::new();
    let a = builder
        .intern(AirOriginEntry {
            def: DefId(1),
            span: span(0, 10),
            role: AirOriginRole::Primal,
        })
        .unwrap();
    let b = builder
        .intern(AirOriginEntry {
            def: DefId(1),
            span: span(0, 10),
            role: AirOriginRole::Primal,
        })
        .unwrap();
    let c = builder
        .intern(AirOriginEntry {
            def: DefId(1),
            span: span(0, 10),
            role: AirOriginRole::Lifted {
                closure_span_start: 0,
            },
        })
        .unwrap();
    assert_eq!(a, 0);
    assert_eq!(b, 0, "identical rows share one handle");
    assert_eq!(c, 1, "distinct role is a new row");
    assert_eq!(builder.len(), 2);
}

#[test]
fn sexp_origins_stable_ascending_handles() {
    let entries = [
        AirOriginEntry {
            def: DefId(1),
            span: span(0, 1),
            role: AirOriginRole::Primal,
        },
        AirOriginEntry {
            def: DefId(2),
            span: span(2, 3),
            role: AirOriginRole::Primal,
        },
    ];
    let body = encode_origins(&entries).unwrap();
    assert_eq!(
        body[0]
            .to_string_compact()
            .chars()
            .take(3)
            .collect::<String>(),
        "(o0"
    );
    assert!(body[1].to_string_compact().starts_with("(o1 "));

    let err = decode_origins(&[Sexp::List(vec![
        Sexp::Symbol("o1".into()),
        Sexp::List(vec![Sexp::Symbol("def".into()), Sexp::Uint(1)]),
        Sexp::List(vec![
            Sexp::Symbol("span".into()),
            Sexp::Uint(0),
            Sexp::Uint(1),
        ]),
        Sexp::List(vec![
            Sexp::Symbol("role".into()),
            Sexp::Symbol("primal".into()),
        ]),
    ])]);
    assert!(matches!(
        err,
        Err(OriginCodecError::HandleGap {
            expected: 0,
            found: 1
        })
    ));
}

#[test]
fn sexp_companions_round_trip_five_fields() {
    let links = vec![
        AirCompanionLink {
            primal: AirFunctionId(0),
            backward: AirFunctionId(1),
            wrt: vec![AirValueId(1), AirValueId(0)],
            explicit_wrt: true,
            device: false,
        },
        AirCompanionLink {
            primal: AirFunctionId(2),
            backward: AirFunctionId(3),
            wrt: vec![],
            explicit_wrt: false,
            device: true,
        },
    ];
    let body = encode_companions(&links);
    let decoded = decode_companions(&body).expect("decode");
    assert_eq!(decoded, links);

    let text = Sexp::List(
        std::iter::once(Sexp::Symbol("companions".into()))
            .chain(body)
            .collect(),
    )
    .to_string_compact();
    assert!(text.contains("(primal f0)"));
    assert!(text.contains("(backward f1)"));
    assert!(text.contains("(wrt v1 v0)"));
    assert!(text.contains("(explicit_wrt true)"));
    assert!(text.contains("(device false)"));
    assert!(text.contains("(device true)"));
    // Preserve emit order of companion rows.
    let first = text.find("(primal f0)").unwrap();
    let second = text.find("(primal f2)").unwrap();
    assert!(first < second, "companion rows keep stable emit order");
}

#[test]
fn sexp_origins_companions_compose_with_envelope() {
    let origins = vec![AirOriginEntry {
        def: DefId(12),
        span: span(100, 240),
        role: AirOriginRole::Primal,
    }];
    let companions = vec![AirCompanionLink {
        primal: AirFunctionId(0),
        backward: AirFunctionId(1),
        wrt: vec![AirValueId(0)],
        explicit_wrt: false,
        device: false,
    }];
    let origins_body = encode_origins(&origins).unwrap();
    let companions_body = encode_companions(&companions);
    let empty: &[Sexp] = &[];
    let document = assemble_document([
        empty,
        origins_body.as_slice(),
        empty,
        companions_body.as_slice(),
    ]);
    let sections = parse_document_sections(&document.to_string_pretty()).unwrap();
    assert_eq!(decode_origins(&sections[1]).unwrap(), origins);
    assert_eq!(decode_companions(&sections[3]).unwrap(), companions);
}

#[test]
fn sexp_origins_reject_dangling_origin_and_vjp_binding() {
    let program = sample_program();
    let origins = vec![
        AirOriginEntry {
            def: DefId(10),
            span: span(1, 60),
            role: AirOriginRole::Primal,
        },
        AirOriginEntry {
            def: DefId(20),
            span: span(100, 120),
            role: AirOriginRole::Vjp {
                primal_fn: AirFunctionId(0),
                primal_bind: AirValueId(2),
            },
        },
        AirOriginEntry {
            def: DefId(20),
            span: span(200, 210),
            role: AirOriginRole::Vjp {
                primal_fn: AirFunctionId(0),
                // Parameter, not a binding — must fail.
                primal_bind: AirValueId(0),
            },
        },
    ];

    assert!(validate_origins(&origins[..2], &program, &[0, 1]).is_ok());
    assert!(matches!(
        validate_origins(&origins[..2], &program, &[0, 1, 9]),
        Err(OriginCodecError::DanglingReference { .. })
    ));
    assert!(matches!(
        validate_origins(&origins, &program, &[]),
        Err(OriginCodecError::DanglingReference { detail })
            if detail.contains("vjp")
    ));
}

#[test]
fn sexp_companions_reject_dangling_primal_backward_wrt() {
    let program = sample_program();
    let ok = AirCompanionLink {
        primal: AirFunctionId(0),
        backward: AirFunctionId(1),
        wrt: vec![AirValueId(0), AirValueId(1)],
        explicit_wrt: false,
        device: false,
    };
    assert!(validate_companions(std::slice::from_ref(&ok), &program).is_ok());

    let dangling_primal = AirCompanionLink {
        primal: AirFunctionId(9),
        ..ok.clone()
    };
    assert!(matches!(
        validate_companions(std::slice::from_ref(&dangling_primal), &program),
        Err(OriginCodecError::DanglingReference { .. })
    ));

    let dangling_backward = AirCompanionLink {
        backward: AirFunctionId(9),
        ..ok.clone()
    };
    assert!(matches!(
        validate_companions(std::slice::from_ref(&dangling_backward), &program),
        Err(OriginCodecError::DanglingReference { .. })
    ));

    let dangling_wrt = AirCompanionLink {
        wrt: vec![AirValueId(99)],
        ..ok.clone()
    };
    assert!(matches!(
        validate_companions(std::slice::from_ref(&dangling_wrt), &program),
        Err(OriginCodecError::DanglingReference { .. })
    ));

    let same_fn = AirCompanionLink {
        backward: AirFunctionId(0),
        ..ok.clone()
    };
    assert!(matches!(
        validate_companions(std::slice::from_ref(&same_fn), &program),
        Err(OriginCodecError::DanglingReference { .. })
    ));

    let duplicate = vec![ok.clone(), ok];
    assert!(matches!(
        validate_companions(&duplicate, &program),
        Err(OriginCodecError::DuplicateCompanion {
            primal: AirFunctionId(0)
        })
    ));
}

#[test]
fn sexp_origins_collect_deduplicates_from_program() {
    let program = sample_program();
    let table = collect_origins(&program).expect("collect");
    // Function primal + binding primal + function primal + vjp binding.
    // The two function-level primal rows differ by def/span; the binding
    // primal differs by span; the vjp row is distinct.
    assert!(table.len() >= 3);
    assert!(
        table
            .iter()
            .any(|entry| matches!(entry.role, AirOriginRole::Vjp { .. }))
    );
    let again = collect_origins(&program).expect("collect");
    assert_eq!(table, again, "collect_origins is deterministic");
}

#[test]
fn sexp_origins_reject_unknown_role() {
    let err = decode_origins(&[Sexp::List(vec![
        Sexp::Symbol("o0".into()),
        Sexp::List(vec![Sexp::Symbol("def".into()), Sexp::Uint(1)]),
        Sexp::List(vec![
            Sexp::Symbol("span".into()),
            Sexp::Uint(0),
            Sexp::Uint(1),
        ]),
        Sexp::List(vec![
            Sexp::Symbol("role".into()),
            Sexp::List(vec![Sexp::Symbol("forward".into())]),
        ]),
    ])]);
    assert!(matches!(
        err,
        Err(OriginCodecError::Malformed { detail }) if detail.contains("unknown origin role")
    ));
}
