use super::{
    AirType, FloatEndpoint, TypeCodecError, TypeElement, decode_types, encode_types,
    materialize_types, project_types,
};
use crate::sexp::{DOCUMENT_SECTIONS, assemble_document, parse_document_sections};
use radix_sexp::sexp::Sexp;
use radix_types::{FloatPolicy, IndexExpr, IntPolicy, NumericWidth, Primitive, Type, TypeTable};

fn round_trip(entries: &[AirType]) -> Vec<AirType> {
    let body = encode_types(entries).expect("encode");
    decode_types(&body).expect("decode")
}

#[test]
fn sexp_types_round_trip_tuple_of_prior_handles() {
    let entries = vec![
        AirType::Width(NumericWidth::F32),
        AirType::Tensor {
            element: TypeElement::Width(NumericWidth::F32),
            dims: vec![2],
        },
        AirType::Tuple(vec![1, 1]),
    ];
    assert_eq!(round_trip(&entries), entries);
    let materialized = materialize_types(&entries).unwrap();
    assert!(materialized.ids[2].is_some());
}

#[test]
fn sexp_types_round_trip_empty_tuple_unit() {
    let entries = vec![AirType::Tuple(vec![])];
    assert_eq!(round_trip(&entries), entries);
    let body = encode_types(&entries).expect("encode");
    assert_eq!(
        body,
        vec![Sexp::List(vec![
            Sexp::Symbol("t0".into()),
            Sexp::List(vec![Sexp::Symbol("tuple".into())]),
        ])]
    );
    let materialized = materialize_types(&entries).unwrap();
    assert!(materialized.ids[0].is_some());
}

#[test]
fn sexp_types_round_trip_admitted_forms() {
    let entries = vec![
        AirType::Width(NumericWidth::F64),
        AirType::Width(NumericWidth::I64),
        AirType::Exact,
        AirType::Bool,
        AirType::RangedInt {
            width: NumericWidth::I64,
            policy: IntPolicy::Trapping,
            lo: 0,
            hi: 16,
        },
        AirType::PolicyFloat {
            width: NumericWidth::F32,
            policy: FloatPolicy::Trapping,
        },
        AirType::RangedFloat {
            width: NumericWidth::F64,
            policy: FloatPolicy::Trapping,
            lo: FloatEndpoint::Bits(0),
            hi: FloatEndpoint::PosInf,
            inclusive: true,
        },
        AirType::RangedFloat {
            width: NumericWidth::F64,
            policy: FloatPolicy::Trapping,
            lo: FloatEndpoint::NegInf,
            hi: FloatEndpoint::Bits(1.0f64.to_bits()),
            inclusive: false,
        },
        AirType::Tensor {
            element: TypeElement::Width(NumericWidth::F64),
            dims: vec![4, 4],
        },
        AirType::Tensor {
            element: TypeElement::Ref(0),
            dims: vec![2],
        },
    ];
    assert_eq!(round_trip(&entries), entries);
}

#[test]
fn sexp_types_deterministic_encode_text() {
    let entries = [
        AirType::Width(NumericWidth::F64),
        AirType::RangedInt {
            width: NumericWidth::I64,
            policy: IntPolicy::Trapping,
            lo: 0,
            hi: 16,
        },
        AirType::RangedFloat {
            width: NumericWidth::F64,
            policy: FloatPolicy::Saturating,
            lo: FloatEndpoint::Bits(0),
            hi: FloatEndpoint::Bits(1.0f64.to_bits()),
            inclusive: true,
        },
        AirType::Exact,
    ];
    let body = encode_types(&entries).unwrap();
    let empty: &[Sexp] = &[];
    let text = assemble_document([body.as_slice(), empty, empty, empty]).to_string_pretty();
    let body2 = encode_types(&entries).unwrap();
    let again = assemble_document([body2.as_slice(), empty, empty, empty]).to_string_pretty();
    assert_eq!(text, again);

    // Finite float endpoints use uppercase #x bits (bar-quoted by handroll).
    assert!(text.contains("|#x0000000000000000|"));
    assert!(text.contains("|#x3FF0000000000000|"));
    assert!(text.contains("(ranged-signed i64 trapping +0 +16)"));
    assert!(text.contains("(t3 (exact))"));
}

#[test]
fn sexp_types_infinite_float_bounds() {
    let inclusive_pos = AirType::RangedFloat {
        width: NumericWidth::F64,
        policy: FloatPolicy::Trapping,
        lo: FloatEndpoint::Bits(0),
        hi: FloatEndpoint::PosInf,
        inclusive: true,
    };
    let exclusive_neg = AirType::RangedFloat {
        width: NumericWidth::F64,
        policy: FloatPolicy::Trapping,
        lo: FloatEndpoint::NegInf,
        hi: FloatEndpoint::Bits(1.0f64.to_bits()),
        inclusive: false,
    };
    assert_eq!(
        round_trip(std::slice::from_ref(&inclusive_pos)),
        vec![inclusive_pos]
    );
    assert_eq!(
        round_trip(std::slice::from_ref(&exclusive_neg)),
        vec![exclusive_neg]
    );

    let body = encode_types(&[AirType::RangedFloat {
        width: NumericWidth::F64,
        policy: FloatPolicy::Trapping,
        lo: FloatEndpoint::NegInf,
        hi: FloatEndpoint::PosInf,
        inclusive: true,
    }])
    .unwrap();
    let text = Sexp::List(
        std::iter::once(Sexp::Symbol("types".into()))
            .chain(body)
            .collect(),
    )
    .to_string_compact();
    assert!(text.contains("neg_inf"));
    assert!(text.contains("pos_inf"));
    assert!(!text.contains("+inf.0"));
    assert!(!text.contains("-inf.0"));
}

#[test]
fn sexp_types_finite_integer_bounds() {
    let entry = AirType::RangedInt {
        width: NumericWidth::I8,
        policy: IntPolicy::Saturating,
        lo: -4,
        hi: 4,
    };
    assert_eq!(round_trip(std::slice::from_ref(&entry)), vec![entry]);

    // Unsigned non-negative bounds still round-trip when written as Uint atoms.
    let decoded = decode_types(&[Sexp::List(vec![
        Sexp::Symbol("t0".into()),
        Sexp::List(vec![
            Sexp::Symbol("ranged-int".into()),
            Sexp::Symbol("u8".into()),
            Sexp::Symbol("trapping".into()),
            Sexp::Uint(0),
            Sexp::Uint(16),
        ]),
    ])])
    .unwrap();
    assert_eq!(
        decoded,
        vec![AirType::RangedInt {
            width: NumericWidth::U8,
            policy: IntPolicy::Trapping,
            lo: 0,
            hi: 16,
        }]
    );
}

#[test]
fn sexp_types_rejects_malformed_and_unsupported() {
    type Case = (&'static str, fn(&TypeCodecError) -> bool);
    let cases: &[Case] = &[
        ("(t1 (f64))", |e| {
            matches!(
                e,
                TypeCodecError::HandleGap {
                    expected: 0,
                    found: 1
                }
            )
        }),
        ("(t0 (f64)) (t0 (i64))", |e| {
            matches!(e, TypeCodecError::DuplicateHandle { index: 0 })
        }),
        ("(t0 (inf))", |e| {
            matches!(e, TypeCodecError::UnsupportedType { .. })
        }),
        ("(t0 (array))", |e| {
            matches!(e, TypeCodecError::UnsupportedType { .. })
        }),
        ("(t0 (policy-float f64 wrapping))", |e| {
            matches!(e, TypeCodecError::Malformed { .. })
        }),
        (
            "(t0 (ranged-float f64 trapping pos_inf (bits |#x0000000000000000|) inclusive))",
            |e| matches!(e, TypeCodecError::Malformed { .. }),
        ),
        (
            "(t0 (ranged-float f64 trapping (bits |#x0000000000000000|) neg_inf inclusive))",
            |e| matches!(e, TypeCodecError::Malformed { .. }),
        ),
        (
            "(t0 (ranged-float f64 trapping (bits |#x7FF8000000000000|) (bits |#x3FF0000000000000|) inclusive))",
            |e| matches!(e, TypeCodecError::Malformed { .. }),
        ),
        (
            "(t0 (ranged-float f64 trapping (bits |#x0000000000000000|) (bits |#x3ff0000000000000|) inclusive))",
            |e| matches!(e, TypeCodecError::Malformed { .. }),
        ),
        (
            "(t0 (ranged-float f64 trapping 0.0 pos_inf inclusive))",
            |e| matches!(e, TypeCodecError::Malformed { .. }),
        ),
        ("(t0 (ranged-signed i64 trapping +5 +1))", |e| {
            matches!(e, TypeCodecError::Malformed { .. })
        }),
        ("(t0 (tensor f64 4))", |e| {
            matches!(e, TypeCodecError::Malformed { .. })
        }),
        ("(x0 (f64))", |e| {
            matches!(e, TypeCodecError::InvalidHandle { .. })
        }),
        ("f64", |e| matches!(e, TypeCodecError::InvalidEntry { .. })),
    ];

    for (fragment, check) in cases {
        let text =
            format!("(air (schema 1) (types {fragment}) (origins) (functions) (companions))");
        let sections = parse_document_sections(&text).unwrap();
        let err = decode_types(&sections[0]).expect_err(fragment);
        assert!(check(&err), "{fragment} => {err:?}");
    }
}

#[test]
fn sexp_types_type_table_project_materialize_round_trip() {
    let mut types = TypeTable::new();
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let ranged = types.ranged_int(IntPolicy::Trapping, NumericWidth::I64, 0, 16);
    let policy = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let ranged_float = types.ranged_float(
        FloatPolicy::Trapping,
        NumericWidth::F64,
        0.0,
        f64::INFINITY,
        true,
    );
    let dim0 = types.intern_index(IndexExpr::Literal(4));
    let dim1 = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim0, dim1]));
    let tensor = types.tensor_with_shape(f64_ty, shape);
    let bool_ty = types.primitive(Primitive::Bool);

    let ids = [f64_ty, ranged, policy, ranged_float, tensor, bool_ty];
    let projected = project_types(&types, &ids).unwrap();
    assert_eq!(projected[0], AirType::Width(NumericWidth::F64));
    assert_eq!(
        projected[1],
        AirType::RangedInt {
            width: NumericWidth::I64,
            policy: IntPolicy::Trapping,
            lo: 0,
            hi: 16,
        }
    );
    assert_eq!(
        projected[3],
        AirType::RangedFloat {
            width: NumericWidth::F64,
            policy: FloatPolicy::Trapping,
            lo: FloatEndpoint::Bits(0.0f64.to_bits()),
            hi: FloatEndpoint::PosInf,
            inclusive: true,
        }
    );
    assert_eq!(
        projected[4],
        AirType::Tensor {
            element: TypeElement::Width(NumericWidth::F64),
            dims: vec![4, 4],
        }
    );
    assert_eq!(projected[5], AirType::Bool);

    let wire = encode_types(&projected).unwrap();
    let decoded = decode_types(&wire).unwrap();
    assert_eq!(decoded, projected);

    let materialized = materialize_types(&decoded).unwrap();
    let live_ids: Vec<_> = materialized
        .ids
        .iter()
        .copied()
        .map(|id| id.expect("no exact slots in this fixture"))
        .collect();
    let reprojected = project_types(&materialized.types, &live_ids).unwrap();
    assert_eq!(reprojected, projected);
}

#[test]
fn sexp_types_exact_materialize_reserves_handle() {
    let entries = [
        AirType::Exact,
        AirType::Width(NumericWidth::F32),
        AirType::Tensor {
            element: TypeElement::Ref(1),
            dims: vec![3],
        },
    ];
    let materialized = materialize_types(&entries).unwrap();
    assert!(materialized.exact[0]);
    assert!(!materialized.exact[1]);
    assert!(materialized.ids[0].is_none());
    assert!(materialized.ids[1].is_some());
    assert!(materialized.ids[2].is_some());

    let Err(err) = materialize_types(&[
        AirType::Exact,
        AirType::Tensor {
            element: TypeElement::Ref(0),
            dims: vec![1],
        },
    ]) else {
        panic!("expected exact tensor element to be rejected");
    };
    assert!(matches!(err, TypeCodecError::UnsupportedType { .. }));
}

#[test]
fn sexp_types_materialize_rejects_out_of_width_and_bad_policy_float() {
    let Err(err) = materialize_types(&[AirType::RangedInt {
        width: NumericWidth::I8,
        policy: IntPolicy::Trapping,
        lo: 0,
        hi: 1000,
    }]) else {
        panic!("expected out-of-width ranged-signed to be rejected");
    };
    assert!(matches!(err, TypeCodecError::Malformed { .. }), "{err}");

    let Err(err) = materialize_types(&[AirType::PolicyFloat {
        width: NumericWidth::I32,
        policy: FloatPolicy::Trapping,
    }]) else {
        panic!("expected integer policy-float width to be rejected");
    };
    assert!(matches!(err, TypeCodecError::Malformed { .. }), "{err}");

    let Err(err) = materialize_types(&[AirType::Width(NumericWidth::Inf)]) else {
        panic!("expected unbounded width to be rejected");
    };
    assert!(
        matches!(err, TypeCodecError::UnsupportedType { .. }),
        "{err}"
    );
}

#[test]
fn sexp_types_document_section_integration() {
    let entries = [
        AirType::Width(NumericWidth::F64),
        AirType::Tensor {
            element: TypeElement::Width(NumericWidth::F64),
            dims: vec![2],
        },
        AirType::Bool,
    ];
    let types_body = encode_types(&entries).unwrap();
    let empty: &[Sexp] = &[];
    let text = assemble_document([types_body.as_slice(), empty, empty, empty]).to_string_pretty();
    let sections = parse_document_sections(&text).unwrap();
    assert_eq!(DOCUMENT_SECTIONS[0], "types");
    assert_eq!(decode_types(&sections[0]).unwrap(), entries);
}

fn types_body(fragment: &str) -> Vec<Sexp> {
    let text = format!("(air (schema 1) (types {fragment}) (origins) (functions) (companions))");
    parse_document_sections(&text)
        .unwrap()
        .into_iter()
        .next()
        .unwrap()
}

#[test]
fn sexp_types_canonical_float_endpoints() {
    let row = "(t0 (ranged-float f32 trapping (bits |#x8000000000000000|) (bits |#x3FF0000000000001|) inclusive))";
    let decoded = decode_types(&types_body(row)).unwrap();
    let pos_zero = FloatEndpoint::Bits(0);
    let one = FloatEndpoint::Bits(1.0f64.to_bits());
    assert_eq!(
        decoded,
        vec![AirType::RangedFloat {
            width: NumericWidth::F32,
            policy: FloatPolicy::Trapping,
            lo: pos_zero,
            hi: one,
            inclusive: true,
        }]
    );
    let materialized = materialize_types(&decoded).unwrap();
    let ids: Vec<_> = materialized
        .ids
        .iter()
        .copied()
        .map(Option::unwrap)
        .collect();
    let projected = project_types(&materialized.types, &ids).unwrap();
    assert_eq!(decoded, projected);
    assert_eq!(
        encode_types(&decoded).unwrap(),
        encode_types(&projected).unwrap()
    );

    let pos_inf_bits = f64::INFINITY.to_bits();
    let neg_inf_bits = f64::NEG_INFINITY.to_bits();
    let inf_row = format!(
        "(t0 (ranged-float f64 trapping (bits |#x{neg_inf_bits:016X}|) (bits |#x{pos_inf_bits:016X}|) inclusive))"
    );
    let decoded_inf = decode_types(&types_body(&inf_row)).unwrap();
    assert_eq!(
        decoded_inf,
        vec![AirType::RangedFloat {
            width: NumericWidth::F64,
            policy: FloatPolicy::Trapping,
            lo: FloatEndpoint::NegInf,
            hi: FloatEndpoint::PosInf,
            inclusive: true,
        }]
    );
    let encoded = encode_types(&[AirType::RangedFloat {
        width: NumericWidth::F64,
        policy: FloatPolicy::Trapping,
        lo: FloatEndpoint::Bits(neg_inf_bits),
        hi: FloatEndpoint::Bits(pos_inf_bits),
        inclusive: true,
    }])
    .unwrap();
    assert_eq!(encoded, encode_types(&decoded_inf).unwrap());
    let text = Sexp::List(
        std::iter::once(Sexp::Symbol("types".into()))
            .chain(encoded)
            .collect(),
    )
    .to_string_compact();
    assert!(text.contains("neg_inf"));
    assert!(text.contains("pos_inf"));
    assert!(!text.contains(&format!("#x{pos_inf_bits:016X}")));
    assert!(!text.contains(&format!("#x{neg_inf_bits:016X}")));

    for fragment in [
        "(t0 (ranged-float f64 trapping (bits |#x7FF0000000000000|) (bits |#x3FF0000000000000|) inclusive))",
        "(t0 (ranged-float f64 trapping (bits |#x0000000000000000|) (bits |#xFFF0000000000000|) inclusive))",
        "(t0 (ranged-float f64 trapping (bits |#x7FF8000000000000|) (bits |#x3FF0000000000000|) inclusive))",
        "(t0 (ranged-float f32 trapping pos_inf (bits |#x0000000000000000|) inclusive))",
        "(t0 (ranged-float f32 trapping (bits |#x0000000000000000|) neg_inf inclusive))",
    ] {
        let err = decode_types(&types_body(fragment)).expect_err(fragment);
        assert!(
            matches!(err, TypeCodecError::Malformed { .. }),
            "{fragment} => {err}"
        );
    }

    let nan = AirType::RangedFloat {
        width: NumericWidth::F64,
        policy: FloatPolicy::Trapping,
        lo: FloatEndpoint::Bits(f64::NAN.to_bits()),
        hi: FloatEndpoint::Bits(1.0f64.to_bits()),
        inclusive: true,
    };
    assert!(encode_types(std::slice::from_ref(&nan)).is_err());
    let wrong_side = AirType::RangedFloat {
        width: NumericWidth::F64,
        policy: FloatPolicy::Trapping,
        lo: FloatEndpoint::Bits(pos_inf_bits),
        hi: FloatEndpoint::Bits(1.0f64.to_bits()),
        inclusive: true,
    };
    assert!(encode_types(std::slice::from_ref(&wrong_side)).is_err());
    let neg_zero = encode_types(&[AirType::RangedFloat {
        width: NumericWidth::F32,
        policy: FloatPolicy::Trapping,
        lo: FloatEndpoint::Bits(0x8000_0000_0000_0000),
        hi: FloatEndpoint::Bits(0x3FF0_0000_0000_0001),
        inclusive: true,
    }])
    .unwrap();
    assert_eq!(decode_types(&neg_zero).unwrap(), decoded);
}

#[test]
fn sexp_types_projection_order() {
    let mut types = TypeTable::new();
    let boolean = types.primitive(Primitive::Bool);
    let pair = types.tuple(vec![boolean, boolean]);
    let ranged = types.ranged_int(IntPolicy::Trapping, NumericWidth::I64, 0, 16);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.tensor_with_shape(ranged, shape);
    let bool_tensor = types.tensor_with_shape(boolean, shape);

    for ids in [[pair, boolean], [tensor, ranged]] {
        assert!(matches!(
            project_types(&types, &ids),
            Err(TypeCodecError::UnsupportedType { .. })
        ));
    }
    assert!(project_types(&types, &[pair]).is_err());
    assert!(project_types(&types, &[tensor]).is_err());

    for (ids, expected) in [
        (
            vec![boolean, pair],
            vec![AirType::Bool, AirType::Tuple(vec![0, 0])],
        ),
        (
            vec![boolean, ranged, tensor],
            vec![
                AirType::Bool,
                AirType::RangedInt {
                    width: NumericWidth::I64,
                    policy: IntPolicy::Trapping,
                    lo: 0,
                    hi: 16,
                },
                AirType::Tensor {
                    element: TypeElement::Ref(1),
                    dims: vec![4],
                },
            ],
        ),
        (
            vec![bool_tensor],
            vec![AirType::Tensor {
                element: TypeElement::Bool,
                dims: vec![4],
            }],
        ),
    ] {
        let projected = project_types(&types, &ids).unwrap();
        assert_eq!(projected, expected);
        let wire = encode_types(&projected).unwrap();
        let empty: &[Sexp] = &[];
        let text = assemble_document([wire.as_slice(), empty, empty, empty]).to_string_pretty();
        let doc = crate::sexp::decode_document_validated(&text, &mut radix_lexer::Interner::new())
            .unwrap();
        assert_eq!(doc.types, projected);
        let decoded = decode_types(&wire).unwrap();
        assert_eq!(decoded, projected);
        assert!(
            materialize_types(&decoded)
                .unwrap()
                .ids
                .iter()
                .all(Option::is_some)
        );
    }
}

#[test]
fn sexp_types_round_trip_and_validate_records() {
    let entries = vec![
        AirType::Width(NumericWidth::F32),
        AirType::Width(NumericWidth::I64),
        AirType::Record(vec![("z".to_owned(), 1), ("a".to_owned(), 0)]),
    ];
    let wire = encode_types(&entries).unwrap();
    let encoded_text = wire[2].to_string_pretty();
    assert!(encoded_text.contains("\"a\"") && encoded_text.contains("\"z\""));
    assert!(encoded_text.find("\"a\"") < encoded_text.find("\"z\""));
    let decoded = decode_types(&wire).unwrap();
    assert_eq!(
        decoded[2],
        AirType::Record(vec![("a".to_owned(), 0), ("z".to_owned(), 1)])
    );

    let dup = radix_sexp::sexp::parse("(t0 (record (\"a\" t0) (\"a\" t0)))").unwrap();
    assert!(matches!(
        decode_types(&[dup]),
        Err(TypeCodecError::Malformed { .. })
    ));
}

#[test]
fn sexp_types_indexed_prior_rows() {
    use super::project_types_with_names;
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let name = interner.intern("field");
    let boolean = types.primitive(Primitive::Bool);
    for records in [false, true] {
        let mut ids = vec![boolean];
        for _ in 0..512 {
            let previous = *ids.last().unwrap();
            ids.push(if records {
                types.record([(name, previous)])
            } else {
                types.tuple(vec![previous])
            });
        }
        for n in [256, 512] {
            let projected = project_types_with_names(&types, &ids[..=n], &interner).unwrap();
            for (i, row) in projected.iter().enumerate().skip(1) {
                let expected = if records {
                    AirType::Record(vec![("field".into(), (i - 1) as u32)])
                } else {
                    AirType::Tuple(vec![(i - 1) as u32])
                };
                assert_eq!(*row, expected);
            }
        }
        let duplicate = [boolean, boolean, ids[1]];
        let projected = project_types_with_names(&types, &duplicate, &interner).unwrap();
        let expected = if records {
            AirType::Record(vec![("field".into(), 0)])
        } else {
            AirType::Tuple(vec![0])
        };
        assert_eq!(projected[2], expected);
        let detail = if records {
            "record field missing from dense types table"
        } else {
            "tuple member missing from dense types table"
        };
        for bad in [vec![ids[1]], vec![ids[1], boolean]] {
            let err = project_types_with_names(&types, &bad, &interner).unwrap_err();
            assert!(
                matches!(err, TypeCodecError::UnsupportedType { detail: ref d } if d == detail)
            );
        }
    }
}
