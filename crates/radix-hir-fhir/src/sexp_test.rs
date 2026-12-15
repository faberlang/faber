use crate::{HirArtifactError, sexp::*};
use handroll::sexp::{Sexp, parse};
use radix_lexer::Interner;
use radix_types::{
    CLOSURE_LIFT_DEF_ID_BASE, COMPANION_DEF_ID_FLAG, DefId, HIR_SYNTHETIC_DEF_ID_BASE,
    PACKAGE_MIR_SYNTHETIC_DEF_BASE, PROVIDER_DEF_ID_BASE, USER_DEF_ID_BASE,
};

fn text_roundtrip(value: Sexp) -> Sexp {
    parse(&value.to_string_compact()).unwrap()
}

#[test]
fn sexp_policy_domain_kinds_roundtrip() {
    let mut interner = Interner::new();
    let member = interner.intern("summa");
    for domain in [
        radix_types::PolicyDomain::named(vec![member]),
        radix_types::PolicyDomain::listed(vec![member]),
    ] {
        let encoded = text_roundtrip(encode_policy_domain(&domain, &interner));
        assert_eq!(
            decode_policy_domain(&encoded, &mut interner).unwrap(),
            domain
        );
    }
    assert!(
        decode_policy_domain(&parse("(domain unknown \"summa\")").unwrap(), &mut interner).is_err()
    );
}

#[test]
fn sexp_exact_atoms() {
    for n in [i128::MIN, -1, 0, 1, i128::MAX] {
        assert_eq!(decode_i128(&text_roundtrip(encode_i128(n))).unwrap(), n);
    }
    for n in [0, 1, u64::MAX] {
        assert_eq!(decode_u64(&text_roundtrip(encode_u64(n))).unwrap(), n);
    }
    for bits in [
        0,
        1,
        1 << 63,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        0x7ff8_0000_0000_1234,
        u64::MAX,
    ] {
        assert_eq!(
            decode_f64(&text_roundtrip(encode_f64(f64::from_bits(bits))))
                .unwrap()
                .to_bits(),
            bits
        );
    }
    assert!(decode_i128(&Sexp::Uint(1)).is_err());
    assert!(decode_i128(&Sexp::Float(1.0)).is_err());
    assert!(decode_u64(&Sexp::Int(1)).is_err());
    for text in [
        "(f64-bits)",
        "(f64-bits 1 2)",
        "(float 1)",
        "(f64-bits 1.0)",
        "(f64-bits +1)",
    ] {
        assert!(
            matches!(
                decode_f64(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    assert!(parse("170141183460469231731687303715884105728").is_err());
}

#[test]
fn sexp_symbol_raw_text() {
    let mut source = Interner::new();
    let sym = source.intern_raw("e\u{301}\n\"text");
    let mut destination = Interner::new();
    destination.intern_raw("other");
    let decoded = decode_symbol(
        &text_roundtrip(encode_symbol(sym, &source)),
        &mut destination,
    )
    .unwrap();
    assert_eq!(destination.resolve(decoded), "e\u{301}\n\"text");
    assert_ne!(sym, decoded);
    assert!(decode_symbol(&Sexp::Symbol("text".into()), &mut destination).is_err());
}

#[test]
fn sexp_def_id_bands_and_tampering() {
    for n in [
        1,
        USER_DEF_ID_BASE - 1,
        USER_DEF_ID_BASE,
        HIR_SYNTHETIC_DEF_ID_BASE - 1,
        HIR_SYNTHETIC_DEF_ID_BASE,
        CLOSURE_LIFT_DEF_ID_BASE - 1,
        CLOSURE_LIFT_DEF_ID_BASE,
        PACKAGE_MIR_SYNTHETIC_DEF_BASE - 1,
        PACKAGE_MIR_SYNTHETIC_DEF_BASE,
        PROVIDER_DEF_ID_BASE - 1,
        PROVIDER_DEF_ID_BASE,
        COMPANION_DEF_ID_FLAG - 1,
        COMPANION_DEF_ID_FLAG,
        u32::MAX - 1,
    ] {
        assert_eq!(
            decode_def_id(&text_roundtrip(encode_def_id(DefId(n)).unwrap())).unwrap(),
            DefId(n)
        );
    }
    assert!(encode_def_id(DefId(0)).is_err());
    assert!(encode_def_id(DefId::INVALID).is_err());
    for text in [
        "(def builtin 0)",
        "(def builtin 4096)",
        "(def user 999999)",
        "(def provider 4096)",
        "(def companion 2147483647)",
        "(def companion 18446744073709551615)",
        "(def mystery 1)",
        "(other builtin 1)",
        "(def builtin)",
        "(def builtin 1 2)",
        "(def builtin +1)",
    ] {
        assert!(
            matches!(
                decode_def_id(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_node_and_reader_errors() {
    let value = text_roundtrip(node("example", [Sexp::Bool(true)]));
    assert_eq!(children(&value, "example", 1).unwrap(), &[Sexp::Bool(true)]);
    assert!(children(&value, "other", 1).is_err());
    assert!(children(&value, "example", 0).is_err());
    assert!(children(&Sexp::List(vec![]), "example", 0).is_err());
    for text in [
        "(",
        "1 2",
        "170141183460469231731687303715884105728",
        "1e9999",
    ] {
        assert!(
            matches!(
                parse_text(text),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_index_variants_and_runtime_origins() {
    use radix_types::{IndexExpr as I, IndexId as Id, IndexVar, RuntimeExtentId as R};
    let mut source = Interner::new();
    let a = source.intern_raw("field\nα");
    let b = source.intern_raw("other");
    let fields = vec![a, b];
    let def = DefId(USER_DEF_ID_BASE);
    let origins = vec![
        R::ScalarBinding(def),
        R::ScalarParameter { parameter: 1 },
        R::TensorBindingAxis {
            binding: def,
            axis: 2,
        },
        R::TensorFieldAxis {
            binding: def,
            fields: fields.clone(),
            axis: 3,
        },
        R::ScalarExpression { expression: 4 },
        R::ExpressionAxis {
            expression: 5,
            axis: 6,
        },
        R::ExpressionFieldAxis {
            expression: 7,
            fields: fields.clone(),
            axis: 8,
        },
        R::CallArgumentAxis {
            argument: 9,
            axis: 10,
        },
        R::CallArgumentElementAxis {
            argument: 11,
            axis: 12,
        },
        R::CallArgumentFieldAxis {
            argument: 13,
            fields: fields.clone(),
            axis: 14,
        },
        R::FunctionParameterAxis {
            parameter: 15,
            axis: 16,
        },
        R::FunctionParameterFieldAxis {
            parameter: 17,
            fields,
            axis: 18,
        },
        R::FunctionParameterElementAxis {
            parameter: 19,
            axis: 20,
        },
        R::TensorBindingElementAxis {
            binding: def,
            axis: 21,
        },
    ];
    let mut values = vec![
        I::Literal(u64::MAX),
        I::Param(a),
        I::LengthRange {
            min: 0,
            max: None,
            inclusive: false,
        },
        I::LengthRange {
            min: 1,
            max: Some(u64::MAX),
            inclusive: true,
        },
        I::Affine {
            base: Id(2),
            offset: i128::MIN,
        },
        I::Divide {
            numerator: Id(3),
            divisor: 7,
        },
        I::Tuple(vec![]),
        I::Tuple(vec![Id(1), Id(u32::MAX)]),
        I::Infer(IndexVar(u32::MAX)),
        I::Unspecified,
        I::Add {
            lhs: Id(1),
            rhs: Id(2),
        },
        I::Subtract {
            lhs: Id(3),
            rhs: Id(4),
        },
        I::Scale {
            base: Id(5),
            factor: 9,
        },
    ];
    values.extend(origins.into_iter().map(I::Runtime));
    let mut destination = Interner::new();
    destination.intern_raw("unrelated");
    for value in values {
        let encoded = encode_index(&value, &source).unwrap();
        let decoded = decode_index(&text_roundtrip(encoded.clone()), &mut destination).unwrap();
        let mut expected = value.clone();
        let mut remap = |symbol| destination.intern_raw(source.resolve(symbol));
        match &mut expected {
            I::Param(symbol) => *symbol = remap(*symbol),
            I::Runtime(
                R::TensorFieldAxis { fields, .. }
                | R::ExpressionFieldAxis { fields, .. }
                | R::CallArgumentFieldAxis { fields, .. }
                | R::FunctionParameterFieldAxis { fields, .. },
            ) => {
                fields
                    .iter_mut()
                    .for_each(|symbol| *symbol = remap(*symbol));
            }
            _ => {}
        }
        assert_eq!(decoded, expected, "{value:?}");
    }
    assert_ne!(a, destination.intern_raw("field\nα"));
}

#[test]
fn sexp_index_rejects_tampering() {
    let mut interner = Interner::new();
    for text in [
        "(unknown)",
        "(literal)",
        "(literal 1 2)",
        "(literal +1)",
        "(param word)",
        "(affine 0 1)",
        "(affine 4294967296 +1)",
        "(length-range 0 #nil 1)",
        "(unspecified 0)",
        "(tuple +1)",
        "(runtime (unknown))",
        "(runtime (scalar-binding (def mystery 0)))",
        "(runtime (expression-field-axis 1 (fields word) 0))",
        "(runtime (expression-field-axis 1 (other \"x\") 0))",
        "(runtime (scalar-parameter 1 2))",
    ] {
        assert!(
            matches!(
                decode_index(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_record_fields_canonical_and_remapped() {
    use radix_types::TypeId;
    let mut source = Interner::new();
    let z = source.intern_raw("z");
    let a = source.intern_raw("a\nα");
    let fields = [(z, TypeId(3)), (a, TypeId(u32::MAX))];
    let reversed = [(a, TypeId(u32::MAX)), (z, TypeId(3))];
    let encoded = encode_record_fields(fields.iter().map(|(a, b)| (a, b)), &source);
    assert_eq!(
        encoded,
        encode_record_fields(reversed.iter().map(|(a, b)| (a, b)), &source)
    );
    let mut dest = Interner::new();
    dest.intern_raw("unrelated");
    dest.intern_raw("another");
    let decoded = decode_record_fields(&text_roundtrip(encoded), &mut dest).unwrap();
    assert_eq!(
        decoded
            .iter()
            .map(|(s, t)| (dest.resolve(*s), *t))
            .collect::<Vec<_>>(),
        vec![("a\nα", TypeId(u32::MAX)), ("z", TypeId(3))]
    );
    assert_ne!(decoded[0].0, a);
    assert!(
        decode_record_fields(
            &text_roundtrip(encode_record_fields(
                [].iter().map(|(a, b)| (a, b)),
                &source
            )),
            &mut dest
        )
        .unwrap()
        .is_empty()
    );
}

#[test]
fn sexp_record_fields_reject_tampering() {
    let mut interner = Interner::new();
    for text in [
        "(other)",
        "(record (field \"a\" 1) (field \"a\" 2))",
        "(record (field \"a\"))",
        "(record (field \"a\" 1 2))",
        "(record (unknown \"a\" 1))",
        "(record (field a 1))",
        "(record (field \"a\" 4294967296))",
        "(record (field \"a\" +1))",
    ] {
        assert!(
            matches!(
                decode_record_fields(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_alias_distinct_and_checked() {
    use radix_types::TypeId;
    let value = encode_alias(DefId(USER_DEF_ID_BASE), TypeId(u32::MAX)).unwrap();
    assert_eq!(
        decode_alias(&text_roundtrip(value)).unwrap(),
        (DefId(USER_DEF_ID_BASE), TypeId(u32::MAX))
    );
    assert!(encode_alias(DefId::INVALID, TypeId(0)).is_err());
    for text in [
        "(alias)",
        "(alias (def user 0))",
        "(alias (def user 0) 1 2)",
        "(array (def user 0) 1)",
        "(alias (def mystery 0) 1)",
        "(alias (def user 0) 4294967296)",
        "(alias (def user 0) +1)",
    ] {
        assert!(
            matches!(
                decode_alias(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_closed_semantic_leaves() {
    macro_rules! check {
        ($encode:ident, $decode:ident, $ty:ty, [$($variant:ident => $text:literal),+ $(,)?]) => {{
            $(
                let value = <$ty>::$variant;
                let encoded = $encode(value);
                assert_eq!(encoded.to_string_compact(), $text);
                assert_eq!($decode(&text_roundtrip(encoded)).unwrap(), value);
            )+
            for bad in [Sexp::Symbol("not-a-variant".into()), Sexp::Str("owned".into()), Sexp::List(vec![])] {
                assert!(matches!($decode(&bad), Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })));
            }
        }};
    }
    use radix_types::*;
    check!(encode_primitive, decode_primitive, Primitive, [Ascii => "ascii", String => "string", Int => "int", Float => "float", Bool => "bool", None => "none", Void => "void", Never => "never", Unknown => "unknown", Bytes => "bytes", Regex => "regex", Match => "match", Json => "json", Value => "value", Instant => "instant", Char => "char", Signed => "signed", Unsigned => "unsigned", Decimal => "decimal"]);
    check!(encode_int_policy, decode_int_policy, IntPolicy, [Trapping => "trapping", Wrapping => "wrapping", Saturating => "saturating"]);
    check!(encode_float_policy, decode_float_policy, FloatPolicy, [Trapping => "trapping", Saturating => "saturating"]);
    check!(encode_instans_precision, decode_instans_precision, InstansPrecision, [Millis => "millis", Micros => "micros", Nanos => "nanos"]);
    check!(encode_semantic_mutability, decode_semantic_mutability, SemanticMutability, [Immutable => "immutable", Mutable => "mutable", Own => "own", Copy => "copy"]);
    check!(encode_marker_family, decode_marker_family, MarkerFamily, [Wrapping => "wrapping", Saturating => "saturating", Instant => "instant"]);
    check!(encode_builtin_tensor_edge_policy, decode_builtin_tensor_edge_policy, BuiltinTensorEdgePolicy, [Clamp => "clamp", Reflect => "reflect", Wrap => "wrap"]);
    check!(encode_generic_param_sort, decode_generic_param_sort, GenericParamSort, [Type => "type", Size => "size", Policy => "policy"]);
    check!(encode_semantic_param_mode, decode_semantic_param_mode, SemanticParamMode, [Owned => "owned", Ref => "ref", MutRef => "mut-ref", Move => "move"]);
}

#[test]
fn sexp_inference_variable_atoms() {
    use radix_types::{IndexVar, InferVar};
    for n in [0, 1, u32::MAX] {
        assert_eq!(
            decode_infer_var(&text_roundtrip(encode_infer_var(InferVar(n)))).unwrap(),
            InferVar(n)
        );
        assert_eq!(
            decode_index_var(&text_roundtrip(encode_index_var(IndexVar(n)))).unwrap(),
            IndexVar(n)
        );
    }
    for bad in [
        Sexp::Uint(u64::from(u32::MAX) + 1),
        Sexp::Int(1),
        Sexp::Symbol("1".into()),
    ] {
        assert!(matches!(
            decode_infer_var(&bad),
            Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
        ));
        assert!(matches!(
            decode_index_var(&bad),
            Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
        ));
    }
}

#[test]
fn sexp_width_and_policy_leaves() {
    use radix_types::policy_inference::PolicyVar;
    use radix_types::{BitsWidth, DecimalFormat, FloatFormat, NumericWidth};

    let widths = [
        NumericWidth::I8,
        NumericWidth::I16,
        NumericWidth::I32,
        NumericWidth::I64,
        NumericWidth::U8,
        NumericWidth::U16,
        NumericWidth::U32,
        NumericWidth::U64,
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::F32,
        NumericWidth::F64,
        NumericWidth::D64,
        NumericWidth::Inf,
        NumericWidth::SignedBits(2),
        NumericWidth::SignedBits(127),
        NumericWidth::SignedBits(u16::MAX),
        NumericWidth::UnsignedBits(1),
        NumericWidth::UnsignedBits(63),
        NumericWidth::UnsignedBits(u16::MAX),
        NumericWidth::FloatBits(FloatFormat::new(false, 8, 0).unwrap()),
        NumericWidth::FloatBits(FloatFormat::new(true, 4, 3).unwrap()),
        NumericWidth::DecimalBits(DecimalFormat::new(32, 4).unwrap()),
        NumericWidth::DecimalBits(DecimalFormat::new(64, 18).unwrap()),
    ];
    for width in widths {
        assert_eq!(
            decode_numeric_width(&text_roundtrip(encode_numeric_width(width))).unwrap(),
            width,
            "{width:?}"
        );
    }
    assert_eq!(
        encode_numeric_width(NumericWidth::I8).to_string_compact(),
        "i8"
    );
    assert_eq!(
        encode_numeric_width(NumericWidth::SignedBits(127)).to_string_compact(),
        "(signed-bits 127)"
    );

    let bits = [
        BitsWidth::B8,
        BitsWidth::B16,
        BitsWidth::B32,
        BitsWidth::B64,
        BitsWidth::Width(513),
        BitsWidth::Width(u16::MAX),
    ];
    for width in bits {
        assert_eq!(
            decode_bits_width(&text_roundtrip(encode_bits_width(width))).unwrap(),
            width,
            "{width:?}"
        );
    }
    assert_eq!(encode_bits_width(BitsWidth::B8).to_string_compact(), "b8");

    for index in [0, 1, usize::MAX] {
        assert_eq!(
            decode_policy_var(&text_roundtrip(encode_policy_var(PolicyVar::from_index(
                index
            ))))
            .unwrap(),
            PolicyVar::from_index(index)
        );
    }

    for text in [
        "(signed-bits 8)",
        "(signed-bits 1)",
        "(signed-bits 0)",
        "(signed-bits 65536)",
        "(signed-bits +1)",
        "(unsigned-bits 16)",
        "(unsigned-bits 0)",
        "(float-bits #true 5 10)",
        "(float-bits #true 8 7)",
        "(float-bits #true 8 23)",
        "(float-bits #true 11 52)",
        "(decimal-bits 64 8)",
        "(float-bits #true 0 0)",
        "(float-bits #true 12 0)",
        "(decimal-bits 1 0)",
        "(decimal-bits 65 0)",
        "(decimal-bits 64 19)",
        "(signed-bits)",
        "(signed-bits 1 2)",
        "(unknown-width)",
        "\"i8\"",
        "bogus",
    ] {
        assert!(
            matches!(
                decode_numeric_width(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for text in [
        "(bits-width 8)",
        "(bits-width 16)",
        "(bits-width 0)",
        "(bits-width 65536)",
        "(bits-width +1)",
        "(signed-bits 4)",
        "(float-bits #t 8 23)",
        "b9",
        "8",
    ] {
        assert!(
            matches!(
                decode_bits_width(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for bad in [Sexp::Int(1), Sexp::Symbol("word".into())] {
        assert!(matches!(
            decode_policy_var(&bad),
            Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
        ));
    }
}

#[test]
fn sexp_type_roundtrip_every_variant() {
    use handroll::FxHashMap;
    use radix_lexer::Symbol;
    use radix_types::policy_inference::PolicyVar;
    use radix_types::*;

    fn remap_sig(sig: &FuncSig, source: &Interner, destination: &mut Interner) -> FuncSig {
        let mut word = |symbol: Symbol| destination.intern_raw(source.resolve(symbol));
        FuncSig {
            type_params: sig
                .type_params
                .iter()
                .map(|param| GenericParamDescriptor {
                    name: word(param.name),
                    sort: param.sort,
                    constraint: param.constraint.clone(),
                    default: param.default.as_ref().map(|default| match default {
                        SemanticGenericParamDefault::PolicyName(name) => {
                            SemanticGenericParamDefault::PolicyName(word(*name))
                        }
                        SemanticGenericParamDefault::Policy(GenericPolicyArg::Policy(name)) => {
                            SemanticGenericParamDefault::Policy(GenericPolicyArg::Policy(word(
                                *name,
                            )))
                        }
                        SemanticGenericParamDefault::Policy(GenericPolicyArg::Param(name)) => {
                            SemanticGenericParamDefault::Policy(GenericPolicyArg::Param(word(
                                *name,
                            )))
                        }
                        other => other.clone(),
                    }),
                    domain: param.domain.as_ref().map(|domain| PolicyDomain {
                        members: domain.members.iter().map(|&member| word(member)).collect(),
                        kind: domain.kind,
                    }),
                })
                .collect(),
            params: sig.params.clone(),
            ret: sig.ret,
            err: sig.err,
            is_async: sig.is_async,
            is_generator: sig.is_generator,
            is_capturing: sig.is_capturing,
            is_pure: sig.is_pure,
            is_readonly: sig.is_readonly,
            is_static: sig.is_static,
        }
    }

    fn remapped(value: &Type, source: &Interner, destination: &mut Interner) -> Type {
        let mut word = |symbol: Symbol| destination.intern_raw(source.resolve(symbol));
        match value {
            Type::Param(name) => Type::Param(word(*name)),
            Type::Record(fields) => {
                Type::Record(fields.iter().map(|(&name, &ty)| (word(name), ty)).collect())
            }
            Type::Applied(base, args) => Type::Applied(
                *base,
                args.iter()
                    .map(|arg| match arg {
                        AppliedArg::Policy(GenericPolicyArg::Policy(name)) => {
                            AppliedArg::Policy(GenericPolicyArg::Policy(word(*name)))
                        }
                        AppliedArg::Policy(GenericPolicyArg::Param(name)) => {
                            AppliedArg::Policy(GenericPolicyArg::Param(word(*name)))
                        }
                        other => *other,
                    })
                    .collect(),
            ),
            Type::Func(sig) => Type::Func(remap_sig(sig, source, destination)),
            other => other.clone(),
        }
    }

    let mut source = Interner::new();
    let t = source.intern_raw("T");
    let n = source.intern_raw("N");
    let p = source.intern_raw("P");
    let sum = source.intern_raw("sum");
    let q = source.intern_raw("Q");
    let alpha = source.intern_raw("a\nα");
    let zed = source.intern_raw("z");

    let full_sig = FuncSig {
        type_params: vec![
            GenericParamDescriptor {
                name: t,
                sort: GenericParamSort::Type,
                constraint: TypeParamConstraint::Implements(vec![ContractRef {
                    contract: DefId(USER_DEF_ID_BASE),
                    args: vec![TypeId(0), TypeId(u32::MAX)],
                }]),
                default: Some(SemanticGenericParamDefault::Type(TypeId(9))),
                domain: None,
            },
            GenericParamDescriptor {
                name: n,
                sort: GenericParamSort::Size,
                constraint: TypeParamConstraint::Any,
                default: Some(SemanticGenericParamDefault::Size(4)),
                domain: None,
            },
            GenericParamDescriptor {
                name: p,
                sort: GenericParamSort::Policy,
                constraint: TypeParamConstraint::OneOf(vec![TypeId(2)]),
                default: Some(SemanticGenericParamDefault::Policy(
                    GenericPolicyArg::Param(q),
                )),
                domain: Some(PolicyDomain::named(vec![sum, alpha])),
            },
        ],
        params: vec![
            ParamType {
                ty: TypeId(1),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
            ParamType {
                ty: TypeId(2),
                mode: SemanticParamMode::MutRef,
                optional: true,
                sponte: true,
            },
            ParamType {
                ty: TypeId(3),
                mode: SemanticParamMode::Move,
                optional: false,
                sponte: true,
            },
        ],
        ret: TypeId(3),
        err: Some(TypeId(4)),
        is_async: true,
        is_generator: false,
        is_capturing: true,
        is_pure: false,
        is_readonly: true,
        is_static: false,
    };
    let plain_sig = FuncSig {
        type_params: vec![],
        params: vec![],
        ret: TypeId(0),
        err: None,
        is_async: false,
        is_generator: true,
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: true,
    };

    let mut record = FxHashMap::default();
    record.insert(alpha, TypeId(u32::MAX));
    record.insert(zed, TypeId(3));

    let values = vec![
        Type::Primitive(Primitive::Ascii),
        Type::Primitive(Primitive::Decimal),
        Type::TensorEdgePolicy(BuiltinTensorEdgePolicy::Wrap),
        Type::Array(TypeId(0)),
        Type::BoundedArray {
            element: TypeId(1),
            capacity: IndexId(2),
        },
        Type::RangedArray {
            element: TypeId(1),
            min: 0,
            max: Some(u64::MAX),
        },
        Type::RangedArray {
            element: TypeId(1),
            min: 1,
            max: None,
        },
        Type::Queue(TypeId(3)),
        Type::BoundedQueue {
            element: TypeId(1),
            capacity: IndexId(0),
        },
        Type::Stack(TypeId(3)),
        Type::BoundedStack {
            element: TypeId(1),
            capacity: IndexId(u32::MAX),
        },
        Type::BoundedString {
            capacity: IndexId(5),
        },
        Type::BoundedAscii {
            capacity: IndexId(6),
        },
        Type::BoundedBytes {
            capacity: IndexId(7),
        },
        Type::Map(TypeId(8), TypeId(9)),
        Type::Ledger(TypeId(8), TypeId(9)),
        Type::Record(record),
        Type::Set(TypeId(10)),
        Type::Promise(TypeId(11)),
        Type::PromiseFailable(TypeId(11), TypeId(12)),
        Type::Cursor(TypeId(13)),
        Type::AsyncCursor(TypeId(13), TypeId(14)),
        Type::Tensor(TypeId(15), IndexId(16)),
        Type::Vector(TypeId(15), IndexId(17)),
        Type::Matrix(TypeId(15), IndexId(18)),
        Type::Sparse(TypeId(15), IndexId(19)),
        Type::Atomic(TypeId(20)),
        Type::Range(TypeId(21), IndexId(22)),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8),
        Type::SizedNumeric(
            Primitive::Float,
            NumericWidth::FloatBits(FloatFormat::new(false, 8, 0).unwrap()),
        ),
        Type::SizedNumeric(
            Primitive::Decimal,
            NumericWidth::DecimalBits(DecimalFormat::new(32, 4).unwrap()),
        ),
        Type::Bits(BitsWidth::B8),
        Type::Bits(BitsWidth::Width(513)),
        Type::Pages { count: IndexId(2) },
        Type::ModularWord(NumericWidth::U32),
        Type::ModularWord(NumericWidth::SignedBits(128)),
        Type::SaturatingWord(NumericWidth::UnsignedBits(65)),
        Type::RangedInt {
            policy: IntPolicy::Wrapping,
            width: NumericWidth::I8,
            lo: i128::MIN,
            hi: i128::MAX,
        },
        Type::WitnessRangedInt {
            policy: IntPolicy::Saturating,
            width: NumericWidth::U64,
            lo: IndexId(23),
            hi: IndexId(24),
        },
        Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32),
        Type::RangedFloat {
            policy: FloatPolicy::Saturating,
            width: NumericWidth::F64,
            lo: 0,
            hi: u64::MAX,
            hi_inclusive: true,
        },
        Type::SizedInstant(InstansPrecision::Nanos),
        Type::Option(TypeId(25)),
        Type::Ref(SemanticMutability::Own, TypeId(26)),
        Type::Struct(DefId(USER_DEF_ID_BASE)),
        Type::Enum(DefId(USER_DEF_ID_BASE + 7)),
        Type::Interface(DefId(HIR_SYNTHETIC_DEF_ID_BASE + 3)),
        Type::Alias(DefId(USER_DEF_ID_BASE + 2), TypeId(27)),
        Type::Func(full_sig),
        Type::Func(plain_sig),
        Type::Param(t),
        Type::Applied(
            TypeId(28),
            vec![
                AppliedArg::Type(TypeId(29)),
                AppliedArg::Size(IndexId(30)),
                AppliedArg::Policy(GenericPolicyArg::Policy(sum)),
                AppliedArg::Policy(GenericPolicyArg::Param(p)),
                AppliedArg::Policy(GenericPolicyArg::Infer(PolicyVar::from_index(usize::MAX))),
            ],
        ),
        Type::Applied(TypeId(31), vec![]),
        Type::Infer(InferVar(0)),
        Type::Infer(InferVar(u32::MAX)),
        Type::InferUnion(InferVar(7)),
        Type::MarkerHole {
            family: MarkerFamily::Instant,
            var: InferVar(u32::MAX),
        },
        Type::Union(vec![]),
        Type::Union(vec![TypeId(2), TypeId(1)]),
        Type::Intersection(vec![TypeId(2), TypeId(1)]),
        Type::Tuple(vec![]),
        Type::Tuple(vec![TypeId(1), TypeId(2), TypeId(3)]),
        Type::Error,
        Type::SymbolicFloat {
            sign: IndexId(31),
            exp: IndexId(32),
            mant: IndexId(33),
        },
        Type::Rational,
        Type::Complex(TypeId(34)),
        Type::SymbolicSigned { width: IndexId(35) },
        Type::SymbolicUnsigned { width: IndexId(36) },
        Type::SymbolicBits { width: IndexId(37) },
        Type::SymbolicDecimal {
            width: IndexId(38),
            scale: IndexId(39),
        },
    ];

    let mut destination = Interner::new();
    destination.intern_raw("unrelated");
    for value in &values {
        let encoded = encode_type(value, &source).unwrap();
        let decoded = decode_type(&text_roundtrip(encoded), &mut destination).unwrap();
        assert_eq!(
            decoded,
            remapped(value, &source, &mut destination),
            "{value:?}"
        );
    }
    assert_ne!(t, destination.intern_raw("T"));
    assert_ne!(alpha, destination.intern_raw("a\nα"));
}

#[test]
fn sexp_type_record_order_and_alias_text() {
    use handroll::FxHashMap;
    use radix_types::{Type, TypeId};

    let mut source = Interner::new();
    let a = source.intern_raw("a");
    let z = source.intern_raw("z");
    let mut forward = FxHashMap::default();
    forward.insert(a, TypeId(7));
    forward.insert(z, TypeId(3));
    let mut reverse = FxHashMap::default();
    reverse.insert(z, TypeId(3));
    reverse.insert(a, TypeId(7));
    let forward_text = encode_type(&Type::Record(forward), &source)
        .unwrap()
        .to_string_compact();
    let reverse_text = encode_type(&Type::Record(reverse), &source)
        .unwrap()
        .to_string_compact();
    assert_eq!(forward_text, reverse_text);
    assert_eq!(forward_text, "(record (field \"a\" 7) (field \"z\" 3))");

    let mut destination = Interner::new();
    destination.intern_raw("unrelated");
    let decoded = decode_type(&parse(&forward_text).unwrap(), &mut destination).unwrap();
    let expected = Type::Record(
        [
            (destination.intern_raw("a"), TypeId(7)),
            (destination.intern_raw("z"), TypeId(3)),
        ]
        .into_iter()
        .collect::<FxHashMap<_, _>>(),
    );
    assert_eq!(decoded, expected);
    assert_ne!(a, destination.intern_raw("a"));

    let alias = Type::Alias(DefId(USER_DEF_ID_BASE), TypeId(5));
    let target = Type::Queue(TypeId(5));
    let alias_text = encode_type(&alias, &source).unwrap().to_string_compact();
    assert_eq!(alias_text, "(alias (def user 0) 5)");
    assert_ne!(
        alias_text,
        encode_type(&target, &source).unwrap().to_string_compact()
    );
    assert_eq!(
        decode_type(
            &text_roundtrip(encode_type(&alias, &source).unwrap()),
            &mut destination
        )
        .unwrap(),
        alias
    );
}

#[test]
fn sexp_type_rejects_tampering() {
    let mut interner = Interner::new();
    for text in [
        "word",
        "\"str\"",
        "(unknown)",
        "(array)",
        "(array 1 2)",
        "(array #nil)",
        "(array +1)",
        "(array 4294967296)",
        "(map 1)",
        "(infer)",
        "(infer +1)",
        "(infer 4294967296)",
        "(error 1)",
        "(bits 8)",
        "(bits (bits-width 8))",
        "(bits (bits-width 0))",
        "(bits (signed-bits 4))",
        "(sized-numeric bogus i8)",
        "(sized-numeric int bogus)",
        "(sized-numeric int (signed-bits 8))",
        "(sized-numeric int (signed-bits 0))",
        "(sized-numeric int (unsigned-bits 16))",
        "(sized-numeric int (float-bits #true 0 0))",
        "(sized-numeric int (float-bits #true 12 0))",
        "(sized-numeric int (decimal-bits 1 0))",
        "(sized-numeric int (decimal-bits 65 0))",
        "(ranged-int trapping i8 +1)",
        "(ranged-int bogus i8 +1 +2)",
        "(ranged-int trapping i8 +1 word)",
        "(ranged-float saturating f64 (f64-bits 0) (f64-bits 0))",
        "(ranged-float bogus f64 (f64-bits 0) (f64-bits 0) #true)",
        "(ranged-float saturating f64 (f64-bits 0) (f64-bits +1) #true)",
        "(ref mut 1)",
        "(ref own +1)",
        "(marker-hole instant +1)",
        "(marker-hole bogus 1)",
        "(sized-instant bogus)",
        "(tensor-edge-policy bogus)",
        "(primitive bogus)",
        "(param word)",
        "(param \"T\" 2)",
        "(record (field \"a\" 1) (field \"a\" 2))",
        "(record (field \"a\" word))",
        "(alias (def user 0))",
        "(alias (def mystery 0) 1)",
        "(struct (def mystery 0))",
        "(struct word)",
        "(interface (def user 0) 2)",
        "(pages 4294967296)",
        "(ranged-array 1 0 word)",
        "(ranged-array 1 0 2 3)",
        "(bounded-array 1 2 3)",
        "(promise-failable 1)",
        "(witness-ranged-int trapping i8 1 +2)",
        "(symbolic-decimal 1)",
        "(complex)",
        "(union 1 +2)",
        "(tuple #nil)",
        "(option)",
        "(applied 1 (type 4294967296))",
        "(applied 1 (unknown 2))",
        "(applied 1 (policy (param word)))",
        "(applied 1 (policy (infer +1)))",
        "(applied +1)",
        "(func (type-params) (params) 1 #nil #true)",
        "(func (type-params) (params) 1 #nil #true #true #true #true #true #true #true)",
        "(func (bogus) (params) 1 #nil #false #false #false #false #false #false)",
        "(func (type-params) (bogus) 1 #nil #false #false #false #false #false #false)",
        "(func (type-params) (params) \"1\" #nil #false #false #false #false #false #false)",
        "(func (type-params) (params) 1 +2 #false #false #false #false #false #false)",
        "(func (type-params) (params) 1 #nil #false #false #false #false #false word)",
        "(func (type-params) (params (param-type 1 owned #true)) 1 #nil #false #false #false #false #false #false)",
        "(func (type-params (generic-param \"T\" type bogus #nil #nil)) (params) 1 #nil #false #false #false #false #false #false)",
        "(func (type-params (generic-param \"T\" bogus any #nil #nil)) (params) 1 #nil #false #false #false #false #false #false)",
        "(func (type-params (generic-param \"T\" type any (size) #nil)) (params) 1 #nil #false #false #false #false #false #false)",
        "(func (type-params (generic-param \"T\" type any #nil (domain word))) (params) 1 #nil #false #false #false #false #false #false)",
    ] {
        assert!(
            matches!(
                decode_type(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_contract_nodes_reject_tampering() {
    let mut interner = Interner::new();
    for text in [
        "(type)",
        "(type 4294967296)",
        "(size +1)",
        "(policy)",
        "(policy (param word))",
        "(infer word)",
    ] {
        assert!(
            matches!(
                decode_applied_arg(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for text in [
        "(contract)",
        "(contract word)",
        "(contract (def mystery 0))",
        "(contract (def user 0) +1)",
    ] {
        assert!(
            matches!(
                decode_contract_ref(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for text in [
        "bogus",
        "\"any\"",
        "(unknown)",
        "(one-of 4294967296)",
        "(one-of +1)",
        "(implements (contract))",
    ] {
        assert!(
            matches!(
                decode_type_param_constraint(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for text in [
        "(bogus)",
        "(type 4294967296)",
        "(size)",
        "(size +1)",
        "(policy-name word)",
        "(policy word)",
    ] {
        assert!(
            matches!(
                decode_semantic_generic_param_default(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for text in ["(domains \"a\")", "(domain word)", "(domain \"a\" 1)"] {
        assert!(
            matches!(
                decode_policy_domain(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for text in [
        "(generic-param)",
        "(generic-param \"T\" type)",
        "(generic-param word type any #nil #nil)",
        "(generic-param \"T\" type any 0 #nil)",
        "(generic-param \"T\" type any #nil 0)",
    ] {
        assert!(
            matches!(
                decode_generic_param_descriptor(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for text in [
        "(param-type 1 owned #true)",
        "(param-type 1 bogus #true #false)",
        "(param-type 1 owned word #false)",
        "(param-type 4294967296 owned #true #false)",
    ] {
        assert!(
            matches!(
                decode_param_type(&parse(text).unwrap()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
    for text in [
        "(bogus (type-params) (params) 1 #nil #false #false #false #false #false #false)",
        "(func (type-params) (params) 1 #nil #false #false #false #false #false)",
    ] {
        assert!(
            matches!(
                decode_func_sig(&parse(text).unwrap(), &mut interner),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{text}"
        );
    }
}

#[test]
fn sexp_type_table_snapshot_roundtrip() {
    use radix_types::{BitsWidth, IndexExpr, Type, TypeTable};
    for populated in [false, true] {
        let mut source_interner = Interner::new();
        let mut table = TypeTable::new();
        if populated {
            table.bits(BitsWidth::B8);
            table.bits(BitsWidth::Width(1024));
            table.unspecified_shape();
            let var = table.fresh_index_infer_var();
            let index = table.intern_index(IndexExpr::Infer(var));
            table.intern(Type::SymbolicBits { width: index });
            table.intern(Type::Param(source_interner.intern_raw("parameter")));
            let projection =
                table.intern_index(IndexExpr::Param(source_interner.intern_raw("extent")));
            table.assoc_size_value_indices.insert(
                radix_types::DefId(1_000_000),
                (radix_types::DefId(1024), projection),
            );
        }
        let snapshot = table.snapshot();
        let text = encode_type_table_snapshot(&snapshot, &source_interner)
            .unwrap()
            .to_string_compact();
        let mut destination = Interner::new();
        destination.intern_raw("unrelated");
        let rebuilt = decode_type_table(&parse(&text).unwrap(), &mut destination).unwrap();
        let restored = rebuilt.snapshot();
        assert_eq!(snapshot.authored_bits(), restored.authored_bits());
        assert_eq!(
            snapshot.authored_page_width(),
            restored.authored_page_width()
        );
        assert_eq!(snapshot.unspecified_shape(), restored.unspecified_shape());
        assert_eq!(snapshot.next_index_var(), restored.next_index_var());
        assert_eq!(snapshot.type_count(), restored.type_count());
        assert_eq!(
            snapshot.assoc_size_value_indices(),
            restored.assoc_size_value_indices()
        );
        assert_eq!(
            text,
            encode_type_table_snapshot(&restored, &destination)
                .unwrap()
                .to_string_compact()
        );
        assert_eq!(populated, restored.authored_page_width());
    }
}

#[test]
fn sexp_type_table_preserves_wide_integer_provenance() {
    use radix_types::{NumericWidth, Primitive, TypeTable};
    let mut table = TypeTable::new();
    table.inferred_int(NumericWidth::SignedBits(256));
    let text = encode_type_table_snapshot(&table.snapshot(), &Interner::new())
        .unwrap()
        .to_string_compact();
    let restored = decode_type_table(&parse(&text).unwrap(), &mut Interner::new()).unwrap();
    assert_eq!(restored.first_authored_over_128_int(), None);
    let legacy = text.replace(" (authored-over-128-int #nil)", "");
    let restored = decode_type_table(&parse(&legacy).unwrap(), &mut Interner::new()).unwrap();
    assert_eq!(
        restored.first_authored_over_128_int(),
        Some(NumericWidth::SignedBits(256))
    );
    table.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
    let text = encode_type_table_snapshot(&table.snapshot(), &Interner::new())
        .unwrap()
        .to_string_compact();
    let restored = decode_type_table(&parse(&text).unwrap(), &mut Interner::new()).unwrap();
    assert_eq!(
        restored.first_authored_over_128_int(),
        Some(NumericWidth::UnsignedBits(256))
    );
}

#[test]
fn sexp_type_table_distinguishes_inferred_and_authored_i128() {
    use super::authored_wide_int_from_text;
    use radix_types::{NumericWidth, TypeTable};
    let mut table = TypeTable::new();
    let width = NumericWidth::SignedBits(128);
    table.inferred_int(width);
    for authored in [None, Some(width)] {
        let snapshot = table.snapshot().with_authored_wide_int(authored);
        let text = encode_type_table_snapshot(&snapshot, &Interner::new())
            .unwrap()
            .to_string_compact();
        let parsed = parse(&text).unwrap();
        let decoded = decode_type_table(&parsed, &mut Interner::new()).unwrap();
        assert_eq!(decoded.first_wide_int(), Some(width));
        assert_eq!(decoded.first_authored_wide_int(), authored);
        assert_eq!(decoded.snapshot(), table.snapshot());
        assert_eq!(
            authored_wide_int_from_text(&decoded, &parsed).map(|record| record.first),
            Some(authored)
        );
    }
    let absent = table
        .snapshot()
        .with_authored_wide_int(Some(NumericWidth::SignedBits(256)));
    let encoded = encode_type_table_snapshot(&absent, &Interner::new()).unwrap();
    assert!(decode_type_table(&encoded, &mut Interner::new()).is_err());
}

#[test]
fn sexp_type_table_envelope_canonical_form() {
    use radix_types::{BitsWidth, IndexExpr, Primitive, Type, TypeTable};
    // The envelope is hand written in the documented field order. The page-width
    // flag is the `#t`/`#f` short boolean of the format sketch: a handroll atom
    // distinct from the `#true`/`#false` booleans of the type codec, so the
    // envelope has exactly one wire spelling and refuses the long one.
    let mut table = TypeTable::new();
    table.bits(BitsWidth::B8);
    table.bits(BitsWidth::Width(1024));
    let var = table.fresh_index_infer_var();
    table.intern_index(IndexExpr::Infer(var));
    let text = encode_type_table_snapshot(&table.snapshot(), &Interner::new())
        .unwrap()
        .to_string_compact();
    let documented = concat!(
        "(type-table (next-index-var 1) (unspecified-shape #nil) (authored-bits 128) ",
        "(authored-page-width #t) (indices (infer 0)) (types",
        " (primitive string) (primitive int) (primitive float) (primitive bool)",
        " (primitive none) (primitive void) (primitive never) (primitive unknown)",
        " (primitive bytes) (primitive regex) (primitive match) (primitive json)",
        " (primitive value) (primitive ascii) (primitive char) (primitive instant)",
        " (primitive signed) (primitive unsigned) (primitive decimal)",
        " (bits b8) (bits (bits-width 1024))))"
    );
    assert_eq!(text, documented);
    let bare = encode_type_table_snapshot(&TypeTable::new().snapshot(), &Interner::new())
        .unwrap()
        .to_string_compact();
    assert!(bare.contains("(authored-page-width #f)"));
    let rebuilt = decode_type_table(&parse(documented).unwrap(), &mut Interner::new()).unwrap();
    // The arena carries no symbols, so source and rebuilt TypeIds compare
    // directly: every slot of the source arena survives the rebuild in place.
    assert_eq!(rebuilt.type_count(), table.type_count());
    for slot in 0..table.type_count() {
        let id = radix_types::TypeId(slot as u32);
        assert_eq!(rebuilt.get(id), table.get(id));
    }
    assert_eq!(rebuilt.types()[0], Type::Primitive(Primitive::String));
    assert_eq!(rebuilt.types()[19], Type::Bits(BitsWidth::B8));
    assert_eq!(rebuilt.types()[20], Type::Bits(BitsWidth::Width(1024)));
    let indices = rebuilt.get_index(radix_types::IndexId(0));
    assert_eq!(rebuilt.index_count(), 1);
    assert_eq!(*indices, IndexExpr::Infer(var));
    let restored = rebuilt.snapshot();
    assert_eq!(restored.authored_bits(), 128);
    assert!(restored.authored_page_width());
    assert_eq!(restored.unspecified_shape(), None);
    assert_eq!(restored.next_index_var(), 1);
    assert_eq!(
        encode_type_table_snapshot(&restored, &Interner::new())
            .unwrap()
            .to_string_compact(),
        documented
    );
    // The long `#true`/`#false` spelling parses but is not the envelope's atom:
    // the decoder refuses it, so the spelling cannot drift.
    let long_spelling = documented.replace("#t", "#true");
    assert!(parse(&long_spelling).is_ok());
    assert!(matches!(
        decode_type_table(&parse(&long_spelling).unwrap(), &mut Interner::new()),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}

#[test]
fn sexp_type_table_tamper_matrix() {
    use radix_types::{IndexExpr, TypeTable};
    let mut table = TypeTable::new();
    table.unspecified_shape();
    let var = table.fresh_index_infer_var();
    table.intern_index(IndexExpr::Infer(var));
    let interner = Interner::new();
    let original = encode_type_table_snapshot(&table.snapshot(), &interner).unwrap();
    let mut cases = Vec::new();
    // Replace top-level fields, including malformed arity and stale/overflow counters.
    for (slot, text) in [
        (0, "wrong"),
        (1, "(next-index-var)"),
        (1, "(next-index-var 0)"),
        (1, "(next-index-var 4294967296)"),
        (2, "(unspecified-shape 9999)"),
        (2, "(unspecified-shape 1)"),
        (3, "(authored-bits #false)"),
        (3, "(authored-bits #f)"),
        (4, "(authored-page-width 1)"),
        (4, "(authored-page-width #true)"),
        (4, "(authored-page-width word)"),
        (5, "(unknown)"),
        (6, "(unknown)"),
        (5, "(indices (bad))"),
        (5, "(indices (infer))"),
    ] {
        let mut bad = original.clone();
        let Sexp::List(ref mut fields) = bad else {
            unreachable!()
        };
        fields[slot] = parse(text).unwrap();
        cases.push(bad);
    }
    for text in ["(array 9999)", "(bounded-string 9999)", "(bad)", "(array)"] {
        let mut bad = original.clone();
        let Sexp::List(ref mut fields) = bad else {
            unreachable!()
        };
        let Sexp::List(ref mut types) = fields[6] else {
            unreachable!()
        };
        types.push(parse(text).unwrap());
        cases.push(bad);
    }
    let mut bad = original.clone();
    let Sexp::List(ref mut fields) = bad else {
        unreachable!()
    };
    let Sexp::List(ref mut indices) = fields[5] else {
        unreachable!()
    };
    indices.push(parse("(tuple 9999)").unwrap());
    cases.push(bad);
    let mut bad = original.clone();
    let Sexp::List(ref mut fields) = bad else {
        unreachable!()
    };
    fields.pop();
    cases.push(bad);
    for bad in cases {
        assert!(
            matches!(
                decode_type_table(&bad, &mut Interner::new()),
                Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
            ),
            "{}",
            bad.to_string_compact()
        );
    }
}

#[test]
fn sexp_hir_literals_and_spans() {
    use radix_hir::HirLiteral as L;
    use radix_lexer::Span;
    use radix_syntax::{JsonMember, JsonValue as J};
    let mut src = Interner::new();
    let s = src.intern_raw("payload");
    let span = Span { start: 3, end: 7 };
    let values = vec![
        L::Int(u64::MAX),
        L::BigInt("18446744073709551616".into()),
        L::Infinity,
        L::NaN,
        L::Float(f64::from_bits(0x8000000000000000)),
        L::FloatText {
            value: 1.25,
            text: s,
            atom: None,
        },
        L::FloatText {
            value: std::f64::consts::PI,
            text: s,
            atom: Some(radix_lexer::MathAtom::Pi),
        },
        L::String(s),
        L::Ascii(s),
        L::Bytes(s),
        L::Regex(s, None),
        L::Regex(s, Some(s)),
        L::Bool(false),
        L::Nil,
        L::JsonValue(J::Object(vec![JsonMember {
            key_span: span,
            key: s,
            value: J::Array(vec![
                J::String(s),
                J::Int(i64::MIN),
                J::Float(2.5),
                J::Bool(true),
                J::Null,
                J::Object(vec![]),
                J::Array(vec![]),
            ]),
        }])),
    ];
    let mut dst = Interner::new();
    dst.intern_raw("unrelated");
    for value in values {
        let encoded = encode_hir_literal(&value, &src);
        let decoded = decode_hir_literal(&text_roundtrip(encoded.clone()), &mut dst).unwrap();
        assert_eq!(encode_hir_literal(&decoded, &dst), encoded);
    }
    assert_ne!(s, dst.intern_raw("payload"));
    let float = decode_hir_literal(
        &parse("(float (f64-bits 9223372036854775808))").unwrap(),
        &mut dst,
    )
    .unwrap();
    assert!(matches!(float, L::Float(n) if n.to_bits() == 0x8000000000000000));
    let json = decode_hir_literal(
        &parse("(json (object (member (span 3 7) \"payload\" (int -9))))").unwrap(),
        &mut dst,
    )
    .unwrap();
    assert!(
        matches!(json, L::JsonValue(J::Object(m)) if m.len() == 1 && m[0].key_span == span && dst.resolve(m[0].key) == "payload" && matches!(m[0].value, J::Int(-9)))
    );
    assert_eq!(
        encode_hir_literal(&L::Regex(s, None), &src).to_string_compact(),
        "(regex \"payload\" #nil)"
    );
    assert_eq!(
        decode_span(&text_roundtrip(encode_span(span))).unwrap(),
        span
    );
    for text in [
        "(span 2 1)",
        "(span 0 4294967296)",
        "(span 1)",
        "(other 1 2)",
    ] {
        assert!(decode_span(&parse(text).unwrap()).is_err(), "{text}");
    }
    for text in [
        "(unknown)",
        "(int)",
        "(int +1)",
        "(nil 1)",
        "(regex \"x\" word)",
        "(json (object (member (span 2 1) \"x\" (null))))",
        "(json (int +9223372036854775808))",
        "(json (array (unknown)))",
        "(json (bool #t))",
        "(float (f64-bits +1))",
    ] {
        assert!(
            decode_hir_literal(&parse(text).unwrap(), &mut dst).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_hir_patterns() {
    use radix_hir::{HirLiteral as L, HirPattern as P, HirPatternFamily as F};
    use radix_types::{TypeId, TypeTable};
    let mut source = Interner::new();
    let name = source.intern_raw("binding");
    let def = DefId(USER_DEF_ID_BASE);
    let types = TypeTable::new();
    let patterns = vec![
        P::Wildcard,
        P::Binding(def, name),
        P::Alias(def, name, Box::new(P::Wildcard)),
        P::Variant(def, vec![P::Wildcard]),
        P::Variant(def, vec![]),
        P::TypeTest {
            ty: TypeId(0),
            candidate: Some(def),
            binding: Some((def, name)),
        },
        P::TypeTest {
            ty: TypeId(1),
            candidate: None,
            binding: None,
        },
        P::Family {
            family: F::Record,
            binding: None,
            resolved: None,
        },
        P::Family {
            family: F::Tensor,
            binding: Some((def, name)),
            resolved: Some(TypeId(0)),
        },
        P::Or(vec![
            P::Literal(L::String(name)),
            P::NegatedLiteral(L::Int(5)),
        ]),
        P::Or(vec![]),
    ];
    let mut dest = Interner::new();
    dest.intern_raw("unrelated");
    for pattern in patterns {
        let wire = encode_hir_pattern(&pattern, &source).unwrap();
        let decoded = decode_hir_pattern(&text_roundtrip(wire.clone()), &mut dest, &types).unwrap();
        assert_eq!(encode_hir_pattern(&decoded, &dest).unwrap(), wire);
    }
    assert_ne!(name, dest.intern_raw("binding"));
    let decoded = decode_hir_pattern(
        &parse("(type-test 1 (def user 0) (binding (def user 0) \"binding\"))").unwrap(),
        &mut dest,
        &types,
    )
    .unwrap();
    assert!(
        matches!(decoded, P::TypeTest { ty: TypeId(1), candidate: Some(d), binding: Some((b, n)) } if d == def && b == def && dest.resolve(n) == "binding")
    );
    assert_eq!(
        encode_hir_pattern(&P::Wildcard, &source)
            .unwrap()
            .to_string_compact(),
        "(wildcard)"
    );
    for text in [
        "(wildcard 1)",
        "(binding (def user 0))",
        "(variant)",
        "(alias (def user 0) \"x\" (bad))",
        "(type-test 9999 #nil #nil)",
        "(family tensor #nil 9999)",
        "(family other #nil #nil)",
        "(or (literal (int)))",
        "(negated-literal)",
    ] {
        assert!(
            decode_hir_pattern(&parse(text).unwrap(), &mut dest, &types).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_hir_type_param_roundtrip_and_tamper() {
    use radix_hir::{HirTypeParam, HirTypeParamConstraint as C, HirTypeParamDomain as D};
    use radix_syntax::GenericParamKind;
    let mut source = Interner::new();
    let name = source.intern_raw("P");
    let en = source.intern_raw("Policies");
    let member = source.intern_raw("fast");
    let types = radix_types::TypeTable::new();
    let mut dest = Interner::new();
    dest.intern_raw("other");
    for domain in [
        None,
        Some(D::Members(vec![])),
        Some(D::Named {
            enum_name: en,
            members: vec![member],
        }),
    ] {
        let value = HirTypeParam {
            def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE),
            kind: GenericParamKind::Policy,
            name,
            span: radix_lexer::Span { start: 1, end: 5 },
            constraint: C::Any,
            default: None,
            domain,
        };
        let wire = encode_hir_type_param(&value, &source).unwrap();
        let decoded =
            decode_hir_type_param(&text_roundtrip(wire.clone()), &mut dest, &types).unwrap();
        assert_eq!(encode_hir_type_param(&decoded, &dest).unwrap(), wire);
    }
    let constraints = [
        C::Any,
        C::OneOf(vec![radix_types::TypeId(0)]),
        C::Implements(vec![radix_types::ContractRef {
            contract: radix_types::DefId(radix_types::USER_DEF_ID_BASE),
            args: vec![radix_types::TypeId(0)],
        }]),
        C::Float,
        C::Signed,
        C::Unsigned,
        C::Bits,
        C::Word,
        C::Page,
        C::Decimal,
    ];
    for constraint in constraints {
        let value = HirTypeParam {
            def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE),
            kind: GenericParamKind::Type,
            name,
            span: radix_lexer::Span { start: 1, end: 5 },
            constraint,
            default: Some(radix_types::SemanticGenericParamDefault::Type(
                radix_types::TypeId(0),
            )),
            domain: None,
        };
        let wire = encode_hir_type_param(&value, &source).unwrap();
        let decoded =
            decode_hir_type_param(&text_roundtrip(wire.clone()), &mut dest, &types).unwrap();
        assert_eq!(encode_hir_type_param(&decoded, &dest).unwrap(), wire);
    }
    let value = HirTypeParam {
        def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE),
        kind: GenericParamKind::Size,
        name,
        span: radix_lexer::Span { start: 0, end: 1 },
        constraint: C::OneOf(vec![radix_types::TypeId(u32::MAX)]),
        default: None,
        domain: None,
    };
    let wire = encode_hir_type_param(&value, &source).unwrap();
    assert!(decode_hir_type_param(&wire, &mut dest, &types).is_err());
    let value = HirTypeParam {
        constraint: C::Any,
        default: Some(radix_types::SemanticGenericParamDefault::Type(
            radix_types::TypeId(u32::MAX),
        )),
        ..value
    };
    assert!(
        decode_hir_type_param(
            &encode_hir_type_param(&value, &source).unwrap(),
            &mut dest,
            &types
        )
        .is_err()
    );
    let value = HirTypeParam {
        constraint: C::Any,
        default: None,
        domain: Some(D::Members(vec![member])),
        ..value
    };
    let mut wire = encode_hir_type_param(&value, &source).unwrap();
    if let handroll::sexp::Sexp::List(ref mut nodes) = wire {
        nodes[4] = handroll::sexp::Sexp::Nil;
    }
    assert!(decode_hir_type_param(&wire, &mut dest, &types).is_err());
    for text in ["(type-param)", "(bad 1 2 3 4)"] {
        assert!(decode_hir_type_param(&parse(text).unwrap(), &mut dest, &types).is_err());
    }
}

#[test]
fn sexp_hir_type_param_sort_compatibility() {
    use radix_hir::{HirTypeParam, HirTypeParamConstraint, HirTypeParamDomain};
    use radix_syntax::GenericParamKind as K;
    use radix_types::{GenericPolicyArg, SemanticGenericParamDefault as D, TypeId, TypeTable};

    let mut src = Interner::new();
    let name = src.intern_raw("P");
    let member = src.intern_raw("fast");
    let types = TypeTable::new();
    let mut dst = Interner::new();
    let defaults = [
        D::Type(TypeId(0)),
        D::Size(7),
        D::PolicyName(member),
        D::Policy(GenericPolicyArg::Policy(member)),
        D::Policy(GenericPolicyArg::Param(name)),
    ];
    for kind in [K::Type, K::Size, K::Policy] {
        for (index, default) in defaults.iter().enumerate() {
            let param = HirTypeParam {
                def_id: DefId(USER_DEF_ID_BASE),
                kind,
                name,
                span: radix_lexer::Span { start: 0, end: 1 },
                constraint: HirTypeParamConstraint::Any,
                default: Some(default.clone()),
                domain: None,
            };
            let wire = text_roundtrip(encode_hir_type_param(&param, &src).unwrap());
            let result = decode_hir_type_param(&wire, &mut dst, &types);
            let valid = matches!(
                (kind, index),
                (K::Type, 0) | (K::Size, 1) | (K::Policy, 2..=4)
            );
            if valid {
                assert_eq!(encode_hir_type_param(&result.unwrap(), &dst).unwrap(), wire);
            } else {
                assert!(result.is_err(), "accepted {kind:?} default {default:?}");
            }
        }
        for domain in [
            HirTypeParamDomain::Members(vec![member]),
            HirTypeParamDomain::Named {
                enum_name: name,
                members: vec![member],
            },
        ] {
            let param = HirTypeParam {
                def_id: DefId(USER_DEF_ID_BASE),
                kind,
                name,
                span: radix_lexer::Span { start: 0, end: 1 },
                constraint: HirTypeParamConstraint::Any,
                default: None,
                domain: Some(domain),
            };
            // Encoding projects the same members into both domain payloads.
            let wire = text_roundtrip(encode_hir_type_param(&param, &src).unwrap());
            let result = decode_hir_type_param(&wire, &mut dst, &types);
            if matches!(kind, K::Policy) {
                assert_eq!(encode_hir_type_param(&result.unwrap(), &dst).unwrap(), wire);
            } else {
                assert!(result.is_err(), "accepted domain on {kind:?}");
            }
        }
    }
}

#[test]
fn sexp_hir_import_roundtrip_and_tamper() {
    use radix_hir::{HirImport, HirImportItem};
    use radix_syntax::Visibility;
    let mut src = Interner::new();
    let path = src.intern_raw("pkg/module");
    let name = src.intern_raw("exported");
    let alias = src.intern_raw("local");
    let target = src.intern_raw("python");
    let mut dst = Interner::new();
    dst.intern_raw("unrelated");
    for (visibility, selective, target, alias) in [
        (Visibility::Private, false, None, None),
        (Visibility::Public, true, Some(target), Some(alias)),
    ] {
        let value = HirImport {
            path,
            visibility,
            selective,
            target,
            items: vec![HirImportItem {
                def_id: DefId(USER_DEF_ID_BASE),
                name,
                alias,
            }],
        };
        let wire = encode_hir_import(&value, &src).unwrap();
        let decoded = decode_hir_import(&text_roundtrip(wire.clone()), &mut dst).unwrap();
        assert_eq!(encode_hir_import(&decoded, &dst).unwrap(), wire);
        assert_eq!(decoded.items[0].def_id, value.items[0].def_id);
        assert_eq!(dst.resolve(decoded.items[0].name), "exported");
    }
    for text in [
        "(import \"x\" (private) (items) #f)",
        "(import \"x\" (unknown) (items) #f #nil)",
        "(import \"x\" (public extra) (items) #f #nil)",
        "(import \"x\" (public) (items (import-item)) #f #nil)",
        "(import \"x\" (public) (other) #f #nil)",
        "(import \"x\" (public) (items) 1 #nil)",
    ] {
        assert!(
            decode_hir_import(&parse(text).unwrap(), &mut dst).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_hir_schema_roundtrip_and_tamper() {
    use radix_hir::{HirSchema, HirSchemaColumn};
    use radix_types::{TypeId, TypeTable};
    let mut src = Interner::new();
    let schema = HirSchema {
        name: src.intern_raw("record"),
        columns: vec![
            HirSchemaColumn {
                name: src.intern_raw("a"),
                source: src.intern_raw("original"),
                ty: TypeId(0),
                nullable: true,
                order: 7,
            },
            HirSchemaColumn {
                name: src.intern_raw("b"),
                source: src.intern_raw("b"),
                ty: TypeId(0),
                nullable: false,
                order: 0,
            },
        ],
    };
    let types = TypeTable::new();
    let mut dst = Interner::new();
    dst.intern_raw("unrelated");
    let wire = encode_hir_schema(&schema, &src);
    let decoded = decode_hir_schema(&text_roundtrip(wire.clone()), &mut dst, &types).unwrap();
    assert_eq!(encode_hir_schema(&decoded, &dst), wire);
    assert_eq!(dst.resolve(decoded.columns[0].source), "original");
    for text in [
        "(schema \"r\")",
        "(schema \"r\" (other))",
        "(schema \"r\" (columns (column \"a\" \"b\" 999999 #t 0)))",
        "(schema \"r\" (columns (column \"a\" \"b\" 0 1 0)))",
        "(schema \"r\" (columns (column \"a\" \"b\" 0 #f 4294967296)))",
        "(schema \"r\" (columns (wrong \"a\" \"b\" 0 #f 0)))",
    ] {
        assert!(
            decode_hir_schema(&parse(text).unwrap(), &mut dst, &types).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_hir_type_alias_roundtrip_and_tamper() {
    use radix_hir::{HirTypeAlias, HirTypeParam, HirTypeParamConstraint};
    use radix_syntax::GenericParamKind;
    use radix_types::{TypeId, TypeTable};
    let mut src = Interner::new();
    let alias = HirTypeAlias {
        name: src.intern_raw("alias"),
        ty: TypeId(0),
        type_params: vec![HirTypeParam {
            def_id: DefId(USER_DEF_ID_BASE),
            kind: GenericParamKind::Type,
            name: src.intern_raw("T"),
            span: radix_lexer::Span { start: 2, end: 3 },
            constraint: HirTypeParamConstraint::Any,
            default: None,
            domain: None,
        }],
    };
    let types = TypeTable::new();
    let mut dst = Interner::new();
    dst.intern_raw("unrelated");
    let wire = encode_hir_type_alias(&alias, &src).unwrap();
    let decoded = decode_hir_type_alias(&text_roundtrip(wire.clone()), &mut dst, &types).unwrap();
    assert_eq!(encode_hir_type_alias(&decoded, &dst).unwrap(), wire);
    assert_eq!(dst.resolve(decoded.type_params[0].name), "T");
    let mut tampered = alias.clone();
    tampered.type_params[0].default = Some(radix_types::SemanticGenericParamDefault::Size(1));
    let wire = text_roundtrip(encode_hir_type_alias(&tampered, &src).unwrap());
    assert!(decode_hir_type_alias(&wire, &mut dst, &types).is_err());
    for text in [
        "(type-alias \"a\" (type-params))",
        "(type-alias \"a\" (wrong) 0)",
        "(type-alias \"a\" (type-params (type-param)) 0)",
        "(type-alias \"a\" (type-params) 999999)",
        "(wrong \"a\" (type-params) 0)",
    ] {
        assert!(
            decode_hir_type_alias(&parse(text).unwrap(), &mut dst, &types).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_hir_annotation_roundtrip_and_tamper() {
    use radix_hir::{
        HirAnnotation, HirAnnotationField, HirAnnotationValue as V, HirExpression,
        HirExpressionKind, HirId,
    };
    use radix_lexer::{Span, Token, TokenKind};
    use radix_types::{TypeId, TypeTable};
    let mut src = Interner::new();
    let family = src.intern_raw("family");
    let name = src.intern_raw("field");
    let text = src.intern_raw("payload");
    let span = Span { start: 4, end: 9 };
    let expr = HirExpression {
        id: HirId(73),
        kind: HirExpressionKind::Empty,
        ty: None,
        span,
    };
    let values = vec![
        V::Expr(Box::new(expr.clone())),
        V::Type(TypeId(0)),
        V::Symbol(text),
        V::String(text),
        V::Bool(true),
        V::Int(i64::MIN),
        V::Float(f64::from_bits(1 << 63)),
        V::Nil,
    ];
    let annotation = HirAnnotation {
        family,
        fields: values
            .into_iter()
            .map(|value| HirAnnotationField { name, value, span })
            .collect(),
        raw_args: vec![Token::new(TokenKind::Eof, span)],
        has_unpromoted_args: true,
        brace_authored: false,
        contract_id: Some(DefId(USER_DEF_ID_BASE)),
        span,
    };
    let encode_expr = |e: &HirExpression| {
        assert_eq!(e, &expr);
        Ok(node("test-expr", []))
    };
    let decode_expr = |wire: &Sexp, _: &mut Interner| {
        children(wire, "test-expr", 0)?;
        Ok(expr.clone())
    };
    let wire = encode_hir_annotation(&annotation, &src, &encode_expr).unwrap();
    let mut dst = Interner::new();
    dst.intern_raw("unrelated");
    let types = TypeTable::new();
    let decoded = decode_hir_annotation(
        &text_roundtrip(wire.clone()),
        &mut dst,
        &types,
        &decode_expr,
    )
    .unwrap();
    assert!(decoded.raw_args.is_empty());
    assert!(decoded.has_unpromoted_args);
    assert!(!decoded.brace_authored);
    assert_eq!(dst.resolve(decoded.family), "family");
    assert_eq!(
        encode_hir_annotation(&decoded, &dst, &encode_expr).unwrap(),
        wire
    );
    for text in [
        "(annotation)",
        "(wrong \"f\" (fields) #f #t nil (span 0 0))",
        "(annotation \"f\" (fields (field \"n\" (type 999999) (span 0 0))) #f #t nil (span 0 0))",
        "(annotation \"f\" (fields (field \"n\" (nil 1) (span 0 0))) #f #t nil (span 0 0))",
        "(annotation \"f\" (fields (field \"n\" (int 9223372036854775808) (span 0 0))) #f #t nil (span 0 0))",
        "(annotation \"f\" (fields (field \"n\" (expr (wrong)) (span 0 0))) #f #t nil (span 0 0))",
        "(annotation \"f\" (fields) 0 #t nil (span 0 0))",
    ] {
        assert!(
            decode_hir_annotation(&parse(text).unwrap(), &mut dst, &types, &decode_expr).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_hir_enum_roundtrip_and_tamper() {
    use radix_hir::{HirEnum, HirVariant, HirVariantField};
    use radix_lexer::Span;
    use radix_types::{TypeId, TypeTable};
    let mut src = Interner::new();
    let name = src.intern_raw("Choice");
    let common = src.intern_raw("common");
    let variant = src.intern_raw("Some");
    let field = src.intern_raw("value");
    let span = Span { start: 3, end: 10 };
    let value = HirEnum {
        name,
        type_params: vec![],
        commune_fields: vec![HirVariantField {
            name: common,
            ty: TypeId(0),
            span,
        }],
        variants: vec![
            HirVariant {
                def_id: DefId(USER_DEF_ID_BASE),
                name: variant,
                fields: vec![HirVariantField {
                    name: field,
                    ty: TypeId(0),
                    span,
                }],
                span,
            },
            HirVariant {
                def_id: DefId(USER_DEF_ID_BASE + 1),
                name: common,
                fields: vec![],
                span,
            },
        ],
    };
    let wire = encode_hir_enum(&value, &src).unwrap();
    let mut dst = Interner::new();
    dst.intern_raw("unrelated");
    let types = TypeTable::new();
    let decoded = decode_hir_enum(&text_roundtrip(wire.clone()), &mut dst, &types).unwrap();
    assert_eq!(encode_hir_enum(&decoded, &dst).unwrap(), wire);
    assert_eq!(decoded.variants[0].def_id, value.variants[0].def_id);
    assert_eq!(dst.resolve(decoded.commune_fields[0].name), "common");
    let mut tampered = value.clone();
    tampered.type_params.push(radix_hir::HirTypeParam {
        def_id: DefId(USER_DEF_ID_BASE),
        kind: radix_syntax::GenericParamKind::Size,
        name,
        span,
        constraint: radix_hir::HirTypeParamConstraint::Any,
        default: None,
        domain: Some(radix_hir::HirTypeParamDomain::Members(vec![common])),
    });
    let wire = text_roundtrip(encode_hir_enum(&tampered, &src).unwrap());
    assert!(decode_hir_enum(&wire, &mut dst, &types).is_err());
    for text in [
        "(enum)",
        "(wrong \"E\" (type-params) (common-fields) (variants))",
        "(enum \"E\" (type-params) (fields) (variants))",
        "(enum \"E\" (type-params) (common-fields (variant-field \"f\" 999999 (span 0 0))) (variants))",
        "(enum \"E\" (type-params) (common-fields) (variants (variant (def user 0) \"V\" (fields (variant-field \"f\" 999999 (span 0 0))) (span 0 0))))",
        "(enum \"E\" (type-params) (common-fields) (variants (variant (def user 0) \"V\" (fields) (span 9 1))))",
        "(enum \"E\" (type-params) (common-fields) (variants (variant (def user 0) \"V\" (fields))))",
    ] {
        assert!(
            decode_hir_enum(&parse(text).unwrap(), &mut dst, &types).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_hir_conversion_route_roundtrip_and_tamper() {
    use radix_hir::{
        HirConversionRoute as R, HirEnumConversionMember as M, HirEnumConversionRow as Row,
    };
    let mut src = Interner::new();
    let name = src.intern_raw("member");
    let members = vec![
        M {
            variant: DefId(USER_DEF_ID_BASE),
            name,
            value: Some(i64::MIN),
        },
        M {
            variant: DefId(USER_DEF_ID_BASE + 1),
            name,
            value: None,
        },
    ];
    let mut routes = vec![
        R::Function {
            def_id: DefId(USER_DEF_ID_BASE),
            failable: true,
        },
        R::Function {
            def_id: DefId(USER_DEF_ID_BASE + 1),
            failable: false,
        },
    ];
    for row in [Row::ToInt, Row::FromInt, Row::ToString] {
        routes.push(R::Enum {
            row,
            members: members.clone(),
        });
    }
    let mut dst = Interner::new();
    dst.intern_raw("unrelated");
    for route in routes {
        let wire = encode_hir_conversion_route(&route, &src).unwrap();
        let decoded = decode_hir_conversion_route(&text_roundtrip(wire.clone()), &mut dst).unwrap();
        assert_eq!(encode_hir_conversion_route(&decoded, &dst).unwrap(), wire);
    }
    for text in [
        "(function-route)",
        "(function-route (def user 0) 1)",
        "(enum-route (bad) (members))",
        "(enum-route (to-int 1) (members))",
        "(enum-route (to-int) (wrong))",
        "(enum-route (to-int) (members (conversion-member (def user 0) \"x\" (none 1))))",
        "(enum-route (to-int) (members (conversion-member (def user 0) \"x\" (some 9223372036854775808))))",
    ] {
        assert!(
            decode_hir_conversion_route(&parse(text).unwrap(), &mut dst).is_err(),
            "{text}"
        );
    }
}

#[test]
fn sexp_heap_carries_direction_and_optional_capacity() {
    use radix_types::{HeapDirection, IndexId, Type, TypeId};

    let mut interner = Interner::new();
    for capacity in [None, Some(IndexId(0))] {
        for direction in [HeapDirection::Ascending, HeapDirection::Descending] {
            let heap = Type::Heap {
                element: TypeId(3),
                capacity,
                direction,
            };
            let encoded = text_roundtrip(encode_type(&heap, &interner).unwrap());
            assert_eq!(decode_type(&encoded, &mut interner).unwrap(), heap);
        }
    }
    assert!(decode_type(&parse("(heap 3 #nil ∑)").unwrap(), &mut interner).is_err());
}
