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
