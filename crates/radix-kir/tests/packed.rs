//! Packed buffers: the named reads of quantized data, the integer dot, the
//! half-float widening and the integer fragment entries.

use crate::common::*;
use radix_kir::build::expr::{convert, float_from_bits, float_to_bits, int_dot, packed_load};
use radix_kir::capability::{self, Feature};
use radix_kir::fragment::{FragShape, FragmentSpec};
use radix_kir::ir::FloatBits;
use radix_kir::param::{Access, AlignFact};
use radix_kir::types::{AccessWidth, ElemType, Packed};
use radix_kir::validate::{ValidationError, validate};
use radix_kir::{Expr, KernelTier, Param, Program, ScalarType, Stmt, Target};

fn q8_params() -> Vec<Param> {
    vec![
        Param::Buffer {
            name: "w".into(),
            elem: ElemType::Packed(Packed { bits: 8, block: 32 }),
            access: Access::Read,
            align: AlignFact::Element,
        },
        Param::buffer("out", ScalarType::F32, Access::Write),
    ]
}

fn word(offset: u32, width: AccessWidth) -> Expr {
    packed_load(buf("w", lit(offset)), width)
}

/// A scale from two bytes, a dot of two words, stored.
fn q8_body() -> Vec<Stmt> {
    vec![
        Stmt::Let {
            var: v(0),
            value: float_from_bits(word(0, AccessWidth::W2), FloatBits::Half),
        },
        Stmt::Let {
            var: v(1),
            value: int_dot(
                word(2, AccessWidth::W4),
                word(6, AccessWidth::W4),
                Expr::Const(radix_kir::ir::Constant::Int {
                    ty: ScalarType::I32,
                    value: 0,
                }),
                true,
                false,
            ),
        },
        store_f32(
            "out",
            lit(0),
            radix_kir::build::expr::mul(var(0), convert(var(1), ScalarType::F32)),
        ),
    ]
}

#[test]
fn packed_alignment_facts_round_trip_through_serde() {
    let fact = AlignFact::Bytes(2);
    let encoded = serde_json::to_string(&fact).expect("serializes");
    let decoded: AlignFact = serde_json::from_str(&encoded).expect("deserializes");
    assert_eq!(decoded, fact);
}

#[test]
fn packed_load_alignment_survives_dump_validation_and_legalization() {
    use radix_kir::build::expr::packed_load_aligned;
    use radix_kir::dump::dump;
    use radix_kir::legalize::legalize;

    let target = Target::metal();
    for (width, align, printed) in [
        (AccessWidth::W2, AlignFact::Bytes(2), "bytes=2, align=2"),
        (AccessWidth::W4, AlignFact::Bytes(1), "bytes=4, align=1"),
        (
            AccessWidth::W4,
            AlignFact::Element,
            "bytes=4, align=element",
        ),
    ] {
        let expr = packed_load_aligned(buf("w", lit(0)), width, align);
        let prog = program(
            &target,
            q8_params(),
            vec![Stmt::Let {
                var: v(0),
                value: expr,
            }],
        );
        validate(&prog, &target).unwrap();
        assert!(dump(&prog).contains(printed));
        let legal = legalize(&prog, &target).unwrap();
        assert!(dump(legal.program()).contains(printed));
    }
}

#[test]
fn a_packed_buffer_is_read_by_packed_loads_and_validates_on_the_gpus() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let program = program(&target, q8_params(), q8_body());
        validate(&program, &target).unwrap_or_else(|e| panic!("{}: {e:#?}", target.id));
    }
}

#[test]
fn the_needs_of_a_quantized_body_are_named() {
    let program = program(&Target::metal(), q8_params(), q8_body());
    let needs: Vec<Feature> = capability::required(&program)
        .iter()
        .map(|r| r.feature)
        .collect();
    assert!(needs.contains(&Feature::Packed));
    assert!(needs.contains(&Feature::IntDot));
    assert!(needs.contains(&Feature::FloatFromBits));
    // The CPU device supports packed loads, integer dot and half-float widening;
    // WGSL lacks the integer dot and widening, so the report names them.
    assert!(capability::report(&program, &Target::cranelift()).is_supported());
    let report = capability::report(&program, &Target::wgsl());
    let missing: Vec<Feature> = report.missing.iter().map(|r| r.feature).collect();
    assert!(missing.contains(&Feature::IntDot), "wgsl");
    assert!(missing.contains(&Feature::FloatFromBits), "wgsl");
}

fn type_errors(p: &Program) -> Vec<String> {
    validate(p, &Target::metal())
        .expect_err("must refuse")
        .into_iter()
        .filter_map(|e| match e {
            ValidationError::TypeChecking { reason, .. } => Some(reason),
            _ => None,
        })
        .collect()
}

#[test]
fn packed_reads_are_typed() {
    let on = |body: Vec<Stmt>, params: Vec<Param>| program(&Target::metal(), params, body);
    // A packed load of a buffer that is not packed.
    let plain = vec![Param::buffer("w", ScalarType::U8, Access::Read)];
    let errors = type_errors(&on(
        vec![Stmt::Let {
            var: v(0),
            value: word(0, AccessWidth::W1),
        }],
        plain,
    ));
    assert!(
        errors.iter().any(|e| e.contains("not a packed buffer")),
        "{errors:?}"
    );
    // A plain load of a packed buffer.
    let errors = type_errors(&on(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("w", lit(0)),
        }],
        q8_params(),
    ));
    assert!(
        errors.iter().any(|e| e.contains("packed load")),
        "{errors:?}"
    );
    // The dot takes words and an i32 accumulator.
    let errors = type_errors(&on(
        vec![Stmt::Let {
            var: v(0),
            value: int_dot(lit(1), lit(2), lit(3), false, false),
        }],
        q8_params(),
    ));
    assert!(
        errors.iter().any(|e| e.contains("accumulator")),
        "{errors:?}"
    );
    // The widening takes a word.
    let errors = type_errors(&on(
        vec![Stmt::Let {
            var: v(0),
            value: float_from_bits(Expr::f32(1.0), FloatBits::Brain),
        }],
        q8_params(),
    ));
    assert!(errors.iter().any(|e| e.contains("u32 word")), "{errors:?}");
}

#[test]
fn the_fragment_table_admits_integer_and_sub_byte_entries() {
    let spec = |elem, m, n, k| FragmentSpec {
        elem,
        shape: FragShape { m, n, k },
    };
    let nvptx = Target::nvptx_sm80();
    // s8 and u8 serve at the default tier, with an i32 accumulator.
    for elem in [ScalarType::I8, ScalarType::U8] {
        let entry = nvptx
            .fragment(elem, KernelTier::Default)
            .expect("8-bit entry");
        assert_eq!((entry.bits, entry.acc), (8, ScalarType::I32));
        assert!(entry.serves(spec(elem, 16, 8, 32), KernelTier::Default));
        // A sub-byte entry is its own request, never the 8-bit one.
        assert!(!entry.serves(spec(elem, 16, 8, 64), KernelTier::Default));
        let packed = nvptx
            .fragment_bits(elem, 4, KernelTier::Default)
            .expect("4-bit entry");
        assert_eq!((packed.bits, packed.acc), (4, ScalarType::I32));
        assert!(packed.serves_bits(spec(elem, 16, 8, 64), 4, KernelTier::Default));
        assert!(!packed.serves(spec(elem, 16, 8, 64), KernelTier::Default));
    }
    // gfx942 has the 8-bit MFMA and no 4-bit one; Metal and the CPU have none.
    let amd = Target::amdgcn_gfx942();
    assert_eq!(
        amd.fragment(ScalarType::I8, KernelTier::Default)
            .map(|e| e.shape),
        Some(FragShape {
            m: 16,
            n: 16,
            k: 32
        })
    );
    assert!(
        amd.fragment_bits(ScalarType::I8, 4, KernelTier::Default)
            .is_none()
    );
    for target in [Target::metal(), Target::cranelift(), Target::wgsl()] {
        assert!(
            target
                .fragment(ScalarType::I8, KernelTier::Default)
                .is_none()
        );
        assert!(
            target
                .fragment_bits(ScalarType::I8, 4, KernelTier::Default)
                .is_none()
        );
    }
    // The float entries are unchanged: f32 is still keyed by its own width.
    assert!(
        Target::metal()
            .fragment(ScalarType::F32, KernelTier::Default)
            .is_some()
    );
    assert!(
        nvptx
            .fragment(ScalarType::F32, KernelTier::Default)
            .is_none()
    );
}

#[test]
fn float_to_bits_validates_on_gpu_and_clif_and_requires_f32_operand() {
    let params = vec![
        Param::buffer("x", ScalarType::F32, Access::Read),
        Param::buffer("out", ScalarType::U32, Access::Write),
    ];
    let body = vec![
        Stmt::Let {
            var: v(0),
            value: load_f32("x", lit(0)),
        },
        store_f32("out", lit(0), float_to_bits(var(0), FloatBits::Half)),
        store_f32("out", lit(1), float_to_bits(var(0), FloatBits::Brain)),
    ];

    for target in [
        Target::cranelift(),
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let prog = program(&target, params.clone(), body.clone());
        validate(&prog, &target).unwrap_or_else(|e| panic!("{}: {e:#?}", target.id));
        assert!(capability::report(&prog, &target).is_supported());
    }

    let wgsl = Target::wgsl();
    let prog = program(&wgsl, params, body);
    let missing: Vec<Feature> = capability::report(&prog, &wgsl)
        .missing
        .iter()
        .map(|r| r.feature)
        .collect();
    assert!(missing.contains(&Feature::FloatToBits), "{missing:?}");

    let bad = program(
        &Target::metal(),
        vec![Param::buffer("out", ScalarType::U32, Access::Write)],
        vec![Stmt::Let {
            var: v(0),
            value: float_to_bits(lit(1), FloatBits::Half),
        }],
    );
    let errors = type_errors(&bad);
    assert!(errors.iter().any(|e| e.contains("an f32")), "{errors:?}");
}
