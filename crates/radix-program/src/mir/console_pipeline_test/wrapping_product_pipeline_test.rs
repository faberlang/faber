#![cfg(feature = "private-tests")]
//! Source-to-CLIF coverage for inferred wide products at wrapping stores.
use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;
use radix_mir::{MirBinOp, MirStatementKind, MirValueKind};
use radix_types::{NumericWidth, Primitive, Type};

fn body(case: &str) -> &str {
    case.split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text")
        .next()
        .unwrap()
}

#[test]
fn wrapping_u64_product_pipeline_keeps_the_checked_path() {
    let cases = [
        include_str!(
            "../../../../../corpus/reference/operator-group/modulus-u64/wrapping-xor-then-multiply.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/operator-group/modulus-u64/wrapping-xor-then-multiply-wraps.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/operator-group/modulus-u64/wrapping-loop-product-overflow.fab"
        ),
        include_str!(
            "../../../../../corpus/reference/operator-group/modulus-u64/wrapping-xor-product-boundary.fab"
        ),
    ];
    for case in cases {
        with_lowered_case_mode_and_interner(
            body(case),
            "en",
            false,
            true,
            |validated, interner| {
                let types = &validated.validation().types;
                let products = validated
                    .program()
                    .functions
                    .iter()
                    .flat_map(|function| {
                        let regions = radix_mir::wrapping_store_regions(function, types);
                        function.blocks.iter().flat_map(move |block| {
                            let regions = regions.clone();
                            block.statements.iter().filter(move |statement| {
                                if let MirStatementKind::Assign { place, value } = &statement.kind
                                    && let radix_mir::MirPlaceBase::Temp(temp) = place.base
                                    && matches!(
                                        value.kind,
                                        MirValueKind::Binary {
                                            op: MirBinOp::Mul,
                                            ..
                                        }
                                    )
                                    && matches!(
                                        types.get(value.ty.semantic_id()),
                                        Type::SizedNumeric(
                                            Primitive::Int,
                                            NumericWidth::UnsignedBits(128)
                                        )
                                    )
                                {
                                    return radix_mir::wrapping_reduce_width(&regions, temp)
                                        == Some(NumericWidth::U64);
                                }
                                false
                            })
                        })
                    })
                    .count();
                assert!(
                    products > 0,
                    "source must contain a wrapping-store u128 product"
                );
                let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object");
                let symbol = radix_mir_clif::abi::WIDE_MUL.name.as_bytes();
                assert!(
                    object
                        .bytes
                        .windows(symbol.len())
                        .any(|window| window == symbol),
                    "checked multiplication must be emitted"
                );
            },
        );
    }
}

#[test]
fn ordinary_u64_product_keeps_wide_arithmetic() {
    let case = include_str!(
        "../../../../../corpus/reference/operator-group/modulus-u64/wrapping-product-wide-neighbor.fab"
    );
    with_lowered_case_mode_and_interner(body(case), "en", false, true, |validated, interner| {
        let types = &validated.validation().types;
        let mut claimed_wide = false;
        let mut ordinary = false;
        for function in &validated.program().functions {
            let regions = radix_mir::wrapping_store_regions(function, types);
            for statement in function.blocks.iter().flat_map(|block| &block.statements) {
                if let MirStatementKind::Assign { place, value } = &statement.kind
                    && let radix_mir::MirPlaceBase::Temp(temp) = place.base
                    && matches!(
                        value.kind,
                        MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            ..
                        }
                    )
                {
                    let region = radix_mir::wrapping_reduce_width(&regions, temp);
                    match types.get(value.ty.semantic_id()) {
                        Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(128)) => {
                            ordinary |= region.is_none();
                        }
                        Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(256)) => {
                            claimed_wide |= region == Some(NumericWidth::U64);
                        }
                        _ => {}
                    }
                }
            }
        }
        assert!(
            ordinary && claimed_wide,
            "ordinary and wide-leaf store paths must both be exercised"
        );
        let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object");
        let symbol = radix_mir_clif::abi::WIDE_MUL.name.as_bytes();
        assert!(
            !object
                .bytes
                .windows(symbol.len())
                .any(|window| window == symbol)
        );
        let wide = radix_mir_clif::abi::WIDE_LIMBS_BINOP.name.as_bytes();
        assert!(
            object
                .bytes
                .windows(wide.len())
                .any(|window| window == wide)
        );
    });
}

#[test]
fn device_case_host_products_keep_checked_lowering() {
    let case = include_str!(
        "../../../../../corpus/reference/operator-group/modulus-u64/u64-host-jit-miscompile.fab"
    );
    with_lowered_case_mode_and_interner(body(case), "en", true, false, |validated, interner| {
        let types = &validated.validation().types;
        let mut count = 0;
        for function in &validated.program().functions {
            let regions = radix_mir::wrapping_store_regions(function, types);
            for block in &function.blocks {
                for statement in &block.statements {
                    if let MirStatementKind::Assign { place, value } = &statement.kind
                        && let radix_mir::MirPlaceBase::Temp(temp) = place.base
                        && matches!(
                            value.kind,
                            MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                ..
                            }
                        )
                        && matches!(
                            types.get(value.ty.semantic_id()),
                            Type::SizedNumeric(Primitive::Int, NumericWidth::UnsignedBits(128))
                        )
                        && radix_mir::wrapping_reduce_width(&regions, temp)
                            == Some(NumericWidth::U64)
                    {
                        count += 1;
                    }
                }
            }
        }
        assert_eq!(count, 2, "both loop products reach wrapping conversions");
        let kernel = validated
            .program()
            .functions
            .iter()
            .find(|f| f.name.is_some_and(|name| interner.resolve(name) == "dummy"))
            .expect("kernel");
        let mut route = radix_mir_clif::capability::DeviceRoute::default();
        route.dispatch_targets.insert(kernel.id);
        let object = radix_mir_clif::emit_object_with_device(validated, interner, &route)
            .expect("host CLIF object");
        let symbol = radix_mir_clif::abi::WIDE_MUL.name.as_bytes();
        assert!(
            object
                .bytes
                .windows(symbol.len())
                .any(|window| window == symbol)
        );
    });
}

#[test]
fn signed_wrapping_product_checks_the_lower_cap() {
    let case = include_str!(
        "../../../../../corpus/behavior/modular-word/wrapping-signed-product-cap/main.fab"
    );
    with_lowered_case_mode_and_interner(body(case), "en", false, true, |validated, interner| {
        let types = &validated.validation().types;
        let products = validated
            .program()
            .functions
            .iter()
            .flat_map(|function| {
                let regions = radix_mir::wrapping_store_regions(function, types);
                function.blocks.iter().flat_map(move |block| {
                    let regions = regions.clone();
                    block.statements.iter().filter(move |statement| {
                        if let MirStatementKind::Assign { place, value } = &statement.kind
                            && let radix_mir::MirPlaceBase::Temp(temp) = place.base
                            && matches!(
                                value.kind,
                                MirValueKind::Binary {
                                    op: MirBinOp::Mul,
                                    ..
                                }
                            )
                            && matches!(
                                types.get(value.ty.semantic_id()),
                                Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(128))
                            )
                        {
                            return radix_mir::wrapping_reduce_width(&regions, temp)
                                == Some(NumericWidth::I64);
                        }
                        false
                    })
                })
            })
            .count();
        assert_eq!(products, 2, "both signed products reach wrapping stores");
        let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object");
        let symbol = radix_mir_clif::abi::WIDE_LIMBS_BINOP.name.as_bytes();
        assert!(
            !object
                .bytes
                .windows(symbol.len())
                .any(|window| window == symbol),
            "signed products must not use unchecked wide multiplication"
        );
    });
}
