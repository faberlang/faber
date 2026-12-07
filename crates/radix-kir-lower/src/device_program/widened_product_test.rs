//! A product over shaped widenings (`(a ↠ f32) ⋆ (b ↠ f32)` with narrow `a`
//! and `b`) through the real device-program builder: the widening rides its
//! product, the kernel binds the narrow buffers, and the classes widen in the
//! fragment load.
use super::*;
use crate::KernelEmission;
use crate::product::build_mixed_classes;
use crate::product_recipe::{WIDENED_PRODUCT_REFUSAL, product_operands, product_spec};
use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, run};

fn tensor(types: &mut TypeTable, elem: MirType, dims: &[u64]) -> MirType {
    let element = elem.semantic_id();
    let dims = dims
        .iter()
        .map(|&n| types.intern_index(IndexExpr::Literal(n)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    MirType::semantic(types.intern(Type::Tensor(element, shape)))
}

fn float(types: &mut TypeTable, width: NumericWidth) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, width))
}

fn shaped_widen_statement(temp: u32, source: u32, from: MirType, to: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(radix_mir::MirTempId(temp))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(radix_mir::MirConversion {
                    store: None,
                    flavor: radix_mir::MirConversionFlavor::Shaped,
                    source_ty: from,
                    target_ty: to,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(source)))],
                return_ty: to,
            },
        },
        span: span(),
    }
}

/// A shaped widening writing `destination` instead of a temp (`let wa <- a ↠ wide`).
fn shaped_widen_into(
    destination: MirPlace,
    source: u32,
    from: MirType,
    to: MirType,
) -> MirStatement {
    let mut statement = shaped_widen_statement(0, source, from, to);
    let MirStatementKind::RuntimeCall {
        destination: slot, ..
    } = &mut statement.kind
    else {
        unreachable!("a widening statement")
    };
    *slot = Some(destination);
    statement
}

fn one<T>(items: Vec<T>) -> [T; 1] {
    items.try_into().ok().unwrap()
}

fn local(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn temp(id: u32) -> MirOperand {
    MirOperand::Temp(radix_mir::MirTempId(id))
}

/// How the kernel reaches its product over narrow `a` and `b`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Body {
    /// `(a ↠ wide) ⋆ (b ↠ wide)` through temps.
    Temps,
    /// `let wa <- a ↠ wide; let wb <- b ↠ wide; wa ⋆ wb` through named locals.
    Locals,
    /// `(a ↠ wide) ⋆ b` with one widened operand and an f32 `b`.
    Single,
    /// Both widened, but `a ↠ wide` also feeds an elementwise sum.
    Shared,
    /// The shared widening also feeds a live epilogue after the product.
    SharedTail,
    /// The same shared tail through named locals.
    SharedTailLocals,
    /// `let wt <- (b ↠ wide)ᵀ`: the resident transpose of a widened buffer.
    Transposed,
}

/// A product kernel over narrow `a` and `b` (`dims` = `[m, k, n]`) shaped by
/// `body`, built into its device program; `(program, kernels, emissions,
/// elems)` as built.
#[allow(clippy::type_complexity)]
fn widened_program(
    split_recipes: bool,
    narrow: NumericWidth,
    wide: NumericWidth,
    dims: [u64; 3],
    body: Body,
) -> Option<(
    DeviceProgram,
    Vec<crate::KernelUnit>,
    Vec<KernelEmission>,
    std::collections::BTreeMap<u32, ScalarType>,
)> {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let [m, k, n] = dims;
    let narrow = float(&mut types, narrow);
    let wide = float(&mut types, wide);
    let a = tensor(&mut types, narrow, &[m, k]);
    // `Single` keeps `b` at the product's own width; `Transposed` holds it `[n, k]`.
    let (b_elem, b_dims) = match body {
        Body::Single => (wide, [k, n]),
        Body::Transposed => (narrow, [n, k]),
        _ => (narrow, [k, n]),
    };
    let b = tensor(&mut types, b_elem, &b_dims);
    let wide_a = tensor(&mut types, wide, &[m, k]);
    let wide_b = tensor(&mut types, wide, &b_dims);
    let wt = tensor(&mut types, wide, &[k, n]);
    let result = tensor(&mut types, wide, &[m, n]);
    let runtime = |destination: Option<MirPlace>,
                   intrinsic: MirIntrinsic,
                   args: Vec<MirOperand>,
                   return_ty| {
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination,
                call: MirRuntimeCall {
                    intrinsic,
                    args,
                    return_ty,
                },
            },
            span: span(),
        }
    };
    let product = |destination: u32, left: MirOperand, right: MirOperand| {
        runtime(
            Some(MirPlace::temp(radix_mir::MirTempId(destination))),
            MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
            vec![left, right],
            result,
        )
    };
    let (named, statements, returned, temps): (
        Vec<(u32, &str, MirType)>,
        Vec<MirStatement>,
        MirOperand,
        Vec<MirType>,
    ) = match body {
        Body::Temps => (
            vec![(0, "a", a), (1, "b", b)],
            vec![
                shaped_widen_statement(0, 0, a, wide_a),
                shaped_widen_statement(1, 1, b, wide_b),
                product(2, temp(0), temp(1)),
            ],
            temp(2),
            vec![wide_a, wide_b, result],
        ),
        Body::Locals => (
            vec![
                (0, "a", a),
                (1, "b", b),
                (2, "wa", wide_a),
                (3, "wb", wide_b),
            ],
            vec![
                shaped_widen_into(MirPlace::local(MirLocalId(2)), 0, a, wide_a),
                shaped_widen_into(MirPlace::local(MirLocalId(3)), 1, b, wide_b),
                product(0, local(2), local(3)),
            ],
            temp(0),
            vec![result],
        ),
        Body::Single => (
            vec![(0, "a", a), (1, "b", b)],
            vec![
                shaped_widen_statement(0, 0, a, wide_a),
                product(1, temp(0), local(1)),
            ],
            temp(1),
            vec![wide_a, result],
        ),
        Body::Shared => (
            vec![(0, "a", a), (1, "b", b)],
            vec![
                shaped_widen_statement(0, 0, a, wide_a),
                shaped_widen_statement(1, 1, b, wide_b),
                runtime(
                    Some(MirPlace::temp(radix_mir::MirTempId(3))),
                    MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                    vec![temp(0), temp(1)],
                    wide_a,
                ),
                product(2, temp(3), temp(0)),
            ],
            temp(2),
            vec![wide_a, wide_b, result, wide_a],
        ),
        Body::SharedTail => (
            vec![(0, "a", a), (1, "b", b)],
            vec![
                shaped_widen_statement(0, 0, a, wide_a),
                shaped_widen_statement(1, 1, b, wide_b),
                product(2, temp(0), temp(1)),
                runtime(
                    Some(MirPlace::temp(radix_mir::MirTempId(3))),
                    MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                    vec![temp(2), temp(0)],
                    result,
                ),
            ],
            temp(3),
            vec![wide_a, wide_b, result, result],
        ),
        Body::SharedTailLocals => (
            vec![
                (0, "a", a),
                (1, "b", b),
                (2, "wa", wide_a),
                (3, "wb", wide_b),
            ],
            vec![
                shaped_widen_into(MirPlace::local(MirLocalId(2)), 0, a, wide_a),
                shaped_widen_into(MirPlace::local(MirLocalId(3)), 1, b, wide_b),
                product(0, local(2), local(3)),
                runtime(
                    Some(MirPlace::temp(radix_mir::MirTempId(1))),
                    MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                    vec![temp(0), local(2)],
                    result,
                ),
            ],
            temp(1),
            vec![result, result],
        ),
        Body::Transposed => (
            vec![
                (0, "a", a),
                (1, "b", b),
                (2, "wa", wide_a),
                (3, "wb", wide_b),
                (4, "wt", wt),
            ],
            vec![
                shaped_widen_into(MirPlace::local(MirLocalId(2)), 0, a, wide_a),
                shaped_widen_into(MirPlace::local(MirLocalId(3)), 1, b, wide_b),
                runtime(
                    Some(MirPlace::local(MirLocalId(4))),
                    MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                    vec![local(3)],
                    wt,
                ),
                product(0, local(2), local(4)),
            ],
            temp(0),
            vec![result],
        ),
    };
    let params: Vec<u32> = (0..2).collect();
    let temps = temps
        .into_iter()
        .enumerate()
        .map(|(id, ty)| radix_mir::MirTemp {
            id: radix_mir::MirTempId(id as u32),
            ty,
            span: span(),
        })
        .collect();
    let function = device_function(
        1,
        &mut interner,
        "widened_product",
        &named,
        &params,
        statements,
        Some(returned),
        temps,
        result,
        true,
    );
    let validated = validated(&types, vec![function]);
    let options = crate::device_program::DeviceProgramBuildOptions {
        split_recipes,
        resident_transposes: true,
        ..Default::default()
    };
    let (program, _semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &options,
            None,
        )
        .ok()?;
    let elems = crate::profile_resources::resource_elems(&program.kernels[0], &types);
    let kernels = program.kernels.clone();
    Some((program, kernels, emissions, elems))
}

/// The kernel `y ⇢ (a ↠ wide) ⋆ (b ↠ wide)` over narrow `a` and `b` through
/// temps; `(program, unit, emission, elems)` when it is one product.
fn widened_product(
    split_recipes: bool,
    narrow: NumericWidth,
    wide: NumericWidth,
    dims: [u64; 3],
) -> Option<(
    DeviceProgram,
    crate::KernelUnit,
    KernelEmission,
    std::collections::BTreeMap<u32, ScalarType>,
)> {
    let (program, kernels, emissions, elems) =
        widened_program(split_recipes, narrow, wide, dims, Body::Temps)?;
    let [unit] = one(kernels);
    let [emission] = one(emissions);
    Some((program, unit, emission, elems))
}

fn printed(program: &radix_kir::Program, target: &Target) -> String {
    let printed = if target == &Target::metal() {
        radix_kir_msl::kir::MetalPrinter
            .print(program, target)
            .unwrap()
    } else {
        radix_kir_ptx::PtxPrinter::nvptx()
            .print(program, target)
            .unwrap()
    };
    printed.artifact.text().unwrap().to_owned()
}

fn classes(
    unit: &crate::KernelUnit,
    emission: &KernelEmission,
    elems: &std::collections::BTreeMap<u32, ScalarType>,
    target: &Target,
) -> Result<Vec<radix_kir::Program>, crate::LowerError> {
    let operands = product_operands(emission, &unit.plan)?;
    let spec = product_spec(
        "widened_product",
        &unit.plan,
        operands,
        None,
        elems,
        Determinism::Bounded,
    )?;
    build_mixed_classes(&spec, target, KernelTier::Default)
}

#[test]
fn widened_product_binds_narrow_buffers_and_emits_mixed_mma() {
    for split_recipes in [false, true] {
        for body in [Body::Temps, Body::Locals] {
            for (target, narrow, instruction) in [
                (
                    Target::metal(),
                    NumericWidth::F16,
                    "simdgroup_multiply_accumulate(",
                ),
                (
                    Target::nvptx_sm80(),
                    NumericWidth::F16,
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
                ),
                (
                    Target::nvptx_sm80(),
                    NumericWidth::BF16,
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
                ),
            ] {
                let Some((program, unit, emission, elems)) =
                    widened_program(split_recipes, narrow, NumericWidth::F32, [16, 16, 8], body)
                else {
                    panic!("one product kernel, split_recipes={split_recipes} {body:?}")
                };
                let [unit] = one(unit);
                let [emission] = one(emission);
                assert_eq!(program.launches.len(), 1, "no widened stage is staged");
                assert_eq!(unit.resources.len(), 3);
                let elements: Vec<_> = unit
                    .resources
                    .iter()
                    .map(|r| elems[&r.binding.binding])
                    .collect();
                let narrow = match narrow {
                    NumericWidth::F16 => ScalarType::F16,
                    _ => ScalarType::Bf16,
                };
                assert_eq!(elements, [narrow, narrow, ScalarType::F32]);
                let programs = classes(&unit, &emission, &elems, &target).unwrap();
                assert_eq!(programs.len(), 1);
                let program = &programs[0];
                radix_kir::validate(program, &target).unwrap();
                assert!(program.scratch.is_empty());
                let kernel = program.stages[0].kernel().unwrap();
                let buffers: Vec<_> = kernel
                    .params
                    .iter()
                    .filter_map(|p| match p {
                        radix_kir::Param::Buffer { name, elem, .. } => {
                            Some((name.as_str(), elem.clone()))
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(buffers.len(), 3, "{buffers:?}");
                assert!(
                    buffers
                        .iter()
                        .filter(|(_, elem)| *elem == narrow.into())
                        .count()
                        == 2
                );
                let text = printed(program, &target);
                assert!(text.contains(instruction), "{text}");
                assert!(!text.contains("tf32"), "{text}");
            }
        }
    }
}

#[test]
fn widened_product_fallback_computes_narrow_inputs() {
    let (program, unit, emission, elems) =
        widened_product(true, NumericWidth::F16, NumericWidth::F32, [2, 3, 4]).unwrap();
    assert_eq!(program.launches.len(), 1);
    let target = Target::nvptx_sm80();
    let classes = classes(&unit, &emission, &elems, &target).unwrap();
    let class = classes.last().unwrap();
    let half = |bits: u16, count: usize| bits.to_le_bytes().repeat(count);
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::F16, half(0x3c00, 6)))
        .with_buffer("b1", Buffer::from_bytes(ScalarType::F16, half(0x4000, 12)))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 8));
    run(class, &mut memory).unwrap();
    for bytes in memory.buffer("b2").unwrap().bytes().chunks_exact(4) {
        assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), 6.0);
    }
}

#[test]
fn non_exact_widening_keeps_its_stage_and_the_ordinary_product() {
    for split_recipes in [false, true] {
        for body in [Body::Temps, Body::Locals, Body::Transposed] {
            for (narrow, scalar, one_bits, two_bits) in [
                (NumericWidth::F16, ScalarType::F16, 0x3c00_u16, 0x4000_u16),
                (NumericWidth::BF16, ScalarType::Bf16, 0x3f80_u16, 0x4000_u16),
            ] {
                let (program, kernels, emissions, _) =
                    widened_program(split_recipes, narrow, NumericWidth::F64, [2, 2, 2], body)
                        .unwrap();
                assert_eq!(program.launches.len(), 2, "the widening is staged");
                let [widen, product] = kernels.as_slice() else {
                    panic!("expected a widening stage and a product")
                };
                let [widen_emission, product_emission] = emissions.as_slice() else {
                    panic!("expected two emissions")
                };
                assert_eq!(widen.plan, CollectionKernelPlan::Elementwise);
                // The product binds the widened buffers only: no narrow buffer
                // reaches it, and nothing rides it.
                let types =
                    TypeTable::from_snapshot(product_emission.types.clone().unwrap()).unwrap();
                let elems = crate::profile_resources::resource_elems(product, &types);
                let elements: Vec<_> = product
                    .resources
                    .iter()
                    .map(|r| elems[&r.binding.binding])
                    .collect();
                assert_eq!(
                    elements,
                    [ScalarType::F64, ScalarType::F64, ScalarType::F64]
                );
                let operands = product_operands(product_emission, &product.plan).unwrap();
                assert!(!operands.left_widened && !operands.right_widened);
                // The product is the ordinary f64 one, refused as such: never the
                // widening's refusal.
                let error =
                    classes(product, product_emission, &elems, &Target::nvptx_sm80()).unwrap_err();
                assert!(
                    !matches!(&error, crate::LowerError::NotYet { recipe } if *recipe == WIDENED_PRODUCT_REFUSAL),
                    "{error:?}"
                );
                assert!(
                    product
                        .resources
                        .iter()
                        .filter(|r| r.access == radix_mir::abi::MirKernelResourceAccess::Read)
                        .all(|input| widen.resources.iter().any(|r| {
                            r.buffer.id == input.buffer.id
                                && r.access == radix_mir::abi::MirKernelResourceAccess::Write
                        })),
                    "the product reads what the widening stage writes"
                );
                // The widening stage computes the widened inputs exactly.
                let widen_types =
                    TypeTable::from_snapshot(widen_emission.types.clone().unwrap()).unwrap();
                assert_eq!(
                    crate::profile_resources::resource_elems(widen, &widen_types)
                        .values()
                        .copied()
                        .collect::<Vec<_>>(),
                    [scalar, scalar, ScalarType::F64, ScalarType::F64]
                );
                let context = MirValidationContext::new(&widen_types);
                let lane = crate::lane::LaneKernel {
                    name: "widen_f64",
                    function: &widen_emission.function,
                    signature: &widen_emission.signature,
                    context: &context,
                    domain: 0,
                    rank: 2,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                };
                let kir = crate::lane::lower_tensor_kernel(
                    &lane,
                    &widen.plan,
                    &Target::nvptx_sm80(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap();
                let mut memory = Memory::new()
                    .with_buffer(
                        "b0",
                        Buffer::from_bytes(scalar, one_bits.to_le_bytes().repeat(4)),
                    )
                    .with_buffer(
                        "b1",
                        Buffer::from_bytes(scalar, two_bits.to_le_bytes().repeat(4)),
                    );
                for binding in 2..=3 {
                    memory = memory
                        .with_buffer(&format!("b{binding}"), Buffer::zeroed(ScalarType::F64, 4));
                }
                run(&kir, &mut memory).unwrap();
                let wide = |binding: &str| {
                    memory
                        .buffer(binding)
                        .unwrap()
                        .bytes()
                        .chunks_exact(8)
                        .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(wide("b2"), vec![1.0; 4], "{narrow:?} {body:?}");
                assert_eq!(wide("b3"), vec![2.0; 4], "{narrow:?} {body:?}");
            }
        }
    }
}

#[test]
fn product_spec_refuses_a_riding_widening_the_classes_cannot_apply() {
    // The constructor never stages a non-exact widening on its product; a
    // caller that binds one anyway is refused by name.
    let (_, unit, emission, elems) =
        widened_product(true, NumericWidth::F16, NumericWidth::F32, [16, 16, 8]).unwrap();
    let operands = product_operands(&emission, &unit.plan).unwrap();
    let mut widened = elems.clone();
    widened.insert(operands.left, ScalarType::F64);
    let error = product_spec(
        "widened_product",
        &unit.plan,
        operands,
        None,
        &widened,
        Determinism::Bounded,
    )
    .unwrap_err();
    let crate::LowerError::NotYet { recipe } = &error else {
        panic!("{error:?}")
    };
    assert_eq!(*recipe, WIDENED_PRODUCT_REFUSAL);
}

#[test]
fn single_widened_operand_keeps_the_guarded_classes() {
    for split_recipes in [false, true] {
        let Some((program, kernels, emissions, elems)) = widened_program(
            split_recipes,
            NumericWidth::F16,
            NumericWidth::F32,
            [2, 3, 4],
            Body::Single,
        ) else {
            panic!("one product kernel, split_recipes={split_recipes}")
        };
        assert_eq!(program.launches.len(), 1, "no widened stage is staged");
        let [unit] = one(kernels);
        let [emission] = one(emissions);
        let elements: Vec<_> = unit
            .resources
            .iter()
            .map(|r| elems[&r.binding.binding])
            .collect();
        assert_eq!(
            elements,
            [ScalarType::F16, ScalarType::F32, ScalarType::F32]
        );
        let operands = product_operands(&emission, &unit.plan).unwrap();
        assert!(operands.left_widened && !operands.right_widened);
        let target = Target::nvptx_sm80();
        let classes = classes(&unit, &emission, &elems, &target).unwrap();
        let class = classes.last().unwrap();
        let kernel = class.stages[0].kernel().unwrap();
        let buffers: Vec<_> = kernel
            .params
            .iter()
            .filter_map(|p| match p {
                radix_kir::Param::Buffer { name, elem, .. } => Some((name.as_str(), elem.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(buffers.len(), 3, "{buffers:?}");
        assert_eq!(buffers[0].1, ScalarType::F16.into());
        assert_eq!(buffers[1].1, ScalarType::F32.into());
        // f16 `a` of 1.5 and f32 `b` of 2.0 over k = 3: every element is exactly 9.0.
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(ScalarType::F16, 0x3e00u16.to_le_bytes().repeat(6)),
            )
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::F32, 2.0f32.to_le_bytes().repeat(12)),
            )
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 8));
        run(class, &mut memory).unwrap();
        for bytes in memory.buffer("b2").unwrap().bytes().chunks_exact(4) {
            assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), 9.0);
        }
    }
}

#[test]
fn widening_read_elsewhere_keeps_its_stage() {
    for split_recipes in [false, true] {
        let (program, kernels, emissions, _) = widened_program(
            split_recipes,
            NumericWidth::F16,
            NumericWidth::F32,
            [2, 2, 2],
            Body::Shared,
        )
        .unwrap();
        assert_eq!(program.launches.len(), 2);
        let [producer, product] = kernels.as_slice() else {
            panic!("expected two stages")
        };
        let [producer_emission, product_emission] = emissions.as_slice() else {
            panic!("expected two emissions")
        };
        assert_eq!(producer.plan, CollectionKernelPlan::Elementwise);
        let operands = product_operands(product_emission, &product.plan).unwrap();
        assert!(!operands.left_widened && !operands.right_widened);
        for input in product
            .resources
            .iter()
            .filter(|r| r.access == radix_mir::abi::MirKernelResourceAccess::Read)
        {
            assert!(
                producer
                    .resources
                    .iter()
                    .any(|r| r.buffer.id == input.buffer.id
                        && r.access == radix_mir::abi::MirKernelResourceAccess::Write)
            );
        }
        let types = TypeTable::from_snapshot(producer_emission.types.clone().unwrap()).unwrap();
        let context = MirValidationContext::new(&types);
        let lane = crate::lane::LaneKernel {
            name: "widen_shared",
            function: &producer_emission.function,
            signature: &producer_emission.signature,
            context: &context,
            domain: 0,
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let target = Target::nvptx_sm80();
        let kir = crate::lane::lower_tensor_kernel(
            &lane,
            &producer.plan,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(ScalarType::F16, 0x3c00_u16.to_le_bytes().repeat(4)),
            )
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::F16, 0x4000_u16.to_le_bytes().repeat(4)),
            )
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4))
            .with_buffer("b3", Buffer::zeroed(ScalarType::F32, 4));
        run(&kir, &mut memory).unwrap();
        let product_types =
            TypeTable::from_snapshot(product_emission.types.clone().unwrap()).unwrap();
        let elems = crate::profile_resources::resource_elems(product, &product_types);
        let programs = classes(product, product_emission, &elems, &target).unwrap();
        let input_bytes = |binding| {
            let resource = product
                .resources
                .iter()
                .find(|r| r.binding.binding == binding)
                .unwrap();
            let source = producer
                .resources
                .iter()
                .find(|r| r.buffer.id == resource.buffer.id)
                .unwrap();
            memory
                .buffer(&format!("b{}", source.binding.binding))
                .unwrap()
                .bytes()
                .to_vec()
        };
        let mut product_memory = Memory::new()
            .with_buffer("b0", Buffer::from_bytes(ScalarType::F32, input_bytes(0)))
            .with_buffer("b1", Buffer::from_bytes(ScalarType::F32, input_bytes(1)))
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4));
        run(programs.last().unwrap(), &mut product_memory).unwrap();
        assert_eq!(product_memory.buffer("b2").unwrap().f32s(), vec![6.0; 4]);
    }
}

#[test]
fn shared_widening_feeds_product_and_live_tail() {
    for (split, body) in [
        (false, Body::SharedTail),
        (true, Body::SharedTail),
        (false, Body::SharedTailLocals),
        (true, Body::SharedTailLocals),
    ] {
        let (program, kernels, emissions, _) =
            widened_program(split, NumericWidth::F16, NumericWidth::F32, [2, 2, 2], body).unwrap();
        assert_eq!(program.launches.len(), 3);
        let [producer, product, tail] = kernels.as_slice() else {
            panic!("expected three stages")
        };
        let [first, middle, last] = emissions.as_slice() else {
            panic!("expected three emissions")
        };
        let operands = product_operands(middle, &product.plan).unwrap();
        assert!(!operands.left_widened && operands.right_widened);
        assert!(product.resources.iter().any(|r| {
            producer.resources.iter().any(|p| {
                p.buffer.id == r.buffer.id
                    && p.access == radix_mir::abi::MirKernelResourceAccess::Write
            })
        }));
        assert!(tail.resources.iter().any(|r| {
            producer.resources.iter().any(|p| {
                p.buffer.id == r.buffer.id
                    && p.access == radix_mir::abi::MirKernelResourceAccess::Write
            })
        }));
        let target = Target::nvptx_sm80();
        let lower_elementwise = |unit: &crate::KernelUnit, emission: &KernelEmission| {
            let types = TypeTable::from_snapshot(emission.types.clone().unwrap()).unwrap();
            let context = MirValidationContext::new(&types);
            let lane = crate::lane::LaneKernel {
                name: "stage",
                function: &emission.function,
                signature: &emission.signature,
                context: &context,
                domain: 0,
                rank: 2,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            crate::lane::lower_tensor_kernel(
                &lane,
                &unit.plan,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap()
        };
        let mut first_memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(ScalarType::F16, 0x3c00_u16.to_le_bytes().repeat(4)),
            )
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 4));
        run(&lower_elementwise(producer, first), &mut first_memory).unwrap();
        assert_eq!(first_memory.buffer("b1").unwrap().f32s(), vec![1.0; 4]);
        let types = TypeTable::from_snapshot(middle.types.clone().unwrap()).unwrap();
        let elems = crate::profile_resources::resource_elems(product, &types);
        let product_programs = classes(product, middle, &elems, &target).unwrap();
        let mut prod_memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(
                    ScalarType::F32,
                    first_memory.buffer("b1").unwrap().bytes().to_vec(),
                ),
            )
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::F16, 0x4000_u16.to_le_bytes().repeat(4)),
            )
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4));
        run(product_programs.last().unwrap(), &mut prod_memory).unwrap();
        assert_eq!(prod_memory.buffer("b2").unwrap().f32s(), vec![4.0; 4]);
        let bytes_for = |resource: &crate::DeviceResource| {
            if producer.resources.iter().any(|r| {
                r.buffer.id == resource.buffer.id
                    && r.access == radix_mir::abi::MirKernelResourceAccess::Write
            }) {
                first_memory.buffer("b1").unwrap().bytes().to_vec()
            } else {
                assert!(
                    product
                        .resources
                        .iter()
                        .any(|r| r.buffer.id == resource.buffer.id
                            && r.access == radix_mir::abi::MirKernelResourceAccess::Write)
                );
                prod_memory.buffer("b2").unwrap().bytes().to_vec()
            }
        };
        let mut tail_memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(ScalarType::F32, bytes_for(&tail.resources[0])),
            )
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::F32, bytes_for(&tail.resources[1])),
            )
            .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4));
        run(&lower_elementwise(tail, last), &mut tail_memory).unwrap();
        assert_eq!(tail_memory.buffer("b2").unwrap().f32s(), vec![5.0; 4]);
    }
}
