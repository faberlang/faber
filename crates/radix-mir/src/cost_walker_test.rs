//! Site-walker pins for [`super`].
//!
//! Covers one site per cost-basis family, amplified vs unamplified list/tensor
//! conversions, loop-member vs cold blocks, F-bucket constant/literal-fed
//! traces, and U-bucket unmatched converts plus package extern calls.

use super::*;
use crate::{
    MirBlock, MirBlockId, MirCallee, MirConstant, MirConversion, MirConversionFlavor,
    MirExternalFunctionIdentity, MirFunction, MirFunctionId, MirFunctionSignature, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirProvider,
    MirProviderKind, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
    ValidatedMir,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn site_span(start: u32) -> Span {
    Span::new(start, start + 10)
}

fn prim(types: &TypeTable, primitive: Primitive) -> MirType {
    MirType::semantic(types.primitive(primitive))
}

fn vacuum(types: &TypeTable) -> MirType {
    prim(types, Primitive::Void)
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: Span::default(),
    }
}

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn conversion(flavor: MirConversionFlavor, source: MirType, target: MirType) -> MirConversion {
    MirConversion {
        store: None,
        flavor,
        source_ty: source,
        target_ty: target,
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    }
}

fn runtime(source: MirType, target: MirType) -> MirConversion {
    conversion(MirConversionFlavor::Runtime, source, target)
}

fn place(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn convert_stmt(span: Span, dest: u32, conv: MirConversion, arg: MirOperand) -> MirStatement {
    let return_ty = conv.target_ty;
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(dest))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(conv),
                args: vec![arg],
                return_ty,
            },
        },
        span,
    }
}

fn ret() -> MirTerminator {
    MirTerminator {
        kind: MirTerminatorKind::Return(None),
        span: Span::default(),
    }
}

fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminator) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator,
        span: Span::default(),
    }
}

fn function(
    types: &TypeTable,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    blocks: Vec<MirBlock>,
) -> MirFunction {
    function_with(types, None, None, params, locals, blocks)
}

fn function_with(
    types: &TypeTable,
    source: Option<DefId>,
    name: Option<Symbol>,
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    blocks: Vec<MirBlock>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source,
        name,
        params,
        locals,
        temps: Vec::new(),
        blocks,
        return_ty: vacuum(types),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn program(function: MirFunction) -> MirProgram {
    MirProgram {
        functions: vec![function],
    }
}

fn sites_of(program: MirProgram, types: &TypeTable) -> Vec<CostSite> {
    sites_with(program, MirValidationContext::new(types))
}

fn sites_with(program: MirProgram, context: MirValidationContext<'_>) -> Vec<CostSite> {
    let validated = ValidatedMir::new(program, context).unwrap_or_else(|errors| {
        panic!(
            "fixture must validate: {:?}",
            errors
                .iter()
                .map(|error| &error.message)
                .collect::<Vec<_>>()
        )
    });
    cost_sites(&validated)
}

fn tensor(types: &mut TypeTable, dims: Option<[u64; 2]>) -> MirType {
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = match dims {
        Some([rows, cols]) => {
            let row = types.intern_index(IndexExpr::Literal(rows));
            let col = types.intern_index(IndexExpr::Literal(cols));
            types.intern_index(IndexExpr::Tuple(vec![row, col]))
        }
        None => types.intern_index(IndexExpr::Unspecified),
    };
    MirType::semantic(types.tensor_with_shape(element, shape))
}

fn list_f32(types: &mut TypeTable) -> MirType {
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    MirType::semantic(types.array(element))
}

fn genus(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::Struct(DefId(1))))
}

fn i32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32))
}

fn by_span(sites: &[CostSite], start: u32) -> &CostSite {
    let want = site_span(start);
    sites
        .iter()
        .find(|site| site.span == want)
        .unwrap_or_else(|| panic!("missing site at span {want:?} in {sites:?}"))
}

fn family_fixture(types: &mut TypeTable, interner: &mut Interner) -> MirProgram {
    let number = prim(types, Primitive::Int);
    let float = prim(types, Primitive::Float);
    let bytes = prim(types, Primitive::Bytes);
    let text = prim(types, Primitive::String);
    let value = prim(types, Primitive::Value);
    let json = prim(types, Primitive::Json);
    let regex = prim(types, Primitive::Regex);
    let i32 = i32_ty(types);
    let genus = genus(types);
    let dynamic_tensor = tensor(types, None);
    let list = list_f32(types);
    let literal = MirOperand::Constant(MirConstant::String(interner.intern("42")));
    program(function(
        types,
        vec![
            param(0, number),
            param(1, bytes),
            param(2, text),
            param(3, value),
            param(4, dynamic_tensor),
            param(5, regex),
        ],
        vec![
            local(10, float),
            local(11, i32),
            local(12, number),
            local(13, text),
            local(14, genus),
            local(15, list),
            local(16, regex),
            local(17, json),
            local(18, number),
            local(19, text),
        ],
        vec![block(
            0,
            vec![
                convert_stmt(
                    site_span(100),
                    10,
                    conversion(MirConversionFlavor::Cast, number, float),
                    place(0),
                ),
                convert_stmt(site_span(200), 11, runtime(bytes, i32), place(1)),
                convert_stmt(site_span(300), 12, runtime(text, number), place(2)),
                convert_stmt(site_span(400), 13, runtime(number, text), place(0)),
                convert_stmt(site_span(500), 14, runtime(value, genus), place(3)),
                convert_stmt(site_span(600), 15, runtime(dynamic_tensor, list), place(4)),
                convert_stmt(site_span(700), 16, runtime(text, regex), place(2)),
                convert_stmt(site_span(800), 17, runtime(value, json), place(3)),
                convert_stmt(site_span(900), 18, runtime(text, number), literal),
                convert_stmt(site_span(1000), 19, runtime(regex, text), place(5)),
            ],
            ret(),
        )],
    ))
}

#[test]
fn walker_emits_one_site_per_basis_family() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sites = sites_of(family_fixture(&mut types, &mut interner), &types);
    assert_eq!(sites.len(), 10);

    let cast = by_span(&sites, 100);
    assert_eq!(cast.family, CostFamily::Cast);
    assert_eq!(cast.tag, CostTag::Class(CostClass::C0));
    assert!(!cast.hot);

    let bytes = by_span(&sites, 200);
    assert_eq!(bytes.family, CostFamily::BytesWindowUnpack);
    assert_eq!(bytes.tag, CostTag::Class(CostClass::C0));

    let text_number = by_span(&sites, 300);
    assert_eq!(text_number.family, CostFamily::StringToInt);
    assert_eq!(text_number.tag, CostTag::Class(CostClass::C1));

    let number_text = by_span(&sites, 400);
    assert_eq!(number_text.family, CostFamily::IntToString);
    assert_eq!(number_text.tag, CostTag::Class(CostClass::C1));

    let genus = by_span(&sites, 500);
    assert_eq!(genus.family, CostFamily::ClassRecordExtraction);
    assert_eq!(genus.tag, CostTag::Class(CostClass::C1));

    let list_tensor = by_span(&sites, 600);
    assert_eq!(list_tensor.family, CostFamily::ListTensor);
    assert_eq!(list_tensor.tag, CostTag::Class(CostClass::C2));
    assert_eq!(list_tensor.element_count, None);

    let regex = by_span(&sites, 700);
    assert_eq!(regex.family, CostFamily::StringToRegex);
    assert_eq!(regex.tag, CostTag::Class(CostClass::C2));

    let value_json = by_span(&sites, 800);
    assert_eq!(value_json.family, CostFamily::ValueJson);
    assert_eq!(value_json.tag, CostTag::Class(CostClass::C3));

    let foldable = by_span(&sites, 900);
    assert_eq!(foldable.family, CostFamily::StringToInt);
    assert_eq!(foldable.tag, CostTag::F);
    assert_eq!(foldable.kind, CostSiteKind::Convert);

    let unknown = by_span(&sites, 1000);
    assert_eq!(unknown.family, CostFamily::UnknownExtern);
    assert_eq!(unknown.tag, CostTag::U);
}

#[test]
fn walker_amplifies_static_tensor_and_leaves_dynamic_unamplified() {
    let mut types = TypeTable::new();
    let static_tensor = tensor(&mut types, Some([10, 10]));
    let dynamic_tensor = tensor(&mut types, None);
    let list = list_f32(&mut types);
    let sites = sites_of(
        program(function(
            &types,
            vec![param(0, static_tensor), param(1, dynamic_tensor)],
            vec![local(2, list), local(3, list)],
            vec![block(
                0,
                vec![
                    convert_stmt(site_span(10), 2, runtime(static_tensor, list), place(0)),
                    convert_stmt(site_span(20), 3, runtime(dynamic_tensor, list), place(1)),
                ],
                ret(),
            )],
        )),
        &types,
    );
    let amplified = by_span(&sites, 10);
    assert_eq!(amplified.family, CostFamily::ListTensor);
    assert_eq!(amplified.element_count, Some(100));
    assert_eq!(amplified.tag, CostTag::Class(CostClass::from_log10(4)));
    let unamplified = by_span(&sites, 20);
    assert_eq!(unamplified.element_count, None);
    assert_eq!(unamplified.tag, CostTag::Class(CostClass::C2));
}

#[test]
fn walker_tags_loop_members_hot_and_straightline_cold() {
    let types = TypeTable::new();
    let number = prim(&types, Primitive::Int);
    let text = prim(&types, Primitive::String);
    let flag = prim(&types, Primitive::Bool);
    let sites = sites_of(
        program(function(
            &types,
            vec![param(0, flag), param(1, number)],
            vec![local(2, text), local(3, text)],
            vec![
                block(
                    0,
                    Vec::new(),
                    MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: place(0),
                            then_block: MirBlockId(1),
                            else_block: MirBlockId(2),
                        },
                        span: Span::default(),
                    },
                ),
                block(
                    1,
                    vec![convert_stmt(
                        site_span(10),
                        2,
                        runtime(number, text),
                        place(1),
                    )],
                    MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(0)),
                        span: Span::default(),
                    },
                ),
                block(
                    2,
                    vec![convert_stmt(
                        site_span(20),
                        3,
                        runtime(number, text),
                        place(1),
                    )],
                    ret(),
                ),
            ],
        )),
        &types,
    );
    assert!(by_span(&sites, 10).hot);
    assert!(!by_span(&sites, 20).hot);
    assert_eq!(by_span(&sites, 10).block, MirBlockId(1));
    assert_eq!(by_span(&sites, 20).block, MirBlockId(2));
}

#[test]
fn walker_folds_constant_operand_and_literal_fed_local() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let text = prim(&types, Primitive::String);
    let number = prim(&types, Primitive::Int);
    let literal = MirConstant::String(interner.intern("7"));
    let sites = sites_of(
        program(function(
            &types,
            Vec::new(),
            vec![local(0, text), local(1, number), local(2, number)],
            vec![block(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(literal.clone())),
                                ty: text,
                                span: site_span(1),
                            },
                        },
                        span: site_span(1),
                    },
                    convert_stmt(site_span(10), 1, runtime(text, number), place(0)),
                    convert_stmt(
                        site_span(20),
                        2,
                        runtime(text, number),
                        MirOperand::Constant(literal),
                    ),
                ],
                ret(),
            )],
        )),
        &types,
    );
    assert_eq!(by_span(&sites, 10).tag, CostTag::F);
    assert_eq!(by_span(&sites, 20).tag, CostTag::F);
    assert_eq!(by_span(&sites, 10).family, CostFamily::StringToInt);
}

#[test]
fn walker_buckets_package_call_and_provider_as_u() {
    let types = TypeTable::new();
    let vacuum = vacuum(&types);
    let def = DefId(99);
    let program = program(function(
        &types,
        Vec::new(),
        Vec::new(),
        vec![block(
            0,
            vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Definition {
                            source: def,
                            type_args: Vec::new(),
                        },
                        args: Vec::new(),
                    },
                    span: site_span(10),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Provider(MirProvider {
                                kind: MirProviderKind::Package,
                                module: Vec::new(),
                                name: Symbol(0),
                            }),
                            args: Vec::new(),
                            return_ty: vacuum,
                        },
                    },
                    span: site_span(20),
                },
            ],
            ret(),
        )],
    ));
    let mut context = MirValidationContext::new(&types);
    context.functions.insert(
        def,
        MirFunctionSignature {
            params: Vec::new(),
            return_ty: vacuum,
            error_ty: None,
        },
    );
    context.external_function_identities.insert(
        def,
        MirExternalFunctionIdentity::new("acme", vec!["ext".to_owned()], "dispatch"),
    );
    let sites = sites_with(program, context);
    let call = by_span(&sites, 10);
    assert_eq!(call.kind, CostSiteKind::ExternCall);
    assert_eq!(call.family, CostFamily::UnknownExtern);
    assert_eq!(call.tag, CostTag::U);
    let provider = by_span(&sites, 20);
    assert_eq!(provider.kind, CostSiteKind::ExternCall);
    assert_eq!(provider.tag, CostTag::U);
}

#[test]
fn walker_records_function_source_and_statement_span() {
    let types = TypeTable::new();
    let number = prim(&types, Primitive::Int);
    let float = prim(&types, Primitive::Float);
    let source = DefId(7);
    let sites = sites_of(
        program(function_with(
            &types,
            Some(source),
            None,
            vec![param(0, number)],
            vec![local(1, float)],
            vec![block(
                0,
                vec![convert_stmt(
                    Span::new(40, 55),
                    1,
                    conversion(MirConversionFlavor::Cast, number, float),
                    place(0),
                )],
                ret(),
            )],
        )),
        &types,
    );
    assert_eq!(sites.len(), 1);
    assert_eq!(sites[0].function, MirFunctionId(0));
    assert_eq!(sites[0].source, Some(source));
    assert_eq!(sites[0].span, Span::new(40, 55));
    assert_eq!(sites[0].block, MirBlockId(0));
}

#[test]
fn rollup_reports_dominant_class_and_histogram() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let sites = sites_of(family_fixture(&mut types, &mut interner), &types);
    let rollups = cost_rollups(&sites);
    assert_eq!(rollups.len(), 1);
    let rollup = &rollups[0];
    assert_eq!(rollup.function, MirFunctionId(0));
    assert_eq!(rollup.dominant, Some(CostClass::C3));
    assert_eq!(
        rollup.class_histogram,
        vec![
            (CostClass::C0, 2),
            (CostClass::C1, 3),
            (CostClass::C2, 2),
            (CostClass::C3, 1),
        ]
    );
    assert_eq!(rollup.foldable, 1);
    assert_eq!(rollup.uncosted, 1);
    assert_eq!(rollup.hot, 0);
}

fn binary_statement(
    id: u32,
    dest: u32,
    ty: MirType,
    op: crate::MirBinOp,
    lhs: MirOperand,
    rhs: MirOperand,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(dest)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty,
                span: site_span(100 + id * 10),
            },
        },
        span: site_span(101 + id * 10),
    }
}

#[test]
fn integer_sites_report_semantic_widths_without_backend_predictions() {
    use crate::MirBinOp as Op;
    use IntegerPrecision as P;
    use IntegerWidth as W;
    let mut types = TypeTable::new();
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let u128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128)));
    let u256_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256)));
    let inf_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
    let flag = prim(&types, Primitive::Bool);
    let statements = vec![
        binary_statement(0, 10, u64_ty, Op::Add, place(1), place(1)),
        // u64 + u64 may need 65 bits. MIR records the rounded u128 type.
        binary_statement(1, 11, u128_ty, Op::Add, place(2), place(2)),
        binary_statement(2, 12, u256_ty, Op::Mul, place(3), place(3)),
        binary_statement(3, 13, u128_ty, Op::Div, place(3), place(3)),
        binary_statement(4, 14, u128_ty, Op::Shl, place(3), place(1)),
        binary_statement(5, 15, inf_ty, Op::Add, place(4), place(4)),
        binary_statement(
            6,
            16,
            u64_ty,
            Op::Sub,
            place(2),
            MirOperand::Constant(MirConstant::Int(1)),
        ),
    ];
    let locals = vec![
        local(10, u64_ty),
        local(11, u128_ty),
        local(12, u256_ty),
        local(13, u128_ty),
        local(14, u128_ty),
        local(15, inf_ty),
        local(16, u64_ty),
        local(17, u64_ty),
        local(18, u32_ty),
        local(19, u32_ty),
    ];
    let program = program(function(
        &types,
        vec![
            param(0, flag),
            param(1, u32_ty),
            param(2, u64_ty),
            param(3, u128_ty),
            param(4, inf_ty),
        ],
        locals,
        vec![
            block(
                0,
                vec![],
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: place(0),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
            ),
            block(
                1,
                statements,
                MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(0)),
                    span: Span::default(),
                },
            ),
            block(
                2,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(18)),
                            value: MirValue {
                                id: MirValueId(7),
                                kind: MirValueKind::Unary {
                                    op: crate::MirUnOp::BitNot,
                                    operand: place(1),
                                },
                                ty: u32_ty,
                                span: site_span(200),
                            },
                        },
                        span: site_span(201),
                    },
                    binary_statement(
                        8,
                        19,
                        u32_ty,
                        Op::BitAnd,
                        MirOperand::Value(MirValueId(7)),
                        place(1),
                    ),
                    convert_stmt(site_span(300), 17, runtime(u128_ty, u64_ty), place(3)),
                ],
                ret(),
            ),
        ],
    ));
    let validated = ValidatedMir::new(program, MirValidationContext::new(&types))
        .unwrap_or_else(|errors| panic!("fixture must validate: {errors:?}"));
    let sites = integer_operation_sites(&validated);
    assert_eq!(sites.len(), 9);
    let expected = [
        (
            Op::Add,
            [Some(W::Fixed(32)), Some(W::Fixed(32))],
            W::Fixed(64),
            P::Static,
        ),
        (
            Op::Add,
            [Some(W::Fixed(64)), Some(W::Fixed(64))],
            W::Fixed(128),
            P::Static,
        ),
        (
            Op::Mul,
            [Some(W::Fixed(128)), Some(W::Fixed(128))],
            W::Fixed(256),
            P::Static,
        ),
        (
            Op::Div,
            [Some(W::Fixed(128)), Some(W::Fixed(128))],
            W::Fixed(128),
            P::Static,
        ),
        (
            Op::Shl,
            [Some(W::Fixed(128)), Some(W::Fixed(32))],
            W::Fixed(128),
            P::Static,
        ),
        (
            Op::Add,
            [Some(W::Unbounded), Some(W::Unbounded)],
            W::Unbounded,
            P::Unbounded,
        ),
        (
            Op::Sub,
            [Some(W::Fixed(64)), Some(W::Unknown)],
            W::Fixed(64),
            P::Unknown,
        ),
    ];
    for (index, (site, (op, operands, result, precision))) in sites.iter().zip(expected).enumerate()
    {
        assert_eq!(site.operation, IntegerOperation::Binary(op));
        assert_eq!(site.operands, operands);
        assert_eq!(site.result, result);
        assert_eq!(site.precision, precision);
        assert_eq!(
            site.span,
            site_span(100 + u32::try_from(index).unwrap() * 10)
        );
        assert_eq!(site.block, MirBlockId(1));
        assert!(site.hot);
    }
    assert_eq!(
        sites[7].operation,
        IntegerOperation::Unary(crate::MirUnOp::BitNot)
    );
    assert_eq!(sites[7].operands, [Some(W::Fixed(32)), None]);
    assert_eq!(sites[7].result, W::Fixed(32));
    assert_eq!(sites[7].precision, P::Static);
    assert_eq!(sites[7].span, site_span(200));
    assert_eq!(sites[7].block, MirBlockId(2));
    assert!(!sites[7].hot);
    assert_eq!(sites[8].operation, IntegerOperation::Binary(Op::BitAnd));
    assert_eq!(sites[8].operands, [Some(W::Fixed(32)), Some(W::Fixed(32))]);
    assert_eq!(sites[8].precision, P::Static);
    assert!(!sites[8].hot);
    // The narrowing remains a separate conversion with its original summary.
    let conversions = cost_sites(&validated);
    assert_eq!(conversions.len(), 1);
    assert_eq!(conversions[0].span, site_span(300));
    assert!(!conversions[0].hot);
    assert_eq!(conversions[0].family, CostFamily::Cast);
    assert_eq!(conversions[0].tag, CostTag::Class(CostClass::C0));
    assert_eq!(
        cost_rollups(&conversions)[0].class_histogram,
        vec![(CostClass::C0, 1)]
    );
}
