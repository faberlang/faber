use super::*;
use crate::build::{BuildKind, BuildOptions, build_rust_emitter_package_with_options};
use crate::protocol::capabilities_json;
use faber_emitter_api::InProcessEmitter;
use radix_hir::{
    DefId, HirAnnotation, HirBlock, HirCallArg, HirEnum, HirExpression, HirExpressionKind,
    HirField, HirFunction, HirId, HirImport, HirImportItem, HirInterface, HirInterfaceMethod,
    HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirMatchArm, HirMethod, HirModule,
    HirParam, HirParamMode, HirPattern, HirPresentation, HirReceiver, HirStatement,
    HirStatementKind, HirStruct, HirTypeParam, HirTypeParamConstraint, HirVariant, HirVariantField,
};
use radix_hir_fhir::artifact::{
    DisplayTokensWire, EnumVariantSnapshot, FileExportSnapshot, FileInterfaceSnapshot,
    FunctionFactTableWire, FunctionProvenanceTableWire, InterfaceLibraryIdentityWire,
    KernelEligibilityWire, KernelRequirementsWire, ResolverSnapshot, SourceIdentity,
    StructFieldSnapshot, StructMethodSnapshot,
};
use radix_hir_fhir::emitter_package::{
    EmitterImport, EmitterModule, EmitterPackage, EmitterProvider,
};
use radix_hir_fhir::loaded::{
    LoadedProvider, LoadedProviderEntry, LoadedUnit, ProviderMetadata, UnitMetadata,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{
    CallablePosture, FieldModifier, GenericParamKind, MemberVisibility, Visibility,
};
use radix_types::{
    ContractRef, FuncSig, NumericWidth, ParamType, Primitive, SemanticParamMode, Type, TypeId,
    TypeTable,
};
use std::cell::Cell;
use std::collections::BTreeMap;

fn snap_field(name: Symbol, ty: TypeId, modifier: Option<FieldModifier>) -> StructFieldSnapshot {
    StructFieldSnapshot {
        name,
        ty,
        optional: false,
        required: true,
        modifier,
        visibility: MemberVisibility::Public,
        init: None,
    }
}

fn snap_method(def_id: DefId, name: Symbol, sig: FuncSig) -> StructMethodSnapshot {
    StructMethodSnapshot {
        def_id,
        name,
        surface_name: name,
        sig,
        visibility: MemberVisibility::Public,
        unavailable: Vec::new(),
    }
}

struct Ids {
    next_hir: Cell<u32>,
    next_def: Cell<u32>,
}

impl Ids {
    fn new(start: u32) -> Self {
        Self {
            next_hir: Cell::new(start),
            next_def: Cell::new(start),
        }
    }

    fn hir(&self) -> HirId {
        let id = self.next_hir.get();
        self.next_hir.set(id + 1);
        HirId(id)
    }

    fn def(&self) -> DefId {
        let id = self.next_def.get();
        self.next_def.set(id + 1);
        DefId(id)
    }
}

fn span() -> Span {
    Span::new(0, 1)
}

fn public_ann(interner: &mut Interner) -> Vec<HirAnnotation> {
    vec![HirAnnotation {
        family: interner.intern("public"),
        fields: Vec::new(),
        raw_args: Vec::new(),
        has_unpromoted_args: false,
        brace_authored: false,
        contract_id: None,
        span: span(),
    }]
}

fn empty_resolver() -> ResolverSnapshot {
    ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    }
}

fn make_unit(
    relative_path: &str,
    hir: HirModule,
    types: TypeTable,
    interner: Interner,
    resolver: ResolverSnapshot,
    provider_units: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedUnit {
    LoadedUnit {
        artifact: UnitMetadata {
            schema_version: radix_hir_fhir::SCHEMA_VERSION,
            shape_hash: 0,
            source_identity: SourceIdentity {
                content_hash: "0".repeat(64),
                relative_path: relative_path.to_owned(),
            },
            hir,
            presentation: HirPresentation::empty(),
            local_constant_facts: Vec::new(),
            cli_program: None,
            radix_lanes: Vec::new(),
            resolver,
            libraries: radix_hir::LibraryRegistry::default(),
            function_facts: FunctionFactTableWire {
                entries: Vec::new(),
                entry: None,
            },
            callable_discipline: Vec::new(),
            resolved_uses: Vec::new(),
            analysis_stamp: 0,
            gpu_builtins: Vec::new(),
            capability_provenance: FunctionProvenanceTableWire::default(),
            kernel_requirements: KernelRequirementsWire::default(),
            kernel_eligibility: KernelEligibilityWire::default(),
            display_tokens: DisplayTokensWire {
                true_: "true".to_owned(),
                false_: "false".to_owned(),
                none: "none".to_owned(),
                tuple: "tuple".to_owned(),
            },
            conversation_constructor: None,
            discard_binding_exprs: Vec::new(),
            deprecations: radix_hir::HirDeprecationTable::default(),
        },
        types,
        interner,
        tensor_edge_policies: radix_hir::TensorEdgePolicyTable::default(),
        shape_obligations: radix_hir::shape_obligations::ShapeObligationTable::default(),
        provider_units,
        failable_facts: radix_hir::FailableFacts::default(),
        cli_program: None,
        display_tokens: radix_runtime_contract::display_tokens::DisplayTokens {
            true_: "true".to_owned(),
            false_: "false".to_owned(),
            none: "none".to_owned(),
            tuple: "tuple".to_owned(),
        },
    }
}

fn unit_into_provider(unit: LoadedUnit) -> LoadedProvider {
    LoadedProvider {
        artifact: ProviderMetadata {
            conversation_constructor: unit.artifact.conversation_constructor,
            hir: unit.artifact.hir,
            resolver: unit.artifact.resolver,
        },
        types: unit.types,
        interner: unit.interner,
        tensor_edge_policies: unit.tensor_edge_policies,
        shape_obligations: unit.shape_obligations,
        radix_lanes: unit.artifact.radix_lanes,
        kernel_eligibility: unit.artifact.kernel_eligibility,
        nested: unit.provider_units,
        local_constant_facts: unit.artifact.local_constant_facts,
    }
}

fn expr(ids: &Ids, ty: Option<TypeId>, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: ids.hir(),
        ty,
        kind,
        span: span(),
    }
}

fn path_expr(ids: &Ids, def_id: DefId, ty: TypeId) -> HirExpression {
    expr(ids, Some(ty), HirExpressionKind::Path(def_id))
}

fn u32_lit(ids: &Ids, ty: TypeId, value: u64) -> HirExpression {
    expr(
        ids,
        Some(ty),
        HirExpressionKind::Literal(HirLiteral::Int(value)),
    )
}

fn field_expr(ids: &Ids, obj: HirExpression, field: Symbol, ty: TypeId) -> HirExpression {
    expr(
        ids,
        Some(ty),
        HirExpressionKind::Field(Box::new(obj), field),
    )
}

fn call_expr(
    ids: &Ids,
    callee: HirExpression,
    args: Vec<HirExpression>,
    ret_ty: TypeId,
) -> HirExpression {
    let call_args = args
        .into_iter()
        .map(|e| HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: e,
            span: span(),
        })
        .collect();
    expr(
        ids,
        Some(ret_ty),
        HirExpressionKind::Call(Box::new(callee), Vec::new(), call_args, None),
    )
}

fn method_call_expr(
    ids: &Ids,
    receiver: HirExpression,
    method: Symbol,
    args: Vec<HirExpression>,
    ret_ty: TypeId,
) -> HirExpression {
    let call_args = args
        .into_iter()
        .map(|e| HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: e,
            span: span(),
        })
        .collect();
    expr(
        ids,
        Some(ret_ty),
        HirExpressionKind::MethodCall(Box::new(receiver), method, Vec::new(), call_args, None),
    )
}

fn add_expr(ids: &Ids, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
    expr(
        ids,
        Some(ty),
        HirExpressionKind::Binary(radix_hir::HirBinOp::Add, Box::new(lhs), Box::new(rhs)),
    )
}

fn ret_stmt(ids: &Ids, value: HirExpression) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Return(Some(value)),
        span: span(),
    }
}

fn local_stmt(
    ids: &Ids,
    def_id: DefId,
    name: Symbol,
    ty: TypeId,
    init: Option<HirExpression>,
    mutable: bool,
) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init,
            mutable,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    }
}

fn param(def_id: DefId, name: Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id,
        name,
        ty,
        mode: HirParamMode::Owned,
        default: None,
        optional: false,
        sponte: false,
        span: span(),
    }
}

fn fn_sig(params: Vec<TypeId>, ret: TypeId) -> FuncSig {
    FuncSig {
        type_params: Vec::new(),
        params: params
            .into_iter()
            .map(|ty| ParamType {
                ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect(),
        ret,
        err: None,
        is_async: false,
        is_generator: false,
        is_pure: false,
        is_capturing: false,
        is_readonly: false,
        is_static: false,
    }
}

fn fn_sig_ty(types: &mut TypeTable, params: Vec<TypeId>, ret: TypeId) -> TypeId {
    types.function(fn_sig(params, ret))
}

#[allow(clippy::too_many_arguments)]
fn func_item(
    ids: &Ids,
    interner: &mut Interner,
    def_id: DefId,
    name: Symbol,
    type_params: Vec<HirTypeParam>,
    params: Vec<HirParam>,
    ret_ty: Option<TypeId>,
    stmts: Vec<HirStatement>,
    public: bool,
) -> HirItem {
    HirItem {
        annotations: if public {
            public_ann(interner)
        } else {
            Vec::new()
        },
        id: ids.hir(),
        def_id,
        kind: HirItemKind::Function(Box::new(HirFunction {
            cli_args: None,
            name,
            type_params,
            params,
            ret_ty,
            err_ty: None,
            body: Some(HirBlock::simple(stmts, None, span())),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })),
        span: span(),
    }
}

fn type_param(def_id: DefId, name: Symbol) -> HirTypeParam {
    HirTypeParam {
        def_id,
        kind: GenericParamKind::Type,
        name,
        span: span(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
        domain: None,
    }
}

fn build_norma_sink_provider() -> LoadedProvider {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ids = Ids::new(50);
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
    let sink_def = ids.def();
    let sink_name = interner.intern("Sink");
    let push_def = ids.def();
    let push_name = interner.intern("push");
    let val_def = ids.def();
    let val_name = interner.intern("v");
    let iface = HirItem {
        annotations: public_ann(&mut interner),
        id: ids.hir(),
        def_id: sink_def,
        kind: HirItemKind::Interface(HirInterface {
            name: sink_name,
            type_params: Vec::new(),
            sizes: Vec::new(),
            methods: vec![HirInterfaceMethod {
                def_id: push_def,
                availability: Vec::new(),
                name: push_name,
                params: vec![param(val_def, val_name, u32_ty)],
                ret_ty: Some(u32_ty),
                err_ty: None,
                posture: CallablePosture::SyncFinite,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                span: span(),
            }],
        }),
        span: span(),
    };
    let box_def = ids.def();
    let box_name = interner.intern("Bucket");
    let total_name = interner.intern("total");
    let push_method_def = ids.def();
    let push_self_val = ids.def();
    let struct_bucket = HirItem {
        annotations: public_ann(&mut interner),
        id: ids.hir(),
        def_id: box_def,
        kind: HirItemKind::Struct(HirStruct {
            name: box_name,
            type_params: Vec::new(),
            fields: vec![HirField {
                def_id: ids.def(),
                name: total_name,
                ty: u32_ty,
                modifier: Some(FieldModifier::Mut),
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            }],
            methods: vec![HirMethod {
                def_id: push_method_def,
                func: HirFunction {
                    cli_args: None,
                    name: push_name,
                    type_params: Vec::new(),
                    params: vec![param(push_self_val, val_name, u32_ty)],
                    ret_ty: Some(u32_ty),
                    err_ty: None,
                    body: Some(HirBlock::simple(
                        vec![ret_stmt(&ids, path_expr(&ids, push_self_val, u32_ty))],
                        None,
                        span(),
                    )),
                    posture: CallablePosture::SyncFinite,
                    is_async: false,
                    is_generator: false,
                    is_kernel: false,
                    is_arena: false,
                    test: None,
                    field_walk_template: false,
                    field_walk_instance: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                },
                annotations: Vec::new(),
                receiver: HirReceiver::MutRef,
                span: span(),
            }],
            implements: vec![ContractRef {
                contract: sink_def,
                args: Vec::new(),
            }],
        }),
        span: span(),
    };
    let hir = HirModule {
        items: vec![iface, struct_bucket],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    unit_into_provider(make_unit(
        "norma/sink.fab",
        hir,
        types,
        interner,
        empty_resolver(),
        BTreeMap::new(),
    ))
}

fn build_leaf_unit() -> LoadedUnit {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ids = Ids::new(100);
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));

    // Generic struct LeafBox<T> { val: T }
    let t_sym = interner.intern("T");
    let t_param_def = ids.def();
    let t_ty = types.intern(Type::Param(t_sym));
    let box_def = ids.def();
    let box_name = interner.intern("LeafBox");
    let val_sym = interner.intern("val");
    let struct_box = HirItem {
        annotations: public_ann(&mut interner),
        id: ids.hir(),
        def_id: box_def,
        kind: HirItemKind::Struct(HirStruct {
            name: box_name,
            type_params: vec![type_param(t_param_def, t_sym)],
            fields: vec![HirField {
                def_id: ids.def(),
                name: val_sym,
                ty: t_ty,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            }],
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    };

    // Enum/union LeafState { Ready { n: u32 }, Empty }
    let state_def = ids.def();
    let state_name = interner.intern("LeafState");
    let ready_def = ids.def();
    let ready_sym = interner.intern("Ready");
    let n_sym = interner.intern("n");
    let empty_def = ids.def();
    let empty_sym = interner.intern("Empty");
    let enum_state = HirItem {
        annotations: public_ann(&mut interner),
        id: ids.hir(),
        def_id: state_def,
        kind: HirItemKind::Enum(HirEnum {
            name: state_name,
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants: vec![
                HirVariant {
                    def_id: ready_def,
                    name: ready_sym,
                    fields: vec![HirVariantField {
                        name: n_sym,
                        ty: u32_ty,
                        span: span(),
                    }],
                    span: span(),
                },
                HirVariant {
                    def_id: empty_def,
                    name: empty_sym,
                    fields: Vec::new(),
                    span: span(),
                },
            ],
        }),
        span: span(),
    };

    // Interface Measurable { fn measure(self) -> u32 }
    let iface_def = ids.def();
    let iface_name = interner.intern("Measurable");
    let measure_def = ids.def();
    let measure_name = interner.intern("measure");
    let iface_measurable = HirItem {
        annotations: public_ann(&mut interner),
        id: ids.hir(),
        def_id: iface_def,
        kind: HirItemKind::Interface(HirInterface {
            name: iface_name,
            type_params: Vec::new(),
            sizes: Vec::new(),
            methods: vec![HirInterfaceMethod {
                def_id: measure_def,
                availability: Vec::new(),
                name: measure_name,
                params: Vec::new(),
                ret_ty: Some(u32_ty),
                err_ty: None,
                posture: CallablePosture::SyncFinite,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                span: span(),
            }],
        }),
        span: span(),
    };

    // Generic function leaf_id<T>(x: T) -> T
    let fn_def = ids.def();
    let fn_name = interner.intern("leaf_id");
    let ft_sym = interner.intern("T");
    let ft_def = ids.def();
    let ft_ty = types.intern(Type::Param(ft_sym));
    let px = ids.def();
    let x_sym = interner.intern("x");
    let fn_id = func_item(
        &ids,
        &mut interner,
        fn_def,
        fn_name,
        vec![type_param(ft_def, ft_sym)],
        vec![param(px, x_sym, ft_ty)],
        Some(ft_ty),
        vec![ret_stmt(&ids, path_expr(&ids, px, ft_ty))],
        true,
    );

    let hir = HirModule {
        items: vec![struct_box, enum_state, iface_measurable, fn_id],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    make_unit(
        "src/leaf.fab",
        hir,
        types,
        interner,
        empty_resolver(),
        BTreeMap::new(),
    )
}

fn build_left_unit(omit_local: bool) -> LoadedUnit {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ids = Ids::new(300);
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));

    let leaf_path = interner.intern("./leaf");
    let leaf_ns_def = ids.def();
    let leaf_ns_sym = interner.intern("leaf");
    let imp_leaf = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Import(HirImport {
            path: leaf_path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: leaf_ns_def,
                name: leaf_ns_sym,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    };

    let sink_path = interner.intern("norma:sink");
    let sink_ns_def = ids.def();
    let sink_ns_sym = interner.intern("sink");
    let imp_sink = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Import(HirImport {
            path: sink_path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: sink_ns_def,
                name: sink_ns_sym,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    };

    let box_def = ids.def();
    let box_name = interner.intern("LeafBox");
    let val_sym = interner.intern("val");
    let box_base_ty = types.intern(Type::Struct(box_def));
    let box_u32_ty = types.intern(Type::Applied(
        box_base_ty,
        vec![radix_types::AppliedArg::Type(u32_ty)],
    ));
    let measurable_def = ids.def();
    let measurable_name = interner.intern("Measurable");
    let measurable_ty = types.intern(Type::Interface(measurable_def));

    let bucket_def = ids.def();
    let bucket_name = interner.intern("Bucket");
    let total_sym = interner.intern("total");
    let bucket_ty = types.intern(Type::Struct(bucket_def));
    let sink_iface_def = ids.def();
    let sink_iface_name = interner.intern("Sink");
    let sink_iface_ty = types.intern(Type::Interface(sink_iface_def));
    let push_sym = interner.intern("push");

    // struct Gauge implet leaf.Measurable { reading: u32, fn measure() -> u32 }
    let gauge_def = ids.def();
    let gauge_name = interner.intern("Gauge");
    let reading_sym = interner.intern("reading");
    let measure_method_def = ids.def();
    let measure_sym = interner.intern("measure");
    let gauge_ty = types.intern(Type::Struct(gauge_def));
    let struct_gauge = HirItem {
        annotations: public_ann(&mut interner),
        id: ids.hir(),
        def_id: gauge_def,
        kind: HirItemKind::Struct(HirStruct {
            name: gauge_name,
            type_params: Vec::new(),
            fields: vec![HirField {
                def_id: ids.def(),
                name: reading_sym,
                ty: u32_ty,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: span(),
            }],
            methods: vec![HirMethod {
                def_id: measure_method_def,
                func: HirFunction {
                    cli_args: None,
                    name: measure_sym,
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret_ty: Some(u32_ty),
                    err_ty: None,
                    body: Some(HirBlock::simple(
                        vec![ret_stmt(
                            &ids,
                            field_expr(
                                &ids,
                                path_expr(&ids, gauge_def, gauge_ty),
                                reading_sym,
                                u32_ty,
                            ),
                        )],
                        None,
                        span(),
                    )),
                    posture: CallablePosture::SyncFinite,
                    is_async: false,
                    is_generator: false,
                    is_kernel: false,
                    is_arena: false,
                    test: None,
                    field_walk_template: false,
                    field_walk_instance: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                },
                annotations: Vec::new(),
                receiver: HirReceiver::Ref,
                span: span(),
            }],
            implements: vec![ContractRef {
                contract: measurable_def,
                args: Vec::new(),
            }],
        }),
        span: span(),
    };

    // fn make_box(n: u32) -> leaf.LeafBox<u32> { return LeafBox { val: n } }
    let make_box_def = ids.def();
    let make_box_name = interner.intern("make_box");
    let pn = ids.def();
    let n_sym = interner.intern("n");
    let fn_make_box = func_item(
        &ids,
        &mut interner,
        make_box_def,
        make_box_name,
        Vec::new(),
        vec![param(pn, n_sym, u32_ty)],
        Some(box_u32_ty),
        vec![ret_stmt(
            &ids,
            expr(
                &ids,
                Some(box_u32_ty),
                HirExpressionKind::Struct(box_def, vec![(val_sym, path_expr(&ids, pn, u32_ty))]),
            ),
        )],
        true,
    );

    // fn push_bucket(v: u32) -> u32 { mut b = Bucket { total: 0 }; return b.push(v) }
    let push_bucket_def = ids.def();
    let push_bucket_name = interner.intern("push_bucket");
    let pv = ids.def();
    let v_sym = interner.intern("v");
    let lb = ids.def();
    let b_sym = interner.intern("b");
    let fn_push_bucket = func_item(
        &ids,
        &mut interner,
        push_bucket_def,
        push_bucket_name,
        Vec::new(),
        vec![param(pv, v_sym, u32_ty)],
        Some(u32_ty),
        vec![
            local_stmt(
                &ids,
                lb,
                b_sym,
                bucket_ty,
                Some(expr(
                    &ids,
                    Some(bucket_ty),
                    HirExpressionKind::Struct(
                        bucket_def,
                        vec![(total_sym, u32_lit(&ids, u32_ty, 0))],
                    ),
                )),
                true,
            ),
            ret_stmt(
                &ids,
                method_call_expr(
                    &ids,
                    path_expr(&ids, lb, bucket_ty),
                    push_sym,
                    vec![path_expr(&ids, pv, u32_ty)],
                    u32_ty,
                ),
            ),
        ],
        true,
    );

    let mut resolver = empty_resolver();
    resolver.module_bindings.push((leaf_ns_def, leaf_ns_sym));
    resolver.module_bindings.push((sink_ns_def, sink_ns_sym));
    resolver.used_namespaces.push(leaf_ns_sym);
    resolver.used_namespaces.push(sink_ns_sym);
    resolver
        .namespace_exports
        .push((leaf_ns_sym, vec![box_name, measurable_name]));
    resolver
        .namespace_exports
        .push((sink_ns_sym, vec![bucket_name, sink_iface_name]));
    resolver.file_interfaces.push((
        leaf_ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![
                (
                    box_name,
                    FileExportSnapshot::Struct {
                        def_id: box_def,
                        ty: box_base_ty,
                        type_params: vec![interner.intern("T")],
                        fields: vec![snap_field(val_sym, u32_ty, None)],
                        methods: Vec::new(),
                        is_json: false,
                        implements: Vec::new(),
                    },
                ),
                (
                    measurable_name,
                    FileExportSnapshot::Type {
                        ty: measurable_ty,
                        def_id: Some(measurable_def),
                    },
                ),
            ],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));
    resolver.file_interfaces.push((
        sink_ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![
                (
                    bucket_name,
                    FileExportSnapshot::Struct {
                        def_id: bucket_def,
                        ty: bucket_ty,
                        type_params: Vec::new(),
                        fields: vec![snap_field(total_sym, u32_ty, Some(FieldModifier::Mut))],
                        methods: vec![snap_method(
                            ids.def(),
                            push_sym,
                            fn_sig(vec![u32_ty], u32_ty),
                        )],
                        is_json: false,
                        implements: vec![ContractRef {
                            contract: sink_iface_def,
                            args: Vec::new(),
                        }],
                    },
                ),
                (
                    sink_iface_name,
                    FileExportSnapshot::Type {
                        ty: sink_iface_ty,
                        def_id: Some(sink_iface_def),
                    },
                ),
            ],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "norma".to_owned(),
                package: None,
                module_path: vec!["sink".to_owned()],
            }),
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));

    let mut provider_units = BTreeMap::new();
    provider_units.insert(
        "norma:sink".to_owned(),
        LoadedProviderEntry::Unit(Box::new(build_norma_sink_provider())),
    );
    if !omit_local {
        provider_units.insert(
            "./leaf".to_owned(),
            LoadedProviderEntry::Unit(Box::new(unit_into_provider(build_leaf_unit()))),
        );
    }

    let hir = HirModule {
        items: vec![
            imp_leaf,
            imp_sink,
            struct_gauge,
            fn_make_box,
            fn_push_bucket,
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    make_unit(
        "src/left.fab",
        hir,
        types,
        interner,
        resolver,
        provider_units,
    )
}

fn build_right_unit(omit_local: bool) -> LoadedUnit {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ids = Ids::new(600);
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));

    // Selective import from "./leaf" { LeafState }
    let leaf_path = interner.intern("./leaf");
    let state_def = ids.def();
    let state_name = interner.intern("LeafState");
    let state_ty = types.intern(Type::Enum(state_def));
    let ready_def = ids.def();
    let ready_sym = interner.intern("Ready");
    let n_sym = interner.intern("n");
    let empty_def = ids.def();
    let empty_sym = interner.intern("Empty");

    let imp_leaf = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Import(HirImport {
            path: leaf_path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: state_def,
                name: state_name,
                alias: None,
            }],
            selective: true,
            target: None,
        }),
        span: span(),
    };

    // fn state_score(s: LeafState) -> u32
    let score_def = ids.def();
    let score_name = interner.intern("state_score");
    let ps = ids.def();
    let s_sym = interner.intern("s");
    let pat_n = ids.def();
    let fn_score = func_item(
        &ids,
        &mut interner,
        score_def,
        score_name,
        Vec::new(),
        vec![param(ps, s_sym, state_ty)],
        Some(u32_ty),
        vec![ret_stmt(
            &ids,
            expr(
                &ids,
                Some(u32_ty),
                HirExpressionKind::Match {
                    scrutinees: vec![path_expr(&ids, ps, state_ty)],
                    arms: vec![
                        HirMatchArm {
                            patterns: vec![HirPattern::Variant(
                                ready_def,
                                vec![HirPattern::Binding(pat_n, n_sym)],
                            )],
                            body: path_expr(&ids, pat_n, u32_ty),
                            span: span(),
                        },
                        HirMatchArm {
                            patterns: vec![HirPattern::Variant(empty_def, Vec::new())],
                            body: u32_lit(&ids, u32_ty, 0),
                            span: span(),
                        },
                    ],
                    exhaustive: true,
                },
            ),
        )],
        true,
    );

    let mut resolver = empty_resolver();
    resolver.module_bindings.push((state_def, leaf_path));
    resolver.used_namespaces.push(leaf_path);
    resolver
        .namespace_exports
        .push((leaf_path, vec![state_name]));
    resolver.file_interfaces.push((
        leaf_path,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![(
                state_name,
                FileExportSnapshot::Enum {
                    def_id: state_def,
                    ty: state_ty,
                    variants: vec![
                        EnumVariantSnapshot {
                            def_id: ready_def,
                            name: ready_sym,
                            fields: vec![snap_field(n_sym, u32_ty, None)],
                            payload_unresolved: false,
                        },
                        EnumVariantSnapshot {
                            def_id: empty_def,
                            name: empty_sym,
                            fields: Vec::new(),
                            payload_unresolved: false,
                        },
                    ],
                    shared_fields: Vec::new(),
                },
            )],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));

    let mut provider_units = BTreeMap::new();
    if !omit_local {
        provider_units.insert(
            "./leaf".to_owned(),
            LoadedProviderEntry::Unit(Box::new(unit_into_provider(build_leaf_unit()))),
        );
    }

    let hir = HirModule {
        items: vec![imp_leaf, fn_score],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    make_unit(
        "src/right.fab",
        hir,
        types,
        interner,
        resolver,
        provider_units,
    )
}

fn build_entry_unit(omit_local: bool) -> LoadedUnit {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ids = Ids::new(900);
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));

    let leaf_path = interner.intern("./leaf");
    let leaf_ns_def = ids.def();
    let leaf_ns_sym = interner.intern("leaf");
    let left_path = interner.intern("./left");
    let left_ns_def = ids.def();
    let left_ns_sym = interner.intern("left");
    let right_path = interner.intern("./right");
    let right_ns_def = ids.def();
    let right_ns_sym = interner.intern("right");

    let imp_leaf = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Import(HirImport {
            path: leaf_path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: leaf_ns_def,
                name: leaf_ns_sym,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    };
    let imp_left = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Import(HirImport {
            path: left_path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: left_ns_def,
                name: left_ns_sym,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    };
    let imp_right = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Import(HirImport {
            path: right_path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: right_ns_def,
                name: right_ns_sym,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    };

    let box_def = ids.def();
    let box_name = interner.intern("LeafBox");
    let val_sym = interner.intern("val");
    let box_base_ty = types.intern(Type::Struct(box_def));
    let box_u32_ty = types.intern(Type::Applied(
        box_base_ty,
        vec![radix_types::AppliedArg::Type(u32_ty)],
    ));
    let state_def = ids.def();
    let state_name = interner.intern("LeafState");
    let state_ty = types.intern(Type::Enum(state_def));
    let ready_def = ids.def();
    let ready_sym = interner.intern("Ready");
    let n_sym = interner.intern("n");
    let empty_def = ids.def();
    let empty_sym = interner.intern("Empty");
    let leaf_id_name = interner.intern("leaf_id");
    let leaf_id_ty = fn_sig_ty(&mut types, vec![u32_ty], u32_ty);

    let gauge_def = ids.def();
    let gauge_name = interner.intern("Gauge");
    let reading_sym = interner.intern("reading");
    let gauge_ty = types.intern(Type::Struct(gauge_def));
    let measure_sym = interner.intern("measure");
    let make_box_name = interner.intern("make_box");
    let make_box_ty = fn_sig_ty(&mut types, vec![u32_ty], box_u32_ty);
    let push_bucket_name = interner.intern("push_bucket");
    let push_bucket_ty = fn_sig_ty(&mut types, vec![u32_ty], u32_ty);
    let state_score_name = interner.intern("state_score");
    let state_score_ty = fn_sig_ty(&mut types, vec![state_ty], u32_ty);

    // fn compute() -> u32
    let compute_def = ids.def();
    let compute_name = interner.intern("compute");
    let lb = ids.def();
    let b_sym = interner.intern("b");
    let lg = ids.def();
    let g_sym = interner.intern("g");
    let ls = ids.def();
    let s_sym = interner.intern("s");

    let call_make_box = call_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, left_ns_def, make_box_ty),
            make_box_name,
            make_box_ty,
        ),
        vec![u32_lit(&ids, u32_ty, 10)],
        box_u32_ty,
    );
    let call_push_bucket = call_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, left_ns_def, push_bucket_ty),
            push_bucket_name,
            push_bucket_ty,
        ),
        vec![u32_lit(&ids, u32_ty, 7)],
        u32_ty,
    );
    let call_score = call_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, right_ns_def, state_score_ty),
            state_score_name,
            state_score_ty,
        ),
        vec![path_expr(&ids, ls, state_ty)],
        u32_ty,
    );
    let call_leaf_id = call_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, leaf_ns_def, leaf_id_ty),
            leaf_id_name,
            leaf_id_ty,
        ),
        vec![u32_lit(&ids, u32_ty, 5)],
        u32_ty,
    );

    let sum_1 = add_expr(
        &ids,
        field_expr(&ids, path_expr(&ids, lb, box_u32_ty), val_sym, u32_ty),
        method_call_expr(
            &ids,
            path_expr(&ids, lg, gauge_ty),
            measure_sym,
            Vec::new(),
            u32_ty,
        ),
        u32_ty,
    );
    let sum_2 = add_expr(&ids, sum_1, call_score, u32_ty);
    let sum_3 = add_expr(&ids, sum_2, call_push_bucket, u32_ty);
    let total = add_expr(&ids, sum_3, call_leaf_id, u32_ty);

    let fn_compute = func_item(
        &ids,
        &mut interner,
        compute_def,
        compute_name,
        Vec::new(),
        Vec::new(),
        Some(u32_ty),
        vec![
            local_stmt(&ids, lb, b_sym, box_u32_ty, Some(call_make_box), false),
            local_stmt(
                &ids,
                lg,
                g_sym,
                gauge_ty,
                Some(expr(
                    &ids,
                    Some(gauge_ty),
                    HirExpressionKind::Struct(
                        gauge_def,
                        vec![(reading_sym, u32_lit(&ids, u32_ty, 8))],
                    ),
                )),
                false,
            ),
            local_stmt(
                &ids,
                ls,
                s_sym,
                state_ty,
                Some(expr(
                    &ids,
                    Some(state_ty),
                    HirExpressionKind::Struct(ready_def, vec![(n_sym, u32_lit(&ids, u32_ty, 12))]),
                )),
                false,
            ),
            ret_stmt(&ids, total),
        ],
        true,
    );

    let entry_block = HirBlock::simple(
        vec![HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(call_expr(
                &ids,
                path_expr(&ids, compute_def, fn_sig_ty(&mut types, Vec::new(), u32_ty)),
                Vec::new(),
                u32_ty,
            )),
            span: span(),
        }],
        None,
        span(),
    );

    let mut resolver = empty_resolver();
    resolver.module_bindings.push((leaf_ns_def, leaf_ns_sym));
    resolver.module_bindings.push((left_ns_def, left_ns_sym));
    resolver.module_bindings.push((right_ns_def, right_ns_sym));
    resolver.used_namespaces.push(leaf_ns_sym);
    resolver.used_namespaces.push(left_ns_sym);
    resolver.used_namespaces.push(right_ns_sym);
    resolver.namespace_exports.push((
        leaf_ns_sym,
        vec![box_name, state_name, ready_sym, empty_sym, leaf_id_name],
    ));
    resolver.namespace_exports.push((
        left_ns_sym,
        vec![gauge_name, make_box_name, push_bucket_name],
    ));
    resolver
        .namespace_exports
        .push((right_ns_sym, vec![state_score_name]));
    resolver.file_interfaces.push((
        leaf_ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![
                (
                    box_name,
                    FileExportSnapshot::Struct {
                        def_id: box_def,
                        ty: box_base_ty,
                        type_params: vec![interner.intern("T")],
                        fields: vec![snap_field(val_sym, u32_ty, None)],
                        methods: Vec::new(),
                        is_json: false,
                        implements: Vec::new(),
                    },
                ),
                (
                    state_name,
                    FileExportSnapshot::Enum {
                        def_id: state_def,
                        ty: state_ty,
                        variants: vec![
                            EnumVariantSnapshot {
                                def_id: ready_def,
                                name: ready_sym,
                                fields: vec![snap_field(n_sym, u32_ty, None)],
                                payload_unresolved: false,
                            },
                            EnumVariantSnapshot {
                                def_id: empty_def,
                                name: empty_sym,
                                fields: Vec::new(),
                                payload_unresolved: false,
                            },
                        ],
                        shared_fields: Vec::new(),
                    },
                ),
                (
                    leaf_id_name,
                    FileExportSnapshot::Function(fn_sig(vec![u32_ty], u32_ty)),
                ),
            ],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));
    resolver.file_interfaces.push((
        left_ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![
                (
                    gauge_name,
                    FileExportSnapshot::Struct {
                        def_id: gauge_def,
                        ty: gauge_ty,
                        type_params: Vec::new(),
                        fields: vec![snap_field(reading_sym, u32_ty, None)],
                        methods: vec![snap_method(
                            ids.def(),
                            measure_sym,
                            fn_sig(Vec::new(), u32_ty),
                        )],
                        is_json: false,
                        implements: Vec::new(),
                    },
                ),
                (
                    make_box_name,
                    FileExportSnapshot::Function(fn_sig(vec![u32_ty], box_u32_ty)),
                ),
                (
                    push_bucket_name,
                    FileExportSnapshot::Function(fn_sig(vec![u32_ty], u32_ty)),
                ),
            ],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));
    resolver.file_interfaces.push((
        right_ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![(
                state_score_name,
                FileExportSnapshot::Function(fn_sig(vec![state_ty], u32_ty)),
            )],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));

    let mut provider_units = BTreeMap::new();
    if !omit_local {
        provider_units.insert(
            "./leaf".to_owned(),
            LoadedProviderEntry::Unit(Box::new(unit_into_provider(build_leaf_unit()))),
        );
        provider_units.insert(
            "./left".to_owned(),
            LoadedProviderEntry::Unit(Box::new(unit_into_provider(build_left_unit(false)))),
        );
        provider_units.insert(
            "./right".to_owned(),
            LoadedProviderEntry::Unit(Box::new(unit_into_provider(build_right_unit(false)))),
        );
    }

    let hir = HirModule {
        items: vec![imp_leaf, imp_left, imp_right, fn_compute],
        entry: Some(entry_block),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    make_unit(
        "src/entry.fab",
        hir,
        types,
        interner,
        resolver,
        provider_units,
    )
}

fn build_diamond_package(omit_local: bool) -> (EmitterPackage, Vec<LoadedUnit>) {
    let package = EmitterPackage {
        version: 1,
        manifest: Some("[package]\nname = \"diamond_pkg\"\nversion = \"0.1.0\"\n".to_owned()),
        entry: Some("src/entry.fab".to_owned()),
        modules: vec![
            EmitterModule {
                source: "src/leaf.fab".to_owned(),
                segments: vec!["leaf".to_owned()],
                document: "leaf.fab".to_owned(),
                imports: Vec::new(),
                providers: Vec::new(),
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/left.fab".to_owned(),
                segments: vec!["left".to_owned()],
                document: "left.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "leaf".to_owned(),
                    source: "src/leaf.fab".to_owned(),
                }],
                providers: vec![EmitterProvider {
                    binding: "sink".to_owned(),
                    selective: false,
                    provider: "norma".to_owned(),
                    module: vec!["sink".to_owned()],
                    visibility: "private".to_owned(),
                }],
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/right.fab".to_owned(),
                segments: vec!["right".to_owned()],
                document: "right.fab".to_owned(),
                imports: vec![EmitterImport {
                    binding: "./leaf".to_owned(),
                    source: "src/leaf.fab".to_owned(),
                }],
                providers: Vec::new(),
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
            EmitterModule {
                source: "src/entry.fab".to_owned(),
                segments: vec!["entry".to_owned()],
                document: "entry.fab".to_owned(),
                imports: vec![
                    EmitterImport {
                        binding: "leaf".to_owned(),
                        source: "src/leaf.fab".to_owned(),
                    },
                    EmitterImport {
                        binding: "left".to_owned(),
                        source: "src/left.fab".to_owned(),
                    },
                    EmitterImport {
                        binding: "right".to_owned(),
                        source: "src/right.fab".to_owned(),
                    },
                ],
                providers: Vec::new(),
                module_digest: None,
                kind: "module".to_owned(),
                owner: None,
                unit_id: None,
            },
        ],
        device: None,
        test_focus: None,
    };
    let units = vec![
        build_leaf_unit(),
        build_left_unit(omit_local),
        build_right_unit(omit_local),
        build_entry_unit(omit_local),
    ];
    (package, units)
}

#[test]
fn capabilities_advertise_package_omit_local_providers() {
    let direct: serde_json::Value =
        serde_json::from_str(&capabilities_json()).expect("valid capabilities JSON");
    assert_eq!(direct["package_omit_local_providers"], true);

    let plugin_json = crate::PLUGIN
        .capabilities_json()
        .expect("plugin capabilities JSON");
    let plugin: serde_json::Value =
        serde_json::from_str(&plugin_json).expect("valid plugin capabilities JSON");
    assert_eq!(plugin["package_omit_local_providers"], true);
}

#[test]
fn omitted_local_providers_match_full_carriage_byte_for_byte() {
    let (full_pkg, full_units) = build_diamond_package(false);
    let (omitted_pkg, omitted_units) = build_diamond_package(true);

    assert!(omitted_units[1].provider_units.contains_key("norma:sink"));
    assert!(!omitted_units[1].provider_units.contains_key("./leaf"));
    assert!(omitted_units[2].provider_units.is_empty());
    assert!(omitted_units[3].provider_units.is_empty());

    let full_inline =
        emit_emitter_package(&full_pkg, full_units, &EmitOptions::default()).expect("full inline");
    let omitted_inline = emit_emitter_package(&omitted_pkg, omitted_units, &EmitOptions::default())
        .expect("omitted inline");
    assert_eq!(omitted_inline.code, full_inline.code);
    assert!(
        omitted_inline
            .code
            .contains("impl crate::leaf::Measurable for Gauge"),
        "{}",
        omitted_inline.code
    );
    assert!(
        omitted_inline.code.contains("pub struct LeafBox<T>"),
        "{}",
        omitted_inline.code
    );
    assert!(
        omitted_inline.code.contains("pub enum LeafState"),
        "{}",
        omitted_inline.code
    );
    assert!(
        omitted_inline.code.contains("pub mod sink {"),
        "{}",
        omitted_inline.code
    );

    let (full_pkg, full_units) = build_diamond_package(false);
    let (omitted_pkg, omitted_units) = build_diamond_package(true);
    let full_boot = emit_bootstrap_package(&full_pkg, full_units, &EmitOptions::default())
        .expect("full bootstrap");
    let omitted_boot = emit_bootstrap_package(&omitted_pkg, omitted_units, &EmitOptions::default())
        .expect("omitted bootstrap");
    assert_eq!(omitted_boot.code, full_boot.code);
    assert!(
        omitted_boot
            .code
            .contains("pub use faber_gen_norma::sink::*;"),
        "{}",
        omitted_boot.code
    );

    let build_runtime_free_pkg = |omit_local: bool| -> (EmitterPackage, Vec<LoadedUnit>) {
        let mut leaf_interner = Interner::new();
        let mut leaf_types = TypeTable::new();
        let leaf_ids = Ids::new(900);
        let u32_ty = leaf_types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
        let iface_def = leaf_ids.def();
        let iface_name = leaf_interner.intern("Measurable");
        let measure_def = leaf_ids.def();
        let measure_name = leaf_interner.intern("measure");
        let iface_measurable = HirItem {
            annotations: public_ann(&mut leaf_interner),
            id: leaf_ids.hir(),
            def_id: iface_def,
            kind: HirItemKind::Interface(HirInterface {
                name: iface_name,
                type_params: Vec::new(),
                sizes: Vec::new(),
                methods: vec![HirInterfaceMethod {
                    def_id: measure_def,
                    availability: Vec::new(),
                    name: measure_name,
                    params: Vec::new(),
                    ret_ty: Some(u32_ty),
                    err_ty: None,
                    posture: CallablePosture::SyncFinite,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                    span: span(),
                }],
            }),
            span: span(),
        };
        let fn_def = leaf_ids.def();
        let fn_name = leaf_interner.intern("leaf_id");
        let t_sym = leaf_interner.intern("T");
        let t_def = leaf_ids.def();
        let t_ty = leaf_types.intern(Type::Param(t_sym));
        let px = leaf_ids.def();
        let x_sym = leaf_interner.intern("x");
        let fn_id = func_item(
            &leaf_ids,
            &mut leaf_interner,
            fn_def,
            fn_name,
            vec![type_param(t_def, t_sym)],
            vec![param(px, x_sym, t_ty)],
            Some(t_ty),
            vec![ret_stmt(&leaf_ids, path_expr(&leaf_ids, px, t_ty))],
            true,
        );
        let leaf_unit = || {
            make_unit(
                "src/leaf_fn.fab",
                HirModule {
                    items: vec![iface_measurable.clone(), fn_id.clone()],
                    entry: None,
                    entry_annotations: Vec::new(),
                    entry_args_name: None,
                    entry_is_async: false,
                },
                leaf_types.clone(),
                leaf_interner.clone(),
                empty_resolver(),
                BTreeMap::new(),
            )
        };

        let mut caller_interner = Interner::new();
        let mut caller_types = TypeTable::new();
        let caller_ids = Ids::new(950);
        let c_u32_ty = caller_types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
        let leaf_path = caller_interner.intern("./leaf_fn");
        let leaf_ns_def = caller_ids.def();
        let leaf_ns_sym = caller_interner.intern("leaf");
        let imp_leaf = HirItem {
            annotations: Vec::new(),
            id: caller_ids.hir(),
            def_id: caller_ids.def(),
            kind: HirItemKind::Import(HirImport {
                path: leaf_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: leaf_ns_def,
                    name: leaf_ns_sym,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        };
        let leaf_id_name = caller_interner.intern("leaf_id");
        let leaf_id_ty = fn_sig_ty(&mut caller_types, vec![c_u32_ty], c_u32_ty);
        let wrap_def = caller_ids.def();
        let wrap_name = caller_interner.intern("wrap");
        let pv = caller_ids.def();
        let v_sym = caller_interner.intern("v");
        let fn_wrap = func_item(
            &caller_ids,
            &mut caller_interner,
            wrap_def,
            wrap_name,
            Vec::new(),
            vec![param(pv, v_sym, c_u32_ty)],
            Some(c_u32_ty),
            vec![ret_stmt(
                &caller_ids,
                call_expr(
                    &caller_ids,
                    field_expr(
                        &caller_ids,
                        path_expr(&caller_ids, leaf_ns_def, leaf_id_ty),
                        leaf_id_name,
                        leaf_id_ty,
                    ),
                    vec![path_expr(&caller_ids, pv, c_u32_ty)],
                    c_u32_ty,
                ),
            )],
            true,
        );
        let mut caller_resolver = empty_resolver();
        caller_resolver
            .module_bindings
            .push((leaf_ns_def, leaf_path));
        caller_resolver.used_namespaces.push(leaf_path);
        caller_resolver
            .namespace_exports
            .push((leaf_path, vec![leaf_id_name]));
        caller_resolver.file_interfaces.push((
            leaf_path,
            FileInterfaceSnapshot {
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: vec![(
                    leaf_id_name,
                    FileExportSnapshot::Function(fn_sig(vec![c_u32_ty], c_u32_ty)),
                )],
                unavailable: Vec::new(),
                const_values: Vec::new(),
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
            },
        ));
        let mut provider_units = BTreeMap::new();
        if !omit_local {
            provider_units.insert(
                "./leaf_fn".to_owned(),
                LoadedProviderEntry::Unit(Box::new(unit_into_provider(leaf_unit()))),
            );
        }
        let caller_unit = make_unit(
            "src/caller.fab",
            HirModule {
                items: vec![imp_leaf, fn_wrap],
                entry: None,
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            },
            caller_types,
            caller_interner,
            caller_resolver,
            provider_units,
        );

        let pkg = EmitterPackage {
            version: 1,
            manifest: Some(
                "[package]\nname = \"diamond_lib\"\nversion = \"0.1.0\"\n[build]\nkind = \"lib\"\n"
                    .to_owned(),
            ),
            entry: None,
            modules: vec![
                EmitterModule {
                    source: "src/leaf_fn.fab".to_owned(),
                    segments: vec!["leaf_fn".to_owned()],
                    document: "leaf_fn.fab".to_owned(),
                    imports: Vec::new(),
                    providers: Vec::new(),
                    module_digest: None,
                    kind: "module".to_owned(),
                    owner: None,
                    unit_id: None,
                },
                EmitterModule {
                    source: "src/caller.fab".to_owned(),
                    segments: vec!["caller".to_owned()],
                    document: "caller.fab".to_owned(),
                    imports: vec![EmitterImport {
                        binding: "./leaf_fn".to_owned(),
                        source: "src/leaf_fn.fab".to_owned(),
                    }],
                    providers: Vec::new(),
                    module_digest: None,
                    kind: "module".to_owned(),
                    owner: None,
                    unit_id: None,
                },
            ],
            device: None,
            test_focus: None,
        };
        (pkg, vec![leaf_unit(), caller_unit])
    };
    let (full_pkg, full_units) = build_runtime_free_pkg(false);
    let (omitted_pkg, omitted_units) = build_runtime_free_pkg(true);
    let full_built =
        build_rust_emitter_package_with_options(&full_pkg, full_units, &BuildOptions::default())
            .expect("full build");
    let omitted_built = build_rust_emitter_package_with_options(
        &omitted_pkg,
        omitted_units,
        &BuildOptions::default(),
    )
    .expect("omitted build");
    assert_eq!(omitted_built.kind, BuildKind::Library);
    assert_eq!(omitted_built.code, full_built.code);
    assert!(!omitted_built.bytes.is_empty());
}

fn find_faber_bin() -> Option<std::path::PathBuf> {
    if let Ok(path) = std::env::var("FABER") {
        let p = std::path::PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = std::path::PathBuf::from(home).join(".faber/bin/faber");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn strip_local_providers(units: &mut [LoadedUnit]) {
    for unit in units {
        unit.provider_units
            .retain(|key, _| key.starts_with("norma:") || key.starts_with("faber:"));
    }
}

#[test]
fn live_faber_package_omitted_local_providers_match_full_carriage() {
    let Some(faber) = find_faber_bin() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    std::fs::create_dir_all(root.join("src/sub")).expect("create src/sub");
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"diamond_live\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\
         [paths]\nsource = \"src\"\nentry = \"src/main.fab\"\n\
         [build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write faber.toml");
    std::fs::write(
        root.join("src/sub/leaf.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n\
         @ public\ninterface Measured { fn measure() → signed }\n\
         @ public\nclass Boxed<T> { let T value }\n\
         @ public\nunion State { Ready { signed n }, Empty }\n\
         @ public\nfn make_ready(signed n) → State { return variant Ready { n ← n } }\n\
         @ public\nfn identity<T>(T x) → T { return x }\n",
    )
    .expect("write leaf.fab");
    std::fs::write(
        root.join("src/left.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n\
         import from \"./sub/leaf\" let leaf\n\
         import from \"./sub/leaf\" let { Measured }\n\
         import from \"norma:sink\" let snk\n\
         @ public\nclass Gauge implements Measured {\n\
           let signed reading\n\
           fn measure() → signed { return self.reading }\n\
         }\n\
         @ public\nfn make_box_val(signed n) → signed {\n\
           let leaf.Boxed<signed> b ← leaf.Boxed { value ← n }\n\
           return b.value\n\
         }\n\
         @ public\nfn sink_item(signed v) → signed {\n\
           let snk.Collector c ← snk.Collector { received = [] }\n\
           do { c.sink(\"ok\") } catch err {}\n\
           return v\n\
         }\n",
    )
    .expect("write left.fab");
    std::fs::write(
        root.join("src/right.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n\
         import from \"./sub/leaf\" let leaf\n\
         @ public\nfn score(signed n) → signed {\n\
           let leaf.State s ← leaf.make_ready(n)\n\
           return leaf.identity(n)\n\
         }\n",
    )
    .expect("write right.fab");
    std::fs::write(
        root.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n+++ faber\n\
         import from \"./sub/leaf\" let leaf\n\
         import from \"./left\" let left\n\
         import from \"./right\" let right\n\
         import from \"norma:console\"\n\
         main {\n\
           let _ g ← left.Gauge { reading ← 8 }\n\
           let signed total ← left.make_box_val(10) + g.measure() + right.score(12) + left.sink_item(7) + leaf.identity(5)\n\
           console.out ⇇ \"§\\n\"(total)\n\
         }\n",
    )
    .expect("write main.fab");

    let transport = root.join("transport");
    std::fs::create_dir_all(&transport).expect("create transport");
    let sources = [
        ("src/sub/leaf.fab", "leaf.fab"),
        ("src/left.fab", "left.fab"),
        ("src/right.fab", "right.fab"),
        ("src/main.fab", "main.fab"),
    ];
    for (src_rel, doc_name) in sources {
        let output = std::process::Command::new(&faber)
            .args(["emit", "--target", "hir"])
            .arg(root.join(src_rel))
            .output()
            .expect("emit hir");
        assert!(
            output.status.success(),
            "hir emit failed for {src_rel}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let hir = String::from_utf8(output.stdout).expect("utf-8 hir");
        let body = crate::document::select_hir_section(&hir).expect("hir section");
        std::fs::write(transport.join(doc_name), format!("+++ sexp hir\n{body}"))
            .expect("write transport doc");
    }

    let package_json = serde_json::json!({
        "version": 1,
        "manifest": "[package]\nname = \"diamond_live\"\nversion = \"0.1.0\"\n",
        "entry": "src/main.fab",
        "modules": [
            {"source": "src/sub/leaf.fab", "segments": ["sub", "leaf"], "document": "leaf.fab", "imports": [], "providers": []},
            {"source": "src/left.fab", "segments": ["left"], "document": "left.fab",
             "imports": [{"binding": "leaf", "source": "src/sub/leaf.fab"}, {"binding": "./sub/leaf", "source": "src/sub/leaf.fab"}],
             "providers": [{"binding": "snk", "selective": false, "provider": "norma", "module": ["sink"], "visibility": "private"}]},
            {"source": "src/right.fab", "segments": ["right"], "document": "right.fab",
             "imports": [{"binding": "leaf", "source": "src/sub/leaf.fab"}], "providers": []},
            {"source": "src/main.fab", "segments": ["main"], "document": "main.fab",
             "imports": [{"binding": "leaf", "source": "src/sub/leaf.fab"}, {"binding": "left", "source": "src/left.fab"}, {"binding": "right", "source": "src/right.fab"}],
             "providers": [{"binding": "console", "selective": false, "provider": "norma", "module": ["console"], "visibility": "private"}]}
        ],
        "device": null
    });
    std::fs::write(
        transport.join("package.json"),
        serde_json::to_vec(&package_json).expect("serialize package.json"),
    )
    .expect("write package.json");

    let (pkg_full, full_units) = load_rust_package_dir(&transport).expect("load full");
    let (pkg_omit, mut omitted_units) = load_rust_package_dir(&transport).expect("load omitted");
    strip_local_providers(&mut omitted_units);

    let full_inline =
        emit_emitter_package(&pkg_full, full_units, &EmitOptions::default()).expect("full inline");
    let omitted_inline = emit_emitter_package(&pkg_omit, omitted_units, &EmitOptions::default())
        .expect("omitted inline");
    assert_eq!(omitted_inline.code, full_inline.code);

    let (pkg_full, full_units) = load_rust_package_dir(&transport).expect("load full");
    let (pkg_omit, mut omitted_units) = load_rust_package_dir(&transport).expect("load omitted");
    strip_local_providers(&mut omitted_units);

    let full_boot =
        emit_bootstrap_package(&pkg_full, full_units, &EmitOptions::default()).expect("full boot");
    let omitted_boot = emit_bootstrap_package(&pkg_omit, omitted_units, &EmitOptions::default())
        .expect("omitted boot");
    assert_eq!(omitted_boot.code, full_boot.code);
}

#[test]
fn nested_sink_provider_registers_mut_self_methods() {
    let mut unit = build_left_unit(true);
    let sink = unit.provider_units.remove("norma:sink").unwrap();
    let mut parent = unit_into_provider(build_leaf_unit());
    parent.nested.insert("faber:sink".to_owned(), sink);
    unit.provider_units.insert(
        "parent".to_owned(),
        LoadedProviderEntry::Unit(Box::new(parent)),
    );
    let bucket = unit.interner.lookup("Bucket").unwrap();
    let def = unit
        .artifact
        .resolver
        .file_interfaces
        .iter()
        .flat_map(|(_, iface)| &iface.exports)
        .find_map(|(name, export)| match export {
            FileExportSnapshot::Struct { def_id, .. } if *name == bucket => Some(*def_id),
            _ => None,
        })
        .unwrap();
    let info = crate::loaded_adapter::file_namespaces(
        &unit.artifact.resolver,
        &unit.interner,
        &unit.artifact.hir,
        &unit.provider_units,
        &mut unit.types,
    );
    assert!(
        info.mut_self_method_defs
            .contains(&(def, "push".to_owned()))
    );
}

#[test]
fn carried_provider_lookup_rejects_ambiguous_nested_matches() {
    let mut parent = unit_into_provider(build_leaf_unit());
    parent.nested.insert(
        "provider:target".into(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(build_leaf_unit()))),
    );
    let mut units = BTreeMap::new();
    units.insert("parent".into(), LoadedProviderEntry::Unit(Box::new(parent)));
    let keys = vec!["provider:target".to_owned()];
    assert!(find_carried_provider_by_keys(&units, &keys).is_some());
    units.insert(
        "provider:target".into(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(build_leaf_unit()))),
    );
    assert!(find_carried_provider_by_keys(&units, &keys).is_none());
}
