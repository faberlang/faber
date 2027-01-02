//! Cold-vs-warm portable HIR serialization and specialization tests for `SpaceOptUnitFact` (#3080).
//!
//! Constructs `AnalyzedModule` arenas directly in Rust (no embedded Faber source strings or
//! temporary `.fab` files) and exercises `from_analyzed` -> `encode_sexp` -> `load_hir_sexp` and
//! `reconstruct_unit_space_domains_with_providers`.

use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirConst, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral, HirParam, HirParamMode,
    HirPresentation, HirReductionOp, HirSpaceAxis, HirSpaceConstraint, HirSpaceDecl, HirSpaceExpr,
    HirSpaceExprKind, HirStatement, HirStatementKind, HirStatic, HirTypeParam, LibraryRegistry,
    TensorEdgePolicyTable,
};
use radix_hir_fhir::{encode_sexp, validate_hir_artifact};
use radix_mir_lower::lower::space_opt_facts::{
    SpaceExtremumDecline, SpaceExtremumOp, SpaceOptFactOutcome, SpaceOptUnitFact,
    collect_unit_space_opt_facts,
};
use radix_module::driver::{
    AnalyzedModule, CarriedProviderUnit, GraphicsSourceFacts, ProviderUnit, ProviderUnitView,
};
use radix_module::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceGenericParam, InterfaceLibraryIdentity,
    InterfaceSpaceAxis, InterfaceSpaceExport, snapshot_interface_type_with_identity,
    snapshot_space_domain_with_identity,
};
use radix_module::hir::artifact::{load_hir_sexp, reconstruct_unit_space_domains_with_providers};
use radix_module::hir::serialize::from_analyzed;
use radix_module::lexer::{Interner, Span, Symbol as LexSymbol};
use radix_module::semantic::passes::kernel_eligibility::{
    EligibilityReason, EligibilityStatus, FunctionEligibility, KernelEligibilityReport,
};
use radix_module::semantic::{
    AnalysisStamp, AnnotationContractMetadata, FunctionFactTable, FunctionProvenanceTable,
    QualifiedIdentityTable, RadixLaneMetadata, ResolvedUseIndex, Resolver, Symbol, SymbolKind,
};
use radix_module::syntax::{
    CallablePosture, GenericParamKind, SpaceConstraintPolarity, Visibility,
};
use radix_types::{
    AppliedArg, IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
    SpaceDomainSpec, SpacePredicateBinOp, SpacePredicateExpr, SpaceRef, TypeId, TypeTable,
};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy)]
struct PatchFixtureConfig {
    small_extents: [u64; 2],
    large_extents: [u64; 2],
    helper_reads_b: bool,
    small_extra_shift: bool,
    b_before_a: bool,
    bias_literal: u64,
    include_runtime_param: bool,
}

impl Default for PatchFixtureConfig {
    fn default() -> Self {
        Self {
            small_extents: [4, 4],
            large_extents: [8, 8],
            helper_reads_b: false,
            small_extra_shift: false,
            b_before_a: false,
            bias_literal: 7,
            include_runtime_param: false,
        }
    }
}

struct IdGen {
    next_hir: Cell<u32>,
}

impl IdGen {
    fn new() -> Self {
        Self {
            next_hir: Cell::new(1),
        }
    }

    fn hir_id(&self) -> HirId {
        let id = self.next_hir.get();
        self.next_hir.set(id + 1);
        HirId(id)
    }

    fn expr(&self, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
        HirExpression {
            id: self.hir_id(),
            kind,
            ty,
            span: Span::default(),
        }
    }

    fn int_lit(&self, value: u64, int_ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Literal(HirLiteral::Int(value)),
            Some(int_ty),
        )
    }

    fn path(&self, def_id: DefId, ty: Option<TypeId>) -> HirExpression {
        self.expr(HirExpressionKind::Path(def_id), ty)
    }

    fn bin(
        &self,
        op: HirBinOp,
        lhs: HirExpression,
        rhs: HirExpression,
        ty: TypeId,
    ) -> HirExpression {
        self.expr(
            HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
            Some(ty),
        )
    }
}

fn build_patch_provider(
    config: PatchFixtureConfig,
) -> (ProviderUnit, InterfaceLibraryIdentity, FileInterface) {
    let mut interner = Interner::new();
    let patch_sym = interner.intern("Patch");
    let param_a_sym = interner.intern("A");
    let param_b_sym = interner.intern("B");
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");

    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);

    let mut resolver = Resolver::new();
    let patch_def = resolver.fresh_def_id();
    let patch_space_ty = types.space(patch_def);
    resolver
        .define(Symbol {
            def_id: patch_def,
            name: patch_sym,
            kind: SymbolKind::Space,
            ty: Some(patch_space_ty),
            mutable: false,
            span: Span::default(),
        })
        .expect("define provider Patch space");

    let param_a_def = resolver.fresh_def_id();
    resolver.register_unbound_symbol(Symbol {
        def_id: param_a_def,
        name: param_a_sym,
        kind: SymbolKind::IndexParam,
        ty: Some(int_ty),
        mutable: false,
        span: Span::default(),
    });
    let param_b_def = resolver.fresh_def_id();
    resolver.register_unbound_symbol(Symbol {
        def_id: param_b_def,
        name: param_b_sym,
        kind: SymbolKind::IndexParam,
        ty: Some(int_ty),
        mutable: false,
        span: Span::default(),
    });

    let ordered_axes = if config.b_before_a {
        [
            (b_sym, param_b_def, param_b_sym),
            (a_sym, param_a_def, param_a_sym),
        ]
    } else {
        [
            (a_sym, param_a_def, param_a_sym),
            (b_sym, param_b_def, param_b_sym),
        ]
    };

    let mut axis_defs = Vec::with_capacity(2);
    let mut axis_specs = Vec::with_capacity(2);
    let mut hir_axes = Vec::with_capacity(2);
    let mut axis_lookup = FxHashMap::default();
    let ids = IdGen::new();

    for (order_usize, &(axis_sym, param_def, param_sym)) in ordered_axes.iter().enumerate() {
        let order = u32::try_from(order_usize).expect("axis order fits u32");
        let axis_def = resolver
            .define_space_axis(patch_def, axis_sym, Span::default())
            .expect("define provider axis");
        axis_defs.push((axis_sym, axis_def));
        axis_lookup.insert(axis_sym, axis_def);

        let extent = types.intern_index(IndexExpr::Param(param_sym));
        axis_specs.push(SpaceAxisSpec {
            def_id: axis_def,
            origin: None,
            name: axis_sym,
            order,
            ty: int_ty,
            domain: SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(0),
                end: SpaceAxisValue::SizeExpr(extent),
                inclusive: false,
                step: 1,
            },
            extent,
            requires_runtime_uniqueness_check: false,
        });

        let domain_expr = ids.expr(
            HirExpressionKind::Range {
                kind: radix_hir::HirRangeKind::Exclusive,
                start: Box::new(ids.int_lit(0, int_ty)),
                end: Box::new(ids.path(param_def, Some(int_ty))),
                step: None,
                implied_start: false,
                descending: false,
                step_fact: radix_hir::HirRangeStepFact::Absent,
            },
            Some(int_ty),
        );
        hir_axes.push(HirSpaceAxis {
            def_id: axis_def,
            name: axis_sym,
            ty: int_ty,
            domain: domain_expr,
            annotations: Vec::new(),
            order,
            span: Span::default(),
        });
    }

    let (a_order, a_def, b_order, b_def) = if config.b_before_a {
        (1u32, axis_defs[1].1, 0u32, axis_defs[0].1)
    } else {
        (0u32, axis_defs[0].1, 1u32, axis_defs[1].1)
    };

    let spec_predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Lt,
        lhs: Box::new(SpacePredicateExpr::Axis(a_order)),
        rhs: Box::new(SpacePredicateExpr::Axis(b_order)),
    };
    let type_param_names = ordered_axes.iter().map(|&(_, _, psym)| psym).collect();
    let patch_spec = SpaceDomainSpec {
        space_def_id: patch_def,
        type_param_names,
        axes: axis_specs,
        methods: Vec::new(),
        predicate: spec_predicate,
    };
    types.register_space_domain(patch_def, patch_spec.clone());

    let hir_constraint = HirSpaceConstraint {
        polarity: SpaceConstraintPolarity::With,
        predicate: ids.bin(
            HirBinOp::Lt,
            ids.path(a_def, Some(int_ty)),
            ids.path(b_def, Some(int_ty)),
            bool_ty,
        ),
        annotations: Vec::new(),
        span: Span::default(),
    };

    let hir_type_params: Vec<HirTypeParam> = ordered_axes
        .iter()
        .map(|&(_, pdef, psym)| HirTypeParam {
            def_id: pdef,
            name: psym,
            kind: GenericParamKind::Size,
            domain: None,
            constraint: radix_hir::HirTypeParamConstraint::Any,
            default: None,
            span: Span::default(),
        })
        .collect();

    let patch_item = HirItem {
        id: ids.hir_id(),
        def_id: patch_def,
        annotations: Vec::new(),
        kind: HirItemKind::Space(HirSpaceDecl {
            name: patch_sym,
            type_params: hir_type_params,
            witness_kinds: vec![None, None],
            value_params: Vec::new(),
            derived: None,
            axes: hir_axes,
            axis_lookup,
            constraints: vec![hir_constraint],
            methods: Vec::new(),
            method_lookup: FxHashMap::default(),
        }),
        span: Span::default(),
    };

    let hir = radix_hir::HirModule {
        items: vec![patch_item],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let identity = InterfaceLibraryIdentity {
        provider: "local".to_owned(),
        package: Some("patch-pkg".to_owned()),
        module_path: vec!["patch".to_owned()],
    };

    let iface_axes = ordered_axes
        .iter()
        .map(|&(axis_sym, _, _)| InterfaceSpaceAxis {
            name: interner.resolve(axis_sym).to_owned(),
            ty: snapshot_interface_type_with_identity(
                int_ty,
                &types,
                &interner,
                &resolver,
                Some(&identity),
            )
            .expect("snapshot axis type"),
        })
        .collect();
    let iface_params = ordered_axes
        .iter()
        .map(|&(_, _, psym)| {
            InterfaceGenericParam::new(interner.resolve(psym), GenericParamKind::Size)
        })
        .collect();
    let iface_domain = snapshot_space_domain_with_identity(
        &patch_spec,
        &types,
        &interner,
        &resolver,
        Some(&identity),
    )
    .expect("snapshot provider space domain");

    let mut iface = FileInterface::new().with_identity(identity.clone());
    iface.insert(FileExport {
        name: "Patch".to_owned(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Patch".to_owned(),
            params: iface_params,
            witness_kinds: vec![None, None],
            value_params: Vec::new(),
            axes: iface_axes,
            methods: Vec::new(),
            is_derived: false,
            domain: Some(iface_domain),
            mapping: None,
            relation: None,
            family: None,
            binder: None,
        }),
    });

    let provider_unit = ProviderUnit {
        hir,
        types,
        interner,
        resolver,
        tensor_edge_policies: TensorEdgePolicyTable::default(),
        radix_lanes: RadixLaneMetadata::default(),
        kernel_eligibility: KernelEligibilityReport::default(),
        shape_obligations: Default::default(),
        diagnostics: Vec::new(),
        nested: ProviderUnitView::default(),
        local_constant_facts: Vec::new(),
    };

    (provider_unit, identity, iface)
}

struct BuiltPatchUnit {
    unit: AnalyzedModule,
    small_id: DefId,
    large_id: DefId,
    small_reduction_id: HirId,
    large_reduction_id: HirId,
}

fn build_patch_unit(config: PatchFixtureConfig) -> BuiltPatchUnit {
    let (provider_unit, _identity, patch_iface) = build_patch_provider(config);

    let mut interner = Interner::new();
    let _main_sym = interner.intern("main");
    let import_path_sym = interner.intern("./patch");
    let p_sym = interner.intern("p");
    let patch_sym = interner.intern("Patch");
    let small_sym = interner.intern("SmallPatch");
    let large_sym = interner.intern("LargePatch");
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");
    let score_sym = interner.intern("score");
    let bias_sym = interner.intern("bias");
    let runtime_bias_sym = interner.intern("runtime_bias");
    let run_small_sym = interner.intern("run_small");
    let run_large_sym = interner.intern("run_large");
    let pt_small_sym = interner.intern("pt_s");
    let pt_large_sym = interner.intern("pt_l");
    let pa_sym = interner.intern("pa");
    let pb_sym = interner.intern("pb");

    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let opt_int_ty = types.option(int_ty);

    let mut resolver = Resolver::new();
    let mut interfaces = BTreeMap::new();
    interfaces.insert("p".to_owned(), patch_iface);
    resolver
        .set_file_interfaces_from_snapshots(&interfaces, &mut interner, &mut types)
        .expect("install imported Patch file interface");

    let imported_patch_def = resolver
        .imported_space_surfaces()
        .into_iter()
        .find(|surface| interner.resolve(surface.canonical_name) == "Patch")
        .expect("imported Patch space surface")
        .space_def_id;
    let imported_patch_spec = types
        .space_domain(imported_patch_def)
        .expect("imported Patch SpaceDomainSpec")
        .clone();

    let import_item_def = resolver.fresh_def_id();
    let p_module_def = resolver.fresh_def_id();
    resolver
        .define(Symbol {
            def_id: p_module_def,
            name: p_sym,
            kind: SymbolKind::Module,
            ty: None,
            mutable: false,
            span: Span::default(),
        })
        .expect("define module p");

    let small_id = resolver.fresh_def_id();
    let small_space_ty = types.space(small_id);
    let small_point_ty = types.point(SpaceRef::Named(small_id));
    resolver
        .define(Symbol {
            def_id: small_id,
            name: small_sym,
            kind: SymbolKind::Space,
            ty: Some(small_space_ty),
            mutable: false,
            span: Span::default(),
        })
        .expect("define SmallPatch");

    let large_id = resolver.fresh_def_id();
    let large_space_ty = types.space(large_id);
    let large_point_ty = types.point(SpaceRef::Named(large_id));
    resolver
        .define(Symbol {
            def_id: large_id,
            name: large_sym,
            kind: SymbolKind::Space,
            ty: Some(large_space_ty),
            mutable: false,
            span: Span::default(),
        })
        .expect("define LargePatch");

    // Specialize imported Patch into SmallPatch and LargePatch.
    let small_args = if config.b_before_a {
        vec![
            AppliedArg::Size(types.intern_index(IndexExpr::Literal(config.small_extents[1]))),
            AppliedArg::Size(types.intern_index(IndexExpr::Literal(config.small_extents[0]))),
        ]
    } else {
        vec![
            AppliedArg::Size(types.intern_index(IndexExpr::Literal(config.small_extents[0]))),
            AppliedArg::Size(types.intern_index(IndexExpr::Literal(config.small_extents[1]))),
        ]
    };
    let large_args = if config.b_before_a {
        vec![
            AppliedArg::Size(types.intern_index(IndexExpr::Literal(config.large_extents[1]))),
            AppliedArg::Size(types.intern_index(IndexExpr::Literal(config.large_extents[0]))),
        ]
    } else {
        vec![
            AppliedArg::Size(types.intern_index(IndexExpr::Literal(config.large_extents[0]))),
            AppliedArg::Size(types.intern_index(IndexExpr::Literal(config.large_extents[1]))),
        ]
    };

    let mut small_spec = imported_patch_spec
        .specialize(&small_args, &mut types)
        .expect("specialize SmallPatch");
    small_spec.space_def_id = small_id;

    let mut large_spec = imported_patch_spec
        .specialize(&large_args, &mut types)
        .expect("specialize LargePatch");
    large_spec.space_def_id = large_id;

    let ids = IdGen::new();

    let (imported_a_def, imported_a_order, imported_b_def, imported_b_order) = if config.b_before_a
    {
        (
            imported_patch_spec.axes[1].def_id,
            1u32,
            imported_patch_spec.axes[0].def_id,
            0u32,
        )
    } else {
        (
            imported_patch_spec.axes[0].def_id,
            0u32,
            imported_patch_spec.axes[1].def_id,
            1u32,
        )
    };

    let small_base_expr = HirSpaceExpr {
        id: ids.hir_id(),
        kind: HirSpaceExprKind::Specialize {
            base: Box::new(HirSpaceExpr {
                id: ids.hir_id(),
                kind: HirSpaceExprKind::Named {
                    def_id: Some(imported_patch_def),
                    path: vec![p_sym, patch_sym],
                },
                span: Span::default(),
            }),
            args: small_args,
        },
        span: Span::default(),
    };

    let small_derived_expr = if config.small_extra_shift {
        let a_plus_1_spec = SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Add,
            lhs: Box::new(SpacePredicateExpr::Axis(imported_a_order)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
        };
        let extra_pred_spec = SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Lt,
            lhs: Box::new(a_plus_1_spec),
            rhs: Box::new(SpacePredicateExpr::Axis(imported_b_order)),
        };
        small_spec.predicate =
            SpacePredicateExpr::conjoin(small_spec.predicate.clone(), extra_pred_spec);

        let a_plus_1_hir = ids.bin(
            HirBinOp::Add,
            ids.path(imported_a_def, Some(int_ty)),
            ids.int_lit(1, int_ty),
            int_ty,
        );
        let extra_hir_pred = ids.bin(
            HirBinOp::Lt,
            a_plus_1_hir,
            ids.path(imported_b_def, Some(int_ty)),
            bool_ty,
        );
        HirSpaceExpr {
            id: ids.hir_id(),
            kind: HirSpaceExprKind::Refine {
                base: Box::new(small_base_expr),
                constraints: vec![HirSpaceConstraint {
                    polarity: SpaceConstraintPolarity::With,
                    predicate: extra_hir_pred,
                    annotations: Vec::new(),
                    span: Span::default(),
                }],
            },
            span: Span::default(),
        }
    } else {
        small_base_expr
    };

    let large_derived_expr = HirSpaceExpr {
        id: ids.hir_id(),
        kind: HirSpaceExprKind::Specialize {
            base: Box::new(HirSpaceExpr {
                id: ids.hir_id(),
                kind: HirSpaceExprKind::Named {
                    def_id: Some(imported_patch_def),
                    path: vec![p_sym, patch_sym],
                },
                span: Span::default(),
            }),
            args: large_args,
        },
        span: Span::default(),
    };

    types.register_space_domain(small_id, small_spec);
    types.register_space_domain(large_id, large_spec);

    // Module constant `bias`.
    let bias_def = resolver.fresh_def_id();
    resolver
        .define(Symbol {
            def_id: bias_def,
            name: bias_sym,
            kind: SymbolKind::Local,
            ty: Some(int_ty),
            mutable: false,
            span: Span::default(),
        })
        .expect("define bias const");
    let bias_const_item = HirItem {
        id: ids.hir_id(),
        def_id: bias_def,
        annotations: Vec::new(),
        kind: HirItemKind::Constant(HirConst {
            name: bias_sym,
            ty: Some(int_ty),
            value: ids.int_lit(config.bias_literal, int_ty),
            mutable: false,
            is_await: false,
            statica: Some(HirStatic {
                authored: None,
                size_decl: false,
            }),
        }),
        span: Span::default(),
    };

    // Pure helper `score(int a, int b) -> int`.
    let score_def = resolver.fresh_def_id();
    resolver
        .define(Symbol {
            def_id: score_def,
            name: score_sym,
            kind: SymbolKind::Function,
            ty: Some(int_ty),
            mutable: false,
            span: Span::default(),
        })
        .expect("define score fn");
    let pa_def = resolver.fresh_def_id();
    resolver.register_unbound_symbol(Symbol {
        def_id: pa_def,
        name: pa_sym,
        kind: SymbolKind::Param,
        ty: Some(int_ty),
        mutable: false,
        span: Span::default(),
    });
    let pb_def = resolver.fresh_def_id();
    resolver.register_unbound_symbol(Symbol {
        def_id: pb_def,
        name: pb_sym,
        kind: SymbolKind::Param,
        ty: Some(int_ty),
        mutable: false,
        span: Span::default(),
    });

    let two_a = ids.bin(
        HirBinOp::Mul,
        ids.path(pa_def, Some(int_ty)),
        ids.int_lit(2, int_ty),
        int_ty,
    );
    let score_ret_expr = if config.helper_reads_b {
        ids.bin(HirBinOp::Add, two_a, ids.path(pb_def, Some(int_ty)), int_ty)
    } else {
        ids.bin(
            HirBinOp::Add,
            two_a,
            ids.path(bias_def, Some(int_ty)),
            int_ty,
        )
    };
    let score_body = HirBlock::simple(
        vec![HirStatement {
            id: ids.hir_id(),
            kind: HirStatementKind::Return(Some(score_ret_expr)),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let score_fn = HirFunction {
        name: score_sym,
        type_params: Vec::new(),
        params: vec![
            HirParam {
                def_id: pa_def,
                name: pa_sym,
                ty: int_ty,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: Span::default(),
            },
            HirParam {
                def_id: pb_def,
                name: pb_sym,
                ty: int_ty,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: Span::default(),
            },
        ],
        cli_args: None,
        ret_ty: Some(int_ty),
        err_ty: None,
        body: Some(score_body),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    };

    // Build `run_small` (Min over SmallPatch) and `run_large` (ArgMin over LargePatch).
    let mut make_runner = |fn_sym: LexSymbol,
                           space_id: DefId,
                           space_ty: TypeId,
                           point_ty: TypeId,
                           pt_sym: LexSymbol,
                           op: HirReductionOp,
                           ret_ty: TypeId| {
        let fn_def = resolver.fresh_def_id();
        resolver
            .define(Symbol {
                def_id: fn_def,
                name: fn_sym,
                kind: SymbolKind::Function,
                ty: Some(ret_ty),
                mutable: false,
                span: Span::default(),
            })
            .expect("define runner fn");

        let mut params = Vec::new();
        let runtime_bias_def = if config.include_runtime_param {
            let def = resolver.fresh_def_id();
            resolver.register_unbound_symbol(Symbol {
                def_id: def,
                name: runtime_bias_sym,
                kind: SymbolKind::Param,
                ty: Some(int_ty),
                mutable: false,
                span: Span::default(),
            });
            params.push(HirParam {
                def_id: def,
                name: runtime_bias_sym,
                ty: int_ty,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: Span::default(),
            });
            Some(def)
        } else {
            None
        };

        let pt_def = resolver.fresh_def_id();
        resolver.register_unbound_symbol(Symbol {
            def_id: pt_def,
            name: pt_sym,
            kind: SymbolKind::Local,
            ty: Some(point_ty),
            mutable: false,
            span: Span::default(),
        });

        let pt_a = ids.expr(
            HirExpressionKind::Field(Box::new(ids.path(pt_def, Some(point_ty))), a_sym),
            Some(int_ty),
        );
        let pt_b = ids.expr(
            HirExpressionKind::Field(Box::new(ids.path(pt_def, Some(point_ty))), b_sym),
            Some(int_ty),
        );
        let call_expr = ids.expr(
            HirExpressionKind::Call(
                Box::new(ids.path(score_def, None)),
                Vec::new(),
                vec![
                    HirCallArg {
                        name: None,
                        spread: false,
                        marker: None,
                        expr: pt_a,
                        span: Span::default(),
                    },
                    HirCallArg {
                        name: None,
                        spread: false,
                        marker: None,
                        expr: pt_b,
                        span: Span::default(),
                    },
                ],
                None,
            ),
            Some(int_ty),
        );
        let term_expr = if let Some(rt_def) = runtime_bias_def {
            ids.bin(
                HirBinOp::Add,
                call_expr,
                ids.path(rt_def, Some(int_ty)),
                int_ty,
            )
        } else {
            call_expr
        };
        let red_body = HirBlock::simple(
            vec![HirStatement {
                id: ids.hir_id(),
                kind: HirStatementKind::Return(Some(term_expr)),
                span: Span::default(),
            }],
            None,
            Span::default(),
        );
        let reduction_expr = ids.expr(
            HirExpressionKind::Reduction {
                op,
                source: Box::new(ids.path(space_id, Some(space_ty))),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some((pt_def, pt_sym)),
                filter: None,
                body: Some(red_body),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(ret_ty),
        );
        let reduction_id = reduction_expr.id;
        let fn_body = HirBlock::simple(
            vec![HirStatement {
                id: ids.hir_id(),
                kind: HirStatementKind::Return(Some(reduction_expr)),
                span: Span::default(),
            }],
            None,
            Span::default(),
        );
        let fn_item = HirItem {
            id: ids.hir_id(),
            def_id: fn_def,
            annotations: Vec::new(),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: fn_sym,
                type_params: Vec::new(),
                params,
                cli_args: None,
                ret_ty: Some(ret_ty),
                err_ty: None,
                body: Some(fn_body),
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
            span: Span::default(),
        };
        (fn_def, fn_item, reduction_id)
    };

    let (run_small_def, run_small_item, small_reduction_id) = make_runner(
        run_small_sym,
        small_id,
        small_space_ty,
        small_point_ty,
        pt_small_sym,
        HirReductionOp::Min,
        opt_int_ty,
    );
    let opt_large_pt_ty = types.option(large_point_ty);
    let (run_large_def, run_large_item, large_reduction_id) = make_runner(
        run_large_sym,
        large_id,
        large_space_ty,
        large_point_ty,
        pt_large_sym,
        HirReductionOp::ArgMin,
        opt_large_pt_ty,
    );

    let import_item = HirItem {
        id: ids.hir_id(),
        def_id: import_item_def,
        annotations: Vec::new(),
        kind: HirItemKind::Import(HirImport {
            path: import_path_sym,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: p_module_def,
                name: p_sym,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: Span::default(),
    };

    let small_space_item = HirItem {
        id: ids.hir_id(),
        def_id: small_id,
        annotations: Vec::new(),
        kind: HirItemKind::Space(HirSpaceDecl {
            name: small_sym,
            type_params: Vec::new(),
            witness_kinds: Vec::new(),
            value_params: Vec::new(),
            derived: Some(small_derived_expr),
            axes: Vec::new(),
            axis_lookup: FxHashMap::default(),
            constraints: Vec::new(),
            methods: Vec::new(),
            method_lookup: FxHashMap::default(),
        }),
        span: Span::default(),
    };

    let large_space_item = HirItem {
        id: ids.hir_id(),
        def_id: large_id,
        annotations: Vec::new(),
        kind: HirItemKind::Space(HirSpaceDecl {
            name: large_sym,
            type_params: Vec::new(),
            witness_kinds: Vec::new(),
            value_params: Vec::new(),
            derived: Some(large_derived_expr),
            axes: Vec::new(),
            axis_lookup: FxHashMap::default(),
            constraints: Vec::new(),
            methods: Vec::new(),
            method_lookup: FxHashMap::default(),
        }),
        span: Span::default(),
    };

    let score_item = HirItem {
        id: ids.hir_id(),
        def_id: score_def,
        annotations: Vec::new(),
        kind: HirItemKind::Function(Box::new(score_fn)),
        span: Span::default(),
    };

    let hir = radix_hir::HirModule {
        items: vec![
            import_item,
            small_space_item,
            large_space_item,
            bias_const_item,
            score_item,
            run_small_item,
            run_large_item,
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut kernel_eligibility = KernelEligibilityReport::default();
    for fn_def in [score_def, run_small_def, run_large_def] {
        kernel_eligibility.functions.insert(
            fn_def,
            FunctionEligibility {
                status: EligibilityStatus::Unproven,
                reasons: vec![EligibilityReason::MissingAnalysis],
                dependencies: Vec::new(),
            },
        );
    }

    let mut unit = AnalyzedModule::from_loaded_with_presentation(
        AnalysisStamp::from_persisted(1),
        interner,
        types,
        resolver,
        hir,
        HirPresentation::empty(),
        None,
        LibraryRegistry::default(),
        AnnotationContractMetadata::default(),
        FunctionFactTable::default(),
        ResolvedUseIndex::default(),
        QualifiedIdentityTable::default(),
        FunctionProvenanceTable::default(),
        RadixLaneMetadata::default(),
        Vec::new(),
        TensorEdgePolicyTable::default(),
        kernel_eligibility,
        GraphicsSourceFacts::default(),
        Vec::new(),
    );
    unit.provider_units.insert(
        "./patch",
        CarriedProviderUnit::Unit(Arc::new(Mutex::new(provider_unit))),
    );

    BuiltPatchUnit {
        unit,
        small_id,
        large_id,
        small_reduction_id,
        large_reduction_id,
    }
}

fn serialize_and_warm_reload(unit: &AnalyzedModule) -> (String, AnalyzedModule) {
    let artifact = from_analyzed(unit, "", "src/main.fab");
    validate_hir_artifact(&artifact).expect("programmatic artifact must validate");
    let wire = encode_sexp(&artifact).expect("encode portable HIR S-expression");
    let warm = load_hir_sexp(&wire).expect("warm-reload portable HIR S-expression");
    (wire, warm)
}

fn find_fact<'a>(facts: &'a [SpaceOptUnitFact], owner: &str) -> &'a SpaceOptUnitFact {
    facts
        .iter()
        .find(|fact| fact.owner_function == owner)
        .unwrap_or_else(|| panic!("missing SpaceOptUnitFact for `{owner}`: {facts:?}"))
}

fn expected_lt_mask(extents: [u64; 2], shift: i64, b_before_a: bool) -> Vec<bool> {
    let (outer, inner) = if b_before_a {
        (extents[1], extents[0])
    } else {
        (extents[0], extents[1])
    };
    let mut mask = Vec::with_capacity(usize::try_from(outer * inner).expect("small mask"));
    for i in 0..outer {
        for j in 0..inner {
            let (a_val, b_val) = if b_before_a {
                (
                    i64::try_from(j).expect("i64"),
                    i64::try_from(i).expect("i64"),
                )
            } else {
                (
                    i64::try_from(i).expect("i64"),
                    i64::try_from(j).expect("i64"),
                )
            };
            mask.push(a_val + shift < b_val);
        }
    }
    mask
}

#[test]
fn space_opt_1_5_two_specializations_retain_independent_facts_across_warm_reload() {
    let built = build_patch_unit(PatchFixtureConfig::default());
    let cold_facts = collect_unit_space_opt_facts(built.unit.application_view());
    let (wire, warm_unit) = serialize_and_warm_reload(&built.unit);

    // Portable FHIR wire must contain zero persisted space-opt optimizer state.
    for forbidden in [
        "SpaceOpt",
        "SpaceExtremum",
        "membership_mask",
        "free_axis",
        "captured_input_count",
    ] {
        assert!(
            !wire.contains(forbidden),
            "wire S-exp must not persist optimizer fact token `{forbidden}`"
        );
    }

    let warm_facts = collect_unit_space_opt_facts(warm_unit.application_view());
    assert_eq!(warm_facts, cold_facts);
    assert_eq!(warm_facts.len(), 2);

    let small_fact = find_fact(&warm_facts, "run_small");
    assert_eq!(small_fact.reduction_hir_id, built.small_reduction_id);
    let expected_small_mask = expected_lt_mask([4, 4], 0, false);
    assert_eq!(expected_small_mask.iter().filter(|&&b| b).count(), 6);
    assert_eq!(
        small_fact.outcome,
        SpaceOptFactOutcome::Admitted {
            op: SpaceExtremumOp::Min,
            space_def_id: built.small_id,
            space_name: "SmallPatch".to_owned(),
            extents: vec![4, 4],
            axis_names: vec!["a".to_owned(), "b".to_owned()],
            capacity: 16,
            is_unconstrained: false,
            is_constantly_false: false,
            membership_mask: Some(expected_small_mask),
            free_axis_indices: BTreeSet::from([0]),
            free_axis_names: vec!["a".to_owned()],
            captured_input_count: 1,
        }
    );

    let large_fact = find_fact(&warm_facts, "run_large");
    assert_eq!(large_fact.reduction_hir_id, built.large_reduction_id);
    let expected_large_mask = expected_lt_mask([8, 8], 0, false);
    assert_eq!(expected_large_mask.iter().filter(|&&b| b).count(), 28);
    assert_eq!(
        large_fact.outcome,
        SpaceOptFactOutcome::Admitted {
            op: SpaceExtremumOp::ArgMin,
            space_def_id: built.large_id,
            space_name: "LargePatch".to_owned(),
            extents: vec![8, 8],
            axis_names: vec!["a".to_owned(), "b".to_owned()],
            capacity: 64,
            is_unconstrained: false,
            is_constantly_false: false,
            membership_mask: Some(expected_large_mask),
            free_axis_indices: BTreeSet::from([0]),
            free_axis_names: vec!["a".to_owned()],
            captured_input_count: 1,
        }
    );

    assert_ne!(small_fact.outcome, large_fact.outcome);
}

#[test]
fn space_opt_1_5_helper_predicate_and_axis_order_edits_match_cold_and_warm() {
    let base = build_patch_unit(PatchFixtureConfig::default());
    let (_, base_warm) = serialize_and_warm_reload(&base.unit);
    let base_facts = collect_unit_space_opt_facts(base_warm.application_view());

    // Edit 1: helper reads `b` too (`a * 2 + b`). Extents, axis order, and masks stay unchanged.
    let edit1 = build_patch_unit(PatchFixtureConfig {
        helper_reads_b: true,
        ..PatchFixtureConfig::default()
    });
    let edit1_cold = collect_unit_space_opt_facts(edit1.unit.application_view());
    let (_, edit1_warm_unit) = serialize_and_warm_reload(&edit1.unit);
    let edit1_warm = collect_unit_space_opt_facts(edit1_warm_unit.application_view());
    assert_eq!(edit1_warm, edit1_cold);

    let base_small = find_fact(&base_facts, "run_small");
    let edit1_small = find_fact(&edit1_warm, "run_small");
    let edit1_large = find_fact(&edit1_warm, "run_large");
    match (&base_small.outcome, &edit1_small.outcome) {
        (
            SpaceOptFactOutcome::Admitted {
                extents: base_ext,
                axis_names: base_axes,
                membership_mask: base_mask,
                ..
            },
            SpaceOptFactOutcome::Admitted {
                extents,
                axis_names,
                membership_mask,
                free_axis_indices,
                free_axis_names,
                captured_input_count,
                ..
            },
        ) => {
            assert_eq!(extents, base_ext);
            assert_eq!(axis_names, base_axes);
            assert_eq!(membership_mask, base_mask);
            assert_eq!(free_axis_indices, &BTreeSet::from([0, 1]));
            assert_eq!(free_axis_names, &vec!["a".to_owned(), "b".to_owned()]);
            assert_eq!(*captured_input_count, 0);
        }
        other => panic!("expected admitted outcomes, got {other:?}"),
    }
    if let SpaceOptFactOutcome::Admitted {
        free_axis_indices,
        free_axis_names,
        ..
    } = &edit1_large.outcome
    {
        assert_eq!(free_axis_indices, &BTreeSet::from([0, 1]));
        assert_eq!(free_axis_names, &vec!["a".to_owned(), "b".to_owned()]);
    } else {
        panic!("expected LargePatch admitted in edit 1");
    }

    // Edit 2: predicate edit on SmallPatch only (`a + 1 < b`). LargePatch remains untouched.
    let edit2 = build_patch_unit(PatchFixtureConfig {
        small_extra_shift: true,
        ..PatchFixtureConfig::default()
    });
    let edit2_cold = collect_unit_space_opt_facts(edit2.unit.application_view());
    let (_, edit2_warm_unit) = serialize_and_warm_reload(&edit2.unit);
    let edit2_warm = collect_unit_space_opt_facts(edit2_warm_unit.application_view());
    assert_eq!(edit2_warm, edit2_cold);

    let edit2_small = find_fact(&edit2_warm, "run_small");
    let edit2_large = find_fact(&edit2_warm, "run_large");
    assert_eq!(
        edit2_large.outcome,
        find_fact(&base_facts, "run_large").outcome
    );
    if let SpaceOptFactOutcome::Admitted {
        extents,
        axis_names,
        membership_mask: Some(mask),
        free_axis_indices,
        free_axis_names,
        ..
    } = &edit2_small.outcome
    {
        assert_eq!(extents, &[4, 4]);
        assert_eq!(axis_names, &["a", "b"]);
        assert_eq!(mask, &expected_lt_mask([4, 4], 1, false));
        assert_eq!(mask.iter().filter(|&&b| b).count(), 3);
        assert_eq!(free_axis_indices, &BTreeSet::from([0]));
        assert_eq!(free_axis_names, &["a"]);
    } else {
        panic!(
            "expected SmallPatch admitted in edit 2: {:?}",
            edit2_small.outcome
        );
    }

    // Edit 3: axis reorder (`b` before `a`) with asymmetric extents `[5, 3]` -> `[3, 5]`.
    let asym_before = build_patch_unit(PatchFixtureConfig {
        small_extents: [5, 3],
        b_before_a: false,
        ..PatchFixtureConfig::default()
    });
    let asym_before_cold = collect_unit_space_opt_facts(asym_before.unit.application_view());
    let (_, asym_before_warm_unit) = serialize_and_warm_reload(&asym_before.unit);
    let asym_before_warm = collect_unit_space_opt_facts(asym_before_warm_unit.application_view());
    assert_eq!(asym_before_warm, asym_before_cold);

    let asym_after = build_patch_unit(PatchFixtureConfig {
        small_extents: [5, 3],
        b_before_a: true,
        ..PatchFixtureConfig::default()
    });
    let asym_after_cold = collect_unit_space_opt_facts(asym_after.unit.application_view());
    let (_, asym_after_warm_unit) = serialize_and_warm_reload(&asym_after.unit);
    let asym_after_warm = collect_unit_space_opt_facts(asym_after_warm_unit.application_view());
    assert_eq!(asym_after_warm, asym_after_cold);

    let before_small = find_fact(&asym_before_warm, "run_small");
    let after_small = find_fact(&asym_after_warm, "run_small");
    if let (
        SpaceOptFactOutcome::Admitted {
            extents: ext_before,
            axis_names: names_before,
            free_axis_indices: idx_before,
            free_axis_names: fnames_before,
            ..
        },
        SpaceOptFactOutcome::Admitted {
            extents: ext_after,
            axis_names: names_after,
            free_axis_indices: idx_after,
            free_axis_names: fnames_after,
            ..
        },
    ) = (&before_small.outcome, &after_small.outcome)
    {
        assert_eq!(ext_before, &[5, 3]);
        assert_eq!(names_before, &["a", "b"]);
        assert_eq!(idx_before, &BTreeSet::from([0]));
        assert_eq!(fnames_before, &["a"]);

        assert_eq!(ext_after, &[3, 5]);
        assert_eq!(names_after, &["b", "a"]);
        assert_eq!(idx_after, &BTreeSet::from([1]));
        assert_eq!(fnames_after, &["a"]);
    } else {
        panic!("expected asymmetric axis-reorder facts to be admitted");
    }
}

#[test]
fn space_opt_1_5_missing_or_invalid_domain_facts_recompute_or_decline_safely() {
    let built = build_patch_unit(PatchFixtureConfig::default());
    let cold_facts = collect_unit_space_opt_facts(built.unit.application_view());
    let (wire, mut warm_unit) = serialize_and_warm_reload(&built.unit);

    // Removing SmallPatch's SpaceDomainSpec must decline SmallPatch cleanly without panicking
    // or inheriting LargePatch's domain, while LargePatch remains admitted.
    let removed = warm_unit.types.remove_space_domain(built.small_id);
    assert!(
        removed.is_some(),
        "SmallPatch domain must exist after warm reload"
    );

    let invalidated_facts = collect_unit_space_opt_facts(warm_unit.application_view());
    assert_eq!(
        find_fact(&invalidated_facts, "run_small").outcome,
        SpaceOptFactOutcome::CandidateDeclined(SpaceExtremumDecline::UnresolvedConcreteDomain)
    );
    assert_eq!(
        find_fact(&invalidated_facts, "run_large"),
        find_fact(&cold_facts, "run_large")
    );

    // Reconstructing domain facts from the unit's HIR + provider units restores SmallPatch identically.
    reconstruct_unit_space_domains_with_providers(
        &warm_unit.hir,
        &mut warm_unit.types,
        &mut warm_unit.resolver,
        &mut warm_unit.interner,
        &warm_unit.provider_units,
        &BTreeMap::new(),
    );
    let restored_facts = collect_unit_space_opt_facts(warm_unit.application_view());
    assert_eq!(restored_facts, cold_facts);

    // Corrupted / stale FHIR wire bytes must fail closed at load_hir_sexp.
    let corrupted_wire = wire.replacen("SmallPatch", "CorruptedSmallPatch_Missing", 1);
    let err = load_hir_sexp(&corrupted_wire).err();
    assert!(err.is_some(), "corrupted FHIR wire must fail closed");
    let truncated_wire = &wire[..wire.len() / 2];
    let trunc_err = load_hir_sexp(truncated_wire).err();
    assert!(trunc_err.is_some(), "truncated FHIR wire must fail closed");
}

#[test]
fn space_opt_1_5_runtime_input_values_excluded_from_reusable_facts() {
    let unit_a = build_patch_unit(PatchFixtureConfig {
        bias_literal: 10,
        include_runtime_param: true,
        ..PatchFixtureConfig::default()
    });
    let unit_b = build_patch_unit(PatchFixtureConfig {
        bias_literal: 999_999,
        include_runtime_param: true,
        ..PatchFixtureConfig::default()
    });

    let cold_a = collect_unit_space_opt_facts(unit_a.unit.application_view());
    let cold_b = collect_unit_space_opt_facts(unit_b.unit.application_view());
    assert_eq!(cold_a, cold_b);

    let (wire_a, warm_a_unit) = serialize_and_warm_reload(&unit_a.unit);
    let (wire_b, warm_b_unit) = serialize_and_warm_reload(&unit_b.unit);
    assert_ne!(
        wire_a, wire_b,
        "serialized HIR carries distinct constant values"
    );

    let warm_a = collect_unit_space_opt_facts(warm_a_unit.application_view());
    let warm_b = collect_unit_space_opt_facts(warm_b_unit.application_view());
    assert_eq!(warm_a, cold_a);
    assert_eq!(warm_b, cold_b);
    assert_eq!(warm_a, warm_b);

    // Both `bias` (const) and `runtime_bias` (runtime param) are counted structurally via
    // `captured_input_count == 2`, with zero runtime input values embedded in the facts.
    for owner in ["run_small", "run_large"] {
        match &find_fact(&warm_a, owner).outcome {
            SpaceOptFactOutcome::Admitted {
                captured_input_count,
                free_axis_indices,
                ..
            } => {
                assert_eq!(*captured_input_count, 2);
                assert_eq!(free_axis_indices, &BTreeSet::from([0]));
            }
            other => panic!("expected admitted fact for `{owner}`, got {other:?}"),
        }
    }
}
