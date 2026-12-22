use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{HirFunction, HirItem, HirItemKind, HirModule};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;

fn span() -> Span {
    Span::new(0, 0)
}

// ── SCR-07: planned ownership consumption ───────────────────────────────────
//
// Same HIR carrier, different proven plan rows, different emitted forms —
// text-only snapshots without plan assertions do not close E-RUST-04.

mod planned {
    use super::*;
    use crate::needs::RustNeeds;
    use crate::representation_plan::{
        PlaceUseSummary, RepresentationPlanInputs, build_representation_plan,
    };
    use radix_hir::{HirLocal, HirStatement, HirStatementKind};
    use radix_types::{
        CapabilityAnswer, PlaceCapabilityProof, TypeCapabilityProof, TypeCapabilitySummary,
    };

    const INIT_HIR_ID: u32 = 41;
    const SEED_HIR_ID: u32 = 42;
    const SOURCE_DEF: DefId = DefId(9);

    /// `fun copia() { fixum textus fons = "seed"; fixum textus c = fons; }` —
    /// one text local whose initializer Path is the planned use site.
    fn local_init_hir(interner: &mut Interner, text: TypeId) -> HirModule {
        let fun = interner.intern("copia");
        let c = interner.intern("c");
        let fons = interner.intern("fons");
        let seed = interner.intern("seed");
        let func = HirFunction {
            cli_args: None,
            name: fun,
            type_params: Vec::new(),
            params: Vec::new(),
            ret_ty: None,
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![
                    HirStatement {
                        id: HirId(39),
                        kind: HirStatementKind::Local(HirLocal {
                            def_id: SOURCE_DEF,
                            name: fons,
                            ty: Some(text),
                            init: Some(HirExpression {
                                id: HirId(SEED_HIR_ID),
                                ty: Some(text),
                                kind: HirExpressionKind::Literal(HirLiteral::String(seed)),
                                span: span(),
                            }),
                            mutable: false,
                            is_await: false,
                            runtime_provided: false,
                            await_store: None,
                            size: radix_hir::HirLocalSize::None,
                        }),
                        span: span(),
                    },
                    HirStatement {
                        id: HirId(40),
                        kind: HirStatementKind::Local(HirLocal {
                            def_id: DefId(8),
                            name: c,
                            ty: Some(text),
                            init: Some(HirExpression {
                                id: HirId(INIT_HIR_ID),
                                ty: Some(text),
                                kind: HirExpressionKind::Path(SOURCE_DEF),
                                span: span(),
                            }),
                            mutable: false,
                            is_await: false,
                            runtime_provided: false,
                            await_store: None,
                            size: radix_hir::HirLocalSize::None,
                        }),
                        span: span(),
                    },
                ],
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
        };
        HirModule {
            items: vec![HirItem {
                annotations: Vec::new(),
                id: HirId(30),
                def_id: DefId(7),
                kind: HirItemKind::Function(Box::new(func)),
                span: span(),
            }],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        }
    }

    fn place_row(
        source_type: Option<TypeId>,
        set_duplicate: bool,
        set_shared: bool,
    ) -> PlaceUseSummary {
        let mut row = PlaceUseSummary {
            hir_id: HirId(INIT_HIR_ID),
            source_type,
            readable: CapabilityAnswer::missing_fact(),
            writable: CapabilityAnswer::missing_fact(),
            mutable: CapabilityAnswer::missing_fact(),
            movable: CapabilityAnswer::missing_fact(),
            shared_borrowable: CapabilityAnswer::missing_fact(),
            mutably_borrowable: CapabilityAnswer::missing_fact(),
            duplicate_then_own: CapabilityAnswer::missing_fact(),
            liveness_at_use: CapabilityAnswer::missing_fact(),
        };
        if set_duplicate {
            row.duplicate_then_own =
                CapabilityAnswer::proven(PlaceCapabilityProof::DuplicateThenOwn);
        }
        if set_shared {
            row.shared_borrowable =
                CapabilityAnswer::proven(PlaceCapabilityProof::SharedBorrowable);
        }
        row
    }

    fn trivially_duplicable_summary(type_id: TypeId) -> TypeCapabilitySummary {
        let mut summary = TypeCapabilitySummary::missing(type_id);
        summary.trivially_duplicable =
            CapabilityAnswer::proven(TypeCapabilityProof::TriviallyDuplicable);
        summary.explicitly_duplicable =
            CapabilityAnswer::proven(TypeCapabilityProof::ExplicitlyDuplicable);
        summary
    }

    fn generate_with_plan(
        hir: &HirModule,
        types: &TypeTable,
        interner: &Interner,
        places: Vec<PlaceUseSummary>,
        type_rows: Vec<TypeCapabilitySummary>,
    ) -> Result<String, radix_codegen_shared::CodegenError> {
        let _codegen = RustCodegen::new_with_types(hir, interner, types);
        // The seed literal's own use site stays proven-owned in every fixture.
        let mut places = places;
        places.push(PlaceUseSummary {
            hir_id: HirId(SEED_HIR_ID),
            readable: CapabilityAnswer::proven(PlaceCapabilityProof::Readable),
            ..place_row(None, false, false)
        });
        let plan = build_representation_plan(
            types,
            RepresentationPlanInputs {
                types: type_rows,
                functions: Vec::new(),
                places,
                conditional_bounds: Vec::new(),
                needs: RustNeeds::default(),
                ..RepresentationPlanInputs::default()
            },
        );
        let mut codegen = RustCodegen::new_with_types(hir, interner, types);
        codegen.set_representation_plan(plan);
        Ok(codegen.generate(hir, types, interner)?.code)
    }

    #[test]
    fn planned_clone_row_emits_explicit_duplicate() {
        let mut interner = Interner::new();
        let types = TypeTable::new();
        let text = types.primitive(Primitive::String);
        let hir = local_init_hir(&mut interner, text);
        let code = generate_with_plan(
            &hir,
            &types,
            &interner,
            vec![place_row(Some(text), true, false)],
            Vec::new(),
        )
        .expect("planned clone emit succeeds");
        assert!(
            code.contains("fons.clone()"),
            "proven duplicate-then-own (non-trivial) must clone:\n{code}"
        );
    }

    #[test]
    fn planned_trivial_duplication_emits_copy_without_clone() {
        let mut interner = Interner::new();
        let types = TypeTable::new();
        let text = types.primitive(Primitive::String);
        let hir = local_init_hir(&mut interner, text);
        let code = generate_with_plan(
            &hir,
            &types,
            &interner,
            vec![place_row(Some(text), true, false)],
            vec![trivially_duplicable_summary(text)],
        )
        .expect("planned copy emit succeeds");
        assert!(
            !code.contains(".clone()"),
            "proven trivial duplication lowers to the direct copy form:\n{code}"
        );
    }

    #[test]
    fn planned_borrow_row_emits_deref_place_without_clone() {
        let mut interner = Interner::new();
        let types = TypeTable::new();
        let text = types.primitive(Primitive::String);
        let hir = local_init_hir(&mut interner, text);
        let code = generate_with_plan(
            &hir,
            &types,
            &interner,
            vec![place_row(Some(text), false, true)],
            Vec::new(),
        )
        .expect("planned borrow emit succeeds");
        assert!(
            !code.contains(".clone()"),
            "a proven shared-borrow use never duplicates:\n{code}"
        );
        assert!(
            code.contains("(*l_fons)"),
            "a proven borrow carrier reads through the deref place:\n{code}"
        );
    }

    #[test]
    fn undecided_plan_row_fails_closed() {
        let mut interner = Interner::new();
        let types = TypeTable::new();
        let text = types.primitive(Primitive::String);
        let hir = local_init_hir(&mut interner, text);
        let err = generate_with_plan(&hir, &types, &interner, Vec::new(), Vec::new())
            .expect_err("a plan without a row for the use site must fail closed");
        // issue arg; non-renderer tests never assert the prose message (hygiene:
        // `non_renderer_tests_do_not_assert_diagnostic_text`).
        assert!(
            err.args.iter().any(|arg| {
                arg.name == "issue" && arg.value == "rust_planned_ownership_form_undecided"
            }),
            "fail-closed names the undecided-use-site issue: {err:?}"
        );
    }
}
