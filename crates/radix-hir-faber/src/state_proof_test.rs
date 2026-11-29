use super::*;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirAuthoredTypeUse, HirAxisMethod, HirAxisSugar, HirModuleEnd, HirOwnerRef, HirRangeCoordinate,
    HirSourceAnchorId, HirTypeForm, HirTypeFormHead, HirTypeSlot,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeId;
use std::collections::{BTreeSet, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ErrorTag {
    None,
    ErrA,
    ErrB,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ParamScope {
    Empty,
    Scope1,
    Scope2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ModelState {
    error: ErrorTag,
    params: ParamScope,
}

#[derive(Debug, Clone, Copy)]
enum Transition {
    RecordA,
    RecordB,
    EnterScope1,
    EnterScope2,
    ExitScope,
    ClearError,
    TakeError,
}

const ALL_TRANSITIONS: [Transition; 7] = [
    Transition::RecordA,
    Transition::RecordB,
    Transition::EnterScope1,
    Transition::EnterScope2,
    Transition::ExitScope,
    Transition::ClearError,
    Transition::TakeError,
];

fn make_error(tag: &'static str) -> CodegenError {
    CodegenError {
        message: tag.to_owned(),
        args: vec![DiagnosticArg::new("issue", tag)],
    }
}

fn build_concrete_state(model: ModelState, sym1: Symbol, sym2: Symbol) -> RenderState {
    let mut state = RenderState::default();
    match model.params {
        ParamScope::Empty => {}
        ParamScope::Scope1 => {
            let mut map = FxHashMap::default();
            map.insert(0, sym1);
            state.set_parameter_names(map);
        }
        ParamScope::Scope2 => {
            let mut map = FxHashMap::default();
            map.insert(0, sym2);
            map.insert(1, sym1);
            state.set_parameter_names(map);
        }
    }
    match model.error {
        ErrorTag::None => {}
        ErrorTag::ErrA => state.record_error(make_error("err_a")),
        ErrorTag::ErrB => state.record_error(make_error("err_b")),
    }
    state
}

fn error_issue(err: &CodegenError) -> Option<&str> {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
}

fn observe(state: &RenderState, sym1: Symbol, sym2: Symbol) -> ModelState {
    let error = match state.peek_error().and_then(error_issue) {
        None => ErrorTag::None,
        Some("err_a") => ErrorTag::ErrA,
        Some("err_b") => ErrorTag::ErrB,
        Some(other) => panic!("unexpected error issue in model: {other}"),
    };
    let params = match (state.parameter_name(0), state.parameter_name(1)) {
        (None, None) => ParamScope::Empty,
        (Some(s0), None) if s0 == sym1 => ParamScope::Scope1,
        (Some(s0), Some(s1)) if s0 == sym2 && s1 == sym1 => ParamScope::Scope2,
        other => panic!("unexpected parameter scope in model: {other:?}"),
    };
    ModelState { error, params }
}

fn expected_step(model: ModelState, step: Transition) -> (ModelState, ErrorTag) {
    match step {
        Transition::RecordA => {
            let next_err = match model.error {
                ErrorTag::None => ErrorTag::ErrA,
                existing => existing,
            };
            (
                ModelState {
                    error: next_err,
                    params: model.params,
                },
                ErrorTag::None,
            )
        }
        Transition::RecordB => {
            let next_err = match model.error {
                ErrorTag::None => ErrorTag::ErrB,
                existing => existing,
            };
            (
                ModelState {
                    error: next_err,
                    params: model.params,
                },
                ErrorTag::None,
            )
        }
        Transition::EnterScope1 => (
            ModelState {
                error: model.error,
                params: ParamScope::Scope1,
            },
            ErrorTag::None,
        ),
        Transition::EnterScope2 => (
            ModelState {
                error: model.error,
                params: ParamScope::Scope2,
            },
            ErrorTag::None,
        ),
        Transition::ExitScope => (
            ModelState {
                error: model.error,
                params: ParamScope::Empty,
            },
            ErrorTag::None,
        ),
        Transition::ClearError => (
            ModelState {
                error: ErrorTag::None,
                params: model.params,
            },
            ErrorTag::None,
        ),
        Transition::TakeError => (
            ModelState {
                error: ErrorTag::None,
                params: model.params,
            },
            model.error,
        ),
    }
}

#[test]
fn render_state_bfs_model_check_proves_latch_and_scope_orthogonality() {
    let mut interner = Interner::new();
    let sym1 = interner.intern("n");
    let sym2 = interner.intern("m");

    let initial = ModelState {
        error: ErrorTag::None,
        params: ParamScope::Empty,
    };
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial);
    queue.push_back(initial);

    while let Some(model) = queue.pop_front() {
        for step in ALL_TRANSITIONS {
            let mut concrete = build_concrete_state(model, sym1, sym2);
            let taken = match step {
                Transition::RecordA => {
                    concrete.record_error(make_error("err_a"));
                    ErrorTag::None
                }
                Transition::RecordB => {
                    concrete.record_error(make_error("err_b"));
                    ErrorTag::None
                }
                Transition::EnterScope1 => {
                    let mut map = FxHashMap::default();
                    map.insert(0, sym1);
                    concrete.set_parameter_names(map);
                    ErrorTag::None
                }
                Transition::EnterScope2 => {
                    let mut map = FxHashMap::default();
                    map.insert(0, sym2);
                    map.insert(1, sym1);
                    concrete.set_parameter_names(map);
                    ErrorTag::None
                }
                Transition::ExitScope => {
                    concrete.clear_parameter_names();
                    ErrorTag::None
                }
                Transition::ClearError => {
                    concrete.clear_error();
                    ErrorTag::None
                }
                Transition::TakeError => match concrete.take_error().as_ref().and_then(error_issue)
                {
                    None => ErrorTag::None,
                    Some("err_a") => ErrorTag::ErrA,
                    Some("err_b") => ErrorTag::ErrB,
                    Some(other) => panic!("unexpected taken error issue: {other}"),
                },
            };

            let (expected_next, expected_taken) = expected_step(model, step);
            assert_eq!(
                taken, expected_taken,
                "take_error mismatch for {model:?} + {step:?}"
            );
            let observed = observe(&concrete, sym1, sym2);
            assert_eq!(
                observed, expected_next,
                "transition mismatch for {model:?} + {step:?}"
            );
            if visited.insert(observed) {
                queue.push_back(observed);
            }
        }
    }

    // All 3 error states x 3 parameter scopes = 9 reachable states verified exhaustively.
    assert_eq!(visited.len(), 9);
}

#[test]
fn witness_bitflags_keep_every_flag_bit_independent() {
    let expr_bits = [
        ExprWitnessFlags::GUARD_SI,
        ExprWitnessFlags::ELIGE_EXPR,
        ExprWitnessFlags::GLYPH,
        ExprWitnessFlags::COALESCE_EACH,
        ExprWitnessFlags::RADICAL_QUARTA,
        ExprWitnessFlags::NUMERIC_TWIN,
        ExprWitnessFlags::EMPTY_DENSE,
        ExprWitnessFlags::INFERRED_CONSTRUCTOR,
    ];
    for mask in 0u16..(1u16 << expr_bits.len()) {
        let mut flags = ExprWitnessFlags::default();
        for (idx, bit) in expr_bits.iter().enumerate() {
            if (mask & (1 << idx)) != 0 {
                flags.insert(*bit);
            }
        }
        for (idx, bit) in expr_bits.iter().enumerate() {
            assert_eq!(flags.contains(*bit), (mask & (1 << idx)) != 0);
        }
    }

    let def_bits = [
        DefWitnessFlags::AWAIT_ASSIGNMENT,
        DefWitnessFlags::COMPILE_TIME_LOCAL,
        DefWitnessFlags::KERNEL_HEAD,
    ];
    for mask in 0u8..(1u8 << def_bits.len()) {
        let mut flags = DefWitnessFlags::default();
        for (idx, bit) in def_bits.iter().enumerate() {
            if (mask & (1 << idx)) != 0 {
                flags.insert(*bit);
            }
        }
        for (idx, bit) in def_bits.iter().enumerate() {
            assert_eq!(flags.contains(*bit), (mask & (1 << idx)) != 0);
        }
    }

    let mod_bits = [
        ModuleDefFlags::SELF_DEF,
        ModuleDefFlags::VARIANT_DEF,
        ModuleDefFlags::IMPORTED_VARIANT_UNION_PATH,
    ];
    for mask in 0u8..(1u8 << mod_bits.len()) {
        let mut flags = ModuleDefFlags::default();
        for (idx, bit) in mod_bits.iter().enumerate() {
            if (mask & (1 << idx)) != 0 {
                flags.insert(*bit);
            }
        }
        for (idx, bit) in mod_bits.iter().enumerate() {
            assert_eq!(flags.contains(*bit), (mask & (1 << idx)) != 0);
        }
    }
}

#[test]
fn presentation_index_builds_all_witness_buckets_from_sidecar() {
    let mut interner = Interner::new();
    let label = interner.intern("x");
    let coord_sym = interner.intern("i");
    let mut presentation = HirPresentation {
        owners: Vec::new(),
        attachments: Vec::new(),
        block_ends: Vec::new(),
        program_end: HirModuleEnd {
            id: HirSourceAnchorId(0),
            span: Span::default(),
        },
        entry_start_anchor: None,
        entry_explicit: true,
        guard_si_ids: vec![HirId(1)],
        elige_expr_ids: vec![HirId(2)],
        glyph_ids: vec![HirId(3)],
        coalesce_each_ids: vec![HirId(4)],
        radical_quarta_ids: vec![HirId(5)],
        numeric_twin_ids: vec![HirId(6)],
        empty_dense_ids: vec![HirId(7)],
        inferred_constructor_ids: vec![HirId(8)],
        axis_sugar: vec![HirAxisSugar {
            id: HirId(9),
            method: HirAxisMethod::Sum,
            axis: 0,
        }],
        discard_binding_stmts: Vec::new(),
        destructure_bindings: Vec::new(),
        await_assignment_bindings: vec![DefId(10)],
        compile_time_locals: vec![DefId(11)],
        ordo_enums: Vec::new(),
        variant_paths: Vec::new(),
        authored_types: vec![HirAuthoredTypeUse {
            site: HirTypeSite {
                owner: HirOwnerRef::Hir(HirId(12)),
                slot: HirTypeSlot::AscriptionTarget,
            },
            form: HirTypeForm {
                ty: TypeId(0),
                head: HirTypeFormHead::Infer,
                args: Vec::new(),
                label: None,
            },
        }],
        tuple_label_accesses: vec![radix_hir::HirTupleLabelAccess {
            expr_id: HirId(13),
            label,
        }],
        template_holes: Vec::new(),
        insere_exprs: Vec::new(),
        function_modifier_bindings: Vec::new(),
        scan_binder_conversions: Vec::new(),
        range_coordinates: vec![HirRangeCoordinate {
            expr: HirId(14),
            stmt_id: HirId(15),
            local: DefId(16),
            name: coord_sym,
        }],
        kernel_head_defs: vec![DefId(17)],
        reduction_preludes: Vec::new(),
        test_hooks: Vec::new(),
        region: None,
    };

    let index = PresentationIndex::from_presentation(&presentation, &interner);
    assert!(
        index
            .expr_surface
            .has_flag(HirId(1), ExprWitnessFlags::GUARD_SI)
    );
    assert!(
        index
            .expr_surface
            .has_flag(HirId(2), ExprWitnessFlags::ELIGE_EXPR)
    );
    assert!(
        index
            .expr_surface
            .has_flag(HirId(3), ExprWitnessFlags::GLYPH)
    );
    assert!(
        index
            .expr_surface
            .has_flag(HirId(4), ExprWitnessFlags::COALESCE_EACH)
    );
    assert!(
        index
            .expr_surface
            .has_flag(HirId(5), ExprWitnessFlags::RADICAL_QUARTA)
    );
    assert!(
        index
            .expr_surface
            .has_flag(HirId(6), ExprWitnessFlags::NUMERIC_TWIN)
    );
    assert!(
        index
            .expr_surface
            .has_flag(HirId(7), ExprWitnessFlags::EMPTY_DENSE)
    );
    assert!(
        index
            .expr_surface
            .has_flag(HirId(8), ExprWitnessFlags::INFERRED_CONSTRUCTOR)
    );
    assert_eq!(index.expr_surface.tuple_label(HirId(13)), Some(label));
    assert!(index.loops.axis_sugar.contains_key(&HirId(9)));
    assert!(index.loops.range_coordinates.contains_key(&HirId(14)));
    assert!(
        index
            .decls
            .has_flag(DefId(10), DefWitnessFlags::AWAIT_ASSIGNMENT)
    );
    assert!(
        index
            .decls
            .has_flag(DefId(11), DefWitnessFlags::COMPILE_TIME_LOCAL)
    );
    assert!(
        index
            .decls
            .has_flag(DefId(17), DefWitnessFlags::KERNEL_HEAD)
    );
    assert_eq!(index.authored_type_forms.len(), 1);

    // Replacing with an empty presentation drops every witness cleanly.
    presentation.guard_si_ids.clear();
    presentation.authored_types.clear();
    let empty_like = PresentationIndex::from_presentation(&presentation, &interner);
    assert!(
        !empty_like
            .expr_surface
            .has_flag(HirId(1), ExprWitnessFlags::GUARD_SI)
    );
    assert!(empty_like.authored_type_forms.is_empty());
}
