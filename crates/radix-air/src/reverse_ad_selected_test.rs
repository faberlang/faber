//! Named `wrt` selection through the reverse-AD transform: written tuple order,
//! propagation through an unselected parameter, dead-cotangent elimination and
//! dead-replay pruning, against a LoRA-shaped primal.

use crate::reverse_ad::{transform_reverse_ad, transform_reverse_ad_selected_ordered};
use crate::{
    AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator, AirOriginRole, AirParam,
    AirTensorOp, AirValueId,
};
use handroll::FxHashMap;
use radix_hir::{DefId, HirParamMode};
use radix_lexer::Symbol;
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};

const X: DefId = DefId(7);
const W: DefId = DefId(8);
const A: DefId = DefId(9);
const B: DefId = DefId(10);

fn span() -> radix_lexer::Span {
    crate::test_support::make_span()
}

fn tensor_ty(types: &mut TypeTable, dim: u64) -> TypeId {
    let float = types.primitive(Primitive::Float);
    let dim = types.intern_index(IndexExpr::Literal(dim));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    types.intern(Type::Tensor(float, shape))
}

/// Pre-intern what the driver does before the transform: the unit type and each
/// gradient tuple arity the companions return.
fn intern_companion_types(types: &mut TypeTable, tensor_ty: TypeId, arities: &[usize]) {
    types.unit();
    for &arity in arities {
        types.tuple(vec![tensor_ty; arity]);
    }
}

/// `x ⊙ w + tanh(x ⊙ a) ⊙ b`: a frozen base product beside a trainable adapter.
fn lora_primal(tensor_ty: TypeId) -> AirFunction {
    let param = |value: u32, source: DefId| AirParam {
        value: AirValueId(value),
        source,
        name: Some(Symbol(value)),
        ty: tensor_ty,
        mode: HirParamMode::Owned,
        span: span(),
    };
    let op = |value: u32, op: AirTensorOp, args: Vec<AirValueId>| crate::AirBinding {
        value: AirValueId(value),
        expr: AirExpr::TensorOp { op, args },
        ty: tensor_ty,
        span: span(),
        role: AirOriginRole::Primal,
    };
    AirFunction {
        id: AirFunctionId(0),
        source: crate::test_support::dummy_def_id(),
        name: crate::test_support::dummy_symbol(),
        params: vec![param(0, X), param(1, W), param(2, A), param(3, B)],
        body: crate::AirBlock::new(
            vec![
                op(4, AirTensorOp::Mul, vec![AirValueId(0), AirValueId(2)]),
                op(5, AirTensorOp::Tanh, vec![AirValueId(4)]),
                op(6, AirTensorOp::Mul, vec![AirValueId(5), AirValueId(3)]),
                op(7, AirTensorOp::Mul, vec![AirValueId(0), AirValueId(1)]),
                op(8, AirTensorOp::Add, vec![AirValueId(7), AirValueId(6)]),
            ],
            Some(AirValueId(8)),
            span(),
        ),
        return_ty: tensor_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// Whether the body reads `left` and `right` as the two operands of `op`.
fn reads_pair(
    companion: &AirFunction,
    op: AirTensorOp,
    left: AirValueId,
    right: AirValueId,
) -> bool {
    companion.body.bindings.iter().any(|binding| {
        matches!(
            &binding.expr,
            AirExpr::TensorOp { op: binding_op, args }
                if *binding_op == op
                    && args.as_slice() == [left, right]
        )
    })
}

/// Companion param values, in primal parameter order, then the residual and upstream.
fn param_values(companion: &AirFunction) -> Vec<AirValueId> {
    companion.params.iter().map(|param| param.value).collect()
}

fn slot_types(types: &TypeTable, companion: &AirFunction) -> Vec<TypeId> {
    match types.get(companion.return_ty) {
        Type::Tuple(elems) => elems.clone(),
        other => panic!("expected a tuple return, got {other:?}"),
    }
}

fn result_elems(companion: &AirFunction) -> Vec<AirValueId> {
    match &companion.body.bindings.last().expect("result binding").expr {
        AirExpr::Tuple(elems) => elems.clone(),
        other => panic!("expected a Tuple result, got {other:?}"),
    }
}

/// Count of `op` bindings in the body.
fn op_count(companion: &AirFunction, op: AirTensorOp) -> usize {
    companion
        .body
        .bindings
        .iter()
        .filter(|binding| matches!(&binding.expr, AirExpr::TensorOp { op: binding_op, .. } if *binding_op == op))
        .count()
}

/// The written `wrt` order is the companion's slot order, and slots exist only for it.
#[test]
fn ordered_selection_returns_slots_in_written_order() {
    let mut types = TypeTable::new();
    let x_ty = tensor_ty(&mut types, 4);
    let a_ty = tensor_ty(&mut types, 1);
    types.intern(radix_types::Type::Tuple(vec![a_ty, x_ty]));
    let mut primal = lora_primal(x_ty);
    primal.params[2].ty = a_ty;
    let mut names = AirNameAllocator::new();

    let companion = transform_reverse_ad_selected_ordered(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &[A, X],
        None,
    )
    .expect("a LoRA-shaped primal transforms under `wrt = [\"a\", \"x\"]`");

    // Distinct types for `a` and `x` prove written order (`[a_ty, x_ty]`), not declaration
    // order (`[x_ty, a_ty]`).
    assert_eq!(slot_types(&types, &companion), vec![a_ty, x_ty]);
    assert_eq!(result_elems(&companion).len(), 2);
}

/// Under a selection the frozen weight gets no cotangent, the forward products no live VJP
/// reads are not replayed, and the `tanh` input its VJP reads stays available.
#[test]
fn ordered_selection_prunes_dead_cotangent_and_dead_replay() {
    let mut types = TypeTable::new();
    let tensor_ty = tensor_ty(&mut types, 4);
    intern_companion_types(&mut types, tensor_ty, &[2, 4]);
    let primal = lora_primal(tensor_ty);
    let types = types;
    let mut names = AirNameAllocator::new();

    let full = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("the default companion differentiates every parameter");
    let selected = transform_reverse_ad_selected_ordered(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &[A, X],
        None,
    )
    .expect("the selected companion transforms");

    let full_values = param_values(&full);
    let values = param_values(&selected);

    // Default ABI is untouched: four slots in declaration order, every forward product replayed.
    assert_eq!(slot_types(&types, &full), vec![tensor_ty; 4]);
    assert!(reads_pair(
        &full,
        AirTensorOp::Mul,
        full_values[0],
        full_values[1]
    ));

    // Default ABI is untouched: four slots in declaration order, every forward product replayed.
    assert_eq!(slot_types(&types, &full), vec![tensor_ty; 4]);
    assert!(reads_pair(
        &full,
        AirTensorOp::Mul,
        full_values[0],
        full_values[1]
    ));
    assert_eq!(op_count(&full, AirTensorOp::Tanh), 1);
    assert_eq!(
        op_count(&full, AirTensorOp::Add),
        2,
        "the replayed sum and the gradient sum"
    );

    // Dead replay: `x ⊙ w` feeds only the sum, whose VJP reads neither operand, so
    // it is not replayed. `dx` still reads the frozen weight `w` directly.
    assert!(!reads_pair(
        &selected,
        AirTensorOp::Mul,
        values[0],
        values[1]
    ));
    assert!(reads_pair(
        &selected,
        AirTensorOp::Mul,
        values[0],
        values[2]
    ));
    let weight = values[1];
    let dx_reads_weight = selected.body.bindings.iter().any(|binding| {
        matches!(&binding.expr, AirExpr::TensorOp { op, args }
                if *op == AirTensorOp::Mul && args.len() == 2 && args.contains(&weight))
    });
    assert!(
        dx_reads_weight,
        "dx = dy ⊙ w propagates through the unselected weight"
    );
    // The VJP recomputes tanh from its input, so its forward output is dead;
    // the sum is not replayed either, leaving only the gradient `Add`.
    assert_eq!(op_count(&selected, AirTensorOp::Tanh), 0);
    assert_eq!(
        op_count(&selected, AirTensorOp::Add),
        1,
        "only the gradient sum remains"
    );
    assert!(
        op_count(&selected, AirTensorOp::Mul) < op_count(&full, AirTensorOp::Mul),
        "the frozen weight gets no product of its own"
    );
}

/// `x ⊙ w + tanh(x ⊙ a) ⊙ b + (x ⊙ w) ⊙ b`: a frozen base product that feeds two
/// sums, so different selections keep different forward intermediates.
fn branching_primal(tensor_ty: TypeId) -> AirFunction {
    let mut primal = lora_primal(tensor_ty);
    let op = |value: u32, op: AirTensorOp, args: Vec<AirValueId>| crate::AirBinding {
        value: AirValueId(value),
        expr: AirExpr::TensorOp { op, args },
        ty: tensor_ty,
        span: span(),
        role: AirOriginRole::Primal,
    };
    primal.body.bindings.truncate(4);
    primal
        .body
        .bindings
        .push(op(8, AirTensorOp::Add, vec![AirValueId(7), AirValueId(6)]));
    primal
        .body
        .bindings
        .push(op(9, AirTensorOp::Mul, vec![AirValueId(7), AirValueId(3)]));
    primal
        .body
        .bindings
        .push(op(10, AirTensorOp::Add, vec![AirValueId(8), AirValueId(9)]));
    primal.body.result = Some(AirValueId(10));
    primal
}

/// The values of the replayed forward bindings a companion keeps, in order. They
/// are the leading run of bindings: replay precedes every reverse-walk emission.
fn retained_replays(companion: &AirFunction, replay_values: &[AirValueId]) -> Vec<AirValueId> {
    let retained: Vec<AirValueId> = companion
        .body
        .bindings
        .iter()
        .take_while(|binding| replay_values.contains(&binding.value))
        .map(|binding| binding.value)
        .collect();
    assert!(
        companion
            .body
            .bindings
            .iter()
            .skip(retained.len())
            .all(|binding| !replay_values.contains(&binding.value)),
        "a replayed binding followed a gradient binding"
    );
    retained
}

/// A selected companion replays exactly the forward intermediates a live VJP
/// reads: the product the `tanh` VJP reads and, when `b` is selected, its output,
/// the base product only when `b` is selected, and nothing for the frozen weight.
#[test]
fn selected_companion_keeps_exactly_the_live_forward_intermediates() {
    let mut types = TypeTable::new();
    let tensor_ty = tensor_ty(&mut types, 4);
    intern_companion_types(&mut types, tensor_ty, &[1, 2, 4]);
    let types = types;
    let primal = branching_primal(tensor_ty);

    let full = transform_reverse_ad(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("the default companion differentiates every parameter");
    // The default companion replays every forward binding, so its leading run
    // names the replayed values a selected companion shares.
    let replay_values: Vec<AirValueId> = full.body.bindings[..primal.body.bindings.len()]
        .iter()
        .map(|binding| binding.value)
        .collect();
    assert_eq!(replay_values.len(), 7);
    assert_eq!(retained_replays(&full, &replay_values), replay_values);

    let cases: &[(&[DefId], &[AirValueId])] = &[
        (&[W], &[]),
        (&[A], &[replay_values[0]]),
        (&[X], &[replay_values[0]]),
        (
            &[B],
            &[replay_values[0], replay_values[1], replay_values[3]],
        ),
        (
            &[A, B],
            &[replay_values[0], replay_values[1], replay_values[3]],
        ),
    ];
    for (selected, expected) in cases {
        let companion = transform_reverse_ad_selected_ordered(
            &primal,
            &mut AirNameAllocator::new(),
            &types,
            &FxHashMap::default(),
            DefId(100),
            Symbol(42),
            &FxHashMap::default(),
            &FxHashMap::default(),
            selected,
            None,
        )
        .expect("the selected companion transforms");
        assert_eq!(param_values(&companion), param_values(&full));
        assert_eq!(
            retained_replays(&companion, &replay_values),
            *expected,
            "wrt = {selected:?}"
        );
    }
}

/// The expression tree of a gradient slot with companion params named and the
/// replay `r<i>` named by primal binding index, so two companions' accumulation
/// trees compare structurally.
fn render_slot(
    companion: &AirFunction,
    slot: AirValueId,
    param_names: &[&str],
    replay_values: &[AirValueId],
) -> String {
    fn render(
        expr: &AirExpr,
        defs: &FxHashMap<AirValueId, &AirExpr>,
        names: &FxHashMap<AirValueId, String>,
    ) -> String {
        match expr {
            AirExpr::Copy(value) => atom(*value, defs, names),
            AirExpr::Unary {
                op: crate::AirUnOp::Tanh,
                operand,
            } => format!("tanh({})", atom(*operand, defs, names)),
            AirExpr::Literal(AirLiteral::Float(value)) => format!("{value:?}"),
            AirExpr::Literal(AirLiteral::Int(value)) => format!("{value}"),
            AirExpr::TensorOp { op, args } => {
                let rendered: Vec<String> =
                    args.iter().map(|arg| atom(*arg, defs, names)).collect();
                match op {
                    AirTensorOp::Fill => rendered[1].clone(),
                    AirTensorOp::Tanh => format!("tanh({})", rendered[0]),
                    AirTensorOp::Add => format!("({} + {})", rendered[0], rendered[1]),
                    AirTensorOp::Sub => format!("({} - {})", rendered[0], rendered[1]),
                    AirTensorOp::Mul => format!("({} * {})", rendered[0], rendered[1]),
                    AirTensorOp::Div => format!("({} / {})", rendered[0], rendered[1]),
                    other => panic!("unexpected gradient op {other:?}"),
                }
            }
            other => panic!("unexpected gradient node {other:?}"),
        }
    }
    fn atom(
        value: AirValueId,
        defs: &FxHashMap<AirValueId, &AirExpr>,
        names: &FxHashMap<AirValueId, String>,
    ) -> String {
        names
            .get(&value)
            .cloned()
            .unwrap_or_else(|| render(defs[&value], defs, names))
    }

    let defs: FxHashMap<AirValueId, &AirExpr> = companion
        .body
        .bindings
        .iter()
        .map(|binding| (binding.value, &binding.expr))
        .collect();
    let mut names: FxHashMap<AirValueId, String> = FxHashMap::default();
    for (index, param) in companion.params.iter().enumerate() {
        let name = param_names.get(index).copied().unwrap_or("dy");
        names.insert(param.value, name.to_owned());
    }
    for (index, value) in replay_values.iter().enumerate() {
        names.insert(*value, format!("r{index}"));
    }
    names
        .get(&slot)
        .cloned()
        .unwrap_or_else(|| render(defs[&slot], &defs, &names))
}

/// Slots of `companion` rendered with companion params and replays named.
fn render_slots(
    companion: &AirFunction,
    param_names: &[&str],
    replay_values: &[AirValueId],
) -> Vec<String> {
    result_elems(companion)
        .iter()
        .map(|slot| render_slot(companion, *slot, param_names, replay_values))
        .collect()
}

/// A selected gradient keeps every live contribution in its accumulation order:
/// `dx` sums the base path and the adapter path in the order the default
/// companion sums them, and a gradient fed by an intermediate keeps that
/// intermediate's own sum whole.
#[test]
fn selected_gradient_keeps_live_accumulation_order() {
    let mut types = TypeTable::new();
    let tensor_ty = tensor_ty(&mut types, 4);
    intern_companion_types(&mut types, tensor_ty, &[1, 2, 3, 4]);
    let types = types;
    let primal = branching_primal(tensor_ty);
    let param_names = ["x", "w", "a", "b"];

    let full = transform_reverse_ad(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("the default companion differentiates every parameter");
    let replay_values: Vec<AirValueId> = full.body.bindings[..primal.body.bindings.len()]
        .iter()
        .map(|binding| binding.value)
        .collect();
    let full_slots: [String; 4] = render_slots(&full, &param_names, &replay_values)
        .try_into()
        .expect("the default companion returns four slots");
    let [dx, dw, da, db] = full_slots.each_ref().map(String::as_str);

    // `dx` adds the adapter path `dh ⊙ a` after the base path, whose cotangent
    // is itself the sum `dy ⊙ b + dy`; `db` sums the base product (replay r3)
    // before the adapter's `tanh` output (replay r1).
    assert_eq!(
        dx, "((((dy * b) + dy) * w) + (((dy * b) * (1.0 - (tanh(r0) * tanh(r0)))) * a))",
        "the default accumulation order, left to right"
    );
    assert_eq!(dw, "(((dy * b) + dy) * x)");
    assert_eq!(da, "(((dy * b) * (1.0 - (tanh(r0) * tanh(r0)))) * x)");
    assert_eq!(db, "((dy * r3) + (dy * r1))");

    for selected in [&[X][..], &[X, B], &[B, W, X], &[W, B, A, X]] {
        let companion = transform_reverse_ad_selected_ordered(
            &primal,
            &mut AirNameAllocator::new(),
            &types,
            &FxHashMap::default(),
            DefId(100),
            Symbol(42),
            &FxHashMap::default(),
            &FxHashMap::default(),
            selected,
            None,
        )
        .expect("the selected companion transforms");
        let expected: Vec<String> = selected
            .iter()
            .map(|source| match source {
                &X => dx,
                &W => dw,
                &A => da,
                &B => db,
                _ => unreachable!(),
            })
            .map(str::to_owned)
            .collect();
        assert_eq!(
            render_slots(&companion, &param_names, &replay_values),
            expected,
            "wrt = {selected:?}"
        );
    }
}
