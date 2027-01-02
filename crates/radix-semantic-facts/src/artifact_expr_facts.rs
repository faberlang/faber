//! Recover and validate expression-keyed semantic facts from checked HIR.
//!
//! `TypeTable::scaled_contractions` and `TypeTable::tensor_permutations` are
//! keyed by module-local `HirId`s and omitted from the neutral HIR wire
//! formats. Like `Resolver::restore_artifact_sizes`, this module derives them
//! solely from validated HIR, types, and symbols (never from desired outputs
//! or probe-only metadata) and rejects missing, malformed, ambiguous, or
//! unproven sites instead of guessing.

use handroll::FxHashMap;
use radix_hir::visit::{
    HirVisitor, walk_block, walk_expr, walk_function, walk_item, walk_local, walk_space, walk_stmt,
};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirItem,
    HirItemKind, HirLiteral, HirLocalSize, HirModule, HirSpaceDecl, HirStatement, HirStatementKind,
    HirUnOp,
};
use radix_intrinsics::IntrinsicId;
use radix_lexer::{Interner, Symbol};
use radix_syntax::GenericParamKind;
use radix_types::scaled_contraction::{
    CountTerm, ScaledContraction, ScaledOperand, ScaledOrientation,
};
use radix_types::{AbsenceAwarePredicate, IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable};

use crate::axis_correspondence::resolve_tensor_axis_correspondence;
use crate::scaled_contraction::{GroupFacts, quotient_of, validate_scaled_contraction};

/// Failure to restore or validate expression-keyed semantic facts from HIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactExprFactError {
    /// Machine-readable violation identifier.
    pub issue: &'static str,
    /// Offending HIR expression or declaration ID.
    pub anchor: u32,
}

impl ArtifactExprFactError {
    fn new(issue: &'static str, anchor: u32) -> Self {
        Self { issue, anchor }
    }
}

/// Which side of `⋅` a `scaled` view occupies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScaledSide {
    Left,
    Right,
}

struct ScaledView<'a> {
    call: &'a HirExpression,
    receiver: &'a HirExpression,
    args: &'a [HirCallArg],
    transposed: bool,
    side: ScaledSide,
}

#[derive(Default)]
struct ExtractedExprFacts {
    scaled_contractions: FxHashMap<u32, Box<ScaledContraction>>,
    tensor_permutations: FxHashMap<u32, Vec<u8>>,
    absence_aware_predicates: FxHashMap<u32, AbsenceAwarePredicate>,
}

struct LocalGroupFacts {
    equal_counts: Vec<(CountTerm, CountTerm)>,
}

impl GroupFacts for LocalGroupFacts {
    fn proves_multiple_of(&self, k: &CountTerm, g: &CountTerm) -> Option<CountTerm> {
        self.equal_counts.iter().find_map(|(left, right)| {
            if left == k {
                quotient_of(right, g)
            } else if right == k {
                quotient_of(left, g)
            } else {
                None
            }
        })
    }
}

enum TypesRef<'a> {
    Shared(&'a TypeTable),
    Mutable(&'a mut TypeTable),
}

/// Restore validated `scaled_contractions` and `tensor_permutations` from a
/// checked HIR module into `types`.
///
/// Both maps are cleared before population so stale entries cannot survive.
/// Only validated HIR/type evidence is accepted; missing operand types,
/// unproven symbolic divisibility, ambiguous permutations, and conflicting
/// duplicate sites return an explicit error instead of guessing.
///
/// # Errors
/// Returns [`ArtifactExprFactError`] on the first invalid, missing, ambiguous,
/// or conflicting expression fact encountered in `hir`.
pub fn restore_artifact_expr_facts(
    hir: &HirModule,
    types: &mut TypeTable,
    interner: &Interner,
) -> Result<(), ArtifactExprFactError> {
    let mut overlay = None;
    let extracted = extract_expr_facts(hir, TypesRef::Mutable(types), &mut overlay, interner)?;
    types.scaled_contractions = extracted.scaled_contractions;
    types.tensor_permutations = extracted.tensor_permutations;
    types.absence_aware_predicates = extracted.absence_aware_predicates;
    Ok(())
}

/// Validate that externally supplied `scaled_contractions` and
/// `tensor_permutations` match the exact expression IDs and validated facts
/// reconstructed from `hir`, without mutating `types`.
///
/// Rejects missing, stale (extra), or mismatched entries deterministically by
/// ascending expression ID.
///
/// # Errors
/// Returns [`ArtifactExprFactError`] if HIR extraction fails or if either
/// supplied map differs from the reconstructed facts.
pub fn validate_artifact_expr_facts(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    scaled: &FxHashMap<u32, Box<ScaledContraction>>,
    permutations: &FxHashMap<u32, Vec<u8>>,
) -> Result<(), ArtifactExprFactError> {
    let mut scratch = None;
    let expected = extract_expr_facts(hir, TypesRef::Shared(types), &mut scratch, interner)?;
    compare_map(
        scaled,
        &expected.scaled_contractions,
        |a, b| scaled_contraction_eq(self_or_scratch(&scratch, types), a, b),
        "missing_scaled_contraction",
        "mismatched_scaled_contraction",
        "stale_scaled_contraction",
    )?;
    compare_map(
        permutations,
        &expected.tensor_permutations,
        |a, b| a == b,
        "missing_tensor_permutation",
        "mismatched_tensor_permutation",
        "stale_tensor_permutation",
    )?;
    Ok(())
}

fn self_or_scratch<'a>(scratch: &'a Option<TypeTable>, types: &'a TypeTable) -> &'a TypeTable {
    scratch.as_ref().unwrap_or(types)
}

/// Compare two scaled-contraction contracts structurally using `types.equals`
/// for arena type slots so equivalent `Tuple` index slots agree while any
/// operand, orientation, or evidence change is rejected.
pub fn scaled_contraction_eq(
    types: &TypeTable,
    left: &ScaledContraction,
    right: &ScaledContraction,
) -> bool {
    left.orientation == right.orientation
        && left.evidence == right.evidence
        && types.equals(left.peer, right.peer)
        && types.equals(left.element, right.element)
        && types.equals(left.operand.weights, right.operand.weights)
        && types.equals(left.operand.scales, right.operand.scales)
        && match (left.operand.biases, right.operand.biases) {
            (None, None) => true,
            (Some(a), Some(b)) => types.equals(a, b),
            _ => false,
        }
}

fn compare_map<V>(
    actual: &FxHashMap<u32, V>,
    expected: &FxHashMap<u32, V>,
    eq: impl Fn(&V, &V) -> bool,
    missing_issue: &'static str,
    mismatch_issue: &'static str,
    stale_issue: &'static str,
) -> Result<(), ArtifactExprFactError> {
    let mut expected_keys: Vec<u32> = expected.keys().copied().collect();
    expected_keys.sort_unstable();
    for key in expected_keys {
        match (actual.get(&key), expected.get(&key)) {
            (None, _) => return Err(ArtifactExprFactError::new(missing_issue, key)),
            (Some(found), Some(want)) if !eq(found, want) => {
                return Err(ArtifactExprFactError::new(mismatch_issue, key));
            }
            _ => {}
        }
    }
    let mut extra_keys: Vec<u32> = actual
        .keys()
        .copied()
        .filter(|key| !expected.contains_key(key))
        .collect();
    extra_keys.sort_unstable();
    if let Some(stale) = extra_keys.first().copied() {
        return Err(ArtifactExprFactError::new(stale_issue, stale));
    }
    Ok(())
}

fn extract_expr_facts<'a>(
    hir: &HirModule,
    types: TypesRef<'a>,
    scratch: &'a mut Option<TypeTable>,
    interner: &'a Interner,
) -> Result<ExtractedExprFacts, ArtifactExprFactError> {
    let mut const_ints = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Constant(constant) = &item.kind
            && constant.statica.is_some()
            && !constant.mutable
            && let Some(value) = eval_positive_const(&constant.value, &const_ints)
        {
            const_ints.insert(item.def_id, value);
        }
    }

    let mut walker = ExprFactWalker {
        types,
        scratch,
        interner,
        facts: ExtractedExprFacts::default(),
        size_params: FxHashMap::default(),
        const_ints,
        group_facts: LocalGroupFacts {
            equal_counts: Vec::new(),
        },
        in_query_predicate: false,
        error: None,
    };
    for item in &hir.items {
        walker.visit_item(item);
    }
    if let Some(entry) = &hir.entry {
        walker.visit_block(entry);
    }
    if let Some(error) = walker.error {
        return Err(error);
    }
    Ok(walker.facts)
}

fn eval_positive_const(expr: &HirExpression, const_ints: &FxHashMap<DefId, u64>) -> Option<u64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) if *value > 0 => Some(*value),
        HirExpressionKind::Path(def_id) => const_ints.get(def_id).copied(),
        HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
            eval_positive_const(lhs, const_ints)?.checked_mul(eval_positive_const(rhs, const_ints)?)
        }
        _ => None,
    }
}

/// Peel access markers and acyclic type aliases without mutating the arena.
fn peel_carrier(types: &TypeTable, mut ty: TypeId) -> TypeId {
    for _ in 0..64 {
        let next = types.peel_access_marker(ty).1;
        match types.get(next) {
            Type::Alias(_, inner) if *inner != next => ty = *inner,
            _ => return next,
        }
    }
    ty
}

fn is_none_carrier(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(peel_carrier(types, ty)),
        Type::Primitive(Primitive::None)
    )
}

fn peel_query_predicate_wrappers(mut expr: &HirExpression) -> &HirExpression {
    loop {
        match &expr.kind {
            HirExpressionKind::Ascribe { source: inner, .. }
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Deref(inner) => expr = inner,
            _ => return expr,
        }
    }
}

fn absence_aware_field_inner(types: &TypeTable, expr: &HirExpression) -> Option<TypeId> {
    let ty = expr.ty?;
    let inner = types.nullable_inner(types.peel_access_marker(ty).1)?;
    let peeled = peel_query_predicate_wrappers(expr);
    let HirExpressionKind::Index(object, _) = &peeled.kind else {
        return None;
    };
    let obj_ty = peel_carrier(types, object.ty?);
    match types.get(obj_ty) {
        Type::Field { element, .. } => {
            let elem_inner = types.nullable_inner(types.peel_access_marker(*element).1)?;
            if types.equals(elem_inner, inner) {
                Some(inner)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn scaled_view<'a>(
    expr: &'a HirExpression,
    side: ScaledSide,
    interner: &Interner,
) -> Option<ScaledView<'a>> {
    let (target, transposed) = match &expr.kind {
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if interner.resolve(*method) == "transpose" && args.is_empty() =>
        {
            (receiver.as_ref(), true)
        }
        _ => (expr, false),
    };
    match &target.kind {
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if interner.resolve(*method) == "scaled" =>
        {
            Some(ScaledView {
                call: target,
                receiver: receiver.as_ref(),
                args: args.as_slice(),
                transposed,
                side,
            })
        }
        _ => None,
    }
}

fn insert_unique<V: PartialEq>(
    map: &mut FxHashMap<u32, V>,
    key: u32,
    value: V,
    issue: &'static str,
) -> Result<(), ArtifactExprFactError> {
    if let Some(existing) = map.get(&key) {
        if existing != &value {
            return Err(ArtifactExprFactError::new(issue, key));
        }
        return Ok(());
    }
    map.insert(key, value);
    Ok(())
}

struct ExprFactWalker<'a> {
    types: TypesRef<'a>,
    scratch: &'a mut Option<TypeTable>,
    interner: &'a Interner,
    facts: ExtractedExprFacts,
    size_params: FxHashMap<DefId, Symbol>,
    const_ints: FxHashMap<DefId, u64>,
    group_facts: LocalGroupFacts,
    in_query_predicate: bool,
    error: Option<ArtifactExprFactError>,
}

impl ExprFactWalker<'_> {
    fn active_types(&self) -> &TypeTable {
        if let Some(types) = self.scratch.as_ref() {
            return types;
        }
        match &self.types {
            TypesRef::Shared(types) => types,
            TypesRef::Mutable(types) => types,
        }
    }

    fn tensor_type_for_weights(&mut self, ty: TypeId) -> TypeId {
        let (element, shape) = match self.active_types().get(ty) {
            Type::Matrix(element, shape) => (*element, *shape),
            _ => return ty,
        };
        match &mut self.types {
            TypesRef::Mutable(types) => types.tensor_with_shape(element, shape),
            TypesRef::Shared(types) => {
                let scratch = self.scratch.get_or_insert_with(|| (*types).clone());
                scratch.tensor_with_shape(element, shape)
            }
        }
    }

    fn fail(&mut self, error: ArtifactExprFactError) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    fn collect_size_param_product(
        &self,
        expr: &HirExpression,
        coefficient: &mut u64,
        factors: &mut Vec<Symbol>,
    ) -> Option<()> {
        match &expr.kind {
            HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
                self.collect_size_param_product(lhs, coefficient, factors)?;
                self.collect_size_param_product(rhs, coefficient, factors)
            }
            HirExpressionKind::Literal(HirLiteral::Int(value)) if *value > 0 => {
                *coefficient = coefficient.checked_mul(*value)?;
                Some(())
            }
            HirExpressionKind::Path(def_id) => {
                if let Some(&symbol) = self.size_params.get(def_id) {
                    factors.push(symbol);
                    return Some(());
                }
                let value = self.const_ints.get(def_id).copied()?;
                *coefficient = coefficient.checked_mul(value)?;
                Some(())
            }
            _ => None,
        }
    }

    fn size_param_product(&self, expr: &HirExpression) -> Option<CountTerm> {
        let mut coefficient = 1_u64;
        let mut factors = Vec::new();
        self.collect_size_param_product(expr, &mut coefficient, &mut factors)?;
        factors.sort_unstable_by_key(|symbol| symbol.0);
        Some(CountTerm {
            coefficient,
            factors,
        })
    }

    fn count_product_refinement(
        &self,
        cond: &HirExpression,
    ) -> (Vec<(CountTerm, CountTerm)>, Vec<(CountTerm, CountTerm)>) {
        match &cond.kind {
            HirExpressionKind::Binary(HirBinOp::And, lhs, rhs) => {
                let (mut then_facts, _) = self.count_product_refinement(lhs);
                let (rhs_then, _) = self.count_product_refinement(rhs);
                then_facts.extend(rhs_then);
                (then_facts, Vec::new())
            }
            HirExpressionKind::Binary(HirBinOp::Or, lhs, rhs) => {
                let (_, mut else_facts) = self.count_product_refinement(lhs);
                let (_, rhs_else) = self.count_product_refinement(rhs);
                else_facts.extend(rhs_else);
                (Vec::new(), else_facts)
            }
            HirExpressionKind::Unary(HirUnOp::Not, inner) => {
                let (then_facts, else_facts) = self.count_product_refinement(inner);
                (else_facts, then_facts)
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let equality_on_true = match op {
                    HirBinOp::Eq | HirBinOp::StrictEq => true,
                    HirBinOp::NotEq | HirBinOp::StrictNotEq => false,
                    _ => return (Vec::new(), Vec::new()),
                };
                let (Some(left), Some(right)) =
                    (self.size_param_product(lhs), self.size_param_product(rhs))
                else {
                    return (Vec::new(), Vec::new());
                };
                if left == right || (left.factors.is_empty() && right.factors.is_empty()) {
                    return (Vec::new(), Vec::new());
                }
                if equality_on_true {
                    (vec![(left, right)], Vec::new())
                } else {
                    (Vec::new(), vec![(left, right)])
                }
            }
            _ => (Vec::new(), Vec::new()),
        }
    }

    fn record_scaled_dot(
        &mut self,
        expr: &HirExpression,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) {
        let left = scaled_view(lhs, ScaledSide::Left, self.interner);
        let right = scaled_view(rhs, ScaledSide::Right, self.interner);
        let (view, peer) = match (left, right) {
            (None, None) => return,
            (Some(view), None) => (view, rhs),
            (None, Some(view)) => (view, lhs),
            (Some(_), Some(_)) => {
                self.fail(ArtifactExprFactError::new(
                    "invalid_scaled_contraction",
                    expr.id.0,
                ));
                return;
            }
        };
        if !(1..=2).contains(&view.args.len()) {
            self.fail(ArtifactExprFactError::new(
                "invalid_scaled_contraction",
                view.call.id.0,
            ));
            return;
        }
        let Some(raw_peer_ty) = peer.ty else {
            self.fail(ArtifactExprFactError::new(
                "missing_scaled_operand_type",
                peer.id.0,
            ));
            return;
        };
        let Some(raw_weights_ty) = view.receiver.ty else {
            self.fail(ArtifactExprFactError::new(
                "missing_scaled_operand_type",
                view.receiver.id.0,
            ));
            return;
        };
        let mut raw_arg_tys = Vec::with_capacity(view.args.len());
        for arg in view.args {
            let Some(ty) = arg.expr.ty else {
                self.fail(ArtifactExprFactError::new(
                    "missing_scaled_operand_type",
                    arg.expr.id.0,
                ));
                return;
            };
            raw_arg_tys.push(ty);
        }
        let Some(&raw_scales_ty) = raw_arg_tys.first() else {
            self.fail(ArtifactExprFactError::new(
                "invalid_scaled_contraction",
                view.call.id.0,
            ));
            return;
        };
        let peer_ty = peel_carrier(self.active_types(), raw_peer_ty);
        let weights_ty = peel_carrier(self.active_types(), raw_weights_ty);
        let weights_ty = self.tensor_type_for_weights(weights_ty);
        let scales_ty = peel_carrier(self.active_types(), raw_scales_ty);
        let biases_ty = raw_arg_tys
            .get(1)
            .copied()
            .map(|ty| peel_carrier(self.active_types(), ty));
        let operand = ScaledOperand {
            weights: weights_ty,
            scales: scales_ty,
            biases: biases_ty,
        };
        let orientation = match (view.side, view.transposed) {
            (ScaledSide::Left, false) => ScaledOrientation::Left,
            (ScaledSide::Left, true) => ScaledOrientation::TransposedLeft,
            (ScaledSide::Right, true) => ScaledOrientation::TransposedRight,
            (ScaledSide::Right, false) => ScaledOrientation::UntransposedRight,
        };
        let validated = validate_scaled_contraction(
            self.active_types(),
            operand,
            peer_ty,
            orientation,
            &self.group_facts,
        );
        match validated {
            Ok(contract) => {
                if let Err(err) = insert_unique(
                    &mut self.facts.scaled_contractions,
                    view.call.id.0,
                    Box::new(contract),
                    "conflicting_scaled_contraction",
                ) {
                    self.fail(err);
                }
            }
            Err(_) => {
                self.fail(ArtifactExprFactError::new(
                    "invalid_scaled_contraction",
                    view.call.id.0,
                ));
            }
        }
    }

    fn record_tensor_permute(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
    ) {
        if self.interner.resolve(method) != IntrinsicId::Permute.canonical_key() {
            return;
        }
        let Some(raw_receiver_ty) = receiver.ty else {
            self.fail(ArtifactExprFactError::new(
                "missing_permute_receiver_type",
                receiver.id.0,
            ));
            return;
        };
        let receiver_ty = peel_carrier(self.active_types(), raw_receiver_ty);
        if !matches!(self.active_types().get(receiver_ty), Type::Tensor(_, _)) {
            return;
        }
        if !args.is_empty() {
            self.fail(ArtifactExprFactError::new(
                "invalid_tensor_permutation",
                expr.id.0,
            ));
            return;
        }
        let Some(result_ty) = expr.ty else {
            self.fail(ArtifactExprFactError::new(
                "missing_permute_result_type",
                expr.id.0,
            ));
            return;
        };
        let types = self.active_types();
        let size_of = |index: IndexId| match types.get_index(index) {
            IndexExpr::Param(name) => Some(DefId(name.0)),
            _ => None,
        };
        let Ok(map) =
            resolve_tensor_axis_correspondence(raw_receiver_ty, result_ty, types, size_of, size_of)
        else {
            self.fail(ArtifactExprFactError::new(
                "invalid_tensor_permutation",
                receiver.id.0,
            ));
            return;
        };
        let Ok(encoded) = map
            .as_slice()
            .iter()
            .map(|&axis| u8::try_from(axis))
            .collect::<Result<Vec<_>, _>>()
        else {
            self.fail(ArtifactExprFactError::new(
                "tensor_permutation_rank_overflow",
                receiver.id.0,
            ));
            return;
        };
        if let Err(err) = insert_unique(
            &mut self.facts.tensor_permutations,
            receiver.id.0,
            encoded,
            "conflicting_tensor_permutation",
        ) {
            self.fail(err);
        }
    }

    fn with_type_params(
        &mut self,
        params: &[radix_hir::HirTypeParam],
        reset_params: bool,
        reset_facts: bool,
        f: impl FnOnce(&mut Self),
    ) {
        let saved_params = self.size_params.clone();
        let saved_facts = reset_facts.then(|| std::mem::take(&mut self.group_facts.equal_counts));
        if reset_params {
            self.size_params.clear();
        }
        for param in params {
            if param.kind == GenericParamKind::Size {
                self.size_params.insert(param.def_id, param.name);
            }
        }
        f(self);
        self.size_params = saved_params;
        if let Some(facts) = saved_facts {
            self.group_facts.equal_counts = facts;
        }
    }

    fn with_count_facts(&mut self, added: Vec<(CountTerm, CountTerm)>, f: impl FnOnce(&mut Self)) {
        let saved = self.group_facts.equal_counts.len();
        self.group_facts.equal_counts.extend(added);
        f(self);
        self.group_facts.equal_counts.truncate(saved);
    }

    fn with_query_predicate(&mut self, armed: bool, f: impl FnOnce(&mut Self)) {
        let prev = std::mem::replace(&mut self.in_query_predicate, armed);
        f(self);
        self.in_query_predicate = prev;
    }

    fn record_absence_aware_predicate(
        &mut self,
        expr: &HirExpression,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) {
        if !self.in_query_predicate {
            return;
        }
        let types = self.active_types();
        let sides = match op {
            HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Lt
            | HirBinOp::LtEq
            | HirBinOp::Gt
            | HirBinOp::GtEq => {
                if lhs.ty.is_some_and(|ty| is_none_carrier(types, ty))
                    || rhs.ty.is_some_and(|ty| is_none_carrier(types, ty))
                    || matches!(lhs.kind, HirExpressionKind::Literal(HirLiteral::Nil))
                    || matches!(rhs.kind, HirExpressionKind::Literal(HirLiteral::Nil))
                {
                    return;
                }
                let lhs_flag = absence_aware_field_inner(types, lhs).is_some();
                let rhs_flag = absence_aware_field_inner(types, rhs).is_some();
                if !(lhs_flag || rhs_flag) {
                    return;
                }
                AbsenceAwarePredicate {
                    lhs: lhs_flag,
                    rhs: rhs_flag,
                }
            }
            HirBinOp::Between | HirBinOp::NotBetween => {
                if absence_aware_field_inner(types, rhs).is_none() {
                    return;
                }
                AbsenceAwarePredicate {
                    lhs: false,
                    rhs: true,
                }
            }
            HirBinOp::Contains | HirBinOp::NotContains => {
                if absence_aware_field_inner(types, lhs).is_none() {
                    return;
                }
                AbsenceAwarePredicate {
                    lhs: true,
                    rhs: false,
                }
            }
            _ => return,
        };
        if let Err(err) = insert_unique(
            &mut self.facts.absence_aware_predicates,
            expr.id.0,
            sides,
            "conflicting_absence_aware_predicate",
        ) {
            self.fail(err);
        }
    }
}

impl HirVisitor for ExprFactWalker<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if self.error.is_some() {
            return;
        }
        match &item.kind {
            HirItemKind::Function(func) => {
                self.with_type_params(&func.type_params, true, true, |walker| {
                    walk_item(walker, item);
                });
            }
            HirItemKind::Struct(strukt) => {
                self.with_type_params(&strukt.type_params, true, true, |walker| {
                    walk_item(walker, item);
                });
            }
            _ => walk_item(self, item),
        }
    }

    fn visit_space(&mut self, space: &HirSpaceDecl) {
        if self.error.is_some() {
            return;
        }
        self.with_type_params(&space.type_params, true, true, |walker| {
            walk_space(walker, space);
        });
    }

    fn visit_function(&mut self, func: &HirFunction) {
        if self.error.is_some() {
            return;
        }
        self.with_type_params(&func.type_params, false, true, |walker| {
            walk_function(walker, func);
        });
    }

    fn visit_block(&mut self, block: &HirBlock) {
        if self.error.is_some() {
            return;
        }
        let saved_facts = self.group_facts.equal_counts.len();
        let saved_consts = self.const_ints.clone();
        walk_block(self, block);
        self.group_facts.equal_counts.truncate(saved_facts);
        self.const_ints = saved_consts;
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.error.is_some() {
            return;
        }
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                walk_local(self, local);
                if local.size == HirLocalSize::Static
                    && let Some(init) = &local.init
                    && let Some(value) = eval_positive_const(init, &self.const_ints)
                {
                    self.const_ints.insert(local.def_id, value);
                }
            }
            HirStatementKind::Expr(expr) => {
                self.visit_expr(expr);
                if let HirExpressionKind::Assert(cond, _) = &expr.kind {
                    let (then_facts, _) = self.count_product_refinement(cond);
                    self.group_facts.equal_counts.extend(then_facts);
                }
            }
            HirStatementKind::Guard(guard) => {
                for clause in &guard.clauses {
                    self.visit_expr(&clause.cond);
                    let (then_facts, _) = self.count_product_refinement(&clause.cond);
                    self.with_count_facts(then_facts, |walker| {
                        walker.visit_block(&clause.body);
                    });
                }
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.error.is_some() {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Binary(HirBinOp::Dot, lhs, rhs) => {
                self.record_scaled_dot(expr, lhs, rhs);
                if self.error.is_some() {
                    return;
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::Binary(HirBinOp::And, lhs, rhs) => {
                self.visit_expr(lhs);
                let (then_facts, _) = self.count_product_refinement(lhs);
                self.with_count_facts(then_facts, |walker| {
                    walker.visit_expr(rhs);
                });
            }
            HirExpressionKind::Binary(HirBinOp::Or, lhs, rhs) => {
                self.visit_expr(lhs);
                let (_, else_facts) = self.count_product_refinement(lhs);
                self.with_count_facts(else_facts, |walker| {
                    walker.visit_expr(rhs);
                });
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                self.record_absence_aware_predicate(expr, *op, lhs, rhs);
                if self.error.is_some() {
                    return;
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::For {
                coordinates,
                binding: def_id,
                binding_name: name,
                iter,
                guard,
                filter,
                body: block,
                ..
            } => {
                for (coordinate_def_id, coordinate_name) in coordinates {
                    self.visit_def(*coordinate_def_id, *coordinate_name);
                }
                self.visit_def(*def_id, *name);
                self.visit_expr(iter);
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.with_query_predicate(true, |walker| walker.visit_expr(filter));
                }
                self.visit_block(block);
            }
            HirExpressionKind::ForLockstep {
                sources,
                coordinates,
                bindings,
                guard,
                filter,
                body,
                ..
            } => {
                for (coordinate_def_id, coordinate_name) in coordinates {
                    self.visit_def(*coordinate_def_id, *coordinate_name);
                }
                for (binding_def_id, binding_name) in bindings {
                    self.visit_def(*binding_def_id, *binding_name);
                }
                for source in sources {
                    self.visit_expr(source);
                }
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.with_query_predicate(true, |walker| walker.visit_expr(filter));
                }
                self.visit_block(body);
            }
            HirExpressionKind::Reduction {
                source,
                lockstep,
                coordinates,
                walk_coordinates,
                group,
                binding,
                filter,
                body,
                identity,
                prelude,
                raw_binding,
                ..
            } => {
                for (id, name) in coordinates.iter().chain(walk_coordinates) {
                    self.visit_def(*id, *name);
                }
                if let Some((id, name)) = binding {
                    self.visit_def(*id, *name);
                }
                if let Some((id, name)) = raw_binding {
                    self.visit_def(*id, *name);
                }
                for extra in lockstep {
                    self.visit_def(extra.binding.0, extra.binding.1);
                    if let Some((id, name)) = extra.raw_binding {
                        self.visit_def(id, name);
                    }
                }
                for stmt in prelude {
                    self.visit_stmt(stmt);
                }
                self.visit_expr(source);
                for extra in lockstep {
                    self.visit_expr(&extra.source);
                }
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                if let Some(filter) = filter {
                    self.with_query_predicate(true, |walker| walker.visit_expr(filter));
                }
                if let Some(body) = body {
                    self.visit_block(body);
                }
                if let Some(identity) = identity {
                    self.visit_expr(identity);
                }
            }
            HirExpressionKind::Closure(_, _, _, _) => {
                self.with_query_predicate(false, |walker| walk_expr(walker, expr));
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.record_tensor_permute(expr, receiver, *method, args);
                if self.error.is_some() {
                    return;
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.visit_expr(cond);
                let (then_facts, else_facts) = self.count_product_refinement(cond);
                self.with_count_facts(then_facts, |walker| {
                    walker.visit_block(then_block);
                    if let Some(catch) = then_catch {
                        walker.visit_cape(catch);
                    }
                });
                if let Some(else_block) = else_block {
                    self.with_count_facts(else_facts, |walker| {
                        walker.visit_block(else_block);
                    });
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}
