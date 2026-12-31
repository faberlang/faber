//! Pure HIR view-retention and returned-parameter origin queries shared between
//! borrow-region inference (`radix-semantic-core`) and the borrow checker
//! (`radix-semantic-borrow`).

use crate::{Primitive, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirStatement,
    HirStatementKind,
};
use radix_intrinsics::lookup_method_for_type_id;
use radix_lexer::{Interner, Symbol};

/// Internal sentinel for the implicit receiver, never a parameter index.
pub const RECEIVER_ORIGIN: usize = usize::MAX;

/// Whether `ty` is a byte-list carrier (`lista<b8>` or `octeti`).
pub fn is_byte_list(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => {
            matches!(types.get(*element), Type::Bits(radix_types::BitsWidth::B8))
        }
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
        _ => false,
    }
}

/// Resolve a view-producing method's canonical intrinsic name, not its
/// localized source spelling. `None` means an unknown receiver or no matching
/// registry row; a method name alone never establishes view semantics.
pub fn tensor_view_method_name(
    receiver: &HirExpression,
    method: Symbol,
    arity: usize,
    types: &TypeTable,
    interner: &Interner,
) -> Option<&'static str> {
    let ty = receiver.ty?;
    let name = interner.strings().get(method.0 as usize)?;
    let entry = lookup_method_for_type_id(ty, types, name, arity)?;
    // A tensor/matrix receiver keeps the existing view methods. A byte list
    // also yields a borrowed view, but only through the sized byte view row:
    // the two-argument `sectio(lo, hi)` remains a fresh copy.
    if matches!(
        entry.mir_kind,
        radix_intrinsics::IntrinsicMirKind::ByteSliceView
    ) {
        let (_, inner) = types.peel_access_marker(ty);
        if is_byte_list(types, inner) {
            return Some(entry.faber_name);
        }
        return None;
    }
    let (_, inner) = types.peel_access_marker(ty);
    if !matches!(types.get(inner), Type::Tensor(_, _)) {
        return None;
    }
    Some(entry.faber_name)
}

/// Canonical tensor intrinsics that retain backing storage rather than
/// allocating independent values. Materialization deliberately is not here.
pub fn is_view_method_name(name: &str) -> bool {
    name == "__faber_glyph_transpose"
        || matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(name),
            Some(
                radix_intrinsics::IntrinsicId::Slice
                    | radix_intrinsics::IntrinsicId::Shift
                    | radix_intrinsics::IntrinsicId::Transpose
                    | radix_intrinsics::IntrinsicId::Permute
                    | radix_intrinsics::IntrinsicId::Reshape
                    | radix_intrinsics::IntrinsicId::Expanded
                    | radix_intrinsics::IntrinsicId::Edge
            )
        )
}

/// Whether `receiver` is a stable place whose backing storage can be borrowed
/// by `.bytes()` / `.octeti()`. A range index produces a copied substring
/// temporary; projections over it cannot recover the original receiver's storage.
pub fn stable_text_receiver(receiver: &HirExpression, types: &TypeTable) -> bool {
    match &receiver.kind {
        HirExpressionKind::Path(_) => true,
        HirExpressionKind::Field(base, _)
        | HirExpressionKind::Deref(base)
        | HirExpressionKind::Ref(_, base) => stable_text_receiver(base, types),
        HirExpressionKind::Index(base, index) => {
            !matches!(index.kind, HirExpressionKind::Range { .. })
                && !index.ty.is_some_and(|ty| {
                    matches!(
                        types.get(types.peel_access_marker(ty).1),
                        crate::Type::Range(..)
                    )
                })
                && stable_text_receiver(base, types)
        }
        _ => false,
    }
}

/// Whether a method call is a zero-copy text/ASCII byte view over a stable place.
pub fn is_stable_text_bytes_view_call(
    receiver: &HirExpression,
    method: Symbol,
    arity: usize,
    types: &TypeTable,
    interner: &Interner,
) -> bool {
    if arity != 0 || !stable_text_receiver(receiver, types) {
        return false;
    }
    let Some(ty) = receiver.ty else {
        return false;
    };
    let Some(name) = interner.strings().get(method.0 as usize) else {
        return false;
    };
    lookup_method_for_type_id(ty, types, name, 0).is_some_and(|entry| {
        matches!(
            entry.mir_kind,
            radix_intrinsics::IntrinsicMirKind::TextBytesView
        )
    })
}

/// Whether a method call retains its receiver's storage as a borrowed view.
pub fn method_retains_receiver_storage(
    receiver: &HirExpression,
    method: Symbol,
    arity: usize,
    types: &TypeTable,
    interner: &Interner,
) -> bool {
    tensor_view_method_name(receiver, method, arity, types, interner)
        .is_some_and(is_view_method_name)
        || is_stable_text_bytes_view_call(receiver, method, arity, types, interner)
}

/// Pure field path from a named root (`x.a.b` yields `(x, [a, b])`).
pub fn pure_place_key(expr: &HirExpression) -> Option<(DefId, Vec<Symbol>)> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some((*def_id, Vec::new())),
        HirExpressionKind::Field(object, name) => {
            let (root, mut path) = pure_place_key(object)?;
            path.push(*name);
            Some((root, path))
        }
        _ => None,
    }
}

/// Root named definition reached through fields, indexes, derefs, and non-null projections.
pub fn place_root_def_id(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
            place_root_def_id(object)
        }
        HirExpressionKind::Deref(inner) | HirExpressionKind::NonNull(inner, _) => {
            place_root_def_id(inner)
        }
        _ => None,
    }
}

pub fn returned_parameter_indexes_with_calls(
    func: &HirFunction,
    receiver: Option<DefId>,
    calls: &FxHashMap<DefId, FxHashSet<usize>>,
    methods: &FxHashMap<HirId, DefId>,
    types: &TypeTable,
    interner: &Interner,
    include_tail: bool,
) -> Option<FxHashSet<usize>> {
    let body = func.body.as_ref()?;
    let mut bindings: FxHashMap<_, _> = func
        .params
        .iter()
        .enumerate()
        .map(|(index, param)| {
            let mut source = FxHashSet::default();
            source.insert(index);
            (param.def_id, source)
        })
        .collect();
    if let Some(receiver) = receiver {
        bindings.insert(receiver, [RECEIVER_ORIGIN].into_iter().collect());
    }
    let mut collector = ReturnedParameterCollector {
        bindings,
        calls,
        methods,
        types,
        interner,
        complete: true,
        sources: FxHashSet::default(),
        saw_value_return: false,
        block_depth: 0,
    };
    collector.visit_block(body);
    if include_tail && let Some(tail) = &body.expr {
        collector.note_result(tail);
    }
    (collector.saw_value_return && collector.complete).then_some(collector.sources)
}

struct ReturnedParameterCollector<'a> {
    calls: &'a FxHashMap<DefId, FxHashSet<usize>>,
    methods: &'a FxHashMap<HirId, DefId>,
    types: &'a TypeTable,
    interner: &'a Interner,
    /// Current parameter-source possibilities for named bindings.
    bindings: FxHashMap<DefId, FxHashSet<usize>>,
    sources: FxHashSet<usize>,
    saw_value_return: bool,
    /// Every value return seen so far resolved to a tracked parameter source or
    /// a known-fresh collection literal.
    complete: bool,
    /// Root function body is depth one; deeper blocks may execute conditionally.
    block_depth: usize,
}

impl ReturnedParameterCollector<'_> {
    fn expression_sources(&self, expression: &HirExpression) -> Option<FxHashSet<usize>> {
        if let Some(root) = place_root_def_id(expression) {
            return self.bindings.get(&root).cloned();
        }
        match &expression.kind {
            HirExpressionKind::Call(callee, _, args, _) => {
                let HirExpressionKind::Path(id) = callee.kind else {
                    return None;
                };
                let indexes = self.calls.get(&id)?;
                if args.iter().any(|arg| arg.spread || arg.name.is_some()) {
                    return None;
                }
                let mut result = FxHashSet::default();
                for &index in indexes {
                    result.extend(self.expression_sources(&args.get(index)?.expr)?);
                }
                return Some(result);
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                if let Some(indexes) = self
                    .methods
                    .get(&expression.id)
                    .and_then(|id| self.calls.get(id))
                {
                    if args.iter().any(|arg| arg.spread || arg.name.is_some()) {
                        return None;
                    }
                    let mut result = FxHashSet::default();
                    for &index in indexes {
                        let source = if index == RECEIVER_ORIGIN {
                            receiver.as_ref()
                        } else {
                            &args.get(index)?.expr
                        };
                        result.extend(self.expression_sources(source)?);
                    }
                    return Some(result);
                }
                // Slice and other view intrinsics retain the receiver; they are
                // not summarized as user methods.
                if method_retains_receiver_storage(
                    receiver,
                    *method,
                    args.len(),
                    self.types,
                    self.interner,
                ) {
                    return self.expression_sources(receiver);
                }
            }
            HirExpressionKind::CallDefault { body, default, .. }
                if body
                    .statements
                    .iter()
                    .all(|stmt| matches!(stmt.kind, HirStatementKind::Pass)) =>
            {
                let body_expr = body.expr.as_deref()?;
                return match (
                    self.expression_sources(body_expr),
                    self.expression_sources(default),
                ) {
                    (Some(mut left), Some(right)) => {
                        left.extend(right);
                        Some(left)
                    }
                    // An argument-free unproven call (for example a throw-only
                    // callee) contributes no place; keep the default's tracked
                    // sources. Calls with arguments stay incomplete so possible
                    // parameter origins are not dropped.
                    (None, Some(right)) if self.is_argument_free_unproven_call(body_expr) => {
                        Some(right)
                    }
                    (Some(left), None) if self.is_argument_free_unproven_call(default) => {
                        Some(left)
                    }
                    _ => None,
                };
            }
            HirExpressionKind::If {
                then_block,
                then_catch: None,
                else_block: Some(other),
                ..
            } if then_block.statements.is_empty() && other.statements.is_empty() => {
                let mut sources = self.expression_sources(then_block.expr.as_deref()?)?;
                sources.extend(self.expression_sources(other.expr.as_deref()?)?);
                return Some(sources);
            }
            HirExpressionKind::Match { arms, .. } if !arms.is_empty() => {
                let mut sources = FxHashSet::default();
                for arm in arms {
                    sources.extend(self.expression_sources(&arm.body)?);
                }
                return Some(sources);
            }
            HirExpressionKind::Block(block) if block.statements.is_empty() => {
                return self.expression_sources(block.expr.as_deref()?);
            }
            _ => {}
        }
        // A collection literal allocates a new container. Its elements can be
        // borrowed values, but the container itself does not alias a list
        // argument passed to the function.
        matches!(expression.kind, HirExpressionKind::Array(_)).then(FxHashSet::default)
    }

    /// An argument-free call whose callee has no proven return-source summary.
    /// Method calls and calls with arguments are never treated this way: their
    /// receiver or actuals may still supply a returned parameter.
    fn is_argument_free_unproven_call(&self, expression: &HirExpression) -> bool {
        match &expression.kind {
            HirExpressionKind::Call(callee, _, args, _) => {
                args.is_empty()
                    && matches!(
                        &callee.kind,
                        HirExpressionKind::Path(id) if !self.calls.contains_key(id)
                    )
            }
            HirExpressionKind::MethodCall(..) => false,
            _ => false,
        }
    }

    fn note_result(&mut self, value: &HirExpression) {
        self.saw_value_return = true;
        if let Some(sources) = self.expression_sources(value) {
            self.sources.extend(sources);
        } else {
            self.complete = false;
        }
    }

    fn update_binding(&mut self, binding: DefId, value: &HirExpression) {
        if let Some(sources) = self.expression_sources(value) {
            self.bindings.insert(binding, sources);
        } else {
            self.bindings.remove(&binding);
        }
    }
}

impl HirVisitor for ReturnedParameterCollector<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        self.block_depth += 1;
        radix_hir::visit::walk_block(self, block);
        self.block_depth -= 1;
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        match &statement.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    self.update_binding(local.def_id, init);
                } else {
                    self.bindings.remove(&local.def_id);
                }
            }
            HirStatementKind::Expr(expression)
                if let HirExpressionKind::Assign(target, value) = &expression.kind
                    && self.block_depth == 1 =>
            {
                if let Some((binding, path)) = pure_place_key(target)
                    && path.is_empty()
                {
                    self.update_binding(binding, value);
                }
                self.visit_expr(value);
                return;
            }
            HirStatementKind::Return(value) => {
                if let Some(value) = value {
                    self.note_result(value);
                } else {
                    self.complete = false;
                }
            }
            _ => {}
        }
        radix_hir::visit::walk_stmt(self, statement);
    }

    fn visit_expr(&mut self, expression: &HirExpression) {
        if matches!(expression.kind, HirExpressionKind::Closure(..)) {
            return;
        }
        if matches!(expression.kind, HirExpressionKind::Assign(..)) {
            // An assignment nested in a branch, expression, or non-root block
            // cannot be applied in visitor order without a control-flow join.
            self.complete = false;
        }
        walk_expr(self, expression);
    }
}
