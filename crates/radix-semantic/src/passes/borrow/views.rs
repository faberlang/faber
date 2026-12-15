//! Tensor-view, access-view, and receiver-mutation classification for the borrow checker.
//!
//! Pure queries over HIR expressions, `TypeTable`, and the current body's
//! view-origin table. Neither mutates borrow state nor emits diagnostics; the
//! traversal and call-checking modules consume these predicates to enforce
//! read-only views, non-escaping tensor views, and receiver write rules.

use super::super::tensor_window::{
    leading_axis_receiver, sized_slice_receiver, writable_window_receiver,
};
use super::BorrowChecker;
use super::state::BindingFlags;
use crate::{Primitive, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::{is_mutating_receiver, lookup_method_for_type_id};
use radix_lexer::{Span, Symbol};

/// Whether `ty` is a byte-list carrier (`lista<b8>` or `octeti`).
pub(super) fn is_byte_list(types: &TypeTable, ty: TypeId) -> bool {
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
pub(super) fn tensor_view_method_name(
    receiver: &HirExpression,
    method: Symbol,
    arity: usize,
    types: &TypeTable,
    interner: &radix_lexer::Interner,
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
pub(super) fn is_view_method_name(name: &str) -> bool {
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
pub(super) fn stable_text_receiver(receiver: &HirExpression, types: &TypeTable) -> bool {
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
pub(super) fn is_stable_text_bytes_view_call(
    receiver: &HirExpression,
    method: Symbol,
    arity: usize,
    types: &TypeTable,
    interner: &radix_lexer::Interner,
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
pub(super) fn method_retains_receiver_storage(
    receiver: &HirExpression,
    method: Symbol,
    arity: usize,
    types: &TypeTable,
    interner: &radix_lexer::Interner,
) -> bool {
    tensor_view_method_name(receiver, method, arity, types, interner)
        .is_some_and(is_view_method_name)
        || is_stable_text_bytes_view_call(receiver, method, arity, types, interner)
}

impl BorrowChecker<'_> {
    pub(super) fn is_view_ref_type(&self, ty: TypeId) -> bool {
        super::super::borrow_region::tracked_ref_view(self.types, ty)
    }

    pub(super) fn is_unbounded_byte_view_result(&self, expr: &HirExpression) -> bool {
        expr.ty
            .is_some_and(|ty| super::super::borrow_region::unbounded_byte_ref(self.types, ty))
    }
    /// Resolve a view-producing method's canonical intrinsic name, not its
    /// localized source spelling. `None` means an unknown receiver or no
    /// matching registry row; a method name alone never establishes view
    /// semantics.
    pub(super) fn tensor_view_method(
        &self,
        receiver: &HirExpression,
        method: Symbol,
        arity: usize,
    ) -> Option<&'static str> {
        tensor_view_method_name(receiver, method, arity, self.types, self.interner)
    }

    /// Canonical tensor intrinsics that retain backing storage rather than
    /// allocating independent values. Materialization deliberately is not here.
    pub(super) fn is_view_method(name: &str) -> bool {
        is_view_method_name(name)
    }

    /// Tensor or matrix results can carry tensor-view provenance through
    /// wrappers and branches; unknown result types do not enable that routing.
    pub(super) fn has_tensor_value_type(&self, expr: &HirExpression) -> bool {
        expr.ty.is_some_and(|ty| {
            let (_, inner) = self.types.peel_access_marker(ty);
            matches!(
                self.types.get(inner),
                Type::Tensor(_, _) | Type::Matrix(_, _)
            )
        })
    }

    /// A writable window must be directly on a named place, not on another
    /// view (including a local that retained a view's backing roots).
    pub(super) fn contiguous_window_root(&self, expr: &HirExpression) -> Option<DefId> {
        let receiver = writable_window_receiver(expr, self.types, self.interner)?;
        let root = self.window_receiver_root(receiver)?;
        if self.body.aliases.tensor_view_roots.contains_key(&root)
            || self.is_tensor_view(receiver)
            || !self.tensor_view_origins(receiver).is_empty()
        {
            return None;
        }
        Some(root)
    }

    /// A projection of another container can name storage, but another
    /// tensor bracket can already encode a strided view. Do not derive a
    /// writable window through it or through an asserted call result.
    fn window_receiver_root(&self, mut receiver: &HirExpression) -> Option<DefId> {
        loop {
            receiver = match &receiver.kind {
                HirExpressionKind::Path(root) => return Some(*root),
                HirExpressionKind::Field(base, _)
                | HirExpressionKind::Deref(base)
                | HirExpressionKind::NonNull(
                    base,
                    radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_),
                ) => base,
                HirExpressionKind::Index(base, _)
                | HirExpressionKind::NonNull(base, radix_hir::HirNonNullKind::Index(_))
                    if !base.ty.is_some_and(|ty| {
                        crate::tensor_bracket::is_tensor_type(self.types, ty)
                    }) =>
                {
                    base
                }
                _ => return None,
            };
        }
    }

    pub(super) fn value_window_receiver<'a>(
        &self,
        expr: &'a HirExpression,
    ) -> Option<&'a HirExpression> {
        leading_axis_receiver(expr, self.types)
            .or_else(|| sized_slice_receiver(expr, self.types, self.interner))
    }

    /// Whether this expression itself yields a borrowed tensor view. Element
    /// projections retain `tensor_view_origins`, but are not themselves views.
    pub(super) fn is_tensor_view(&self, expr: &HirExpression) -> bool {
        if self.value_window_receiver(expr).is_some() {
            return true;
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.body.aliases.tensor_view_roots.contains_key(def_id)
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => self
                .tensor_view_method(receiver, *method, args.len())
                .is_some_and(Self::is_view_method),
            HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value)
                if self.has_tensor_value_type(expr) =>
            {
                self.is_tensor_view(object)
            }
            HirExpressionKind::Block(block) if self.has_tensor_value_type(expr) => block
                .expr
                .as_deref()
                .is_some_and(|expr| self.is_tensor_view(expr)),
            HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right)
                if self.has_tensor_value_type(expr) =>
            {
                self.is_tensor_view(left) || self.is_tensor_view(right)
            }
            HirExpressionKind::If {
                then_block,
                else_block,
                ..
            } if self.has_tensor_value_type(expr) => {
                then_block
                    .expr
                    .as_deref()
                    .is_some_and(|expr| self.is_tensor_view(expr))
                    || else_block.as_ref().is_some_and(|block| {
                        block
                            .expr
                            .as_deref()
                            .is_some_and(|expr| self.is_tensor_view(expr))
                    })
            }
            HirExpressionKind::CallDefault { body, default, .. }
                if self.has_tensor_value_type(expr) =>
            {
                body.expr
                    .as_deref()
                    .is_some_and(|expr| self.is_tensor_view(expr))
                    || self.is_tensor_view(default)
            }
            HirExpressionKind::Ascribe { source, .. }
            | HirExpressionKind::Conversion { source, .. }
                if self.has_tensor_value_type(expr) =>
            {
                self.is_tensor_view(source)
            }
            _ => false,
        }
    }

    /// Detect a view itself or a view nested in supported aggregate literals.
    /// Storing such an aggregate would hide a nonescaping borrow, so callers
    /// reject it instead of recording a shallow binding-to-view entry.
    pub(super) fn stores_tensor_view(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Array(elements) => elements.iter().any(|element| match element {
                radix_hir::HirArrayElement::Expr(value)
                | radix_hir::HirArrayElement::Spread(value) => self.stores_tensor_view(value),
                radix_hir::HirArrayElement::Infer(_) => false,
            }),
            HirExpressionKind::Tuple(elements, _) => {
                elements.iter().any(|value| self.stores_tensor_view(value))
            }
            HirExpressionKind::Struct(_, fields) => fields
                .iter()
                .any(|(_, value)| self.stores_tensor_view(value)),
            HirExpressionKind::Ascribe {
                entries: Some(entries),
                ..
            } => entries.iter().any(|entry| {
                entry
                    .value
                    .as_ref()
                    .is_some_and(|value| self.stores_tensor_view(value))
            }),
            _ => self.is_tensor_view(expr),
        }
    }

    /// Find a bounded ref view stored directly or inside a literal aggregate.
    pub(super) fn stored_bounded_view<'expr>(
        &self,
        expr: &'expr HirExpression,
    ) -> Option<&'expr HirExpression> {
        match &expr.kind {
            HirExpressionKind::Array(elements) => {
                elements.iter().find_map(|element| match element {
                    radix_hir::HirArrayElement::Expr(value)
                    | radix_hir::HirArrayElement::Spread(value) => self.stored_bounded_view(value),
                    radix_hir::HirArrayElement::Infer(_) => None,
                })
            }
            HirExpressionKind::Tuple(elements, _) => elements
                .iter()
                .find_map(|value| self.stored_bounded_view(value)),
            HirExpressionKind::Struct(_, fields) => fields
                .iter()
                .find_map(|(_, value)| self.stored_bounded_view(value)),
            HirExpressionKind::Ascribe {
                source, entries, ..
            } => entries
                .as_ref()
                .and_then(|entries| {
                    entries.iter().find_map(|entry| {
                        entry
                            .value
                            .as_ref()
                            .and_then(|value| self.stored_bounded_view(value))
                    })
                })
                .or_else(|| self.stored_bounded_view(source)),
            HirExpressionKind::Block(block) => block
                .expr
                .as_deref()
                .and_then(|value| self.stored_bounded_view(value)),
            HirExpressionKind::If {
                then_block,
                then_catch,
                else_block,
                ..
            } => then_block
                .expr
                .as_deref()
                .and_then(|value| self.stored_bounded_view(value))
                .or_else(|| {
                    then_catch.as_ref().and_then(|catch| {
                        catch
                            .body
                            .expr
                            .as_deref()
                            .and_then(|value| self.stored_bounded_view(value))
                    })
                })
                .or_else(|| {
                    else_block.as_ref().and_then(|block| {
                        block
                            .expr
                            .as_deref()
                            .and_then(|value| self.stored_bounded_view(value))
                    })
                }),
            HirExpressionKind::Match { arms, .. } => arms
                .iter()
                .find_map(|arm| self.stored_bounded_view(&arm.body)),
            HirExpressionKind::CallDefault { body, default, .. } => body
                .expr
                .as_deref()
                .and_then(|value| self.stored_bounded_view(value))
                .or_else(|| self.stored_bounded_view(default)),
            HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right) => self
                .stored_bounded_view(left)
                .or_else(|| self.stored_bounded_view(right)),
            HirExpressionKind::Path(id)
                if self.body.aliases.bounded_view_roots.contains_key(id) =>
            {
                Some(expr)
            }
            _ if self.is_bounded_view_result(expr)
                && (Self::root_def_id(expr).is_some()
                    || matches!(
                        expr.kind,
                        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
                    )) =>
            {
                Some(expr)
            }
            _ => None,
        }
    }

    pub(super) fn is_bounded_view_result(&self, expr: &HirExpression) -> bool {
        expr.ty.is_some_and(|ty| self.is_view_ref_type(ty))
    }

    /// Find the relevant bound name for a view expression, when it has one.
    pub(super) fn bounded_view_diagnostic_root(view: &HirExpression) -> Option<DefId> {
        match &view.kind {
            HirExpressionKind::Call(callee, ..) | HirExpressionKind::MethodCall(callee, ..) => {
                Self::root_def_id(callee)
            }
            _ => Self::root_def_id(view),
        }
    }

    /// Report the name of the view, rather than that of its backing buffer.
    pub(super) fn check_bounded_view_store(&mut self, expr: &HirExpression) {
        if let Some(view) = self.stored_bounded_view(expr) {
            self.report_bounded_view_store(Self::bounded_view_diagnostic_root(view), expr.span);
        }
    }

    /// Diagnose storing a view beyond its source.
    pub(super) fn report_bounded_view_store(&mut self, view: Option<DefId>, span: Span) {
        let name = view
            .and_then(|id| self.def_spelling(id))
            .unwrap_or_else(|| "<view>".to_owned());
        self.errors.push(
            crate::SemanticError::from_id(
                radix_diagnostics::DiagnosticId::RefViewEscapeStore,
                crate::SemanticErrorKind::LifetimeMismatch,
                span,
            )
            .with_arg("name", name)
            .with_arg("issue", "ref_view_escape_store"),
        );
    }

    /// Backing roots recognized through view calls, wrappers, and branch tails.
    ///
    /// This is broader than `is_tensor_view`: an element projection inherits
    /// origins so a write through it can be refused, even though its result is
    /// not a view. Alternatives are unioned, not chosen by runtime conditions.
    /// Ordinary paths have no origins unless entered in `tensor_view_roots`;
    /// an empty set also covers unrecognized expressions or unrooted receivers.
    pub(super) fn tensor_view_origins(&self, expr: &HirExpression) -> FxHashSet<DefId> {
        if let Some(receiver) = self.value_window_receiver(expr) {
            return self.view_receiver_origins(receiver);
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self
                .body
                .aliases
                .tensor_view_roots
                .get(def_id)
                .cloned()
                .unwrap_or_default(),
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.method_call_view_origins(receiver, *method, args.len())
            }
            HirExpressionKind::Block(HirBlock {
                expr: Some(object), ..
            })
            | HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object)
            | HirExpressionKind::NonNull(object, _) => self.tensor_view_origins(object),
            HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right) => {
                let mut roots = self.tensor_view_origins(left);
                roots.extend(self.tensor_view_origins(right));
                roots
            }
            HirExpressionKind::If {
                then_block,
                else_block,
                ..
            } => {
                let mut roots = then_block
                    .expr
                    .as_deref()
                    .map(|expr| self.tensor_view_origins(expr))
                    .unwrap_or_default();
                if let Some(expr) = else_block.as_ref().and_then(|block| block.expr.as_deref()) {
                    roots.extend(self.tensor_view_origins(expr));
                }
                roots
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                let mut roots = body
                    .expr
                    .as_deref()
                    .map(|expr| self.tensor_view_origins(expr))
                    .unwrap_or_default();
                roots.extend(self.tensor_view_origins(default));
                roots
            }
            HirExpressionKind::Ascribe { source, .. }
            | HirExpressionKind::Conversion { source, .. } => self.tensor_view_origins(source),
            _ => FxHashSet::default(),
        }
    }

    /// Backing roots produced by a view-creating method call on `receiver`.
    fn method_call_view_origins(
        &self,
        receiver: &HirExpression,
        method: Symbol,
        arity: usize,
    ) -> FxHashSet<DefId> {
        if self
            .tensor_view_method(receiver, method, arity)
            .is_some_and(Self::is_view_method)
        {
            self.view_receiver_origins(receiver)
        } else {
            FxHashSet::default()
        }
    }

    fn view_receiver_origins(&self, receiver: &HirExpression) -> FxHashSet<DefId> {
        let mut roots = self.tensor_view_origins(receiver);
        if roots.is_empty()
            && let Some(root) = Self::root_def_id(receiver)
        {
            roots.insert(root);
        }
        roots
    }

    /// Recover read-only access from the argument type or any projection root.
    /// Missing use-site types do not discard a binding's declared restriction.
    pub(super) fn arg_is_ref_view(&self, expr: &HirExpression) -> bool {
        if expr.ty.is_some_and(|ty| self.types.is_ref_view(ty)) {
            return true;
        }
        if Self::root_def_id(expr)
            .is_some_and(|def_id| self.body.bindings.has_flag(def_id, BindingFlags::REF_ROOT))
        {
            return true;
        }
        match &expr.kind {
            HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object) => self.arg_is_ref_view(object),
            _ => false,
        }
    }

    /// Recover mutable-view access from the expression type or declared root
    /// when deciding whether an ownership destination is incompatible.
    pub(super) fn arg_is_mut_view(&self, expr: &HirExpression) -> bool {
        if let Some(receiver) = self.value_window_receiver(expr)
            && self.arg_is_mut_view(receiver)
        {
            return true;
        }
        if expr.ty.is_some_and(|ty| self.types.is_mut_view(ty)) {
            return true;
        }
        if Self::root_def_id(expr)
            .is_some_and(|def_id| self.body.bindings.has_flag(def_id, BindingFlags::MUT_ROOT))
        {
            return true;
        }
        match &expr.kind {
            HirExpressionKind::Field(object, _)
            | HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object) => self.arg_is_mut_view(object),
            _ => false,
        }
    }

    /// Shapes treated as through-writes rather than binding reassignments.
    /// Unlike `root_def_id`, this predicate does not unwrap non-null chains.
    pub(super) fn is_projection(expr: &HirExpression) -> bool {
        matches!(
            expr.kind,
            HirExpressionKind::Field(_, _)
                | HirExpressionKind::Index(_, _)
                | HirExpressionKind::Deref(_)
        )
    }

    /// Intrinsic metadata is authoritative even for value-returning mutators.
    /// Without a registry row, only a known `vacuum` result implies a write;
    /// unknown return types do not prove receiver mutation here.
    pub(super) fn method_call_writes_receiver(
        &self,
        call: &HirExpression,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
    ) -> bool {
        let registry_row = receiver
            .ty
            .zip(self.interner.strings().get(method.0 as usize))
            .and_then(|(ty, name)| lookup_method_for_type_id(ty, self.types, name, args.len()));
        match registry_row {
            Some(entry) => is_mutating_receiver(entry),
            None => call
                .ty
                .is_some_and(|ty| matches!(self.types.get(ty), Type::Primitive(Primitive::Void))),
        }
    }
}

/// Detect references to already tracked view locals in a closure body.
///
/// Definition identities distinguish outer bindings from same-spelled locals;
/// this is a path search, not a general closure capture or escape analysis.
struct TensorViewCaptureFinder<'a> {
    /// Current body's immutable view bindings and their known backing roots.
    views: &'a FxHashMap<DefId, FxHashSet<DefId>>,
    /// Distinct tracked view bindings named by paths in the body.
    found: FxHashSet<DefId>,
}

impl HirVisitor for TensorViewCaptureFinder<'_> {
    /// Include nested expressions/closures: hiding a view one level deeper
    /// must not permit it to escape through an outer closure value.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && self.views.contains_key(def_id)
        {
            self.found.insert(*def_id);
            return;
        }
        walk_expr(self, expr);
    }
}

/// Whether a closure body mentions any view local already tracked by this
/// checker. `false` establishes only absence of those paths, not that arbitrary
/// expressions in the closure cannot construct fresh views.
pub(super) fn closure_captures_tensor_view(
    body: &HirExpression,
    views: &FxHashMap<DefId, FxHashSet<DefId>>,
) -> bool {
    !captured_views(body, views).is_empty()
}

/// Any bounded-view capture is refused: closure escape analysis is not yet available.
pub(super) fn captured_views(
    body: &HirExpression,
    views: &FxHashMap<DefId, FxHashSet<DefId>>,
) -> FxHashSet<DefId> {
    let mut finder = TensorViewCaptureFinder {
        views,
        found: FxHashSet::default(),
    };
    finder.visit_expr(body);
    finder.found
}
