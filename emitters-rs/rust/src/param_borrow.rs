//! Borrowed parameter lowering.
//!
//! An unmarked list, map, or set parameter ordinarily has an owned Rust binding,
//! so passing it by value clones its elements. When the body only reads the
//! collection, borrowing avoids that ownership transfer; lists can use `&[T]`
//! when their uses do not require a `Vec` carrier. Mutable list parameters whose
//! only writes are to existing elements can use `&mut [T]` while structural
//! edits retain the `Vec` carrier. Other eligible aggregate parameters use `&T`;
//! nullable structs use `Option<&T>` so recursive links can forward the borrow.
//!
//! The proof is local and conservative. An unmarked parameter qualifies when
//! its body never mutates it and every use is one of a few read-only
//! projections: a field or optional-member read, a null test, an index read, a
//! `for` walk, a call argument, a list length query, or a non-mutating genus
//! method receiver. A mutable list
//! qualifies only when the body writes existing indexed places and does not
//! escape or forward the borrow. Anything else (returned, rebound, matched,
//! captured, or used by another list-level method) keeps the owned parameter.
//! Library and executable
//! packages can share a borrow plan between private declarations and their
//! importers. Only the Stage-1 bootstrap extends this to public functions
//! of the bundled emitters. User exports keep their declared ABI.
//!
//! Kernels are handled separately. A kernel's plain `tensor` parameter is
//! lent on the declared shape unless the kernel is used as a function value:
//! function values retain their declared callable signature, whose tensor
//! parameters are owned. A tensor is never trivially copyable, and by-value
//! emission meant a whole-tensor clone at every launch
//! (`advance((*p_a).clone(), …)`). The body analysis that gates plain
//! functions is not rerun for kernels — a `mut tensor` parameter keeps its
//! `&mut`, and a kernel that genuinely consumes its tensor fails loudly at
//! compile rather than being silently excluded.

use crate::decl::{body_mutated_params, genus_method_takes_mut_self};
use crate::intrinsics::{self, IntrinsicMirKind, MirCollectionOp};
use crate::module::RustCodegen;
use crate::type_shape::type_from_id;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirId, HirItemKind, HirModule,
    HirStatement, HirStatementKind,
};
use radix_types::{Type, TypeId, TypeTable};

pub(crate) struct InferredBorrowedParams {
    pub borrowed: FxHashSet<(DefId, TypeId)>,
    pub slices: FxHashSet<(DefId, TypeId)>,
}

/// Target-only parameter ABI decisions shared by an executable package's
/// declarations and importers. Function names are scoped to one producer module;
/// parameter ordinals, not producer `DefId`s or `TypeId`s, cross arena boundaries.
#[derive(Clone, Default)]
pub struct ParamBorrowPlan {
    functions: FxHashMap<String, Vec<(bool, bool)>>,
}

impl ParamBorrowPlan {
    pub(crate) fn from_inferred(
        hir: &HirModule,
        interner: &radix_lexer::Interner,
        inferred: &InferredBorrowedParams,
    ) -> Self {
        let functions = hir
            .items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Function(func) = &item.kind else {
                    return None;
                };
                // Inference already excluded ineligible
                // declarations. Kernels are not part of this package plan.
                if !function_is_plain(func) {
                    return None;
                }
                let params = func
                    .params
                    .iter()
                    .map(|param| {
                        let key = (param.def_id, param.ty);
                        (
                            inferred.borrowed.contains(&key),
                            inferred.slices.contains(&key),
                        )
                    })
                    .collect();
                Some((interner.resolve(func.name).to_owned(), params))
            })
            .collect();
        Self { functions }
    }

    /// Function-value uses in another module must retain their callable ABI.
    pub fn exclude_function(&mut self, name: &str) {
        self.functions.remove(name);
    }

    /// Install the producer's decision in consumer-local imported metadata.
    pub fn apply_imported_params(
        &self,
        name: &str,
        params: &mut [crate::module::FunctionParamInfo<'_>],
    ) {
        let decisions = self.functions.get(name);
        for (ordinal, param) in params.iter_mut().enumerate() {
            param.inferred_borrow = Some(
                decisions
                    .and_then(|rows| rows.get(ordinal))
                    .is_some_and(|row| row.0),
            );
        }
    }

    pub(crate) fn for_module(
        &self,
        hir: &HirModule,
        interner: &radix_lexer::Interner,
    ) -> InferredBorrowedParams {
        let mut inferred = InferredBorrowedParams {
            borrowed: FxHashSet::default(),
            slices: FxHashSet::default(),
        };
        for item in &hir.items {
            let HirItemKind::Function(func) = &item.kind else {
                continue;
            };
            let Some(rows) = self.functions.get(interner.resolve(func.name)) else {
                continue;
            };
            for (param, (borrowed, slice)) in func.params.iter().zip(rows) {
                let key = (param.def_id, param.ty);
                if *borrowed {
                    inferred.borrowed.insert(key);
                }
                if *slice {
                    inferred.slices.insert(key);
                }
            }
        }
        inferred
    }
}

/// The parameters of `hir` that can use borrowed Rust values or list slices.
pub(crate) fn infer_borrowed_params(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
    types: &TypeTable,
) -> InferredBorrowedParams {
    infer_borrowed_params_with_scope(codegen, hir, types, Scope::Local)
}

pub(crate) fn infer_package_borrowed_params(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
    types: &TypeTable,
    bootstrap: bool,
) -> InferredBorrowedParams {
    infer_borrowed_params_with_scope(
        codegen,
        hir,
        types,
        if bootstrap {
            Scope::Bootstrap
        } else {
            Scope::Package
        },
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Local,
    Package,
    Bootstrap,
}

fn infer_borrowed_params_with_scope(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
    types: &TypeTable,
    scope: Scope,
) -> InferredBorrowedParams {
    let mut candidates: FxHashMap<DefId, &HirFunction> = FxHashMap::default();
    let mut value_candidates: FxHashMap<DefId, &HirFunction> = FxHashMap::default();
    let mut kernel_candidates: Vec<(DefId, &HirFunction)> = Vec::new();
    let mut borrowed: FxHashSet<(DefId, TypeId)> = FxHashSet::default();
    let mut slices: FxHashSet<(DefId, TypeId)> = FxHashSet::default();
    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if func.is_kernel {
            // A kernel used as a function value keeps its declared callable
            // signature, so defer lending until function-value uses are known.
            if func.body.is_some() {
                value_candidates.insert(item.def_id, func);
                kernel_candidates.push((item.def_id, func));
            }
        } else if function_is_plain(func)
            && item.annotations.iter().all(|annotation| {
                scope != Scope::Local
                    && (matches!(
                        codegen.resolve_symbol(annotation.family),
                        "interna" | "privata"
                    ) || (scope == Scope::Bootstrap
                        && codegen.resolve_symbol(annotation.family) == "publica"))
            })
        {
            candidates.insert(item.def_id, func);
            value_candidates.insert(item.def_id, func);
        }
    }
    if value_candidates.is_empty() {
        return InferredBorrowedParams { borrowed, slices };
    }
    let mut value_uses = FunctionValueUses {
        candidates: &value_candidates,
        callee_ids: FxHashSet::default(),
        as_value: FxHashSet::default(),
    };
    value_uses.visit_program(hir);
    let as_value = value_uses.as_value;
    let mut namespaces = FxHashSet::default();
    for item in &hir.items {
        if let HirItemKind::Import(import) = &item.kind
            && !import.selective
        {
            namespaces.extend(import.items.iter().map(|binding| binding.def_id));
        }
    }
    for (def_id, func) in kernel_candidates {
        if as_value.contains(&def_id) {
            continue;
        }
        for param in &func.params {
            if !codegen.is_rebound_alias_cell(param.def_id)
                && kernel_param_is_borrowable(param, types)
            {
                // Keep the type in the key because imported HIR parameters
                // can reuse a local DefId number.
                borrowed.insert((param.def_id, param.ty));
            }
        }
    }
    if candidates.is_empty() {
        return InferredBorrowedParams { borrowed, slices };
    }
    for (def_id, func) in &candidates {
        if as_value.contains(def_id) {
            continue;
        }
        let Some(body) = func.body.as_ref() else {
            continue;
        };
        let eligible_types: FxHashMap<DefId, TypeId> = func
            .params
            .iter()
            .filter(|param| {
                !codegen.is_rebound_alias_cell(param.def_id)
                    && param_is_borrowable(param, types, !func.type_params.is_empty())
            })
            .map(|param| (param.def_id, param.ty))
            .collect();
        let eligible: FxHashSet<DefId> = eligible_types.keys().copied().collect();
        let mutated = body_mutated_params(codegen, func, body, types);
        let mut uses = ParamUses {
            codegen,
            types,
            params: &eligible,
            namespaces: &namespaces,
            allowed: FxHashSet::default(),
            escaped: FxHashSet::default(),
            call_args: FxHashSet::default(),
            closure_depth: 0,
        };
        uses.visit_block(body);
        for param in &eligible {
            if !mutated.contains(param)
                && !uses.escaped.contains(param)
                // A generic fixed-list slice can stand in for the owned
                // carrier for direct reads. Forwarded uses may still need
                // the declared owned ABI of another generic callable.
                && (func.type_params.is_empty() || !uses.call_args.contains(param))
                && let Some(ty) = eligible_types.get(param)
            {
                // Key by the declared type too: imported HIR can reuse a local
                // DefId number for a parameter with a different type.
                borrowed.insert((*param, *ty));
                if matches!(type_from_id(*ty, types), Type::Array(_))
                    && !uses.call_args.contains(param)
                {
                    // A direct call argument may target an owned Vec or a
                    // reference-to-Vec ABI; retain the existing carrier there.
                    slices.insert((*param, *ty));
                }
            }
        }
        let mutable_slice_types: FxHashMap<DefId, TypeId> = func
            .params
            .iter()
            .filter(|param| {
                func.type_params.is_empty()
                    && !codegen.is_rebound_alias_cell(param.def_id)
                    && mutable_list_param_is_borrowable(param, types)
            })
            .map(|param| (param.def_id, param.ty))
            .collect();
        let mutable_slice_params: FxHashSet<DefId> = mutable_slice_types.keys().copied().collect();
        if !mutable_slice_params.is_empty() {
            let mut uses = ParamUses {
                codegen,
                types,
                params: &mutable_slice_params,
                namespaces: &namespaces,
                allowed: FxHashSet::default(),
                escaped: FxHashSet::default(),
                call_args: FxHashSet::default(),
                closure_depth: 0,
            };
            uses.visit_block(body);
            let mut writes = MutableSliceWrites {
                codegen,
                types,
                params: &mutable_slice_params,
                unsafe_writes: FxHashSet::default(),
            };
            writes.visit_block(body);
            for param in &mutable_slice_params {
                // A mutable slice preserves fixed-size element stores, but not
                // list growth, rebinding, or forwarding a mutable borrow. The
                // mutation and use proofs exclude structural edits and
                // uncertain targets; anything outside those shapes keeps Vec.
                if mutated.contains(param)
                    && !uses.escaped.contains(param)
                    && !uses.call_args.contains(param)
                    && !writes.unsafe_writes.contains(param)
                    && let Some(ty) = mutable_slice_types.get(param)
                {
                    slices.insert((*param, *ty));
                }
            }
        }
    }
    InferredBorrowedParams { borrowed, slices }
}

fn function_is_plain(func: &HirFunction) -> bool {
    func.cli_args.is_none()
        && func.body.is_some()
        && func.test.is_none()
        && !func.is_async
        && !func.is_generator
        && !func.is_kernel
}

/// The special binder shapes that exclude borrowing in both arms: an
/// optional, `sponte` or defaulted parameter keeps its own slot form
/// whatever its type.
fn param_has_special_binder(param: &radix_hir::HirParam) -> bool {
    param.optional || param.sponte || param.default.is_some()
}

fn param_is_borrowable(param: &radix_hir::HirParam, types: &TypeTable, generic: bool) -> bool {
    if param_has_special_binder(param) {
        return false;
    }
    let (marker, payload) = types.peel_access_marker(param.ty);
    if marker.is_some() {
        return false;
    }
    let ty = type_from_id(payload, types);
    if generic {
        // These use one slice ABI at every element and capacity instantiation.
        return matches!(ty, Type::BoundedArray { .. } | Type::BoundedBytes { .. });
    }
    matches!(
        ty,
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Map(_, _)
            | Type::Set(_)
            | Type::Struct(_)
    ) || crate::type_shape::optional_value_type(payload, types)
        .is_some_and(|inner| matches!(type_from_id(inner, types), Type::Struct(_)))
}

fn mutable_list_param_is_borrowable(param: &radix_hir::HirParam, types: &TypeTable) -> bool {
    if param_has_special_binder(param) {
        return false;
    }
    let (marker, payload) = types.peel_access_marker(param.ty);
    marker == Some(radix_types::AccessMarker::Mut)
        && matches!(type_from_id(payload, types), Type::Array(_))
}

/// A kernel parameter lent on its declared shape: a plain (unmarked) tensor.
/// The shared [`param_has_special_binder`] and access-marker exclusions match
/// [`param_is_borrowable`]; a `mut tensor` parameter keeps its `&mut` and a
/// scalar keeps its by-value slot.
fn kernel_param_is_borrowable(param: &radix_hir::HirParam, types: &TypeTable) -> bool {
    if param_has_special_binder(param) {
        return false;
    }
    let (marker, payload) = types.peel_access_marker(param.ty);
    marker.is_none() && matches!(type_from_id(payload, types), Type::Tensor(..))
}

/// Functions named anywhere other than the callee of a call: a function value
/// keeps its declared signature, so its parameters stay owned. This includes
/// kernels, whose tensor parameters otherwise borrow at launch sites.
struct FunctionValueUses<'a, 'h> {
    candidates: &'a FxHashMap<DefId, &'h HirFunction>,
    callee_ids: FxHashSet<HirId>,
    as_value: FxHashSet<DefId>,
}

impl HirVisitor for FunctionValueUses<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Call(callee, ..) => {
                self.callee_ids.insert(callee.id);
            }
            HirExpressionKind::Path(def_id)
                if self.candidates.contains_key(def_id) && !self.callee_ids.contains(&expr.id) =>
            {
                self.as_value.insert(*def_id);
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

struct ParamUses<'a> {
    namespaces: &'a FxHashSet<DefId>,
    codegen: &'a RustCodegen<'a>,
    types: &'a TypeTable,
    params: &'a FxHashSet<DefId>,
    allowed: FxHashSet<HirId>,
    escaped: FxHashSet<DefId>,
    call_args: FxHashSet<DefId>,
    closure_depth: u32,
}

impl ParamUses<'_> {
    fn namespace(&self, expr: &HirExpression) -> bool {
        matches!(expr.kind, HirExpressionKind::Path(id) if self.namespaces.contains(&id))
    }

    fn forward_args(&mut self, args: &[radix_hir::HirCallArg]) {
        for arg in args
            .iter()
            .filter(|arg| !arg.spread && arg.marker.is_none())
        {
            self.allow_param_path(&arg.expr);
            if let HirExpressionKind::Path(id) = arg.expr.kind
                && self.params.contains(&id)
            {
                self.call_args.insert(id);
            }
        }
    }
    fn allow_param_path(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && self.params.contains(def_id)
        {
            self.allowed.insert(expr.id);
        }
    }

    /// A read-only collection method or an immutable genus method call.
    fn receiver_method_reads(
        &self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        arg_count: usize,
    ) -> bool {
        let Some(ty) = receiver.ty else {
            return false;
        };
        let (_, payload) = self.types.peel_access_marker(ty);
        match type_from_id(payload, self.types) {
            // Length needs neither ownership nor Vec-specific operations, so
            // it is safe on inferred slices and borrowed bounded-list carriers.
            // Keep other list methods conservative until their carriers are proven.
            Type::Array(_) | Type::BoundedArray { .. } | Type::BoundedBytes { .. } => {
                intrinsics::lookup_method_for_type_id(
                    ty,
                    self.types,
                    self.codegen.resolve_symbol(method),
                    arg_count,
                )
                .is_some_and(|entry| {
                    matches!(
                        entry.mir_kind,
                        IntrinsicMirKind::Collection(MirCollectionOp::Length)
                    )
                })
            }
            Type::Map(_, _) | Type::Set(_) => intrinsics::lookup_method_for_type_id(
                ty,
                self.types,
                self.codegen.resolve_symbol(method),
                arg_count,
            )
            .is_some_and(|entry| {
                matches!(
                    entry.mir_kind,
                    IntrinsicMirKind::Collection(
                        MirCollectionOp::Length
                            | MirCollectionOp::IsEmpty
                            | MirCollectionOp::Contains
                            | MirCollectionOp::Index
                            | MirCollectionOp::Keys
                            | MirCollectionOp::Values
                            | MirCollectionOp::Union
                            | MirCollectionOp::Intersection
                            | MirCollectionOp::Difference
                            | MirCollectionOp::SymmetricDifference
                            | MirCollectionOp::IsSubset
                            | MirCollectionOp::IsSuperset
                            | MirCollectionOp::IsStrictSubset
                            | MirCollectionOp::IsStrictSuperset
                    )
                )
            }),
            Type::Struct(_) => {
                self.codegen.method_call_params(receiver, method).is_some()
                    && !genus_method_takes_mut_self(self.codegen, self.types, receiver, method)
            }
            _ => false,
        }
    }
}

impl HirVisitor for ParamUses<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
                self.allow_param_path(object);
            }
            HirExpressionKind::For { iter, .. } => self.allow_param_path(iter),
            HirExpressionKind::OptionalChain(
                object,
                radix_hir::HirOptionalChainKind::Member(_),
            ) => self.allow_param_path(object),
            HirExpressionKind::Binary(
                radix_hir::HirBinOp::Eq | radix_hir::HirBinOp::NotEq,
                lhs,
                rhs,
            ) => {
                if matches!(
                    rhs.kind,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
                ) {
                    self.allow_param_path(lhs);
                }
                if matches!(
                    lhs.kind,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
                ) {
                    self.allow_param_path(rhs);
                }
            }
            HirExpressionKind::Call(callee, _, args, _)
                if matches!(callee.kind, HirExpressionKind::Path(def)
                    if !self.params.contains(&def) && self.codegen.function_params(def).is_some()) =>
            {
                for arg in args.iter().filter(|arg| !arg.spread) {
                    self.allow_param_path(&arg.expr);
                    if let HirExpressionKind::Path(def_id) = arg.expr.kind
                        && self.params.contains(&def_id)
                    {
                        self.call_args.insert(def_id);
                    }
                }
            }
            HirExpressionKind::Call(callee, _, args, _) if matches!(&callee.kind, HirExpressionKind::Field(base, _) if self.namespace(base)) =>
            {
                self.forward_args(args);
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                if self.namespace(receiver) {
                    self.forward_args(args);
                }
                if self.receiver_method_reads(receiver, *method, args.len()) {
                    self.allow_param_path(receiver);
                }
            }
            HirExpressionKind::Path(def_id)
                if self.params.contains(def_id)
                    && (self.closure_depth > 0 || !self.allowed.contains(&expr.id)) =>
            {
                self.escaped.insert(*def_id);
            }
            _ => {}
        }
        if matches!(expr.kind, HirExpressionKind::Closure(..)) {
            self.closure_depth += 1;
            walk_expr(self, expr);
            self.closure_depth -= 1;
        } else {
            walk_expr(self, expr);
        }
    }
}

/// Additional guard for writes that might target a list range rather than an
/// existing element. Borrowed slices can represent element stores only.
struct MutableSliceWrites<'a> {
    codegen: &'a RustCodegen<'a>,
    types: &'a TypeTable,
    params: &'a FxHashSet<DefId>,
    unsafe_writes: FxHashSet<DefId>,
}

impl MutableSliceWrites<'_> {
    fn note_write(&mut self, target: &HirExpression) {
        let Some(param) = expression_param_root(target)
            .map(|root| self.codegen.alias_bind_root(root))
            .filter(|root| self.params.contains(root))
        else {
            return;
        };
        if !writes_existing_element(target, param, self.types) {
            self.unsafe_writes.insert(param);
        }
    }
}

impl HirVisitor for MutableSliceWrites<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
            self.note_write(&inc_dec.target);
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Assign(target, _) = &expr.kind {
            self.note_write(target);
        }
        walk_expr(self, expr);
    }
}

fn expression_param_root(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::NonNull(object, _) => expression_param_root(object),
        _ => None,
    }
}

fn writes_existing_element(target: &HirExpression, param: DefId, types: &TypeTable) -> bool {
    match &target.kind {
        HirExpressionKind::Field(object, _) | HirExpressionKind::NonNull(object, _) => {
            writes_existing_element(object, param, types)
        }
        HirExpressionKind::Index(object, index) => {
            if matches!(object.kind, HirExpressionKind::Path(def_id) if def_id == param) {
                !index_is_range(index, types)
            } else {
                writes_existing_element(object, param, types)
            }
        }
        _ => false,
    }
}

fn index_is_range(index: &HirExpression, types: &TypeTable) -> bool {
    matches!(index.kind, HirExpressionKind::Range { .. })
        || index
            .ty
            .is_some_and(|ty| matches!(type_from_id(ty, types), Type::Range(..)))
}

#[cfg(test)]
#[path = "param_borrow_test.rs"]
mod param_borrow_tests;
