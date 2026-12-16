//! Call-argument checking, lvalue validation, borrow acquisition, and region queries.
//!
//! Enforces access-mode contracts at call sites (including kernel argument
//! exclusivity and tensor-view argument overlap), lvalue write rules (`←` and
//! `⇇`), and root/field/region borrow acquisition against [`super::state::BorrowLedger`].

use super::alias::StorageAccess;
use super::state::{BindingFlags, BorrowKind, ParamUsageFacts, PlaceKey};
use super::{
    BorrowChecker, ISSUE_ASSIGN_THROUGH_REF, ISSUE_ASSIGN_TO_DE_PARAMETER, ISSUE_BORROW_OF_MOVED,
    ISSUE_CANNOT_MOVE_WHILE_BORROWED, ISSUE_COPY_INTO_ALIAS, ISSUE_COPY_INTO_TARGET_NOT_STORAGE,
    ISSUE_COPY_INTO_TARGET_VIEW, ISSUE_DE_TO_IN_OR_EX_POSITION, ISSUE_KERNEL_ARGUMENT_OVERLAP,
    ISSUE_MUT_ARGUMENT_NOT_WRITABLE, ISSUE_MUT_INTO_OWN, ISSUE_MUT_TENSOR_PARAM_REBIND,
    ISSUE_MUTABLE_BORROW_CONFLICT, ISSUE_REF_TO_MUT_OR_OWN_POSITION, ISSUE_SHARED_BORROW_CONFLICT,
    ISSUE_TENSOR_VIEW_READ_ONLY, ISSUE_UNMARKED_INTO_OWN, ISSUE_USE_AFTER_MOVE,
    ISSUE_USE_WHILE_MUTABLY_BORROWED, ISSUE_WRITE_WHILE_BORROWED, own_arg,
};
use crate::{
    FuncSig, ParamType, SemanticError, SemanticErrorKind, SemanticParamMode, Type, TypeId,
    TypeTable,
};
use handroll::FxHashSet;
use radix_hir::visit::HirVisitor;
use radix_hir::{DefId, HirCallArg, HirExpression, HirExpressionKind, HirParamMode};
use radix_intrinsics::lookup_method_for_type_id;
use radix_lexer::{Span, Symbol};

impl BorrowChecker<'_> {
    /// Recognize a function type directly or under one alias layer. `None`
    /// means no usable call signature here, not a diagnosed type error.
    fn callee_signature(types: &TypeTable, ty: TypeId) -> Option<&FuncSig> {
        match types.get(ty) {
            Type::Func(sig) => Some(sig),
            Type::Alias(_, resolved) => match types.get(*resolved) {
                Type::Func(sig) => Some(sig),
                _ => None,
            },
            _ => None,
        }
    }

    /// Prefer a typed callee's signature; only an untyped named path falls back
    /// to the declaration index. `Some([])` denotes a zero-parameter signature,
    /// while `None` makes the caller visit arguments without destination checks.
    pub(super) fn call_params(&self, callee: &HirExpression) -> Option<Vec<ParamType>> {
        if let Some(ty) = callee.ty {
            return Self::callee_signature(self.types, ty).map(|sig| sig.params.clone());
        }
        match &callee.kind {
            HirExpressionKind::Path(def_id) => self
                .index
                .function_params(*def_id)
                .map(<[ParamType]>::to_vec),
            // Imported namespace members are represented as `namespace.member` in HIR.
            // They have no local function declaration to index, and may have no
            // expression type, so recover the remapped contract from the resolver.
            HirExpressionKind::Field(namespace, member) => {
                self.namespace_function_params(namespace, *member)
            }
            _ => None,
        }
    }

    /// Apply a known callee's access contract, with the additional overlap rule
    /// for locally indexed kernels. Unknown callees still check argument reads
    /// and explicit `own` markers but supply no destination access facts.
    pub(super) fn check_call_args(&mut self, callee: &HirExpression, args: &[HirCallArg]) {
        let Some(params) = self.call_params(callee) else {
            for arg in args {
                self.check_arg_expr(arg);
            }
            return;
        };
        let kernel = matches!(&callee.kind, HirExpressionKind::Path(def_id)
            if self.index.is_kernel_fn(*def_id));
        if kernel {
            self.check_kernel_argument_exclusivity(&params, args);
        }
        // Named function paths leave `callee.ty` unset. Their access-mode
        // borrows must end with the call rather than inheriting the legacy
        // typed-callee simulation's block lifetime; a later statement may use
        // the storage again. Ownership transfers still run below.
        // For bounded ref results, the call's argument borrows end at the call;
        // the result's region carries the possible sources until its last use.
        let bounded_ref_result = callee
            .ty
            .and_then(|ty| Self::callee_signature(self.types, ty))
            .is_some_and(|sig| self.is_view_ref_type(sig.ret));
        if bounded_ref_result {
            self.push_scope();
        }
        let isolated = kernel && self.indexed_pair_disjoint(args, &params);
        if isolated {
            // Both side inputs are inert and element provenance proves the two
            // launch buffers independent. Keep all per-argument checks, but
            // do not lend the enclosing record across the second argument.
            for (arg, param) in args.iter().zip(&params) {
                self.check_args_against(
                    std::slice::from_ref(param),
                    callee.ty.is_some(),
                    std::slice::from_ref(arg),
                );
            }
        } else {
            self.check_args_against(&params, callee.ty.is_some(), args);
        }
        if bounded_ref_result {
            self.pop_scope();
        }
    }

    /// The parameters a user `MethodCall` is checked against: the receiver's
    /// class declares the method in this module, or the class arrived through
    /// an imported file interface. `None` means no matching receiver/parameter row.
    pub(super) fn user_method_params(
        &self,
        receiver: &HirExpression,
        method: Symbol,
    ) -> Option<Vec<ParamType>> {
        let class = self.receiver_class_def(receiver.ty?)?;
        self.index
            .method_params(class, method)
            .map(<[ParamType]>::to_vec)
    }

    /// Resolve an imported namespace function's signature using the canonical
    /// resolver query also used by the call checker. Namespace calls lower to
    /// `MethodCall`, not `Call`, so they do not pass through `call_params`.
    pub(super) fn namespace_function_params(
        &self,
        namespace: &HirExpression,
        member: Symbol,
    ) -> Option<Vec<ParamType>> {
        let HirExpressionKind::Path(namespace_def) = &namespace.kind else {
            return None;
        };
        let namespace_name = self.resolver.get_symbol(*namespace_def)?.name;
        self.resolver
            .namespace_file_function_canonical(namespace_name, member)
            .map(|sig| sig.params.clone())
    }

    /// Definition a receiver type names for method lookup: the genus behind
    /// it, or the contract (`implendum`) when the receiver is contract-typed.
    pub(super) fn receiver_class_def(&self, ty: TypeId) -> Option<DefId> {
        super::super::method_receiver_mutation::class_def(self.types, ty)
            .or_else(|| Self::contract_def(self.types, ty))
    }

    /// Contract definition behind a receiver type, peeling the same access
    /// markers, aliases, and generic applications `class_def` peels.
    fn contract_def(types: &TypeTable, ty: TypeId) -> Option<DefId> {
        match types.get(ty) {
            Type::Interface(def) => Some(*def),
            Type::Ref(_, inner) | Type::Alias(_, inner) => Self::contract_def(types, *inner),
            Type::Applied(base, _) => Self::contract_def(types, *base),
            _ => None,
        }
    }

    /// Check positional argument/parameter pairs, preserving borrows across
    /// arguments so simultaneous access can conflict.
    pub(super) fn check_args_against(
        &mut self,
        params: &[ParamType],
        rust_sim: bool,
        args: &[HirCallArg],
    ) {
        self.check_tensor_view_arg_aliasing(args, params);
        for (arg, param) in args.iter().zip(params) {
            if self.dest_is_mut_or_own(param) {
                self.check_bounded_view_store(&arg.expr);
            }
        }
        let has_mut_window = args.iter().zip(params).any(|(arg, param)| {
            self.dest_is_mut(param) && self.contiguous_window_root(&arg.expr).is_some()
        });
        let language_call_borrows = has_mut_window || !(rust_sim && self.policy.is_rust_lifetime());
        // Access-mode borrows must survive all arguments of this call, but not
        // the next statement. Only the legacy typed-callee path omits the call
        // scope and retains its argument borrows in the surrounding block.
        let scoped = language_call_borrows || !rust_sim;
        if scoped {
            self.push_scope();
        }
        for (index, (arg, param)) in args.iter().zip(params.iter()).enumerate() {
            self.check_single_arg(index, arg, param, language_call_borrows);
        }
        if scoped {
            self.pop_scope();
        }
    }

    /// Check one positional `(arg, param)` pair against declared modes and borrow policy.
    fn check_single_arg(
        &mut self,
        index: usize,
        arg: &HirCallArg,
        param: &ParamType,
        language_call_borrows: bool,
    ) {
        if self.dest_is_mut(param) {
            self.check_mut_argument_writable(&arg.expr, index);
        }
        self.check_arg_use(arg, param);
        let dest_copy = self.types.is_copy_view(param.ty);
        let dest_own = self.types.is_own_view(param.ty);
        if self.arg_is_mut_view(&arg.expr) && dest_own {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_MUT_INTO_OWN,
                arg.expr.span,
            );
        }
        if dest_copy {
            self.bind_copy_from(&arg.expr);
            return;
        }
        if own_arg::is_own_marked(arg) {
            self.own_argument(arg);
            return;
        }
        if dest_own && self.arg_is_exclusive(&arg.expr) {
            self.move_from_expr(&arg.expr);
            return;
        }
        if language_call_borrows {
            self.check_language_call_arg(arg, param);
            return;
        }
        self.check_legacy_rust_arg(arg, param, dest_own);
    }

    /// Apply target-neutral call-argument borrow rules for a non-transfer parameter.
    fn check_language_call_arg(&mut self, arg: &HirCallArg, param: &ParamType) {
        if self.dest_is_mut(param) {
            self.borrow_arg_storage(&arg.expr, BorrowKind::Mutable);
        } else if self.dest_is_ref(param) {
            self.borrow_arg_storage(&arg.expr, BorrowKind::Shared);
        } else {
            self.check_expr(&arg.expr);
        }
    }

    /// Apply the retained legacy Rust-lifetime typed-callee argument rules.
    fn check_legacy_rust_arg(&mut self, arg: &HirCallArg, param: &ParamType, dest_own: bool) {
        let rust_lifetime = self.policy.is_rust_lifetime();
        match param.mode {
            SemanticParamMode::Ref => {
                if rust_lifetime {
                    self.borrow_from_expr(&arg.expr, BorrowKind::Shared, None);
                } else {
                    self.read_or_visit_arg(&arg.expr);
                }
            }
            SemanticParamMode::MutRef => {
                if rust_lifetime {
                    self.borrow_from_expr(&arg.expr, BorrowKind::Mutable, None);
                } else {
                    self.read_or_visit_arg(&arg.expr);
                }
            }
            SemanticParamMode::Move => {
                // Language: only exclusive values move. Rust lifetime still
                // consumes every Move-mode argument (existing simulation).
                if rust_lifetime || self.arg_is_exclusive(&arg.expr) {
                    self.move_from_expr(&arg.expr);
                } else {
                    self.check_expr(&arg.expr);
                }
            }
            SemanticParamMode::Owned if dest_own && self.arg_is_exclusive(&arg.expr) => {
                self.move_from_expr(&arg.expr);
            }
            SemanticParamMode::Owned => self.check_expr(&arg.expr),
        }
    }

    /// Read a rooted argument without creating a legacy borrow scope, or visit a non-place.
    fn read_or_visit_arg(&mut self, expr: &HirExpression) {
        if let Some(def_id) = Self::root_def_id(expr) {
            self.check_projection_inputs(expr);
            self.read_use(def_id, expr.span);
        } else {
            self.check_expr(expr);
        }
    }

    /// Reject passing a stored view to mutable/owning access, or alongside a
    /// mutable/owning argument sharing its known backing storage.
    fn check_tensor_view_arg_aliasing(&mut self, args: &[HirCallArg], params: &[ParamType]) {
        for (index, arg) in args.iter().enumerate() {
            if !self.stores_tensor_view(&arg.expr) {
                continue;
            }
            if params.get(index).is_some_and(|param| {
                self.dest_is_mut_or_own(param)
                    && !(self.dest_is_mut(param)
                        && self.contiguous_window_root(&arg.expr).is_some())
            }) {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_TENSOR_VIEW_READ_ONLY,
                    arg.expr.span,
                );
            }
            let roots = self.tensor_view_origins(&arg.expr);
            if roots.is_empty() {
                continue;
            }
            let view_storage = self.storage_of_roots(&roots);
            self.check_view_arg_against_others(index, arg, &view_storage, args, params);
        }
    }

    /// Compare one tensor-view argument's backing storage against every other
    /// mutable/owning argument of the same call.
    fn check_view_arg_against_others(
        &mut self,
        index: usize,
        arg: &HirCallArg,
        view_storage: &FxHashSet<DefId>,
        args: &[HirCallArg],
        params: &[ParamType],
    ) {
        for (other_index, other) in args.iter().enumerate() {
            if other_index == index
                || !params
                    .get(other_index)
                    .is_some_and(|param| self.dest_is_mut_or_own(param))
            {
                continue;
            }
            let mut other_storage = self.storage_of_roots(&self.tensor_view_origins(&other.expr));
            if let Some(other_root) = self
                .mut_window_arg_root(&other.expr, params.get(other_index))
                .or_else(|| Self::root_def_id(&other.expr))
            {
                other_storage.extend(self.storage_names(other_root));
            }
            if !view_storage.is_disjoint(&other_storage) {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_TENSOR_VIEW_READ_ONLY,
                    arg.expr.span,
                );
            }
        }
    }

    /// Compare launch-wide tensor and record storage at a known kernel or fragment call.
    fn check_kernel_argument_exclusivity(&mut self, params: &[ParamType], args: &[HirCallArg]) {
        for arg in args {
            self.seed_place_root(&arg.expr);
        }
        let window_roots: Vec<_> = args
            .iter()
            .enumerate()
            .map(|(i, arg)| self.mut_window_arg_root(&arg.expr, params.get(i)))
            .collect();
        let storages: Vec<_> = args
            .iter()
            .zip(&window_roots)
            .map(|(arg, &window)| {
                if window.is_none() && self.stores_tensor_view(&arg.expr) {
                    // Read-only views still use the view-argument check.
                    return Vec::new();
                }
                self.kernel_arg_storage(&arg.expr, window)
            })
            .collect();
        for (index, arg) in args.iter().enumerate() {
            if !params
                .get(index)
                .is_some_and(|param| self.dest_is_mut_or_own(param))
            {
                continue;
            }
            if let Some(other) = self.first_overlapping_kernel_arg(index, params, &storages, args) {
                self.kernel_argument_overlap_error(&arg.expr, index, other);
            }
        }
    }

    fn mut_window_arg_root(
        &self,
        expr: &HirExpression,
        param: Option<&ParamType>,
    ) -> Option<DefId> {
        param.filter(|param| self.dest_is_mut(param))?;
        self.contiguous_window_root(expr)
    }

    /// First argument position overlapping writable kernel argument `index`, if any.
    fn first_overlapping_kernel_arg(
        &self,
        index: usize,
        params: &[ParamType],
        storages: &[Vec<PlaceKey>],
        args: &[HirCallArg],
    ) -> Option<usize> {
        for (other, storage) in storages.iter().enumerate() {
            if other == index
                || self.indexed_pair_disjoint(args, params)
                || !storages[index]
                    .iter()
                    .any(|a| storage.iter().any(|b| self.places_overlap(a, b)))
            {
                continue;
            }
            if params
                .get(other)
                .is_some_and(|param| self.dest_is_mut_or_own(param))
                && other < index
            {
                continue;
            }
            return Some(other);
        }
        None
    }

    /// Only this two-writable-tensor call can avoid whole-record argument borrows.
    fn indexed_pair_disjoint(&self, args: &[HirCallArg], params: &[ParamType]) -> bool {
        args.len() == 2
            && params.len() == 2
            && params.iter().all(|param| self.dest_is_mut(param))
            && args.iter().all(|arg| self.has_tensor_value_type(&arg.expr))
            && self.indexed_fields_disjoint(&args[0].expr, &args[1].expr)
    }

    /// Prove disjoint element storage only for sibling literal list fields.
    fn indexed_fields_disjoint(&self, a: &HirExpression, b: &HirExpression) -> bool {
        let (HirExpressionKind::Index(a, ai), HirExpressionKind::Index(b, bi)) = (&a.kind, &b.kind)
        else {
            return false;
        };
        if !matches!(
            ai.kind,
            HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
        ) || !matches!(
            bi.kind,
            HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
        ) {
            return false;
        }
        let (Some((root, ap)), Some((other, bp))) = (Self::place_key(a), Self::place_key(b)) else {
            return false;
        };
        if root != other
            || ap.len() != 1
            || bp.len() != 1
            || ap == bp
            || self
                .body
                .aliases
                .records
                .unknown_field_provenance
                .contains(&root)
        {
            return false;
        }
        let Some(rows) = self.body.aliases.records.field_elements.get(&root) else {
            return false;
        };
        let find = |path: &[Symbol]| {
            rows.iter()
                .find(|(p, _)| p == path)
                .and_then(|(_, prov)| match prov {
                    super::state::FieldProvenance::Known(places) if !places.is_empty() => {
                        Some(places)
                    }
                    _ => None,
                })
        };
        let (Some(left), Some(right)) = (find(&ap), find(&bp)) else {
            return false;
        };
        !left
            .iter()
            .any(|a| right.iter().any(|b| self.places_overlap(a, b)))
    }

    /// Storage places one typed tensor/matrix or record argument can name.
    fn kernel_arg_storage(&self, expr: &HirExpression, window: Option<DefId>) -> Vec<PlaceKey> {
        if let Some(root) = window {
            return self
                .storage_places(&(root, Vec::new()))
                .into_iter()
                .collect();
        }
        let record = expr.ty.and_then(|ty| self.record_def_id(ty));
        if !self.has_tensor_value_type(expr) && record.is_none() {
            return Vec::new();
        }
        let mut storage = FxHashSet::default();
        for root in self.tensor_view_origins(expr) {
            storage.extend(self.storage_places(&(root, Vec::new())));
        }
        if let Some(place) = Self::place_key(expr) {
            storage.extend(self.storage_places(&place));
        } else if let Some(root) = Self::root_def_id(expr) {
            storage.extend(self.storage_places(&(root, Vec::new())));
        }
        storage.into_iter().collect()
    }

    /// Report one offending pair with one-based argument positions and an
    /// optional source binding name; internal indexes remain zero-based.
    fn kernel_argument_overlap_error(
        &mut self,
        arg: &HirExpression,
        position: usize,
        overlap: usize,
    ) {
        let mut error = SemanticError::from_id(
            ISSUE_KERNEL_ARGUMENT_OVERLAP,
            SemanticErrorKind::ModeMismatch,
            arg.span,
        )
        .with_arg("position", (position + 1).to_string())
        .with_arg("overlap", (overlap + 1).to_string());
        if let Some(spelling) = Self::root_def_id(arg).and_then(|root| self.def_spelling(root)) {
            error = error.with_arg("binding", spelling);
        }
        self.errors.push(error);
    }

    /// Record an explicit call-site `mut` marker as a use of the argument
    /// parameter's mutability so WARN008 does not call it unused.
    pub(super) fn note_mut_forwarding(&mut self, args: &[HirCallArg]) {
        for arg in args {
            if !matches!(arg.marker, Some(radix_hir::HirArgMarker::Mut)) {
                continue;
            }
            let Some(def_id) = Self::root_def_id(&arg.expr) else {
                continue;
            };
            if let Some(usage) = self.body.bindings.param_usage_mut(def_id) {
                usage.facts.record(ParamUsageFacts::PASSED_IN_OR_EX);
            }
        }
    }

    /// Record parameter forwarding demand and reject read-only sources in
    /// incompatible destinations before acquisition or transfer is attempted.
    fn check_arg_use(&mut self, arg: &HirCallArg, param: &ParamType) {
        let window = self.mut_window_arg_root(&arg.expr, Some(param));
        if let Some(arg_def_id) = window.or_else(|| Self::root_def_id(&arg.expr)) {
            self.check_rooted_arg_use(arg_def_id, arg.expr.span, param);
        }
        let receiver = window.and_then(|_| {
            super::super::tensor_window::writable_window_receiver(
                &arg.expr,
                self.types,
                self.interner,
            )
        });
        if self.dest_is_mut_or_own(param)
            && (self.arg_is_ref_view(&arg.expr)
                || receiver.is_some_and(|expr| self.arg_is_ref_view(expr)))
        {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_REF_TO_MUT_OR_OWN_POSITION,
                arg.expr.span,
            );
        }
    }

    /// Record parameter-use forwarding facts and reject read-only origins for a rooted argument.
    fn check_rooted_arg_use(&mut self, arg_def_id: DefId, span: Span, param: &ParamType) {
        let mode_requires_mut_or_move = matches!(
            param.mode,
            SemanticParamMode::MutRef | SemanticParamMode::Move
        );
        if let Some(arg_usage) = self.body.bindings.param_usage_mut(arg_def_id) {
            if mode_requires_mut_or_move {
                arg_usage.facts.record(ParamUsageFacts::PASSED_IN_OR_EX);
            }
            if matches!(param.mode, SemanticParamMode::Move) {
                arg_usage.facts.record(ParamUsageFacts::PASSED_EX);
            }
            if matches!(arg_usage.mode, HirParamMode::Ref) && mode_requires_mut_or_move {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_DE_TO_IN_OR_EX_POSITION,
                    span,
                );
            }
        }
        if self
            .body
            .bindings
            .has_flag(arg_def_id, BindingFlags::DE_ALIAS)
            && mode_requires_mut_or_move
        {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_DE_TO_IN_OR_EX_POSITION,
                span,
            );
        }
        if self.dest_is_mut(param) {
            if let Some(origin) = self.body.bindings.nonmut_tensor_origin(arg_def_id) {
                self.nonmut_tensor_write_error(origin, span);
            }
            if let Some(origin) = self.body.bindings.nonmut_agg_origin(arg_def_id) {
                self.nonmut_agg_write_error(origin, span);
            }
        }
    }

    /// Check a whole-binding replacement target before RHS evaluation so borrows
    /// are validated before the RHS acquires borrows of its own, while dead or
    /// moved slots stay unrevived until the RHS completes normally.
    pub(super) fn check_whole_binding_lvalue_before_rhs(&mut self, target: &HirExpression) {
        if !self.tensor_view_origins(target).is_empty() {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_READ_ONLY,
                target.span,
            );
        }
        self.check_lvalue_access_mode(target, false);
    }

    /// Refuse writes through tensor-view origins, then check ordinary access
    /// demands. Plain rebinding and writes through projections are distinct.
    pub(super) fn check_lvalue(&mut self, target: &HirExpression) {
        if !self.tensor_view_origins(target).is_empty() {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_READ_ONLY,
                target.span,
            );
        }
        self.check_lvalue_access_mode(target, true);
    }

    /// Access rules for writing `target`, shared by assignment and `⇇`.
    fn check_lvalue_access_mode(&mut self, target: &HirExpression, check_moved: bool) {
        let Some(def_id) = Self::root_def_id(target) else {
            // A projected call result is a place with no named root. It is
            // nevertheless read-only when the projection crosses a bounded view.
            if self.projects_through_bounded_view(target) {
                self.error(
                    SemanticErrorKind::AssignToImmutableBorrow,
                    ISSUE_ASSIGN_THROUGH_REF,
                    target.span,
                );
            }
            self.check_expr(target);
            return;
        };
        let is_proj = Self::is_projection(target);
        let refused_through_ref = if is_proj {
            self.check_projection_ref_write(def_id, target.span)
        } else {
            false
        };
        if is_proj && let Some(origin) = self.body.bindings.nonmut_tensor_origin(def_id) {
            self.nonmut_tensor_write_error(origin, target.span);
        }
        if is_proj
            && !refused_through_ref
            && let Some(origin) = self.body.bindings.nonmut_agg_alias_origin(def_id)
        {
            self.nonmut_agg_write_error(origin, target.span);
        }
        self.seed_place_root(target);
        self.check_projection_inputs(target);
        let access = if is_proj || self.body.bindings.has_flag(def_id, BindingFlags::MUT_PARAM) {
            StorageAccess::Mutate
        } else {
            StorageAccess::RebindSlot
        };
        let path = Self::place_key_prefix(target).map_or_else(Vec::new, |(_, path)| path);
        self.write_place_with_access_mode(def_id, &path, target.span, access, check_moved);
    }

    fn projects_through_bounded_view(&self, target: &HirExpression) -> bool {
        match &target.kind {
            radix_hir::HirExpressionKind::Field(base, _)
            | radix_hir::HirExpressionKind::Index(base, _)
            | radix_hir::HirExpressionKind::Deref(base)
            | radix_hir::HirExpressionKind::NonNull(base, _) => {
                self.is_bounded_view_result(base) || self.projects_through_bounded_view(base)
            }
            _ => false,
        }
    }

    /// One fault, one diagnostic for projection writes through `ref`/`de` roots.
    fn check_projection_ref_write(&mut self, def_id: DefId, span: Span) -> bool {
        if self.body.bindings.has_flag(def_id, BindingFlags::REF_ROOT) {
            self.error(
                SemanticErrorKind::AssignToImmutableBorrow,
                ISSUE_ASSIGN_THROUGH_REF,
                span,
            );
            return true;
        }
        if self.body.bindings.is_de_param(def_id)
            || self.body.bindings.has_flag(def_id, BindingFlags::DE_ALIAS)
        {
            self.error(
                SemanticErrorKind::AssignToImmutableBorrow,
                ISSUE_ASSIGN_TO_DE_PARAMETER,
                span,
            );
            return true;
        }
        false
    }

    /// Track parameter access for statement-form `fill` (result dropped).
    pub(super) fn check_statement_fill(&mut self, expr: &HirExpression) {
        let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
            return;
        };
        let is_fill = receiver
            .ty
            .zip(self.interner.strings().get(method.0 as usize))
            .and_then(|(ty, name)| lookup_method_for_type_id(ty, self.types, name, args.len()))
            .is_some_and(|entry| {
                matches!(
                    entry.mir_kind,
                    radix_intrinsics::IntrinsicMirKind::Collection(
                        radix_types::MirCollectionOp::TensorFill
                    )
                )
            });
        if !is_fill {
            return;
        }
        let Some(root) = Self::root_def_id(receiver) else {
            return;
        };
        if let Some(origin) = self.body.bindings.nonmut_tensor_origin(root) {
            self.nonmut_tensor_write_error(origin, expr.span);
            return;
        }
        if let Some(usage) = self.body.bindings.param_usage_mut(root) {
            usage.facts.record(ParamUsageFacts::MUTATED);
        }
    }

    /// Classify known non-writable arguments to a `mut` parameter.
    fn check_mut_argument_writable(&mut self, arg: &HirExpression, position: usize) {
        let origin = if let Some(root) = self
            .contiguous_window_root(arg)
            .or_else(|| Self::root_def_id(arg))
        {
            let covered = self.body.bindings.nonmut_tensor_origin(root).is_some()
                || self.body.bindings.nonmut_agg_origin(root).is_some();
            let unwritable = self
                .body
                .bindings
                .has_flag(root, BindingFlags::IMMUTABLE_LOCAL)
                || self
                    .body
                    .bindings
                    .has_flag(root, BindingFlags::UNMARKED_PARAM);
            if covered || !unwritable {
                return;
            }
            Some(root)
        } else if !matches!(
            arg.kind,
            HirExpressionKind::Literal(_)
                | HirExpressionKind::Array(_)
                | HirExpressionKind::Struct(..)
                | HirExpressionKind::Ascribe { .. }
                | HirExpressionKind::Tuple(..)
                | HirExpressionKind::Binary(..)
                | HirExpressionKind::Unary(..)
                | HirExpressionKind::Call(..)
                | HirExpressionKind::MethodCall(..)
        ) {
            return;
        } else {
            None
        };
        let mut error = SemanticError::from_id(
            ISSUE_MUT_ARGUMENT_NOT_WRITABLE,
            SemanticErrorKind::ImmutableAssignment,
            arg.span,
        )
        .with_arg("position", (position + 1).to_string());
        if let Some(spelling) = origin.and_then(|root| self.def_spelling(root)) {
            error = error.with_arg("binding", spelling);
        }
        self.errors.push(error);
    }

    /// `target ⇇ value`: copy the values of `value` into the existing storage of `target`.
    pub(super) fn check_copy_into(&mut self, target: &HirExpression, value: &HirExpression) {
        let window = self.contiguous_window_root(target);
        let key = window
            .map(|root| (root, Vec::new()))
            .or_else(|| Self::place_key(target));
        if window.is_none()
            && (!self.tensor_view_origins(target).is_empty() || self.is_tensor_view(target))
        {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_COPY_INTO_TARGET_VIEW,
                target.span,
            );
        } else if key.is_none() {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_COPY_INTO_TARGET_NOT_STORAGE,
                target.span,
            );
        }
        if let Some(key) = &key
            && self.copy_into_overlaps(key, value)
        {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_COPY_INTO_ALIAS,
                value.span,
            );
        }
        self.visit_expr(value);
        let Some((root, _)) = key else {
            self.visit_expr(target);
            return;
        };
        if self.body.bindings.is_de_param(root)
            || self.body.bindings.has_flag(root, BindingFlags::DE_ALIAS)
        {
            self.error(
                SemanticErrorKind::AssignToImmutableBorrow,
                ISSUE_ASSIGN_TO_DE_PARAMETER,
                target.span,
            );
        }
        if (self.body.bindings.has_flag(root, BindingFlags::REF_ROOT)
            && self.body.bindings.param_usage(root).is_none())
            || window.is_some()
                && super::super::tensor_window::writable_window_receiver(
                    target,
                    self.types,
                    self.interner,
                )
                .is_some_and(|receiver| self.arg_is_ref_view(receiver))
        {
            self.error(
                SemanticErrorKind::AssignToImmutableBorrow,
                ISSUE_ASSIGN_THROUGH_REF,
                target.span,
            );
        }
        if let Some(origin) = self.body.bindings.nonmut_tensor_origin(root) {
            self.nonmut_tensor_write_error(origin, target.span);
        }
        if let Some(origin) = self.body.bindings.nonmut_agg_alias_origin(root) {
            self.nonmut_agg_write_error(origin, target.span);
        }
        self.check_projection_inputs(target);
        self.write_use(root, target.span);
    }

    /// Reject a plain `←` of a whole tensor into a `mut` tensor parameter inside a kernel.
    pub(super) fn check_mut_tensor_param_rebind(&mut self, target: &HirExpression) {
        if self.body.control.body_kind.is_kernel()
            && let HirExpressionKind::Path(def_id) = &target.kind
            && self
                .body
                .bindings
                .has_flag(*def_id, BindingFlags::MUT_PARAM)
            && self.is_tensor_typed(target)
        {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_MUT_TENSOR_PARAM_REBIND,
                target.span,
            );
        }
    }

    /// Borrow the whole root while still checking index/optional-chain inputs.
    pub(super) fn borrow_from_expr(
        &mut self,
        expr: &HirExpression,
        kind: BorrowKind,
        borrower: Option<DefId>,
    ) {
        self.seed_place_root(expr);
        if let Some((def_id, path)) = Self::place_key(expr)
            .or_else(|| Self::root_def_id(expr).map(|def_id| (def_id, Vec::new())))
        {
            let acquisition_node = self.body.control.stmt_node;
            self.check_projection_inputs(expr);
            self.body.control.stmt_node = acquisition_node;
            self.borrow_place_with(def_id, path, borrower, kind, expr.span);
        } else {
            self.check_expr(expr);
        }
    }

    /// Transfer a whole root, including for a projection.
    pub(super) fn move_from_expr(&mut self, expr: &HirExpression) {
        if let Some(def_id) = Self::root_def_id(expr) {
            self.check_projection_inputs(expr);
            self.move_use(def_id, expr.span);
        } else {
            self.check_expr(expr);
        }
    }

    /// Track explicit `&`/`&mut` for `mut` roots in every mode, and for other
    /// roots only in the legacy Rust approximation.
    pub(super) fn tracks_explicit_ref(&self, def_id: DefId) -> bool {
        self.policy.is_rust_lifetime()
            || self.body.bindings.has_flag(def_id, BindingFlags::MUT_ROOT)
    }

    /// Exclusive-borrow bind of a `mut` local from a path (or projection root).
    pub(super) fn bind_mut_from(&mut self, rhs: &HirExpression, borrower: Option<DefId>) {
        self.borrow_from_expr(rhs, BorrowKind::Mutable, borrower);
    }

    /// Shared-borrow bind of a `ref` local from a path (or projection root).
    pub(super) fn bind_ref_from(&mut self, rhs: &HirExpression, borrower: Option<DefId>) {
        self.borrow_from_expr(rhs, BorrowKind::Shared, borrower);
    }

    /// Bind-site duplicate acquisition for a `copy` destination.
    pub(super) fn bind_copy_from(&mut self, rhs: &HirExpression) {
        self.check_expr(rhs);
    }

    /// Bind-site move tracking for an `own` destination.
    pub(super) fn bind_own_from(&mut self, rhs: &HirExpression) {
        match &rhs.kind {
            HirExpressionKind::Path(_) if self.arg_is_exclusive(rhs) => {
                self.move_from_expr(rhs);
            }
            HirExpressionKind::Path(def_id) => {
                self.check_expr(rhs);
                if self.live_borrow_blocks_move(*def_id) {
                    self.error(
                        SemanticErrorKind::CannotMoveOut,
                        ISSUE_CANNOT_MOVE_WHILE_BORROWED,
                        rhs.span,
                    );
                } else {
                    self.body.bindings.set_unmarked_own_bind(*def_id, rhs.span);
                }
            }
            _ => self.check_expr(rhs),
        }
    }

    /// Recognize exclusivity from either the expression type or its declared root.
    pub(super) fn arg_is_exclusive(&self, expr: &HirExpression) -> bool {
        if expr.ty.is_some_and(|ty| self.types.is_exclusive_value(ty)) {
            return true;
        }
        Self::root_def_id(expr)
            .is_some_and(|def_id| self.body.bindings.has_flag(def_id, BindingFlags::OWN_ROOT))
    }

    /// A later access disproves a tentative dead-source acquisition.
    fn note_live_unmarked_own_bind(&mut self, def_id: DefId) {
        if let Some(span) = self.body.bindings.take_unmarked_own_bind(def_id) {
            self.error_own_bind(ISSUE_UNMARKED_INTO_OWN, span);
        }
    }

    /// Both old-style mutable/move modes and type markers demand nonshared access.
    pub(super) fn dest_is_mut_or_own(&self, param: &ParamType) -> bool {
        matches!(
            param.mode,
            SemanticParamMode::MutRef | SemanticParamMode::Move
        ) || self.types.is_mut_or_own_view(param.ty)
    }

    /// A mutable-reference mode or mutable type marker requires writable input.
    fn dest_is_mut(&self, param: &ParamType) -> bool {
        matches!(param.mode, SemanticParamMode::MutRef) || self.types.is_mut_view(param.ty)
    }

    /// A shared-reference mode or read-only type marker acquires shared access.
    fn dest_is_ref(&self, param: &ParamType) -> bool {
        matches!(param.mode, SemanticParamMode::Ref) || self.types.is_ref_view(param.ty)
    }

    /// Validate a root read against moves and live mutable borrows, including storage aliases.
    pub(super) fn read_use(&mut self, def_id: DefId, span: Span) {
        self.read_place(def_id, &[], span);
    }

    /// Validate a field-path-aware read against moves and overlapping live mutable borrows.
    pub(super) fn read_place(&mut self, def_id: DefId, path: &[Symbol], span: Span) {
        self.note_live_unmarked_own_bind(def_id);
        self.note_live_own_arg(def_id);
        let (region_mut_live, _) = self.region_liveness_for_place(def_id, path);
        let state = self.body.ledger.entry_mut(def_id);
        if state.moved {
            self.error(SemanticErrorKind::UseAfterMove, ISSUE_USE_AFTER_MOVE, span);
            return;
        }
        let direct_mut_conflict = if path.is_empty() {
            state.any_mutable()
        } else {
            state.whole.is_mutable() || self.has_overlapping_field_borrow(def_id, path, true)
        };
        if direct_mut_conflict || region_mut_live {
            self.conflict(ISSUE_USE_WHILE_MUTABLY_BORROWED, def_id, span);
            return;
        }
        if let Some(name) =
            self.conflicting_borrow_on_place(&(def_id, path.to_vec()), def_id, StorageAccess::Read)
        {
            self.conflict(ISSUE_USE_WHILE_MUTABLY_BORROWED, name, span);
        }
    }

    /// Write existing storage (rather than replacing the slot that names it).
    pub(super) fn write_use(&mut self, def_id: DefId, span: Span) {
        self.write_place(def_id, &[], span);
    }

    /// Field-path-aware write to existing storage.
    pub(super) fn write_place(&mut self, def_id: DefId, path: &[Symbol], span: Span) {
        self.write_place_with_access_mode(def_id, path, span, StorageAccess::Mutate, true);
    }

    fn write_place_with_access_mode(
        &mut self,
        def_id: DefId,
        path: &[Symbol],
        span: Span,
        access: StorageAccess,
        check_moved: bool,
    ) {
        if check_moved {
            self.note_live_unmarked_own_bind(def_id);
            self.note_live_own_arg(def_id);
        }
        if let Some(usage) = self.body.bindings.param_usage_mut(def_id)
            && !matches!(usage.mode, HirParamMode::Ref)
        {
            usage.facts.record(ParamUsageFacts::MUTATED);
        }
        // A write through one name reaches every name sharing its storage.
        if let Some(roots) = self.body.aliases.bind_alias_roots.get(&def_id).cloned() {
            for (root, _) in roots {
                if let Some(usage) = self.body.bindings.param_usage_mut(root) {
                    usage.facts.record(ParamUsageFacts::MUTATED);
                }
            }
        }
        let (_region_mut_live, region_any_live) = self.region_liveness_for_place(def_id, path);
        let state = self.body.ledger.entry_mut(def_id);
        if check_moved && state.moved {
            self.error(SemanticErrorKind::UseAfterMove, ISSUE_USE_AFTER_MOVE, span);
            return;
        }
        let direct_conflict = if path.is_empty() {
            state.any_mutable() || state.any_shared()
        } else {
            state.whole.is_mutable()
                || state.whole.is_shared()
                || self.has_overlapping_field_borrow(def_id, path, false)
        };
        if direct_conflict || region_any_live {
            self.conflict(ISSUE_WRITE_WHILE_BORROWED, def_id, span);
        } else if let Some(name) =
            self.conflicting_borrow_on_place(&(def_id, path.to_vec()), def_id, access)
        {
            self.conflict(ISSUE_WRITE_WHILE_BORROWED, name, span);
        }
    }

    /// Mark a root unavailable only after its own outstanding borrows permit transfer.
    fn move_use(&mut self, def_id: DefId, span: Span) {
        self.note_live_unmarked_own_bind(def_id);
        self.note_live_own_arg(def_id);
        if let Some(usage) = self.body.bindings.param_usage_mut(def_id) {
            usage.facts.record(ParamUsageFacts::MOVED);
        }
        let blocked = self.live_borrow_blocks_move(def_id);
        if self.body.ledger.is_moved(def_id) {
            self.error(SemanticErrorKind::UseAfterMove, ISSUE_USE_AFTER_MOVE, span);
            return;
        }
        if blocked {
            self.error(
                SemanticErrorKind::CannotMoveOut,
                ISSUE_CANNOT_MOVE_WHILE_BORROWED,
                span,
            );
            return;
        }
        self.body.ledger.mark_moved(def_id);
    }

    /// Retain a shared borrow to scope exit without a borrowing-local region key.
    pub(super) fn borrow_shared(&mut self, def_id: DefId, span: Span) {
        self.borrow_shared_with(def_id, None, span);
    }

    /// Acquire shared access unless the source is moved or mutably borrowed.
    pub(super) fn borrow_shared_with(
        &mut self,
        def_id: DefId,
        borrower: Option<DefId>,
        span: Span,
    ) {
        self.borrow_place_with(def_id, Vec::new(), borrower, BorrowKind::Shared, span);
    }

    /// Retain exclusive access to scope exit without a borrowing-local region key.
    pub(super) fn borrow_mut(&mut self, def_id: DefId, span: Span) {
        self.borrow_mut_with(def_id, None, span);
    }

    /// Acquire exclusive access only if the source is available and unborrowed.
    pub(super) fn borrow_mut_with(&mut self, def_id: DefId, borrower: Option<DefId>, span: Span) {
        self.borrow_place_with(def_id, Vec::new(), borrower, BorrowKind::Mutable, span);
    }

    /// Acquire access to one field path of a root, for a call argument spelled as a projection.
    pub(super) fn borrow_field_with(
        &mut self,
        root: DefId,
        path: Vec<Symbol>,
        kind: BorrowKind,
        span: Span,
    ) {
        self.borrow_place_with(root, path, None, kind, span);
    }

    /// Field-path-aware shared or mutable borrow of `(def_id, path)`.
    pub(super) fn borrow_place_with(
        &mut self,
        def_id: DefId,
        path: Vec<Symbol>,
        borrower: Option<DefId>,
        kind: BorrowKind,
        span: Span,
    ) {
        let is_shared = matches!(kind, BorrowKind::Shared);
        if is_shared
            && let Some(destination) = borrower
            && self
                .body
                .aliases
                .bounded_view_roots
                .contains_key(&destination)
            && self
                .body
                .ledger
                .source_scope_is_shorter(def_id, destination)
            && !self
                .regions
                .zip(self.body.control.stmt_node)
                .is_some_and(|(facts, at)| facts.repoint_stays_in_scope(at, destination, def_id))
        {
            self.report_bounded_view_store(Some(destination), span);
            return;
        }
        let conflict_issue = if is_shared {
            ISSUE_SHARED_BORROW_CONFLICT
        } else {
            ISSUE_MUTABLE_BORROW_CONFLICT
        };
        let (region_mut_live, region_any_live) = self.region_liveness_for_place(def_id, &path);
        let region_conflict = if is_shared {
            region_mut_live
        } else {
            region_any_live
        };
        let access = if is_shared {
            StorageAccess::Read
        } else {
            StorageAccess::Mutate
        };
        let place = (def_id, path);
        let alias_conflict = match borrower {
            Some(acting) => self.conflicting_borrow_on_place(&place, acting, access),
            // A writable call argument can reach the view's backing storage
            // through a different root, even without a local borrower.
            None if !is_shared => self.bounded_backing_conflict(&place),
            None => None,
        };
        let (_, path) = place;
        let state = self.body.ledger.entry_mut(def_id);
        if state.moved {
            self.report_moved_borrow(span);
            return;
        }
        let whole_conflict = match (is_shared, path.is_empty()) {
            (true, true) => state.any_mutable(),
            (true, false) => state.whole.is_mutable(),
            (false, true) => state.any_mutable() || state.any_shared(),
            (false, false) => state.whole.is_mutable() || state.whole.is_shared(),
        };
        if whole_conflict || region_conflict {
            self.conflict(conflict_issue, def_id, span);
            return;
        }
        if !path.is_empty() && self.has_overlapping_field_borrow(def_id, &path, is_shared) {
            self.conflict(conflict_issue, def_id, span);
            return;
        }
        if let Some(name) = alias_conflict {
            self.conflict(conflict_issue, name, span);
            return;
        }
        self.body.ledger.record_borrow(def_id, path, borrower, kind);
    }

    /// Report borrowing an already-moved root using the active policy's diagnostic identity.
    fn report_moved_borrow(&mut self, span: Span) {
        if self.policy.is_rust_lifetime() {
            self.error(
                SemanticErrorKind::BorrowOfMoved,
                ISSUE_BORROW_OF_MOVED,
                span,
            );
        } else {
            self.error(SemanticErrorKind::UseAfterMove, ISSUE_USE_AFTER_MOVE, span);
        }
    }

    /// Whether any outstanding field borrow on `def_id` overlaps `path` under `mutable_only`.
    fn has_overlapping_field_borrow(
        &self,
        def_id: DefId,
        path: &[Symbol],
        mutable_only: bool,
    ) -> bool {
        let Some(state) = self.body.ledger.get(def_id) else {
            return false;
        };
        let target: PlaceKey = (def_id, path.to_vec());
        state.field_borrows.iter().any(|(other_path, other_kind)| {
            (!mutable_only || matches!(other_kind, BorrowKind::Mutable))
                && self.places_overlap(&target, &(def_id, other_path.clone()))
        })
    }

    /// Region-liveness flags for a source's outstanding region-routed borrows:
    /// `(mutable live, any live)`.
    fn region_liveness(&self, def_id: DefId) -> (bool, bool) {
        self.region_liveness_for_place(def_id, &[])
    }

    /// Region-liveness flags filtered by `path` overlap on `def_id`.
    fn region_liveness_for_place(&self, def_id: DefId, path: &[Symbol]) -> (bool, bool) {
        let Some(state) = self.body.ledger.get(def_id) else {
            return (false, false);
        };
        let mut mutable_live = false;
        let mut any_live = false;
        for tracked in &state.region_borrows {
            if !self.tracked_region_live(tracked.source, &tracked.source_path, tracked.borrower) {
                continue;
            }
            let overlaps = path.is_empty()
                || tracked.source_path.is_empty()
                || self.places_overlap(
                    &(def_id, path.to_vec()),
                    &(tracked.source, tracked.source_path.clone()),
                );
            if overlaps {
                any_live = true;
                if matches!(tracked.kind, BorrowKind::Mutable) {
                    mutable_live = true;
                }
            }
        }
        (mutable_live, any_live)
    }

    /// Whether a live borrow of this binding or its bounded storage blocks transfer.
    pub(in super::super) fn live_borrow_blocks_move(&self, def_id: DefId) -> bool {
        self.region_liveness(def_id).1
            || self
                .body
                .ledger
                .get(def_id)
                .is_some_and(|state| state.any_mutable() || state.any_shared())
            || self
                .bounded_backing_conflict(&(def_id, Vec::new()))
                .is_some()
    }

    /// Query all regions matching both borrower and source (a re-pointed view
    /// can contribute multiple regions for the same source). Any missing
    /// companion fact is conservatively live.
    pub(super) fn tracked_region_live(
        &self,
        source: DefId,
        source_path: &[Symbol],
        borrower: DefId,
    ) -> bool {
        let Some(facts) = self.regions else {
            return true;
        };
        let mut matched = facts
            .regions_for(borrower)
            .filter(|region| region.source == source && region.source_path == source_path)
            .peekable();
        if matched.peek().is_none() {
            return true;
        }
        match self.body.control.stmt_node {
            None => true,
            Some(node) => matched.any(|region| region.is_live_at(node)),
        }
    }

    /// Start a borrow-release boundary without snapshotting move/alias state.
    pub(super) fn push_scope(&mut self) {
        self.body.ledger.push_scope();
    }

    /// Undo successful borrow registrations for the innermost scope.
    pub(super) fn pop_scope(&mut self) {
        self.body.ledger.pop_scope();
    }
}
