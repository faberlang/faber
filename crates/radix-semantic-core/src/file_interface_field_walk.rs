//! Portable `field_walk_template` HIR transport across a file interface.
//!
//! `InterfaceFieldWalkTemplate` clones a `field_walk_template` `HirFunction` and its item
//! annotations, replacing arena-local `TypeId` and `Symbol` values with private snapshot-local
//! slots backed by `InterfaceTypeSnapshot` and owned `String` tables. Function-local `DefId`s
//! (parameters, locals, loop/pattern/closure bindings) remain intact and are freshened at
//! instantiation time; external definition references (`Path`/`Variant`/`Struct` outside the
//! function's own bindings) are refused rather than transporting dangling producer IDs.

use crate::file_interface::{
    FileInterfaceError, FileInterfaceResult, InterfaceLibraryIdentity, InterfaceTypeSnapshot,
    import_interface_type_with_resolver, snapshot_interface_type_with_identity,
};
use crate::{Resolver, SemanticGenericParamDefault, TypeId, TypeTable};
use handroll::FxHashSet;
use radix_hir::visit::{
    HirVisitor, HirVisitorMut, walk_expr_mut, walk_function, walk_local_mut, walk_pattern_mut,
    walk_stmt_mut,
};
use radix_hir::{
    DefId, HirAnnotation, HirAnnotationValue, HirCallArg, HirCatch, HirConversionRoute,
    HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirLiteral, HirLocal,
    HirNonNullKind, HirObjectKey, HirOptionalChainKind, HirParam, HirPattern, HirStatement,
    HirStatementKind, HirStoreSite, HirTypeParamConstraint,
};
use radix_lexer::{Interner, Symbol};
use serde::Serialize;

/// Owned `field_walk_template` HIR whose type and symbol references use private snapshot-local
/// slots.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceFieldWalkTemplate {
    /// Cloned HIR function with local slots in every type/symbol position.
    function: HirFunction,
    /// Cloned item annotations with local slots in type/symbol positions.
    annotations: Vec<HirAnnotation>,
    /// Type snapshots in visit order, one entry per reference occurrence.
    types: Vec<InterfaceTypeSnapshot>,
    /// Owned symbol payloads in visit order.
    text: Vec<String>,
}

impl InterfaceFieldWalkTemplate {
    /// Clone a `field_walk_template` function and its annotations, replacing type IDs and symbols
    /// with snapshot-local slots.
    ///
    /// # Errors
    ///
    /// Returns `FieldWalkTemplateUnsupported` if the function references external definitions or
    /// unsupported type/annotation payloads, `FieldWalkTemplateSlotOverflow` if the local slot
    /// namespace overflows `u32`, or propagates type-snapshot failures.
    pub fn snapshot(
        function: &HirFunction,
        annotations: &[HirAnnotation],
        types: &TypeTable,
        interner: &Interner,
        resolver: &Resolver,
        identity: Option<&InterfaceLibraryIdentity>,
    ) -> FileInterfaceResult<Self> {
        if function.test.is_some() || !function.field_walk_template {
            return Err(FileInterfaceError::FieldWalkTemplateUnsupported);
        }
        let bound_defs = collect_bound_defs(function);
        let mut function = function.clone();
        let mut annotations = annotations.to_vec();
        let mut snapshots = Vec::new();
        let mut text = Vec::new();

        rewrite_template(
            &mut function,
            &mut annotations,
            Some(&bound_defs),
            &mut |ty| {
                let snapshot = snapshot_interface_type_with_identity(
                    *ty, types, interner, resolver, identity,
                )?;
                *ty = TypeId(local_slot(snapshots.len())?);
                snapshots.push(snapshot);
                Ok(())
            },
            &mut |symbol| {
                let value = interner.resolve(*symbol).to_owned();
                *symbol = Symbol(local_slot(text.len())?);
                text.push(value);
                Ok(())
            },
        )?;

        Ok(Self {
            function,
            annotations,
            types: snapshots,
            text,
        })
    }

    /// Clone the stored template and remap its local slots into the consumer's arenas.
    ///
    /// # Errors
    ///
    /// Propagates type-import failures or `FieldWalkTemplateUnsupported`.
    pub fn import(
        &self,
        types: &mut TypeTable,
        interner: &mut Interner,
        resolver: &Resolver,
    ) -> FileInterfaceResult<(HirFunction, Vec<HirAnnotation>)> {
        let imported_types = self
            .types
            .iter()
            .map(|snapshot| {
                import_interface_type_with_resolver(snapshot, types, interner, resolver)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?;
        let imported_text: Vec<_> = self.text.iter().map(|s| interner.intern(s)).collect();

        let mut function = self.function.clone();
        let mut annotations = self.annotations.clone();
        rewrite_template(
            &mut function,
            &mut annotations,
            None,
            &mut |ty| {
                *ty = imported_types[ty.0 as usize];
                Ok(())
            },
            &mut |symbol| {
                *symbol = imported_text[symbol.0 as usize];
                Ok(())
            },
        )?;
        Ok((function, annotations))
    }

    /// Zero producer-local spans and HIR IDs so interface digests stay stable
    /// across unrelated provider body edits.
    pub fn scrub_for_digest(&mut self) {
        struct Scrub;
        impl HirVisitorMut for Scrub {
            fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
                expr.id = radix_hir::HirId(0);
                expr.span = radix_lexer::Span::default();
                walk_expr_mut(self, expr);
            }
            fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
                stmt.id = radix_hir::HirId(0);
                stmt.span = radix_lexer::Span::default();
                walk_stmt_mut(self, stmt);
            }
            fn visit_pattern_mut(&mut self, pattern: &mut HirPattern) {
                walk_pattern_mut(self, pattern);
            }
        }
        Scrub.visit_function_mut(&mut self.function);
        for annotation in &mut self.annotations {
            annotation.span = radix_lexer::Span::default();
        }
    }
}

fn local_slot(index: usize) -> FileInterfaceResult<u32> {
    u32::try_from(index).map_err(|_| FileInterfaceError::FieldWalkTemplateSlotOverflow)
}

fn collect_bound_defs(function: &HirFunction) -> FxHashSet<DefId> {
    struct Collector {
        defs: FxHashSet<DefId>,
    }

    impl HirVisitor for Collector {
        fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
            self.defs.insert(def_id);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::For {
                    coordinates,
                    binding,
                    ..
                } => {
                    for (def_id, _) in coordinates {
                        self.defs.insert(*def_id);
                    }
                    self.defs.insert(*binding);
                }
                HirExpressionKind::ForLockstep {
                    coordinates,
                    bindings,
                    ..
                } => {
                    for (def_id, _) in coordinates {
                        self.defs.insert(*def_id);
                    }
                    for (def_id, _) in bindings {
                        self.defs.insert(*def_id);
                    }
                }
                HirExpressionKind::ForRange { bindings, .. } => {
                    for (def_id, _) in bindings {
                        self.defs.insert(*def_id);
                    }
                }
                HirExpressionKind::ForFields {
                    name_binding,
                    value_binding,
                    ..
                } => {
                    self.defs.insert(*name_binding);
                    self.defs.insert(*value_binding);
                }
                HirExpressionKind::MapFields {
                    binder,
                    additional,
                    name_binding,
                    coordinates,
                    ..
                } => {
                    self.defs.insert(*binder);
                    for (_, def, _) in additional {
                        self.defs.insert(*def);
                    }
                    if let Some((def, _)) = name_binding {
                        self.defs.insert(*def);
                    }
                    for (def, _) in coordinates {
                        self.defs.insert(*def);
                    }
                }
                HirExpressionKind::Reduction {
                    coordinates,
                    walk_coordinates,
                    binding,
                    lockstep,
                    prelude,
                    raw_binding,
                    ..
                } => {
                    for (def_id, _) in coordinates {
                        self.defs.insert(*def_id);
                    }
                    for (def_id, _) in walk_coordinates {
                        self.defs.insert(*def_id);
                    }
                    if let Some((def_id, _)) = binding {
                        self.defs.insert(*def_id);
                    }
                    if let Some((def_id, _)) = raw_binding {
                        self.defs.insert(*def_id);
                    }
                    for extra in lockstep {
                        self.defs.insert(extra.binding.0);
                        if let Some((def_id, _)) = extra.raw_binding {
                            self.defs.insert(def_id);
                        }
                    }
                    for stmt in prelude {
                        if let HirStatementKind::Local(local) = &stmt.kind {
                            self.defs.insert(local.def_id);
                        }
                    }
                }
                HirExpressionKind::CarriedReduce { carry, .. } => {
                    self.defs.insert(carry.0);
                }
                HirExpressionKind::Scan {
                    coordinates,
                    binding,
                    ..
                } => {
                    for (def_id, _) in coordinates {
                        self.defs.insert(*def_id);
                    }
                    self.defs.insert(binding.0);
                }
                HirExpressionKind::Sort {
                    binding: Some((def_id, _)),
                    ..
                } => {
                    self.defs.insert(*def_id);
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut collector = Collector {
        defs: FxHashSet::default(),
    };
    walk_function(&mut collector, function);
    collector.defs
}

fn rewrite_template(
    function: &mut HirFunction,
    annotations: &mut [HirAnnotation],
    bound_defs: Option<&FxHashSet<DefId>>,
    ty: &mut impl FnMut(&mut TypeId) -> FileInterfaceResult<()>,
    text: &mut impl FnMut(&mut Symbol) -> FileInterfaceResult<()>,
) -> FileInterfaceResult<()> {
    struct Rewriter<'a, Fty, Ftext> {
        bound_defs: Option<&'a FxHashSet<DefId>>,
        ty: &'a mut Fty,
        text: &'a mut Ftext,
        err: Option<FileInterfaceError>,
    }

    impl<Fty, Ftext> Rewriter<'_, Fty, Ftext>
    where
        Fty: FnMut(&mut TypeId) -> FileInterfaceResult<()>,
        Ftext: FnMut(&mut Symbol) -> FileInterfaceResult<()>,
    {
        fn try_ty(&mut self, t: &mut TypeId) -> bool {
            if self.err.is_some() {
                return false;
            }
            if let Err(e) = (self.ty)(t) {
                self.err = Some(e);
                return false;
            }
            true
        }

        fn try_text(&mut self, s: &mut Symbol) -> bool {
            if self.err.is_some() {
                return false;
            }
            if let Err(e) = (self.text)(s) {
                self.err = Some(e);
                return false;
            }
            true
        }

        fn check_def(&mut self, def_id: DefId) -> bool {
            if self.err.is_some() {
                return false;
            }
            if let Some(bound) = self.bound_defs
                && !bound.contains(&def_id)
            {
                self.err = Some(FileInterfaceError::FieldWalkTemplateUnsupported);
                return false;
            }
            true
        }

        fn rewrite_literal(&mut self, literal: &mut HirLiteral) {
            match literal {
                HirLiteral::String(v) | HirLiteral::Ascii(v) | HirLiteral::Bytes(v) => {
                    self.try_text(v);
                }
                HirLiteral::IntText { text: v, .. } | HirLiteral::FloatText { text: v, .. } => {
                    self.try_text(v);
                }
                HirLiteral::Regex(pattern, flags) => {
                    self.try_text(pattern);
                    if let Some(f) = flags {
                        self.try_text(f);
                    }
                }
                HirLiteral::Int(_)
                | HirLiteral::BigInt(_)
                | HirLiteral::Infinity
                | HirLiteral::NaN
                | HirLiteral::Float(_)
                | HirLiteral::JsonValue(_)
                | HirLiteral::Bool(_)
                | HirLiteral::Nil => {}
            }
        }

        fn rewrite_call_args(&mut self, args: &mut [HirCallArg]) {
            for arg in args {
                if let Some(name) = &mut arg.name {
                    self.try_text(name);
                }
            }
        }

        fn rewrite_store_site(&mut self, site: &mut HirStoreSite) {
            if let Some(slot) = &mut site.slot {
                self.try_text(slot);
            }
        }
    }

    impl<Fty, Ftext> HirVisitorMut for Rewriter<'_, Fty, Ftext>
    where
        Fty: FnMut(&mut TypeId) -> FileInterfaceResult<()>,
        Ftext: FnMut(&mut Symbol) -> FileInterfaceResult<()>,
    {
        fn visit_param_mut(&mut self, param: &mut HirParam) {
            if self.err.is_some() {
                return;
            }
            self.try_text(&mut param.name);
            self.try_ty(&mut param.ty);
            if let Some(default) = &mut param.default {
                self.visit_expr_mut(default);
            }
        }

        fn visit_local_mut(&mut self, local: &mut HirLocal) {
            if self.err.is_some() {
                return;
            }
            self.try_text(&mut local.name);
            if let Some(t) = &mut local.ty {
                self.try_ty(t);
            }
            if let Some(site) = &mut local.await_store {
                self.rewrite_store_site(site);
            }
            walk_local_mut(self, local);
        }

        fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
            if self.err.is_some() {
                return;
            }
            match &mut stmt.kind {
                HirStatementKind::Local(_)
                | HirStatementKind::Expr(_)
                | HirStatementKind::Return(_)
                | HirStatementKind::ReturnThread(_)
                | HirStatementKind::ReduceNext(_)
                | HirStatementKind::ReduceStop
                | HirStatementKind::UnsupportedReduceStop
                | HirStatementKind::Break(_)
                | HirStatementKind::Continue(_)
                | HirStatementKind::Pass
                | HirStatementKind::IncDec(_)
                | HirStatementKind::Guard(_) => {}
            }
            walk_stmt_mut(self, stmt);
        }

        fn visit_cape_mut(&mut self, cape: &mut HirCatch) {
            if self.err.is_some() {
                return;
            }
            self.try_text(&mut cape.binding_name);
            if let Some(t) = &mut cape.binding_ty {
                self.try_ty(t);
            }
            self.visit_block_mut(&mut cape.body);
        }

        fn visit_pattern_mut(&mut self, pattern: &mut HirPattern) {
            if self.err.is_some() {
                return;
            }
            match pattern {
                HirPattern::Wildcard | HirPattern::Or(_) => {}
                HirPattern::Binding(_, name) => {
                    self.try_text(name);
                }
                HirPattern::Alias(_, name, _) => {
                    self.try_text(name);
                }
                HirPattern::Variant(def_id, _) => {
                    self.check_def(*def_id);
                }
                HirPattern::Literal(lit) | HirPattern::NegatedLiteral(lit) => {
                    self.rewrite_literal(lit);
                }
                HirPattern::TypeTest {
                    ty,
                    candidate,
                    binding,
                } => {
                    self.try_ty(ty);
                    if let Some(def_id) = candidate {
                        self.check_def(*def_id);
                    }
                    if let Some((_, name)) = binding {
                        self.try_text(name);
                    }
                }
                HirPattern::Family {
                    family: _,
                    binding,
                    resolved,
                } => {
                    if let Some((_, name)) = binding {
                        self.try_text(name);
                    }
                    if let Some(t) = resolved {
                        self.try_ty(t);
                    }
                }
            }
            walk_pattern_mut(self, pattern);
        }

        #[allow(clippy::too_many_lines)]
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if self.err.is_some() {
                return;
            }
            if let Some(t) = &mut expr.ty {
                self.try_ty(t);
            }
            match &mut expr.kind {
                HirExpressionKind::Path(def_id) => {
                    self.check_def(*def_id);
                }
                HirExpressionKind::Literal(lit) => self.rewrite_literal(lit),
                HirExpressionKind::Call(_, type_args, args, error_arm) => {
                    for t in type_args {
                        self.try_ty(t);
                    }
                    self.rewrite_call_args(args);
                    if let Some(def_id) = error_arm {
                        self.check_def(*def_id);
                    }
                }
                HirExpressionKind::MethodCall(_, name, type_args, args, error_arm) => {
                    self.try_text(name);
                    for t in type_args {
                        self.try_ty(t);
                    }
                    self.rewrite_call_args(args);
                    if let Some(def_id) = error_arm {
                        self.check_def(*def_id);
                    }
                }
                HirExpressionKind::Field(_, name) | HirExpressionKind::Embed(name) => {
                    self.try_text(name);
                }
                HirExpressionKind::OptionalChain(_, kind) => match kind {
                    HirOptionalChainKind::Member(name) => {
                        self.try_text(name);
                    }
                    HirOptionalChainKind::Index(_) => {}
                    HirOptionalChainKind::Call(args) => self.rewrite_call_args(args),
                },
                HirExpressionKind::NonNull(_, kind) => match kind {
                    HirNonNullKind::Value | HirNonNullKind::Index(_) => {}
                    HirNonNullKind::Member(name) => {
                        self.try_text(name);
                    }
                    HirNonNullKind::Call(args) => self.rewrite_call_args(args),
                },
                HirExpressionKind::Tuple(_, type_args) => {
                    if let Some(type_args) = type_args {
                        for t in type_args {
                            self.try_ty(t);
                        }
                    }
                }
                HirExpressionKind::Struct(def_id, fields) => {
                    self.check_def(*def_id);
                    for (name, _) in fields {
                        self.try_text(name);
                    }
                }
                HirExpressionKind::FormatCall(template, _) => {
                    self.try_text(template);
                }
                HirExpressionKind::CallDefault { err_ty, .. } => {
                    if let Some(t) = err_ty {
                        self.try_ty(t);
                    }
                }
                HirExpressionKind::Closure(_, ret_ty, err_ty, _) => {
                    if let Some(t) = ret_ty {
                        self.try_ty(t);
                    }
                    if let Some(t) = err_ty {
                        self.try_ty(t);
                    }
                }
                HirExpressionKind::Ascribe {
                    target, entries, ..
                } => {
                    self.try_ty(target);
                    if let Some(entries) = entries {
                        for entry in entries {
                            match &mut entry.key {
                                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                                    self.try_text(name);
                                }
                                HirObjectKey::Computed(_) | HirObjectKey::Spread(_) => {}
                            }
                        }
                    }
                }
                HirExpressionKind::Conversion {
                    target,
                    params,
                    route,
                    implicit,
                    ..
                } => {
                    let HirConversionTarget::Type(t) = target;
                    self.try_ty(t);
                    for p in params {
                        self.try_text(p);
                    }
                    if let Some(route) = route {
                        match route {
                            HirConversionRoute::Enum { members, .. } => {
                                for member in members {
                                    self.check_def(member.variant);
                                    self.try_text(&mut member.name);
                                }
                            }
                            HirConversionRoute::Function { def_id, .. } => {
                                self.check_def(*def_id);
                            }
                        }
                    }
                    if let Some(site) = implicit {
                        self.rewrite_store_site(site);
                    }
                }
                HirExpressionKind::ShapedConversion(conversion) => {
                    self.try_ty(&mut conversion.target_element);
                    for param in &mut conversion.params {
                        self.try_text(param);
                    }
                }
                HirExpressionKind::ConversionAssign { params, .. }
                | HirExpressionKind::ShapedConversionAssign(
                    radix_hir::HirShapedConversionAssign { params, .. },
                ) => {
                    for p in params {
                        self.try_text(p);
                    }
                }
                HirExpressionKind::Widen { from, to, .. } => {
                    self.try_ty(from);
                    self.try_ty(to);
                }
                HirExpressionKind::Route { route, .. } => {
                    self.try_text(route);
                }
                HirExpressionKind::TypeCheck { ty, .. } => {
                    self.try_ty(ty);
                }
                HirExpressionKind::Format { spec, .. } => {
                    self.try_text(spec);
                }
                HirExpressionKind::For {
                    coordinates,
                    binding_name,
                    binding_ty,
                    ..
                } => {
                    for (_, name) in coordinates {
                        self.try_text(name);
                    }
                    self.try_text(binding_name);
                    if let Some(t) = binding_ty {
                        self.try_ty(t);
                    }
                }
                HirExpressionKind::ForLockstep {
                    coordinates,
                    bindings,
                    ..
                } => {
                    for (_, name) in coordinates {
                        self.try_text(name);
                    }
                    for (_, name) in bindings {
                        self.try_text(name);
                    }
                }
                HirExpressionKind::ForRange { bindings, .. } => {
                    for (_, name) in bindings {
                        self.try_text(name);
                    }
                }
                HirExpressionKind::ForFields {
                    name_binding_name,
                    value_binding_name,
                    steps,
                    ..
                } => {
                    self.try_text(name_binding_name);
                    self.try_text(value_binding_name);
                    for step in steps {
                        self.try_text(&mut step.name);
                    }
                }
                HirExpressionKind::MapFields {
                    binder_name,
                    additional,
                    name_binding,
                    coordinates,
                    conversion,
                    steps,
                    ..
                } => {
                    self.try_text(binder_name);
                    if let Some(ty) = conversion {
                        self.try_ty(ty);
                    }
                    for (_, _, name) in additional {
                        self.try_text(name);
                    }
                    if let Some((_, name)) = name_binding {
                        self.try_text(name);
                    }
                    for (_, name) in coordinates {
                        self.try_text(name);
                    }
                    for step in steps {
                        self.try_text(&mut step.name);
                    }
                }
                HirExpressionKind::Reduction {
                    coordinates,
                    walk_coordinates,
                    binding,
                    lockstep,
                    raw_binding,
                    ..
                } => {
                    for (_, name) in coordinates {
                        self.try_text(name);
                    }
                    for (_, name) in walk_coordinates {
                        self.try_text(name);
                    }
                    if let Some((_, name)) = binding {
                        self.try_text(name);
                    }
                    if let Some((_, name)) = raw_binding {
                        self.try_text(name);
                    }
                    for extra in lockstep {
                        self.try_text(&mut extra.binding.1);
                        if let Some((_, name)) = &mut extra.raw_binding {
                            self.try_text(name);
                        }
                    }
                }
                HirExpressionKind::CarriedReduction { carry, .. } => {
                    self.try_text(&mut carry.1);
                }
                HirExpressionKind::CarriedReduce {
                    carry, state_ty, ..
                } => {
                    self.try_text(&mut carry.1);
                    if let Some(ty) = state_ty {
                        self.try_ty(ty);
                    }
                }
                HirExpressionKind::Scan {
                    coordinates,
                    binding,
                    ..
                } => {
                    for (_, name) in coordinates {
                        self.try_text(name);
                    }
                    self.try_text(&mut binding.1);
                }
                HirExpressionKind::Sort { binding, .. } => {
                    if let Some((_, name)) = binding {
                        self.try_text(name);
                    }
                }
                HirExpressionKind::SortKeys { keys, .. } => {
                    for key in keys {
                        self.try_text(&mut key.name);
                    }
                }
                HirExpressionKind::Empty
                | HirExpressionKind::Binary(_, _, _)
                | HirExpressionKind::ShapedCompare(_)
                | HirExpressionKind::Unary(_, _)
                | HirExpressionKind::Gradient { .. }
                | HirExpressionKind::Index(_, _)
                | HirExpressionKind::Block(_)
                | HirExpressionKind::If { .. }
                | HirExpressionKind::Match { .. }
                | HirExpressionKind::PolicyDispatch { .. }
                | HirExpressionKind::PolicyTest { .. }
                | HirExpressionKind::Range { .. }
                | HirExpressionKind::Assign(_, _)
                | HirExpressionKind::Marked { .. }
                | HirExpressionKind::Array(_)
                | HirExpressionKind::ReadLine
                | HirExpressionKind::Comptime(_)
                | HirExpressionKind::Assert(_, _)
                | HirExpressionKind::Panic(_)
                | HirExpressionKind::Throw(_)
                | HirExpressionKind::Handled { .. }
                | HirExpressionKind::Trap(_)
                | HirExpressionKind::LegacySuspend(_)
                | HirExpressionKind::ReturnAwait(_)
                | HirExpressionKind::Await(_)
                | HirExpressionKind::Yield(_)
                | HirExpressionKind::Ref(_, _)
                | HirExpressionKind::Deref(_)
                | HirExpressionKind::CopyInto { .. }
                | HirExpressionKind::SinkInto { .. }
                | HirExpressionKind::PointConstruct { .. }
                | HirExpressionKind::SpaceSpecialize { .. }
                | HirExpressionKind::Error => {}
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut rewriter = Rewriter {
        bound_defs,
        ty,
        text,
        err: None,
    };

    rewriter.try_text(&mut function.name);
    for type_param in &mut function.type_params {
        rewriter.try_text(&mut type_param.name);
        match &mut type_param.constraint {
            HirTypeParamConstraint::OneOf(tys) => {
                for t in tys {
                    rewriter.try_ty(t);
                }
            }
            HirTypeParamConstraint::Implements(_) => {
                return Err(FileInterfaceError::FieldWalkTemplateUnsupported);
            }
            HirTypeParamConstraint::Any
            | HirTypeParamConstraint::Float
            | HirTypeParamConstraint::Signed
            | HirTypeParamConstraint::Unsigned
            | HirTypeParamConstraint::Bits
            | HirTypeParamConstraint::Word
            | HirTypeParamConstraint::Page
            | HirTypeParamConstraint::Decimal => {}
        }
        if let Some(default) = &mut type_param.default {
            match default {
                SemanticGenericParamDefault::Type(t) => {
                    rewriter.try_ty(t);
                }
                SemanticGenericParamDefault::Size(_)
                | SemanticGenericParamDefault::PolicyName(_)
                | SemanticGenericParamDefault::Policy(_) => {}
            }
        }
    }
    for param in &mut function.params {
        rewriter.visit_param_mut(param);
    }
    if let Some(cli_args) = &mut function.cli_args {
        rewriter.visit_param_mut(cli_args);
    }
    if let Some(ret) = &mut function.ret_ty {
        rewriter.try_ty(ret);
    }
    if let Some(err) = &mut function.err_ty {
        rewriter.try_ty(err);
    }
    if let Some(body) = &mut function.body {
        rewriter.visit_block_mut(body);
    }
    for ann in annotations {
        if !ann.raw_args.is_empty() {
            return Err(FileInterfaceError::FieldWalkTemplateUnsupported);
        }
        rewriter.try_text(&mut ann.family);
        for field in &mut ann.fields {
            rewriter.try_text(&mut field.name);
            match &mut field.value {
                HirAnnotationValue::Expr(expr) => rewriter.visit_expr_mut(expr),
                HirAnnotationValue::Type(t) => {
                    rewriter.try_ty(t);
                }
                HirAnnotationValue::Symbol(s) | HirAnnotationValue::String(s) => {
                    rewriter.try_text(s);
                }
                HirAnnotationValue::Int(_)
                | HirAnnotationValue::Float(_)
                | HirAnnotationValue::Bool(_)
                | HirAnnotationValue::Nil => {}
            }
        }
    }

    if let Some(err) = rewriter.err {
        return Err(err);
    }
    Ok(())
}
