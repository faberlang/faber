//! Collect Rust target emission needs from typed HIR.
//!
//! Owns the `RustNeeds` structure that tracks imports, runtime dependencies
//! (`needs_faber_runtime`, `needs_frame_shim`), and used import `DefId`s.
//! Enters typed HIR + `TypeTable`; leaves a `RustNeeds` for the module emitter.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Concrete Fx hash types are the leaf contract at this seam.
// Guarded known-range casts.
// ABI-flagged emitter state.
#![allow(
    clippy::implicit_hasher,
    clippy::cast_possible_truncation,
    clippy::struct_excessive_bools
)]
use radix_hir::{DefId, HirModule};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::collections::BTreeSet;

#[cfg(test)]
#[path = "needs_test.rs"]
mod tests;

/// Rust target emission needs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RustNeeds {
    /// `use` paths to emit in the prelude (std + crate imports).
    pub imports: BTreeSet<String>,
    /// Local definitions used by non-binding HIR sites, including imported
    /// definitions whose resolved key is represented by portable identity.
    pub used_import_defs: handroll::FxHashSet<DefId>,
    /// Whether generated code depends on the `faber` language-runtime crate.
    pub needs_faber_runtime: bool,
    /// Whether frame shim helpers must be prepended.
    pub needs_frame_shim: bool,
    /// Whether generated code calls the exact decimal helpers of the `faber`
    /// crate (`faber::dec::add`, `faber::dec::store`, `faber::dec::parse`, …)
    /// because a decimal width is used. Implies `needs_faber_runtime`.
    pub needs_decimal_helper: bool,
    /// Whether generated code calls the exact-integer helpers of the `faber`
    /// crate (`faber::exact::int`, `faber::exact::div`, `faber::exact::store`,
    /// …) because the module computes integer arithmetic, stores into a
    /// narrowing slot, or compares an integer with a float. Implies
    /// `needs_faber_runtime`.
    pub needs_exact_int_helper: bool,
    /// Whether generated code calls the unbounded-integer helpers of the
    /// `faber` crate (`faber::inf::div`, `faber::inf::big`, …) because `inf` is
    /// used. Implies `needs_faber_runtime`.
    pub needs_big_integer_helper: bool,
    /// Whether the generated `faber` runtime dependency needs its optional `regex` feature,
    /// for regex values or the Unicode Nd character-classification helper.
    pub needs_regex: bool,
}

/// Collect Rust needs from typed HIR (no body-text scan).
///
/// `source_imports` come from HIR import declarations (identity-based paths).
/// When `resolved_uses` is provided, used import `DefId`s are recorded for
/// package assembly; spelling still comes from the HIR import path, never from
/// filename stems or emitted identifiers.
#[must_use]
pub fn collect_rust_needs(
    hir: &HirModule,
    types: &TypeTable,
    source_imports: BTreeSet<String>,
    resolved_uses: Option<&handroll::FxHashSet<DefId>>,
) -> RustNeeds {
    let used_import_defs = resolved_uses.cloned().unwrap_or_default();
    let mut needs = RustNeeds {
        imports: source_imports,
        used_import_defs,
        needs_faber_runtime: false,
        needs_frame_shim: crate::frame_shim::hir_needs_frame_shim(hir),
        needs_decimal_helper: false,
        needs_exact_int_helper: hir_uses_exact_int(hir, types),
        needs_big_integer_helper: false,
        needs_regex: false,
    };

    for index in 0..types.type_count() {
        record_rust_type_needs(types.get(TypeId(index as u32)), types, &mut needs);
    }
    // `inf` bounded-operand operands widen through the exact `i128` helpers.
    needs.needs_exact_int_helper |= needs.needs_big_integer_helper;
    // The exact-integer helpers live in `faber::exact`: a program that calls
    // one depends on the runtime crate.
    needs.needs_faber_runtime |= needs.needs_exact_int_helper;
    // The decimal helpers live in `faber::dec`, for the same reason.
    needs.needs_faber_runtime |= needs.needs_decimal_helper;
    // The unbounded-integer helpers live in `faber::inf`, for the same reason.
    needs.needs_faber_runtime |= needs.needs_big_integer_helper;
    // The `¶` renderers live in `faber::format`, for the same reason.
    needs.needs_faber_runtime |= crate::format_value::hir_needs_format_helpers(hir);
    // The lazy sync-generator carrier lives in `faber::Gen` / `faber::Yield`.
    needs.needs_faber_runtime |= hir_declares_sync_generator(hir);
    // A structurally eligible lane copy may be lowered to the host runtime.
    // Alias and bounds checks happen later, so this deliberately over-approximates.
    needs.needs_faber_runtime |= hir_has_host_lane_copy(hir, types);
    needs.needs_faber_runtime |= hir_has_float_pair_method(hir, types);
    // `block_on` lives in `faber::r#gen`: an entry that awaits calls it.
    needs.needs_faber_runtime |= hir.entry.as_ref().is_some_and(|entry| {
        hir.entry_is_async || crate::prelude::block_contains_await(entry, types)
    });
    // Every type table seeds each primitive, so the walk above sees the regex
    // primitive in every program; the fact is a regex type in use in the HIR.
    needs.needs_regex = hir_uses_regex(hir, types);
    // The Unicode Nd predicate is provided by the regex-syntax-backed runtime category table.
    needs.needs_faber_runtime |= needs.needs_regex;

    needs
}

/// A zero-argument float method with a same-width pair result may use the float runtime.
fn hir_has_float_pair_method(hir: &HirModule, types: &TypeTable) -> bool {
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind};

    struct Detector<'a>(&'a TypeTable, bool);
    impl HirVisitor for Detector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(receiver, _, _, args, _) = &expr.kind
                && args.is_empty()
                && let Some(member) = expr.ty.and_then(|ty| self.0.binary_float_pair_member(ty))
                && receiver
                    .ty
                    .is_some_and(|ty| self.0.peel_access_marker(ty).1 == member)
            {
                self.1 = true;
            }
            if !self.1 {
                walk_expr(self, expr);
            }
        }
    }
    let mut detector = Detector(types, false);
    detector.visit_program(hir);
    detector.1
}

/// Conservatively reserve the runtime dependency for possible host lane copies.
fn hir_has_host_lane_copy(hir: &HirModule, types: &TypeTable) -> bool {
    use radix_hir::HirExpression;
    use radix_hir::visit::{HirVisitor, walk_expr};

    struct Detector<'a> {
        types: &'a TypeTable,
        found: bool,
    }
    impl HirVisitor for Detector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.found |=
                radix_codegen_shared::host_lane::host_lane_copy_candidate(expr, self.types)
                    .is_some();
            walk_expr(self, expr);
        }
    }
    let mut detector = Detector {
        types,
        found: false,
    };
    detector.visit_program(hir);
    detector.found
}

/// Whether any function in the module is a sync generator (`fiunt`).
fn hir_declares_sync_generator(hir: &HirModule) -> bool {
    use radix_hir::HirFunction;
    use radix_hir::visit::{HirVisitor, walk_function};

    struct Detector {
        found: bool,
    }

    impl HirVisitor for Detector {
        fn visit_function(&mut self, function: &HirFunction) {
            if function.is_generator && !function.is_async {
                self.found = true;
            }
            walk_function(self, function);
        }
    }

    let mut detector = Detector { found: false };
    detector.visit_program(hir);
    detector.found
}

/// Whether the module uses regex support or calls a `littera` predicate that needs the
/// regex-syntax-backed Unicode Nd table from the `faber` runtime.
fn hir_uses_regex(hir: &HirModule, types: &TypeTable) -> bool {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_field, walk_function};
    use radix_hir::{HirExpression, HirExpressionKind, HirField, HirFunction, HirLocal, HirParam};

    struct Detector<'a> {
        types: &'a TypeTable,
        found: bool,
    }

    impl Detector<'_> {
        fn note(&mut self, ty: Option<TypeId>) {
            if self.found {
                return;
            }
            let Some(ty) = ty else { return };
            let mut scratch = RustNeeds::default();
            record_rust_type_needs(self.types.get(ty), self.types, &mut scratch);
            self.found = scratch.needs_regex;
        }
    }

    impl HirVisitor for Detector<'_> {
        fn visit_function(&mut self, function: &HirFunction) {
            self.note(function.ret_ty);
            self.note(function.err_ty);
            walk_function(self, function);
        }

        fn visit_param(&mut self, param: &HirParam) {
            self.note(Some(param.ty));
            self.visit_def(param.def_id, param.name);
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }

        fn visit_field(&mut self, field: &HirField) {
            self.note(Some(field.ty));
            walk_field(self, field);
        }

        fn visit_local(&mut self, local: &HirLocal) {
            self.note(local.ty);
            radix_hir::visit::walk_local(self, local);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            self.note(expr.ty);
            if let HirExpressionKind::MethodCall(receiver, _, _, _, _) = &expr.kind
                && receiver.ty.is_some_and(|ty| {
                    let (_, payload) = self.types.peel_access_marker(ty);
                    matches!(
                        self.types.get(payload),
                        Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
                            if matches!(
                                self.types.get_index(*capacity),
                                radix_types::IndexExpr::Literal(1)
                            )
                    )
                })
            {
                // A character predicate may use the Unicode Nd runtime helper.
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }

    let mut detector = Detector {
        types,
        found: false,
    };
    detector.visit_program(hir);
    detector.found
}

/// Whether the module computes integer arithmetic, stores into a narrowing
/// slot, or compares an integer with a float. Over-approximates: a helper the
/// module never calls is dead code, which the prelude allows.
fn hir_uses_exact_int(hir: &HirModule, types: &TypeTable) -> bool {
    use crate::float_cell::effective_width;
    use radix_hir::visit::{HirVisitor, walk_expr, walk_local};
    use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirLocal, HirUnOp};
    use radix_types::numeric_width::numerus_integer_width;

    struct Detector<'a> {
        types: &'a TypeTable,
        found: bool,
    }

    impl Detector<'_> {
        fn integer(&self, expr: &HirExpression) -> bool {
            expr.ty
                .is_some_and(|ty| numerus_integer_width(self.types, ty).is_some())
        }

        /// A decimal operand compares exactly against a float through the
        /// scaled-float helper (ruling 22).
        fn decimal(&self, expr: &HirExpression) -> bool {
            expr.ty
                .and_then(|ty| effective_width(self.types, ty))
                .is_some_and(radix_types::NumericWidth::is_decimal)
        }
    }

    impl HirVisitor for Detector<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            self.found |= local.await_store.is_some();
            walk_local(self, local);
        }

        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            // A checked integer list element `xs[i]↑` stores through `faber::exact::store`.
            if let radix_hir::HirStatementKind::IncDec(inc_dec) = &stmt.kind {
                self.found |= crate::expr::is_exact_inc_dec(&inc_dec.target, self.types);
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            self.found |= match &expr.kind {
                HirExpressionKind::Binary(op, lhs, rhs) => {
                    self.decimal(lhs)
                        || self.decimal(rhs)
                        || !matches!(
                            op,
                            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::And | HirBinOp::Or
                        ) && (self.integer(expr) || self.integer(lhs) || self.integer(rhs))
                }
                HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, _) => self.integer(expr),
                HirExpressionKind::Conversion { implicit, .. } => implicit.is_some(),
                // An integer method on an integer receiver (`abs`, `potentia`)
                // and a list `.summa()` both evaluate exactly in `i128` (ruling 21).
                HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                    self.integer(expr)
                        && (self.integer(receiver)
                            || (args.is_empty()
                                && receiver.ty.is_some_and(|ty| {
                                    matches!(
                                        self.types.get(self.types.peel_access_marker(ty).1),
                                        radix_types::Type::Array(_) | radix_types::Type::Tensor(..)
                                    )
                                })))
                }
                _ => false,
            };
            walk_expr(self, expr);
        }
    }

    let mut detector = Detector {
        types,
        found: false,
    };
    detector.visit_program(hir);
    detector.found
}

/// Parent may call this after mapping `handroll::FxHashSet`<DefId> → `DefId` set.
#[must_use]
pub fn used_import_defs_from_set(defs: &handroll::FxHashSet<DefId>) -> handroll::FxHashSet<DefId> {
    defs.clone()
}

pub(crate) fn record_rust_type_needs(ty: &Type, types: &TypeTable, needs: &mut RustNeeds) {
    match ty {
        Type::SizedNumeric(_, width) if width.is_decimal() => {
            needs.needs_decimal_helper = true;
        }
        // The unbounded integer is the runtime bignum.
        Type::SizedNumeric(_, width) if width.is_unbounded() => {
            needs.needs_faber_runtime = true;
            needs.needs_big_integer_helper = true;
        }
        Type::Map(_, _) => {
            needs.imports.insert("std::collections::HashMap".to_owned());
        }
        Type::Set(_) => {
            needs.imports.insert("std::collections::HashSet".to_owned());
        }
        // Structural ratio carriers do not need a map import. Recurse so
        // nested field carriers still contribute their own backend needs.
        Type::Record(fields) => {
            for field_ty in fields.values() {
                record_rust_type_needs(types.get(*field_ty), types, needs);
            }
        }
        Type::Promise(_) | Type::PromiseFailable(_, _) => {
            needs.imports.insert("std::future::Future".to_owned());
        }
        Type::Primitive(Primitive::Regex) => {
            needs.needs_faber_runtime = true;
            needs.needs_regex = true;
        }
        Type::Primitive(
            Primitive::Json
            | Primitive::Match
            | Primitive::Instant
            | Primitive::Ascii
            | Primitive::Unknown
            | Primitive::Value,
        )
        | Type::SizedInstant(_)
        | Type::Range(..)
        | Type::Tensor(_, _)
        | Type::Sparse(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        // A half float is an `f32` carrier; its bit-pattern conversions live in
        // `faber::float`.
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F16 | NumericWidth::BF16) => {
            needs.needs_faber_runtime = true;
        }
        Type::Queue(inner) | Type::Stack(inner) | Type::Cursor(inner) => {
            needs.needs_faber_runtime = true;
            record_rust_type_needs(types.get(*inner), types, needs);
        }
        Type::Heap { element, .. }
        | Type::BoundedQueue { element, .. } | Type::BoundedStack { element, .. } => {
            needs.needs_faber_runtime = true;
            record_rust_type_needs(types.get(*element), types, needs);
        }
        Type::Alias(_, inner)
        | Type::Ref(_, inner)
        | Type::Option(inner)
        | Type::Array(inner)
        | Type::Atomic(inner) => {
            record_rust_type_needs(types.get(*inner), types, needs);
        }
        Type::AsyncCursor(item, alternate) => {
            // The async-generator cursor lives in `faber::AsyncCursor`.
            needs.needs_faber_runtime = true;
            record_rust_type_needs(types.get(*item), types, needs);
            record_rust_type_needs(types.get(*alternate), types, needs);
        }
        Type::Applied(base, args) => {
            record_rust_type_needs(types.get(*base), types, needs);
            for arg in args {
                if let radix_types::AppliedArg::Type(id) = arg {
                    record_rust_type_needs(types.get(*id), types, needs);
                }
            }
        }
        Type::Func(sig) => {
            for param in &sig.params {
                record_rust_type_needs(types.get(param.ty), types, needs);
            }
            record_rust_type_needs(types.get(sig.ret), types, needs);
            if let Some(err) = sig.err {
                record_rust_type_needs(types.get(err), types, needs);
            }
        }
        Type::Union(members) => {
            for member in members {
                record_rust_type_needs(types.get(*member), types, needs);
            }
        }
        // Spaces and points are refused before Rust emission and carry no runtime needs.
        Type::Space(_) | Type::Point(_) => {}
        _ => {}
    }
}
