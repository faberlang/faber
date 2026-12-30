//! Swift target import and runtime-helper needs collection.
//!
//! Scans the HIR program to determine which Swift standard-library and
//! platform imports (`Foundation`, `Darwin`) the generated output requires.
//! Does not emit code; the collected [`SwiftNeeds`] struct drives the
//! prologue in the crate-level `generate` method.

use crate::SwiftCodegen;
use crate::for_each_hir_function;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirLiteral, HirModule};
use radix_types::{Type, TypeId, TypeTable};

/// Swift target emission needs.
///
/// These independent requirement flags map directly to separate runtime
/// helpers and imports; keeping named booleans is clearer than a bitmask.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SwiftNeeds {
    /// Imports selected by the generated Swift module.
    pub imports: SwiftImportNeeds,
    /// Static helper blocks required by emitted Swift code.
    pub helpers: SwiftHelperNeeds,
}

/// Swift module imports required by the emitted program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SwiftImportNeeds {
    /// Whether Foundation import is required (for `Set`, `Data`, `Regex`, etc.).
    pub foundation: bool,
    /// Whether the platform libc import is required for `fputs` stderr via
    /// `mone`: `Darwin` on Apple platforms, `Glibc` elsewhere.
    pub darwin: bool,
    /// Whether the program names the `regex` runtime namespace of the
    /// `FaberRuntime` package: a `regex` or match type anywhere in the type
    /// table, or `text.escape`.
    pub regex_runtime: bool,
}

/// Runtime helper blocks required by the emitted program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SwiftHelperNeeds {
    /// Whether the decimal round-half-even rescale helper is required
    /// (decimal-widths D5).
    pub decimal: bool,
    /// Whether the exact-integer helper block (`faberX*`, d11-6 U6s) is
    /// required.
    pub exact_int: bool,
    /// Whether the unbounded-integer helper block (`faberM*`) is required.
    pub magnus: bool,
    /// Whether the synchronous iterator state machine is required.
    pub sync_generator: bool,
    /// Whether the throwing synchronous iterator state machine is required:
    /// a failable generator whose `next()` rethrows the producer's error.
    pub sync_throwing_generator: bool,
    /// Whether a kernel body carries a `thread lane` tensor loop whose
    /// `FaberLaneLaunch` executor the emitted program names.
    pub lane_launch: bool,
    /// Shared backing for bounded text, including small Swift strings.
    pub bounded_string: bool,
}

impl SwiftNeeds {
    /// Add requirements from another unit.
    pub fn merge(&mut self, other: &Self) {
        self.imports.foundation |= other.imports.foundation;
        self.imports.darwin |= other.imports.darwin;
        self.imports.regex_runtime |= other.imports.regex_runtime;
        self.helpers.decimal |= other.helpers.decimal;
        self.helpers.exact_int |= other.helpers.exact_int;
        self.helpers.magnus |= other.helpers.magnus;
        self.helpers.sync_generator |= other.helpers.sync_generator;
        self.helpers.sync_throwing_generator |= other.helpers.sync_throwing_generator;
        self.helpers.lane_launch |= other.helpers.lane_launch;
        self.helpers.bounded_string |= other.helpers.bounded_string;
    }
}

/// Collect Swift emission needs from HIR/types.
///
/// Tracks which imports the emitted Swift file requires. The fact table is
/// read off the backend's emit context (ARCH-U5 construction contract).
#[must_use]
pub fn collect_swift_needs<'a>(codegen: &'a SwiftCodegen<'a>, hir: &HirModule) -> SwiftNeeds {
    let types = codegen.types;
    let mut needs = SwiftNeeds::default();

    for i in 0..types.type_count() {
        #[allow(clippy::cast_possible_truncation)]
        let id = TypeId(i as u32);
        if super::expr::inf::mentions_inf(codegen, id) {
            codegen.uses_magnus.set(true);
            needs.helpers.magnus = true;
            break;
        }
    }

    for i in 0..types.type_count() {
        #[allow(clippy::cast_possible_truncation)]
        let id = TypeId(i as u32);
        if type_is_decimal(types.get(id)) {
            needs.helpers.decimal = true;
            break;
        }
    }

    for i in 0..types.type_count() {
        #[allow(clippy::cast_possible_truncation)]
        let id = TypeId(i as u32);
        if matches!(types.get(id), Type::Cursor(_)) {
            needs.imports.foundation = true;
            needs.helpers.sync_generator = true;
            break;
        }
    }

    if types_use_set(types) {
        needs.imports.foundation = true;
    }

    // A failable generator returns the throwing carrier, which needs the
    // Dispatch import and its own state-machine block even though its cursor
    // type is the same `Cursor` as a non-throwing generator's.
    for_each_hir_function(hir, |def_id, function| {
        if function.is_generator && codegen.is_failable_def(def_id) {
            needs.imports.foundation = true;
            needs.helpers.sync_throwing_generator = true;
        }
    });

    // Walk the HIR to find expression-level needs.
    let mut walker = SwiftNeedsWalker {
        needs: &mut needs,
        codegen,
        in_kernel: false,
    };
    walker.visit_program(hir);

    needs
}

/// Whether `ty` is, or is built from, a `regex` or a match carrier. The type
/// table interns every primitive up front, so a program's own use of the
/// carriers is read off the types its declarations and expressions carry.
fn type_mentions_regex(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Primitive(radix_types::Primitive::Regex | radix_types::Primitive::Match) => true,
        Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner)
        | Type::Set(inner)
        | Type::Queue(inner)
        | Type::BoundedQueue { element: inner, .. }
        | Type::Stack(inner)
        | Type::BoundedStack { element: inner, .. } => type_mentions_regex(types, *inner),
        Type::Map(key, value) => {
            type_mentions_regex(types, *key) || type_mentions_regex(types, *value)
        }
        Type::Tuple(elements) => elements
            .iter()
            .any(|element| type_mentions_regex(types, *element)),
        _ => false,
    }
}

/// Check whether any type in the program uses `Set`.
fn types_use_set(types: &TypeTable) -> bool {
    for i in 0..types.type_count() {
        #[allow(clippy::cast_possible_truncation)]
        let id = TypeId(i as u32);
        if type_contains_set(types, types.get(id)) {
            return true;
        }
    }
    false
}

/// Whether a type is a decimal-width `number` (decimal-widths D5).
fn type_is_decimal(ty: &Type) -> bool {
    matches!(
        ty,
        Type::SizedNumeric(radix_types::Primitive::Int, width) if width.is_decimal()
    )
}

/// Recursively check if a type contains `Set`.
fn type_contains_set(types: &TypeTable, ty: &Type) -> bool {
    match ty {
        Type::Set(_) => true,
        Type::Array(inner) | Type::Option(inner) | Type::Ref(_, inner) => {
            type_contains_set(types, types.get(*inner))
        }
        Type::Map(key, value) => {
            type_contains_set(types, types.get(*key)) || type_contains_set(types, types.get(*value))
        }
        _ => false,
    }
}

/// Walk the HIR to collect import needs from expression shapes.
struct SwiftNeedsWalker<'a> {
    needs: &'a mut SwiftNeeds,
    /// The fact tables are read off the backend's emit context (ARCH-U5).
    codegen: &'a SwiftCodegen<'a>,
    /// Whether the function being visited is a plain kernel. A `thread lane`
    /// loop inside one names the `FaberLaneLaunch` executor.
    in_kernel: bool,
}

impl SwiftNeedsWalker<'_> {
    /// Note a declaration or expression type that names the regex runtime.
    fn note_type(&mut self, ty: Option<TypeId>) {
        if ty.is_some_and(|ty| type_mentions_regex(self.codegen.types, ty)) {
            self.needs.imports.regex_runtime = true;
        }
    }
}

impl HirVisitor for SwiftNeedsWalker<'_> {
    fn visit_function(&mut self, function: &radix_hir::HirFunction) {
        let previous = self.in_kernel;
        self.in_kernel = function.is_kernel;
        self.note_type(function.ret_ty);
        if function.is_generator && !function.is_async {
            self.needs.imports.foundation = true;
            self.needs.helpers.sync_generator = true;
        }
        radix_hir::visit::walk_function(self, function);
        self.in_kernel = previous;
    }

    fn visit_param(&mut self, param: &radix_hir::HirParam) {
        self.note_type(Some(param.ty));
        self.visit_def(param.def_id, param.name);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    fn visit_field(&mut self, field: &radix_hir::HirField) {
        self.note_type(Some(field.ty));
        radix_hir::visit::walk_field(self, field);
    }

    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        self.note_type(local.ty);
        // The await-binding store node is synthetic (never walked as an
        // expression), so its helper demand is read off the local.
        if local
            .await_store_init(self.codegen.types)
            .is_some_and(|store| crate::expr::expr_uses_exact_helper(self.codegen, &store))
        {
            self.needs.helpers.exact_int = true;
            if local
                .await_store_init(self.codegen.types)
                .is_some_and(|store| crate::expr::expr_uses_magnus_exact(self.codegen, &store))
            {
                self.codegen.uses_magnus.set(true);
                self.needs.helpers.magnus = true;
            }
        }
        radix_hir::visit::walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        if let radix_hir::HirStatementKind::IncDec(inc_dec) = &stmt.kind
            && crate::expr::inc_dec_applies(self.codegen, &inc_dec.target)
        {
            self.needs.helpers.exact_int = true;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.note_type(expr.ty);
        if self.in_kernel
            && matches!(
                &expr.kind,
                HirExpressionKind::For { filum: Some(_), .. }
                    | HirExpressionKind::Reduction {
                        filum: Some(radix_hir::HirFilumDirective::Lane),
                        ..
                    }
            )
        {
            self.needs.helpers.lane_launch = true;
        }
        if crate::expr::expr_uses_exact_helper(self.codegen, expr)
            || crate::expr::is_exact_kernel_sum(self.codegen, expr)
            || crate::expr::is_exact_axis_sum(self.codegen, expr)
        {
            self.needs.helpers.exact_int = true;
            if crate::expr::expr_uses_magnus_exact(self.codegen, expr) {
                self.codegen.uses_magnus.set(true);
                self.needs.helpers.magnus = true;
            }
        }
        // A float `potentia` emits Foundation's `pow`.
        if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
            && crate::expr::access::is_float_potentia(
                self.codegen,
                receiver,
                self.codegen.resolve_symbol(*method),
                args,
            )
        {
            self.needs.imports.foundation = true;
        }
        // Scalar float math (`sqrt`, `exp`, `log`, ...) is Foundation's free
        // functions.
        if let HirExpressionKind::MethodCall(receiver, method, _, _, _) = &expr.kind
            && (radix_codegen_shared::unsupported::scalar_math(
                self.codegen.types,
                receiver.ty,
                self.codegen.resolve_symbol(*method),
            )
            .is_some()
                || radix_codegen_shared::unsupported::scalar_atan2(
                    self.codegen.types,
                    receiver.ty,
                    self.codegen.resolve_symbol(*method),
                )
                || radix_codegen_shared::unsupported::scalar_hypot(
                    self.codegen.types,
                    receiver.ty,
                    self.codegen.resolve_symbol(*method),
                ))
        {
            self.needs.imports.foundation = true;
        }
        if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
            && crate::expr::is_text_escape(self.codegen, receiver, *method, args.len())
        {
            self.needs.imports.regex_runtime = true;
        }
        match &expr.kind {
            // ── A read-all uses `FileHandle.standardInput` ──
            HirExpressionKind::ReadLine => {
                self.needs.imports.foundation = true;
            }

            // ── Literals that need Foundation ──
            HirExpressionKind::Literal(lit) => {
                if let HirLiteral::Bytes(_) = lit {
                    self.needs.imports.foundation = true;
                }
            }

            // ── Conversions to/from bytes need Foundation ──
            HirExpressionKind::Conversion { source, target, .. } => {
                // Check source type. A `list<b8>` text decode is
                // `String(data: Data(..), encoding:)`.
                if let Some(ty) = source.ty
                    && (needs_foundation_for_ty(self.codegen.types, ty)
                        || is_b8_list(self.codegen.types, ty))
                {
                    self.needs.imports.foundation = true;
                }
                // Check target type.
                let radix_hir::HirConversionTarget::Type(ty) = target;
                if needs_foundation_for_ty(self.codegen.types, *ty) {
                    self.needs.imports.foundation = true;
                }
            }

            // ── Type check on expressions ──
            _ => {
                if let Some(ty) = expr.ty
                    && needs_foundation_for_ty(self.codegen.types, ty)
                {
                    self.needs.imports.foundation = true;
                }
            }
        }
        walk_expr(self, expr);
    }
}

fn is_b8_list(types: &radix_types::TypeTable, ty: TypeId) -> bool {
    match types.get(types.peel_access_marker(ty).1) {
        Type::Array(element) => matches!(
            types.get(types.peel_access_marker(*element).1),
            Type::Bits(radix_types::BitsWidth::B8)
        ),
        _ => false,
    }
}

/// Check whether a type requires Foundation import (Data → Foundation).
fn needs_foundation_for_ty(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Primitive(radix_types::Primitive::Bytes | radix_types::Primitive::Instant)
        | Type::SizedInstant(_) => true,
        Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::Queue(inner)
        | Type::BoundedQueue { element: inner, .. }
        | Type::Stack(inner)
        | Type::BoundedStack { element: inner, .. }
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Set(inner) => needs_foundation_for_ty(types, *inner),
        Type::Map(key, value) => {
            needs_foundation_for_ty(types, *key) || needs_foundation_for_ty(types, *value)
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "needs_test.rs"]
mod tests;
