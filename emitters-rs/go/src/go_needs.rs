//! Go target emission needs.
//!
//! Collects Go import paths and runtime-helper flags from structured HIR/type
//! facts. No body-text scan for import policy.

use crate::GoCodegen;
use crate::expr::expr_is_string_literal;
use crate::{ImportedConst, ImportedSelectiveBinding, StdioWriteShim};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::runtime_api::go_imports;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirModule,
};
use radix_intrinsics::IntrinsicId;
use radix_lexer::Interner;
use radix_types::{Primitive, Type, TypeId};
use std::collections::BTreeSet;

fn is_float_width(ty: Option<&Type>, width: radix_types::NumericWidth) -> bool {
    matches!(ty, Some(Type::SizedNumeric(Primitive::Float, actual)) if *actual == width)
}

/// Go target emission needs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoNeeds {
    /// Import paths for the Go `import` block.
    imports: BTreeSet<&'static str>,
    /// D2.8: rendered `faberShow<Name>` print helpers for the local genus and
    /// discretio types a display site reaches (empty when none).
    pub show_helpers: String,
    /// Whether the module plans a shared list carrier: the file-local
    /// `faberListRef` fresh-header helper is emitted once, up front.
    pub list_ref_helper: bool,
    /// Whether a target-native value lands in a scalar slot: the file-local
    /// `faberDoor*` reflect helpers are emitted once, up front, with the
    /// `reflect` and `fmt` packages they need.
    pub door_helpers: bool,
    /// Scalar alternate-exit channels use the file-local generic error wrapper.
    pub payload_error_helper: bool,
}

impl GoNeeds {
    /// Imports required by the accumulated HIR and emission facts.
    #[must_use]
    pub fn imports(&self) -> &BTreeSet<&'static str> {
        &self.imports
    }

    /// Record a known Go package requirement at the emission site that owns it.
    pub fn require_import(&mut self, import: &'static str) {
        self.imports.insert(import);
    }

    /// The narrow CLI emitter always renders parser, help, and exit surfaces.
    pub fn record_cli_runtime_imports(&mut self) {
        self.require_import("fmt");
        self.require_import("os");
        self.require_import("strings");
    }
}

/// Collect Go needs from structured HIR, types, and known emit surfaces.
///
/// The fact table and interner are read off the backend's emit context
/// (ARCH-U5 construction contract), not threaded per call.
/// Production must not scan rendered Go for import policy.
#[must_use]
pub fn collect_go_needs<'a>(codegen: &'a GoCodegen<'a>, hir: &HirModule) -> GoNeeds {
    let interner = codegen.interner;
    // Helper demand must come from HIR-visible types, not the whole TypeTable:
    // analysis interns many latent Intervallum/Tuple shapes that never appear in
    // the program. Emitting helpers for those pollutes imports.
    let mut needs = GoNeeds {
        list_ref_helper: codegen.has_shared_lists(),
        ..GoNeeds::default()
    };

    // Adapters stay beside their handlers, including in sibling modules, and
    // report a mistyped opener through `fmt`.
    if crate::frame_shim::serves_routes(codegen, hir) {
        needs.require_import("fmt");
    }

    let def_names = go_def_names(hir, interner);
    let failable_defs = radix_hir::failable::derive_failable_defs(hir, Some(codegen.types));
    let mut function_err_types = FxHashMap::default();
    crate::for_each_hir_function(hir, |def_id, func| {
        if let Some(err_ty) = func.err_ty {
            function_err_types.insert(def_id, err_ty);
        }
    });
    if function_err_types
        .values()
        .any(|ty| crate::types::wraps_error_payload(codegen.types, *ty))
    {
        needs.payload_error_helper = true;
        needs.require_import("fmt");
    }
    let mut walker = GoImportWalker {
        needs: &mut needs,
        codegen,
        def_names: &def_names,
        failable_defs: &failable_defs,
        function_err_types: &function_err_types,
        current_fn: None,
        handled_depth: 0,
        show_seed: FxHashSet::default(),
    };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                if crate::size_binding::needs_repeated_size_check(codegen, func)
                    && crate::types::throw_payload_stringifies(codegen, func.err_ty)
                {
                    walker.needs.require_import("fmt");
                }
                for param in &func.params {
                    walker.record_type_carrier(param.ty);
                }
                if let Some(ret) = func.ret_ty {
                    walker.record_type_carrier(ret);
                }
                if let Some(body) = &func.body {
                    walker.current_fn = Some(item.def_id);
                    walker.visit_block(body);
                }
            }
            HirItemKind::Struct(strukt) => {
                if crate::decl::needs_struct_error_method(codegen, strukt) {
                    walker.needs.require_import("fmt");
                }
                for field in &strukt.fields {
                    walker.record_type_carrier(field.ty);
                }
                for method in &strukt.methods {
                    if crate::size_binding::needs_repeated_size_check(codegen, &method.func)
                        && crate::types::throw_payload_stringifies(codegen, method.func.err_ty)
                    {
                        walker.needs.require_import("fmt");
                    }
                    for param in &method.func.params {
                        walker.record_type_carrier(param.ty);
                    }
                    if let Some(ret) = method.func.ret_ty {
                        walker.record_type_carrier(ret);
                    }
                    if let Some(body) = &method.func.body {
                        walker.current_fn = Some(method.def_id);
                        walker.visit_block(body);
                    }
                }
            }
            HirItemKind::Constant(constant) => {
                if let Some(ty) = constant.ty {
                    walker.record_type_carrier(ty);
                }
                // The declaration emits the initializer, so its imports
                // (`math` for a folded `-0.0`, NaN or infinity) are needed.
                walker.visit_expr(&constant.value);
            }
            HirItemKind::Import(import)
                if !import.selective && codegen.resolve_symbol(import.path) == "norma:json" =>
            {
                walker.needs.require_import("encoding/json");
                walker.needs.require_import("errors");
                walker.needs.require_import("io");
                walker.needs.require_import("strings");
            }
            _ => {}
        }
    }
    walker.current_fn = None;
    if let Some(entry) = &hir.entry {
        walker.visit_block(entry);
        // `main exit <expr>` ends the process through `os.Exit`.
        if radix_codegen_shared::entry_exit::entry_exit_expr(entry, codegen.types).is_some() {
            walker.needs.require_import("os");
        }
    }
    let show_defs = walker.close_show_defs(hir);
    if !show_defs.is_empty()
        && let Ok(helpers) = crate::expr::render_show_helpers(codegen, hir, &show_defs)
    {
        needs.show_helpers = helpers;
        needs.require_import("fmt");
        needs.require_import("strconv");
    }

    // The runtime package is imported from the namespaces the emission spelled
    // a helper from, not from a demand flag: the body is emitted before this
    // pass runs, and the show helpers rendered above record theirs here.
    if let Some(import) = go_imports(&codegen.runtime_refs) {
        needs.require_import(import);
    }

    for shim in codegen.console_writes() {
        needs.require_import(match shim {
            StdioWriteShim::Bytes => "os",
            StdioWriteShim::Line | StdioWriteShim::Partial => "fmt",
        });
    }

    // Selective-import bindings spell declarations the HIR walk cannot see:
    // a folded const initializer prints as a `math` expression when the
    // value is NaN, ±infinity or `-0.0`, and the stdio shims spell `fmt`
    // (line and partial writes) or `os.Stdout` (byte writes) in their
    // bodies. A provider-declared const emits nothing here; the provider's
    // own file carries its declaration and its own needs.
    for binding in codegen.imported_selective_bindings() {
        match binding {
            ImportedSelectiveBinding::Const {
                value: ImportedConst::Float(value),
                ..
            } if crate::expr::literal::go_float_literal_needs_math(*value) => {
                needs.require_import("math");
            }
            ImportedSelectiveBinding::Const { .. }
            | ImportedSelectiveBinding::ProviderConst
            | ImportedSelectiveBinding::TypeMember
            | ImportedSelectiveBinding::Function { .. } => {}
            ImportedSelectiveBinding::StdioWrite(StdioWriteShim::Bytes) => {
                needs.require_import("os");
            }
            ImportedSelectiveBinding::StdioWrite(
                StdioWriteShim::Line | StdioWriteShim::Partial,
            ) => {
                needs.require_import("fmt");
            }
        }
    }

    needs
}

/// Map free-function / method `DefIds` to source names for Go import decisions.
fn go_def_names<'a>(hir: &'a HirModule, interner: &'a Interner) -> FxHashMap<DefId, &'a str> {
    let mut names = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                names.insert(item.def_id, interner.resolve(func.name));
            }
            HirItemKind::Struct(strukt) => {
                names.insert(item.def_id, interner.resolve(strukt.name));
                for method in &strukt.methods {
                    names.insert(method.def_id, interner.resolve(method.func.name));
                }
            }
            HirItemKind::Constant(constant) => {
                names.insert(item.def_id, interner.resolve(constant.name));
            }
            _ => {}
        }
    }
    names
}

struct GoImportWalker<'a> {
    needs: &'a mut GoNeeds,
    codegen: &'a GoCodegen<'a>,
    def_names: &'a FxHashMap<DefId, &'a str>,
    /// `DefId`s of failable functions (drives `errors` vs `fmt` throw imports).
    failable_defs: &'a FxHashSet<DefId>,
    /// Declared `⇥ E` types so typed-variant throws skip the fmt import.
    function_err_types: &'a FxHashMap<DefId, TypeId>,
    /// `DefId` of the function/method body currently being walked.
    current_fn: Option<DefId>,
    /// Non-zero while walking a `fac`/`cape` handled body (emitted with an
    /// error-return ABI even when the enclosing function is not failable).
    handled_depth: usize,
    /// D2.8: genus/discretio definitions a display site reaches directly.
    show_seed: FxHashSet<DefId>,
}

#[allow(clippy::match_same_arms)]
impl HirVisitor for GoImportWalker<'_> {
    fn visit_cape(&mut self, cape: &radix_hir::HirCatch) {
        if cape
            .binding_ty
            .is_some_and(|ty| crate::types::wraps_error_payload(self.codegen.types, ty))
        {
            self.needs.payload_error_helper = true;
            self.needs.require_import("fmt");
        }
        radix_hir::visit::walk_cape(self, cape);
    }

    #[allow(clippy::too_many_lines)]
    fn visit_expr(&mut self, expr: &HirExpression) {
        if crate::expr::reduction::proven_wide_product(expr) {
            self.needs.require_import("math/big");
        }
        if crate::expr::float_remainder_type(self.codegen, expr).is_some()
            || crate::expr::float_lista_remainder_type(self.codegen, expr).is_some()
        {
            self.needs.require_import("math");
        }
        match &expr.kind {
            HirExpressionKind::Binary(HirBinOp::Dot, lhs, rhs) => {
                let tensor_element = |ty: Option<TypeId>| match crate::expr::normalize_receiver_type(
                    self.codegen.types.get(ty?),
                    self.codegen.types,
                ) {
                    Type::Tensor(element, _) => Some(crate::expr::normalize_receiver_type(
                        self.codegen.types.get(*element),
                        self.codegen.types,
                    )),
                    _ => None,
                };
                if is_float_width(tensor_element(expr.ty), radix_types::NumericWidth::F32)
                    && (is_float_width(tensor_element(lhs.ty), radix_types::NumericWidth::BF16)
                        || is_float_width(tensor_element(rhs.ty), radix_types::NumericWidth::BF16))
                {
                    self.needs.require_import("math");
                }
            }
            HirExpressionKind::Binary(HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq, _, _) => {
                self.needs.require_import("math");
            }
            HirExpressionKind::Binary(HirBinOp::Between | HirBinOp::NotBetween, _, rhs)
                if rhs.ty.is_some_and(|ty| {
                    matches!(
                        crate::expr::normalize_receiver_type(
                            self.codegen.types.get(ty),
                            self.codegen.types,
                        ),
                        Type::Primitive(Primitive::String | Primitive::Ascii)
                            | Type::BoundedString { .. }
                            | Type::BoundedAscii { .. }
                    )
                }) =>
            {
                self.needs.require_import("strings");
            }
            HirExpressionKind::Binary(HirBinOp::Contains | HirBinOp::NotContains, lhs, _)
                if lhs.ty.is_some_and(|ty| {
                    matches!(
                        crate::expr::normalize_receiver_type(
                            self.codegen.types.get(ty),
                            self.codegen.types,
                        ),
                        Type::Primitive(Primitive::String | Primitive::Ascii)
                            | Type::BoundedString { .. }
                            | Type::BoundedAscii { .. }
                    )
                }) =>
            {
                self.needs.require_import("strings");
            }
            HirExpressionKind::Format { value, .. } => {
                if value.ty.is_some_and(|ty| {
                    matches!(
                        radix_types::format_spec::format_subject(self.codegen.types, ty),
                        radix_types::format_spec::FormatSubject::Instant
                    )
                }) {
                    self.needs.require_import("time");
                }
            }
            HirExpressionKind::Literal(HirLiteral::Infinity | HirLiteral::NaN) => {
                self.needs.require_import("math");
            }
            HirExpressionKind::Literal(HirLiteral::Float(value)) if !value.is_finite() => {
                self.needs.require_import("math");
            }
            _ if crate::expr::literal::spells_negative_zero(expr) => {
                self.needs.require_import("math");
            }
            HirExpressionKind::Index(object, index)
                if matches!(index.kind, HirExpressionKind::Range { .. })
                    && object.ty.is_some_and(|ty| {
                        matches!(
                            crate::expr::normalize_receiver_type(
                                self.codegen.types.get(ty),
                                self.codegen.types
                            ),
                            Type::Array(_) | Type::BoundedArray { .. }
                        )
                    }) =>
            {
                self.needs.require_import("fmt");
            }
            HirExpressionKind::FormatCall(_, args) => {
                self.needs.require_import("fmt");
                for arg in args {
                    self.record_display_imports(arg);
                }
            }
            HirExpressionKind::Assert(_, Some(message)) => {
                // Literal messages panic directly without fmt.Sprint.
                if !expr_is_string_literal(message) {
                    self.needs.require_import("fmt");
                }
                self.record_display_imports(message);
            }
            HirExpressionKind::Panic(value) => {
                // Literal panic text panics directly; non-literals keep fmt.Sprint.
                if !expr_is_string_literal(value) {
                    self.needs.require_import("fmt");
                }
            }
            HirExpressionKind::Throw(value) => {
                // Literal throws emit panic("lit") / errors.New("lit") without
                // fmt; string-channel throws keep fmt.Errorf; typed enum/struct
                // ⇥ payloads return the variant value and need no extra import.
                if expr_is_string_literal(value) {
                    if self.throw_is_failable_context() {
                        self.needs.require_import("errors");
                    }
                } else if !self.throw_is_failable_context() || self.throw_stringifies() {
                    self.needs.require_import("fmt");
                }
            }
            HirExpressionKind::Closure(_, _, Some(_), body) => {
                // A closure with its own `⇥` channel is emitted with the
                // error-return ABI, so its throws are failable-context throws.
                self.handled_depth += 1;
                self.visit_expr(body);
                self.handled_depth -= 1;
                return;
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch: Some(catch),
                else_block,
            } => {
                // The `cape` on an arm runs that arm as a handled block.
                self.visit_expr(cond);
                self.handled_depth += 1;
                radix_hir::visit::walk_block(self, then_block);
                self.handled_depth -= 1;
                self.visit_block(&catch.body);
                if let Some(block) = else_block {
                    self.visit_block(block);
                }
                return;
            }
            HirExpressionKind::Handled { body, catch } => {
                self.handled_depth += 1;
                radix_hir::visit::walk_block(self, body);
                self.handled_depth -= 1;
                self.visit_block(&catch.body);
                if let Some(ty) = expr.ty {
                    self.record_type_carrier(ty);
                }
                return;
            }
            HirExpressionKind::Ascribe {
                source: _, target, ..
            } => {
                if matches!(
                    self.codegen.types.get(*target),
                    Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
                ) {
                    self.needs.require_import("time");
                }
            }
            HirExpressionKind::Conversion {
                source,
                target,
                params,
                recovery,
                ..
            } => {
                let radix_hir::HirConversionTarget::Type(ty) = target;
                self.record_conversio_imports(source, *ty, params);
                if params.is_empty() && recovery.is_none() {
                    let target_ty = crate::expr::normalize_receiver_type(
                        self.codegen.types.get(*ty),
                        self.codegen.types,
                    );
                    let source_ty = source.ty.map(|ty| {
                        crate::expr::normalize_receiver_type(
                            self.codegen.types.get(ty),
                            self.codegen.types,
                        )
                    });
                    if (is_float_width(source_ty, radix_types::NumericWidth::F32)
                        && is_float_width(Some(target_ty), radix_types::NumericWidth::BF16))
                        || (is_float_width(source_ty, radix_types::NumericWidth::BF16)
                            && is_float_width(Some(target_ty), radix_types::NumericWidth::F32))
                    {
                        self.needs.require_import("math");
                    }
                }
                if self.codegen.types.ranged_float_parts(*ty).is_some() {
                    let wide = self.codegen.types.primitive(Primitive::Float);
                    self.record_conversio_imports(source, wide, params);
                    if recovery.is_none() {
                        self.needs.require_import("strconv");
                    }
                }
                if params.is_empty()
                    && recovery.is_none()
                    && crate::expr::widened_f32_literal(self.codegen, source, *ty)
                        .is_some_and(crate::expr::literal::go_float_literal_needs_math)
                {
                    self.needs.require_import("math");
                }
                // A range-checked `↦` inside a failure frame returns its
                // failure as `errors.New(...)`.
                if self.throw_is_failable_context()
                    && crate::expr::is_range_checked_conversio(self.codegen, expr)
                {
                    self.needs.require_import("errors");
                    if crate::expr::decimal_target_width(self.codegen, *ty).is_some() {
                        self.needs.require_import("fmt");
                    }
                }
                // A bare tensor `↦` that lowers through `write_tensor_strue`
                // or `generate_matrix_conversio_expr` inside a failure frame
                // returns its mismatch as `fmt.Errorf(...)`.
                if self.throw_is_failable_context()
                    && recovery.is_none()
                    && matches!(
                        target,
                        radix_hir::HirConversionTarget::Type(ty)
                            if crate::expr::tensor_conversio_emits_loud_error(
                                self.codegen,
                                source,
                                *ty,
                            )
                    )
                {
                    self.needs.require_import("fmt");
                }
                // A byte-window endian unpack with no `⊥` inside a failure
                // frame returns its width mismatch as `errors.New(...)`.
                if self.throw_is_failable_context()
                    && recovery.is_none()
                    && matches!(
                        target,
                        radix_hir::HirConversionTarget::Type(ty)
                            if self.conversio_is_endian_byte_stream(source, *ty, params)
                    )
                {
                    self.needs.require_import("errors");
                }
            }
            HirExpressionKind::ConversionAssign {
                source, recovery, ..
            } => {
                // `↤` converts through the same `↦` route, so parse-backed
                // sources (text/bytes/instans/value → number, and the
                // `⊥` default IIFE) demand the same strconv/fmt imports. The
                // node's `ty` is the destination type (typecheck records it).
                if let Some(ty) = expr.ty {
                    self.record_conversio_imports(source, ty, &[]);
                    if self.throw_is_failable_context()
                        && recovery.is_none()
                        && crate::expr::decimal_target_width(self.codegen, ty).is_some()
                        && (crate::expr::parse_backed_conversio(source, ty, &[], self.codegen)
                            || crate::expr::is_float_source(source, self.codegen))
                    {
                        self.needs.require_import("fmt");
                    }
                    if self.codegen.types.ranged_float_parts(ty).is_some() {
                        let wide = self.codegen.types.primitive(Primitive::Float);
                        self.record_conversio_imports(source, wide, &[]);
                        if recovery.is_none() {
                            self.needs.require_import("strconv");
                        }
                    }
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
                let name = self.codegen.interner.resolve(*method);
                self.record_method_imports(receiver, name);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.record_call_imports(callee, args);
            }
            HirExpressionKind::TypeCheck {
                ty, expr: operand, ..
            } => {
                self.record_type_check_imports(*ty);
                if matches!(
                    crate::expr::normalize_receiver_type(
                        self.codegen.types.get(*ty),
                        self.codegen.types
                    ),
                    Type::Primitive(Primitive::None)
                ) && crate::expr::nil_test_form(self.codegen, operand)
                    == crate::expr::NilTestForm::BoxedAny
                {
                    self.needs.require_import("reflect");
                }
            }
            HirExpressionKind::SinkInto { sink, .. } => {
                // An imported console sink write lowers to `fmt.Print(..)` or
                // `fmt.Fprint(os.Stderr, ..)`: the receiver's own method call
                // is never spelled, so its imports are not recorded elsewhere.
                if let Some(kind) = self.codegen.console_sink(sink) {
                    self.needs.require_import("fmt");
                    if matches!(kind, crate::ConsoleSink::Err) {
                        self.needs.require_import("os");
                    }
                }
            }
            HirExpressionKind::Sort { .. } => {
                self.needs.require_import("slices");
            }
            HirExpressionKind::Literal(radix_hir::HirLiteral::Regex(_, _)) => {
                // Go lowers regex literals as string carriers; no regexp package.
            }
            _ => {}
        }
        if let Some(ty) = expr.ty {
            self.record_type_carrier(ty);
        }
        walk_expr(self, expr);
    }

    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if let Some(ty) = local.ty {
            self.record_type_carrier(ty);
        }
        if self.codegen.is_entry_args_local(local) {
            self.needs.require_import("os");
        }
        radix_hir::visit::walk_local(self, local);
    }
}

impl GoImportWalker<'_> {
    /// Imports for builtin print/warn calls (`scribe`, `vide`, `nota`, `mone`).
    fn record_call_imports(&mut self, callee: &HirExpression, args: &[radix_hir::HirCallArg]) {
        if let HirExpressionKind::Path(def_id) = &callee.kind
            && let Some(name) = self.def_names.get(def_id).copied()
        {
            match name {
                "scribe" | "nota" => {
                    self.needs.require_import("fmt");
                    for arg in args {
                        self.record_display_imports(&arg.expr);
                    }
                }
                "mone" | "vide" => {
                    self.needs.require_import("fmt");
                    self.needs.require_import("os");
                    for arg in args {
                        self.record_display_imports(&arg.expr);
                    }
                }
                _ => {}
            }
        }
    }

    /// Whether a throw at the current walk position is emitted in a failable
    /// (error-return) context: inside a `fac`/`cape` handled body, or in the
    /// body of a function marked failable by the shared analysis.
    fn throw_is_failable_context(&self) -> bool {
        self.handled_depth > 0
            || self
                .current_fn
                .is_some_and(|def_id| self.failable_defs.contains(&def_id))
    }

    /// Handled IIFEs and undeclared/`text` channels stringify; enum/struct
    /// ⇥ channels emit the variant as the error value.
    fn throw_stringifies(&self) -> bool {
        if self.handled_depth > 0 {
            return true;
        }
        let err_ty = self
            .current_fn
            .and_then(|def_id| self.function_err_types.get(&def_id).copied());
        crate::types::throw_payload_stringifies(self.codegen, err_ty)
    }

    fn record_type_carrier(&mut self, ty: TypeId) {
        match self.codegen.types.get(ty) {
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
                // The decimal carrier lives in `rt`; the body builds an integer
                // operand's carrier with `new(big.Int)`.
                self.needs.require_import("math/big");
            }
            Type::SizedNumeric(Primitive::Int, width)
                if width.is_unbounded() || width.is_wide_int() =>
            {
                // The carrier lives in `rt`; the `*big.Int` type needs `math/big`.
                self.needs.require_import("math/big");
            }
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
                self.needs.require_import("time");
            }
            Type::Option(inner)
            | Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::PromiseFailable(inner, _) => {
                self.record_type_carrier(*inner);
            }
            Type::BoundedQueue { element, .. } | Type::BoundedStack { element, .. } => {
                self.record_type_carrier(*element);
            }
            Type::Tuple(parts) => {
                for part in parts {
                    self.record_type_carrier(*part);
                }
            }
            Type::AsyncCursor(item, alternate) => {
                self.record_type_carrier(*item);
                self.record_type_carrier(*alternate);
            }
            Type::Map(k, v) => {
                self.record_type_carrier(*k);
                self.record_type_carrier(*v);
            }
            _ => {}
        }
    }

    /// Close the display seed over the field types of the reached genus and
    /// discretio definitions, recording the imports and runtime flags their
    /// print helpers use.
    fn close_show_defs(&mut self, hir: &HirModule) -> FxHashSet<DefId> {
        let mut defs = FxHashSet::default();
        let mut queue: Vec<DefId> = self.show_seed.iter().copied().collect();
        while let Some(def) = queue.pop() {
            if !defs.insert(def) {
                continue;
            }
            let Some(item) = hir.items.iter().find(|item| item.def_id == def) else {
                continue;
            };
            let field_types: Vec<(TypeId, bool)> = match &item.kind {
                HirItemKind::Struct(strukt) => strukt
                    .fields
                    .iter()
                    .map(|field| (field.ty, field.sponte))
                    .collect(),
                HirItemKind::Enum(enum_item) => enum_item
                    .commune_fields
                    .iter()
                    .chain(
                        enum_item
                            .variants
                            .iter()
                            .flat_map(|variant| variant.fields.iter()),
                    )
                    .map(|field| (field.ty, false))
                    .collect(),
                _ => continue,
            };
            for (ty, _) in field_types {
                self.show_seed.clear();
                self.record_show_field_type(ty);
                queue.extend(self.show_seed.iter().copied());
            }
        }
        self.show_seed.clear();
        defs
    }

    /// Imports for one member of a composite print: text and chars quote
    /// through `strconv`, everything else follows the ordinary display rules.
    fn record_show_field_type(&mut self, ty: TypeId) {
        match crate::expr::normalize_receiver_type(self.codegen.types.get(ty), self.codegen.types) {
            Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. } => {
                self.needs.require_import("fmt");
                self.needs.require_import("strconv");
            }
            Type::Option(inner) => self.record_show_field_type(*inner),
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. } => {
                self.record_show_field_type(*inner);
            }
            _ => self.record_display_type_imports(ty),
        }
    }

    fn record_display_imports(&mut self, arg: &HirExpression) {
        let Some(ty) = arg.ty else {
            return;
        };
        self.record_display_type_imports(ty);
    }

    fn record_display_type_imports(&mut self, ty: TypeId) {
        match crate::expr::normalize_receiver_type(self.codegen.types.get(ty), self.codegen.types) {
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                self.needs.require_import("strconv");
                self.needs.require_import("strings");
            }
            // D2.8: a `list` shows its elements as composite members.
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. } => {
                self.record_show_field_type(*inner);
            }
            // A tensor and a vector show their elements as composite members;
            // a matrix uses the same element renderer inside its row shell.
            Type::Tensor(inner, _) | Type::Vector(inner, _) | Type::Matrix(inner, _) => {
                self.record_show_field_type(*inner);
            }
            // A `tabula` shows its entries as composite members through
            // `rt.MapDisplay`, a `faber/rt` helper not yet in the canonical
            // table: record the namespace so the file imports the package.
            Type::Map(key, value) => {
                self.codegen
                    .runtime_refs
                    .note(radix_codegen_shared::runtime_api::Namespace::Display);
                self.record_show_field_type(*key);
                self.record_show_field_type(*value);
            }
            // A `copia` shows its elements as list members through
            // `rt.SetDisplay`.
            Type::Set(inner) => {
                self.codegen
                    .runtime_refs
                    .note(radix_codegen_shared::runtime_api::Namespace::Display);
                self.record_show_field_type(*inner);
            }
            Type::Cursor(inner) | Type::Queue(inner) | Type::Stack(inner) => {
                // `rt.DisplayList` owns strings.Join; recurse only for
                // per-element renderer imports.
                self.record_display_type_imports(*inner);
            }
            Type::BoundedQueue { element, .. } | Type::BoundedStack { element, .. } => {
                self.record_display_type_imports(*element);
            }
            Type::Option(inner) => self.record_display_type_imports(*inner),
            Type::Record(fields) => {
                self.needs.require_import("fmt");
                for ty in fields.values() {
                    self.record_show_field_type(*ty);
                }
            }
            // A tuple shows each part as a composite member (E-DEC-GO2b).
            Type::Tuple(parts) => {
                for part in parts {
                    self.record_show_field_type(*part);
                }
            }
            Type::Struct(def) | Type::Enum(def) if self.codegen.show_type_name(*def).is_some() => {
                self.show_seed.insert(*def);
            }
            // An instantiated generic genus reaches its generic helper.
            Type::Applied(base, _) => {
                if let Type::Struct(def) = self.codegen.types.get(*base)
                    && self.codegen.show_type_name(*def).is_some()
                {
                    self.show_seed.insert(*def);
                }
            }
            // Valor/json display goes through `rt.DisplayValor`, which is
            // module-owned: its reflection/format std surface is not demanded
            // in the emitted file.
            _ => {}
        }
    }

    fn conversio_has_endian_hint(&self, params: &[radix_lexer::Symbol]) -> bool {
        params
            .iter()
            .any(|param| matches!(self.codegen.interner.resolve(*param), "be" | "le"))
    }

    /// Whether `source ↦ target via le|be` is the fixed-width byte-window
    /// unpack (a scalar numeric target), whose width mismatch returns through
    /// the failure frame when the conversion has no `⊥`.
    fn conversio_is_endian_byte_stream(
        &self,
        source: &HirExpression,
        target: TypeId,
        params: &[radix_lexer::Symbol],
    ) -> bool {
        if !self.conversio_has_endian_hint(params) {
            return false;
        }
        let types = self.codegen.types;
        let declared = |ty| {
            crate::expr::is_byte_stream_type(
                crate::expr::declared_receiver_type(types.get(ty), types),
                types,
            )
        };
        let source_is_bytes = source.ty.is_some_and(declared)
            || (if let HirExpressionKind::Path(def_id) = source.kind {
                self.codegen.binding_type(def_id).is_some_and(declared)
            } else {
                false
            });
        source_is_bytes
            && matches!(
                crate::expr::normalize_receiver_type(types.get(target), types),
                Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            )
    }

    #[allow(clippy::match_same_arms, clippy::too_many_lines)]
    fn record_conversio_imports(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[radix_lexer::Symbol],
    ) {
        let types = self.codegen.types;
        let target_ty = crate::expr::byte_list_view(types.get(target), types);
        let source_ty = source
            .ty
            .map(|ty| crate::expr::byte_list_view(types.get(ty), types));

        // Target-native door: a member/method chain rooted at a target-native
        // import lands in a scalar slot through the reflect-based `faberDoor*`
        // helpers, emitted once up front with the packages they use.
        if self.codegen.is_target_rooted(source)
            && crate::expr::target_scalar_door(types, target).is_some()
        {
            self.needs.door_helpers = true;
            self.needs.require_import("reflect");
            self.needs.require_import("fmt");
        }
        // Target-native list door: `↦ list<T>` from a target-rooted or
        // `ignotum` source is a reflect walk over the value, each element
        // landing through the matching scalar door inside `faberDoorList`.
        let source_is_ignotum = source.ty.is_some_and(|ty| {
            matches!(
                crate::expr::normalize_receiver_type(types.get(ty), types),
                Type::Primitive(Primitive::Unknown)
            )
        });
        if let Type::Array(element) = crate::expr::normalize_receiver_type(types.get(target), types)
            && (self.codegen.is_target_rooted(source) || source_is_ignotum)
            && crate::expr::target_list_element_door(types, *element).is_some()
        {
            self.needs.door_helpers = true;
            self.needs.require_import("reflect");
            self.needs.require_import("fmt");
        }

        let source_is_text = matches!(
            source_ty,
            Some(Type::Primitive(Primitive::String | Primitive::Ascii))
        );
        let source_is_valor = matches!(source_ty, Some(Type::Primitive(Primitive::Value)));
        let source_is_json_or_ignotum = matches!(
            source_ty,
            Some(Type::Primitive(Primitive::Json | Primitive::Unknown))
        );
        if type_contains_policy_word(types, target)
            && (source_is_valor
                || source_is_json_or_ignotum
                || source.ty.is_some_and(|ty| {
                    type_contains_float(types, ty) || type_contains_dynamic_value(types, ty)
                }))
        {
            // Dynamic policy-word extraction contains float branches even when
            // this particular value happens to hold an integer; statically
            // typed float lanes use the same math-based reduction/clamp path.
            self.needs.require_import("math");
        }
        if matches!(
            crate::expr::normalize_receiver_type(target_ty, types),
            Type::RangedArray { .. }
        ) {
            self.needs.require_import("fmt");
        }
        let source_is_instans = matches!(
            source_ty,
            Some(Type::Primitive(Primitive::Instant) | Type::SizedInstant(_))
        );
        // A conversion source path is retyped to the destination width by
        // analysis (decimal-widths D5); a `Path` source recovers its binding
        // type before the byte-stream test, matching the emitter's route.
        let source_is_octeti = {
            let declared = |ty| {
                crate::expr::is_byte_stream_type(
                    crate::expr::declared_receiver_type(types.get(ty), types),
                    types,
                )
            };
            let mut bytes = source.ty.is_some_and(declared);
            if !bytes
                && let HirExpressionKind::Path(def_id) = source.kind
                && let Some(ty) = self.codegen.binding_type(def_id)
            {
                bytes = declared(ty);
            }
            bytes
        };
        let source_is_regex = matches!(source_ty, Some(Type::Primitive(Primitive::Regex)));
        // A word (`wrapping<W>` / `saturating<W>`) source into a plain numeric
        // target converts through the same display-text parse as any source the
        // emitter does not cast.
        let source_is_word = matches!(
            source_ty,
            Some(Type::ModularWord(_) | Type::SaturatingWord(_))
        );
        // Parse-backed sources (text-like, dynamic, or absent type) route
        // through strconv/fmt IIFEs rather than Go casts.
        let parse_backed_source = || {
            source_is_text
                || source_ty.is_none()
                || source_is_valor
                || source_is_octeti
                || source_is_instans
                || source_is_regex
                || source_is_word
        };

        if self.conversio_has_endian_hint(params)
            && source.ty.is_some_and(|source_ty| {
                radix_codegen_shared::list_width_change(types, source_ty, target).is_some()
            })
        {
            self.needs.require_import("encoding/binary");
            let has_float_element = |mut ty: TypeId| {
                ty = types.peel_access_marker(ty).1;
                loop {
                    match types.get(ty) {
                        Type::Alias(_, inner) => ty = *inner,
                        Type::Array(element) | Type::BoundedArray { element, .. } => {
                            let mut element = types.peel_access_marker(*element).1;
                            loop {
                                match types.get(element) {
                                    Type::Alias(_, inner) => element = *inner,
                                    Type::SizedNumeric(
                                        Primitive::Float,
                                        radix_types::NumericWidth::F32
                                        | radix_types::NumericWidth::F64,
                                    ) => return true,
                                    _ => return false,
                                }
                            }
                        }
                        _ => return false,
                    }
                }
            };
            if source.ty.is_some_and(has_float_element) || has_float_element(target) {
                self.needs.require_import("math");
            }
            return;
        }

        if let Some(Type::Tensor(element, _)) =
            source_ty.map(|ty| crate::expr::normalize_receiver_type(ty, types))
            && crate::expr::is_byte_stream_type(
                crate::expr::normalize_receiver_type(target_ty, types),
                types,
            )
            && let Some((width, _, float)) = crate::expr::go_bits_layout(self.codegen, *element)
        {
            if width > 1 {
                self.needs.require_import("encoding/binary");
            }
            if float.is_some() {
                self.needs.require_import("math");
            }
            return;
        }
        if let Some((width, decode)) =
            source_ty.and_then(|ty| crate::expr::go_wide_text_pair(ty, target_ty, types))
        {
            self.needs
                .require_import(if width == radix_types::BitsWidth::B16 {
                    "unicode/utf16"
                } else {
                    "unicode/utf8"
                });
            if decode {
                self.needs.require_import("fmt");
            }
            return;
        }

        // `bytes|list<b8> ↦ tensor<E, [shape]> via le|be` decodes each
        // element through `encoding/binary` (and `math` for a float bit
        // pattern); an 8-bit element is a byte-for-byte copy and needs neither.
        if source_is_octeti
            && let Type::Tensor(element, _) = crate::expr::normalize_receiver_type(target_ty, types)
            && let Some(layout) = crate::expr::tensor_element_layout(self.codegen, *element)
        {
            if layout.width > 1 {
                self.needs.require_import("encoding/binary");
            }
            if layout.float_from_bits.is_some() {
                self.needs.require_import("math");
            }
            return;
        }

        // List element bit reinterpretation uses math.Float{32,64}{bits,frombits}.
        let list_element = |ty: &Type| match ty {
            Type::Array(elem) | Type::BoundedArray { element: elem, .. } => Some(*elem),
            _ => None,
        };
        let normalized_target = crate::expr::normalize_receiver_type(target_ty, types);
        let normalized_source = source_ty.map(|ty| crate::expr::normalize_receiver_type(ty, types));
        if let Type::BoundedArray { element: to, .. } = normalized_target
            && let Some(from) = normalized_source.and_then(list_element)
            && crate::expr::bits_float_reinterpret(types, from, *to).is_some()
        {
            self.needs.require_import("math");
        }

        if source
            .ty
            .and_then(|ty| crate::expr::bits_float_reinterpret(self.codegen.types, ty, target))
            .is_some()
        {
            // `b32 ↦ f32` / `f64 ↦ b64` is math.Float{32,64}{frombits,bits}.
            self.needs.require_import("math");
            return;
        }

        if source
            .ty
            .and_then(|ty| crate::expr::float_integer_conversio(self.codegen.types, ty, target))
            .is_some()
        {
            // `float ↦ int<W>` is a math.Trunc/IsNaN/IsInf range check.
            self.needs.require_import("math");
            return;
        }

        // Register-vector lanes are materialized through AdLista and packed
        // with the requested byte order, so the emitted loop needs binary.
        if matches!(target_ty, Type::BoundedBytes { .. })
            && matches!(source_ty, Some(Type::Vector(_, _)))
            && self.conversio_has_endian_hint(params)
        {
            self.needs.require_import("encoding/binary");
            return;
        }

        // `W ↦ bytes<N> via be|le` writes through `encoding/binary` (and
        // `math` for a float's bit pattern).
        if matches!(target_ty, Type::BoundedBytes { .. })
            && self.conversio_has_endian_hint(params)
            && let Some(Type::SizedNumeric(kind, _)) = source_ty
        {
            self.needs.require_import("encoding/binary");
            if matches!(kind, Primitive::Float) {
                self.needs.require_import("math");
            }
            return;
        }

        match target_ty {
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
                self.needs.require_import("time");
                self.needs.require_import("fmt");
            }
            Type::Primitive(Primitive::String) => {
                if source_is_instans {
                    self.needs.require_import("time");
                } else if source_is_octeti {
                    self.needs.require_import("unicode/utf8");
                } else {
                    self.needs.require_import("fmt");
                }
            }
            Type::SizedNumeric(Primitive::Int, width)
                if source_is_octeti && self.conversio_has_endian_hint(params) =>
            {
                // WHY: be/le unpack uses encoding/binary, never strconv
                // text-parse. Unsupported widths fail closed at emit and
                // need no import.
                if matches!(
                    width,
                    radix_types::NumericWidth::I16
                        | radix_types::NumericWidth::I32
                        | radix_types::NumericWidth::I64
                        | radix_types::NumericWidth::U16
                        | radix_types::NumericWidth::U32
                        | radix_types::NumericWidth::U64
                ) {
                    self.needs.require_import("encoding/binary");
                }
            }
            Type::SizedNumeric(Primitive::Float, width)
                if source_is_octeti && self.conversio_has_endian_hint(params) =>
            {
                // Float be/le unpack uses encoding/binary for the bits and
                // math.Float{32,64}frombits for the typed result.
                if matches!(
                    width,
                    radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                ) {
                    self.needs.require_import("encoding/binary");
                    self.needs.require_import("math");
                }
            }
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
            )
            | Type::SizedNumeric(_, _) => {
                // Parse-backed sources route through strconv IIFEs
                // (bytes/regex/instans/value/display-form); numeric→numeric is
                // a Go cast (no import) and bivalens→numeric is an inline
                // truthiness cast. Octeti+be/le on an unsupported target
                // fail-closes at emit — do not record the historical parse
                // imports. The numeric routers' fall-through is the parse
                // IIFE, so any source outside the cast/bool families (an
                // optional read, a struct, a collection) parses its display
                // form and needs the same pair; unused records are trimmed.
                if source_is_octeti && self.conversio_has_endian_hint(params) {
                    return;
                }
                let source_casts_or_decodes = matches!(
                    source_ty,
                    Some(
                        Type::Primitive(
                            Primitive::Int
                                | Primitive::Signed
                                | Primitive::Unsigned
                                | Primitive::Float
                                | Primitive::Bool
                        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                    )
                );
                if parse_backed_source() || !source_casts_or_decodes {
                    self.needs.require_import("strconv");
                    self.needs.require_import("fmt");
                    // Dynamic floats may carry a JSON decoder's numeric value.
                    if matches!(normalized_target, Type::Primitive(Primitive::Float))
                        && matches!(
                            normalized_source,
                            Some(Type::Primitive(Primitive::Value | Primitive::Unknown))
                        )
                    {
                        self.needs.require_import("encoding/json");
                    }
                    // An unsigned integer parse binds its display text once to
                    // probe a negative sign (the runner's out-of-range
                    // wording); an unused record is trimmed.
                    if matches!(
                        target_ty,
                        Type::Primitive(Primitive::Unsigned)
                            | Type::SizedNumeric(
                                Primitive::Int,
                                radix_types::NumericWidth::U8
                                    | radix_types::NumericWidth::U16
                                    | radix_types::NumericWidth::U32
                                    | radix_types::NumericWidth::U64
                            )
                    ) {
                        self.needs.require_import("strings");
                    }
                }
            }
            Type::Primitive(Primitive::Bool) => {
                if source_is_text {
                    self.needs.require_import("fmt");
                } else if parse_backed_source() {
                    self.needs.require_import("strconv");
                    self.needs.require_import("fmt");
                }
            }
            Type::Primitive(Primitive::Ascii) => {
                // Text and byte sources take the ASCII range-check row (no
                // std import); an integer source is the display form
                // (`fmt.Sprint`, D10.6), and other parse-backed shapes ride
                // the strconv IIFE.
                if !source_is_text && !source_is_octeti {
                    self.needs.require_import("fmt");
                    self.needs.require_import("strconv");
                } else if source_is_text {
                    self.needs.require_import("fmt");
                }
            }
            Type::Primitive(Primitive::Bytes) => {
                if source_is_text {
                    self.needs.require_import("fmt");
                }
            }
            Type::Primitive(Primitive::Regex) => {
                // Pattern carriers are string literals in Go; no regexp package yet.
            }
            Type::Primitive(Primitive::Value) => {
                // `↦ value` is a Go `any(...)` cast — no std parse package.
            }
            // Collection-target conversion extracts element-wise when the source
            // is a dynamic value/json carrier (parse/display backed). Typed
            // collection→collection bridges are identity on the Go
            // representation and need no std imports.
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::BoundedQueue { .. }
            | Type::BoundedStack { .. }
            | Type::Set(_)
            | Type::Map(_, _)
            | Type::Cursor(_) => {
                if matches!(
                    source_ty,
                    Some(Type::Primitive(
                        Primitive::Value | Primitive::Json | Primitive::Unknown
                    ))
                ) || source_ty
                    .is_some_and(|ty| crate::expr::go_dynamic_collection_members(ty, types))
                {
                    self.needs.require_import("fmt");
                    self.needs.require_import("strconv");
                    // A boxed typed slice reaches `value ↦ list<T>` through
                    // `reflect`; the import is trimmed when unreferenced.
                    self.needs.require_import("reflect");
                    // Dynamic numeric elements may be json.Number from the
                    // decoder's UseNumber option; unused imports are trimmed
                    // after emission for nonnumeric collection targets.
                    self.needs.require_import("encoding/json");
                } else if list_conversio_needs_parse_imports(self.codegen, source_ty, target_ty) {
                    self.needs.require_import("fmt");
                    self.needs.require_import("strconv");
                    // The element conversion type-switch also names
                    // json.Number for dynamic numeric list cells.
                    self.needs.require_import("encoding/json");
                }
            }
            _ => {
                // Struct/map extraction uses fmt error paths and strconv for
                // numeric field carriers (value/text/json → genus); JSON kind
                // checks name json.Number. Unused imports are trimmed.
                self.needs.require_import("fmt");
                self.needs.require_import("encoding/json");
                if source_is_text || source_is_valor || source_is_json_or_ignotum {
                    self.needs.require_import("strconv");
                }
            }
        }
    }

    #[allow(clippy::match_same_arms)]
    fn record_method_imports(&mut self, receiver: &HirExpression, method: &str) {
        let recv_ty = receiver.ty.map(|ty| {
            crate::expr::normalize_receiver_type(self.codegen.types.get(ty), self.codegen.types)
        });
        let is_textus = matches!(
            recv_ty,
            Some(
                Type::Primitive(Primitive::String | Primitive::Ascii)
                    | Type::BoundedString { .. }
                    | Type::BoundedAscii { .. }
            )
        );
        let is_fractus = matches!(
            recv_ty,
            Some(
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
            )
        );
        let is_bounded_queue_stack = matches!(
            recv_ty,
            Some(Type::BoundedQueue { .. } | Type::BoundedStack { .. })
        );
        if is_bounded_queue_stack
            && crate::expr::method_intrinsic(method) == Some(IntrinsicId::Append)
        {
            // The statement emitter returns errors.New(...) on overflow.
            self.needs.require_import("errors");
        }
        if crate::expr::method_intrinsic(method) == Some(IntrinsicId::At)
            && crate::stmt::is_at_read_method(self.codegen, receiver)
        {
            // The `at` read's carrier reports through `errors.New`.
            self.needs.require_import("errors");
        }
        if matches!(recv_ty, Some(Type::Matrix(..)))
            && crate::expr::method_intrinsic(method) == Some(IntrinsicId::Set)
        {
            self.needs.require_import("errors");
        }
        if crate::stmt::is_failable_float_round_call(self.codegen, receiver, method) {
            self.needs.require_import("errors");
            self.needs.require_import("math");
        }
        if crate::stmt::is_failable_list_window_call(self.codegen, receiver, method) {
            // Checked list windows emit `fmt.Errorf` with the bounds and
            // receiver length as data.
            self.needs.require_import("fmt");
        }
        if (matches!(
            crate::expr::method_intrinsic(method),
            Some(IntrinsicId::Sigmoid | IntrinsicId::Ldexp | IntrinsicId::Fma)
        ) && is_fractus)
            || radix_codegen_shared::unsupported::scalar_math(
                self.codegen.types,
                receiver.ty,
                method,
            )
            .is_some()
            || radix_codegen_shared::unsupported::scalar_atan2(
                self.codegen.types,
                receiver.ty,
                method,
            )
            || radix_codegen_shared::unsupported::scalar_hypot(
                self.codegen.types,
                receiver.ty,
                method,
            )
        {
            self.needs.require_import("math");
        }
        if let Some(Type::Tensor(element, _)) = recv_ty
            && radix_codegen_shared::unsupported::lifted_tensor_math(
                self.codegen.types,
                receiver.ty,
                method,
            )
            .is_some()
        {
            // A lifted tensor math function spells the scalar `math.*` call per
            // element; integer `absolutum` needs no import.
            let element = crate::expr::normalize_receiver_type(
                self.codegen.types.get(*element),
                self.codegen.types,
            );
            if matches!(
                element,
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(
                        Primitive::Float,
                        radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                    )
            ) {
                self.needs.require_import("math");
            }
        }
        let method = if method == "__faber_glyph_power:direct" {
            "power"
        } else {
            method
                .strip_prefix("__faber_glyph_round:")
                .unwrap_or(method)
        };
        match crate::expr::method_intrinsic(method) {
            Some(
                IntrinsicId::Contains
                | IntrinsicId::StartsWith
                | IntrinsicId::EndsWith
                | IntrinsicId::Trim
                | IntrinsicId::Replace,
            ) if is_textus => {
                self.needs.require_import("strings");
            }
            Some(
                IntrinsicId::Abs
                | IntrinsicId::Minimum
                | IntrinsicId::Maximum
                | IntrinsicId::Approx
                | IntrinsicId::Round
                | IntrinsicId::Floor
                | IntrinsicId::Ceiling
                | IntrinsicId::Truncate
                | IntrinsicId::Finite
                | IntrinsicId::Infinite
                | IntrinsicId::Nan,
            ) if is_fractus => {
                self.needs.require_import("math");
            }
            // WHY: the Go emitter lowers `x.power(y)` to `math.Pow`
            // (expr/call.rs `generate_numeric_operator_method`); the import
            // identity must match the method identity.
            Some(IntrinsicId::Power) => {
                self.needs.require_import("math");
            }
            Some(IntrinsicId::Sort | IntrinsicId::Sorted) => {
                self.needs.require_import("sort");
            }
            // `list<string>.join` lowers to `strings.Join(...)`; the
            // receiver is a list, not text, so the text arm above misses it.
            Some(IntrinsicId::Join) => {
                self.needs.require_import("strings");
            }
            _ => {}
        }
    }

    fn record_type_check_imports(&mut self, ty: TypeId) {
        self.record_type_check_imports_inner(ty, false, 0);
    }

    fn record_type_check_imports_inner(&mut self, ty: TypeId, inside_composite: bool, depth: u8) {
        if depth >= 16 {
            return;
        }
        match crate::expr::normalize_receiver_type(self.codegen.types.get(ty), self.codegen.types) {
            Type::Union(members) => {
                for member in members {
                    self.record_type_check_imports_inner(*member, true, depth + 1);
                }
            }
            Type::Option(inner) => {
                self.record_type_check_imports_inner(*inner, true, depth + 1);
            }
            Type::Primitive(Primitive::None) if inside_composite => {
                // Composite predicates check `none` members via `reflect.ValueOf`.
                self.needs.require_import("reflect");
            }
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::BoundedQueue { .. }
            | Type::BoundedStack { .. }
            | Type::Map(_, _) => {
                self.needs.require_import("reflect");
            }
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
                self.needs.require_import("time");
            }
            // The integer tag test probes a `*big.Int` payload (`inf` carrier).
            Type::Primitive(Primitive::Int) => {
                self.needs.require_import("math/big");
            }
            Type::SizedNumeric(Primitive::Int, width)
                if width.is_unbounded() || width.integer_range().is_some() =>
            {
                self.needs.require_import("math/big");
            }
            _ => {}
        }
    }
}

fn type_contains_policy_word(types: &radix_types::TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::ModularWord(_) | Type::SaturatingWord(_) => return true,
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::Vector(element, _)
            | Type::Tensor(element, _)
            | Type::Matrix(element, _)
            | Type::Sparse(element, _)
            | Type::Option(element) => {
                if type_contains_policy_word(types, *element) {
                    return true;
                }
                return false;
            }
            Type::Map(_, value) => return type_contains_policy_word(types, *value),
            Type::Tuple(parts) => {
                return parts
                    .iter()
                    .any(|part| type_contains_policy_word(types, *part));
            }
            _ => return false,
        }
    }
}

fn type_contains_dynamic_value(types: &radix_types::TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Value | Primitive::Unknown | Primitive::Json) => {
                return true;
            }
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::Vector(element, _)
            | Type::Tensor(element, _)
            | Type::Matrix(element, _)
            | Type::Sparse(element, _)
            | Type::Option(element) => return type_contains_dynamic_value(types, *element),
            Type::Map(key, value) => {
                return type_contains_dynamic_value(types, *key)
                    || type_contains_dynamic_value(types, *value);
            }
            Type::Tuple(parts) => {
                return parts
                    .iter()
                    .any(|part| type_contains_dynamic_value(types, *part));
            }
            _ => return false,
        }
    }
}

fn type_contains_float(types: &radix_types::TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _) => return true,
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::Vector(element, _)
            | Type::Tensor(element, _)
            | Type::Matrix(element, _)
            | Type::Sparse(element, _)
            | Type::Option(element) => return type_contains_float(types, *element),
            Type::Map(_, value) => return type_contains_float(types, *value),
            Type::Tuple(parts) => {
                return parts.iter().any(|part| type_contains_float(types, *part));
            }
            _ => return false,
        }
    }
}

/// Whether a list→list conversion parses its elements: the source element is a
/// dynamic carrier (`value`/`ignotum`) and the target element is a
/// parse-backed numeric (`number`, a sized integer, or `float`). The
/// emitter funnels each element through
/// `strconv.Atoi/ParseFloat(fmt.Sprint(value))` in that shape; same-shape
/// list copies stay identity and need no parse imports.
fn list_conversio_needs_parse_imports(
    codegen: &GoCodegen<'_>,
    source_ty: Option<&Type>,
    target_ty: &Type,
) -> bool {
    let (Some(source_elem), Some(target_elem)) = (
        source_ty.and_then(list_element_ty),
        list_element_ty(target_ty),
    ) else {
        return false;
    };
    let types = codegen.types;
    let source_elem_is_dynamic = matches!(
        crate::expr::normalize_receiver_type(types.get(source_elem), types),
        Type::Primitive(Primitive::Value | Primitive::Unknown)
    );
    let target_elem_is_parse_numeric = matches!(
        crate::expr::normalize_receiver_type(types.get(target_elem), types),
        Type::Primitive(Primitive::Int | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    );
    source_elem_is_dynamic && target_elem_is_parse_numeric
}

/// The element type of a list-shaped type (`list<T>` / bounded form).
fn list_element_ty(ty: &Type) -> Option<TypeId> {
    match ty {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => Some(*elem),
        _ => None,
    }
}

#[cfg(test)]
#[path = "go_needs_test.rs"]
mod tests;
