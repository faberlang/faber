//! Result-surface detection for TypeScript helpers.
//!
//! Failable-function closure is computed once by the driver's
//! function-fact analysis and installed via
//! [`TsCodegen::set_failable_facts`]. This module only detects whether
//! emitted code needs the `result.Result` helper for throw/catch surfaces.

use crate::module::TsCodegen;
use crate::types::type_to_ts;
use radix_codegen_shared::runtime_api::REGEX_ERROR;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirItemKind, HirModule,
    HirStatement, HirStatementKind,
};
use radix_types::{Primitive, TypeId};

/// Render the shared TypeScript result surface for a failable body.
pub(crate) fn faber_result_any_type(
    codegen: &TsCodegen<'_>,
    err_ty: Option<TypeId>,
) -> Result<String, CodegenError> {
    codegen.note_result_namespace();
    let err_ty = err_ty
        .or_else(|| codegen.current_err_ty())
        .unwrap_or_else(|| codegen.types.primitive(Primitive::String));
    Ok(format!(
        "result.Result<any, {}>",
        type_to_ts(codegen, err_ty)?
    ))
}

/// Return true when the HIR uses throw/handled surfaces that need helpers.
pub(super) fn contains_result_surface(hir: &HirModule) -> bool {
    let mut visitor = ResultSurfaceVisitor::default();
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            visitor.visit_function(func);
        }
        if let HirItemKind::Struct(strukt) = &item.kind {
            for method in &strukt.methods {
                visitor.visit_function(&method.func);
            }
        }
    }
    if let Some(entry) = &hir.entry {
        visitor.visit_block(entry);
    }
    visitor.found
}

#[derive(Default)]
struct ResultSurfaceVisitor {
    found: bool,
}

impl HirVisitor for ResultSurfaceVisitor {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Throw(_) | HirExpressionKind::Handled { .. } => {
                self.found = true;
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Thrown by a nested failable call inside a protected region; carries the
/// error value to the region boundary, which turns it back into the
/// `{ ok: false, error }` result. Never observable outside the generated
/// function: every region that can throw it catches it.
pub(crate) const UNWRAP_NESTED_CALL: &str = "(<T>(r: result.Result<T, any>): T => { if (!r.ok) { throw { __faberFail: true, error: r.error }; } return r.value; })";

/// The failure member of a `Result`, read through a fresh parameter.
///
/// A `do` body that ends in `panic` never returns: the enclosing IIFE is typed
/// from an always-throwing flow, and TypeScript then cannot see the `!ok` arm
/// through the initializer's narrowed `ok: true` shape (TS2339 on `.error`).
/// Reading the error inside this helper gives the narrowing a clean receiver,
/// so the read is typed by the parameter, not by the poisoned initializer.
/// The success arm is unreachable at every call site (the `!ok` branch).
pub(crate) const RESULT_ERROR_OF: &str = "(<T, E>(r: result.Result<T, E>): E => { if (!r.ok) { return r.error; } throw __faberRaise(\"result error read on the success arm\",70,false); })";

/// Write [`RESULT_ERROR_OF`] applied to `result`.
///
/// The read has to happen on the helper's parameter. A direct `.error` on a
/// `Result` value is `TS2339` when the `!ok` arm is unreachable: TypeScript
/// does not narrow a discriminant there, so the property is missing on the union.
pub(crate) fn write_result_error_of(
    codegen: &TsCodegen<'_>,
    result: &str,
    writer: &mut CodeWriter,
) {
    codegen.note_result_namespace();
    writer.write(RESULT_ERROR_OF);
    writer.write("(");
    writer.write(result);
    writer.write(")");
}

/// The catch clause closing a protected region, up to the rethrow.
const NESTED_FAILURE_CATCH: &str = " catch (__e: any) { if (__e !== null && typeof __e === \"object\" && __e.__faberFail === true) { return { ok: false as const, error: __e.error }; } ";

/// The rejection of a pattern (`↦ regex` throws the runtime package's
/// `RegexError`, RD-1) leaves the region as its failure, carrying the message
/// (`<construct id>: <detail>`). Only that class: any other throw, such as a
/// failed assertion, must stay uncatchable by `cape`.
fn regex_failure_catch(error_class: &str) -> String {
    format!(
        "if (__e instanceof {error_class}) {{ return {{ ok: false as const, error: __e.message }}; }} "
    )
}

#[derive(Default)]
enum ProtectedConversion {
    #[default]
    None,
    Regex,
    Integer,
    Both,
}

impl ProtectedConversion {
    fn include(&mut self, conversion: Self) {
        *self = match (&*self, conversion) {
            (Self::None, conversion) => conversion,
            (Self::Regex, Self::Integer) | (Self::Integer, Self::Regex) | (Self::Both, _) => {
                Self::Both
            }
            (current, _) => match current {
                Self::Regex => Self::Regex,
                Self::Integer => Self::Integer,
                Self::Both => Self::Both,
                Self::None => Self::None,
            },
        };
    }

    const fn has_regex(&self) -> bool {
        matches!(self, Self::Regex | Self::Both)
    }

    const fn has_integer(&self) -> bool {
        matches!(self, Self::Integer | Self::Both)
    }
}

/// Emit `emit` inside a protected region when `body` holds a failable call
/// that the statement plumbing does not unwrap.
///
/// TS failable plumbing is statement-level for the three result positions
/// (a local initialiser, a `redde` value, a block tail): there the `Result`
/// is consumed raw. A failable call anywhere else — a `print`/`§` argument,
/// an operand, an argument of another call, a statement of its own — has no
/// statement to hang an early `return` on, so it unwraps through
/// [`UNWRAP_NESTED_CALL`], which throws; the region's `try`/`catch` returns
/// the failure as the region's own `{ ok: false }`. Evaluation order and
/// conditional positions (`&&`, `?:`) stay exactly the source's.
///
/// A region is a failable function body or a `fac`/`cape` protected block.
///
/// # Errors
///
/// Propagates the error from `emit`.
pub(crate) fn with_unwrap_region(
    codegen: &TsCodegen<'_>,
    body: &HirBlock,
    writer: &mut CodeWriter,
    emit: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if codegen.current_err_ty().is_none() {
        return emit(writer);
    }
    let mut scan = NestedFailableScan {
        codegen,
        found: false,
        conversions: ProtectedConversion::default(),
        region_tail_pending: true,
    };
    scan.visit_block(body);
    let nested_call = scan.found;
    let regex_conversion = scan.conversions.has_regex();
    let conversion_failure = scan.conversions.has_integer();
    if !nested_call && !regex_conversion && !conversion_failure {
        return emit(writer);
    }
    writer.write("{ try ");
    codegen.enter_unwrap_region();
    let result = emit(writer);
    codegen.leave_unwrap_region();
    writer.write(NESTED_FAILURE_CATCH);
    if conversion_failure {
        writer.write("if (__e instanceof Error && (__e as any).__faberConversion === true) { return { ok: false as const, error: __e.message }; } ");
    }
    if regex_conversion {
        match crate::types::runtime_helper(&REGEX_ERROR) {
            Ok(error_class) => writer.write(&regex_failure_catch(&error_class)),
            Err(error) => return result.and(Err(error)),
        }
    }
    writer.write("throw __e; } }");
    result
}

/// Scans a region's block for what it holds, outside nested `fac` bodies and
/// closures (which own their own regions).
struct NestedFailableScan<'a, 'b> {
    codegen: &'a TsCodegen<'b>,
    /// A failable call that is not in a result position.
    found: bool,
    /// The conversion routes owned by the protected region.
    conversions: ProtectedConversion,
    /// The next block visited is the region's own body, whose tail alone is a
    /// result position. A tail of any nested block (an `if` arm, a loop body)
    /// is emitted through the expression or statement path, which unwraps a
    /// failable call through the sentinel.
    region_tail_pending: bool,
}

impl NestedFailableScan<'_, '_> {
    fn is_failable_call(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Call(..) => self.codegen.is_direct_failable_call(expr),
            HirExpressionKind::MethodCall(receiver, method, ..) => {
                self.codegen.is_failable_method_call(receiver, *method)
                    || crate::expr::is_sermo_close_call(self.codegen, expr)
            }
            _ => false,
        }
    }

    /// An unrecovered text-to-integer conversion can fail at runtime. Inside
    /// a failable frame its conversion error is carried through the same
    /// sentinel as a nested failable call, so the enclosing catch must exist.
    fn is_unrecovered_text_to_numerus(&self, expr: &HirExpression) -> bool {
        let source_and_target = match &expr.kind {
            HirExpressionKind::Conversion {
                route: None,
                source,
                target: HirConversionTarget::Type(target),
                recovery: None,
                implicit: None,
                ..
            } => Some((source.as_ref(), *target)),
            HirExpressionKind::ConversionAssign {
                source,
                recovery: None,
                ..
            } => expr.ty.map(|target| (source.as_ref(), target)),
            _ => None,
        };
        let Some((source, target)) = source_and_target else {
            return false;
        };
        let mut source_ty = source.ty.map(|ty| self.codegen.types.get(ty));
        while let Some(radix_types::Type::Ref(_, inner) | radix_types::Type::Alias(_, inner)) =
            source_ty
        {
            source_ty = Some(self.codegen.types.get(*inner));
        }
        let text_source = matches!(
            source_ty,
            Some(radix_types::Type::Primitive(
                Primitive::String | Primitive::Ascii
            ))
        );
        let integer_target = match self.codegen.types.get(target) {
            radix_types::Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned,
            ) => true,
            radix_types::Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
            _ => false,
        };
        text_source && integer_target
    }

    /// An unrecovered conversion into `regex`: it throws when the pattern is
    /// rejected. Its recovery (`⊥`) turns the rejection into a value instead.
    fn is_regex_conversion(&self, expr: &HirExpression) -> bool {
        let is_regex = |ty: radix_types::TypeId| {
            matches!(
                self.codegen.types.get(ty),
                radix_types::Type::Primitive(Primitive::Regex)
            )
        };
        match &expr.kind {
            HirExpressionKind::Conversion {
                target: HirConversionTarget::Type(ty),
                recovery: None,
                ..
            } => is_regex(*ty),
            HirExpressionKind::ConversionAssign { recovery: None, .. } => {
                expr.ty.is_some_and(is_regex)
            }
            _ => false,
        }
    }

    /// An unrecovered authored `↦ d64` from a decimal computation: inside a
    /// region its out-of-range store throws the failure sentinel (D11.7), so
    /// the region must be wrapped for the catch to turn it into the channel.
    /// An implicit store node (`implicit: Some`) traps instead and needs no
    /// region; a `⊥` arm recovers inline.
    fn is_unrecovered_decimal_store(&self, expr: &HirExpression) -> bool {
        let decimal = |ty: radix_types::TypeId| {
            matches!(
                self.codegen.types.get(ty),
                radix_types::Type::SizedNumeric(Primitive::Int, width)
                    if width.is_decimal()
            )
        };
        match &expr.kind {
            HirExpressionKind::Conversion {
                route: None,
                source,
                target: HirConversionTarget::Type(ty),
                recovery: None,
                implicit: None,
                ..
            } => decimal(*ty) && source.ty.is_some_and(decimal),
            HirExpressionKind::ConversionAssign {
                source,
                recovery: None,
                ..
            } => expr.ty.is_some_and(decimal) && source.ty.is_some_and(decimal),
            _ => false,
        }
    }

    /// An unrecovered explicit conversion targeting a ranged float cell: inside a
    /// failable region its range/NaN/parse failure throws the failure sentinel, so
    /// the region must be wrapped for the catch to turn it into the error channel.
    fn is_unrecovered_ranged_float_conversion(&self, expr: &HirExpression) -> bool {
        let target = match &expr.kind {
            HirExpressionKind::Conversion {
                route: None,
                target: HirConversionTarget::Type(ty),
                recovery: None,
                implicit: None,
                ..
            } => Some(*ty),
            HirExpressionKind::ConversionAssign { recovery: None, .. } => expr.ty,
            _ => None,
        };
        target.is_some_and(|ty| self.codegen.types.ranged_float_parts(ty).is_some())
    }

    /// A result position consumes the call's `Result` raw; only the call's
    /// arguments are scanned. Mirrors the emitter's raw-call sites
    /// (`write_failable_local`, `write_return_value`,
    /// `write_failable_return_value`), which are direct path calls.
    fn visit_result_position(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Call(_, _, args, _) = &expr.kind
            && self.codegen.is_direct_failable_call(expr)
        {
            for arg in args {
                self.visit_expr(&arg.expr);
            }
        } else {
            self.visit_expr(expr);
        }
    }
}

impl HirVisitor for NestedFailableScan<'_, '_> {
    fn visit_block(&mut self, block: &HirBlock) {
        let region_body = std::mem::take(&mut self.region_tail_pending);
        for stmt in &block.statements {
            self.visit_stmt(stmt);
        }
        if let Some(expr) = &block.expr {
            if region_body {
                self.visit_result_position(expr);
            } else {
                self.visit_expr(expr);
            }
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    self.visit_result_position(init);
                }
            }
            HirStatementKind::Return(Some(expr)) => self.visit_result_position(expr),
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.is_regex_conversion(expr) {
            self.conversions.include(ProtectedConversion::Regex);
        }
        // A frame read that lands in an integer (`call 'solum:inveni' (args)
        // ↦ int`) is a sermo conversion, not a text-to-integer one: its
        // failure crosses as the region's frame fault, so it takes no
        // `__faberConversion` arm.
        let fallible_integer_conversion = match &expr.kind {
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(target),
                recovery: None,
                implicit: None,
                ..
            } if !crate::expr::is_sermo_expr(source, self.codegen) => {
                let target = crate::expr::normalize_receiver_type(
                    self.codegen.types.get(*target),
                    self.codegen,
                );
                match target {
                    radix_types::Type::Tensor(..) => {
                        crate::expr::is_bytes_carrier_expr(source, self.codegen)
                    }
                    radix_types::Type::Primitive(
                        Primitive::Int | Primitive::Signed | Primitive::Unsigned,
                    ) => true,
                    radix_types::Type::SizedNumeric(Primitive::Int, width) => {
                        width.integer_range().is_some()
                    }
                    _ => false,
                }
            }
            _ => false,
        };
        if fallible_integer_conversion {
            self.found = true;
            self.conversions.include(ProtectedConversion::Integer);
        }
        if self.is_unrecovered_text_to_numerus(expr) {
            self.found = true;
        }
        if self.is_unrecovered_decimal_store(expr) {
            self.found = true;
        }
        if self.is_unrecovered_ranged_float_conversion(expr) {
            self.found = true;
        }
        match &expr.kind {
            // A closure owns its frame: the sentinel never crosses it.
            HirExpressionKind::Closure(..) => {}
            // The protected body is its own region; only the handler runs in
            // this one.
            HirExpressionKind::Handled { catch, .. } => self.visit_cape(catch),
            HirExpressionKind::If {
                cond,
                else_block,
                then_catch: Some(catch),
                ..
            } => {
                self.visit_expr(cond);
                if let Some(else_block) = else_block {
                    self.visit_block(else_block);
                }
                self.visit_cape(catch);
            }
            _ => {
                if self.is_failable_call(expr) {
                    self.found = true;
                }
                walk_expr(self, expr);
            }
        }
    }
}
