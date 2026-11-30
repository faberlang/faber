//! Target admission for shaped elementwise HIR operations before source emission.
//!
//! Reads analyzed HIR with its matching type arena and interner, classifies tensor/vector/matrix
//! forms, and returns the first unsupported operation as `CodegenError`. Types and symbols must
//! belong to these companion arenas, aliases must be acyclic, and operand typing must already
//! be valid. Missing expression types are not repaired or rejected as missing facts here.
//!
//! Scalar operator syntax on a shaped carrier can otherwise silently emit the wrong computation.
//! Same-element tensor `+ -` and Hadamard products are retained; other tensor lifts and register
//! forms follow the classifiers below. Rust, Python, TypeScript and Go are emitter-owned for local
//! shaped and register admission; Rust also owns list-lift emission. Faber re-emission bypasses
//! all checks.
//!
//! List-lift admission (except on Rust) and then list-window admission run before this module's
//! shaped-expression walk, so their errors take precedence. Success is not full target validation
//! or proof of a MIR execution route. No HIR or side tables are changed; diagnostics are returned,
//! and there is no I/O. `lista_lift_gate` and `list_window_gate` own the delegated checks; selected
//! leaf emitters or HIR-to-MIR lowering own the actual operations.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirModule, HirUnOp};
use radix_lexer::Interner;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Diagnostic identity for unsupported tensor elementwise lifts.
/// Emitters that own this policy must refuse under this exact string.
pub const ISSUE: &str = "tensor_lift_unsupported_on_target";
/// Diagnostic identity for unsupported vector register lifts.
/// Emitters that own this policy must refuse under this exact string.
pub const VECTOR_ISSUE: &str = "vector_lift_unsupported_on_target";
/// Diagnostic identity for unsupported matrix register lifts.
/// Emitters that own this policy must refuse under this exact string.
pub const MATRIX_ISSUE: &str = "matrix_lift_unsupported_on_target";
/// Diagnostic identity for unsupported whole-tensor equality.
/// Emitters that own this policy must refuse under this exact string.
pub const EQUALITY_ISSUE: &str = "tensor_equality_unsupported_on_target";

/// The Rust emitter, named once and shared by every Rust-specific admission
/// row in this module.
const RUST_TARGETS: &[Target] = &[Target::HirRust];

/// Whether `target` is the Rust emitter.
fn is_rust_target(target: Target) -> bool {
    RUST_TARGETS.contains(&target)
}

/// Whether the target emitter owns local shaped-lift and register admission.
fn emitter_owns_shaped_lift_policy(target: Target) -> bool {
    is_rust_target(target)
        || matches!(
            target,
            Target::HirPython | Target::HirTypeScript | Target::HirGo
        )
}

/// How the operands of a gated register form are written.
#[derive(Clone, Copy)]
enum Operands {
    /// A register against a scalar.
    Scalar,
    /// Two registers of one kind.
    Pair,
    /// One register (`-v`, `non m`, the mask of `✓ ✗`).
    Single,
}

/// Which container a lifted form operates on.
#[derive(Clone, Copy)]
enum Family {
    /// Elementwise tensor form, distinct from a whole-value equality result.
    Tensor,
    /// `≡ ≢` between two tensors: one whole-value verdict.
    TensorEquality,
    /// Fixed-width vector register form.
    Vector,
    /// Fixed-shape matrix register form.
    Matrix,
}

/// Reject shaped operations outside this gate's target-specific source-emission subset.
///
/// Supply analyzed HIR and the same run's `types` and `interner`; this is not a typechecker.
/// The first local match is in HIR visitor order, not source-span order. `Ok(())` means the
/// delegated checks and the local scan accepted, or Faber re-emission bypassed them entirely.
///
/// # Errors
///
/// Propagates list-lift or list-window errors before scanning shaped operations. Local errors
/// carry `issue`, `op` and the debug-form target name. Issues distinguish tensor lifts,
/// whole-tensor equality, vector lifts and matrix lifts; only the first witness is retained.
///
/// # Panics
///
/// Panics if a consulted type ID or symbol is not in its supplied arena.
pub fn reject_tensor_lift(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    target: Target,
) -> Result<(), CodegenError> {
    if reject_tensor_lift_list_gates(hir, types, target)? {
        return Ok(());
    }
    reject_emitter_owned_tensor_lift_forms(hir, types, interner, target, |_| false, true)
}

/// Apply a source emitter's local admission subset to the shared shaped-form
/// classifiers. Emitters use this when they own the local shaped-form policy.
/// Shared list checks still run first, with Rust retaining its list-lift exception.
///
/// `supports` is consulted only for classified shaped operations. A supported
/// parent does not hide an unsupported shaped child; traversal continues until
/// the first refusal in HIR visitor order.
///
/// # Errors
/// Propagates list-lift or list-window errors before returning the shared tensor,
/// tensor-equality, vector or matrix lift rejection for the first classified
/// form that `supports` declines.
///
/// # Panics
/// Panics if a consulted type ID or symbol is outside its matching arena.
pub fn reject_tensor_lift_with_emitter_policy(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    target: Target,
    mut supports: impl FnMut(&HirExpression) -> bool,
) -> Result<(), CodegenError> {
    if reject_tensor_lift_list_gates(hir, types, target)? {
        return Ok(());
    }
    reject_emitter_owned_tensor_lift_forms(
        hir,
        types,
        interner,
        target,
        |expr| supports(expr),
        false,
    )
}

fn reject_tensor_lift_list_gates(
    hir: &HirModule,
    types: &TypeTable,
    target: Target,
) -> Result<bool, CodegenError> {
    if matches!(target, Target::HirFaber) {
        return Ok(true);
    }
    // Delegation order is observable: a list rejection wins over a later shaped witness.
    // Rust has its own list lift emission, but still needs the separate window policy.
    if !is_rust_target(target) {
        crate::lista_lift_gate::reject_lista_lift(hir, types, target)?;
    }
    crate::list_window_gate::reject_list_window(hir, types, target)?;
    Ok(false)
}

fn reject_emitter_owned_tensor_lift_forms(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    target: Target,
    mut supports: impl FnMut(&HirExpression) -> bool,
    defer_owned: bool,
) -> Result<(), CodegenError> {
    struct Gate<'a, F> {
        types: &'a TypeTable,
        interner: &'a Interner,
        target: Target,
        supports: F,
        defer_owned: bool,
        found: Option<(Family, String, Operands)>,
    }
    impl<F: FnMut(&HirExpression) -> bool> HirVisitor for Gate<'_, F> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found.is_some() {
                return;
            }
            let register = register_form(self.types, self.interner, expr);
            let form = if self.defer_owned && emitter_owns_shaped_lift_policy(self.target) {
                None
            } else {
                lifted_form(self.types, self.interner, self.target, expr)
                    .map(|(family, label)| (family, label, Operands::Scalar))
                    .or(register)
            };
            if let Some((family, label, operands)) = form
                && !(self.supports)(expr)
            {
                self.found = Some((family, label, operands));
            }
            if self.found.is_none() {
                walk_expr(self, expr);
            }
        }
    }
    let mut gate = Gate {
        types,
        interner,
        target,
        supports: &mut supports,
        defer_owned,
        found: None,
    };
    walk_program(&mut gate, hir);
    match gate.found {
        None => Ok(()),
        Some((family, label, operands)) => Err(lift_error(family, label, operands, target)),
    }
}

/// Apply a leaf emitter's shaped-form subset without running list gates. Use this only when the
/// containing compilation route already applies the shared list checks or the leaf deliberately
/// preserves its standalone behavior outside that route.
///
/// `supports` is consulted only for classified shaped operations. A supported parent does not hide
/// an unsupported shaped child; traversal continues until the first refusal in HIR visitor order.
///
/// # Errors
/// Returns the shared tensor, tensor-equality, vector or matrix lift rejection for the first
/// classified form that `supports` declines.
///
/// # Panics
/// Panics if a consulted type ID or symbol is outside its matching arena.
pub fn reject_emitter_owned_tensor_lift(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    target: Target,
    mut supports: impl FnMut(&HirExpression) -> bool,
) -> Result<(), CodegenError> {
    reject_emitter_owned_tensor_lift_forms(
        hir,
        types,
        interner,
        target,
        |expr| supports(expr),
        false,
    )
}

fn lift_error(family: Family, label: String, operands: Operands, target: Target) -> CodegenError {
    match family {
        Family::TensorEquality => CodegenError::not_yet(
            format!(
                "tensor {label} is not supported on the {target:?} target: \
                 whole-tensor equality has only the MIR runner as its executor"
            ),
            vec![
                DiagnosticArg::new("issue", EQUALITY_ISSUE),
                DiagnosticArg::new("op", label),
                DiagnosticArg::new("target", format!("{target:?}")),
            ],
        ),
        Family::Tensor => CodegenError::not_yet(
            format!(
                "tensor elementwise {label} is not supported on the {target:?} target: \
                 the lifted operator has only the MIR runner as its executor"
            ),
            vec![
                DiagnosticArg::new("issue", ISSUE),
                DiagnosticArg::new("op", label),
                DiagnosticArg::new("target", format!("{target:?}")),
            ],
        ),
        family @ (Family::Vector | Family::Matrix) => {
            let (name, plural, issue) = if matches!(family, Family::Vector) {
                ("vector", "vectors", VECTOR_ISSUE)
            } else {
                ("matrix", "matrices", MATRIX_ISSUE)
            };
            let operands = match operands {
                Operands::Pair => format!(" between two {plural}"),
                Operands::Scalar => " against a scalar".to_owned(),
                Operands::Single => String::new(),
            };
            CodegenError::not_yet(
                format!(
                    "{name} {label}{operands} is not supported on the {target:?} target: \
                     the lanes are unrolled only on MIR-backed targets"
                ),
                vec![
                    DiagnosticArg::new("issue", issue),
                    DiagnosticArg::new("op", label),
                    DiagnosticArg::new("target", format!("{target:?}")),
                ],
            )
        }
    }
}

/// Follow aliases only; valid IDs and an acyclic alias chain are required.
fn peel_aliases(types: &TypeTable, mut ty: TypeId) -> TypeId {
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = *inner;
    }
    ty
}

#[cfg(test)]
#[path = "tensor_lift_gate_test.rs"]
mod tests;

/// Follow aliases and at most one access-marker reference through `TypeTable`'s shared rule.
fn peeled(types: &TypeTable, ty: TypeId) -> TypeId {
    // The outer alias pass is defensive: `peel_access_marker` follows aliases
    // on both sides of the marker and never returns an `Alias` payload today,
    // and the extra pass pins that property instead of assuming it.
    peel_aliases(types, types.peel_access_marker(ty).1)
}

/// Return a tensor's element ID after peeling; `None` means missing type or another carrier.
fn tensor_element(types: &TypeTable, ty: Option<TypeId>) -> Option<TypeId> {
    match types.get(peeled(types, ty?)) {
        Type::Tensor(element, _) => Some(*element),
        _ => None,
    }
}

/// Classify a peeled vector or matrix; `None` includes both absent and non-register types.
fn register_family(types: &TypeTable, ty: Option<TypeId>) -> Option<Family> {
    match types.get(peeled(types, ty?)) {
        Type::Vector(..) => Some(Family::Vector),
        Type::Matrix(..) => Some(Family::Matrix),
        _ => None,
    }
}

/// Classify register forms without consulting target policy; `None` leaves the form ungated.
///
/// "Scalar" here means neither a recognized tensor nor register, relying on upstream typing to
/// exclude invalid operands. Pair classification checks carrier family, not lane count or type.
fn register_form(
    types: &TypeTable,
    interner: &Interner,
    expr: &HirExpression,
) -> Option<(Family, String, Operands)> {
    let same_family = |lhs: Option<Family>, rhs: Option<Family>| {
        matches!(
            (lhs, rhs),
            (Some(Family::Vector), Some(Family::Vector))
                | (Some(Family::Matrix), Some(Family::Matrix))
        )
    };
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let spelling = match op {
                HirBinOp::Add => "+",
                HirBinOp::Sub => "-",
                HirBinOp::Mul => "*",
                HirBinOp::Div => "/",
                HirBinOp::Mod => "%",
                HirBinOp::TrueDiv => "÷",
                HirBinOp::Lt => "<",
                HirBinOp::Gt => ">",
                HirBinOp::LtEq => "≼",
                HirBinOp::GtEq => "≽",
                HirBinOp::ApproxEq => "≅",
                HirBinOp::ApproxNotEq => "≇",
                HirBinOp::And => "et",
                HirBinOp::Or => "aut",
                _ => return None,
            };
            let (left, right) = (
                register_family(types, lhs.ty),
                register_family(types, rhs.ty),
            );
            // Register with register `+ -` keeps its emitters, and `* / %`
            // between two registers never type-check; `÷`, the comparisons and
            // the logic pair them.
            if same_family(left, right) {
                if matches!(op, HirBinOp::Add | HirBinOp::Sub) {
                    return None;
                }
                return left.map(|family| (family, spelling.to_owned(), Operands::Pair));
            }
            let scalar = |operand: &HirExpression| {
                tensor_element(types, operand.ty).is_none()
                    && register_family(types, operand.ty).is_none()
            };
            match (left, right) {
                (Some(family), None) if scalar(rhs) => {
                    Some((family, spelling.to_owned(), Operands::Scalar))
                }
                (None, Some(family)) if scalar(lhs) => {
                    Some((family, spelling.to_owned(), Operands::Scalar))
                }
                _ => None,
            }
        }
        HirExpressionKind::Unary(op @ (HirUnOp::Neg | HirUnOp::Not), operand) => {
            let spelling = if *op == HirUnOp::Neg { "-" } else { "non" };
            register_family(types, operand.ty)
                .map(|family| (family, spelling.to_owned(), Operands::Single))
        }
        HirExpressionKind::Si { cond, .. } => register_family(types, cond.ty)
            .map(|family| (family, "✓ ✗".to_owned(), Operands::Single)),
        HirExpressionKind::MethodCall(receiver, name, _, args, _)
            if matches!(interner.resolve(*name), "maximus" | "minimus") =>
        {
            let family = register_family(types, receiver.ty)?;
            let peer = args.first()?;
            tensor_element(types, peer.expr.ty).is_none().then(|| {
                let pair = register_family(types, peer.expr.ty).is_some();
                let operands = if pair {
                    Operands::Pair
                } else {
                    Operands::Scalar
                };
                (family, "⊔ ⊓".to_owned(), operands)
            })
        }
        _ => None,
    }
}

/// Whether a type is a tensor whose element type is nullable.
fn is_nullable_tensor(types: &TypeTable, ty: Option<TypeId>) -> bool {
    tensor_element(types, ty)
        .is_some_and(|element| matches!(types.get(peel_aliases(types, element)), Type::Option(_)))
}

/// Whether a scalar or tensor-element type is a plain, sized or modular integer word of
/// the native C widths. Unbounded, decimal and non-native widths stay outside the C
/// element carrier and keep the shared refusal.
fn is_c_integer_word(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(peel_aliases(types, ty)),
        Type::Primitive(Primitive::Numerus)
            | Type::SizedNumeric(
                Primitive::Numerus,
                NumericWidth::I8
                    | NumericWidth::I16
                    | NumericWidth::I32
                    | NumericWidth::I64
                    | NumericWidth::U8
                    | NumericWidth::U16
                    | NumericWidth::U32
                    | NumericWidth::U64
            )
            | Type::ModularWord(
                NumericWidth::I8
                    | NumericWidth::I16
                    | NumericWidth::I32
                    | NumericWidth::I64
                    | NumericWidth::U8
                    | NumericWidth::U16
                    | NumericWidth::U32
                    | NumericWidth::U64
            )
    )
}

/// Whether a scalar or tensor-element type is the C binary64 float word.
fn is_c_f64_word(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(peel_aliases(types, ty)),
        Type::Primitive(Primitive::Fractus)
            | Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64)
    )
}

/// Whether a scalar or tensor-element type is the C binary32 float word.
fn is_c_f32_word(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(peel_aliases(types, ty)),
        Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32)
    )
}

/// Whether the C emitter lowers one tensor/scalar extrema form: an integer receiver
/// element with an integer scalar of any native width, or a float receiver element with
/// a scalar of exactly that width.
fn c_lifts_tensor_scalar_extremum(
    types: &TypeTable,
    receiver: Option<TypeId>,
    scalar: Option<TypeId>,
) -> bool {
    let (Some(element), Some(scalar)) = (tensor_element(types, receiver), scalar) else {
        return false;
    };
    if is_c_integer_word(types, element) {
        return is_c_integer_word(types, scalar);
    }
    if is_c_f32_word(types, element) {
        return is_c_f32_word(types, scalar);
    }
    is_c_f64_word(types, element) && is_c_f64_word(types, scalar)
}

/// Apply Rust's coalesce exemption, then classify remaining lifts.
///
/// `None` means no local rejection, including explicit exemptions. The caller separately filters
/// every result on Rust, so the narrower Rust cases here are not its complete admission policy.
fn lifted_form(
    types: &TypeTable,
    interner: &Interner,
    target: Target,
    expr: &HirExpression,
) -> Option<(Family, String)> {
    match &expr.kind {
        // C lowers tensor/scalar extrema only over its numeric element families with a
        // matching scalar; every other scalar peer keeps the shared refusal. Other
        // emitters own their scalar methods.
        HirExpressionKind::MethodCall(receiver, name, _, args, _)
            if target == Target::HirC
                && matches!(interner.resolve(*name), "maximus" | "minimus")
                && tensor_element(types, receiver.ty).is_some()
                && args.len() == 1
                && tensor_element(types, args[0].expr.ty).is_none()
                && register_family(types, args[0].expr.ty).is_none()
                && !c_lifts_tensor_scalar_extremum(types, receiver.ty, args[0].expr.ty) =>
        {
            Some((Family::Tensor, "⊔ ⊓".to_owned()))
        }
        // The Rust runtime carries `vel` over a nullable-element tensor (a
        // shifted edge view) with a scalar fallback as `Tensor::coalesce`.
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs)
            if is_rust_target(target)
                && is_nullable_tensor(types, lhs.ty)
                && tensor_element(types, rhs.ty).is_none() =>
        {
            None
        }
        // `≡ ≢` between two tensors compare whole values: one verdict, gated
        // under its own issue. Rust owns all local families in the caller.
        HirExpressionKind::Binary(
            op @ (HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq),
            lhs,
            rhs,
        ) => {
            tensor_element(types, lhs.ty)?;
            tensor_element(types, rhs.ty)?;
            if is_rust_target(target) {
                return None;
            }
            let spelling = if matches!(op, HirBinOp::Eq | HirBinOp::StrictEq) {
                "≡"
            } else {
                "≢"
            };
            Some((Family::TensorEquality, spelling.to_owned()))
        }
        _ => plain_lift_label(types, interner, expr),
    }
}

/// Recognize tensor syntax after target exemptions, relying on upstream operand validity.
///
/// The extrema-method case requires both the receiver and first argument to be tensors; this
/// helper does not independently classify a tensor/scalar extremum as a rejection.
fn plain_lift_label(
    types: &TypeTable,
    interner: &Interner,
    expr: &HirExpression,
) -> Option<(Family, String)> {
    let tensor = |label: String| Some((Family::Tensor, label));
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => binary_label(
            types,
            *op,
            tensor_element(types, lhs.ty),
            tensor_element(types, rhs.ty),
        )
        .and_then(tensor),
        HirExpressionKind::Unary(op, operand) => {
            tensor_element(types, operand.ty)?;
            match op {
                HirUnOp::Neg => tensor("-".to_owned()),
                HirUnOp::Not => tensor("non".to_owned()),
                HirUnOp::BitNot => None,
            }
        }
        HirExpressionKind::Si { cond, .. } => {
            tensor_element(types, cond.ty)?;
            tensor("✓ ✗".to_owned())
        }
        HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
            let extremum = matches!(interner.resolve(*name), "maximus" | "minimus");
            (extremum
                && tensor_element(types, receiver.ty).is_some()
                && args
                    .first()
                    .is_some_and(|arg| tensor_element(types, arg.expr.ty).is_some()))
            .then(|| (Family::Tensor, "⊔ ⊓".to_owned()))
        }
        _ => None,
    }
}

/// Return a gated tensor binary spelling, or `None` for retained/non-tensor forms.
///
/// `left` and `right` are tensor element IDs, not operand types: `None` also represents an
/// operand with no type. Retained two-tensor forms compare elements with semantic equality;
/// no shape compatibility is checked here.
fn binary_label(
    types: &TypeTable,
    op: HirBinOp,
    left: Option<TypeId>,
    right: Option<TypeId>,
) -> Option<String> {
    let spelling = match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => "/",
        HirBinOp::Mod => "%",
        HirBinOp::TrueDiv => "÷",
        HirBinOp::ApproxEq => "≅",
        HirBinOp::ApproxNotEq => "≇",
        HirBinOp::FuzzyEq => "≈",
        HirBinOp::FuzzyNotEq => "≉",
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "≼",
        HirBinOp::GtEq => "≽",
        HirBinOp::And => "et",
        HirBinOp::Or => "aut",
        HirBinOp::Coalesce => "vel",
        HirBinOp::Hadamard => "⊙",
        HirBinOp::HadamardDiv => "⊘",
        _ => return None,
    };
    match (left, right) {
        (None, None) => None,
        // Two tensors: the retained `+ - ⊙ ⊘` emitters need identical elements.
        (Some(l), Some(r)) => {
            let retained = matches!(
                op,
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Hadamard | HirBinOp::HadamardDiv
            );
            (!retained || !types.equals(l, r)).then(|| spelling.to_owned())
        }
        // A tensor against a scalar: every lifted spelling; `⊙ ⊘` never take one.
        _ => Some(spelling.to_owned()),
    }
}
