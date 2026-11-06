//! Target admission for shaped elementwise HIR operations before source emission.
//!
//! Reads analyzed HIR with its matching type arena and interner, classifies tensor/vector/matrix
//! forms, and returns the first unsupported operation as `CodegenError`. Types and symbols must
//! belong to these companion arenas, aliases must be acyclic, and operand typing must already
//! be valid. Missing expression types are not repaired or rejected as missing facts here.
//!
//! Scalar operator syntax on a shaped carrier can otherwise silently emit the wrong computation.
//! Same-element tensor `+ -` and Hadamard products are retained; other tensor lifts and register
//! forms follow the classifiers below. Rust and Python are emitter-owned for local shaped and
//! register admission; Rust also owns list-lift emission. TypeScript has selected tensor exemptions,
//! including whole-tensor equality, but no general register exemption. Faber re-emission bypasses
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
use radix_types::{Type, TypeId, TypeTable};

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

/// Whether the target emitter owns local shaped-lift and register admission.
fn emitter_owns_shaped_lift_policy(target: Target) -> bool {
    matches!(target, Target::HirRust | Target::HirPython)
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
    /// Visitor state for one program scan: the borrowed companions plus, at
    /// most, the first classified witness.
    struct Gate<'a> {
        types: &'a TypeTable,
        interner: &'a Interner,
        target: Target,
        // Keep a classified witness, not a borrowed expression, for one structured rejection.
        found: Option<(Family, String, Operands)>,
    }
    impl HirVisitor for Gate<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            // Keep the first witness only; a later form must not replace it.
            if self.found.is_some() {
                return;
            }
            self.found = lifted_form(self.types, self.interner, self.target, expr)
                .filter(|_| !emitter_owns_shaped_lift_policy(self.target))
                .map(|(family, label)| (family, label, Operands::Scalar))
                .or_else(|| {
                    // Rust and Python classify and refuse their own register forms in
                    // their emitters, so the shared register check does not decide for them.
                    if emitter_owns_shaped_lift_policy(self.target) {
                        return None;
                    }
                    register_form(self.types, self.interner, expr)
                })
                // The Go carrier spells the tensor elementwise rows (the
                // `rt.Addita` family, the `Crea` broadcast, `Negata`), whole
                // tensor equality (`Aequa`), and the vector register rows for
                // pair, scalar and unary arithmetic; the rest of the register
                // surface (comparisons, logic, select, extrema) and every
                // matrix form stay gated.
                .filter(|(family, label, _)| {
                    !matches!(self.target, Target::HirGo) || !go_lift_supported(family, label)
                });
            if self.found.is_none() {
                walk_expr(self, expr);
            }
        }
    }
    if matches!(target, Target::HirFaber) {
        return Ok(());
    }
    // Delegation order is observable: a list rejection wins over a later shaped witness.
    // Rust has its own list lift emission, but still needs the separate window policy.
    if !matches!(target, Target::HirRust) {
        crate::lista_lift_gate::reject_lista_lift(hir, types, target)?;
    }
    crate::list_window_gate::reject_list_window(hir, types, target)?;
    let mut gate = Gate {
        types,
        interner,
        target,
        found: None,
    };
    walk_program(&mut gate, hir);
    match gate.found {
        None => Ok(()),
        Some((Family::TensorEquality, label, _)) => Err(CodegenError {
            message: format!(
                "tensor {label} is not supported on the {target:?} target: \
                 whole-tensor equality has only the MIR runner as its executor"
            ),
            args: vec![
                DiagnosticArg::new("issue", EQUALITY_ISSUE),
                DiagnosticArg::new("op", label),
                DiagnosticArg::new("target", format!("{target:?}")),
            ],
        }),
        Some((Family::Tensor, label, _)) => Err(CodegenError {
            message: format!(
                "tensor elementwise {label} is not supported on the {target:?} target: \
                 the lifted operator has only the MIR runner as its executor"
            ),
            args: vec![
                DiagnosticArg::new("issue", ISSUE),
                DiagnosticArg::new("op", label),
                DiagnosticArg::new("target", format!("{target:?}")),
            ],
        }),
        Some((family @ (Family::Vector | Family::Matrix), label, operands)) => {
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
            Err(CodegenError {
                message: format!(
                    "{name} {label}{operands} is not supported on the {target:?} target: \
                     the lanes are unrolled only on MIR-backed targets"
                ),
                args: vec![
                    DiagnosticArg::new("issue", issue),
                    DiagnosticArg::new("op", label),
                    DiagnosticArg::new("target", format!("{target:?}")),
                ],
            })
        }
    }
}

/// Whether the Go emitter spells the classified lift: the tensor elementwise
/// arithmetic rows, whole-tensor equality, and the vector register rows for
/// pair, scalar and unary arithmetic. Every other family and label stays
/// gated (the register comparisons, logic, select and extrema; every matrix
/// form).
fn go_lift_supported(family: &Family, label: &str) -> bool {
    match family {
        Family::Tensor | Family::TensorEquality => {
            matches!(
                label,
                "+" | "-"
                    | "*"
                    | "/"
                    | "÷"
                    | "%"
                    | "≡"
                    | "≢"
                    | "<"
                    | ">"
                    | "≤"
                    | "≥"
                    | "≅"
                    | "≇"
                    | "⤒ ⤓"
            )
        }
        Family::Vector => matches!(label, "+" | "-" | "*" | "/" | "÷" | "%" | "⤒ ⤓"),
        Family::Matrix => false,
    }
}

/// Follow aliases only; valid IDs and an acyclic alias chain are required.
fn peel_aliases(types: &TypeTable, mut ty: TypeId) -> TypeId {
    while let Type::Alias(_, inner) = types.get(ty) {
        ty = *inner;
    }
    ty
}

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
                HirBinOp::LtEq => "≤",
                HirBinOp::GtEq => "≥",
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
                (family, "⤒ ⤓".to_owned(), operands)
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

/// Apply tensor target exemptions, then classify remaining lifts.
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
        // The Rust runtime carries `vel` over a nullable-element tensor (a
        // shifted edge view) with a scalar fallback as `Tensor::coalesce`.
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs)
            if matches!(target, Target::HirRust)
                && is_nullable_tensor(types, lhs.ty)
                && tensor_element(types, rhs.ty).is_none() =>
        {
            None
        }
        // `≡ ≢` between two tensors compare whole values: one verdict, gated
        // under its own issue. The TypeScript emitter compares shape then
        // elements itself. Rust is also exempt here and, in the caller, from every local family.
        HirExpressionKind::Binary(
            op @ (HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq),
            lhs,
            rhs,
        ) => {
            tensor_element(types, lhs.ty)?;
            tensor_element(types, rhs.ty)?;
            if matches!(target, Target::HirTypeScript | Target::HirRust) {
                return None;
            }
            let spelling = if matches!(op, HirBinOp::Eq | HirBinOp::StrictEq) {
                "≡"
            } else {
                "≢"
            };
            Some((Family::TensorEquality, spelling.to_owned()))
        }
        // `≅ ≇ ÷ < ≤ > ≥` over a tensor and a tensor or a scalar: the
        // TypeScript carrier lifts them with `Tensor.lift`, one JS operator per
        // element pair, so that target is exempt from exactly these forms.
        HirExpressionKind::Binary(
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::TrueDiv
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq,
            _,
            _,
        ) if matches!(target, Target::HirTypeScript) => None,
        // The TypeScript carrier also lifts `+ - * / %` between a tensor and a
        // scalar, `et`/`aut`, and `vel` over a tensor (`Tensor.lift`), so that
        // target is exempt from exactly those forms; two tensors of `+ - * / %`
        // keep their gate.
        HirExpressionKind::Binary(
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod,
            lhs,
            rhs,
        ) if matches!(target, Target::HirTypeScript)
            && tensor_element(types, lhs.ty).is_some()
                != tensor_element(types, rhs.ty).is_some() =>
        {
            None
        }
        // A shifted edge view (`t.disloco(..)`) is the Rust carrier's form and
        // has no TypeScript method, so `vel` over it stays gated.
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, _)
            if matches!(target, Target::HirTypeScript)
                && tensor_element(types, lhs.ty).is_some()
                && !matches!(
                    &lhs.kind,
                    HirExpressionKind::MethodCall(_, name, ..)
                        if interner.resolve(*name) == "disloco"
                ) =>
        {
            None
        }
        // `and`/`or`, unary `-` and `non`, the `✓ ✗` select and `⤒ ⤓` are
        // per-element carrier calls (`Tensor.map`, `select`, `lift`) on
        // TypeScript.
        HirExpressionKind::Binary(HirBinOp::And | HirBinOp::Or, ..)
        | HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::Not, _)
        | HirExpressionKind::Si { .. }
            if matches!(target, Target::HirTypeScript) =>
        {
            None
        }
        HirExpressionKind::MethodCall(_, name, _, _, _)
            if matches!(target, Target::HirTypeScript)
                && matches!(interner.resolve(*name), "maximus" | "minimus") =>
        {
            None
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
            .then(|| (Family::Tensor, "⤒ ⤓".to_owned()))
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
        HirBinOp::LtEq => "≤",
        HirBinOp::GtEq => "≥",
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
