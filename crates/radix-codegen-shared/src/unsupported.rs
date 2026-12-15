//! Shared unsupported-operation diagnostics and analyzed-type recognizers.
//!
//! Emitters choose when to reject an operation; the constructors here only build `CodegenError`
//! values and do not establish target capabilities. Math recognizers consume a canonical Latin
//! method name and an optional receiver `TypeId` in its matching `TypeTable`. They return an
//! operation identity, not an emitted call, and assume valid arena references and acyclic aliases.
//!
//! The collection-key gate separately scans the complete type arena for selected targets, refusing
//! struct-bearing map keys and set elements instead of substituting host object identity for value
//! equality. It does not inspect HIR reachability or struct field definitions. All operations are
//! read-only apart from local allocations: errors are returned, never printed, and there is no I/O.
//! `radix-module` driver admission and leaf emitters own the surrounding rejection policy;
//! `radix_types::MirMathFunction` owns the canonical math-name registry.

use radix_diagnostics::DiagnosticArg;
use radix_hir::HirBinOp;
/// Target identity and canonical spellings, owned by `radix-target`.
pub use radix_target::Target;

/// Diagnostic display label; unlisted canonical spellings deliberately use the generic "target".
/// This is not the serialization spelling returned by `Target::as_str`.
fn target_name(target: Target) -> &'static str {
    match target.as_str() {
        "rust" => "Rust",
        "ts" => "TypeScript",
        "go" => "Go",
        "swift" => "Swift",
        "wasm-text" => "WebAssembly",
        "haskell" => "Haskell",
        "cobol" => "COBOL",
        "python" => "Python",
        _ => "target",
    }
}

/// Reject class values used as map keys or set elements on backends whose
/// native collections compare object identity instead of Faber value equality.
/// The gate applies to TypeScript, Python, Swift, LLVM text/host and Wasm text identities;
/// other targets return `Ok(())` without a scan. For a gated target, unused map/set types count.
/// It follows options, references, aliases, tuples, unions and applied type arguments, stopping
/// at a struct; it does not recursively inspect every container type or struct field layout.
/// A visited-ID set bounds cycles in each candidate key graph.
///
/// # Errors
///
/// Returns the first [`CodegenError`] in arena order whose key contains a struct along those
/// edges. Its sole named argument is the target-specific `*_genus_collection_key_unsupported`
/// issue. Success is limited to this scan, not a proof of key hashability or full target support.
///
/// # Panics
///
/// Panics if a traversed type reference is outside `types`; callers must provide a valid arena.
pub fn reject_genus_collection_keys(
    types: &radix_types::TypeTable,
    target: Target,
) -> Result<(), CodegenError> {
    /// Follow only value-key wrappers and composite key parts; definition metadata is not needed.
    fn contains_genus(
        types: &radix_types::TypeTable,
        type_id: radix_types::TypeId,
        seen: &mut handroll::FxHashSet<radix_types::TypeId>,
    ) -> bool {
        // Revisiting a node adds no new path to a struct and must not recurse forever on cycles.
        if !seen.insert(type_id) {
            return false;
        }
        match types.get(type_id) {
            radix_types::Type::Struct(_) => true,
            radix_types::Type::Option(inner)
            | radix_types::Type::Ref(_, inner)
            | radix_types::Type::Alias(_, inner) => contains_genus(types, *inner, seen),
            radix_types::Type::Tuple(parts) | radix_types::Type::Union(parts) => {
                parts.iter().any(|part| contains_genus(types, *part, seen))
            }
            radix_types::Type::Applied(base, args) => {
                // The constructor is followed too: an applied generic whose
                // head resolves to a struct is a struct-bearing key regardless
                // of its arguments.
                contains_genus(types, *base, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(inner) => contains_genus(types, *inner, seen),
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            _ => false,
        }
    }

    // The issue is chosen by canonical target spelling; a spelling absent
    // from this match returns `Ok(())` below, so this list is the gate's
    // entire target policy.
    let issue = match target.as_str() {
        "ts" => "ts_genus_collection_key_unsupported",
        "python" => "python_genus_collection_key_unsupported",
        "swift" => "swift_genus_collection_key_unsupported",
        "wasm-text" => "wasm_genus_collection_key_unsupported",
        _ => return Ok(()),
    };
    for index in 0..types.type_count() {
        let Ok(index) = u32::try_from(index) else {
            continue;
        };
        let type_id = radix_types::TypeId(index);
        let key = match types.get(type_id) {
            radix_types::Type::Map(key, _) | radix_types::Type::Set(key) => *key,
            _ => continue,
        };
        if contains_genus(types, key, &mut handroll::FxHashSet::default()) {
            return Err(CodegenError::not_yet(
                format!(
                    "class map/set keys are not value-keyed on the {} target",
                    target_name(target)
                ),
                vec![DiagnosticArg::new("issue", issue)],
            ));
        }
    }
    Ok(())
}

/// Construct the named refusal for a bounded buffer whose element has no typed zero.
#[must_use]
pub fn bounded_element_zero_unsupported(target: &str, element: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("bounded buffer element {element} has no typed zero on {target}"),
        vec![
            DiagnosticArg::new("issue", "bounded_element_zero_unsupported"),
            DiagnosticArg::new("target", target),
            DiagnosticArg::new("element", element),
        ],
    )
}

/// Construct the unsupported glyph-product diagnostic for a caller-selected target.
///
/// Does not check whether rejection is appropriate. `op` should have a glyph spelling; other
/// operators use the sentinel `"?"`. The sole named argument is `op`, not an issue or target key.
#[must_use]
pub fn glyph_binop(op: HirBinOp, target: Target) -> CodegenError {
    let glyph = op.glyph_spelling().unwrap_or("?");
    CodegenError::not_yet(
        format!(
            "glyph product operator {glyph} is not supported on the {} target (Phase 3 parity)",
            target_name(target)
        ),
        vec![DiagnosticArg::new("op", glyph)],
    )
}

/// Construct the unsupported shaped-container addition/subtraction diagnostic.
///
/// Callers must have identified a tensor, vector or matrix operation the leaf cannot emit.
/// Only `Sub` selects `"-"`; every other `op` selects `"+"`. The sole named argument is `op`.
#[must_use]
pub fn addita_family(op: HirBinOp, target: Target) -> CodegenError {
    let token = match op {
        HirBinOp::Sub => "-",
        _ => "+",
    };
    CodegenError::not_yet(
        format!(
            "tensor/vector/matrix {token} is not supported on the {} target (no scalar {token} on those families)",
            target_name(target)
        ),
        vec![DiagnosticArg::new("op", token)],
    )
}

/// Identify a registered tensor math method from its analyzed receiver type.
///
/// `method_name` must be the canonical Latin registry name, not a reader-locale spelling.
/// `receiver_ty == None`, an unrecognized name or a non-tensor carrier returns `None`.
/// Aliases and references are followed without validating dimensions or element types; callers
/// supply analyzed facts and acyclic aliases. A result does not imply target support.
///
/// # Panics
///
/// Panics if a consulted type ID is outside `types`.
#[must_use]
pub fn lifted_tensor_math(
    types: &radix_types::TypeTable,
    receiver_ty: Option<radix_types::TypeId>,
    method_name: &str,
) -> Option<radix_types::MirMathFunction> {
    let method_name = method_name
        .strip_prefix("__faber_glyph_round:")
        .unwrap_or(method_name);
    let function = radix_types::MirMathFunction::from_latin_name(method_name)?;
    let mut id = receiver_ty?;
    loop {
        match types.get(id) {
            radix_types::Type::Alias(_, inner) | radix_types::Type::Ref(_, inner) => id = *inner,
            radix_types::Type::Tensor(_, _) => return Some(function),
            _ => return None,
        }
    }
}

/// Construct a rejection for a tensor math function the caller cannot lower.
///
/// Does not query capabilities. Carries `issue = tensor_math_function_unsupported`, the registry
/// function name and the human-readable target label as named arguments; emits no diagnostic.
#[must_use]
pub fn tensor_math_function(
    function: radix_types::MirMathFunction,
    target: Target,
) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "tensor math function `{}` is not supported on the {} target",
            function.name(),
            target_name(target)
        ),
        vec![
            DiagnosticArg::new("issue", "tensor_math_function_unsupported"),
            DiagnosticArg::new("function", function.name()),
            DiagnosticArg::new("target", target_name(target)),
        ],
    )
}

/// Identify a scalar math method on a primitive or sized `Fractus` receiver.
///
/// Searches only `MirMathFunction::SCALAR` by canonical Latin name, so `abs` is excluded.
/// `None` means no receiver type, no matching registry name or no scalar-float carrier; it is
/// not a target rejection. Aliases and references are followed, assuming valid analyzed facts
/// and acyclic aliases. A match does not emit a call or certify backend support.
///
/// # Panics
///
/// Panics if a consulted type ID is outside `types`.
#[must_use]
pub fn scalar_math(
    types: &radix_types::TypeTable,
    receiver_ty: Option<radix_types::TypeId>,
    method_name: &str,
) -> Option<radix_types::MirMathFunction> {
    let function = radix_types::MirMathFunction::SCALAR
        .into_iter()
        .find(|function| function.latin_name() == method_name)?;
    let mut id = receiver_ty?;
    loop {
        match types.get(id) {
            radix_types::Type::Alias(_, inner) | radix_types::Type::Ref(_, inner) => id = *inner,
            radix_types::Type::Primitive(radix_types::Primitive::Float)
            | radix_types::Type::SizedNumeric(radix_types::Primitive::Float, _) => {
                return Some(function);
            }
            _ => return None,
        }
    }
}

/// Whether `method_name` is the two-operand float `atan2` (`atan2`)
/// on a float receiver, following aliases and references as [`scalar_math`] does.
///
/// # Panics
///
/// Panics if a consulted type ID is outside `types`.
#[must_use]
pub fn scalar_atan2(
    types: &radix_types::TypeTable,
    receiver_ty: Option<radix_types::TypeId>,
    method_name: &str,
) -> bool {
    if method_name != "atan2" {
        return false;
    }
    let Some(mut id) = receiver_ty else {
        return false;
    };
    loop {
        match types.get(id) {
            radix_types::Type::Alias(_, inner) | radix_types::Type::Ref(_, inner) => id = *inner,
            radix_types::Type::Primitive(radix_types::Primitive::Float)
            | radix_types::Type::SizedNumeric(radix_types::Primitive::Float, _) => return true,
            _ => return false,
        }
    }
}

/// Whether `method_name` is the two-operand float `hypot` (`hypot`)
/// on a float receiver, following aliases and references as [`scalar_math`] does.
///
/// # Panics
///
/// Panics if a consulted type ID is outside `types`.
#[must_use]
pub fn scalar_hypot(
    types: &radix_types::TypeTable,
    receiver_ty: Option<radix_types::TypeId>,
    method_name: &str,
) -> bool {
    if method_name != "hypot" {
        return false;
    }
    let Some(mut id) = receiver_ty else {
        return false;
    };
    loop {
        match types.get(id) {
            radix_types::Type::Alias(_, inner) | radix_types::Type::Ref(_, inner) => id = *inner,
            radix_types::Type::Primitive(radix_types::Primitive::Float)
            | radix_types::Type::SizedNumeric(radix_types::Primitive::Float, _) => return true,
            _ => return false,
        }
    }
}

/// Construct a rejection for a scalar math function the caller cannot lower.
///
/// Does not query capabilities. Carries `issue = scalar_math_function_unsupported`, the registry
/// function name and the human-readable target label as named arguments; emits no diagnostic.
#[must_use]
pub fn scalar_math_function(
    function: radix_types::MirMathFunction,
    target: Target,
) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "scalar math function `{}` is not supported on the {} target",
            function.name(),
            target_name(target)
        ),
        vec![
            DiagnosticArg::new("issue", "scalar_math_function_unsupported"),
            DiagnosticArg::new("function", function.name()),
            DiagnosticArg::new("target", target_name(target)),
        ],
    )
}

// Module-scope import; its position at the foot of the file is stylistic;
// Rust resolves it for the whole module regardless of placement.
use crate::CodegenError;
