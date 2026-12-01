//! Contract-target admission and the analyzed-HIR-to-MIR metadata bridge for EVM output.
//!
//! Semantic analysis owns marker validation and the supported field-free contract profile.
//! This file assumes coherent analyzed HIR, its type arena, and its interner, then prevents output
//! consumers from ignoring a selected contract environment. Selection finds the first
//! compiler-owned marker, not proof of valid placement or payload; semantic validation must
//! precede it. Source re-emission and HIR artifact storage may preserve the marker without
//! executing it.
//!
//! With `mir-evm`, method selectors are resolved before MIR lowering from source names and
//! parameter types. After lowering, source `DefId` values join those methods to exactly one
//! validated MIR function each, with a consistent receiver for the selected class. The driver
//! in `mod.rs` passes this metadata to its EVM output route; bytecode generation lives elsewhere.
//! Admission gates are available independently of `mir-evm`, so an unavailable backend is not
//! permission for another consumer to ignore the environment.
//!
//! Mismatches return structured codegen errors or boxed diagnostics, never a fallback target.
//! No files are written, processes launched, or diagnostics printed here. Target admission alone
//! does not prove that the backend is compiled in or that a method body is supported.

#[cfg(feature = "mir-evm")]
use super::codegen;
use super::{AnalyzedModule, SpannedCodegenError, Target};
use crate::diagnostics::DiagnosticArg;

/// Enforce a contract environment at a consumer that executes or emits code.
/// Generic source analysis and inspection do not call this gate. `analysis` must have passed
/// semantic contract validation. Without a selected contract, every target is accepted; a
/// selected contract accepts `MirEvm`, `HirFaber`, and `HirFhir` only. The latter two preserve
/// rather than execute the environment. This does not test availability or mutate the analysis.
///
/// # Errors
/// Returns a boxed codegen-phase error with code `PKG001`, issue `contract_target_mismatch`,
/// and `required = evm` / `target` arguments when the consumer cannot honor the environment.
/// The selected item's span is retained, but file/line/snippet context is absent: callers must
/// attach the originating module's display filename before reporting a cross-file error.
///
/// # Panics
/// Panics if selection encounters an annotation-family symbol outside the analysis interner.
pub fn require_contract_execution_target(
    analysis: &AnalyzedModule,
    target: Target,
) -> Result<(), Box<crate::Diagnostic>> {
    reject_wrong_target(analysis, target).map_err(mismatch_diagnostic)
}

/// Enforce the absence of a contract environment at an artifact builder that
/// cannot honor any contract target: the package Wasm, LLVM and Rust graph
/// builders sit below target dispatch and own no target choice of their own,
/// so a selected contract is always a mismatch. `consumer` is the builder's
/// target spelling, carried by the diagnostic. An analysis without a selected contract succeeds;
/// callers must already have run semantic marker/profile validation. No output or I/O occurs.
///
/// # Errors
/// Returns a boxed `PKG001` codegen error with issue `contract_target_mismatch`, `required = evm`,
/// and `target = consumer` when a contract is selected. The class span is retained without a
/// filename or source-line context. `consumer` is diagnostic text, not parsed or validated as a
/// target; even an empty string is carried as supplied.
///
/// # Panics
/// Panics if selection encounters an annotation-family symbol outside the analysis interner.
pub fn forbid_contract_environment(analysis: &AnalyzedModule, consumer: &str) -> Result<(), Box<crate::Diagnostic>> {
    reject_contract_environment(analysis, consumer).map_err(mismatch_diagnostic)
}

/// Attach the public package diagnostic identity while preserving an available class span.
/// Source filename and line context are not attached here.
fn mismatch_diagnostic(error: SpannedCodegenError) -> Box<crate::Diagnostic> {
    let mut diagnostic = crate::Diagnostic::codegen_error(&error.message)
        .with_bridged_id(crate::diagnostics::DiagnosticId::ContractTargetMismatch)
        .with_args(error.args);
    if let Some(span) = error.span {
        diagnostic = diagnostic.with_span(span);
    }
    Box::new(diagnostic)
}

/// Admit contract-preserving output families before rejecting other consumers.
///
/// Succeeds when there is no selected marker; rejection carries the selected item's HIR span.
pub(super) fn reject_wrong_target(analysis: &AnalyzedModule, target: Target) -> Result<(), SpannedCodegenError> {
    if target == Target::MirEvm || target == Target::HirFaber || target == Target::HirFhir {
        return Ok(());
    }
    reject_contract_environment(analysis, target.as_str())
}

/// Reject the first selected contract at its class span, without revalidating the marker payload.
fn reject_contract_environment(analysis: &AnalyzedModule, consumer: &str) -> Result<(), SpannedCodegenError> {
    let Some(item) = radix_semantic::evm_contract::selected(&analysis.hir, &analysis.interner) else {
        return Ok(());
    };
    Err(SpannedCodegenError {
        message: "an EVM contract requires the EVM execution target".to_owned(),
        args: vec![
            DiagnosticArg::new("issue", "contract_target_mismatch"),
            DiagnosticArg::new("required", "evm"),
            DiagnosticArg::new("target", consumer),
        ],
        span: Some(item.span),
    })
}

/// Source identities retained across MIR lowering; never match methods by emitted names.
///
/// The selected class and method IDs belong to the input analysis and must survive as MIR
/// source IDs.
#[cfg(feature = "mir-evm")]
pub(super) struct ContractMetadata {
    /// Selected class in the analyzed definition namespace.
    class: crate::hir::DefId,
    /// Declaration-order method IDs; `None` selectors mark non-public internal methods.
    methods: Vec<(crate::hir::DefId, Option<[u8; 4]>)>,
}

/// Resolve method ABI selectors from an already-validated contract profile.
///
/// `None` means no selected contract. Private methods retain a row with no selector so internal
/// calls still reach the backend. Public-method signatures use the source name and canonical ABI
/// names for explicit parameters only; the return type and implicit receiver do not enter the
/// selector. Declaration order is retained, not selector-sorted. Refuses non-class selection,
/// unsupported ABI parameter types, or duplicate four-byte selectors, including collisions
/// between different signatures. It neither lowers HIR nor checks backend body support.
///
/// `analysis.types` and `analysis.interner` must own the method's IDs and symbols. Invalid arena
/// handles may panic through lookup rather than produce a contract-profile diagnostic.
#[cfg(feature = "mir-evm")]
pub(super) fn resolve_metadata(analysis: &AnalyzedModule) -> Result<Option<ContractMetadata>, SpannedCodegenError> {
    use crate::hir::HirItemKind;
    use radix_mir_evm::{abi_type_name, function_selector};

    let Some(item) = radix_semantic::evm_contract::selected(&analysis.hir, &analysis.interner) else {
        return Ok(None);
    };
    let HirItemKind::Struct(class) = &item.kind else {
        return Err(refusal("selected_class_missing"));
    };
    let mut methods = Vec::new();
    let mut selectors = std::collections::BTreeSet::new();
    for method in &class.methods {
        if !method
            .annotations
            .iter()
            .any(|annotation| analysis.interner.resolve(annotation.family) == "publica")
        {
            methods.push((method.def_id, None));
            continue;
        }
        // ABI names come from source method symbols and resolved parameter
        // types. MIR names and its implicit receiver never enter a signature.
        let mut parameters = Vec::new();
        for param in &method.func.params {
            parameters
                .push(abi_type_name(&analysis.types, radix_mir::MirType::semantic(param.ty)).map_err(backend_error)?);
        }
        let signature = format!("{}({})", analysis.interner.resolve(method.func.name), parameters.join(","));
        let selector = function_selector(&signature);
        if !selectors.insert(selector) {
            return Err(refusal("selector_collision"));
        }
        methods.push((method.def_id, Some(selector)));
    }
    Ok(Some(ContractMetadata { class: item.def_id, methods }))
}

/// Join source metadata to the matching validated MIR from the same analysis.
///
/// `None` passes through without inspecting MIR. Otherwise each method must have exactly one
/// function with that source ID and a first parameter whose semantic type is the selected class.
/// All receiver `MirType` values must agree, including layout; an empty method set is refused.
/// The result retains method order and exposes only selector-bearing methods as external entries.
/// It checks receiver identity, not the field-free profile or the methods' full ABI/body support;
/// those remain semantic/backend obligations. The MIR validation context must own the receiver's
/// semantic type ID. Missing/ambiguous functions and receiver mismatches return span-less
/// structured refusals; invalid type IDs can instead panic through arena lookup.
#[cfg(feature = "mir-evm")]
pub(super) fn lower_metadata(
    metadata: Option<ContractMetadata>,
    mir: &radix_mir::ValidatedMir<'_>,
) -> Result<Option<radix_mir_evm::EvmContract>, SpannedCodegenError> {
    use radix_mir_evm::{EvmContract, EvmEntry};
    let Some(metadata) = metadata else { return Ok(None) };
    let mut methods = Vec::new();
    let mut entries = Vec::new();
    let mut receiver_ty = None;
    for (def_id, selector) in metadata.methods {
        let mut matching = mir
            .program()
            .functions
            .iter()
            .filter(|function| function.source == Some(def_id));
        let function = matching
            .next()
            .ok_or_else(|| refusal("method_mir_missing"))?;
        // Matching by source identity must be unique. Taking the first specialization would
        // bind a selector to an arbitrary body; contract-profile validation forbids generics.
        if matching.next().is_some() {
            return Err(refusal("method_mir_ambiguous"));
        }
        let receiver = function
            .params
            .first()
            .ok_or_else(|| refusal("method_receiver_missing"))?
            .ty;
        if !matches!(mir.validation().types.get(receiver.semantic_id()), radix_types::Type::Struct(def) if *def == metadata.class)
        {
            return Err(refusal("method_receiver_identity"));
        }
        // The backend receives one receiver type for the whole contract. Semantic class
        // identity alone is insufficient if two lowered methods carry different layout IDs.
        if receiver_ty.is_some_and(|previous| previous != receiver) {
            return Err(refusal("method_receiver_type_mismatch"));
        }
        receiver_ty = Some(receiver);
        methods.push(function.id);
        if let Some(selector) = selector {
            entries.push(EvmEntry { function: function.id, selector });
        }
    }
    let receiver_ty = receiver_ty.ok_or_else(|| refusal("contract_methods_missing"))?;
    Ok(Some(EvmContract { receiver_ty, methods, entries }))
}

/// Represent unsupported contract shapes with named reason/target facts and no invented span.
/// `reason` is the fine-grained refusal identity; `shape = contract` identifies this bridge
/// rather than a particular unsupported MIR instruction.
#[cfg(feature = "mir-evm")]
fn refusal(reason: &str) -> SpannedCodegenError {
    codegen::CodegenError {
        message: "unsupported experimental EVM contract shape".to_owned(),
        args: vec![
            DiagnosticArg::new("issue", "evm_unsupported"),
            DiagnosticArg::new("target", "evm"),
            DiagnosticArg::new("reason", reason),
            DiagnosticArg::new("shape", "contract"),
        ],
    }
    .into()
}

/// Preserve the backend issue and shape as named refusal facts.
///
/// The caller adds source context when reporting this codegen error; this adapter performs no I/O.
/// The outer issue is always `evm_unsupported`; the backend's issue becomes `reason`, while its
/// shape is retained separately. It does not attach `CODEGEN001` or choose a source span.
#[cfg(feature = "mir-evm")]
pub(super) fn backend_error(error: radix_mir_evm::EvmError) -> codegen::CodegenError {
    codegen::CodegenError {
        message: error.to_string(),
        args: vec![
            DiagnosticArg::new("issue", "evm_unsupported"),
            DiagnosticArg::new("target", "evm"),
            DiagnosticArg::new("reason", error.issue),
            DiagnosticArg::new("shape", error.shape),
        ],
    }
}

#[cfg(test)]
#[path = "evm_contract_test.rs"]
mod tests;
