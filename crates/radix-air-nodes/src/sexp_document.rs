//! Schema-1 AIR document integrate: encode → parse → decode → validate.
//!
//! Composes the types, origins, functions, and companions section codecs into
//! one self-contained wire document. This is the end-to-end path for issue
//! prior work; CLI emit and plugin tier wiring remain later slices.

use handroll::FxHashMap;
use handroll::FxHashSet;
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_sexp::sexp::Sexp;
use radix_types::TypeId;

use crate::nodes::{
    AirBinding, AirBlock, AirCompanionLink, AirExpr, AirLiteral, AirMatchArm, AirOriginRole,
    AirProgram, AirValueId,
};
use crate::sexp::functions::{
    FunctionCodecError, decode_functions, encode_functions, validate_function_scopes,
};
use crate::sexp::origins::{
    AirOriginEntry, OriginCodecError, collect_origins, decode_companions, decode_origins,
    encode_companions, encode_origins, validate_companions, validate_origins,
};
use crate::sexp::types::{AirType, TypeCodecError, TypeElement, decode_types, encode_types};
use crate::sexp::{
    DOCUMENT_SECTIONS, DocumentError, EnvelopeError, FieldError, assemble_document,
    parse_document_sections, parse_envelope,
};

/// Complete schema-1 AIR wire document payload.
#[derive(Debug, Clone, PartialEq)]
pub struct AirDocument {
    /// Dense `t0..` type table.
    pub types: Vec<AirType>,
    /// Dense `o0..` provenance table.
    pub origins: Vec<AirOriginEntry>,
    /// Program functions in `f0..` order.
    pub program: AirProgram,
    /// Explicit primal ↔ backward companion links (may be empty).
    pub companions: Vec<AirCompanionLink>,
}

/// Failure while encoding, decoding, or validating a complete AIR document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocumentCodecError {
    /// Envelope / section-head gate failed.
    Document(DocumentError),
    /// Types section payload failed.
    Types(TypeCodecError),
    /// Origins or companions section payload failed.
    Origins(OriginCodecError),
    /// Functions section payload or scope validation failed.
    Functions(FunctionCodecError),
    /// Cross-section reference that is not owned by a section codec.
    InvalidGraph {
        /// Short reason.
        detail: String,
    },
}

impl std::fmt::Display for DocumentCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Document(error) => write!(f, "{error}"),
            Self::Types(error) => write!(f, "{error}"),
            Self::Origins(error) => write!(f, "{error}"),
            Self::Functions(error) => write!(f, "{error}"),
            Self::InvalidGraph { detail } => write!(f, "invalid AIR document graph: {detail}"),
        }
    }
}

impl std::error::Error for DocumentCodecError {}

impl From<DocumentError> for DocumentCodecError {
    fn from(error: DocumentError) -> Self {
        Self::Document(error)
    }
}

impl From<EnvelopeError> for DocumentCodecError {
    fn from(error: EnvelopeError) -> Self {
        Self::Document(DocumentError::Envelope(error))
    }
}

impl From<FieldError> for DocumentCodecError {
    fn from(error: FieldError) -> Self {
        Self::Document(DocumentError::Field(error))
    }
}

impl From<TypeCodecError> for DocumentCodecError {
    fn from(error: TypeCodecError) -> Self {
        Self::Types(error)
    }
}

impl From<OriginCodecError> for DocumentCodecError {
    fn from(error: OriginCodecError) -> Self {
        Self::Origins(error)
    }
}

impl From<FunctionCodecError> for DocumentCodecError {
    fn from(error: FunctionCodecError) -> Self {
        Self::Functions(error)
    }
}

fn invalid_graph(detail: impl Into<String>) -> DocumentCodecError {
    DocumentCodecError::InvalidGraph {
        detail: detail.into(),
    }
}

/// Encode a complete schema-1 AIR document.
///
/// Section order is always [`DOCUMENT_SECTIONS`]. Origins should already match
/// [`collect_origins`] for `doc.program` (callers typically collect then assign).
///
/// # Errors
/// Returns section codec failures when a payload cannot be projected.
pub fn encode_document(doc: &AirDocument, interner: &Interner) -> Result<Sexp, DocumentCodecError> {
    let types = encode_types(&doc.types)?;
    let origins = encode_origins(&doc.origins)?;
    let functions = encode_functions(&doc.program.functions, &doc.origins, interner)?;
    let companions = encode_companions(&doc.companions);
    Ok(assemble_document([
        types.as_slice(),
        origins.as_slice(),
        functions.as_slice(),
        companions.as_slice(),
    ]))
}

/// Build an [`AirDocument`] from a live program, projecting origins automatically.
///
/// `types` must already be the dense wire table whose handles match the
/// [`TypeId`] values stored on the program. Companions are taken as given.
///
/// # Errors
/// Returns [`OriginCodecError`] when origin collection overflows, or encode
/// failures if the resulting document is later encoded.
pub fn document_from_program(
    program: AirProgram,
    types: Vec<AirType>,
    companions: Vec<AirCompanionLink>,
) -> Result<AirDocument, DocumentCodecError> {
    let origins = collect_origins(&program)?;
    Ok(AirDocument {
        types,
        origins,
        program,
        companions,
    })
}

/// Decode a complete schema-1 AIR document from text.
///
/// Runs `parse_envelope` → section matching → per-section decode. Does **not**
/// validate scopes or companion/origin references; call [`validate_document`]
/// (or [`decode_document_validated`]) for that.
///
/// # Errors
/// Returns structured diagnostics for unsupported schema versions, malformed
/// envelopes/sections, and section-body decode failures.
pub fn decode_document(
    text: &str,
    interner: &mut Interner,
) -> Result<AirDocument, DocumentCodecError> {
    let sections = parse_document_sections(text)?;
    debug_assert_eq!(sections.len(), DOCUMENT_SECTIONS.len());
    let types = decode_types(&sections[0])?;
    let origins = decode_origins(&sections[1])?;
    let functions = decode_functions(&sections[2], &origins, interner)?;
    let companions = decode_companions(&sections[3])?;
    Ok(AirDocument {
        types,
        origins,
        program: AirProgram { functions },
        companions,
    })
}

/// Decode then [`validate_document`].
///
/// # Errors
/// Decode failures and graph validation failures.
pub fn decode_document_validated(
    text: &str,
    interner: &mut Interner,
) -> Result<AirDocument, DocumentCodecError> {
    let doc = decode_document(text, interner)?;
    validate_document(&doc)?;
    Ok(doc)
}

/// Validate cross-section graph integrity for a decoded document.
///
/// Checks:
/// - function-local value scopes and direct calls resolved to one function
///   whose parameter count matches the argument count
/// - every function/binding resolves through the origins table
///   (`(def, span, role)` lookup used by encode), then origin / companion
///   handle resolution (including every VJP role)
/// - every `TypeId` referenced by the program is inside the types table
/// - every aggregate type ref names a prior non-exact types-table row
///
/// # Errors
/// Returns [`DocumentCodecError`] for any rejected graph.
pub fn validate_document(doc: &AirDocument) -> Result<(), DocumentCodecError> {
    for (index, function) in doc.program.functions.iter().enumerate() {
        if usize::try_from(function.id.0).ok() != Some(index) {
            return Err(DocumentCodecError::InvalidGraph {
                detail: format!("function row {index} has handle f{}", function.id.0),
            });
        }
    }
    validate_function_scopes(&doc.program)?;
    let used_origins = collect_used_origin_handles(doc)?;
    validate_origins(&doc.origins, &doc.program, &used_origins)?;
    validate_companions(&doc.companions, &doc.program)?;
    validate_type_handles(doc)?;
    for function in &doc.program.functions {
        let mut visible = FxHashMap::default();
        for param in &function.params {
            visible.insert(param.value, param.ty);
        }
        validate_numeric_block(&function.body, &doc.types, &mut visible)?;
    }
    Ok(())
}

/// Encode → pretty-print → decode → validate → re-encode, returning both texts.
///
/// Useful for canonical re-encoding proofs. The second encode uses symbols
/// interned during decode into `interner`.
///
/// # Errors
/// Any encode/decode/validate failure along the path.
pub fn round_trip_document(
    doc: &AirDocument,
    interner: &mut Interner,
) -> Result<(String, String, AirDocument), DocumentCodecError> {
    let encoded = encode_document(doc, interner)?;
    let first = encoded.to_string_pretty();
    let decoded = decode_document_validated(&first, interner)?;
    let second = encode_document(&decoded, interner)?.to_string_pretty();
    Ok((first, second, decoded))
}

fn collect_used_origin_handles(doc: &AirDocument) -> Result<Vec<u32>, DocumentCodecError> {
    // Build the same (def, span, role) → oN lookup encode_functions uses, then
    // require every function and nested binding to resolve. Passing only those
    // handles keeps validate_origins honest about actual uses.
    let mut lookup = FxHashMap::default();
    for (index, entry) in doc.origins.iter().enumerate() {
        let handle = u32::try_from(index)
            .map_err(|_| invalid_graph("origin table exceeds u32 handle space"))?;
        let key = (entry.def.0, entry.span.start, entry.span.end, entry.role);
        lookup.entry(key).or_insert(handle);
    }
    let mut used = Vec::new();
    let mut seen = FxHashSet::default();
    for function in &doc.program.functions {
        require_origin_handle(
            &lookup,
            &mut used,
            &mut seen,
            function.source,
            function.span,
            function.role,
            "function",
        )?;
        collect_block_origin_handles(
            &lookup,
            &mut used,
            &mut seen,
            function.source,
            &function.body,
        )?;
    }
    Ok(used)
}

fn collect_block_origin_handles(
    lookup: &FxHashMap<(u32, u32, u32, AirOriginRole), u32>,
    used: &mut Vec<u32>,
    seen: &mut FxHashSet<u32>,
    function_source: DefId,
    block: &AirBlock,
) -> Result<(), DocumentCodecError> {
    for binding in &block.bindings {
        require_origin_handle(
            lookup,
            used,
            seen,
            function_source,
            binding.span,
            binding.role,
            "binding",
        )?;
        collect_expr_origin_handles(lookup, used, seen, function_source, &binding.expr)?;
    }
    Ok(())
}

fn collect_expr_origin_handles(
    lookup: &FxHashMap<(u32, u32, u32, AirOriginRole), u32>,
    used: &mut Vec<u32>,
    seen: &mut FxHashSet<u32>,
    function_source: DefId,
    expr: &AirExpr,
) -> Result<(), DocumentCodecError> {
    match expr {
        AirExpr::Block(inner) => {
            collect_block_origin_handles(lookup, used, seen, function_source, inner)
        }
        AirExpr::If {
            then_block,
            else_block,
            ..
        } => {
            collect_block_origin_handles(lookup, used, seen, function_source, then_block)?;
            if let Some(else_block) = else_block.as_deref() {
                collect_block_origin_handles(lookup, used, seen, function_source, else_block)?;
            }
            Ok(())
        }
        AirExpr::Match { arms, .. } => {
            for arm in arms {
                collect_block_origin_handles(lookup, used, seen, function_source, &arm.body)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn require_origin_handle(
    lookup: &FxHashMap<(u32, u32, u32, AirOriginRole), u32>,
    used: &mut Vec<u32>,
    seen: &mut FxHashSet<u32>,
    def: DefId,
    span: Span,
    role: AirOriginRole,
    what: &str,
) -> Result<(), DocumentCodecError> {
    let key = (def.0, span.start, span.end, role);
    let Some(&handle) = lookup.get(&key) else {
        return Err(invalid_graph(format!(
            "{what} origin missing for def {} span {}..{}",
            def.0, span.start, span.end
        )));
    };
    if seen.insert(handle) {
        used.push(handle);
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static NUMERIC_SCOPE_WRITES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn validate_numeric_block(
    block: &AirBlock,
    types: &[AirType],
    visible: &mut FxHashMap<AirValueId, TypeId>,
) -> Result<(), DocumentCodecError> {
    let mut undo = Vec::with_capacity(block.bindings.len());
    let result = (|| {
        for binding in &block.bindings {
            let ty = &types[binding.ty.0 as usize];
            match &binding.expr {
                AirExpr::Literal(literal) if literal.is_exact() && *ty != AirType::Exact => {
                    return Err(invalid_graph("widthless literal must have exact type"));
                }
                AirExpr::Literal(AirLiteral::Float(_)) if *ty == AirType::Exact => {
                    return Err(invalid_graph("machine float cannot have exact type"));
                }
                AirExpr::Materialize { width, value } => {
                    if visible.get(value).map(|id| &types[id.0 as usize]) != Some(&AirType::Exact) {
                        return Err(invalid_graph("materialize operand must have exact type"));
                    }
                    if !matches!(ty, AirType::Width(result) | AirType::PolicyFloat { width: result, .. } | AirType::RangedFloat { width: result, .. } if result == width)
                    {
                        return Err(invalid_graph(
                            "materialize result type must match its width",
                        ));
                    }
                }
                AirExpr::Block(inner) => validate_numeric_block(inner, types, visible)?,
                AirExpr::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    validate_numeric_block(then_block, types, visible)?;
                    if let Some(other) = else_block {
                        validate_numeric_block(other, types, visible)?;
                    }
                }
                AirExpr::Match { arms, .. } => {
                    for arm in arms {
                        validate_numeric_block(&arm.body, types, visible)?;
                    }
                }
                _ => {}
            }
            #[cfg(test)]
            NUMERIC_SCOPE_WRITES.with(|count| count.set(count.get() + 1));
            undo.push((binding.value, visible.insert(binding.value, binding.ty)));
        }
        Ok(())
    })();
    for (value, previous) in undo.into_iter().rev() {
        if let Some(ty) = previous {
            visible.insert(value, ty);
        } else {
            visible.remove(&value);
        }
    }
    result
}

fn validate_type_handles(doc: &AirDocument) -> Result<(), DocumentCodecError> {
    let type_count = u32::try_from(doc.types.len())
        .map_err(|_| invalid_graph("types table exceeds u32 handle space"))?;
    for (index, entry) in doc.types.iter().enumerate() {
        match entry {
            AirType::Tensor {
                element: TypeElement::Ref(target),
                ..
            } => {
                // Match materialize_types: element refs must name a prior live row.
                require_prior_type(*target, type_count, index, "tensor element type")?;
                reject_exact_slot(doc, *target, "tensor element")?;
            }
            AirType::Tuple(members) => {
                for &target in members {
                    require_prior_type(target, type_count, index, "tuple member type")?;
                    reject_exact_slot(doc, target, "tuple member")?;
                }
            }
            AirType::Record(fields) => {
                for (_, target) in fields {
                    require_prior_type(*target, type_count, index, "record field type")?;
                    reject_exact_slot(doc, *target, "record field")?;
                }
            }
            _ => {}
        }
    }
    for function in &doc.program.functions {
        require_type(function.return_ty, type_count, "function return")?;
        for param in &function.params {
            require_type(param.ty, type_count, "parameter")?;
        }
        validate_block_types(&function.body, type_count)?;
    }
    Ok(())
}

fn require_prior_type(
    target: u32,
    type_count: u32,
    index: usize,
    what: &str,
) -> Result<(), DocumentCodecError> {
    let target_usize = usize::try_from(target)
        .map_err(|_| invalid_graph(format!("type reference t{target} overflow")))?;
    if target >= type_count || target_usize >= index {
        return Err(invalid_graph(format!(
            "{what} t{target} out of range at t{index}"
        )));
    }
    Ok(())
}

/// Same restriction as materialize: `(exact)` is a reserved slot, not a live member.
fn reject_exact_slot(doc: &AirDocument, target: u32, what: &str) -> Result<(), DocumentCodecError> {
    let index = usize::try_from(target)
        .map_err(|_| invalid_graph(format!("type reference t{target} overflow")))?;
    if matches!(doc.types.get(index), Some(AirType::Exact)) {
        return Err(DocumentCodecError::Types(TypeCodecError::UnsupportedType {
            detail: format!("{what} cannot reference (exact)"),
        }));
    }
    Ok(())
}

fn validate_block_types(block: &AirBlock, type_count: u32) -> Result<(), DocumentCodecError> {
    for binding in &block.bindings {
        validate_binding_types(binding, type_count)?;
    }
    Ok(())
}

fn validate_binding_types(binding: &AirBinding, type_count: u32) -> Result<(), DocumentCodecError> {
    require_type(binding.ty, type_count, "binding")?;
    validate_expr_types(&binding.expr, type_count)
}

fn validate_expr_types(expr: &AirExpr, type_count: u32) -> Result<(), DocumentCodecError> {
    match expr {
        AirExpr::Block(inner) => validate_block_types(inner, type_count),
        AirExpr::If {
            then_block,
            else_block,
            ..
        } => {
            validate_block_types(then_block, type_count)?;
            if let Some(else_block) = else_block.as_deref() {
                validate_block_types(else_block, type_count)?;
            }
            Ok(())
        }
        AirExpr::Match { arms, .. } => {
            for arm in arms {
                validate_arm_types(arm, type_count)?;
            }
            Ok(())
        }
        AirExpr::RoutedContraction { contract, .. } => {
            for ty in contract.argument_types().chain([contract.result]) {
                require_type(ty, type_count, "routed-contraction")?;
            }
            Ok(())
        }
        AirExpr::ScaledContraction { contract, .. } => {
            require_type(contract.peer, type_count, "scaled-contraction peer")?;
            require_type(contract.element, type_count, "scaled-contraction element")?;
            require_type(
                contract.operand.weights,
                type_count,
                "scaled-contraction weights",
            )?;
            require_type(
                contract.operand.scales,
                type_count,
                "scaled-contraction scales",
            )?;
            if let Some(biases) = contract.operand.biases {
                require_type(biases, type_count, "scaled-contraction biases")?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn validate_arm_types(arm: &AirMatchArm, type_count: u32) -> Result<(), DocumentCodecError> {
    validate_block_types(&arm.body, type_count)
}

fn require_type(id: TypeId, type_count: u32, what: &str) -> Result<(), DocumentCodecError> {
    if id.0 < type_count {
        Ok(())
    } else {
        Err(invalid_graph(format!(
            "{what} type t{} out of range (type count {type_count})",
            id.0
        )))
    }
}

/// Collect AirExpr variant names present in a program (for coverage audits).
#[must_use]
pub fn collect_expr_variant_names(program: &AirProgram) -> FxHashSet<&'static str> {
    let mut seen = FxHashSet::default();
    for function in &program.functions {
        collect_block_expr_names(&function.body, &mut seen);
    }
    seen
}

fn collect_block_expr_names(block: &AirBlock, seen: &mut FxHashSet<&'static str>) {
    for binding in &block.bindings {
        collect_expr_name(&binding.expr, seen);
    }
}

fn collect_expr_name(expr: &AirExpr, seen: &mut FxHashSet<&'static str>) {
    seen.insert(air_expr_variant_name(expr));
    match expr {
        AirExpr::Block(inner) => collect_block_expr_names(inner, seen),
        AirExpr::If {
            then_block,
            else_block,
            ..
        } => {
            collect_block_expr_names(then_block, seen);
            if let Some(else_block) = else_block.as_deref() {
                collect_block_expr_names(else_block, seen);
            }
        }
        AirExpr::Match { arms, .. } => {
            for arm in arms {
                collect_block_expr_names(&arm.body, seen);
            }
        }
        _ => {}
    }
}

/// Exhaustive AirExpr variant name (compile-fails when a variant is added).
#[must_use]
pub fn air_expr_variant_name(expr: &AirExpr) -> &'static str {
    match expr {
        AirExpr::Copy(_) => "Copy",
        AirExpr::Literal(_) => "Literal",
        AirExpr::Unit => "Unit",
        AirExpr::Unary { .. } => "Unary",
        AirExpr::Binary { .. } => "Binary",
        AirExpr::Field { .. } => "Field",
        AirExpr::Index { .. } => "Index",
        AirExpr::Range { .. } => "Range",
        AirExpr::Array(_) => "Array",
        AirExpr::Struct { .. } => "Struct",
        AirExpr::Record { .. } => "Record",
        AirExpr::Tuple(_) => "Tuple",
        AirExpr::Block(_) => "Block",
        AirExpr::If { .. } => "If",
        AirExpr::Match { .. } => "Match",
        AirExpr::Call { .. } => "Call",
        AirExpr::TensorOp { .. } => "TensorOp",
        AirExpr::ScaledContraction { .. } => "ScaledContraction",
        AirExpr::RoutedContraction { .. } => "RoutedContraction",
        AirExpr::ShapeSize { .. } => "ShapeSize",
        AirExpr::Materialize { .. } => "Materialize",
    }
}

/// Exhaustive inventory of live [`AirExpr`] variant names.
#[must_use]
pub fn air_expr_variant_inventory() -> &'static [&'static str] {
    &[
        "Copy",
        "Literal",
        "Unit",
        "Unary",
        "Binary",
        "Field",
        "Index",
        "Range",
        "Array",
        "Struct",
        "Record",
        "Tuple",
        "Block",
        "If",
        "Match",
        "Call",
        "TensorOp",
        "ScaledContraction",
        "RoutedContraction",
        "ShapeSize",
        "Materialize",
    ]
}

/// Probe that `parse_envelope` alone surfaces version mismatches.
///
/// # Errors
/// Returns the envelope error for unsupported / invalid inputs.
pub fn diagnose_envelope(text: &str) -> Result<Vec<Sexp>, EnvelopeError> {
    parse_envelope(text)
}

#[cfg(test)]
#[path = "sexp_document_test.rs"]
mod tests;
