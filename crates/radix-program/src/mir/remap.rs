//! Translate MIR text symbols from a lowering interner into the package's merged interner.
//!
//! Inputs are mutable MIR nodes plus the interner that owns every visited `Symbol`; outputs
//! replace each visited handle by resolving there and calling `Interner::intern` in the target.
//! Numeric symbol equality across arenas is meaningless. Each subtree must be translated once
//! from its actual source arena; applying this walker again with the old source can silently
//! change text or panic on lookup. Target insertion follows MIR traversal order and can reuse an
//! existing symbol, so destination symbol numbers need not match source numbers.
//!
//! There are two current coverage limits. `Interner::intern` applies identifier NFKC normalization
//! even to literal/regex payloads; byte-exact preservation of unnormalized payloads is not
//! established by this walker. `TensorShapeCheck` remaps relation endpoints and size-binding
//! witnesses, but does not alter argument positions or tensor axes. Callers must not infer complete
//! semantic validation from successful traversal alone.
//!
//! Only program text is handled here. Definition, type, function, and positional IDs are not
//! symbols and stay unchanged. `lower` separately remaps arenas, templates, and validation
//! side tables, then revalidates before returning a token. These walkers mutate in place and
//! extend the target interner, emit no diagnostics, and perform no I/O. Invalid source symbols
//! panic through `Interner::resolve`; callers must supply coherent lowered data. A panic can
//! leave both the MIR and target interner partially changed; there is no rollback.

use super::{
    Interner, MirAggregate, MirAggregateFields, MirAggregateItem, MirCallee, MirConstant,
    MirFunction, MirOperand, MirOptionChainLink, MirOptionOp, MirPlace, MirProgram, MirProjection,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirValue,
    MirValueKind, Symbol,
};
use radix_mir::{MirFilumReduceOp, MirIntrinsic, MirShapeExpr};

/// Remap a name symbol from the lowering interner into the merged interner.
///
/// `None` remains unnamed; a present symbol must belong to `source`, even if its numeric value
/// happens to exist in `target`. `Some(Symbol(0))` and an interned empty string are ordinary
/// present names, not missing-name sentinels. Generated identity tokens and positional indices
/// use other types and must never be interpreted here as text.
///
/// # Panics
/// Panics if a present symbol is outside `source`.
pub(super) fn remap_optional_symbol(
    name: Option<Symbol>,
    source: &Interner,
    target: &mut Interner,
) -> Option<Symbol> {
    name.map(|symbol| target.intern(source.resolve(symbol)))
}

/// Remap a required symbol through identifier interning, including its NFKC normalization.
/// Source lookup can panic; foreign in-range handles cannot be detected by the interner.
fn remap_symbol(name: Symbol, source: &Interner, target: &mut Interner) -> Symbol {
    target.intern(source.resolve(name))
}

/// Remap literal payload text (string, ascii and regex contents, format templates) byte for
/// byte. Payloads are data, not identifiers: NFKC would rewrite them (`…` to `...`, `²` to `2`).
/// Source lookup can panic; foreign in-range handles cannot be detected by the interner.
fn remap_payload(text: Symbol, source: &Interner, target: &mut Interner) -> Symbol {
    target.intern_raw(source.resolve(text))
}

/// Translate function, parameter, local, and body text; leave all semantic/positional IDs intact.
///
/// Optional names remain absent. Empty bodies and unnamed functions are still traversable;
/// traversal does not check their validity. The caller must remap companion metadata separately
/// before revalidation. Every visited symbol must resolve in `source` or lookup panics.
pub(super) fn remap_function_text_symbols(
    function: &mut MirFunction,
    source: &Interner,
    target: &mut Interner,
) {
    // Function names are symbols from the lowering interner; they must be
    // remapped too or `MirNames` (built against the merged interner)
    // resolves a foreign symbol value.
    function.name = remap_optional_symbol(function.name, source, target);
    // Device buffer construction also consumes parameter/local names. Leaving these in the
    // source arena can alias an unrelated entry-local spelling even when the function body
    // otherwise validates against the merged type arena.
    for param in &mut function.params {
        param.name = remap_optional_symbol(param.name, source, target);
    }
    for local in &mut function.locals {
        local.name = remap_optional_symbol(local.name, source, target);
    }
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            remap_statement_text_symbols(statement, source, target);
        }
        remap_terminator_text_symbols(&mut block.terminator, source, target);
    }
}

/// Translate every function's text into `target`, preserving program order and IDs.
///
/// Does not translate generic templates or validation side tables outside `program`. The caller
/// must use the same source/target arenas for those companions; source lookup can panic.
pub(super) fn remap_program_text_symbols(
    program: &mut MirProgram,
    source: &Interner,
    target: &mut Interner,
) {
    for function in &mut program.functions {
        remap_function_text_symbols(function, source, target);
    }
}

/// Translate text in both destinations and inputs, including intrinsic and aggregate payloads.
///
/// Destination projections may carry field names or indexed operands, so they are not merely
/// storage IDs. Inherits the module's source-interner precondition and lookup panic behavior.
pub(super) fn remap_statement_text_symbols(
    statement: &mut MirStatement,
    source: &Interner,
    target: &mut Interner,
) {
    match &mut statement.kind {
        MirStatementKind::Assign { place, value } => {
            remap_place_text_symbols(place, source, target);
            remap_value_text_symbols(value, source, target);
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            if let Some(destination) = destination {
                remap_place_text_symbols(destination, source, target);
            }
            remap_callee_text_symbols(callee, source, target);
            for arg in args {
                remap_operand_text_symbols(arg, source, target);
            }
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(destination) = destination {
                remap_place_text_symbols(destination, source, target);
            }
            remap_runtime_call_text_symbols(call, source, target);
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            remap_place_text_symbols(destination, source, target);
            remap_aggregate_text_symbols(aggregate, source, target);
        }
    }
}

/// Translate return/branch/switch operands and both result places of a failable call.
///
/// Block successors and control-flow structure are unchanged. All visited text belongs to
/// `source`; invalid symbols panic rather than producing a diagnostic.
pub(super) fn remap_terminator_text_symbols(
    terminator: &mut MirTerminator,
    source: &Interner,
    target: &mut Interner,
) {
    match &mut terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            remap_operand_text_symbols(operand, source, target);
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            ok_block: _,
            error_place,
            error_block: _,
        } => {
            if let Some(destination) = destination {
                remap_place_text_symbols(destination, source, target);
            }
            remap_callee_text_symbols(callee, source, target);
            for arg in args {
                remap_operand_text_symbols(arg, source, target);
            }
            remap_place_text_symbols(error_place, source, target);
        }
        MirTerminatorKind::Branch {
            condition,
            then_block: _,
            else_block: _,
        } => {
            remap_operand_text_symbols(condition, source, target);
        }
        MirTerminatorKind::Switch {
            value,
            cases,
            default: _,
        } => {
            remap_operand_text_symbols(value, source, target);
            for case in cases {
                remap_constant_text_symbols(&mut case.value, source, target);
            }
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Translate a computation's operand text, including closure environments and option chains.
///
/// The value ID, semantic type, and closure function/environment IDs are unaffected. Invalid
/// source symbols panic during lookup.
pub(super) fn remap_value_text_symbols(
    value: &mut MirValue,
    source: &Interner,
    target: &mut Interner,
) {
    match &mut value.kind {
        MirValueKind::Operand(operand) => remap_operand_text_symbols(operand, source, target),
        MirValueKind::Closure(closure) => {
            remap_operand_text_symbols(&mut closure.environment, source, target);
        }
        MirValueKind::Unary { op: _, operand } => {
            remap_operand_text_symbols(operand, source, target);
        }
        MirValueKind::Binary { op: _, lhs, rhs } => {
            remap_operand_text_symbols(lhs, source, target);
            remap_operand_text_symbols(rhs, source, target);
        }
        MirValueKind::Option(op) => remap_option_text_symbols(op, source, target),
        MirValueKind::TensorExtent { tensor, .. } => {
            remap_operand_text_symbols(tensor, source, target);
        }
    }
}

/// Translate place projections and literal text; temporary and value IDs are already non-text.
///
/// Does not resolve referenced temporary/value definitions. Invalid source symbols panic.
pub(super) fn remap_operand_text_symbols(
    operand: &mut MirOperand,
    source: &Interner,
    target: &mut Interner,
) {
    match operand {
        MirOperand::Place(place) => remap_place_text_symbols(place, source, target),
        MirOperand::Constant(constant) => remap_constant_text_symbols(constant, source, target),
        MirOperand::Temp(_) | MirOperand::Value(_) => {}
    }
}

/// Translate projected field names and indexed operands without changing the storage base.
///
/// Variant definitions and closure-capture identities need other remaps, not interning. Invalid
/// source symbols panic during lookup.
pub(super) fn remap_place_text_symbols(
    place: &mut MirPlace,
    source: &Interner,
    target: &mut Interner,
) {
    for projection in &mut place.projections {
        match projection {
            MirProjection::Field(field) | MirProjection::VariantField { variant: _, field } => {
                *field = remap_symbol(*field, source, target);
            }
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                remap_operand_text_symbols(operand, source, target);
            }
            MirProjection::ClosureCapture {
                environment: _,
                source: _,
            }
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { row: _, column: _ }
            | MirProjection::ComplexPart(_)
            | MirProjection::SharedCell => {}
        }
    }
}

/// Translate indirect/environment operands, leaving direct function/definition identities alone.
///
/// Type arguments are not walked here; type-arena import belongs to `lower`. Invalid source
/// symbols panic during lookup.
pub(super) fn remap_callee_text_symbols(
    callee: &mut MirCallee,
    source: &Interner,
    target: &mut Interner,
) {
    match callee {
        MirCallee::Closure(closure) => {
            remap_operand_text_symbols(&mut closure.environment, source, target);
        }
        MirCallee::Value(operand) => remap_operand_text_symbols(operand, source, target),
        MirCallee::Function(_)
        | MirCallee::Definition {
            source: _,
            type_args: _,
        } => {}
    }
}

/// Translate intrinsic-owned text as well as ordinary call arguments.
///
/// Includes nested conversion defaults/recovery operands, reduction term statements, and shape
/// field paths in relations and size-binding witnesses. Semantic types are untouched. Every visited
/// symbol must resolve in `source` or lookup panics; `target` may grow even if a later lookup fails.
pub(super) fn remap_runtime_call_text_symbols(
    call: &mut MirRuntimeCall,
    source: &Interner,
    target: &mut Interner,
) {
    // Keep variant coverage explicit: a new intrinsic must be classified here rather than
    // inheriting a no-op. New fields on an existing payload still require a separate review;
    // exhaustive variant matching cannot establish field coverage.
    match &mut call.intrinsic {
        MirIntrinsic::Provider(provider) => {
            for part in &mut provider.module {
                *part = remap_symbol(*part, source, target);
            }
            provider.name = remap_symbol(provider.name, source, target);
        }
        MirIntrinsic::FormatString { template } | MirIntrinsic::FormatValue { spec: template } => {
            *template = remap_payload(*template, source, target);
        }
        MirIntrinsic::Convert(conversion) => {
            for param in &mut conversion.params {
                *param = remap_symbol(*param, source, target);
            }
            if let Some(recovery) = &mut conversion.recovery {
                remap_operand_text_symbols(recovery, source, target);
            }
            for defaults in &mut conversion.struct_defaults {
                for field in &mut defaults.fields {
                    field.name = remap_symbol(field.name, source, target);
                    remap_operand_text_symbols(&mut field.value, source, target);
                }
            }
        }
        MirIntrinsic::ThreadReduce(reduction) => {
            remap_reduction_sum_text_symbols(reduction, source, target)
        }
        MirIntrinsic::TensorShapeCheck(check) => {
            for relation in &mut check.relations {
                remap_shape_expr_text_symbols(&mut relation.left, source, target);
                remap_shape_expr_text_symbols(&mut relation.right, source, target);
            }
            for binding in &mut check.size_bindings {
                remap_shape_expr_text_symbols(&mut binding.witness, source, target);
            }
        }
        MirIntrinsic::TensorShapeSize(expression) => {
            remap_shape_expr_text_symbols(expression, source, target);
        }
        MirIntrinsic::ScaledContraction(contract) => {
            use radix_types::scaled_contraction::{AxisSize, GroupWidth};
            let evidence = &mut contract.evidence;
            for axis in [&mut evidence.rows, &mut evidence.contracted] {
                if let AxisSize::Parameter(symbol) = axis {
                    *symbol = remap_symbol(*symbol, source, target);
                }
            }
            if let GroupWidth::Quotient(width) = &mut evidence.group_width {
                for symbol in &mut width.factors {
                    *symbol = remap_symbol(*symbol, source, target);
                }
                width.factors.sort_unstable_by_key(|symbol| symbol.0);
            }
        }
        MirIntrinsic::RoutedContraction(contract) => {
            for axis in &mut contract.extents {
                if let radix_types::routed_contraction::RoutedAxis::Parameter(symbol) = axis {
                    *symbol = remap_symbol(*symbol, source, target);
                }
            }
        }
        // Ids, plans, and tags only — no interner symbols to re-intern.
        MirIntrinsic::Assert
        | MirIntrinsic::Collection(_)
        | MirIntrinsic::CharClassification(_)
        | MirIntrinsic::TextBytesView
        | MirIntrinsic::Scan(_)
        | MirIntrinsic::Atomic(_)
        | MirIntrinsic::Complex(_)
        | MirIntrinsic::WordBit(_)
        | MirIntrinsic::HostLaneLaunch(_)
        | MirIntrinsic::ShapedCompare(_)
        | MirIntrinsic::Panic
        | MirIntrinsic::Abort
        | MirIntrinsic::Channel(_)
        | MirIntrinsic::ChannelOpen
        | MirIntrinsic::ChannelSetOpener
        | MirIntrinsic::ReadAll
        | MirIntrinsic::Suspend
        | MirIntrinsic::DeviceBlock(_)
        | MirIntrinsic::EligibilityScope(_)
        | MirIntrinsic::GpuBuiltin(_)
        | MirIntrinsic::CursorStream(_)
        | MirIntrinsic::Gradient(_)
        | MirIntrinsic::TypeCheck(_)
        | MirIntrinsic::TensorLift(_)
        | MirIntrinsic::TensorPermute(_)
        | MirIntrinsic::Pow
        | MirIntrinsic::VectorOp(_)
        | MirIntrinsic::Duplicate
        | MirIntrinsic::TensorEdgePolicy(_) => {}
    }
    for arg in &mut call.args {
        remap_operand_text_symbols(arg, source, target);
    }
}

/// Translate field-path text recursively, not argument positions, axis numbers, or extents.
/// Empty paths stay empty; products retain factor order. Only expressions passed to this helper
/// are covered, so its recursion does not compensate for omitted roots in the intrinsic walker.
fn remap_shape_expr_text_symbols(
    expression: &mut MirShapeExpr,
    source: &Interner,
    target: &mut Interner,
) {
    match expression {
        MirShapeExpr::TensorFieldAxis { fields, .. } => {
            for field in fields {
                *field = remap_symbol(*field, source, target);
            }
        }
        MirShapeExpr::Product(factors) => {
            for factor in factors {
                remap_shape_expr_text_symbols(factor, source, target);
            }
        }
        MirShapeExpr::Affine { base, .. } => remap_shape_expr_text_symbols(base, source, target),
        MirShapeExpr::Divide { numerator, .. } => {
            remap_shape_expr_text_symbols(numerator, source, target);
        }
        MirShapeExpr::Literal(_)
        | MirShapeExpr::ScalarArgument { .. }
        | MirShapeExpr::TensorAxis { .. } => {}
    }
}

/// Reduction declaration facts carry the lane, term, and coordinate binder names
/// plus the captured term body — real MIR whose own statements, and any
/// intrinsic nested in them, hold lowering-interner symbols. Optional unnamed binders remain
/// absent; local slot IDs and capture layout are not translated here.
fn remap_reduction_sum_text_symbols(
    reduction: &mut MirFilumReduceOp,
    source: &Interner,
    target: &mut Interner,
) {
    reduction.filum_binder = remap_optional_symbol(reduction.filum_binder, source, target);
    reduction.term_binder_name = remap_optional_symbol(reduction.term_binder_name, source, target);
    for coordinate in &mut reduction.coordinates {
        coordinate.name = remap_optional_symbol(coordinate.name, source, target);
    }
    for statement in &mut reduction.term_body {
        remap_statement_text_symbols(statement, source, target);
    }
}

/// Translate aggregate operand text and named-field labels while preserving item order.
///
/// Both spread items and keyed keys are operands; the aggregate's nominal kind and type are
/// not text. Invalid source symbols panic during lookup.
pub(super) fn remap_aggregate_text_symbols(
    aggregate: &mut MirAggregate,
    source: &Interner,
    target: &mut Interner,
) {
    match &mut aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        remap_operand_text_symbols(operand, source, target);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                item.name = remap_symbol(item.name, source, target);
                remap_operand_text_symbols(&mut item.value, source, target);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                remap_operand_text_symbols(&mut item.key, source, target);
                remap_operand_text_symbols(&mut item.value, source, target);
            }
        }
    }
}

/// Translate all option inputs, including fallback and chain payloads; `None` carries no text.
///
/// Does not alter unwrap policy or operation shape. Invalid source symbols panic.
pub(super) fn remap_option_text_symbols(
    op: &mut MirOptionOp,
    source: &Interner,
    target: &mut Interner,
) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand) => remap_operand_text_symbols(operand, source, target),
        MirOptionOp::Unwrap { value, mode: _ } => remap_operand_text_symbols(value, source, target),
        MirOptionOp::Coalesce { value, fallback } => {
            remap_operand_text_symbols(value, source, target);
            remap_operand_text_symbols(fallback, source, target);
        }
        MirOptionOp::Chain { base, link } => {
            remap_operand_text_symbols(base, source, target);
            remap_option_chain_text_symbols(link, source, target);
        }
        MirOptionOp::None => {}
    }
}

/// Translate field labels, index operands, and indirect call payloads in one chain link.
///
/// Variant definition identity is deliberately untouched. Invalid source symbols panic.
pub(super) fn remap_option_chain_text_symbols(
    link: &mut MirOptionChainLink,
    source: &Interner,
    target: &mut Interner,
) {
    match link {
        MirOptionChainLink::Index(operand) => remap_operand_text_symbols(operand, source, target),
        MirOptionChainLink::Call { callee, args } => {
            remap_callee_text_symbols(callee, source, target);
            for arg in args {
                remap_operand_text_symbols(arg, source, target);
            }
        }
        MirOptionChainLink::Field(field)
        | MirOptionChainLink::VariantField { variant: _, field } => {
            *field = remap_symbol(*field, source, target);
        }
    }
}

/// Translate string/ASCII contents and regex pattern/optional flags through identifier interning.
///
/// This currently applies NFKC to payloads as well as names; raw source literal bytes are not
/// guaranteed to survive unchanged. Numeric values, raw bytes, decimal big-integer digits,
/// function IDs, and shape IDs are not interner references and are untouched. Invalid source
/// symbols panic; absent regex flags remain absent and present empty flags remain present.
pub(super) fn remap_constant_text_symbols(
    constant: &mut MirConstant,
    source: &Interner,
    target: &mut Interner,
) {
    match constant {
        MirConstant::String(symbol) | MirConstant::Ascii(symbol) => {
            *symbol = remap_payload(*symbol, source, target);
        }
        MirConstant::Regex { pattern, flags } => {
            *pattern = remap_payload(*pattern, source, target);
            if let Some(flags) = flags {
                *flags = remap_payload(*flags, source, target);
            }
        }
        MirConstant::Int(_)
        | MirConstant::UInt(_)
        | MirConstant::Float(_)
        | MirConstant::Bool(_)
        | MirConstant::Nil
        | MirConstant::Unit
        | MirConstant::Bytes(_)
        | MirConstant::Function(_)
        // Digits carry no symbols.
        | MirConstant::Magnus(_)
        | MirConstant::Decimal { .. }
        | MirConstant::ShapeSize { shape: _, axis: _ }
        | MirConstant::Rational { .. } => {}
    }
}
