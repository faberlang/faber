//! Human-readable inspection of the MIR storage model.
//!
//! [`dump_program`] borrows a [`MirProgram`] and builds an owned string for developer commands
//! such as `faber mir` and regression assertions. It needs no interner, type arena, layout table,
//! or validation context: symbols and semantic/layout references remain numeric IDs in their
//! original namespaces. Their meaning still depends on the producer's matching companion tables.
//!
//! Rendering follows function, declaration, block, statement, argument, and field vector order;
//! it neither sorts IDs nor follows control-flow edges. Identical stored input renders identically,
//! but equivalent programs with reordered storage or renumbered IDs need not have equal dumps.
//! This is a lossy inspection view, not target code, a parser contract, or the FMIR wire format.
//! Source names, spans, parameter modes, async/generator posture, and shader stages are omitted,
//! along with some operation payloads. Dump equality is not semantic or artifact identity.
//! Functions with `is_arena = true` print with an `arena ` prefix before `function`.
//!
//! No validation or reference resolution occurs, so invalid MIR can still be inspected. Success
//! does not establish well-formedness or backend support; `crate::validate` owns those structural
//! checks, and consumers apply their own capability checks. This module only allocates text and
//! temporary strings/vectors: it emits no diagnostics, writes no files, and executes no intrinsics.
//! MIR nodes live in `crate::nodes` and storage traversal in `crate::visit`. For a dump after
//! lowering and validation, see `lower::dump_analyzed_unit` in `radix-mir-lower`. For source
//! inspection, see `radix-module`'s `services/inspect.rs`. FMIR codecs and wire
//! integrity checks belong to `radix-mir-fmir`, not this renderer.

use crate::MirGradientOp;
use crate::text::{push_fmt, push_line};
use crate::visit::MirVisitor;

// Prefixes distinguish ID namespaces without looking up declarations or assigning display IDs.
// Blocks, locals, and temps are function-local; computed value uses are scoped to their block.
const DUMP_FUNCTION_PREFIX: &str = "f";
const DUMP_BLOCK_PREFIX: &str = "bb";
const DUMP_LOCAL_PREFIX: &str = "_";
const DUMP_TEMP_PREFIX: &str = "%";
const DUMP_VALUE_PREFIX: &str = "v";
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirClosureEnvironmentId, MirCollectionOp, MirConstant, MirConversion,
    MirConversionFlavor, MirDeviceBlockOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKeyValueOperand, MirLocalId, MirNamedOperand, MirOperand, MirOptionChainLink, MirOptionOp,
    MirOptionUnwrapMode, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirProvider,
    MirProviderKind, MirRuntimeCall, MirStatement, MirStatementKind, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirUnOp, MirValue, MirValueId, MirValueKind,
};

/// Render a MIR program into deterministic, human-readable inspection text.
///
/// The caller supplies already-built MIR; no validation token or companion arenas are required.
/// The program is not mutated, references are not resolved, and malformed MIR produces text rather
/// than structured errors. Call `crate::validate_program` separately when a validated program is
/// required; dumping is not a substitute for that boundary.
///
/// Functions and their contents retain vector order, including unreachable blocks. An empty
/// program returns an empty string. Otherwise each function ends with a newline and successive
/// functions are separated by one blank line. Empty parameter/local/temporary sections are omitted.
/// No files are written and runtime calls are described, not executed.
///
/// IDs keep their stored numbers: `fN` names a program function; `bbN`, `_N`, and `%N` name a
/// function's blocks, locals, and temporaries; `vN` names a block-scoped computed value. Numeric
/// `sym#N`, `def#N`, `ty#N`, and `layout#N` references need the producer's companion tables to
/// interpret them. The dump supplies neither those tables nor a map back to source locations.
///
/// The view is incomplete: for example, value uses print `vN`, but assigned
/// computations do not print their defining `MirValueId`; byte constants expose only length and
/// regex constants omit flags. Equal text therefore does not prove equal MIR. The format is useful
/// for inspection and pinned output tests, not round-trip serialization or persistent identity.
/// Payloads are not generally escaped: a malformed `Magnus` constant can insert arbitrary text,
/// including newlines, rather than producing a diagnostic or preserving one operation per line.
#[must_use]
pub fn dump_program(program: &MirProgram) -> String {
    let mut dumper = MirDumper { out: String::new() };
    dumper.visit_program(program);
    dumper.out
}

/// Per-call text accumulator; all semantic decisions remain in the borrowed nodes.
///
/// The visitor's program walker supplies function order. Overrides below own complete lines and
/// recurse explicitly where needed, rather than letting default child walkers print a node twice.
struct MirDumper {
    /// Output collected so far; empty until the first function header is rendered.
    out: String,
}

impl MirVisitor for MirDumper {
    /// Render signature types, nonempty declaration sections, and blocks without resolving names.
    ///
    /// `error_ty == None` omits the alternate-exit suffix; this says nothing about backend support.
    /// Parameter modes, source identities, async/generator flags, and shader stage are deliberately
    /// outside this abbreviated signature. Default declaration hooks are bypassed because their
    /// text belongs in these sections.
    fn visit_function(&mut self, function: &MirFunction) {
        // The previous function already ends in a newline; one more creates a blank separator
        // without a leading blank line before the first function.
        if !self.out.is_empty() {
            self.out.push('\n');
        }

        let arena_prefix = if function.is_arena { "arena " } else { "" };
        let error_ty = function
            .error_ty
            .map(|error_ty| format!(" ⇥ {}", ty(error_ty)))
            .unwrap_or_default();
        push_line!(
            self.out,
            "{}function {} -> {}{} {{",
            arena_prefix,
            function_id(function.id),
            ty(function.return_ty),
            error_ty
        );
        if !function.params.is_empty() {
            self.out.push_str("  params:\n");
            for param in &function.params {
                push_line!(self.out, "    {}: {}", local_id(param.local), ty(param.ty));
            }
        }
        if !function.locals.is_empty() {
            self.out.push_str("  locals:\n");
            for local in &function.locals {
                let mutability = if local.mutable { "var" } else { "let" };
                push_line!(
                    self.out,
                    "    {} {}: {}",
                    mutability,
                    local_id(local.id),
                    ty(local.ty)
                );
            }
        }
        if !function.temps.is_empty() {
            self.out.push_str("  temps:\n");
            for temp in &function.temps {
                push_line!(self.out, "    {}: {}", temp_id(temp.id), ty(temp.ty));
            }
        }
        for block in &function.blocks {
            self.visit_block(block);
        }
        self.out.push_str("}\n");
    }

    /// Emit each stored block once, with its terminator after its statements.
    ///
    /// Successor IDs are printed as references, not visited, so loops cannot recurse through CFG
    /// edges and unreachable blocks remain visible for debugging producers.
    fn visit_block(&mut self, block: &MirBlock) {
        push_line!(self.out, "  {}:", block_id(block.id));
        for stmt in &block.statements {
            self.visit_stmt(stmt);
        }
        self.visit_terminator(&block.terminator);
    }

    /// Indent and terminate a statement description, omitting its source span.
    ///
    /// This does not sanitize embedded text; malformed literal payloads can occupy extra lines.
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        self.out.push_str("    ");
        self.out.push_str(&stmt_kind(&stmt.kind));
        self.out.push('\n');
    }

    /// Indent and terminate an exit/edge description without walking successor blocks.
    ///
    /// As with statements, embedded literal payloads are not escaped to enforce a single line.
    fn visit_terminator(&mut self, terminator: &MirTerminator) {
        self.out.push_str("    ");
        self.out.push_str(&terminator_kind(&terminator.kind));
        self.out.push('\n');
    }
}

/// Render a statement's explicit destination, computation, or call in operand storage order.
///
/// Destination-less calls still appear because discarding a result does not discard call effects.
fn stmt_kind(kind: &MirStatementKind) -> String {
    match kind {
        MirStatementKind::Assign { place, value } => {
            format!("{} = {}", place_fmt(place), value_fmt(value))
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            format!(
                "{}call {}({})",
                destination_prefix(destination.as_ref()),
                callee_fmt(callee),
                operands(args)
            )
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            format!(
                "{}runtime {}",
                destination_prefix(destination.as_ref()),
                runtime_call(call)
            )
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            format!(
                "{} = construct {}",
                place_fmt(destination),
                aggregate_fmt(aggregate)
            )
        }
    }
}

/// Describe control-flow edges and exit values without checking that targets or types are valid.
///
/// `Return(None)` has no operand; try-calls retain both continuations and the error destination.
/// Switch cases retain stored order.
fn terminator_kind(kind: &MirTerminatorKind) -> String {
    match kind {
        MirTerminatorKind::Return(Some(value)) => format!("return {}", operand(value)),
        MirTerminatorKind::Return(None) => "return".to_owned(),

        MirTerminatorKind::ReturnError(value) => format!("return_error {}", operand(value)),
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            ok_block,
            error_place,
            error_block,
        } => {
            format!(
                "{}try_call {}({}) ok {} error {} -> {}",
                destination_prefix(destination.as_ref()),
                callee_fmt(callee),
                operands(args),
                block_id(*ok_block),
                place_fmt(error_place),
                block_id(*error_block)
            )
        }
        MirTerminatorKind::Goto(target) => format!("goto {}", block_id(*target)),
        MirTerminatorKind::Branch {
            condition,
            then_block,
            else_block,
        } => {
            format!(
                "branch {} {} {}",
                operand(condition),
                block_id(*then_block),
                block_id(*else_block)
            )
        }
        MirTerminatorKind::Switch {
            value,
            cases,
            default,
        } => {
            let rendered_cases = cases
                .iter()
                .map(|case| format!("{}: {}", constant(&case.value), block_id(case.target)))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "switch {} [{}] default {}",
                operand(value),
                rendered_cases,
                block_id(*default)
            )
        }
        MirTerminatorKind::Unreachable => "unreachable".to_owned(),
    }
}

/// Prefix a result-producing call with its destination; `None` means no result is stored.
///
/// The empty prefix does not imply that the call returns unit or is free of effects.
fn destination_prefix(destination: Option<&MirPlace>) -> String {
    destination
        .map(|place| format!("{} = ", place_fmt(place)))
        .unwrap_or_default()
}

/// Render a computation and its result type, but not its defining value ID or source span.
///
/// Operand value references use `vN` elsewhere; this abbreviated assignment view is not a complete
/// definition/use listing and cannot reconstruct all `MirValue` fields.
fn value_fmt(value: &MirValue) -> String {
    match &value.kind {
        MirValueKind::Operand(operand_value) => {
            format!("{}: {}", operand(operand_value), ty(value.ty))
        }
        MirValueKind::Closure(closure) => format!(
            "closure {} env {} via {}: {}",
            function_id(closure.function),
            closure_env_id(closure.environment_id),
            operand(&closure.environment),
            ty(value.ty)
        ),
        MirValueKind::Unary { op, operand: inner } => {
            format!("{} {}: {}", unop(*op), operand(inner), ty(value.ty))
        }
        MirValueKind::Binary { op, lhs, rhs } => {
            format!(
                "{} {} {}: {}",
                operand(lhs),
                binop(*op),
                operand(rhs),
                ty(value.ty)
            )
        }
        MirValueKind::Option(op) => format!("option {}: {}", option_op(op), ty(value.ty)),
        MirValueKind::TensorExtent { tensor, axis } => {
            format!("extent {} axis {}: {}", operand(tensor), axis, ty(value.ty))
        }
    }
}

/// Describe an intrinsic, ordered arguments, and its declared return type without invoking it.
fn runtime_call(call: &MirRuntimeCall) -> String {
    format!(
        "{}({}) -> {}",
        intrinsic(&call.intrinsic),
        operands(&call.args),
        ty(call.return_ty)
    )
}

/// Retain aggregate kind, semantic/layout type identity, and the supplied field representation.
///
/// Struct/variant and closure-environment IDs stay explicit because field spelling alone cannot
/// identify the constructed nominal value or capture environment.
fn aggregate_fmt(aggregate: &MirAggregate) -> String {
    let kind = match aggregate.kind {
        MirAggregateKind::Tuple => "tuple".to_owned(),
        MirAggregateKind::Array => "array".to_owned(),
        MirAggregateKind::Record => "record".to_owned(),
        MirAggregateKind::ClosureEnvironment(id) => format!("closure_env {}", closure_env_id(id)),
        MirAggregateKind::SharedCell => "shared_cell".to_owned(),
        MirAggregateKind::Map => "map".to_owned(),
        MirAggregateKind::Set => "set".to_owned(),
        MirAggregateKind::Tensor => "tensor".to_owned(),
        MirAggregateKind::SparseTensor => "sparse_tensor".to_owned(),
        MirAggregateKind::Interval { inclusive } => if inclusive {
            "interval_inclusive"
        } else {
            "interval_exclusive"
        }
        .to_owned(),
        MirAggregateKind::Vector => "vector".to_owned(),
        MirAggregateKind::Matrix => "matrix".to_owned(),
        MirAggregateKind::Struct(def_id) => format!("struct def#{}", def_id.0),
        MirAggregateKind::EnumVariant(def_id) => format!("variant def#{}", def_id.0),
        MirAggregateKind::Pages => "pages".to_owned(),
        MirAggregateKind::Complex => "complex".to_owned(),
        MirAggregateKind::Point => "point".to_owned(),
    };
    format!(
        "{kind}: {} {}",
        ty(aggregate.ty),
        aggregate_fields(&aggregate.fields)
    )
}

/// Preserve ordered, named, and keyed field forms without sorting or resolving symbols.
///
/// Ordered fields use brackets; named/keyed fields use braces. Empty forms remain visible as `[]`
/// or `{}`, though the latter does not distinguish empty named from empty keyed fields.
fn aggregate_fields(fields: &MirAggregateFields) -> String {
    match fields {
        MirAggregateFields::Ordered(items) => {
            let rendered = items
                .iter()
                .map(aggregate_item)
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{rendered}]")
        }
        MirAggregateFields::Named(items) => {
            let rendered = items
                .iter()
                .map(named_operand)
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{rendered}}}")
        }
        MirAggregateFields::Keyed(items) => {
            let rendered = items
                .iter()
                .map(key_value_operand)
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{rendered}}}")
        }
    }
}

/// Mark spreads explicitly so an ordered aggregate does not look like ordinary element insertion.
fn aggregate_item(item: &MirAggregateItem) -> String {
    match item {
        MirAggregateItem::Operand(value) => operand(value),
        MirAggregateItem::Spread(value) => format!("...{}", operand(value)),
    }
}

/// Use the field's symbol ID rather than guessing a name from an unrelated interner.
fn named_operand(field: &MirNamedOperand) -> String {
    format!("sym#{}: {}", field.name.0, operand(&field.value))
}

/// Keep key and value operand roles distinct within a keyed aggregate entry.
fn key_value_operand(entry: &MirKeyValueOperand) -> String {
    format!("{} => {}", operand(&entry.key), operand(&entry.value))
}

/// Distinguish MIR function, semantic definition, closure environment, and operand callees.
///
/// Definition calls expose only the source definition ID; their type arguments are not printed.
fn callee_fmt(callee: &MirCallee) -> String {
    match callee {
        MirCallee::Function(id) => function_id(*id),
        MirCallee::Definition { source: def_id, .. } => format!("def#{}", def_id.0),
        MirCallee::Closure(closure) => format!(
            "closure {} env {} via {}",
            function_id(closure.function),
            closure_env_id(closure.environment_id),
            operand(&closure.environment)
        ),
        MirCallee::Value(value) => operand(value),
    }
}

/// Join operands in stored argument order; an empty slice contributes no argument text.
///
/// These are already-lowered operand references, not source expressions to evaluate. Formatting
/// their order does not itself establish how a producer sequenced the computations they read.
fn operands(args: &[MirOperand]) -> String {
    args.iter().map(operand).collect::<Vec<_>>().join(", ")
}

/// Retain storage/value/constant namespaces without looking up a declaration or evaluating a read.
fn operand(value: &MirOperand) -> String {
    match value {
        MirOperand::Place(place) => place_fmt(place),
        MirOperand::Temp(id) => temp_id(*id),
        MirOperand::Value(id) => value_id(*id),
        MirOperand::Constant(value) => constant(value),
    }
}

/// Extend a local/temp base with projections in their stored order.
///
/// Variant and capture projections keep nominal/environment IDs so equal field symbols do not
/// suggest equal storage. `Index` and `ProvenIndex` share a spelling: this view shows
/// the addressed location, not whether bounds safety was proven.
fn place_fmt(place: &MirPlace) -> String {
    let mut out = match place.base {
        MirPlaceBase::Local(id) => local_id(id),
        MirPlaceBase::Temp(id) => temp_id(id),
    };
    for projection in &place.projections {
        match projection {
            MirProjection::Field(field) => {
                push_fmt!(out, ".sym#{}", field.0);
            }
            MirProjection::VariantField { variant, field } => {
                push_fmt!(out, ".def#{}.sym#{}", variant.0, field.0);
            }
            MirProjection::ClosureCapture {
                environment,
                source,
            } => {
                push_fmt!(out, ".{}.def#{}", closure_env_id(*environment), source.0);
            }
            MirProjection::SharedCell => out.push_str(".cell"),
            MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                push_fmt!(out, "[{}]", operand(index));
            }
            MirProjection::VectorLane(index) => {
                push_fmt!(out, ".lane{index}");
            }
            MirProjection::MatrixCell { row, column } => {
                push_fmt!(out, ".cell{row}_{column}");
            }
            MirProjection::ComplexPart(part) => match part {
                crate::MirComplexPart::Real => out.push_str(".re"),
                crate::MirComplexPart::Imag => out.push_str(".im"),
            },
        }
    }
    out
}

/// Describe literal kind and immediate data without interner or shape-table access.
///
/// Text/ASCII/regex payloads are symbol IDs; regex flags are omitted. Byte strings expose length
/// only. Float debug formatting is inspection text, not a portable numeric serialization. For a
/// shape-size constant, `axis == None` is printed explicitly and denotes total element count.
/// `Magnus` digits are copied verbatim: their canonical-decimal invariant belongs to the producer,
/// not this renderer, so invalid digits or embedded whitespace are not rejected or escaped.
fn constant(value: &MirConstant) -> String {
    match value {
        MirConstant::Int(value) => format!("const signed {value}"),
        MirConstant::UInt(value) => format!("const uint {value}"),
        MirConstant::Float(value) => format!("const float {value:?}"),
        MirConstant::String(symbol) => format!("const string sym#{}", symbol.0),
        MirConstant::Ascii(symbol) => format!("const ascii sym#{}", symbol.0),
        MirConstant::Bool(value) => format!("const bool {value}"),
        MirConstant::Nil => "const nil".to_owned(),
        MirConstant::Unit => "const unit".to_owned(),
        MirConstant::Bytes(bytes) => format!("const octeti [{}]", bytes.len()),
        MirConstant::Regex { pattern, .. } => format!("const regex sym#{}", pattern.0),
        MirConstant::Function(id) => format!("const function {}", function_id(*id)),
        MirConstant::ShapeSize { shape, axis } => {
            format!("const shape_size shape#{} axis {axis:?}", shape.0)
        }
        MirConstant::Magnus(digits) => format!("const magnus {digits}"),
        MirConstant::Rational {
            numerator,
            denominator,
        } => format!("const rational {numerator}/{denominator}"),
        MirConstant::Decimal {
            carrier,
            bits,
            scale,
        } => format!("const decimal[{bits}, {scale}] {carrier}"),
    }
}

/// Map every intrinsic variant to inspection text and selected embedded metadata.
///
/// Exhaustive matching makes a new intrinsic require a rendering decision, not an execution
/// implementation here. Some rich payloads are summarized by counts or Rust debug text, so this
/// spelling table must not be treated as a stable runtime ABI or complete serialization.
fn intrinsic(value: &MirIntrinsic) -> String {
    match value {
        MirIntrinsic::Assert => "assert".to_owned(),
        MirIntrinsic::FormatString { template } => {
            format!("format_string template sym#{}", template.0)
        }
        MirIntrinsic::FormatValue { spec } => format!("format_value spec sym#{}", spec.0),
        MirIntrinsic::Convert(conversion) => conversion_intrinsic(conversion),
        MirIntrinsic::Collection(op) => format!("collection {}", collection_op(*op)),
        MirIntrinsic::TextBytesView => "text_bytes_view".to_owned(),
        MirIntrinsic::CharClassification(predicate) => format!("char_classification {predicate:?}"),
        MirIntrinsic::Atomic(op) => format!("atomic {}", op.spelling()),
        MirIntrinsic::Panic => "panic".to_owned(),
        MirIntrinsic::Abort => "abort".to_owned(),
        MirIntrinsic::Complex(op) => op.name().to_owned(),
        MirIntrinsic::WordBit(op) => format!("word_bit {}", op.name()),
        MirIntrinsic::ShapedCompare(compare) => format!(
            "shaped_compare {} {} {}",
            compare.op.name(),
            compare.family.name(),
            compare.broadcast.name()
        ),
        MirIntrinsic::Provider(provider) => provider_intrinsic(provider),
        MirIntrinsic::ChannelOpen => "sermo_open".to_owned(),
        MirIntrinsic::ChannelSetOpener => "sermo_set_opener".to_owned(),
        MirIntrinsic::Channel(op) => format!("sermo_{}", op.spelling()),

        MirIntrinsic::ReadAll => "read_all".to_owned(),
        MirIntrinsic::Suspend => "cede".to_owned(),
        MirIntrinsic::EligibilityScope(op) => match op {
            crate::MirEligibilityScopeOp::Enter => "eligibility_scope enter".to_owned(),
            crate::MirEligibilityScopeOp::Exit => "eligibility_scope exit".to_owned(),
        },
        MirIntrinsic::DeviceBlock(op) => device_block_spelling(*op),
        MirIntrinsic::GpuBuiltin(builtin) => format!("gpu_builtin {}", builtin.spelling()),
        MirIntrinsic::CursorStream(cursor) if cursor.stepped => {
            format!("cursor_stream stepped def#{}", cursor.callee.0)
        }
        MirIntrinsic::CursorStream(cursor) => format!("cursor_stream def#{}", cursor.callee.0),
        MirIntrinsic::Gradient(op) => format!("gradient_{}_op", gradient_op(*op)),
        MirIntrinsic::TypeCheck(op) => format!(
            "type_check positive={} type#{}",
            op.positive,
            op.ty.semantic_id().0
        ),
        MirIntrinsic::TensorShapeCheck(check) => {
            format!("tensor_shape_check relations={}", check.relations.len())
        }
        MirIntrinsic::ScaledContraction(contract) => format!("scaled_contraction {contract:?}"),
        MirIntrinsic::RoutedContraction(contract) => format!("routed_contraction {contract:?}"),
        MirIntrinsic::TensorShapeSize(expression) => {
            format!("tensor_shape_size {expression:?}")
        }
        MirIntrinsic::HostLaneLaunch(launch) => format!(
            "host_lane_launch body=@{} captures={:?} min_parallel_lanes={}",
            launch.body.0, launch.captures, launch.min_parallel_lanes
        ),
        MirIntrinsic::TensorEdgePolicy(policy) => format!("tensor_limes {}", edge_policy(policy)),
        // Optional metadata is abbreviated, not a round-trip encoding: an absent term-binder name
        // is rendered as 0, indistinguishable from symbol ID 0. The captured flat term body and
        // binder/result locals are omitted; the scan below uses 0 axes for absent grouping.
        MirIntrinsic::ThreadReduce(op) => format!(
            "filum_reduce op={} form={} lane_width={} term_binder={} coordinates={}{}{}{}",
            op.op.name(),
            op.form.name(),
            op.lane_width,
            op.term_binder_name.map_or(0, |s| s.0),
            op.coordinates.len(),
            op.term_captures
                .map_or_else(String::new, |captures| format!(
                    " term_fn_captures={captures}"
                )),
            op.group.as_ref().map_or_else(String::new, |group| format!(
                " group_shape={:?} group_key_captures={:?}",
                group.dimensions,
                group
                    .keys
                    .iter()
                    .map(|key| key.captures)
                    .collect::<Vec<_>>()
            )),
            op.virtual_domain
                .as_ref()
                .and_then(|domain| domain.integer_factor_plan.as_ref())
                .map_or_else(String::new, |plan| format!(
                    " factor_plan(op={} extents={:?} cell=i{} acc=i{} cells={} bytes={})",
                    plan.op.name(),
                    plan.ordered_extents,
                    plan.table_cell_width.bits(),
                    plan.accumulator_width.bits(),
                    plan.scratch.logical_cell_count,
                    plan.scratch.padded_total_bytes,
                ))
        ),
        MirIntrinsic::Scan(op) => format!(
            "scan op={} total={:?} reverse={} rank={} term_ty={} result_ty={} term_captures={} group_axes={}",
            op.op.name(),
            op.total,
            op.reverse,
            op.rank,
            op.term_ty.semantic_id().0,
            op.result_element_ty.semantic_id().0,
            op.term_captures,
            op.group.as_ref().map_or(0, |group| group.axes.len())
        ),
        MirIntrinsic::Duplicate => "duplicate".to_owned(),
        MirIntrinsic::Pow => "pow".to_owned(),
        MirIntrinsic::TensorLift(op) => format!("tensor_lift {}", op.name()),
        MirIntrinsic::VectorOp(op) => format!("vector_op {}", op.name()),
        MirIntrinsic::TensorPermute(payload) => format!("tensor_permute {payload:?}"),
    }
}

/// Identify builtin policies or a custom policy's definition, remap, and optional transform.
///
/// A missing custom transform prints `none`; no policy or function is executed to form the text.
fn edge_policy(policy: &crate::MirEdgePolicy) -> String {
    match policy {
        crate::MirEdgePolicy::Builtin(crate::MirBuiltinEdgePolicy::Clamp) => "clamp".to_owned(),
        crate::MirEdgePolicy::Builtin(crate::MirBuiltinEdgePolicy::Reflect) => "reflect".to_owned(),
        crate::MirEdgePolicy::Builtin(crate::MirBuiltinEdgePolicy::Wrap) => "wrap".to_owned(),
        crate::MirEdgePolicy::Custom {
            policy_def,
            remap,
            transform,
        } => format!(
            "custom def#{} remap {} transform {}",
            policy_def.0,
            function_id(*remap),
            transform.map_or_else(|| "none".to_owned(), function_id),
        ),
    }
}

/// Select the gradient-state action label used inside a runtime intrinsic description.
fn gradient_op(op: MirGradientOp) -> &'static str {
    match op {
        MirGradientOp::Create => "create",
        MirGradientOp::Accumulate => "accumulate",
        MirGradientOp::Read => "read",
        MirGradientOp::Zero => "zero",
    }
}

/// Expose option construction, tests, unwrap posture, and explicit fallback/chain operands.
///
/// A coalesce fallback is rendered as supplied; this function neither evaluates it nor infers its
/// eagerness from the text. `MirOptionOp::None` is an option operation, not a missing dump field.
fn option_op(op: &MirOptionOp) -> String {
    match op {
        MirOptionOp::None => "none".to_owned(),
        MirOptionOp::Some(value) => format!("some({})", operand(value)),
        MirOptionOp::IsNil(value) => format!("is_nil({})", operand(value)),
        MirOptionOp::IsNotNil(value) => format!("is_not_nil({})", operand(value)),
        MirOptionOp::Unwrap { value, mode } => {
            format!("unwrap_{}({})", option_unwrap_mode(*mode), operand(value))
        }
        MirOptionOp::Coalesce { value, fallback } => {
            format!("coalesce({}, {})", operand(value), operand(fallback))
        }
        MirOptionOp::Chain { base, link } => {
            format!("chain({}, {})", operand(base), option_chain_link(link))
        }
    }
}

/// Distinguish checked assertions from assumed-valid unwraps without validating either claim.
fn option_unwrap_mode(mode: MirOptionUnwrapMode) -> &'static str {
    match mode {
        MirOptionUnwrapMode::Assert => "assert",
        MirOptionUnwrapMode::Assume => "assume",
    }
}

/// Describe the field, variant field, index, or call performed by an option-chain link.
fn option_chain_link(link: &MirOptionChainLink) -> String {
    match link {
        MirOptionChainLink::Field(field) => format!(".sym#{}", field.0),
        MirOptionChainLink::VariantField { variant, field } => {
            format!(".def#{}.sym#{}", variant.0, field.0)
        }
        MirOptionChainLink::Index(index) => format!("[{}]", operand(index)),
        MirOptionChainLink::Call { callee, args } => {
            format!("call {}({})", callee_fmt(callee), operands(args))
        }
    }
}

/// Retain the MIR diagnostic operation's label rather than choosing localized output text.
/// Retain conversion flavor, source/target types, hints, recovery operand, and struct defaults.
///
/// Empty hint/default lists and `recovery == None` omit their suffixes. Supplied hints/defaults
/// retain vector order, including the order of fields within each nominal default record.
/// The implicit-store site is omitted, so equal conversion text does not prove equal trap context
/// or distinguish an explicit conversion from a store carrying otherwise identical metadata.
fn conversion_intrinsic(conversion: &MirConversion) -> String {
    let params = if conversion.params.is_empty() {
        String::new()
    } else {
        format!(
            " hints [{}]",
            conversion
                .params
                .iter()
                .map(|symbol| format!("sym#{}", symbol.0))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let recovery = conversion
        .recovery
        .as_ref()
        .map(|value| format!(" recovery {}", operand(value)))
        .unwrap_or_default();
    let defaults = if conversion.struct_defaults.is_empty() {
        String::new()
    } else {
        format!(
            " defaults [{}]",
            conversion
                .struct_defaults
                .iter()
                .map(|defaults| {
                    let fields = defaults
                        .fields
                        .iter()
                        .map(|field| format!("sym#{}={}", field.name.0, operand(&field.value)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("def#{} {{{}}}", defaults.def_id.0, fields)
                })
                .collect::<Vec<_>>()
                .join("; ")
        )
    };
    format!(
        "convert {} {} -> {}{}{}{}",
        conversion_flavor(conversion.flavor),
        ty(conversion.source_ty),
        ty(conversion.target_ty),
        params,
        recovery,
        defaults
    )
}

/// Distinguish cast, runtime, and proven conversion paths without rechecking their legality.
fn conversion_flavor(flavor: MirConversionFlavor) -> &'static str {
    match flavor {
        MirConversionFlavor::Cast => "cast",
        MirConversionFlavor::Runtime => "runtime",
        MirConversionFlavor::Proven => "proven",
        MirConversionFlavor::Shaped => "shaped",
    }
}

/// Give math primitives tensor-specific labels so elementwise and scalar calls stay distinct.
fn tensor_math_dump_name(function: radix_types::MirMathFunction) -> &'static str {
    use radix_types::MirMathFunction;
    match function {
        MirMathFunction::Abs => "tensor_math_abs",
        MirMathFunction::Sqrt => "tensor_math_sqrt",
        MirMathFunction::Cbrt => "tensor_math_cbrt",
        MirMathFunction::Exp => "tensor_math_exp",
        MirMathFunction::Ln => "tensor_math_ln",
        MirMathFunction::Log10 => "tensor_math_log10",
        MirMathFunction::Sin => "tensor_math_sin",
        MirMathFunction::Cos => "tensor_math_cos",
        MirMathFunction::Tan => "tensor_math_tan",
        MirMathFunction::Asin => "tensor_math_asin",
        MirMathFunction::Acos => "tensor_math_acos",
        MirMathFunction::Atan => "tensor_math_atan",
        MirMathFunction::Sinh => "tensor_math_sinh",
        MirMathFunction::Cosh => "tensor_math_cosh",
        MirMathFunction::Tanh => "tensor_math_tanh",
        MirMathFunction::Asinh => "tensor_math_asinh",
        MirMathFunction::Acosh => "tensor_math_acosh",
        MirMathFunction::Atanh => "tensor_math_atanh",
        MirMathFunction::Exp2 => "tensor_math_exp2",
        MirMathFunction::Log2 => "tensor_math_log2",
        MirMathFunction::Expm1 => "tensor_math_expm1",
        MirMathFunction::Log1p => "tensor_math_log1p",
        MirMathFunction::Rsqrt => "tensor_math_rsqrt",
        MirMathFunction::Sign => "tensor_math_sign",
        MirMathFunction::Floor => "tensor_math_floor",
        MirMathFunction::Ceiling => "tensor_math_ceiling",
        MirMathFunction::Round => "tensor_math_round",
        MirMathFunction::Truncate => "tensor_math_truncate",
    }
}

/// Give the same math primitive set scalar-specific labels, independent of tensor spellings.
fn scalar_math_dump_name(function: radix_types::MirMathFunction) -> &'static str {
    use radix_types::MirMathFunction;
    match function {
        MirMathFunction::Abs => "scalar_math_abs",
        MirMathFunction::Sqrt => "scalar_math_sqrt",
        MirMathFunction::Cbrt => "scalar_math_cbrt",
        MirMathFunction::Exp => "scalar_math_exp",
        MirMathFunction::Ln => "scalar_math_ln",
        MirMathFunction::Log10 => "scalar_math_log10",
        MirMathFunction::Sin => "scalar_math_sin",
        MirMathFunction::Cos => "scalar_math_cos",
        MirMathFunction::Tan => "scalar_math_tan",
        MirMathFunction::Asin => "scalar_math_asin",
        MirMathFunction::Acos => "scalar_math_acos",
        MirMathFunction::Atan => "scalar_math_atan",
        MirMathFunction::Sinh => "scalar_math_sinh",
        MirMathFunction::Cosh => "scalar_math_cosh",
        MirMathFunction::Tanh => "scalar_math_tanh",
        MirMathFunction::Asinh => "scalar_math_asinh",
        MirMathFunction::Acosh => "scalar_math_acosh",
        MirMathFunction::Atanh => "scalar_math_atanh",
        MirMathFunction::Exp2 => "scalar_math_exp2",
        MirMathFunction::Log2 => "scalar_math_log2",
        MirMathFunction::Expm1 => "scalar_math_expm1",
        MirMathFunction::Log1p => "scalar_math_log1p",
        MirMathFunction::Rsqrt => "scalar_math_rsqrt",
        MirMathFunction::Sign => "scalar_math_sign",
        MirMathFunction::Floor => "scalar_math_floor",
        MirMathFunction::Ceiling => "scalar_math_ceiling",
        MirMathFunction::Round => "scalar_math_round",
        MirMathFunction::Truncate => "scalar_math_truncate",
    }
}

/// Label the binary tensor math lifts, keeping the `<family>_<function>` spelling.
fn tensor_math2_dump_name(function: radix_types::MirBinaryMathFunction) -> &'static str {
    use radix_types::MirBinaryMathFunction;
    match function {
        MirBinaryMathFunction::Atan2 => "tensor_math2_atan2",
        MirBinaryMathFunction::Hypot => "tensor_math2_hypot",
    }
}

/// Name each collection operation explicitly, delegating parameterized math to its own labels.
///
/// These are current inspection spellings, including mixed hyphens/underscores, not locale surface
/// names. Keep the match exhaustive so new operations cannot disappear behind a fallback label.
pub(crate) fn collection_op(op: MirCollectionOp) -> &'static str {
    match op {
        MirCollectionOp::ArrayAdd => "array_add",
        MirCollectionOp::ArraySub => "array_sub",
        MirCollectionOp::ArrayMul => "array_mul",
        MirCollectionOp::ArrayDiv => "array_div",
        MirCollectionOp::ArrayMod => "array_mod",
        MirCollectionOp::ArrayTrueDiv => "array_true_div",
        MirCollectionOp::ArrayNeg => "array_neg",
        MirCollectionOp::ArrayLt => "array_lt",
        MirCollectionOp::ArrayGt => "array_gt",
        MirCollectionOp::ArrayLtEq => "array_lt_eq",
        MirCollectionOp::ArrayGtEq => "array_gt_eq",
        MirCollectionOp::ArrayValueEq => "array_value_eq",
        MirCollectionOp::ArrayValueNotEq => "array_value_not_eq",
        MirCollectionOp::ArrayAnd => "array_and",
        MirCollectionOp::ArrayOr => "array_or",
        MirCollectionOp::ArrayNot => "array_not",
        MirCollectionOp::Append => "append",
        MirCollectionOp::AppendImmutable => "append_immutable",
        MirCollectionOp::Put => "put",
        MirCollectionOp::Delete => "delete",
        MirCollectionOp::Index => "index",
        MirCollectionOp::IsEmpty => "is_empty",
        MirCollectionOp::Length => "length",
        MirCollectionOp::Contains => "contains",
        MirCollectionOp::Find => "find",
        MirCollectionOp::First => "first",
        MirCollectionOp::Last => "last",
        MirCollectionOp::RemoveFirst => "remove_first",
        MirCollectionOp::RemoveLast => "remove_last",
        MirCollectionOp::Reverse => "reverse",
        MirCollectionOp::ReverseInPlace => "reverse_in_place",
        MirCollectionOp::Sort => "sort",
        MirCollectionOp::SortByKeys => "sort_by_keys",
        MirCollectionOp::Compare => "compare",
        MirCollectionOp::Union => "union",
        MirCollectionOp::Intersection => "intersection",
        MirCollectionOp::Difference => "difference",
        MirCollectionOp::SymmetricDifference => "symmetric_difference",
        MirCollectionOp::IsSubset => "is_subset",
        MirCollectionOp::IsSuperset => "is_superset",
        MirCollectionOp::IsStrictSubset => "is_strict_subset",
        MirCollectionOp::IsStrictSuperset => "is_strict_superset",
        MirCollectionOp::Slice => "slice",
        MirCollectionOp::SliceFrom => "slice_from",
        MirCollectionOp::TextSliceBytes => "text_slice_bytes",
        MirCollectionOp::TextByteLen => "text_byte_len",
        MirCollectionOp::ByteView => "byte_view",
        MirCollectionOp::ByteViewChecked => "byte_view_checked",
        MirCollectionOp::Take => "take",
        MirCollectionOp::TakeLast => "take_last",
        MirCollectionOp::DropFirst => "drop_first",
        MirCollectionOp::StartsWith => "starts_with",
        MirCollectionOp::EndsWith => "ends_with",
        MirCollectionOp::Uppercase => "uppercase",
        MirCollectionOp::Lowercase => "lowercase",
        MirCollectionOp::Trim => "trim",
        MirCollectionOp::Split => "split",
        MirCollectionOp::Join => "join",
        MirCollectionOp::Replace => "replace",
        MirCollectionOp::Absolute => "absolute",
        MirCollectionOp::Signum => "signum",
        MirCollectionOp::Minimum => "minimum",
        MirCollectionOp::Maximum => "maximum",
        MirCollectionOp::Approximate => "approximate",
        MirCollectionOp::SinCos => "sincos",
        MirCollectionOp::Atan2 => "atan2",
        MirCollectionOp::Hypot => "hypot",
        MirCollectionOp::Sum => "sum",
        MirCollectionOp::ArgMax => "argmax",
        MirCollectionOp::ArgMin => "argmin",
        MirCollectionOp::TensorSumAxis => "tensor_sum_axis",
        MirCollectionOp::TensorLogSumExp => "tensor_logsumexp",
        MirCollectionOp::TensorLogSumExpVjp => "tensor_logsumexp_vjp",
        MirCollectionOp::Round => "round",
        MirCollectionOp::Floor => "floor",
        MirCollectionOp::Ceiling => "ceiling",
        MirCollectionOp::Truncate => "truncate",
        MirCollectionOp::TensorShape => "tensor_shape",
        MirCollectionOp::TensorReshape => "tensor_reshape",
        MirCollectionOp::TensorGet => "tensor_get",
        MirCollectionOp::TensorSet => "tensor_set",
        MirCollectionOp::TensorFill => "tensor_fill",
        MirCollectionOp::TensorCreate => "tensor_create",
        MirCollectionOp::TensorFromFlat => "tensor_from_flat",
        MirCollectionOp::TensorFlatten => "tensor_flatten",
        MirCollectionOp::TensorMaterialize => "tensor_materialize",
        MirCollectionOp::TensorSlice => "tensor_slice",
        MirCollectionOp::TensorSliceNd => "tensor_slice_nd",
        MirCollectionOp::TensorConcat => "tensor_concat",
        MirCollectionOp::TensorSliceAxis => "tensor_slice_axis",
        MirCollectionOp::AppendEncodedBytes { big: true } => "append_encoded_bytes_be",
        MirCollectionOp::AppendEncodedBytes { big: false } => "append_encoded_bytes_le",
        MirCollectionOp::TensorRank => "tensor_rank",
        MirCollectionOp::TensorNorm => "tensor_norm",
        MirCollectionOp::TensorExpand => "tensor_expand",
        MirCollectionOp::TensorShift => "tensor_shift",
        MirCollectionOp::TensorCopyInto => "tensor_copy_into",
        MirCollectionOp::TensorAdd => "tensor_add",
        MirCollectionOp::TensorSub => "tensor_sub",
        MirCollectionOp::TensorMul => "tensor_mul",
        MirCollectionOp::TensorMatMul => "tensor_matmul",
        MirCollectionOp::TensorMean => "tensor_mean",
        MirCollectionOp::TensorMax => "tensor_max",
        MirCollectionOp::TensorMin => "tensor_min",
        MirCollectionOp::TensorLayerNorm => "tensor-layernorm",
        MirCollectionOp::TensorRmsNorm => "tensor-rms-norm",
        MirCollectionOp::TensorRope => "tensor-rope",
        MirCollectionOp::TensorRopeHalf => "tensor-rope-half",
        MirCollectionOp::TensorGather => "tensor-gather",
        MirCollectionOp::TensorIndexedGather => "tensor-indexed-gather",
        MirCollectionOp::TensorIndexedScatter => "tensor-indexed-scatter",
        MirCollectionOp::TensorScatterAdd => "tensor-scatter-add",
        MirCollectionOp::TensorCausalMaskedSoftmax => "tensor-causal-masked-softmax",
        MirCollectionOp::TensorQuantizedMatMul => "tensor-quantized-matmul",
        MirCollectionOp::TensorGroupedMatMul => "tensor-grouped-matmul",
        MirCollectionOp::TensorBatchedAttention => "tensor-batched-attention",
        MirCollectionOp::TensorSsmConv1d => "tensor-ssm-conv1d",
        MirCollectionOp::TensorSsmScan => "tensor-ssm-scan",
        MirCollectionOp::TensorSliceView => "tensor_slice_view",
        MirCollectionOp::TensorSliceVectorLoad => "tensor_slice_vector_load",
        MirCollectionOp::TensorSliceVectorStore => "tensor_slice_vector_store",
        MirCollectionOp::TensorTopk => "tensor-topk",
        MirCollectionOp::TensorDiv => "tensor_div",
        MirCollectionOp::TensorNeg => "tensor_neg",
        MirCollectionOp::TensorMath(function) => tensor_math_dump_name(function),
        MirCollectionOp::TensorMath2(function) => tensor_math2_dump_name(function),
        MirCollectionOp::ScalarMath(function) => scalar_math_dump_name(function),
        MirCollectionOp::TensorGelu => "tensor_gelu",
        MirCollectionOp::TensorRelu => "tensor_relu",
        MirCollectionOp::TensorSoftmax => "softmax",
        MirCollectionOp::TensorCruxEntropia => "tensor_crux_entropia",
        MirCollectionOp::TensorCruxEntropiaInteger => "tensor_crux_entropia_integer",
        MirCollectionOp::TensorCruxEntropiaIntegerVjp => "tensor_crux_entropia_integer_vjp",
        MirCollectionOp::TensorTranspose => "tensor_transpose",
        MirCollectionOp::SparseNonzeroCount => "sparse_nonzero_count",
        MirCollectionOp::SparseDensify => "sparse_densify",
        MirCollectionOp::SparseGet => "sparse_get",
        MirCollectionOp::SparseSet => "sparse_set",
        MirCollectionOp::IntervalIntersect => "interval_intersect",
        MirCollectionOp::IntervalUnion => "interval_union",
        MirCollectionOp::IntervalLength => "interval_length",
        MirCollectionOp::IntervalContains => "interval_contains",
        MirCollectionOp::IntervalClamp => "interval_clamp",
        MirCollectionOp::IntervalMaterialize => "interval_materialize",
        MirCollectionOp::Keys => "keys",
        MirCollectionOp::Values => "values",
        MirCollectionOp::RegexMatches => "regex_matches",
        MirCollectionOp::RegexFind => "regex_find",
        MirCollectionOp::RegexFindAll => "regex_find_all",
        MirCollectionOp::RegexSplit => "regex_split",
        MirCollectionOp::RegexReplace => "regex_replace",
        MirCollectionOp::TextEscape => "text_escape",
        MirCollectionOp::RegexReplaceEach => "regex_replace_each",
        MirCollectionOp::MatchText => "match_text",
        MirCollectionOp::MatchStart => "match_start",
        MirCollectionOp::MatchEnd => "match_end",
        MirCollectionOp::MatchGroup => "match_group",
        MirCollectionOp::MatchNamed => "match_named",
        MirCollectionOp::CordCursor => "cord_cursor",
        MirCollectionOp::Ldexp => "ldexp",
        MirCollectionOp::TensorLdexp => "tensor_ldexp",
        MirCollectionOp::Fma => "fma",
        MirCollectionOp::TensorFma => "tensor_fma",
        MirCollectionOp::Argsort => "argsort",
        MirCollectionOp::TopK => "topk",
        MirCollectionOp::HeapPush => "heap_push",
        MirCollectionOp::HeapPop => "heap_pop",
        MirCollectionOp::HeapPeek => "heap_peek",
        MirCollectionOp::HeapIsFull => "heap_is_full",
    }
}

/// Render kernel providers by module name, and package providers by symbol-ID path.
///
/// Empty package module paths omit the separator. Kernel providers take their module from the kind
/// payload and do not print the package module vector; neither form resolves a provider or host.
fn provider_intrinsic(provider: &MirProvider) -> String {
    match provider.kind {
        MirProviderKind::Package => {}
        MirProviderKind::Kernel(module) => {
            return format!("kernel {}::sym#{}", module.name(), provider.name.0);
        }
    }
    let module = provider
        .module
        .iter()
        .map(|symbol| format!("sym#{}", symbol.0))
        .collect::<Vec<_>>()
        .join("/");
    if module.is_empty() {
        format!("provider sym#{}", provider.name.0)
    } else {
        format!("provider {module}::sym#{}", provider.name.0)
    }
}

/// Use familiar operator tokens where unambiguous, retaining words for logical/coalesce operators.
fn binop(op: MirBinOp) -> &'static str {
    match op {
        MirBinOp::Add => "+",
        MirBinOp::Sub => "-",
        MirBinOp::Mul => "*",
        MirBinOp::Div => "/",
        MirBinOp::Mod => "%",
        MirBinOp::DivWord(_) => "/word",
        MirBinOp::ModWord(_) => "%word",
        MirBinOp::Eq => "==",
        MirBinOp::NotEq => "!=",
        MirBinOp::Lt => "<",
        MirBinOp::Gt => ">",
        MirBinOp::LtEq => "<=",
        MirBinOp::GtEq => ">=",
        MirBinOp::And => "and",
        MirBinOp::Or => "or",
        MirBinOp::Coalesce => "coalesce",
        MirBinOp::BitAnd => "&",
        MirBinOp::BitOr => "|",
        MirBinOp::BitXor => "^",
        MirBinOp::Shl => "<<",
        MirBinOp::Shr => ">>",
    }
}

/// Select unary operation labels without inferring scalar width or target instructions.
fn unop(op: MirUnOp) -> &'static str {
    match op {
        MirUnOp::Neg => "neg",
        MirUnOp::Not => "not",
        MirUnOp::BitNot => "bit_not",
        MirUnOp::IsNil => "is_nil",
        MirUnOp::IsNotNil => "is_not_nil",
        MirUnOp::Sqrt => "sqrt",
        MirUnOp::Relu => "relu",
        MirUnOp::Gelu => "gelu",
        MirUnOp::Tanh => "tanh",
        MirUnOp::Exp => "exp",
        MirUnOp::Log => "log",
        MirUnOp::F16Round => "f16-round",
    }
}

/// Always print semantic type identity; append a layout ID only when one is present.
///
/// `None` means this MIR type carries no layout handle, not that this renderer should infer one.
/// Neither handle is dereferenced or checked against an arena.
fn ty(value: MirType) -> String {
    match value.layout_id() {
        Some(layout) => format!("ty#{} layout#{}", value.semantic_id().0, layout.0),
        None => format!("ty#{}", value.semantic_id().0),
    }
}

/// Render a program-local function ID, preserving its number rather than its storage position.
fn function_id(id: MirFunctionId) -> String {
    format!("{DUMP_FUNCTION_PREFIX}{}", id.0)
}

/// Render a closure-environment ID without consulting environment layout metadata.
fn closure_env_id(id: MirClosureEnvironmentId) -> String {
    format!("env{}", id.0)
}

/// Render a function-local block ID, including sparse or unresolved target references.
fn block_id(id: MirBlockId) -> String {
    format!("{DUMP_BLOCK_PREFIX}{}", id.0)
}

/// Render a function-local addressable local slot without its optional source name.
fn local_id(id: MirLocalId) -> String {
    format!("{DUMP_LOCAL_PREFIX}{}", id.0)
}

/// Render a function-local temporary slot distinctly from locals and computed value IDs.
fn temp_id(id: MirTempId) -> String {
    format!("{DUMP_TEMP_PREFIX}{}", id.0)
}

/// Render a computed value reference; this spelling does not prove same-block availability.
fn value_id(id: MirValueId) -> String {
    format!("{DUMP_VALUE_PREFIX}{}", id.0)
}

/// Preserve device-block enter/exit/delivery posture without performing synchronization.
///
/// Enter handlers use the current `bN` spelling, distinct from ordinary CFG targets' `bbN`.
fn device_block_spelling(op: MirDeviceBlockOp) -> String {
    match op {
        MirDeviceBlockOp::Enter { omnia, handler } => {
            format!(
                "device_block_enter {} handler=b{}",
                if omnia { "omnia" } else { "plain" },
                handler.0
            )
        }
        MirDeviceBlockOp::Exit { error_edge } => {
            format!(
                "device_block_exit{}",
                if error_edge { " error" } else { "" }
            )
        }
        MirDeviceBlockOp::Deliver { sync } => {
            format!("device_deliver{}", if sync { " sync" } else { "" })
        }
    }
}
