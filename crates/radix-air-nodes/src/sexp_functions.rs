//! Schema-1 AIR `(functions …)` section codec.
//!
//! Round-trips [`AirFunction`] signatures, binding order, nested `block` /
//! `if` / `match` control flow, patterns, and block results. Composes with
//! [`crate::sexp::expr`] for leaf / aggregate / call / tensor payloads and
//! with [`crate::sexp::origins`] for `(origin oN)` role recovery.
//!
//! Full document integrate (assembling types + origins + functions +
//! companions into one validated program) is owned by a later slice.

use handroll::FxHashMap;
use handroll::FxHashSet;
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Interner, Span, Symbol};
use radix_sexp::sexp::Sexp;
use radix_types::TypeId;

use crate::nodes::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirMatchArm, AirOriginRole,
    AirParam, AirPattern, AirProgram, AirTensorOp, AirValueId,
};
use crate::sexp::expr::{
    ExprCodecError, decode_expr, decode_literal, encode_expr, encode_literal,
    validate_tensor_op_arity,
};
use crate::sexp::origins::AirOriginEntry;
use crate::sexp::required_fields;

/// Failure while encoding, decoding, or validating the functions section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FunctionCodecError {
    /// A function entry is not a nonempty list headed by `fn`.
    InvalidEntry {
        /// Zero-based index in the section body.
        index: usize,
    },
    /// Handle spelling is not the expected prefix plus a decimal index.
    InvalidHandle {
        /// Offending atom text.
        name: String,
    },
    /// Function handles are not dense ascending `f0..fN-1`.
    HandleGap {
        /// Expected handle index.
        expected: u32,
        /// Found handle index.
        found: u32,
    },
    /// Duplicate `fN` in the section.
    DuplicateHandle {
        /// Duplicated handle index.
        index: u32,
    },
    /// Payload shape or vocabulary is not a schema-1 admitted form.
    Malformed {
        /// Short reason.
        detail: String,
    },
    /// A value, origin, type, or callee reference does not resolve in scope.
    DanglingReference {
        /// Short reason naming the dangling handle kind.
        detail: String,
    },
    /// Nested expression codec reported a failure.
    Expr(ExprCodecError),
}

impl std::fmt::Display for FunctionCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEntry { index } => {
                write!(f, "invalid AIR functions entry at index {index}")
            }
            Self::InvalidHandle { name } => write!(f, "invalid AIR function handle {name}"),
            Self::HandleGap { expected, found } => {
                write!(
                    f,
                    "AIR function handle gap: expected f{expected}, found f{found}"
                )
            }
            Self::DuplicateHandle { index } => {
                write!(f, "duplicate AIR function handle f{index}")
            }
            Self::Malformed { detail } => write!(f, "malformed AIR function: {detail}"),
            Self::DanglingReference { detail } => {
                write!(f, "dangling AIR function reference: {detail}")
            }
            Self::Expr(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for FunctionCodecError {}

impl From<ExprCodecError> for FunctionCodecError {
    fn from(error: ExprCodecError) -> Self {
        Self::Expr(error)
    }
}

fn malformed(detail: impl Into<String>) -> FunctionCodecError {
    FunctionCodecError::Malformed {
        detail: detail.into(),
    }
}

fn dangling(detail: impl Into<String>) -> FunctionCodecError {
    FunctionCodecError::DanglingReference {
        detail: detail.into(),
    }
}

/// Lookup from `(def, span, role)` to dense `oN` for function/binding emit.
#[derive(Debug, Clone)]
struct OriginLookup {
    index: FxHashMap<(u32, u32, u32, AirOriginRole), u32>,
}

impl OriginLookup {
    fn from_entries(entries: &[AirOriginEntry]) -> Result<Self, FunctionCodecError> {
        let mut index = FxHashMap::default();
        for (i, entry) in entries.iter().enumerate() {
            let handle =
                u32::try_from(i).map_err(|_| malformed("origin table exceeds u32 handle space"))?;
            let key = (entry.def.0, entry.span.start, entry.span.end, entry.role);
            index.entry(key).or_insert(handle);
        }
        Ok(Self { index })
    }

    fn handle_for(
        &self,
        def: DefId,
        span: Span,
        role: AirOriginRole,
    ) -> Result<u32, FunctionCodecError> {
        self.index
            .get(&(def.0, span.start, span.end, role))
            .copied()
            .ok_or_else(|| {
                dangling(format!(
                    "origin for def {} span {}..{}",
                    def.0, span.start, span.end
                ))
            })
    }
}

/// Encode dense functions as a `(functions …)` section body.
///
/// `origins` must contain every function/binding origin key (typically from
/// [`crate::sexp::collect_origins`]). Each `(fn …)` / `(bind …)` references an
/// `oN` from that table.
///
/// # Errors
/// Returns [`FunctionCodecError`] for missing origin rows, invalid spans, or
/// expression encode failures.
pub fn encode_functions(
    functions: &[AirFunction],
    origins: &[AirOriginEntry],
    interner: &Interner,
) -> Result<Vec<Sexp>, FunctionCodecError> {
    let lookup = OriginLookup::from_entries(origins)?;
    functions
        .iter()
        .map(|function| encode_function(function, &lookup, interner))
        .collect()
}

/// Decode a `(functions …)` section body into [`AirFunction`] rows.
///
/// Roles are recovered from `origins` via each `(origin oN)` handle. Structural
/// decode does not validate value scopes or callee `DefId`s — call
/// [`validate_function_scopes`] after assembling the program.
///
/// # Errors
/// Rejects gaps, duplicates, malformed payloads, unknown modes/patterns,
/// out-of-range origin handles, and an `oN` whose def or span does not own
/// the citing function or binding.
pub fn decode_functions(
    body: &[Sexp],
    origins: &[AirOriginEntry],
    interner: &mut Interner,
) -> Result<Vec<AirFunction>, FunctionCodecError> {
    let mut functions = Vec::with_capacity(body.len());
    for (index, entry) in body.iter().enumerate() {
        let function = decode_function(entry, index, origins, interner)?;
        let expected = u32::try_from(index)
            .map_err(|_| malformed(format!("function table exceeds u32 at {index}")))?;
        if function.id.0 != expected {
            if function.id.0 < expected {
                return Err(FunctionCodecError::DuplicateHandle {
                    index: function.id.0,
                });
            }
            return Err(FunctionCodecError::HandleGap {
                expected,
                found: function.id.0,
            });
        }
        functions.push(function);
    }
    Ok(functions)
}

/// Reject out-of-scope value references, duplicate value IDs, unknown
/// call callees, and fixed-arity tensor operand mismatches within a program.
///
/// Value visibility matches live AIR validation: nested `block` / `if` /
/// `match` regions inherit outer values but do not export their bindings.
/// Every [`AirExpr::Call`] callee [`DefId`] must name exactly one function,
/// and the call's argument count must equal that function's parameter count.
/// The lookup uses the whole program, so a later function is a valid target.
/// Ambiguous sources are rejected instead of taking the first inserted signature.
/// Every [`AirTensorOp::Scan`] combine must be a non-seed [`DefId`] that names
/// exactly one function with two parameters. Lifted combines are admitted.
/// Forward graphs do not need companion metadata. Fixed-arity tensor ops must
/// supply the exact operand count required by live AIR; variable-arity forms
/// are left unconstrained here.
///
/// # Errors
/// Returns [`FunctionCodecError::DanglingReference`] for invisible values,
/// unknown or ambiguous callees, or a scan combine that is missing, the seed,
/// or ambiguous, [`FunctionCodecError::Malformed`] for duplicate value IDs,
/// a call whose argument count disagrees with the resolved function, a scan
/// combine that is not a two-parameter function, or a match arm whose
/// top-level pattern count differs from the scrutinee count. Nested variant
/// payloads and alias patterns are not counted, and
/// [`FunctionCodecError::Expr`] for fixed-arity tensor operand mismatches.
pub fn validate_function_scopes(program: &AirProgram) -> Result<(), FunctionCodecError> {
    for function in &program.functions {
        let mut bound_anywhere = FxHashSet::default();
        let mut visible = FxHashSet::default();
        let mut undo = Vec::new();
        for param in &function.params {
            if !bound_anywhere.insert(param.value) {
                return Err(malformed(format!(
                    "duplicate value v{} in function f{}",
                    param.value.0, function.id.0
                )));
            }
            visible.insert(param.value);
        }
        validate_block_scopes(
            &function.body,
            &mut visible,
            &mut bound_anywhere,
            &mut undo,
            &program.functions,
            false,
        )?;
    }
    Ok(())
}

fn require_direct_call(
    callee: DefId,
    arg_count: usize,
    functions: &[AirFunction],
) -> Result<(), FunctionCodecError> {
    let mut matches = functions
        .iter()
        .filter(|function| function.source == callee);
    let Some(function) = matches.next() else {
        return Err(dangling(format!("callee (def {})", callee.0)));
    };
    if matches.next().is_some() {
        return Err(dangling(format!(
            "ambiguous call target (def {})",
            callee.0
        )));
    }
    if function.params.len() != arg_count {
        return Err(malformed(format!(
            "call (def {}) has {arg_count} arguments, function has {} parameters",
            callee.0,
            function.params.len()
        )));
    }
    Ok(())
}

fn require_scan_combine(
    combine: DefId,
    functions: &[AirFunction],
) -> Result<(), FunctionCodecError> {
    if combine == DefId(0) {
        return Err(dangling("scan combine (def 0)"));
    }
    let mut matches = functions
        .iter()
        .filter(|function| function.source == combine);
    let Some(function) = matches.next() else {
        return Err(dangling(format!("scan combine (def {})", combine.0)));
    };
    if matches.next().is_some() {
        return Err(dangling(format!(
            "ambiguous scan combine (def {})",
            combine.0
        )));
    }
    if function.params.len() != 2 {
        return Err(malformed(format!(
            "scan combine (def {}) must name a two-parameter function",
            combine.0
        )));
    }
    Ok(())
}

fn validate_block_scopes(
    block: &AirBlock,
    visible: &mut FxHashSet<AirValueId>,
    bound_anywhere: &mut FxHashSet<AirValueId>,
    undo: &mut Vec<AirValueId>,
    functions: &[AirFunction],
    track_undo: bool,
) -> Result<(), FunctionCodecError> {
    for binding in &block.bindings {
        validate_expr_scopes(&binding.expr, visible, bound_anywhere, undo, functions)?;
        if !bound_anywhere.insert(binding.value) {
            return Err(malformed(format!("duplicate value v{}", binding.value.0)));
        }
        if visible.insert(binding.value) && track_undo {
            undo.push(binding.value);
        }
    }
    if let Some(result) = block.result {
        require_visible(result, visible)?;
    }
    Ok(())
}

fn validate_nested_block_scopes(
    block: &AirBlock,
    visible: &mut FxHashSet<AirValueId>,
    bound_anywhere: &mut FxHashSet<AirValueId>,
    undo: &mut Vec<AirValueId>,
    functions: &[AirFunction],
) -> Result<(), FunctionCodecError> {
    // PERF: share `visible` across nested blocks and pop only newly added
    // bindings on exit instead of cloning the whole set per branch or arm.
    let base = undo.len();
    let result = validate_block_scopes(block, visible, bound_anywhere, undo, functions, true);
    for value in undo.drain(base..).rev() {
        visible.remove(&value);
    }
    result
}

fn validate_expr_scopes(
    expr: &AirExpr,
    visible: &mut FxHashSet<AirValueId>,
    bound_anywhere: &mut FxHashSet<AirValueId>,
    undo: &mut Vec<AirValueId>,
    functions: &[AirFunction],
) -> Result<(), FunctionCodecError> {
    match expr {
        AirExpr::Copy(value)
        | AirExpr::Unary { operand: value, .. }
        | AirExpr::Field { object: value, .. }
        | AirExpr::Materialize { value, .. } => require_visible(*value, visible),
        AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => Ok(()),
        AirExpr::Binary { lhs, rhs, .. }
        | AirExpr::Index {
            object: lhs,
            index: rhs,
        } => {
            require_visible(*lhs, visible)?;
            require_visible(*rhs, visible)
        }
        AirExpr::Range { start, end, step } => {
            require_visible(*start, visible)?;
            require_visible(*end, visible)?;
            if let Some(step) = step {
                require_visible(*step, visible)?;
            }
            Ok(())
        }
        AirExpr::Array(values)
        | AirExpr::Tuple(values)
        | AirExpr::ScaledContraction { args: values, .. }
        | AirExpr::RoutedContraction { args: values, .. } => {
            for value in values {
                require_visible(*value, visible)?;
            }
            Ok(())
        }
        AirExpr::TensorOp { op, args } => {
            validate_tensor_op_arity(*op, args.len())?;
            for value in args {
                require_visible(*value, visible)?;
            }
            if let AirTensorOp::Scan { combine } = op {
                require_scan_combine(*combine, functions)?;
            }
            Ok(())
        }
        AirExpr::Call { callee, args } => {
            require_direct_call(*callee, args.len(), functions)?;
            for value in args {
                require_visible(*value, visible)?;
            }
            Ok(())
        }
        AirExpr::Struct { fields, .. } | AirExpr::Record { fields } => {
            for field in fields {
                require_visible(field.value, visible)?;
            }
            Ok(())
        }
        AirExpr::Block(inner) => {
            validate_nested_block_scopes(inner, visible, bound_anywhere, undo, functions)
        }
        AirExpr::If {
            cond,
            then_block,
            else_block,
        } => {
            require_visible(*cond, visible)?;
            validate_nested_block_scopes(then_block, visible, bound_anywhere, undo, functions)?;
            if let Some(else_block) = else_block.as_deref() {
                validate_nested_block_scopes(else_block, visible, bound_anywhere, undo, functions)?;
            }
            Ok(())
        }
        AirExpr::Match { scrutinees, arms } => {
            for scrutinee in scrutinees {
                require_visible(*scrutinee, visible)?;
            }
            for arm in arms {
                if arm.patterns.len() != scrutinees.len() {
                    return Err(malformed(format!(
                        "match arm has {} top-level patterns for {} scrutinees",
                        arm.patterns.len(),
                        scrutinees.len()
                    )));
                }
                validate_nested_block_scopes(&arm.body, visible, bound_anywhere, undo, functions)?;
            }
            Ok(())
        }
    }
}

fn require_visible(
    value: AirValueId,
    visible: &FxHashSet<AirValueId>,
) -> Result<(), FunctionCodecError> {
    if visible.contains(&value) {
        Ok(())
    } else {
        Err(dangling(format!("value v{}", value.0)))
    }
}

fn encode_function(
    function: &AirFunction,
    origins: &OriginLookup,
    interner: &Interner,
) -> Result<Sexp, FunctionCodecError> {
    let origin = origins.handle_for(function.source, function.span, function.role)?;
    Ok(Sexp::List(vec![
        Sexp::Symbol("fn".into()),
        encode_function_handle(function.id),
        named_string("name", interner.resolve(function.name)),
        encode_def_field(function.source),
        named_origin(origin),
        encode_span(function.span)?,
        named_symbol("device", if function.device { "true" } else { "false" }),
        encode_params(&function.params, interner)?,
        named_type("ret", function.return_ty),
        Sexp::List(vec![
            Sexp::Symbol("body".into()),
            encode_block(&function.body, function.source, origins, interner)?,
        ]),
    ]))
}

fn decode_function(
    value: &Sexp,
    index: usize,
    origins: &[AirOriginEntry],
    interner: &mut Interner,
) -> Result<AirFunction, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(FunctionCodecError::InvalidEntry { index });
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(FunctionCodecError::InvalidEntry { index });
    };
    if head != &Sexp::Symbol("fn".into()) {
        return Err(FunctionCodecError::InvalidEntry { index });
    }
    let Some((handle_atom, fields)) = rest.split_first() else {
        return Err(malformed("fn expects fN handle"));
    };
    let id = decode_function_handle(handle_atom)?;
    let matched = required_fields(
        fields,
        &[
            "name", "source", "origin", "span", "device", "params", "ret", "body",
        ],
    )
    .map_err(|error| malformed(format!("fn f{} fields: {error}", id.0)))?;
    let name = decode_name_parts(matched[0], interner)?;
    let source = decode_def_parts(matched[1])?;
    let origin = decode_origin_parts(matched[2])?;
    let span = decode_span_parts(matched[3])?;
    let device = decode_bool_parts(matched[4])?;
    // The cited oN must own this function before the handle is reduced to a role.
    // A later (def, span, role) lookup would otherwise recover an untouched row.
    let role = origin_role(origins, origin, source, span)?;
    let params = decode_params(matched[5], interner)?;
    let return_ty = decode_type_parts(matched[6])?;
    let body = match matched[7] {
        [block] => decode_block(block, source, origins, interner)?,
        _ => return Err(malformed("body expects one block")),
    };
    Ok(AirFunction {
        id,
        source,
        name,
        params,
        body,
        return_ty,
        span,
        role,
        device,
    })
}

fn encode_params(params: &[AirParam], interner: &Interner) -> Result<Sexp, FunctionCodecError> {
    let mut parts = vec![Sexp::Symbol("params".into())];
    for param in params {
        parts.push(encode_param(param, interner)?);
    }
    Ok(Sexp::List(parts))
}

fn encode_param(param: &AirParam, interner: &Interner) -> Result<Sexp, FunctionCodecError> {
    let mut parts = vec![
        Sexp::Symbol("param".into()),
        encode_value(param.value),
        encode_def_field(param.source),
    ];
    if let Some(name) = param.name {
        parts.push(named_string("name", interner.resolve(name)));
    }
    parts.push(named_type("ty", param.ty));
    parts.push(named_symbol("mode", param_mode_word(param.mode)));
    parts.push(encode_span(param.span)?);
    Ok(Sexp::List(parts))
}

fn decode_params(
    parts: &[Sexp],
    interner: &mut Interner,
) -> Result<Vec<AirParam>, FunctionCodecError> {
    parts.iter().map(|p| decode_param(p, interner)).collect()
}

fn decode_param(value: &Sexp, interner: &mut Interner) -> Result<AirParam, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("param must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("param list is empty"));
    };
    if head != &Sexp::Symbol("param".into()) {
        return Err(malformed("param head must be param"));
    }
    let Some((value_atom, fields)) = rest.split_first() else {
        return Err(malformed("param expects vN handle"));
    };
    let value = decode_value(value_atom)?;

    let mut name = None;
    let mut source = None;
    let mut ty = None;
    let mut mode = None;
    let mut span = None;
    for field in fields {
        let Sexp::List(parts) = field else {
            return Err(malformed("param field must be a list"));
        };
        let Some(Sexp::Symbol(tag)) = parts.first() else {
            return Err(malformed("param field must be headed by a symbol"));
        };
        match tag.as_str() {
            "source" => {
                if source.replace(decode_def_parts(&parts[1..])?).is_some() {
                    return Err(malformed("duplicate param source"));
                }
            }
            "name" => {
                if name
                    .replace(decode_name_parts(&parts[1..], interner)?)
                    .is_some()
                {
                    return Err(malformed("duplicate param name"));
                }
            }
            "ty" => {
                if ty.replace(decode_type_parts(&parts[1..])?).is_some() {
                    return Err(malformed("duplicate param ty"));
                }
            }
            "mode" => {
                if mode.replace(decode_mode_parts(&parts[1..])?).is_some() {
                    return Err(malformed("duplicate param mode"));
                }
            }
            "span" => {
                if span.replace(decode_span_parts(&parts[1..])?).is_some() {
                    return Err(malformed("duplicate param span"));
                }
            }
            other => return Err(malformed(format!("unknown param field {other}"))),
        }
    }
    Ok(AirParam {
        value,
        source: source.ok_or_else(|| malformed("missing param source"))?,
        name,
        ty: ty.ok_or_else(|| malformed("missing param ty"))?,
        mode: mode.ok_or_else(|| malformed("missing param mode"))?,
        span: span.ok_or_else(|| malformed("missing param span"))?,
    })
}

fn encode_block(
    block: &AirBlock,
    function_source: DefId,
    origins: &OriginLookup,
    interner: &Interner,
) -> Result<Sexp, FunctionCodecError> {
    let mut parts = vec![Sexp::Symbol("block".into()), encode_span(block.span)?];
    for binding in &block.bindings {
        parts.push(encode_binding(binding, function_source, origins, interner)?);
    }
    if let Some(result) = block.result {
        parts.push(Sexp::List(vec![
            Sexp::Symbol("result".into()),
            encode_value(result),
        ]));
    }
    Ok(Sexp::List(parts))
}

fn decode_block(
    value: &Sexp,
    function_source: DefId,
    origins: &[AirOriginEntry],
    interner: &mut Interner,
) -> Result<AirBlock, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("block must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("block list is empty"));
    };
    if head != &Sexp::Symbol("block".into()) {
        return Err(malformed("block head must be block"));
    }
    let Some((span_field, rest)) = rest.split_first() else {
        return Err(malformed("block expects (span …)"));
    };
    let span = decode_named_span(span_field)?;
    let mut bindings = Vec::new();
    let mut result = None;
    for item in rest {
        let Sexp::List(item_parts) = item else {
            return Err(malformed("block item must be a list"));
        };
        let Some(Sexp::Symbol(tag)) = item_parts.first() else {
            return Err(malformed("block item must be headed by a symbol"));
        };
        match tag.as_str() {
            "bind" => {
                if result.is_some() {
                    return Err(malformed("bind after result"));
                }
                bindings.push(decode_binding(item, function_source, origins, interner)?);
            }
            "result" => {
                if result
                    .replace(decode_result_parts(&item_parts[1..])?)
                    .is_some()
                {
                    return Err(malformed("duplicate block result"));
                }
            }
            other => return Err(malformed(format!("unknown block item {other}"))),
        }
    }
    Ok(AirBlock {
        bindings,
        result,
        span,
    })
}

fn encode_binding(
    binding: &AirBinding,
    function_source: DefId,
    origins: &OriginLookup,
    interner: &Interner,
) -> Result<Sexp, FunctionCodecError> {
    let origin = origins.handle_for(function_source, binding.span, binding.role)?;
    Ok(Sexp::List(vec![
        Sexp::Symbol("bind".into()),
        encode_value(binding.value),
        named_type("ty", binding.ty),
        named_origin(origin),
        encode_span(binding.span)?,
        encode_full_expr(&binding.expr, function_source, origins, interner)?,
    ]))
}

fn decode_binding(
    value: &Sexp,
    function_source: DefId,
    origins: &[AirOriginEntry],
    interner: &mut Interner,
) -> Result<AirBinding, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("bind must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("bind list is empty"));
    };
    if head != &Sexp::Symbol("bind".into()) {
        return Err(malformed("bind head must be bind"));
    }
    // (bind vX (ty tY) (origin oZ) (span S E) EXPR)
    if rest.len() != 5 {
        return Err(malformed(
            "bind expects vN, ty, origin, span, and one expression",
        ));
    }
    let value_id = decode_value(&rest[0])?;
    let ty = decode_named_type(&rest[1])?;
    let origin = decode_named_origin(&rest[2])?;
    let span = decode_named_span(&rest[3])?;
    let role = origin_role(origins, origin, function_source, span)?;
    let expr = decode_full_expr(&rest[4], function_source, origins, interner)?;
    Ok(AirBinding {
        value: value_id,
        expr,
        ty,
        span,
        role,
    })
}

fn encode_full_expr(
    expr: &AirExpr,
    function_source: DefId,
    origins: &OriginLookup,
    interner: &Interner,
) -> Result<Sexp, FunctionCodecError> {
    match expr {
        AirExpr::Block(block) => encode_block(block, function_source, origins, interner),
        AirExpr::If {
            cond,
            then_block,
            else_block,
        } => {
            let mut parts = vec![
                Sexp::Symbol("if".into()),
                encode_value(*cond),
                encode_block(then_block, function_source, origins, interner)?,
            ];
            if let Some(else_block) = else_block.as_deref() {
                parts.push(encode_block(
                    else_block,
                    function_source,
                    origins,
                    interner,
                )?);
            }
            Ok(Sexp::List(parts))
        }
        AirExpr::Match { scrutinees, arms } => {
            let mut scrutinee_parts = vec![Sexp::Symbol("scrutinees".into())];
            scrutinee_parts.extend(scrutinees.iter().copied().map(encode_value));
            let mut parts = vec![Sexp::Symbol("match".into()), Sexp::List(scrutinee_parts)];
            for arm in arms {
                parts.push(encode_arm(arm, function_source, origins, interner)?);
            }
            Ok(Sexp::List(parts))
        }
        other => encode_expr(other, interner).map_err(FunctionCodecError::from),
    }
}

fn decode_full_expr(
    value: &Sexp,
    function_source: DefId,
    origins: &[AirOriginEntry],
    interner: &mut Interner,
) -> Result<AirExpr, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("expression must be a list"));
    };
    let Some(Sexp::Symbol(head)) = parts.first() else {
        return Err(malformed("expression must be headed by a symbol"));
    };
    match head.as_str() {
        "block" => Ok(AirExpr::Block(Box::new(decode_block(
            value,
            function_source,
            origins,
            interner,
        )?))),
        "if" => match parts.as_slice() {
            [_, cond, then_block] => Ok(AirExpr::If {
                cond: decode_value(cond)?,
                then_block: Box::new(decode_block(
                    then_block,
                    function_source,
                    origins,
                    interner,
                )?),
                else_block: None,
            }),
            [_, cond, then_block, else_block] => Ok(AirExpr::If {
                cond: decode_value(cond)?,
                then_block: Box::new(decode_block(
                    then_block,
                    function_source,
                    origins,
                    interner,
                )?),
                else_block: Some(Box::new(decode_block(
                    else_block,
                    function_source,
                    origins,
                    interner,
                )?)),
            }),
            _ => Err(malformed("if expects cond and one or two blocks")),
        },
        "match" => {
            if parts.len() < 2 {
                return Err(malformed("match expects scrutinees and zero or more arms"));
            }
            let scrutinees = decode_scrutinees(&parts[1])?;
            let arms = parts[2..]
                .iter()
                .map(|arm| decode_arm(arm, function_source, origins, interner))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(AirExpr::Match { scrutinees, arms })
        }
        _ => decode_expr(value, interner).map_err(FunctionCodecError::from),
    }
}

fn encode_arm(
    arm: &AirMatchArm,
    function_source: DefId,
    origins: &OriginLookup,
    interner: &Interner,
) -> Result<Sexp, FunctionCodecError> {
    let mut pattern_parts = vec![Sexp::Symbol("patterns".into())];
    for pattern in &arm.patterns {
        pattern_parts.push(encode_pattern(pattern, interner)?);
    }
    Ok(Sexp::List(vec![
        Sexp::Symbol("arm".into()),
        encode_span(arm.span)?,
        Sexp::List(pattern_parts),
        encode_block(&arm.body, function_source, origins, interner)?,
    ]))
}

fn decode_arm(
    value: &Sexp,
    function_source: DefId,
    origins: &[AirOriginEntry],
    interner: &mut Interner,
) -> Result<AirMatchArm, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("arm must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("arm list is empty"));
    };
    if head != &Sexp::Symbol("arm".into()) {
        return Err(malformed("arm head must be arm"));
    }
    if rest.len() != 3 {
        return Err(malformed("arm expects span, patterns, and body block"));
    }
    let span = decode_named_span(&rest[0])?;
    let patterns = decode_patterns_field(&rest[1], interner)?;
    let body = decode_block(&rest[2], function_source, origins, interner)?;
    Ok(AirMatchArm {
        patterns,
        body,
        span,
    })
}

fn decode_scrutinees(value: &Sexp) -> Result<Vec<AirValueId>, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("scrutinees must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("scrutinees list is empty"));
    };
    if head != &Sexp::Symbol("scrutinees".into()) {
        return Err(malformed("scrutinees head must be scrutinees"));
    }
    rest.iter().map(decode_value).collect()
}

fn decode_patterns_field(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<AirPattern>, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("patterns must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("patterns list is empty"));
    };
    if head != &Sexp::Symbol("patterns".into()) {
        return Err(malformed("patterns head must be patterns"));
    }
    rest.iter()
        .map(|pattern| decode_pattern(pattern, interner))
        .collect()
}

fn encode_pattern(pattern: &AirPattern, interner: &Interner) -> Result<Sexp, FunctionCodecError> {
    Ok(match pattern {
        AirPattern::Wildcard => Sexp::List(vec![Sexp::Symbol("wildcard".into())]),
        AirPattern::Binding(def, name) => Sexp::List(vec![
            Sexp::Symbol("binding".into()),
            encode_def(*def),
            Sexp::Str(interner.resolve(*name).to_owned()),
        ]),
        AirPattern::Alias(def, name, inner) => Sexp::List(vec![
            Sexp::Symbol("alias".into()),
            encode_def(*def),
            Sexp::Str(interner.resolve(*name).to_owned()),
            encode_pattern(inner, interner)?,
        ]),
        AirPattern::Variant(def, fields) => {
            let mut parts = vec![Sexp::Symbol("variant".into()), encode_def(*def)];
            for field in fields {
                parts.push(encode_pattern(field, interner)?);
            }
            Sexp::List(parts)
        }
        AirPattern::Literal(literal) => Sexp::List(vec![
            Sexp::Symbol("pattern-literal".into()),
            encode_literal(literal, interner)?,
        ]),
    })
}

fn decode_pattern(value: &Sexp, interner: &mut Interner) -> Result<AirPattern, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("pattern must be a list"));
    };
    let Some(Sexp::Symbol(head)) = parts.first() else {
        return Err(malformed("pattern must be headed by a symbol"));
    };
    match head.as_str() {
        "wildcard" => match parts.as_slice() {
            [_] => Ok(AirPattern::Wildcard),
            _ => Err(malformed("wildcard takes no operands")),
        },
        "binding" => match parts.as_slice() {
            [_, def, Sexp::Str(name)] => {
                Ok(AirPattern::Binding(decode_def(def)?, interner.intern(name)))
            }
            _ => Err(malformed("binding expects (def D) and a name string")),
        },
        "alias" => match parts.as_slice() {
            [_, def, Sexp::Str(name), inner] => Ok(AirPattern::Alias(
                decode_def(def)?,
                interner.intern(name),
                Box::new(decode_pattern(inner, interner)?),
            )),
            _ => Err(malformed(
                "alias expects (def D), a name string, and a pattern",
            )),
        },
        "variant" => {
            if parts.len() < 2 {
                return Err(malformed("variant expects (def D) and patterns"));
            }
            let def = decode_def(&parts[1])?;
            let fields = parts[2..]
                .iter()
                .map(|p| decode_pattern(p, interner))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(AirPattern::Variant(def, fields))
        }
        "pattern-literal" => match parts.as_slice() {
            [_, atom] => Ok(AirPattern::Literal(decode_literal(atom, interner)?)),
            _ => Err(malformed("pattern-literal expects one literal atom")),
        },
        other => Err(malformed(format!("unknown pattern head {other}"))),
    }
}

/// Recover the role on `oN` only when that row's def and span own `source`/`span`.
///
/// Transformed roles (unroll, lifted, vjp) are returned intact. VJP primal
/// handles stay on the role for [`crate::sexp::validate_origins`].
fn origin_role(
    origins: &[AirOriginEntry],
    handle: u32,
    source: DefId,
    span: Span,
) -> Result<AirOriginRole, FunctionCodecError> {
    let index = usize::try_from(handle).map_err(|_| dangling(format!("origin o{handle}")))?;
    let entry = origins
        .get(index)
        .ok_or_else(|| dangling(format!("origin o{handle}")))?;
    if entry.def != source || entry.span != span {
        return Err(dangling(format!(
            "origin o{handle} def {} span {}..{} does not own def {} span {}..{}",
            entry.def.0, entry.span.start, entry.span.end, source.0, span.start, span.end
        )));
    }
    Ok(entry.role)
}

fn param_mode_word(mode: HirParamMode) -> &'static str {
    match mode {
        HirParamMode::Owned => "owned",
        HirParamMode::Ref => "ref",
        HirParamMode::Mut => "mut",
        HirParamMode::From => "from",
        HirParamMode::Axis => "axis",
    }
}

fn decode_mode_parts(parts: &[Sexp]) -> Result<HirParamMode, FunctionCodecError> {
    match parts {
        [Sexp::Symbol(word)] => match word.as_str() {
            "owned" => Ok(HirParamMode::Owned),
            "ref" => Ok(HirParamMode::Ref),
            "mut" => Ok(HirParamMode::Mut),
            "from" => Ok(HirParamMode::From),
            "axis" => Ok(HirParamMode::Axis),
            other => Err(malformed(format!("unknown param mode {other}"))),
        },
        _ => Err(malformed("mode expects one symbol")),
    }
}

fn encode_function_handle(id: AirFunctionId) -> Sexp {
    Sexp::Symbol(format!("f{}", id.0))
}

fn decode_function_handle(value: &Sexp) -> Result<AirFunctionId, FunctionCodecError> {
    Ok(AirFunctionId(decode_prefixed_handle(value, 'f')?))
}

fn encode_value(id: AirValueId) -> Sexp {
    Sexp::Symbol(format!("v{}", id.0))
}

fn decode_value(value: &Sexp) -> Result<AirValueId, FunctionCodecError> {
    Ok(AirValueId(decode_prefixed_handle(value, 'v')?))
}

fn decode_result_parts(parts: &[Sexp]) -> Result<AirValueId, FunctionCodecError> {
    match parts {
        [value] => decode_value(value),
        _ => Err(malformed("result expects one vN")),
    }
}

fn encode_def(id: DefId) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol("def".into()),
        Sexp::Uint(u64::from(id.0)),
    ])
}

fn encode_def_field(id: DefId) -> Sexp {
    Sexp::List(vec![Sexp::Symbol("source".into()), encode_def(id)])
}

fn decode_def(value: &Sexp) -> Result<DefId, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("def must be a list"));
    };
    match parts.as_slice() {
        [Sexp::Symbol(tag), Sexp::Uint(n)] if tag == "def" => {
            let id = u32::try_from(*n).map_err(|_| malformed("def id exceeds u32"))?;
            Ok(DefId(id))
        }
        [Sexp::Symbol(tag), Sexp::Int(n)] if tag == "def" => {
            let id =
                u32::try_from(*n).map_err(|_| malformed("def id must be a non-negative u32"))?;
            Ok(DefId(id))
        }
        _ => Err(malformed("def expects (def N)")),
    }
}

fn decode_def_parts(parts: &[Sexp]) -> Result<DefId, FunctionCodecError> {
    match parts {
        [value] => decode_def(value),
        _ => Err(malformed("source expects (def N)")),
    }
}

fn encode_span(span: Span) -> Result<Sexp, FunctionCodecError> {
    if span.start > span.end {
        return Err(malformed(format!(
            "span start {} exceeds end {}",
            span.start, span.end
        )));
    }
    Ok(Sexp::List(vec![
        Sexp::Symbol("span".into()),
        Sexp::Uint(u64::from(span.start)),
        Sexp::Uint(u64::from(span.end)),
    ]))
}

fn decode_named_span(value: &Sexp) -> Result<Span, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("span must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("span list is empty"));
    };
    if head != &Sexp::Symbol("span".into()) {
        return Err(malformed("span head must be span"));
    }
    decode_span_parts(rest)
}

fn decode_span_parts(parts: &[Sexp]) -> Result<Span, FunctionCodecError> {
    match parts {
        [start, end] => {
            let start = decode_u32_atom(start, "span start")?;
            let end = decode_u32_atom(end, "span end")?;
            if start > end {
                return Err(malformed(format!("span start {start} exceeds end {end}")));
            }
            Ok(Span { start, end })
        }
        _ => Err(malformed("span expects START END")),
    }
}

fn named_origin(handle: u32) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol("origin".into()),
        Sexp::Symbol(format!("o{handle}")),
    ])
}

fn decode_named_origin(value: &Sexp) -> Result<u32, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("origin must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("origin list is empty"));
    };
    if head != &Sexp::Symbol("origin".into()) {
        return Err(malformed("origin head must be origin"));
    }
    decode_origin_parts(rest)
}

fn decode_origin_parts(parts: &[Sexp]) -> Result<u32, FunctionCodecError> {
    match parts {
        [value] => decode_prefixed_handle(value, 'o'),
        _ => Err(malformed("origin expects one oN")),
    }
}

fn named_type(name: &str, id: TypeId) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol(name.into()),
        Sexp::Symbol(format!("t{}", id.0)),
    ])
}

fn decode_named_type(value: &Sexp) -> Result<TypeId, FunctionCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("type field must be a list"));
    };
    let Some((head, rest)) = parts.split_first() else {
        return Err(malformed("type field list is empty"));
    };
    if head != &Sexp::Symbol("ty".into()) {
        return Err(malformed("type field head must be ty"));
    }
    decode_type_parts(rest)
}

fn decode_type_parts(parts: &[Sexp]) -> Result<TypeId, FunctionCodecError> {
    match parts {
        [value] => Ok(TypeId(decode_prefixed_handle(value, 't')?)),
        _ => Err(malformed("type field expects one tN")),
    }
}

fn named_string(name: &str, text: &str) -> Sexp {
    Sexp::List(vec![Sexp::Symbol(name.into()), Sexp::Str(text.to_owned())])
}

fn named_symbol(name: &str, word: &str) -> Sexp {
    Sexp::List(vec![Sexp::Symbol(name.into()), Sexp::Symbol(word.into())])
}

fn decode_bool_parts(parts: &[Sexp]) -> Result<bool, FunctionCodecError> {
    match parts {
        [Sexp::Symbol(word)] if word == "true" => Ok(true),
        [Sexp::Symbol(word)] if word == "false" => Ok(false),
        _ => Err(malformed("device expects true or false")),
    }
}

fn decode_name_parts(
    parts: &[Sexp],
    interner: &mut Interner,
) -> Result<Symbol, FunctionCodecError> {
    match parts {
        [Sexp::Str(text)] => Ok(interner.intern(text)),
        _ => Err(malformed("name expects one string")),
    }
}

fn decode_u32_atom(value: &Sexp, field: &str) -> Result<u32, FunctionCodecError> {
    match value {
        Sexp::Uint(n) => u32::try_from(*n).map_err(|_| malformed(format!("{field} exceeds u32"))),
        Sexp::Int(n) => {
            u32::try_from(*n).map_err(|_| malformed(format!("{field} must be a non-negative u32")))
        }
        _ => Err(malformed(format!("{field} must be an unsigned integer"))),
    }
}

fn decode_prefixed_handle(value: &Sexp, prefix: char) -> Result<u32, FunctionCodecError> {
    let Sexp::Symbol(name) = value else {
        return Err(FunctionCodecError::InvalidHandle {
            name: format!("{value:?}"),
        });
    };
    let Some(digits) = name.strip_prefix(prefix) else {
        return Err(FunctionCodecError::InvalidHandle { name: name.clone() });
    };
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(FunctionCodecError::InvalidHandle { name: name.clone() });
    }
    digits
        .parse::<u32>()
        .map_err(|_| FunctionCodecError::InvalidHandle { name: name.clone() })
}

#[cfg(test)]
#[path = "sexp_functions_test.rs"]
mod tests;
