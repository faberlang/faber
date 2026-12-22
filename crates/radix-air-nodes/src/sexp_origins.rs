//! Schema-1 AIR `(origins …)` and `(companions …)` section codecs.
//!
//! Encodes and decodes the dense `oN` provenance table and explicit primal ↔
//! backward companion links according to
//! `docs/design/air-wire-v1-graph-validation.md` §5. Full program integrate
//! (attaching `(origin oN)` onto every function/binding) is owned by a later
//! slice; this module owns table/link payloads, role grammar, deduplication,
//! and reference validation against a live [`AirProgram`].

use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::Span;
use radix_sexp::sexp::Sexp;

use crate::nodes::{
    AirBinding, AirBlock, AirCompanionLink, AirExpr, AirFunction, AirFunctionId, AirOriginRole,
    AirProgram, AirValueId, resolve_companion_link, resolve_vjp_origin,
};
use crate::sexp::required_fields;

/// One dense schema-1 origins-table entry (`o0`, `o1`, …).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirOriginEntry {
    /// Live definition this origin projects from.
    pub def: DefId,
    /// Source span for the provenance site.
    pub span: Span,
    /// Resolved schema-1 role (`primal` / `unroll` / `lifted` / `vjp`).
    pub role: AirOriginRole,
}

/// Failure while encoding, decoding, or validating origins / companions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OriginCodecError {
    /// An origins entry is not a nonempty list headed by an `oN` handle.
    InvalidEntry {
        /// Zero-based index in the section body.
        index: usize,
    },
    /// Handle spelling is not the expected prefix plus a decimal index.
    InvalidHandle {
        /// Offending atom text.
        name: String,
    },
    /// Handles are not dense ascending `o0..oN-1`.
    HandleGap {
        /// Expected handle index.
        expected: u32,
        /// Found handle index.
        found: u32,
    },
    /// Duplicate `oN` in the section.
    DuplicateHandle {
        /// Duplicated handle index.
        index: u32,
    },
    /// Payload shape or vocabulary is not a schema-1 admitted form.
    Malformed {
        /// Short reason.
        detail: String,
    },
    /// A referenced origin / function / binding / wrt handle does not resolve.
    DanglingReference {
        /// Short reason naming the dangling handle kind.
        detail: String,
    },
    /// Two companion rows claim the same primal function.
    DuplicateCompanion {
        /// Primal function handle that appears more than once.
        primal: AirFunctionId,
    },
}

impl std::fmt::Display for OriginCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEntry { index } => {
                write!(f, "invalid AIR origins entry at index {index}")
            }
            Self::InvalidHandle { name } => write!(f, "invalid AIR origin handle {name}"),
            Self::HandleGap { expected, found } => {
                write!(
                    f,
                    "AIR origin handle gap: expected o{expected}, found o{found}"
                )
            }
            Self::DuplicateHandle { index } => {
                write!(f, "duplicate AIR origin handle o{index}")
            }
            Self::Malformed { detail } => write!(f, "malformed AIR origin/companion: {detail}"),
            Self::DanglingReference { detail } => {
                write!(f, "dangling AIR origin/companion reference: {detail}")
            }
            Self::DuplicateCompanion { primal } => {
                write!(
                    f,
                    "duplicate AIR companion for primal function f{}",
                    primal.0
                )
            }
        }
    }
}

impl std::error::Error for OriginCodecError {}

fn malformed(detail: impl Into<String>) -> OriginCodecError {
    OriginCodecError::Malformed {
        detail: detail.into(),
    }
}

fn dangling(detail: impl Into<String>) -> OriginCodecError {
    OriginCodecError::DanglingReference {
        detail: detail.into(),
    }
}

/// Deduplicating builder for the schema-1 origins table.
///
/// Identical `(def, span, role)` rows share one `oN` handle. Emit order is the
/// order of first intern, which is ascending `o0..` with no gaps.
#[derive(Debug, Default, Clone)]
pub struct OriginTableBuilder {
    entries: Vec<AirOriginEntry>,
    index: FxHashMap<(u32, u32, u32, AirOriginRole), u32>,
}

impl OriginTableBuilder {
    /// Empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Intern an origin row, returning its dense `oN` handle.
    ///
    /// # Errors
    /// Returns [`OriginCodecError::Malformed`] when the table would exceed the
    /// `u32` handle space.
    pub fn intern(&mut self, entry: AirOriginEntry) -> Result<u32, OriginCodecError> {
        let key = (entry.def.0, entry.span.start, entry.span.end, entry.role);
        if let Some(&handle) = self.index.get(&key) {
            return Ok(handle);
        }
        let handle = u32::try_from(self.entries.len())
            .map_err(|_| malformed("origin table exceeds u32 handle space"))?;
        self.index.insert(key, handle);
        self.entries.push(entry);
        Ok(handle)
    }

    /// Finished dense table in ascending handle order.
    #[must_use]
    pub fn finish(self) -> Vec<AirOriginEntry> {
        self.entries
    }

    /// Number of distinct interned rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no rows have been interned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Collect a deduplicated origins table from a live program.
///
/// Each function contributes `(source, span, role)`. Each binding (including
/// nested blocks) contributes `(enclosing function source, binding.span,
/// binding.role)`. Binding rows reuse the function's [`DefId`] because live
/// bindings do not carry a separate source definition.
///
/// # Errors
/// Returns [`OriginCodecError::Malformed`] when the table would exceed the
/// `u32` handle space.
pub fn collect_origins(program: &AirProgram) -> Result<Vec<AirOriginEntry>, OriginCodecError> {
    let mut builder = OriginTableBuilder::new();
    for function in &program.functions {
        builder.intern(AirOriginEntry {
            def: function.source,
            span: function.span,
            role: function.role,
        })?;
        collect_block_origins(&mut builder, function.source, &function.body)?;
    }
    Ok(builder.finish())
}

fn collect_block_origins(
    builder: &mut OriginTableBuilder,
    def: DefId,
    block: &AirBlock,
) -> Result<(), OriginCodecError> {
    for binding in &block.bindings {
        collect_binding_origins(builder, def, binding)?;
    }
    Ok(())
}

fn collect_binding_origins(
    builder: &mut OriginTableBuilder,
    def: DefId,
    binding: &AirBinding,
) -> Result<(), OriginCodecError> {
    builder.intern(AirOriginEntry {
        def,
        span: binding.span,
        role: binding.role,
    })?;
    collect_expr_origins(builder, def, &binding.expr)
}

fn collect_expr_origins(
    builder: &mut OriginTableBuilder,
    def: DefId,
    expr: &AirExpr,
) -> Result<(), OriginCodecError> {
    match expr {
        AirExpr::Block(inner) => collect_block_origins(builder, def, inner),
        AirExpr::If {
            then_block,
            else_block,
            ..
        } => {
            collect_block_origins(builder, def, then_block)?;
            if let Some(else_block) = else_block.as_deref() {
                collect_block_origins(builder, def, else_block)?;
            }
            Ok(())
        }
        AirExpr::Match { arms, .. } => {
            for arm in arms {
                collect_block_origins(builder, def, &arm.body)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Encode dense origin entries as a `(origins …)` section body.
///
/// # Errors
/// Returns [`OriginCodecError::Malformed`] when the table exceeds the `u32`
/// handle space.
pub fn encode_origins(entries: &[AirOriginEntry]) -> Result<Vec<Sexp>, OriginCodecError> {
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let handle = u32::try_from(index).map_err(|_| {
                malformed(format!("origin table exceeds u32 handle space at {index}"))
            })?;
            Ok(Sexp::List(vec![
                encode_origin_handle(handle),
                encode_def(entry.def),
                encode_span(entry.span)?,
                encode_role(entry.role),
            ]))
        })
        .collect()
}

/// Decode a `(origins …)` section body into dense `o0..` entries.
///
/// Structural decode only — VJP / companion reference validation belongs to
/// [`validate_origins`] / [`validate_companions`].
///
/// # Errors
/// Rejects gaps, duplicates, malformed handles/payloads, and unknown roles.
pub fn decode_origins(body: &[Sexp]) -> Result<Vec<AirOriginEntry>, OriginCodecError> {
    let mut entries = Vec::with_capacity(body.len());
    for (index, entry) in body.iter().enumerate() {
        let Sexp::List(parts) = entry else {
            return Err(OriginCodecError::InvalidEntry { index });
        };
        if parts.is_empty() {
            return Err(OriginCodecError::InvalidEntry { index });
        }
        let handle = decode_origin_handle(&parts[0])?;
        let expected = u32::try_from(index)
            .map_err(|_| malformed(format!("origin table exceeds u32 handle space at {index}")))?;
        if handle != expected {
            if handle < expected {
                return Err(OriginCodecError::DuplicateHandle { index: handle });
            }
            return Err(OriginCodecError::HandleGap {
                expected,
                found: handle,
            });
        }
        let fields = required_fields(&parts[1..], &["def", "span", "role"])
            .map_err(|error| malformed(format!("origin o{handle} fields: {error}")))?;
        let def = decode_def_parts(fields[0])?;
        let span = decode_span_parts(fields[1])?;
        let role = decode_role_parts(fields[2])?;
        entries.push(AirOriginEntry { def, span, role });
    }
    Ok(entries)
}

/// Encode companion links as a `(companions …)` section body.
///
/// Emit order is the slice order (callers should pass callgraph / program
/// order). Each row carries the five [`AirCompanionLink`] fields in canonical
/// field order: `primal`, `backward`, `wrt`, `explicit_wrt`, `device`.
pub fn encode_companions(links: &[AirCompanionLink]) -> Vec<Sexp> {
    links.iter().map(encode_companion).collect()
}

/// Decode a `(companions …)` section body into [`AirCompanionLink`] rows.
///
/// Structural decode only — dangling primal/backward/wrt checks belong to
/// [`validate_companions`]. Field order inside each companion is free; emit
/// order of the section is preserved.
///
/// # Errors
/// Rejects malformed companion rows and unknown fields.
pub fn decode_companions(body: &[Sexp]) -> Result<Vec<AirCompanionLink>, OriginCodecError> {
    body.iter().map(decode_companion).collect()
}

/// Reject dangling VJP primal/binding references and out-of-range origin uses.
///
/// `used_origins` are `oN` handles referenced by functions/bindings (or any
/// other consumer). Empty `used_origins` still validates every VJP role in the
/// table against `program`.
///
/// # Errors
/// Returns [`OriginCodecError::DanglingReference`] for unresolved VJP handles
/// or origin indices outside the table.
pub fn validate_origins(
    origins: &[AirOriginEntry],
    program: &AirProgram,
    used_origins: &[u32],
) -> Result<(), OriginCodecError> {
    let len = u32::try_from(origins.len())
        .map_err(|_| malformed("origin table exceeds u32 handle space"))?;
    for &handle in used_origins {
        if handle >= len {
            return Err(dangling(format!("origin o{handle}")));
        }
    }
    for (index, entry) in origins.iter().enumerate() {
        if entry.role.is_vjp() && resolve_vjp_origin(program, entry.role).is_none() {
            return Err(dangling(format!(
                "vjp origin o{index} primal_fn/primal_bind"
            )));
        }
    }
    Ok(())
}

/// Reject dangling primal/backward/wrt references, duplicate primals, and a
/// returned VJP whose `primal_fn` disagrees with the link.
///
/// Companion order is caller-defined and not rewritten; duplicates for the
/// same primal are refused regardless of order. The owner check reads only
/// the binding named by the backward function's outer result. Intermediate
/// VJP roles (inlined scan combines) may name another function, and a result
/// with no VJP role is left alone. Each `wrt` handle may appear once. When
/// `explicit_wrt` is false the list must be strictly increasing in primal
/// parameter declaration position (skips allowed). Positions are the
/// parameter row index, not the numeric value id.
///
/// # Errors
/// Returns [`OriginCodecError::DanglingReference`],
/// [`OriginCodecError::DuplicateCompanion`], or
/// [`OriginCodecError::Malformed`] for a duplicate or mis-ordered `wrt` list.
pub fn validate_companions(
    links: &[AirCompanionLink],
    program: &AirProgram,
) -> Result<(), OriginCodecError> {
    let mut seen = FxHashMap::default();
    for link in links {
        if seen.insert(link.primal, ()).is_some() {
            return Err(OriginCodecError::DuplicateCompanion {
                primal: link.primal,
            });
        }
        let Some((primal, backward)) = resolve_companion_link(program, link) else {
            return Err(dangling(format!(
                "companion primal f{} / backward f{} / wrt",
                link.primal.0, link.backward.0
            )));
        };
        if let Some(AirOriginRole::Vjp { primal_fn, .. }) = returned_binding_role(backward) {
            if primal_fn != link.primal {
                return Err(dangling(format!(
                    "companion primal f{} result vjp names f{}",
                    link.primal.0, primal_fn.0
                )));
            }
        }
        validate_wrt_selection(primal, link)?;
    }
    Ok(())
}

/// Duplicate parameter handles are illegal in both modes. Inferred lists must
/// follow declaration order.
fn validate_wrt_selection(
    primal: &AirFunction,
    link: &AirCompanionLink,
) -> Result<(), OriginCodecError> {
    let mut seen = handroll::FxHashSet::default();
    let mut last_index: Option<usize> = None;
    for value in &link.wrt {
        if !seen.insert(*value) {
            return Err(malformed(format!("duplicate wrt parameter v{}", value.0)));
        }
        if link.explicit_wrt {
            continue;
        }
        let Some(index) = primal.params.iter().position(|param| param.value == *value) else {
            return Err(dangling(format!("companion wrt v{}", value.0)));
        };
        if last_index.is_some_and(|previous| index <= previous) {
            return Err(malformed(format!(
                "inferred wrt v{} is not in declaration order",
                value.0
            )));
        }
        last_index = Some(index);
    }
    Ok(())
}

/// Role of the binding the backward function returns, when that result is a
/// binding of the outer block. Nested bindings are not the result anchor.
fn returned_binding_role(function: &AirFunction) -> Option<AirOriginRole> {
    let result = function.body.result?;
    function
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == result)
        .map(|binding| binding.role)
}

fn encode_companion(link: &AirCompanionLink) -> Sexp {
    let mut wrt = vec![Sexp::Symbol("wrt".into())];
    wrt.extend(link.wrt.iter().copied().map(encode_value));
    Sexp::List(vec![
        Sexp::Symbol("companion".into()),
        Sexp::List(vec![
            Sexp::Symbol("primal".into()),
            encode_function(link.primal),
        ]),
        Sexp::List(vec![
            Sexp::Symbol("backward".into()),
            encode_function(link.backward),
        ]),
        Sexp::List(wrt),
        Sexp::List(vec![
            Sexp::Symbol("explicit_wrt".into()),
            encode_bool(link.explicit_wrt),
        ]),
        Sexp::List(vec![
            Sexp::Symbol("device".into()),
            encode_bool(link.device),
        ]),
    ])
}

fn decode_companion(value: &Sexp) -> Result<AirCompanionLink, OriginCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("companion must be a list"));
    };
    let Some((head, fields)) = parts.split_first() else {
        return Err(malformed("companion list is empty"));
    };
    if head != &Sexp::Symbol("companion".into()) {
        return Err(malformed("companion head must be companion"));
    }
    let matched = required_fields(
        fields,
        &["primal", "backward", "wrt", "explicit_wrt", "device"],
    )
    .map_err(|error| malformed(format!("companion fields: {error}")))?;
    let primal = decode_function_parts(matched[0])?;
    let backward = decode_function_parts(matched[1])?;
    let wrt = matched[2]
        .iter()
        .map(decode_value)
        .collect::<Result<Vec<_>, _>>()?;
    let explicit_wrt = decode_bool_parts(matched[3])?;
    let device = decode_bool_parts(matched[4])?;
    Ok(AirCompanionLink {
        primal,
        backward,
        wrt,
        explicit_wrt,
        device,
    })
}

fn encode_role(role: AirOriginRole) -> Sexp {
    let payload = match role {
        AirOriginRole::Primal => Sexp::Symbol("primal".into()),
        AirOriginRole::Unroll {
            loop_span_start,
            iter,
        } => Sexp::List(vec![
            Sexp::Symbol("unroll".into()),
            Sexp::List(vec![
                Sexp::Symbol("loop".into()),
                Sexp::Uint(u64::from(loop_span_start)),
            ]),
            Sexp::List(vec![
                Sexp::Symbol("iter".into()),
                Sexp::Uint(u64::from(iter)),
            ]),
        ]),
        AirOriginRole::Lifted { closure_span_start } => Sexp::List(vec![
            Sexp::Symbol("lifted".into()),
            Sexp::List(vec![
                Sexp::Symbol("closure".into()),
                Sexp::Uint(u64::from(closure_span_start)),
            ]),
        ]),
        AirOriginRole::Vjp {
            primal_fn,
            primal_bind,
        } => Sexp::List(vec![
            Sexp::Symbol("vjp".into()),
            Sexp::List(vec![
                Sexp::Symbol("primal_fn".into()),
                encode_function(primal_fn),
            ]),
            Sexp::List(vec![
                Sexp::Symbol("primal_bind".into()),
                encode_value(primal_bind),
            ]),
        ]),
    };
    Sexp::List(vec![Sexp::Symbol("role".into()), payload])
}

fn decode_role_parts(parts: &[Sexp]) -> Result<AirOriginRole, OriginCodecError> {
    match parts {
        [Sexp::Symbol(word)] if word == "primal" => Ok(AirOriginRole::Primal),
        [Sexp::List(inner)] => decode_role_form(inner),
        _ => Err(malformed("role expects primal or a role form")),
    }
}

fn decode_role_form(parts: &[Sexp]) -> Result<AirOriginRole, OriginCodecError> {
    let Some(Sexp::Symbol(head)) = parts.first() else {
        return Err(malformed("role form must start with a symbol"));
    };
    match head.as_str() {
        "unroll" => {
            let fields = required_fields(&parts[1..], &["loop", "iter"])
                .map_err(|error| malformed(format!("unroll role: {error}")))?;
            Ok(AirOriginRole::Unroll {
                loop_span_start: decode_u32_parts(fields[0], "loop")?,
                iter: decode_u32_parts(fields[1], "iter")?,
            })
        }
        "lifted" => {
            let fields = required_fields(&parts[1..], &["closure"])
                .map_err(|error| malformed(format!("lifted role: {error}")))?;
            Ok(AirOriginRole::Lifted {
                closure_span_start: decode_u32_parts(fields[0], "closure")?,
            })
        }
        "vjp" => {
            let fields = required_fields(&parts[1..], &["primal_fn", "primal_bind"])
                .map_err(|error| malformed(format!("vjp role: {error}")))?;
            Ok(AirOriginRole::Vjp {
                primal_fn: decode_function_parts(fields[0])?,
                primal_bind: decode_value_parts(fields[1])?,
            })
        }
        other => Err(malformed(format!("unknown origin role {other}"))),
    }
}

fn encode_origin_handle(index: u32) -> Sexp {
    Sexp::Symbol(format!("o{index}"))
}

fn decode_origin_handle(value: &Sexp) -> Result<u32, OriginCodecError> {
    decode_prefixed_handle(value, 'o')
}

fn encode_function(id: AirFunctionId) -> Sexp {
    Sexp::Symbol(format!("f{}", id.0))
}

fn decode_function(value: &Sexp) -> Result<AirFunctionId, OriginCodecError> {
    Ok(AirFunctionId(decode_prefixed_handle(value, 'f')?))
}

fn decode_function_parts(parts: &[Sexp]) -> Result<AirFunctionId, OriginCodecError> {
    match parts {
        [value] => decode_function(value),
        _ => Err(malformed("function field expects one fN")),
    }
}

fn encode_value(id: AirValueId) -> Sexp {
    Sexp::Symbol(format!("v{}", id.0))
}

fn decode_value(value: &Sexp) -> Result<AirValueId, OriginCodecError> {
    Ok(AirValueId(decode_prefixed_handle(value, 'v')?))
}

fn decode_value_parts(parts: &[Sexp]) -> Result<AirValueId, OriginCodecError> {
    match parts {
        [value] => decode_value(value),
        _ => Err(malformed("value field expects one vN")),
    }
}

fn encode_def(id: DefId) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol("def".into()),
        Sexp::Uint(u64::from(id.0)),
    ])
}

fn decode_def_parts(parts: &[Sexp]) -> Result<DefId, OriginCodecError> {
    match parts {
        [Sexp::Uint(n)] => {
            let id = u32::try_from(*n).map_err(|_| malformed("def id exceeds u32"))?;
            Ok(DefId(id))
        }
        [Sexp::Int(n)] => {
            let id =
                u32::try_from(*n).map_err(|_| malformed("def id must be a non-negative u32"))?;
            Ok(DefId(id))
        }
        _ => Err(malformed("def expects N")),
    }
}

fn encode_span(span: Span) -> Result<Sexp, OriginCodecError> {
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

fn decode_span_parts(parts: &[Sexp]) -> Result<Span, OriginCodecError> {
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

fn encode_bool(value: bool) -> Sexp {
    Sexp::Symbol(if value { "true" } else { "false" }.into())
}

fn decode_bool_parts(parts: &[Sexp]) -> Result<bool, OriginCodecError> {
    match parts {
        [Sexp::Symbol(word)] if word == "true" => Ok(true),
        [Sexp::Symbol(word)] if word == "false" => Ok(false),
        [Sexp::Bool(value)] => Ok(*value),
        _ => Err(malformed("expected true or false")),
    }
}

fn decode_u32_parts(parts: &[Sexp], field: &str) -> Result<u32, OriginCodecError> {
    match parts {
        [value] => decode_u32_atom(value, field),
        _ => Err(malformed(format!("{field} expects one unsigned integer"))),
    }
}

fn decode_u32_atom(value: &Sexp, field: &str) -> Result<u32, OriginCodecError> {
    match value {
        Sexp::Uint(n) => u32::try_from(*n).map_err(|_| malformed(format!("{field} exceeds u32"))),
        Sexp::Int(n) => {
            u32::try_from(*n).map_err(|_| malformed(format!("{field} must be a non-negative u32")))
        }
        _ => Err(malformed(format!("{field} must be an unsigned integer"))),
    }
}

fn decode_prefixed_handle(value: &Sexp, prefix: char) -> Result<u32, OriginCodecError> {
    let Sexp::Symbol(name) = value else {
        return Err(OriginCodecError::InvalidHandle {
            name: format!("{value:?}"),
        });
    };
    let Some(digits) = name.strip_prefix(prefix) else {
        return Err(OriginCodecError::InvalidHandle { name: name.clone() });
    };
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(OriginCodecError::InvalidHandle { name: name.clone() });
    }
    digits
        .parse::<u32>()
        .map_err(|_| OriginCodecError::InvalidHandle { name: name.clone() })
}

#[cfg(test)]
#[path = "sexp_origins_test.rs"]
mod tests;
