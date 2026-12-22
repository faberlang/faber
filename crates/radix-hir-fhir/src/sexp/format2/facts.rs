//! Format 2 semantic fact side tables: function facts, provenance, resolved uses,
//! GPU builtins, callable discipline, display tokens, and analysis stamps.

use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;
use radix_types::DefId;

use crate::artifact::{
    CaptureFactWire, CaptureModeWire, FunctionFactTableWire, FunctionFactWire,
    FunctionProvenanceTableWire, FunctionProvenanceWire, GpuBuiltinWire, ResolvedUseKeyWire,
    ResolvedUseKindWire, ResolvedUseWire, ReturnedBorrowWire,
};
use crate::{
    CallableDisciplineKeyWire, CallableDisciplineWire, DisplayTokensWire, HirArtifactError,
};

use super::record::{RecordBuilder, child, def_at, indexed};

fn def_list(defs: &[DefId], path: &str) -> Result<Sexp, HirArtifactError> {
    defs.iter()
        .enumerate()
        .map(|(index, def)| def_at(*def, &indexed(path, "defs", index)))
        .collect::<Result<Vec<_>, _>>()
        .map(Sexp::List)
}

/// Encode function facts when the table carries entries or entry facts.
pub(super) fn encode_function_facts(
    value: &FunctionFactTableWire,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    if value.entries.is_empty() && value.entry.is_none() {
        return Ok(None);
    }
    let mut entries: Vec<_> = value.entries.iter().collect();
    entries.sort_by_key(|(def_id, _)| def_id.0);
    let mut record = RecordBuilder::new("function-facts", path)?;
    if !entries.is_empty() {
        record.field(
            "entries",
            Sexp::List(
                entries
                    .into_iter()
                    .enumerate()
                    .map(|(index, (def_id, fact))| {
                        encode_fact_entry(*def_id, fact, &indexed(path, "entries", index))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    if let Some(fact) = &value.entry {
        record.field("entry", encode_fact(fact, &child(path, "entry"))?);
    }
    Ok(Some(record.build()?))
}

fn encode_fact_entry(
    def_id: DefId,
    fact: &FunctionFactWire,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("entry", path)?;
    record.field("def", def_at(def_id, &child(path, "def"))?);
    record.field("fact", encode_fact(fact, &child(path, "fact"))?);
    record.build()
}

fn encode_fact(fact: &FunctionFactWire, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("fact", path)?;
    if !fact.call_edges.is_empty() {
        let mut edges = fact.call_edges.clone();
        edges.sort_unstable_by_key(|id| id.0);
        record.field("calls", def_list(&edges, &child(path, "calls"))?);
    }
    if !fact.captures.is_empty() {
        let mut captures = fact.captures.clone();
        captures.sort_by_key(|row: &CaptureFactWire| row.def_id.0);
        record.field(
            "captures",
            Sexp::List(
                captures
                    .iter()
                    .enumerate()
                    .map(|(index, capture)| {
                        encode_capture(capture, &indexed(path, "captures", index))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    record.flag("direct-failure", fact.has_direct_failure);
    record.opt("err-ty", fact.err_ty.map(|ty| Sexp::Uint(u64::from(ty.0))));
    record.flag("is-async", fact.is_async);
    record.flag("is-generator", fact.is_generator);
    record.flag("may-fail", fact.may_fail);
    if !fact.param_modes.is_empty() {
        let mut params = fact.param_modes.clone();
        params.sort_by_key(|row| row.0.0);
        record.field(
            "parameters",
            Sexp::List(
                params
                    .iter()
                    .enumerate()
                    .map(|(index, (def_id, mode))| {
                        encode_param_mode(*def_id, *mode, &indexed(path, "parameters", index))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    record.flag("requires-await", fact.requires_await);
    record.build()
}

fn encode_capture(capture: &CaptureFactWire, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("capture", path)?;
    record.field("def", def_at(capture.def_id, &child(path, "def"))?);
    let mode = match capture.mode {
        CaptureModeWire::Read => "read",
        CaptureModeWire::Mutate => "mutate",
        CaptureModeWire::Consume => "consume",
    };
    record.field("mode", Sexp::Symbol(mode.into()));
    record.build()
}

fn encode_param_mode(
    def_id: DefId,
    mode: radix_types::SemanticParamMode,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("param-mode", path)?;
    record.field("def", def_at(def_id, &child(path, "def"))?);
    record.field("mode", crate::sexp::encode_semantic_param_mode(mode));
    record.build()
}

/// Encode borrow provenance rows when any function summary is recorded.
pub(super) fn encode_provenance(
    value: &FunctionProvenanceTableWire,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    if value.functions.is_empty() {
        return Ok(None);
    }
    let mut rows: Vec<_> = value.functions.iter().collect();
    rows.sort_by_key(|row| row.function.0);
    let mut record = RecordBuilder::new("provenance", path)?;
    record.field(
        "functions",
        Sexp::List(
            rows.iter()
                .enumerate()
                .map(|(index, row)| encode_provenance_row(row, &indexed(path, "functions", index)))
                .collect::<Result<Vec<_>, _>>()?,
        ),
    );
    Ok(Some(record.build()?))
}

fn encode_provenance_row(
    row: &FunctionProvenanceWire,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("provenance-row", path)?;
    record.field("function", def_at(row.function, &child(path, "function"))?);
    if !row.last_uses.is_empty() {
        record.field(
            "last-uses",
            Sexp::List(
                row.last_uses
                    .iter()
                    .enumerate()
                    .map(|(index, use_)| encode_last_use(*use_, &indexed(path, "last-uses", index)))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    if !row.required_regions.is_empty() {
        record.field(
            "regions",
            Sexp::List(
                row.required_regions
                    .iter()
                    .enumerate()
                    .map(|(index, region)| encode_region(*region, &indexed(path, "regions", index)))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        );
    }
    record.field(
        "returned-borrow",
        encode_returned_borrow(&row.returned_borrow, &child(path, "returned-borrow"))?,
    );
    record.build()
}

fn encode_region(
    region: crate::artifact::RegionRelationshipWire,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("region", path)?;
    record.field("from", def_at(region.from, &child(path, "from"))?);
    record.field("to", def_at(region.to, &child(path, "to"))?);
    record.build()
}

fn encode_last_use(
    use_: crate::artifact::LastUseWire,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("last-use", path)?;
    record.field("borrower", def_at(use_.borrower, &child(path, "borrower"))?);
    record.field("site", Sexp::Uint(u64::from(use_.site.0)));
    record.build()
}

fn encode_returned_borrow(
    borrow: &ReturnedBorrowWire,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    Ok(match borrow {
        ReturnedBorrowWire::None => crate::sexp::node("borrow-none", []),
        ReturnedBorrowWire::Parameter(def_id) => crate::sexp::node(
            "borrow-parameter",
            [def_at(*def_id, &child(path, "parameter"))?],
        ),
        ReturnedBorrowWire::Parameters(def_ids) => crate::sexp::node(
            "borrow-parameters",
            def_ids
                .iter()
                .enumerate()
                .map(|(index, def_id)| def_at(*def_id, &indexed(path, "parameters", index)))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ReturnedBorrowWire::Definition(def_id) => crate::sexp::node(
            "borrow-definition",
            [def_at(*def_id, &child(path, "definition"))?],
        ),
        ReturnedBorrowWire::Receiver(def_id) => crate::sexp::node(
            "borrow-receiver",
            [def_at(*def_id, &child(path, "receiver"))?],
        ),
        ReturnedBorrowWire::ReceiverAndParameters {
            receiver,
            parameters,
        } => {
            let mut items = vec![def_at(*receiver, &child(path, "receiver"))?];
            items.extend(
                parameters
                    .iter()
                    .enumerate()
                    .map(|(index, def_id)| def_at(*def_id, &indexed(path, "parameters", index)))
                    .collect::<Result<Vec<_>, _>>()?,
            );
            crate::sexp::node("borrow-receiver-and-parameters", items)
        }
    })
}

/// Encode resolved-use rows when any are recorded.
pub(super) fn encode_resolved_uses(
    uses: &[ResolvedUseWire],
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    if uses.is_empty() {
        return Ok(None);
    }
    let mut record = RecordBuilder::new("resolved-uses", path)?;
    record.field(
        "uses",
        Sexp::List(
            uses.iter()
                .enumerate()
                .map(|(index, use_)| encode_resolved_use(use_, &indexed(path, "uses", index)))
                .collect::<Result<Vec<_>, _>>()?,
        ),
    );
    Ok(Some(record.build()?))
}

fn encode_resolved_use(use_: &ResolvedUseWire, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("use", path)?;
    if let Some(enclosing) = use_.enclosing {
        record.field("enclosing", def_at(enclosing, &child(path, "enclosing"))?);
    }
    let key = match &use_.key {
        ResolvedUseKeyWire::Local(def_id) => def_at(*def_id, &child(path, "key"))?,
        ResolvedUseKeyWire::Portable(name) => {
            crate::sexp::node("portable", [Sexp::Str(name.clone())])
        }
    };
    record.field("key", key);
    let kind = match use_.kind {
        ResolvedUseKindWire::Path => "path",
        ResolvedUseKindWire::Call => "call",
        ResolvedUseKindWire::MethodCall => "method-call",
        ResolvedUseKindWire::TypeRef => "type-ref",
        ResolvedUseKindWire::ImportBinding => "import-binding",
    };
    record.field("kind", Sexp::Symbol(kind.into()));
    if let Some(local) = use_.local {
        record.field("local", def_at(local, &child(path, "local"))?);
    }
    record.build()
}

fn gpu_builtin_name(value: GpuBuiltinWire) -> &'static str {
    match value {
        GpuBuiltinWire::GlobalInvocationX => "global-invocation-x",
        GpuBuiltinWire::GlobalInvocationY => "global-invocation-y",
        GpuBuiltinWire::GlobalInvocationZ => "global-invocation-z",
        GpuBuiltinWire::GlobalInvocationId => "global-invocation-id",
        GpuBuiltinWire::WorkgroupIdX => "workgroup-id-x",
        GpuBuiltinWire::WorkgroupIdY => "workgroup-id-y",
        GpuBuiltinWire::WorkgroupIdZ => "workgroup-id-z",
        GpuBuiltinWire::WorkgroupId => "workgroup-id",
        GpuBuiltinWire::LocalInvocationIdX => "local-invocation-id-x",
        GpuBuiltinWire::LocalInvocationIdY => "local-invocation-id-y",
        GpuBuiltinWire::LocalInvocationIdZ => "local-invocation-id-z",
        GpuBuiltinWire::LocalInvocationId => "local-invocation-id",
        GpuBuiltinWire::WorkgroupSizeX => "workgroup-size-x",
        GpuBuiltinWire::WorkgroupSizeY => "workgroup-size-y",
        GpuBuiltinWire::WorkgroupSizeZ => "workgroup-size-z",
    }
}

/// Encode GPU builtin assignment rows when any are recorded.
pub(super) fn encode_gpu_builtins(
    rows: &[(DefId, GpuBuiltinWire)],
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    if rows.is_empty() {
        return Ok(None);
    }
    let mut rows = rows.to_vec();
    rows.sort_by_key(|(def_id, _)| def_id.0);
    let mut record = RecordBuilder::new("gpu-builtins", path)?;
    record.field(
        "builtins",
        Sexp::List(
            rows.iter()
                .enumerate()
                .map(|(index, (def_id, builtin))| {
                    let row_path = indexed(path, "builtins", index);
                    let mut row = RecordBuilder::new("builtin", &row_path)?;
                    row.field("def", def_at(*def_id, &child(&row_path, "def"))?);
                    row.field("name", Sexp::Symbol(gpu_builtin_name(*builtin).into()));
                    row.build()
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    );
    Ok(Some(record.build()?))
}

/// Encode callable discipline rows when any are recorded.
pub(super) fn encode_callable_discipline(
    rows: &[CallableDisciplineWire],
    interner: &Interner,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    if rows.is_empty() {
        return Ok(None);
    }
    let mut record = RecordBuilder::new("callable-discipline", path)?;
    record.field(
        "rows",
        Sexp::List(
            rows.iter()
                .enumerate()
                .map(|(index, row)| {
                    encode_discipline_row(row, interner, &indexed(path, "rows", index))
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    );
    Ok(Some(record.build()?))
}

fn encode_discipline_row(
    row: &CallableDisciplineWire,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("discipline-row", path)?;
    record.flag("authored-pure", row.authored_pure);
    record.flag("authored-static", row.authored_static);
    let key = match row.key {
        CallableDisciplineKeyWire::Function(def_id) => {
            crate::sexp::node("callable-function", [def_at(def_id, &child(path, "key"))?])
        }
        CallableDisciplineKeyWire::Method(owner, name) => crate::sexp::node(
            "callable-method",
            [
                def_at(owner, &child(path, "key"))?,
                crate::sexp::encode_symbol(name, interner),
            ],
        ),
        CallableDisciplineKeyWire::InterfaceMethod(owner, name) => crate::sexp::node(
            "callable-interface-method",
            [
                def_at(owner, &child(path, "key"))?,
                crate::sexp::encode_symbol(name, interner),
            ],
        ),
        CallableDisciplineKeyWire::Closure(id) => {
            crate::sexp::node("callable-closure", [Sexp::Uint(u64::from(id.0))])
        }
    };
    record.field("key", key);
    record.flag("settled-pure", row.settled_pure);
    record.flag("settled-static", row.settled_static);
    record.build()
}

/// Encode non-default display tokens; default English tokens stay omitted.
pub(super) fn encode_display_tokens(
    tokens: &DisplayTokensWire,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    let defaults = tokens.true_ == "true"
        && tokens.false_ == "false"
        && tokens.none == "none"
        && tokens.tuple == "tuple";
    if defaults {
        return Ok(None);
    }
    let mut record = RecordBuilder::new("display-tokens", path)?;
    record.opt(
        "false",
        (tokens.false_ != "false").then(|| Sexp::Str(tokens.false_.clone())),
    );
    record.opt(
        "none",
        (tokens.none != "none").then(|| Sexp::Str(tokens.none.clone())),
    );
    record.opt(
        "true",
        (tokens.true_ != "true").then(|| Sexp::Str(tokens.true_.clone())),
    );
    record.opt(
        "tuple",
        (tokens.tuple != "tuple").then(|| Sexp::Str(tokens.tuple.clone())),
    );
    Ok(Some(record.build()?))
}

/// Encode the persisted analysis coherence stamp; zero stays omitted.
pub(super) fn encode_analysis_stamp(
    stamp: u64,
    path: &str,
) -> Result<Option<Sexp>, HirArtifactError> {
    if stamp == 0 {
        return Ok(None);
    }
    let mut record = RecordBuilder::new("analysis-stamp", path)?;
    record.field("value", Sexp::Uint(stamp));
    Ok(Some(record.build()?))
}
