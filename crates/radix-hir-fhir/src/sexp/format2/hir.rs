//! Format 2 core HIR records: module, item, function, parameter, block,
//! statement, local, argument, and store.

use radix_hir::{
    HirBlock, HirBlockEnd, HirBreakableKind, HirCallArg, HirFunction, HirItem, HirItemKind,
    HirLocal, HirLocalSize, HirModule, HirParam, HirParamMode, HirStatement, HirStatementKind,
    HirStoreKind, HirStoreSite,
};
use radix_lexer::{Interner, Symbol};
use radix_sexp::sexp::Sexp;
use radix_syntax::CallablePosture;
use radix_types::DefId;

use crate::HirArtifactError;

use super::expr::encode_expression;
use super::meta::encode_type_id;
use super::record::{RecordBuilder, child, fail, indexed};

fn list_field(items: Vec<Sexp>) -> Option<Sexp> {
    if items.is_empty() {
        None
    } else {
        Some(Sexp::List(items))
    }
}

fn def_at(value: DefId, path: &str) -> Result<Sexp, HirArtifactError> {
    crate::sexp::encode_def_id(value)
        .map_err(|error| fail(path, format!("invalid definition identity: {error}")))
}

fn encode_breakable(value: HirBreakableKind) -> Sexp {
    Sexp::Symbol(
        match value {
            HirBreakableKind::Do => "do",
            HirBreakableKind::DoAll => "all",
            HirBreakableKind::DoBatch => "batch",
            HirBreakableKind::DoDevice => "device",
            HirBreakableKind::DoEligible => "eligible",
        }
        .into(),
    )
}

fn encode_param_mode(value: HirParamMode) -> Option<Sexp> {
    match value {
        HirParamMode::Owned => None,
        HirParamMode::Ref => Some(Sexp::Symbol("ref".into())),
        HirParamMode::Mut => Some(Sexp::Symbol("mut".into())),
        HirParamMode::From => Some(Sexp::Symbol("from".into())),
        HirParamMode::Axis => Some(Sexp::Symbol("axis".into())),
    }
}

fn encode_local_size(value: HirLocalSize) -> Option<Sexp> {
    match value {
        HirLocalSize::None => None,
        HirLocalSize::Runtime => Some(Sexp::Symbol("runtime".into())),
        HirLocalSize::Static => Some(Sexp::Symbol("static".into())),
    }
}

fn encode_store_kind(value: HirStoreKind) -> Sexp {
    Sexp::Symbol(
        match value {
            HirStoreKind::Declaration => "declaration",
            HirStoreKind::Assignment => "assignment",
            HirStoreKind::Argument => "argument",
            HirStoreKind::ParameterDefault => "parameter-default",
            HirStoreKind::Return => "return",
            HirStoreKind::Yield => "yield",
            HirStoreKind::Throw => "throw",
            HirStoreKind::Field => "field",
            HirStoreKind::Element => "element",
            HirStoreKind::TuplePosition => "tuple-position",
            HirStoreKind::ConversionDefault => "conversion-default",
            HirStoreKind::AwaitBinding => "await-binding",
        }
        .into(),
    )
}

fn encode_posture(value: CallablePosture) -> Option<Sexp> {
    match value {
        CallablePosture::SyncFinite => None,
        CallablePosture::AsyncFinite => Some(Sexp::Symbol("async-finite".into())),
        CallablePosture::SyncStream => Some(Sexp::Symbol("sync-stream".into())),
        CallablePosture::AsyncStream => Some(Sexp::Symbol("async-stream".into())),
    }
}

fn item_kind_name(kind: &HirItemKind) -> &'static str {
    match kind {
        HirItemKind::Function(_) => "function",
        HirItemKind::Struct(_) => "struct",
        HirItemKind::Enum(_) => "enum",
        HirItemKind::Interface(_) => "interface",
        HirItemKind::TypeAlias(_) => "type-alias",
        HirItemKind::Schema(_) => "schema",
        HirItemKind::Constant(_) => "constant",
        HirItemKind::Space(_) => "space",
        HirItemKind::Import(_) => "import",
    }
}

fn statement_kind_name(kind: &HirStatementKind) -> &'static str {
    match kind {
        HirStatementKind::Local(_) => "local",
        HirStatementKind::Expr(_) => "expr",
        HirStatementKind::Return(_) => "return",
        HirStatementKind::ReturnThread(_) => "return-thread",
        HirStatementKind::ReduceNext(_) => "reduce-next",
        HirStatementKind::ReduceStop => "reduce-stop",
        HirStatementKind::UnsupportedReduceStop => "unsupported-reduce-stop",
        HirStatementKind::Break(None) => "break",
        HirStatementKind::Break(Some(_)) => "break-targeted",
        HirStatementKind::Continue(None) => "continue",
        HirStatementKind::Continue(Some(_)) => "continue-targeted",
        HirStatementKind::Pass => "pass",
        HirStatementKind::IncDec(_) => "inc-dec",
        HirStatementKind::Guard(_) => "guard",
    }
}

/// Encode one module record and its items/entry.
pub(super) fn encode_module(
    module: &HirModule,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    if !module.entry_annotations.is_empty() {
        return Err(fail(
            &child(path, "entry-annotations"),
            "entry annotations are outside the format 2 spike subset",
        ));
    }
    let mut record = RecordBuilder::new("module", path)?;
    if let Some(entry) = &module.entry {
        record.field(
            "entry",
            encode_block(entry, interner, &child(path, "entry"))?,
        );
    }
    record.opt(
        "entry-args-name",
        module
            .entry_args_name
            .map(|name| crate::sexp::encode_symbol(name, interner)),
    );
    record.flag("entry-is-async", module.entry_is_async);
    let items = module
        .items
        .iter()
        .enumerate()
        .map(|(index, item)| encode_item(item, interner, &indexed(path, "items", index)))
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("items", list_field(items));
    record.build()
}

fn encode_item(item: &HirItem, interner: &Interner, path: &str) -> Result<Sexp, HirArtifactError> {
    if !item.annotations.is_empty() {
        return Err(fail(
            &child(path, "annotations"),
            "item annotations are outside the format 2 spike subset",
        ));
    }
    let kind = match &item.kind {
        HirItemKind::Function(function) => {
            encode_function(function, interner, &child(path, "kind/function"))?
        }
        HirItemKind::Space(space) => encode_space(space, interner, &child(path, "kind/space"))?,
        other => {
            return Err(fail(
                &child(path, "kind"),
                format!(
                    "unsupported item kind `{}` in format 2 spike",
                    item_kind_name(other)
                ),
            ));
        }
    };
    let mut record = RecordBuilder::new("item", path)?;
    record.field("def", def_at(item.def_id, &child(path, "def"))?);
    record.field("id", Sexp::Uint(u64::from(item.id.0)));
    record.field("kind", kind);
    record.field("span", crate::sexp::encode_span(item.span));
    record.build()
}

fn encode_function(
    function: &HirFunction,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    if !function.type_params.is_empty() {
        return Err(fail(
            &child(path, "type-params"),
            "generic parameters are outside the format 2 spike subset",
        ));
    }
    if function.test.is_some() {
        return Err(fail(
            &child(path, "test"),
            "test metadata is outside the format 2 spike subset",
        ));
    }
    let mut record = RecordBuilder::new("function", path)?;
    if let Some(body) = &function.body {
        record.field("body", encode_block(body, interner, &child(path, "body"))?);
    }
    if let Some(cli_args) = &function.cli_args {
        record.field(
            "cli-args",
            encode_parameter(cli_args, interner, &child(path, "cli-args"))?,
        );
    }
    record.opt("err-ty", function.err_ty.map(encode_type_id));
    record.flag("field-walk-instance", function.field_walk_instance);
    record.flag("field-walk-template", function.field_walk_template);
    record.flag("is-arena", function.is_arena);
    record.flag("is-async", function.is_async);
    record.flag("is-capturing", function.is_capturing);
    record.flag("is-generator", function.is_generator);
    record.flag("is-kernel", function.is_kernel);
    record.flag("is-pure", function.is_pure);
    record.flag("is-readonly", function.is_readonly);
    record.flag("is-static", function.is_static);
    record.field("name", crate::sexp::encode_symbol(function.name, interner));
    let params = function
        .params
        .iter()
        .enumerate()
        .map(|(index, param)| {
            encode_parameter(param, interner, &indexed(path, "parameters", index))
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("parameters", list_field(params));
    record.opt("posture", encode_posture(function.posture));
    record.opt("ret-ty", function.ret_ty.map(encode_type_id));
    record.build()
}

fn encode_parameter(
    parameter: &HirParam,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("parameter", path)?;
    record.field("def", def_at(parameter.def_id, &child(path, "def"))?);
    if let Some(default) = &parameter.default {
        record.field(
            "default",
            encode_expression(default, interner, &child(path, "default"))?,
        );
    }
    record.opt("mode", encode_param_mode(parameter.mode));
    record.field("name", crate::sexp::encode_symbol(parameter.name, interner));
    record.flag("optional", parameter.optional);
    record.field("span", crate::sexp::encode_span(parameter.span));
    record.flag("sponte", parameter.sponte);
    record.field("ty", encode_type_id(parameter.ty));
    record.build()
}

fn encode_block(
    block: &HirBlock,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("block", path)?;
    record.opt("breakable", block.breakable.map(encode_breakable));
    if let Some(end) = &block.end {
        record.field("end", encode_block_end(end, &child(path, "end"))?);
    }
    if let Some(expr) = &block.expr {
        record.field(
            "expr",
            encode_expression(expr, interner, &child(path, "expr"))?,
        );
    }
    record.flag("pure", block.discipline.pure);
    record.flag("readonly", block.discipline.readonly);
    record.field("span", crate::sexp::encode_span(block.span));
    let statements = block
        .statements
        .iter()
        .enumerate()
        .map(|(index, statement)| {
            encode_statement(statement, interner, &indexed(path, "statements", index))
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("statements", list_field(statements));
    record.flag("static", block.discipline.r#static);
    record.build()
}

fn encode_block_end(end: &HirBlockEnd, path: &str) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("end", path)?;
    record.field("id", Sexp::Uint(u64::from(end.id.0)));
    record.field("span", crate::sexp::encode_span(end.span));
    record.build()
}

fn encode_statement(
    statement: &HirStatement,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let kind_path = child(path, "kind");
    let kind = match &statement.kind {
        HirStatementKind::Local(local) => {
            encode_local(local, interner, &child(&kind_path, "local"))?
        }
        HirStatementKind::Return(value) => {
            let return_path = child(&kind_path, "return");
            let mut record = RecordBuilder::new("return", &return_path)?;
            if let Some(value) = value {
                record.field(
                    "value",
                    encode_expression(value, interner, &child(&return_path, "value"))?,
                );
            }
            record.build()?
        }
        HirStatementKind::Expr(expr) => crate::sexp::node(
            "expr",
            [encode_expression(
                expr,
                interner,
                &child(&kind_path, "expr"),
            )?],
        ),
        other => {
            return Err(fail(
                &kind_path,
                format!(
                    "unsupported statement kind `{}` in format 2 spike",
                    statement_kind_name(other)
                ),
            ));
        }
    };
    let mut record = RecordBuilder::new("statement", path)?;
    record.field("id", Sexp::Uint(u64::from(statement.id.0)));
    record.field("kind", kind);
    record.field("span", crate::sexp::encode_span(statement.span));
    record.build()
}

fn encode_local(
    local: &HirLocal,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("local", path)?;
    if let Some(store) = &local.await_store {
        record.field(
            "await-store",
            encode_store(store, interner, &child(path, "await-store"))?,
        );
    }
    record.field("def", def_at(local.def_id, &child(path, "def"))?);
    if let Some(init) = &local.init {
        record.field(
            "init",
            encode_expression(init, interner, &child(path, "init"))?,
        );
    }
    record.flag("is-await", local.is_await);
    record.flag("mutable", local.mutable);
    record.field("name", crate::sexp::encode_symbol(local.name, interner));
    record.flag("runtime-provided", local.runtime_provided);
    record.opt("size", encode_local_size(local.size));
    record.opt("ty", local.ty.map(encode_type_id));
    record.build()
}

pub(super) fn encode_store(
    store: &HirStoreSite,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("store", path)?;
    record.opt(
        "inferred-from",
        store.inferred_from.map(crate::sexp::encode_span),
    );
    record.opt(
        "inferred-text",
        store
            .inferred_text
            .as_ref()
            .map(|text| Sexp::Str(text.to_string())),
    );
    record.field("kind", encode_store_kind(store.kind));
    record.opt(
        "slot",
        store
            .slot
            .map(|symbol| crate::sexp::encode_symbol(symbol, interner)),
    );
    record.build()
}

/// Encode one call argument record.
pub(super) fn encode_argument(
    argument: &HirCallArg,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("argument", path)?;
    record.field(
        "expr",
        encode_expression(&argument.expr, interner, &child(path, "expr"))?,
    );
    record.opt(
        "marker",
        argument.marker.map(|marker| {
            use radix_hir::HirArgMarker;
            Sexp::Symbol(
                match marker {
                    HirArgMarker::Ref => "ref",
                    HirArgMarker::Mut => "mut",
                    HirArgMarker::Own => "own",
                    HirArgMarker::Copy => "copy",
                    HirArgMarker::Axis => "axis",
                }
                .into(),
            )
        }),
    );
    record.opt(
        "name",
        argument
            .name
            .map(|name: Symbol| crate::sexp::encode_symbol(name, interner)),
    );
    record.field("span", crate::sexp::encode_span(argument.span));
    record.flag("spread", argument.spread);
    record.build()
}

fn encode_space(
    space: &radix_hir::HirSpaceDecl,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("space-decl", path)?;

    let axes = space
        .axes
        .iter()
        .enumerate()
        .map(|(index, axis)| {
            encode_space_axis(
                axis,
                interner,
                &indexed(&child(path, "axes"), "axis", index),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("axes", list_field(axes));

    let mut axis_lookup: Vec<(Symbol, DefId)> =
        space.axis_lookup.iter().map(|(k, d)| (*k, *d)).collect();
    axis_lookup.sort_by(|(la, ld), (ra, rd)| {
        interner
            .resolve(*la)
            .cmp(interner.resolve(*ra))
            .then(ld.0.cmp(&rd.0))
    });
    let axis_lookup_sexps = axis_lookup
        .iter()
        .enumerate()
        .map(|(index, (sym, def))| {
            encode_space_lookup(
                *sym,
                *def,
                interner,
                &indexed(&child(path, "axis-lookup"), "entry", index),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("axis-lookup", list_field(axis_lookup_sexps));

    let constraints = space
        .constraints
        .iter()
        .enumerate()
        .map(|(index, constraint)| {
            encode_space_constraint(
                constraint,
                interner,
                &indexed(&child(path, "constraints"), "constraint", index),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("constraints", list_field(constraints));

    if let Some(derived) = &space.derived {
        record.field(
            "derived",
            encode_space_expr(derived, interner, &child(path, "derived"))?,
        );
    }

    let mut method_lookup: Vec<(Symbol, DefId)> =
        space.method_lookup.iter().map(|(k, d)| (*k, *d)).collect();
    method_lookup.sort_by(|(la, ld), (ra, rd)| {
        interner
            .resolve(*la)
            .cmp(interner.resolve(*ra))
            .then(ld.0.cmp(&rd.0))
    });
    let method_lookup_sexps = method_lookup
        .iter()
        .enumerate()
        .map(|(index, (sym, def))| {
            encode_space_lookup(
                *sym,
                *def,
                interner,
                &indexed(&child(path, "method-lookup"), "entry", index),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("method-lookup", list_field(method_lookup_sexps));

    let methods = space
        .methods
        .iter()
        .enumerate()
        .map(|(index, method)| {
            encode_space_method(
                method,
                interner,
                &indexed(&child(path, "methods"), "method", index),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("methods", list_field(methods));

    record.field("name", crate::sexp::encode_symbol(space.name, interner));

    let type_params = space
        .type_params
        .iter()
        .map(|param| crate::sexp::encode_hir_type_param(param, interner))
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("type-params", list_field(type_params));
    record.opt(
        "witness-kinds",
        list_field(
            space
                .witness_kinds
                .iter()
                .map(|kind| match kind {
                    None => Sexp::Nil,
                    Some(radix_syntax::SpaceParamKind::Space) => Sexp::Symbol("space".into()),
                    Some(radix_syntax::SpaceParamKind::Point) => Sexp::Symbol("point".into()),
                })
                .collect(),
        ),
    );
    record.opt(
        "value-params",
        list_field(
            space
                .value_params
                .iter()
                .enumerate()
                .map(|(index, param)| {
                    encode_parameter(param, interner, &indexed(path, "value-params", index))
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
    );

    record.build()
}

fn encode_space_lookup(
    name: Symbol,
    def: DefId,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("space-lookup", path)?;
    record.field("def", def_at(def, &child(path, "def"))?);
    record.field("name", crate::sexp::encode_symbol(name, interner));
    record.build()
}

fn encode_space_annotations(
    annotations: &[radix_hir::HirAnnotation],
    interner: &Interner,
    path: &str,
) -> Result<Vec<Sexp>, HirArtifactError> {
    annotations
        .iter()
        .enumerate()
        .map(|(index, annotation)| {
            let ann_path = indexed(path, "annotation", index);
            crate::sexp::encode_hir_annotation(annotation, interner, &|expr| {
                encode_expression(expr, interner, &child(&ann_path, "expr"))
            })
        })
        .collect()
}

fn encode_space_axis(
    axis: &radix_hir::HirSpaceAxis,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("space-axis", path)?;
    let annotations =
        encode_space_annotations(&axis.annotations, interner, &child(path, "annotations"))?;
    record.opt("annotations", list_field(annotations));
    record.field("def", def_at(axis.def_id, &child(path, "def"))?);
    record.field(
        "domain",
        encode_expression(&axis.domain, interner, &child(path, "domain"))?,
    );
    record.field("name", crate::sexp::encode_symbol(axis.name, interner));
    record.field("order", Sexp::Uint(u64::from(axis.order)));
    record.field("span", crate::sexp::encode_span(axis.span));
    record.field("ty", encode_type_id(axis.ty));
    record.build()
}

fn encode_space_constraint(
    constraint: &radix_hir::HirSpaceConstraint,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("space-constraint", path)?;
    let annotations = encode_space_annotations(
        &constraint.annotations,
        interner,
        &child(path, "annotations"),
    )?;
    record.opt("annotations", list_field(annotations));
    record.field(
        "polarity",
        crate::sexp::encode_space_constraint_polarity(constraint.polarity),
    );
    record.field(
        "predicate",
        encode_expression(&constraint.predicate, interner, &child(path, "predicate"))?,
    );
    record.field("span", crate::sexp::encode_span(constraint.span));
    record.build()
}

fn encode_space_method(
    method: &radix_hir::HirSpaceMethod,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    let mut record = RecordBuilder::new("space-method", path)?;
    let annotations =
        encode_space_annotations(&method.annotations, interner, &child(path, "annotations"))?;
    record.opt("annotations", list_field(annotations));
    let deps_path = child(path, "axis-deps");
    let axis_deps = method
        .axis_deps
        .iter()
        .enumerate()
        .map(|(index, dep)| def_at(*dep, &indexed(&deps_path, "def", index)))
        .collect::<Result<Vec<_>, _>>()?;
    record.opt("axis-deps", list_field(axis_deps));
    record.field(
        "body",
        encode_expression(&method.body, interner, &child(path, "body"))?,
    );
    record.field("def", def_at(method.def_id, &child(path, "def"))?);
    record.field("name", crate::sexp::encode_symbol(method.name, interner));
    record.field("ret-ty", encode_type_id(method.ret_ty));
    record.field("span", crate::sexp::encode_span(method.span));
    record.build()
}

pub(super) fn encode_space_expr(
    expr: &radix_hir::HirSpaceExpr,
    interner: &Interner,
    path: &str,
) -> Result<Sexp, HirArtifactError> {
    use radix_hir::HirSpaceExprKind as K;

    let kind_path = child(path, "kind");
    let kind = match &expr.kind {
        K::Relation { left, right } => {
            let relation_path = child(&kind_path, "space-relation");
            let mut record = RecordBuilder::new("space-relation", &relation_path)?;
            record.field(
                "left",
                encode_space_expr(left, interner, &child(&relation_path, "left"))?,
            );
            record.field(
                "right",
                encode_space_expr(right, interner, &child(&relation_path, "right"))?,
            );
            record.build()?
        }
        K::Mapping { domain, codomain } => {
            let mapping_path = child(&kind_path, "space-mapping");
            let mut record = RecordBuilder::new("space-mapping", &mapping_path)?;
            record.field(
                "domain",
                encode_space_expr(domain, interner, &child(&mapping_path, "domain"))?,
            );
            record.field(
                "codomain",
                encode_space_expr(codomain, interner, &child(&mapping_path, "codomain"))?,
            );
            record.build()?
        }
        K::Named { def_id, path: segs } => {
            let named_path = child(&kind_path, "space-named");
            let mut record = RecordBuilder::new("space-named", &named_path)?;
            if let Some(def) = def_id {
                record.field("def", def_at(*def, &child(&named_path, "def"))?);
            }
            record.field(
                "path",
                Sexp::List(
                    segs.iter()
                        .map(|sym| crate::sexp::encode_symbol(*sym, interner))
                        .collect(),
                ),
            );
            record.build()?
        }
        K::Paren(inner) => {
            let paren_path = child(&kind_path, "space-paren");
            let mut record = RecordBuilder::new("space-paren", &paren_path)?;
            record.field(
                "expr",
                encode_space_expr(inner, interner, &child(&paren_path, "expr"))?,
            );
            record.build()?
        }
        K::Apply { base, args } => {
            let apply_path = child(&kind_path, "space-apply");
            let mut record = RecordBuilder::new("space-apply", &apply_path)?;
            record.field(
                "base",
                encode_space_expr(base, interner, &child(&apply_path, "base"))?,
            );
            record.opt(
                "args",
                list_field(
                    args.iter()
                        .enumerate()
                        .map(|(index, arg)| {
                            encode_expression(arg, interner, &indexed(&apply_path, "args", index))
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            );
            record.build()?
        }
        K::Binder {
            op,
            binder_def_id,
            binder,
            binder_span,
            domain,
            body,
        } => {
            let binder_path = child(&kind_path, "space-binder");
            let mut record = RecordBuilder::new("space-binder", &binder_path)?;
            record.field(
                "op",
                Sexp::Symbol(
                    match op {
                        radix_syntax::SpaceBinderOp::Sum => "sum",
                        radix_syntax::SpaceBinderOp::Product => "product",
                    }
                    .into(),
                ),
            );
            record.field(
                "binder-def",
                def_at(*binder_def_id, &child(&binder_path, "binder-def"))?,
            );
            record.field("binder", crate::sexp::encode_symbol(*binder, interner));
            record.field("binder-span", crate::sexp::encode_span(*binder_span));
            record.field(
                "domain",
                encode_space_expr(domain, interner, &child(&binder_path, "domain"))?,
            );
            record.field(
                "body",
                encode_space_expr(body, interner, &child(&binder_path, "body"))?,
            );
            record.build()?
        }
        K::Specialize { base, args } => {
            let spec_path = child(&kind_path, "space-specialize");
            let mut record = RecordBuilder::new("space-specialize", &spec_path)?;
            let encoded_args = args
                .iter()
                .map(|arg| crate::sexp::encode_applied_arg(arg, interner))
                .collect();
            record.opt("args", list_field(encoded_args));
            record.field(
                "base",
                encode_space_expr(base, interner, &child(&spec_path, "base"))?,
            );
            record.build()?
        }
        K::Refine { base, constraints } => {
            let refine_path = child(&kind_path, "space-refine");
            let mut record = RecordBuilder::new("space-refine", &refine_path)?;
            record.field(
                "base",
                encode_space_expr(base, interner, &child(&refine_path, "base"))?,
            );
            let encoded_constraints = constraints
                .iter()
                .enumerate()
                .map(|(index, c)| {
                    encode_space_constraint(
                        c,
                        interner,
                        &indexed(&child(&refine_path, "constraints"), "constraint", index),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            record.opt("constraints", list_field(encoded_constraints));
            record.build()?
        }
        K::Binary { left, op, right } => {
            let bin_path = child(&kind_path, "space-binary");
            let mut record = RecordBuilder::new("space-binary", &bin_path)?;
            record.field(
                "left",
                encode_space_expr(left, interner, &child(&bin_path, "left"))?,
            );
            record.field("op", crate::sexp::encode_space_bin_op(*op));
            record.field(
                "right",
                encode_space_expr(right, interner, &child(&bin_path, "right"))?,
            );
            record.build()?
        }
    };

    let mut record = RecordBuilder::new("space-expr", path)?;
    record.field("id", Sexp::Uint(u64::from(expr.id.0)));
    record.field("kind", kind);
    record.field("span", crate::sexp::encode_span(expr.span));
    record.build()
}
