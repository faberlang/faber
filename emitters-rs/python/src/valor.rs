//! The `valor` dynamic carrier: boxing, unboxing and display.
//!
//! A scalar boxes as itself (Python's own int/float/str/bool/None), so the
//! scalar rows are identities and only the read rows check a payload. A
//! composite keeps its shape behind the carrier: a `lista`/`tabula`/`octeti`
//! is a Python list/dict of boxed elements, and a `genus` instance is a
//! [`_FaberValorGenus`] wrapper (kind string plus field payloads in
//! declaration order) so `valor is Genus` and `valor ↦ Genus` keep the
//! nominal identity a plain dict would lose.
//!
//! Every composite row is shape-directed: the emitter lowers the static type
//! to a shape tuple (`("i", …)` an integer payload, `("n",)` any integer for
//! `inf`, `("f",)` a float, `("s",)` text, `("a",)` ascii, `("b",)` a bool, `("l", h)`
//! a list, `("m", h)` a map, `("c", h)` a set, and `("g", kind, names,
//! shapes, class, defaulted-fields, zeroable-fields)` a genus)
//! and one helper walks it, following the MIR runner row for row: an integer
//! payload converts to a sized integer destination exactly when it sits
//! inside that width's own range (`("i", lo, hi)` carries the bounds; need
//! 25d05022, CTO ruling 2026-10-15) and to a bare `int` destination when it
//! sits inside `i64` (the tag law operatores/inf-est pins: `is int` ⇔
//! `is int<w>` ⇔ `↦ int` succeeds), then passes through unchanged; a float
//! destination widens an integer payload; anything else mismatches, takes the
//! `⊥` recovery and, without one, raises `FaberError` for `cape` to catch.
//! The genus tuple ends with the fields' JSON wire keys (`@ json` `nomen`,
//! else the declared name): a dict read looks up the wire key and constructs
//! with the declared name.

use crate::PythonCodegen;
use crate::arith::{peel, peel_type};
use crate::error::not_yet;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirConversionTarget, HirExpression, HirExpressionKind, HirModule};
use radix_types::{NumericWidth, Primitive, Type, TypeId};

/// Which value runtime pieces a unit needs.
#[derive(Default, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct ValorUse {
    /// `_faber_valor_box` (a composite boxes through a shape).
    pub box_: bool,
    /// `_faber_valor_convert`/`_faber_valor_unbox` (a typed read through a
    /// shape; raises `FaberError`, so the error class is needed too).
    pub unbox: bool,
    /// `_faber_valor_kind_is` (a `valor is Genus` tag test).
    pub kind: bool,
    /// `_faber_valor_show` (a value-typed value prints).
    pub show: bool,
}

impl ValorUse {
    /// Whether the unit needs the `FaberError` class for these rows.
    pub(crate) fn needs_faber_error(self) -> bool {
        self.unbox
    }

    /// Whether any value runtime piece is needed.
    fn any(self) -> bool {
        self.box_ || self.unbox || self.kind || self.show
    }
}

/// Whether a peeled type is the dynamic carrier itself. `json` is the same
/// runtime JSON-shaped carrier, so it shares the box/unbox/display rows.
fn is_valor(ty: &Type) -> bool {
    matches!(ty, Type::Primitive(Primitive::Value | Primitive::Json))
}

/// Whether a peeled type is the carrier or a nullable carrier: reading a
/// `value ∪ none` fails on the absent payload like any other mismatch (a
/// `None` is no integer, text or bool payload).
fn is_valor_source(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    match codegen.types.get(ty) {
        Type::Primitive(Primitive::Value | Primitive::Json) => true,
        Type::Option(inner) => is_valor(peel_type(codegen, *inner)),
        Type::Ref(_, inner) => is_valor_source(codegen, *inner),
        _ => false,
    }
}

/// The shape of an unboxing destination, or `None` when this backend does not
/// read the type out of a value. A genus shape carries the class object so
/// reconstruction is one keyword call.
fn unbox_shape(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<String> {
    let ty = peel(codegen, ty);
    match peel_type(codegen, ty) {
        Type::Primitive(Primitive::Value | Primitive::Json) => Some("(\"v\",)".to_owned()),
        Type::Primitive(Primitive::Int) => Some(i64_shape()),
        Type::SizedNumeric(Primitive::Int, width) => Some(match width.integer_range() {
            // A sized integer destination carries its own magnitude bounds:
            // `valor ↦ u8` gates on `0..=255`, never the `i64` carrier.
            Some((lo, hi)) => format!("(\"i\", {lo}, {hi})"),
            None if width.is_unbounded() => "(\"n\",)".to_owned(),
            None => i64_shape(),
        }),
        Type::Primitive(Primitive::String) => Some("(\"s\",)".to_owned()),
        Type::Primitive(Primitive::Ascii) => Some("(\"a\",)".to_owned()),
        Type::Primitive(Primitive::Bool) => Some("(\"b\",)".to_owned()),
        // Only the `f64` row is admitted: a sized float would need that
        // width's rounding, which no corpus row pins.
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some("(\"f\",)".to_owned()),
        // An `instans` boxes as its RFC3339 text and reads back through the
        // declared precision (runner `conversio/scalar.rs`).
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => Some(format!(
            "(\"t\", {})",
            crate::instans::precision(codegen, ty)
        )),
        Type::Array(element) | Type::BoundedArray { element, .. } => {
            let inner = unbox_shape(codegen, *element)?;
            Some(format!("(\"l\", {inner})"))
        }
        Type::BoundedBytes { .. } => Some(format!("(\"l\", {})", i64_shape())),
        Type::Map(_, value) => {
            let inner = unbox_shape(codegen, *value)?;
            Some(format!("(\"m\", {inner})"))
        }
        Type::Set(element) => {
            let inner = unbox_shape(codegen, *element)?;
            Some(format!("(\"c\", {inner})"))
        }
        Type::Struct(def_id) => {
            let (kind, names, shapes, defaulted, zeroable, keys) = genus_shape(codegen, *def_id)?;
            let class = codegen.resolve_def(*def_id).ok()?;
            Some(format!(
                "(\"g\", \"{kind}\", {names}, {shapes}, {class}, {defaulted}, {zeroable}, {keys})"
            ))
        }
        _ => None,
    }
}

/// The bare-`int` read shape (and the decimal-width fallback): the payload
/// gates on `i64` membership and passes through (the tag law of
/// operatores/inf-est).
fn i64_shape() -> String {
    "(\"i\", -(1 << 63), (1 << 63) - 1)".to_owned()
}

/// The `(kind, names, shapes)` triple of a genus shape, in declaration
/// order.
fn genus_shape(
    codegen: &PythonCodegen<'_>,
    def_id: radix_hir::DefId,
) -> Option<(String, String, String, String, String, String)> {
    let fields = codegen.struct_fields(def_id);
    if fields.is_empty() {
        return None;
    }
    let kind = codegen.resolve_def(def_id).ok()?.to_owned();
    let names: Vec<String> = fields
        .iter()
        .map(|(name, _, _)| format!("\"{}\"", codegen.resolve_ident(*name)))
        .collect();
    // The JSON wire key each field decodes under (`@ json` `nomen`, else the
    // declared name), parallel to `names`.
    let keys: Vec<String> = fields
        .iter()
        .map(|(name, _, _)| {
            format!(
                "\"{}\"",
                crate::struct_json_wire_key(codegen, def_id, *name)
            )
        })
        .collect();
    let shapes: Vec<String> = fields
        .iter()
        .map(|(_, ty, sponte)| {
            let inner = unbox_shape(codegen, *ty)?;
            Some(if *sponte {
                format!("(\"o\", {inner})")
            } else {
                inner
            })
        })
        .collect::<Option<_>>()?;
    let defaulted = fields
        .iter()
        .map(|(name, _, _)| {
            if codegen.struct_field_is_defaulted(def_id, *name) {
                "True".to_owned()
            } else {
                "False".to_owned()
            }
        })
        .collect();
    let zeroable = fields
        .iter()
        .map(|(_, ty, _)| {
            if has_valor_missing_default(codegen, *ty) {
                "True".to_owned()
            } else {
                "False".to_owned()
            }
        })
        .collect();
    Some((
        kind,
        tuple_text(names),
        tuple_text(shapes),
        tuple_text(defaulted),
        tuple_text(zeroable),
        tuple_text(keys),
    ))
}

fn has_valor_missing_default(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        peel_type(codegen, ty),
        Type::Primitive(
            Primitive::Int
                | Primitive::Float
                | Primitive::String
                | Primitive::Ascii
                | Primitive::Bool,
        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::Array(_)
            | Type::Map(_, _)
            | Type::Set(_)
            | Type::BoundedBytes { .. }
    )
}

/// `(a,)`/`(a, b)` from a list of shape or name texts.
#[allow(clippy::needless_pass_by_value)] // the parts join into the output; the vector is not re-used
fn tuple_text(parts: Vec<String>) -> String {
    match parts.len() {
        1 => format!("({},)", parts[0]),
        _ => format!("({})", parts.join(", ")),
    }
}

/// The boxing row of a composite source.
enum CompositeBox {
    /// A composite that boxes as itself (every element is a scalar).
    AsIs,
    /// A composite that walks a shape.
    Shape(String),
}

/// The boxing row of a composite source, or `None` when the source is not a
/// composite at all (a scalar: the scalar plan owns its identity row).
fn composite_box(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<CompositeBox> {
    let list_of = |inner: TypeId| match composite_box(codegen, inner) {
        None | Some(CompositeBox::AsIs) => Some(CompositeBox::AsIs),
        Some(CompositeBox::Shape(shape)) => Some(CompositeBox::Shape(format!("(\"l\", {shape})"))),
    };
    match peel_type(codegen, ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => list_of(*element),
        // A rank-one tensor has the same Python list carrier as `lista`; its
        // scalar elements already are valor payloads, and nested composite
        // elements (where admitted) use the same element-wise box shape.
        Type::Tensor(element, shape)
            if matches!(
                codegen.types.get_index(*shape),
                radix_types::IndexExpr::Tuple(axes) if axes.len() == 1
            ) =>
        {
            list_of(*element)
        }
        // An `octeti` is a `list[int]` at run time; the integer elements box
        // as themselves.
        Type::BoundedBytes { .. } => Some(CompositeBox::AsIs),
        // An `instans` boxes through its wire text, not as its nanosecond
        // integer.
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => Some(CompositeBox::Shape(
            format!("(\"t\", {})", crate::instans::precision(codegen, ty)),
        )),
        Type::Map(_, value) => match composite_box(codegen, *value) {
            None | Some(CompositeBox::AsIs) => Some(CompositeBox::AsIs),
            Some(CompositeBox::Shape(shape)) => {
                Some(CompositeBox::Shape(format!("(\"m\", {shape})")))
            }
        },
        Type::Struct(def_id) => {
            let fields = codegen.struct_fields(*def_id);
            if fields.is_empty() {
                return None;
            }
            let kind = codegen.resolve_def(*def_id).ok()?.to_owned();
            let names: Vec<String> = fields
                .iter()
                .map(|(name, _, _)| format!("\"{}\"", codegen.resolve_ident(*name)))
                .collect();
            // A scalar field (or a composite of scalars) boxes as itself;
            // the identity marker is any kind the walker does not branch on.
            // An optional field boxes through the nullable wrapper.
            let shapes: Vec<String> = fields
                .iter()
                .map(|(_, field, sponte)| {
                    let inner = match composite_box(codegen, *field) {
                        Some(CompositeBox::Shape(shape)) => shape,
                        _ => "(\"-\",)".to_owned(),
                    };
                    if *sponte {
                        format!("(\"o\", {inner})")
                    } else {
                        inner
                    }
                })
                .collect();
            Some(CompositeBox::Shape(format!(
                "(\"g\", \"{kind}\", {}, {})",
                tuple_text(names),
                tuple_text(shapes)
            )))
        }
        // The other carriers (tensor, copia, instans, discretio) have no
        // value row here.
        _ => None,
    }
}

/// Emit an authored `↦` row this module owns, or `Ok(false)` when not a value
/// row. Boxing a composite walks a shape; reading a typed value out of the
/// carrier (or a nullable carrier) walks one too, except `↦ inf`, which keeps
/// the exact-payload helper.
pub(crate) fn generate_conversio(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        // An implicit site only marks a store into the slot; a `valor` slot
        // is never a narrowing site, so the row is the authored one.
        implicit: _,
    } = &expr.kind
    else {
        return Ok(false);
    };
    if !params.is_empty() {
        return Ok(false);
    }
    if is_valor(peel_type(codegen, *target)) {
        let Some(source_ty) = source.ty else {
            return Ok(false);
        };
        if is_valor_source(codegen, source_ty) {
            return Ok(false);
        }
        match composite_box(codegen, source_ty) {
            Some(CompositeBox::Shape(shape)) => {
                writer.write("_faber_valor_box(");
                crate::convert::write_source(codegen, source, writer)?;
                writer.write(&format!(", {shape})"));
            }
            // A composite of scalars boxes as itself.
            Some(CompositeBox::AsIs) => crate::convert::write_source(codegen, source, writer)?,
            None => return Ok(false),
        }
        return Ok(true);
    }
    // A value payload reads through the target's shape — and so does a
    // container whose payloads are value: the whole container unboxes
    // element by element, and any element's failure takes the authored
    // recovery for the whole conversion (the runner's `recover_or_fail`).
    if let Some(source_ty) = source.ty
        && (is_valor_source(codegen, peel(codegen, source_ty))
            || valor_container_payload(codegen, source_ty))
    {
        // `↦ inf` reads the exact payload (a nullable carrier's `None`
        // payload fails it like any other mismatch).
        if matches!(
            peel_type(codegen, *target),
            Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded()
        ) && is_valor_source(codegen, peel(codegen, source_ty))
        {
            writer.write("_faber_valor_inf(");
            crate::convert::write_source(codegen, source, writer)?;
            writer.write(", ");
            crate::convert::write_recovery(codegen, recovery.as_deref(), writer)?;
            writer.write(")");
            return Ok(true);
        }
        let target_ty = peel(codegen, *target);
        let Some(shape) = unbox_shape(codegen, target_ty) else {
            let carrier = type_label(codegen, target_ty);
            let mut refusal = not_yet("valor", format!("value read of {carrier}"));
            refusal
                .args
                .push(radix_diagnostics::DiagnosticArg::new("carrier", carrier));
            return Err(refusal);
        };
        writer.write("_faber_valor_unbox(");
        crate::convert::write_source(codegen, source, writer)?;
        writer.write(&format!(", {shape}, "));
        crate::convert::write_recovery(codegen, recovery.as_deref(), writer)?;
        writer.write(", ");
        writer.write(
            if source.ty.is_some_and(|ty| is_valor_origin(codegen, ty)) {
                "True"
            } else {
                "False"
            },
        );
        writer.write(")");
        return Ok(true);
    }
    Ok(false)
}

/// Whether the payload of a list or map is a value carrier: the container
/// converts through one whole-shape unbox (per element), like a bare value.
fn valor_container_payload(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    match peel_type(codegen, ty) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => {
            is_valor_source(codegen, *elem)
        }
        Type::Map(_, value) => is_valor_source(codegen, *value),
        _ => false,
    }
}

fn is_valor_origin(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    match codegen.types.get(peel(codegen, ty)) {
        Type::Primitive(Primitive::Value) => true,
        Type::Option(inner) => is_valor_origin(codegen, *inner),
        _ => false,
    }
}

/// A short reader-facing name of a type for refusals.
fn type_label(codegen: &PythonCodegen<'_>, ty: TypeId) -> String {
    match peel_type(codegen, ty) {
        Type::Struct(def_id) => match codegen.resolve_def(*def_id) {
            Ok(name) => format!("class {name}"),
            Err(_) => "class".to_owned(),
        },
        Type::Set(_) => "set".to_owned(),
        Type::Enum(_) => "union".to_owned(),
        Type::Primitive(Primitive::Instant) => "instant".to_owned(),
        other => format!("{other:?}"),
    }
}

/// Whether a print or interpolation renders the carrier: the value display
/// differs from the typed display (text behind a value is unquoted; a genus
/// prints as its JSON-shaped fields). A list, map or option that holds value
/// data prints in the same display throughout, as the runner prints it.
pub(crate) fn is_valor_display(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    holds_valor_data(codegen, ty, 0)
}

fn holds_valor_data(codegen: &PythonCodegen<'_>, ty: TypeId, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    let ty = peel(codegen, ty);
    if is_valor_source(codegen, ty) {
        return true;
    }
    match codegen.types.get(ty) {
        Type::Array(element) | Type::Map(_, element) | Type::Option(element) => {
            holds_valor_data(codegen, *element, depth + 1)
        }
        _ => false,
    }
}

/// Which value pieces the unit needs.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> ValorUse {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        uses: ValorUse,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Conversion {
                    source,
                    target: HirConversionTarget::Type(target),
                    route: None,
                    ..
                } => {
                    if is_valor(peel_type(self.codegen, *target))
                        && let Some(source_ty) = source.ty
                        && !is_valor_source(self.codegen, source_ty)
                        && matches!(
                            composite_box(self.codegen, source_ty),
                            Some(CompositeBox::Shape(_))
                        )
                    {
                        self.uses.box_ = true;
                    }
                    // A value payload — or a container of value payloads —
                    // unboxes through the target's shape.
                    if let Some(source_ty) = source.ty
                        && !is_valor(peel_type(self.codegen, *target))
                        && (is_valor_source(self.codegen, peel(self.codegen, source_ty))
                            || valor_container_payload(self.codegen, source_ty))
                    {
                        self.uses.unbox = true;
                    }
                }
                HirExpressionKind::TypeCheck {
                    expr: scrutinee,
                    ty,
                    ..
                } => {
                    if scrutinee.ty.is_some_and(|source| {
                        is_valor_source(self.codegen, peel(self.codegen, source))
                    }) && matches!(peel_type(self.codegen, *ty), Type::Struct(_))
                    {
                        self.uses.kind = true;
                    }
                }
                HirExpressionKind::FormatCall(_, args) => {
                    for arg in args {
                        if arg.ty.is_some_and(|ty| is_valor_display(self.codegen, ty)) {
                            self.uses.show = true;
                        }
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        uses: ValorUse::default(),
    };
    finder.visit_program(hir);
    finder.uses
}

/// Whether `expr` is the authored `valor (or nullable valor) ↦ inf` row the
/// value module lowers with the exact-payload helper of the convert module.
pub(crate) fn is_inf_read(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        route: None,
        implicit: None,
        ..
    } = &expr.kind
    else {
        return false;
    };
    source
        .ty
        .is_some_and(|ty| is_valor_source(codegen, peel(codegen, ty)))
        && matches!(
            peel_type(codegen, *target),
            Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded()
        )
}

/// Whether a type-check scrutinee is the dynamic carrier (so a genus target
/// reads its kind off the carrier) rather than a nominal union of classes.
pub(crate) fn is_valor_scrutinee(codegen: &PythonCodegen<'_>, ty: Option<TypeId>) -> bool {
    ty.is_some_and(|ty| is_valor_source(codegen, peel(codegen, ty)))
}

/// The `valor is Genus` probe (`§` stands for the tested value).
pub(crate) fn kind_probe(codegen: &PythonCodegen<'_>, def_id: radix_hir::DefId) -> String {
    let kind = codegen.resolve_def(def_id).unwrap_or("?");
    format!("_faber_valor_kind_is(§, \"{kind}\")")
}

/// Emit the value runtime pieces `uses` selects.
pub(crate) fn write_helpers(
    writer: &mut CodeWriter,
    uses: ValorUse,
    tokens: &radix_codegen_shared::names::DisplayTokens,
) {
    if !uses.any() {
        return;
    }
    for line in [
        "class _FaberValorGenus:",
        "    __slots__ = (\"kind\", \"payload\")",
        "    def __init__(self, kind, payload):",
        "        self.kind = kind",
        "        self.payload = payload",
    ] {
        writer.writeln(line);
    }
    writer.newline();
    if uses.kind {
        write_kind_helper(writer);
    }
    if uses.box_ {
        write_box_helper(writer);
    }
    if uses.unbox {
        write_unbox_helper(writer);
    }
    if uses.show {
        write_show_helper(writer, tokens);
    }
}

fn write_kind_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_valor_kind_is(value, kind):",
        "    return isinstance(value, _FaberValorGenus) and value.kind == kind",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_box_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_valor_box(value, shape):",
        "    kind = shape[0]",
        "    if kind == \"t\":",
        "        return _faber_instans_format(value, shape[1])",
        "    if kind == \"o\":",
        "        return None if value is None else _faber_valor_box(value, shape[1])",
        "    if kind == \"g\":",
        "        return _FaberValorGenus(shape[1], {name: _faber_valor_box(getattr(value, name), inner) for name, inner in zip(shape[2], shape[3])})",
        "    if kind == \"l\":",
        "        return [_faber_valor_box(item, shape[1]) for item in value]",
        "    if kind == \"m\":",
        "        return {key: _faber_valor_box(item, shape[1]) for key, item in value.items()}",
        "    return value",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_unbox_helper(writer: &mut CodeWriter) {
    for line in [
        "_FABER_UNSUPPORTED = object()",
        "",
        "def _faber_valor_missing(shape):",
        "    kind = shape[0]",
        "    if kind in (\"i\", \"n\"): return 0",
        "    if kind == \"f\": return 0.0",
        "    if kind in (\"s\", \"a\"): return \"\"",
        "    if kind == \"b\": return False",
        "    if kind == \"o\": return None",
        "    if kind == \"l\": return []",
        "    if kind == \"m\": return {}",
        "    if kind == \"c\": return set()",
        "    return _FABER_UNSUPPORTED",
        "",
        "def _faber_valor_convert(value, shape, allow_missing_defaults):",
        "    kind = shape[0]",
        "    if kind == \"i\":",
        "        if type(value) is int and shape[1] <= value <= shape[2]:",
        "            return value",
        "    elif kind == \"n\":",
        "        if type(value) is int:",
        "            return value",
        "    elif kind == \"v\":",
        "        return value",
        "    elif kind == \"f\":",
        "        if type(value) is float:",
        "            return value",
        "        if type(value) is int:",
        "            return float(value)",
        "    elif kind == \"s\":",
        "        if isinstance(value, str):",
        "            return value",
        "    elif kind == \"a\":",
        "        if isinstance(value, str) and value.isascii():",
        "            return value",
        "    elif kind == \"b\":",
        "        if isinstance(value, bool):",
        "            return value",
        "    elif kind == \"l\":",
        "        if isinstance(value, list):",
        "            return [_faber_valor_convert(item, shape[1], allow_missing_defaults) for item in value]",
        "    elif kind == \"m\":",
        "        if isinstance(value, dict):",
        "            return {key: _faber_valor_convert(item, shape[1], allow_missing_defaults) for key, item in value.items()}",
        "    elif kind == \"c\":",
        "        if isinstance(value, (list, set, tuple)):",
        "            return {_faber_valor_convert(item, shape[1], allow_missing_defaults) for item in value}",
        "    elif kind == \"t\":",
        "        if isinstance(value, str):",
        "            try:",
        "                return _faber_instans_parse(value, shape[1], None)",
        "            except FaberError:",
        "                raise FaberError(\"value to instant conversion failed\")",
        "    elif kind == \"o\":",
        "        if value is None:",
        "            return None",
        "        return _faber_valor_convert(value, shape[1], allow_missing_defaults)",
        "    elif kind == \"g\":",
        "        if isinstance(value, _FaberValorGenus) and value.kind == shape[1]:",
        "            source = value.payload",
        "        elif isinstance(value, dict):",
        "            source = value",
        "        else:",
        "            source = None",
        "        if source is None:",
        "            raise FaberError(\"value to record conversion failed\")",
        "        if any(key not in source and not defaulted and not (allow_missing_defaults and can_zero) for key, defaulted, can_zero, inner in zip(shape[7], shape[5], shape[6], shape[3])):",
        "            raise FaberError(\"value to record conversion failed\")",
        "        try:",
        "            fields = {name: _faber_valor_convert(source[key], inner, allow_missing_defaults) for name, key, inner in zip(shape[2], shape[7], shape[3]) if key in source}",
        "        except (FaberError, TypeError, KeyError):",
        "            raise FaberError(\"value to record conversion failed\") from None",
        "        for name, inner, has_default, can_zero in zip(shape[2], shape[3], shape[5], shape[6]):",
        "            if name not in fields and allow_missing_defaults and can_zero and not has_default:",
        "                missing = _faber_valor_missing(inner)",
        "                if missing is not _FABER_UNSUPPORTED:",
        "                    fields[name] = missing",
        "        return shape[4](**fields)",
        "    words = {\"i\": \"integer\", \"n\": \"integer\", \"f\": \"float\", \"s\": \"text\", \"a\": \"ascii\", \"b\": \"bool\", \"l\": \"list\", \"m\": \"map\", \"c\": \"set\", \"t\": \"instant\", \"g\": \"record\"}",
        "    raise FaberError(\"value to {} conversion failed\".format(words.get(kind, \"value\")))",
        "",
        "def _faber_valor_unbox(value, shape, recover, allow_missing_defaults):",
        "    try:",
        "        return _faber_valor_convert(value, shape, allow_missing_defaults)",
        "    except (FaberError, TypeError, KeyError):",
        "        if recover is not None:",
        "            return recover()",
        "        if shape[0] == \"l\":",
        "            raise FaberError(\"value to list conversion failed\") from None",
        "        if shape[0] == \"m\":",
        "            raise FaberError(\"value to map conversion failed\") from None",
        "        raise",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

fn write_show_helper(writer: &mut CodeWriter, tokens: &radix_codegen_shared::names::DisplayTokens) {
    // Text behind a value prints unquoted, keys keep their quotes, and a
    // genus prints its fields in declaration order; the scalar words are
    // the module's display tokens.
    for line in [
        "def _faber_valor_show(value):",
        "    if value is None:",
        "        return \"nihil\"",
        "    if value is True:",
        "        return \"verum\"",
        "    if value is False:",
        "        return \"falsum\"",
        "    if isinstance(value, str):",
        "        return value",
        "    if isinstance(value, float):",
        "        return _faber_float_text(value)",
        "    if isinstance(value, _FaberValorGenus):",
        "        return \"{\" + \", \".join(_faber_show_key(key) + \": \" + _faber_valor_show(item) for key, item in value.payload.items()) + \"}\"",
        "    if isinstance(value, list):",
        "        return \"[\" + \", \".join(_faber_valor_show(item) for item in value) + \"]\"",
        "    if isinstance(value, dict):",
        "        return \"{\" + \", \".join(_faber_show_key(key) + \": \" + _faber_valor_show(item) for key, item in sorted(value.items())) + \"}\"",
        "    return str(value)",
    ] {
        writer.writeln(&crate::show::localize_display_words(line, tokens));
    }
    writer.newline();
}
