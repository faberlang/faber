//! The `regex` runtime namespace of the Python target (regex-operations
//! RX-10b).
//!
//! The Python target has no runtime package: every helper a program calls is a
//! prelude block emitted into the generated file, and this namespace is one
//! more such block (`regex_runtime.py`, written as Python so it can be run and
//! read as Python). Its engine is Python `re`; the block holds the pattern
//! scanner that names rejected constructs and rewrites the spellings `re`
//! reads differently, and the one owned rule, the empty-match iteration.
//!
//! Spellings come from the canonical runtime-helper table
//! (`radix_codegen_shared::runtime_api`, rows of `Namespace::Regex`); this file
//! types no `regex.<name>` of its own. Receivers are recognized by type, never
//! by the Latin method name alone: `regex.divide` is a regex split and
//! `textus.divide` a text split.

use crate::PythonCodegen;
use crate::error::{not_yet, unsupported};
use crate::expr::generate_expr;
use radix_codegen_shared::runtime_api::{
    REGEX_COMPILE, REGEX_ESCAPE, REGEX_FIND, REGEX_FIND_ALL, REGEX_MATCH, REGEX_MATCH_END,
    REGEX_MATCH_GROUP, REGEX_MATCH_NAMED, REGEX_MATCH_START, REGEX_MATCH_TEXT, REGEX_MATCHES,
    REGEX_REGEX, REGEX_REPLACE, REGEX_REPLACE_WITH, REGEX_SPLIT, RuntimeItem, spell,
};
use radix_codegen_shared::unsupported::Target;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr, walk_field, walk_item};
use radix_hir::{
    HirCallArg, HirExpression, HirExpressionKind, HirField, HirItem, HirItemKind, HirModule,
};
use radix_intrinsics::IntrinsicId;
use radix_types::{Primitive, Type, TypeId};

/// The prelude block: the `regex` namespace and its pattern scanner, plus the
/// generated Unicode script / binary-property range tables.
const RUNTIME: &str = concat!(
    include_str!("regex_runtime.py"),
    include_str!("regex_unicode_tables.py")
);

/// The Python spelling of a `regex` runtime row (`regex.find_all`,
/// `regex.Match`), from the table's one rule.
pub(crate) fn helper(item: &RuntimeItem) -> Result<String, CodegenError> {
    spell(Target::HirPython, item).map_err(|err| not_yet("runtime_helper", format!("{err:?}")))
}

/// The annotation spelling of the two carrier types (`regex.Regex`,
/// `regex.Match`).
pub(crate) fn carrier_annotation(prim: Primitive) -> Result<String, CodegenError> {
    match prim {
        Primitive::Regex => helper(&REGEX_REGEX),
        Primitive::Match => helper(&REGEX_MATCH),
        other => Err(not_yet("type", format!("primitive {other:?}"))),
    }
}

/// `regex.compile(<pattern>)`: the failable conversion `textus ↦ regex`. A
/// rejected pattern raises `FaberError` with the payload `<id>: <detail>`, which
/// `cape` reads. The checker admits no `⊥` recovery on this conversion
/// (`SEM016`), so there is none to emit.
pub(crate) fn write_compile(
    codegen: &PythonCodegen<'_>,
    pattern: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if recovery.is_some() {
        return Err(unsupported(
            "conversion",
            "regex conversion with a recovery",
        ));
    }
    writer.write(&helper(&REGEX_COMPILE)?);
    writer.write("(");
    generate_expr(codegen, pattern, writer)?;
    writer.write(")");
    Ok(())
}

/// `regex.compile(<pattern>)` for a `HirLiteral::Regex`: the flags the
/// dialect knows become the leading inline group.
pub(crate) fn write_literal(
    pattern: &str,
    flags: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mapped: String = flags
        .unwrap_or_default()
        .chars()
        .filter(|flag| matches!(flag, 'i' | 'm' | 's' | 'x'))
        .collect();
    let text = if mapped.is_empty() {
        pattern.to_owned()
    } else {
        format!("(?{mapped}){pattern}")
    };
    writer.write(&helper(&REGEX_COMPILE)?);
    writer.write("(");
    writer.write(&crate::expr::python_string(&text));
    writer.write(")");
    Ok(())
}

/// One recognized regex operation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    // on a `regex`
    Matches,
    Find,
    FindAll,
    Split,
    Replace,
    // on a `textus`
    Escape,
    // on a match
    Text,
    Start,
    End,
    Group,
    Named,
}

/// Classify `recv.name(args)` by the receiver's type: a regex, a match, or the
/// `textus` escaper. A user method or a text method with the same Latin name
/// is not a regex operation.
pub(crate) fn classify(
    codegen: &PythonCodegen<'_>,
    name: &str,
    recv: &HirExpression,
    args: &[HirCallArg],
) -> Option<Op> {
    if args.iter().any(|arg| arg.spread || arg.name.is_some()) {
        return None;
    }
    let ty = recv.ty?;
    let arity = args.len();
    let id = crate::intrinsic::canonical_id(name)?;
    match (crate::arith::peel_type(codegen, ty), id, arity) {
        (Type::Primitive(Primitive::Regex), IntrinsicId::Matches, 1) => Some(Op::Matches),
        (Type::Primitive(Primitive::Regex), IntrinsicId::Find, 1) => Some(Op::Find),
        (Type::Primitive(Primitive::Regex), IntrinsicId::FindAll, 1) => Some(Op::FindAll),
        (Type::Primitive(Primitive::Regex), IntrinsicId::Split, 1) => Some(Op::Split),
        (Type::Primitive(Primitive::Regex), IntrinsicId::Replace, 2) => Some(Op::Replace),
        (Type::Primitive(Primitive::String), IntrinsicId::Escape, 0) => Some(Op::Escape),
        (Type::Primitive(Primitive::Match), IntrinsicId::Text, 0) => Some(Op::Text),
        (Type::Primitive(Primitive::Match), IntrinsicId::Start, 0) => Some(Op::Start),
        (Type::Primitive(Primitive::Match), IntrinsicId::End, 0) => Some(Op::End),
        (Type::Primitive(Primitive::Match), IntrinsicId::Group, 1) => Some(Op::Group),
        (Type::Primitive(Primitive::Match), IntrinsicId::Named, 1) => Some(Op::Named),
        _ => None,
    }
}

/// Emit one classified operation as a call of its table row: the receiver is
/// the first argument.
pub(crate) fn write(
    codegen: &PythonCodegen<'_>,
    op: Op,
    recv: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let item = match op {
        Op::Matches => &REGEX_MATCHES,
        Op::Find => &REGEX_FIND,
        Op::FindAll => &REGEX_FIND_ALL,
        Op::Split => &REGEX_SPLIT,
        Op::Replace => {
            // RD-5: one row, the form is picked by the replacement's type: a
            // `(match) → textus` closure runs once per match, any other
            // argument is the literal text.
            let closure = args[1]
                .expr
                .ty
                .is_some_and(|ty| matches!(crate::arith::peel_type(codegen, ty), Type::Func(_)));
            if closure {
                &REGEX_REPLACE_WITH
            } else {
                &REGEX_REPLACE
            }
        }
        Op::Escape => &REGEX_ESCAPE,
        Op::Text => &REGEX_MATCH_TEXT,
        Op::Start => &REGEX_MATCH_START,
        Op::End => &REGEX_MATCH_END,
        Op::Group => &REGEX_MATCH_GROUP,
        Op::Named => &REGEX_MATCH_NAMED,
    };
    writer.write(&helper(item)?);
    writer.write("(");
    generate_expr(codegen, recv, writer)?;
    for arg in args {
        writer.write(", ");
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// Whether `ty` spells the regex or match carrier anywhere in its annotation:
/// the carrier itself, or nested in a shape `type_to_python` writes around it.
fn names_carrier(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    match crate::arith::peel_type(codegen, ty) {
        Type::Primitive(Primitive::Regex | Primitive::Match) => true,
        Type::Option(inner) | Type::Array(inner) | Type::Vector(inner, _) => {
            names_carrier(codegen, *inner)
        }
        Type::Tuple(elems) => elems.iter().any(|elem| names_carrier(codegen, *elem)),
        _ => false,
    }
}

/// Whether the unit holds a regex or a match anywhere an annotation or a call
/// can name one, so the `regex` namespace block must be emitted. The type table
/// interns every primitive, so it says nothing; only expressions, parameters,
/// field declarations and conversions the unit actually contains count. A
/// field annotation runs when its class body does, ahead of any call.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl Finder<'_, '_> {
        fn note_type(&mut self, ty: Option<TypeId>) {
            if let Some(ty) = ty
                && names_carrier(self.codegen, ty)
            {
                self.found = true;
            }
        }
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_param(&mut self, param: &radix_hir::HirParam) {
            self.note_type(Some(param.ty));
            self.visit_def(param.def_id, param.name);
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }

        fn visit_field(&mut self, field: &HirField) {
            self.note_type(Some(field.ty));
            walk_field(self, field);
        }

        // Union payloads are `HirVariantField`s, which the default walk does
        // not reach: read the common and per-variant field types here.
        fn visit_item(&mut self, item: &HirItem) {
            if let HirItemKind::Enum(enum_item) = &item.kind {
                let variant_fields = enum_item
                    .variants
                    .iter()
                    .flat_map(|variant| variant.fields.iter());
                for field in enum_item.commune_fields.iter().chain(variant_fields) {
                    self.note_type(Some(field.ty));
                }
            }
            walk_item(self, item);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            self.note_type(expr.ty);
            if let HirExpressionKind::MethodCall(recv, name, _, args, _) = &expr.kind
                && classify(self.codegen, self.codegen.resolve_symbol(*name), recv, args).is_some()
            {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// Emit the namespace block when the unit uses it.
pub(crate) fn write_helpers(writer: &mut CodeWriter, used: bool) {
    if !used {
        return;
    }
    for line in RUNTIME.lines() {
        writer.writeln(line);
    }
    writer.newline();
}

#[cfg(test)]
#[path = "regex_test.rs"]
mod regex_test;
