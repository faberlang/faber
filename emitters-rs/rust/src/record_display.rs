//! Rust record display carriers preserve construction order per value.
//!
//! Field layout remains structural and deterministic. Display order travels with
//! the value, but contributes nothing to its structural equality or hash.

use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_lexer::Symbol;
use radix_types::{TypeId, TypeTable};

use crate::module::RustCodegen;

/// Choose an internal field that cannot shadow a source field after Rust naming.
pub(crate) fn order_field(codegen: &RustCodegen<'_>, fields: &FxHashMap<Symbol, TypeId>) -> String {
    let mut name = "__faber_written_order".to_owned();
    while fields
        .keys()
        .any(|field| codegen.rust_field_ident(*field) == name)
    {
        name.push('_');
    }
    name
}

/// The order wrapper is deliberately equal for all orders: records compare by
/// their fields, not the order in which those fields were written.
pub(crate) fn write_order_type(writer: &mut CodeWriter) {
    writer.writeln("#[derive(Clone, Copy)]");
    writer.writeln("pub struct __FaberRecordOrder(pub &'static [&'static str]);");
    writer.writeln("impl ::core::cmp::PartialEq for __FaberRecordOrder {");
    writer.writeln("    fn eq(&self, _: &Self) -> bool { true }");
    writer.writeln("}");
    writer.writeln("impl ::core::cmp::Eq for __FaberRecordOrder {}");
    writer.writeln("impl ::core::hash::Hash for __FaberRecordOrder {");
    writer.writeln("    fn hash<H: ::core::hash::Hasher>(&self, _: &mut H) {}");
    writer.writeln("}");
    writer.newline();
}

pub(crate) fn write_order_value<'a>(
    writer: &mut CodeWriter,
    field: &str,
    labels: impl Iterator<Item = &'a str>,
) {
    let labels = labels
        .map(|label| format!("{label:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    writer.writeln(&format!("{field}: __FaberRecordOrder(&[{labels}]),"));
}

/// A record's Debug is its anonymous Faber construction literal. Using Debug
/// here also covers records nested in containers and other construction literals.
pub(crate) fn write_debug_impl(
    codegen: &RustCodegen<'_>,
    name: &str,
    fields: &FxHashMap<Symbol, TypeId>,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let order = order_field(codegen, fields);
    writer.writeln(&format!("impl ::core::fmt::Debug for {name} {{"));
    writer.indented(|writer| {
        writer
            .writeln("fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {");
        writer.indented(|writer| {
            if fields.is_empty() {
                writer.writeln("f.write_str(\"{}\")");
                return;
            }
            writer.writeln("f.write_str(\"{ \")?;");
            writer.writeln(&format!(
                "for (index, label) in self.{order}.0.iter().enumerate() {{"
            ));
            writer.indented(|writer| {
                writer.writeln("if index > 0 { f.write_str(\", \")?; }");
                writer.writeln("f.write_str(label)?;");
                writer.writeln("f.write_str(\" = \")?;");
                writer.writeln("match *label {");
                let mut ordered = fields.iter().collect::<Vec<_>>();
                ordered.sort_by_key(|(label, _)| codegen.resolve_symbol(**label));
                writer.indented(|writer| {
                    for (label, ty) in ordered {
                        let member = crate::show::member_format_with_shared_collections(
                            *ty,
                            false,
                            &format!("self.{}", codegen.rust_field_ident(*label)),
                            false,
                            types,
                            codegen.display_tokens(),
                            codegen.uses_shared_collection_handles(),
                        );
                        writer.writeln(&format!(
                            "{:?} => write!(f, {:?}, {})?,",
                            codegen.resolve_symbol(*label),
                            member.slot,
                            member.arg,
                        ));
                    }
                    // Only compiler-produced static labels inhabit the order slice.
                    writer.writeln("_ => return Err(::core::fmt::Error),");
                });
                writer.writeln("}");
            });
            writer.writeln("}");
            writer.writeln("f.write_str(\" }\")");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
}
