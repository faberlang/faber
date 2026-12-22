//! In-process frame conversation shim for expression-form `ad` codegen.
//!
//! Provides `RUST_STREAM_VAR`, opener/patch helpers, HIR `ad` detection, and
//! the `IntoFrameStatus` / `IntoScrinium` / `From<Scrinium>` generated helpers.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Long emitters stay single-scan by design.
#![allow(clippy::too_many_lines)]
use radix_codegen_shared::CodeWriter;

/// Generated local holding the in-flight `ad` conversation.
pub const RUST_STREAM_VAR: &str = "sermo_frame";

/// Rust opener for expression-form `ad`.
#[must_use]
pub fn rust_stream_open(route_lit: &str) -> String {
    format!("let mut {RUST_STREAM_VAR} = faber::frame::sermo_open({route_lit});")
}

/// Rust patch for the stream opener expression on the Request frame.
#[must_use]
pub fn rust_stream_set_opener_prefix() -> &'static str {
    "faber::frame::sermo_set_opener(&mut sermo_frame, "
}

/// Whether analyzed HIR contains expression-form `ad` and needs frame shim helpers.
#[must_use]
pub fn hir_needs_frame_shim(hir: &radix_hir::HirModule) -> bool {
    use radix_hir::HirExpressionKind;
    use radix_hir::visit::{HirVisitor, walk_expr};

    struct Detector {
        found: bool,
    }

    impl HirVisitor for Detector {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Route { .. }) {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut detector = Detector { found: false };
    detector.visit_program(hir);
    detector.found
}

pub(super) fn generate_rust_frame_shim_helpers(writer: &mut CodeWriter) {
    writer.writeln("impl faber::frame::IntoFrameStatus for status {");
    writer.indented(|writer| {
        writer.writeln("fn into_frame_status(self) -> faber::FrameStatus {");
        writer.indented(|writer| {
            writer.writeln("match self {");
            writer.indented(|writer| {
                writer.writeln("status::request => faber::FrameStatus::Request,");
                writer.writeln("status::item => faber::FrameStatus::Item,");
                writer.writeln("status::byte => faber::FrameStatus::Byte,");
                writer.writeln("status::bulk => faber::FrameStatus::Bulk,");
                writer.writeln("status::done => faber::FrameStatus::Done,");
                writer.writeln("status::error => faber::FrameStatus::Error,");
                writer.writeln("status::cancel => faber::FrameStatus::Cancel,");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
    writer.newline();
    writer.writeln("impl From<faber::FrameStatus> for status {");
    writer.indented(|writer| {
        writer.writeln("fn from(value: faber::FrameStatus) -> Self {");
        writer.indented(|writer| {
            writer.writeln("match value {");
            writer.indented(|writer| {
                writer.writeln("faber::FrameStatus::Request => status::request,");
                writer.writeln("faber::FrameStatus::Item => status::item,");
                writer.writeln("faber::FrameStatus::Byte => status::byte,");
                writer.writeln("faber::FrameStatus::Bulk => status::bulk,");
                writer.writeln("faber::FrameStatus::Done => status::done,");
                writer.writeln("faber::FrameStatus::Error => status::error,");
                writer.writeln("faber::FrameStatus::Cancel => status::cancel,");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
    writer.newline();
    writer.writeln("impl<T> faber::frame::IntoScrinium for scrinium<T>");
    writer.writeln("where");
    writer.indented(|writer| {
        writer.writeln("T: Into<faber::Valor>,");
    });
    writer.writeln("{");
    writer.indented(|writer| {
        writer.writeln("fn into_scrinium(self) -> faber::Scrinium {");
        writer.indented(|writer| {
            writer.writeln("let parent_id = match self.parent_id {");
            writer.indented(|writer| {
                writer.writeln("faber::Valor::Textus(text) => Some(text),");
                writer.writeln("_ => None,");
            });
            writer.writeln("};");
            writer.writeln("let from = match self.from {");
            writer.indented(|writer| {
                writer.writeln("faber::Valor::Textus(text) => Some(text),");
                writer.writeln("_ => None,");
            });
            writer.writeln("};");
            writer.writeln("let trace = match self.trace {");
            writer.indented(|writer| {
                writer.writeln("faber::Valor::Nihil => None,");
                writer.writeln("trace => Some(trace),");
            });
            writer.writeln("};");
            writer.writeln("faber::Scrinium {");
            writer.indented(|writer| {
                writer.writeln("id: self.id.unwrap_or_default(),");
                writer.writeln("parent_id,");
                writer.writeln("call: self.call.map(|c| c.to_textus()).unwrap_or_default(),");
                writer.writeln("status: faber::frame::frame_status_from_user(self.status),");
                writer.writeln("data: self.data.into(),");
                writer.writeln("created_ms: self.created_ms.unwrap_or(0),");
                writer.writeln("from,");
                writer.writeln("trace,");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
    writer.newline();
    writer.writeln("impl From<faber::Scrinium> for scrinium<faber::Valor> {");
    writer.indented(|writer| {
        writer.writeln("fn from(frame: faber::Scrinium) -> Self {");
        writer.indented(|writer| {
            writer.writeln("let parent_id = frame.parent_id.map(faber::Valor::Textus).unwrap_or(faber::Valor::Nihil);");
            writer.writeln("let from = frame.from.map(faber::Valor::Textus).unwrap_or(faber::Valor::Nihil);");
            writer.writeln("let trace = frame.trace.unwrap_or(faber::Valor::Nihil);");
            writer.writeln("scrinium {");
            writer.indented(|writer| {
                writer.writeln("id: Some(frame.id),");
                writer.writeln("parent_id,");
                writer.writeln("call: faber::Ascii::try_from_textus(&frame.call),");
                writer.writeln("status: status::from(frame.status),");
                writer.writeln("data: frame.data,");
                writer.writeln("created_ms: Some(frame.created_ms),");
                writer.writeln("from,");
                writer.writeln("trace,");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
}
