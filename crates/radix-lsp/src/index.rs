//! Thin LSP projection over [`radix_ide::DocumentIndex`].
//!
//! Converts protocol-neutral byte spans, outline trees, and hover cards into
//! UTF-16 LSP [`DocumentSymbol`], [`Hover`], and [`Location`] values.

use crate::position::{LineIndex, range_for_text_span};
use crate::protocol::{DocumentSymbol, Hover, Location, MarkupContent, Position, SymbolKind};
use radix_ide::{OutlineSymbol, SymbolKind as IdeSymbolKind};

/// LSP-facing wrapper around a [`radix_ide::DocumentIndex`] snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentIndex {
    inner: radix_ide::DocumentIndex,
    symbols: Vec<DocumentSymbol>,
}

impl DocumentIndex {
    /// Wrap a protocol-neutral [`radix_ide::DocumentIndex`] and pre-project its
    /// outline tree into UTF-16 LSP [`DocumentSymbol`] records.
    #[must_use]
    pub fn from_ide(raw_source: &str, inner: radix_ide::DocumentIndex) -> Self {
        let line_index = LineIndex::new(raw_source);
        let symbols = inner
            .outline_symbols()
            .iter()
            .map(|sym| convert_outline_symbol(&line_index, sym))
            .collect();
        Self { inner, symbols }
    }

    /// Return hierarchical document symbols for `textDocument/documentSymbol`.
    #[must_use]
    pub fn document_symbols(&self) -> &[DocumentSymbol] {
        &self.symbols
    }

    /// Borrow the underlying protocol-neutral [`radix_ide::DocumentIndex`].
    #[must_use]
    pub(crate) fn inner(&self) -> &radix_ide::DocumentIndex {
        &self.inner
    }

    /// Resolve `textDocument/hover` at `position` against `raw_source`.
    #[must_use]
    pub fn hover(&self, raw_source: &str, position: Position) -> Option<Hover> {
        let line_index = LineIndex::new(raw_source);
        let raw_byte = line_index.byte_at_position(position)?;
        let info = self.inner.hover_at_byte(raw_byte)?;
        Some(Hover {
            contents: MarkupContent {
                kind: "markdown".to_owned(),
                value: info.markdown,
            },
            range: Some(range_for_text_span(&line_index, info.span)),
        })
    }

    /// Resolve single-file `textDocument/definition` at `position`.
    #[must_use]
    pub fn definition(&self, uri: &str, raw_source: &str, position: Position) -> Option<Location> {
        let line_index = LineIndex::new(raw_source);
        let raw_byte = line_index.byte_at_position(position)?;
        let span = self.inner.definition_at_byte(raw_byte)?;
        Some(Location {
            uri: uri.to_owned(),
            range: range_for_text_span(&line_index, span),
        })
    }

    /// Resolve single-file `textDocument/references` at `position`.
    #[must_use]
    pub fn references(
        &self,
        uri: &str,
        raw_source: &str,
        position: Position,
        include_declaration: bool,
    ) -> Vec<Location> {
        let line_index = LineIndex::new(raw_source);
        let Some(raw_byte) = line_index.byte_at_position(position) else {
            return Vec::new();
        };
        self.inner
            .references_at_byte(raw_byte, include_declaration)
            .into_iter()
            .map(|span| Location {
                uri: uri.to_owned(),
                range: range_for_text_span(&line_index, span),
            })
            .collect()
    }
}

fn convert_outline_symbol(line_index: &LineIndex<'_>, sym: &OutlineSymbol) -> DocumentSymbol {
    DocumentSymbol {
        name: sym.name.clone(),
        detail: sym.detail.clone(),
        kind: convert_symbol_kind(sym.kind),
        range: range_for_text_span(line_index, sym.full_span),
        selection_range: range_for_text_span(line_index, sym.selection_span),
        children: sym
            .children
            .iter()
            .map(|child| convert_outline_symbol(line_index, child))
            .collect(),
    }
}

pub(crate) const fn convert_symbol_kind(kind: IdeSymbolKind) -> SymbolKind {
    match kind {
        IdeSymbolKind::Module => SymbolKind::Module,
        IdeSymbolKind::Class => SymbolKind::Class,
        IdeSymbolKind::Method => SymbolKind::Method,
        IdeSymbolKind::Field => SymbolKind::Field,
        IdeSymbolKind::Enum => SymbolKind::Enum,
        IdeSymbolKind::Interface => SymbolKind::Interface,
        IdeSymbolKind::Function => SymbolKind::Function,
        IdeSymbolKind::Variable => SymbolKind::Variable,
        IdeSymbolKind::Constant => SymbolKind::Constant,
        IdeSymbolKind::Struct => SymbolKind::Struct,
        IdeSymbolKind::EnumMember => SymbolKind::EnumMember,
        IdeSymbolKind::TypeParameter => SymbolKind::TypeParameter,
    }
}
