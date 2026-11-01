//! Shape, vector-width, and bounded-capacity spelling for Faber source types.
//!
//! Type writers in `types.rs` pass `IndexId`s from the generator's type table;
//! parameter symbols use its matching interner. Runtime scalar leaves additionally
//! need the definition-name map installed by module generation or the enclosing
//! function's parameter-ordinal map installed by declaration emission. All reachable
//! index IDs must be valid and acyclic. These writers do not evaluate arithmetic,
//! solve holes, or check natural-number bounds and exact division.
//!
//! Output uses the supplied keyword surface for size lifts, preserves tuple order
//! (including rank-zero `[]`), and spells inference/unspecified leaves as `_`.
//! Runtime origins without a recoverable scalar name record a `CodegenError` and
//! yield internal `<error>` text; `FaberCodegen::generate` refuses the whole result.
//! Only that deferred error state is mutated; no files or processes are involved.
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_lexer::TokenKind;
use radix_types::{IndexExpr, IndexId, RuntimeExtentId};

use crate::KeywordSurface;

impl super::FaberCodegen<'_> {
    /// Spell a semantic extent or ordered shape in a source `Figura` position.
    ///
    /// `index_id` and its children belong to this generator's type table. An
    /// extent that reads a runtime scalar uses a localized size lift (`size n`,
    /// `size (n - 1)`; Latin `magnitudo`): a bare value name is not a source
    /// extent. Literal and size-parameter extents stay bare; tuple dimensions
    /// each choose their own lift. An empty tuple is `[]`, not an inference hole.
    ///
    /// Inference and unspecified terms both print `_`. An unspellable runtime
    /// leaf records a deferred emission error rather than guessing a dimension;
    /// returned text must not be published before generation checks that state.
    /// Invalid index IDs panic through the type-table lookup.
    pub(super) fn format_figura(&self, index_id: IndexId, surface: &impl KeywordSurface) -> String {
        match self.types.get_index(index_id) {
            IndexExpr::Tuple(dims) if dims.is_empty() => "[]".to_owned(),
            IndexExpr::Tuple(dims) => {
                let parts = dims
                    .iter()
                    .map(|dim| self.format_figura(*dim, surface))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("[{parts}]")
            }
            _ if !self.index_has_runtime(index_id) => self.format_figura_term(index_id, surface),
            IndexExpr::Runtime(_) => {
                let name = self.format_figura_term(index_id, surface);
                if name == "<error>" {
                    // Unrepresentable origin: the recorded emission error
                    // fails the output closed; do not dress it as a lift.
                    return name;
                }
                format!("{} {name}", surface.keyword(TokenKind::Magnitudo))
            }
            _ => {
                let term = self.format_figura_term(index_id, surface);
                format!("{} ({term})", surface.keyword(TokenKind::Magnitudo))
            }
        }
    }

    /// Spell a lane count in a long vector head such as `vector<T, size N>`.
    ///
    /// The inference/unspecified `_` stays bare; tuple shapes and runtime terms
    /// delegate to `format_figura`, so an existing lift is not doubled. Other
    /// counts take a size marker, with compound terms parenthesized. The same
    /// arena, acyclicity, and deferred-error contract as `format_figura` applies.
    pub(super) fn vector_width_to_faber(
        &self,
        width: IndexId,
        surface: &impl KeywordSurface,
    ) -> String {
        match self.types.get_index(width) {
            IndexExpr::Infer(_) | IndexExpr::Unspecified => "_".to_owned(),
            IndexExpr::Tuple(_) => self.format_figura(width, surface),
            _ if self.index_has_runtime(width) => self.format_figura(width, surface),
            IndexExpr::Literal(_) | IndexExpr::Param(_) => format!(
                "{} {}",
                surface.keyword(TokenKind::Magnitudo),
                self.format_figura_term(width, surface)
            ),
            _ => format!(
                "{} ({})",
                surface.keyword(TokenKind::Magnitudo),
                self.format_figura_term(width, surface)
            ),
        }
    }

    /// Spell a bounded collection or text capacity with its localized size marker.
    ///
    /// The capacity is a scalar maximum length supplied by type emission, not a
    /// current element count. Inference/unspecified terms print bare `_`; runtime
    /// terms reuse `format_figura` to avoid a second lift. Other terms follow the
    /// marker without additional grouping. This does not validate scalar shape or
    /// capacity bounds, and inherits `format_figura`'s arena/error preconditions.
    pub(super) fn list_count_to_faber(
        &self,
        capacity: IndexId,
        surface: &impl KeywordSurface,
    ) -> String {
        match self.types.get_index(capacity) {
            IndexExpr::Infer(_) | IndexExpr::Unspecified => "_".to_owned(),
            // A runtime count already carries its own `size` lift.
            _ if self.index_has_runtime(capacity) => self.format_figura(capacity, surface),
            _ => format!(
                "{} {}",
                surface.keyword(TokenKind::Magnitudo),
                self.format_figura_term(capacity, surface)
            ),
        }
    }

    /// Test whether any reachable leaf reads a runtime origin.
    ///
    /// This structural test includes tuple dimensions and does not consult the
    /// name maps: an unspellable runtime leaf still requires runtime grouping.
    fn index_has_runtime(&self, index_id: IndexId) -> bool {
        match self.types.get_index(index_id) {
            IndexExpr::Runtime(_) => true,
            IndexExpr::Affine { base, .. } => self.index_has_runtime(*base),
            IndexExpr::Divide { numerator, .. } => self.index_has_runtime(*numerator),
            IndexExpr::Tuple(dims) => dims.iter().any(|dim| self.index_has_runtime(*dim)),
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => false,
        }
    }

    /// Spell a term without an outer size lift; callers choose the required lift.
    ///
    /// Signed affine offsets and division stay symbolic, without folding or
    /// checking divisibility. Division groups its numerator to retain its tree
    /// shape. Tuples delegate to the shape writer; holes and unspecified terms
    /// collapse to `_`. Runtime lookup may record a deferred error.
    fn format_figura_term(&self, index_id: IndexId, surface: &impl KeywordSurface) -> String {
        match self.types.get_index(index_id) {
            IndexExpr::Literal(value) => value.to_string(),
            IndexExpr::Param(symbol) => self.interner.resolve(*symbol).to_owned(),
            IndexExpr::Affine { base, offset } => {
                let base = self.format_figura_term(*base, surface);
                if *offset < 0 {
                    format!("{base} - {}", offset.unsigned_abs())
                } else {
                    format!("{base} + {offset}")
                }
            }
            IndexExpr::Divide { numerator, divisor } => {
                format!(
                    "({}) / {divisor}",
                    self.format_figura_term(*numerator, surface)
                )
            }
            // Callers hand tuples to `format_figura`; recursing keeps the
            // match total without a panic arm.
            IndexExpr::Tuple(_) => self.format_figura(index_id, surface),
            IndexExpr::Runtime(source) => self.format_runtime_extent(source),
            IndexExpr::Infer(_) | IndexExpr::Unspecified => "_".to_owned(),
        }
    }

    /// Recover a runtime scalar's source name from emission-local name maps.
    ///
    /// Binding IDs address the current module's names; parameter ordinals address
    /// the enclosing function's declaration-order parameters. A missing entry or
    /// any carrier-axis/expression/call-origin form has no spelling here: record
    /// `runtime_extent_unrepresentable_in_source` and return `<error>`. Inventing
    /// a constant or an axis access would discard the origin's semantic identity.
    fn format_runtime_extent(&self, source: &RuntimeExtentId) -> String {
        let symbol = match source {
            RuntimeExtentId::ScalarBinding(def_id) => {
                self.runtime_value_names.borrow().get(def_id).copied()
            }
            RuntimeExtentId::ScalarParameter { parameter } => self
                .runtime_parameter_names
                .borrow()
                .get(parameter)
                .copied(),
            RuntimeExtentId::TensorBindingAxis { .. } | RuntimeExtentId::TensorFieldAxis { .. } => {
                None
            }
            RuntimeExtentId::ScalarExpression { .. }
            | RuntimeExtentId::ExpressionAxis { .. }
            | RuntimeExtentId::ExpressionFieldAxis { .. }
            | RuntimeExtentId::CallArgumentAxis { .. }
            | RuntimeExtentId::CallArgumentFieldAxis { .. }
            | RuntimeExtentId::FunctionParameterAxis { .. }
            | RuntimeExtentId::FunctionParameterFieldAxis { .. } => None,
        };
        if let Some(symbol) = symbol {
            return self.symbol_to_string(symbol);
        }

        self.record_type_emission_error(CodegenError {
            message: "runtime-origin dimension has no source Figura spelling".to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "runtime_extent_unrepresentable_in_source",
            )],
        })
    }
}

#[cfg(test)]
#[path = "figura_test.rs"]
mod tests;
