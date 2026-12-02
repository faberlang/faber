//! Shape, vector-width, and bounded-capacity spelling for Faber source types.
//!
//! `types.rs` supplies `IndexId`s from the generator's type table and receives
//! owned strings for type arguments and fused heads. This module chooses size-lift
//! markers and grouping; semantic index construction, inference, and arithmetic
//! validation live in `radix-types` and semantic analysis. Reachable index edges
//! must be valid and acyclic, and parameter symbols need the matching interner.
//!
//! Runtime scalar origins need emission-local names: `module.rs` installs binding
//! names for the analyzed module, and `decl.rs` installs zero-based formal names
//! while rendering a function. Other runtime-origin forms have no spelling here.
//! Shape tuples retain axis order, including rank-zero `[]`; inference holes and
//! the unspecified-shape sentinel both spell `_`, losing that semantic distinction.
//!
//! Writers do not evaluate terms, solve holes, or check bounds and exact division.
//! An unspellable runtime origin records the first deferred `CodegenError` and
//! contributes `<error>` text, possibly inside a larger term. `FaberCodegen::generate`
//! discards the source on that error, so returned strings alone are not proof of
//! success. Only deferred error state is mutated; no arenas, files, or processes
//! are changed. Invalid arena handles can panic; recursive cycles are not detected.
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
    /// Arithmetic remains symbolic even when all leaves are literals. The result
    /// is a term only: no type head, angle brackets, or trailing separator is added.
    ///
    /// # Panics
    ///
    /// Out-of-range index IDs or parameter symbols panic through their arena
    /// lookups. All traversed index edges must be acyclic; no cycle check runs.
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
            IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { .. }) => "_".to_owned(),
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
                // Runtime origin is a property of the whole arithmetic term:
                // lifting each leaf separately would change the extent grammar.
                let term = self.format_figura_term(index_id, surface);
                format!("{} ({term})", surface.keyword(TokenKind::Magnitudo))
            }
        }
    }

    /// Spell a bounded capacity or vector lane count in canonical bracket form (`[N]`, `[_]`,
    /// `[N + 1]`, `[size n]`).
    ///
    /// Inferred and unspecified capacities emit `[_]`. Tuple shapes delegate to `format_figura`,
    /// runtime-origin terms keep their localized `size` lift inside `[...]`, and compile-time
    /// literals, parameters, and arithmetic terms print bare inside `[...]`.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range visited index IDs or parameter symbols.
    pub(super) fn bracketed_capacity_to_faber(
        &self,
        capacity: IndexId,
        surface: &impl KeywordSurface,
    ) -> String {
        match self.types.get_index(capacity) {
            IndexExpr::Infer(_) | IndexExpr::Unspecified => "[_]".to_owned(),
            IndexExpr::Tuple(_) => self.format_figura(capacity, surface),
            _ if self.index_has_runtime(capacity) => {
                format!("[{}]", self.format_figura(capacity, surface))
            }
            _ => format!("[{}]", self.format_figura_term(capacity, surface)),
        }
    }

    /// Spell a lane count in a long vector head such as `vector<T, size N>`.
    ///
    /// An inferred count keeps the `size` marker; tuple shapes and runtime terms
    /// delegate to `format_figura`, so an existing lift is not doubled. Other
    /// counts take a size marker, with compound terms parenthesized. This differs
    /// from a general Figura argument, where a literal or parameter stays bare.
    /// The caller owns the vector head and must supply a semantically valid width;
    /// the tuple arm preserves input shape rather than checking scalarity.
    ///
    /// Deferred errors and arena/acyclicity preconditions follow `format_figura`.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range visited index IDs or parameter symbols.
    pub(super) fn vector_width_to_faber(
        &self,
        width: IndexId,
        surface: &impl KeywordSurface,
    ) -> String {
        match self.types.get_index(width) {
            IndexExpr::Infer(_) | IndexExpr::Unspecified => {
                format!("{} _", surface.keyword(TokenKind::Magnitudo))
            }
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
    /// current element count. Inferred counts carry the `size` marker; runtime
    /// terms reuse `format_figura` to avoid a second lift. Other terms follow the
    /// marker without additional grouping, unlike the vector-width writer. This
    /// does not validate scalar shape or capacity bounds, and inherits
    /// `format_figura`'s deferred-error and arena/acyclicity preconditions. The
    /// result omits the collection head and its delimiters.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range visited index IDs or parameter symbols.
    pub(super) fn list_count_to_faber(
        &self,
        capacity: IndexId,
        surface: &impl KeywordSurface,
    ) -> String {
        match self.types.get_index(capacity) {
            IndexExpr::Infer(_) | IndexExpr::Unspecified => {
                format!("{} _", surface.keyword(TokenKind::Magnitudo))
            }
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
    /// `Infer` and `Unspecified` return false, not proof of a compile-time value.
    /// The walk does not memoize shared terms or diagnose invalid index graphs.
    fn index_has_runtime(&self, index_id: IndexId) -> bool {
        match self.types.get_index(index_id) {
            IndexExpr::Runtime(_) => true,
            IndexExpr::Affine { base, .. } => self.index_has_runtime(*base),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                self.index_has_runtime(*lhs) || self.index_has_runtime(*rhs)
            }
            IndexExpr::Divide { numerator, .. } => self.index_has_runtime(*numerator),
            IndexExpr::Tuple(dims) => dims.iter().any(|dim| self.index_has_runtime(*dim)),
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => false,
        }
    }

    /// Spell a term without an outer size lift; callers choose the required lift.
    ///
    /// Signed affine offsets and division stay symbolic, without folding or
    /// checking divisibility. Division groups its numerator to retain its tree
    /// shape, and nested additive/subtractive terms preserve left-associative
    /// precedence so `S - (E + M)` round-trips with parentheses while `(S - E) - M`
    /// renders as `S - E - M`. Negative affine offsets use unsigned magnitude so
    /// the minimum `i128` offset can be spelled without overflowing signed
    /// negation. Tuples delegate to the shape writer; holes and unspecified terms
    /// collapse to `_`. Runtime lookup may record a deferred error even inside a
    /// compound term.
    fn format_figura_term(&self, index_id: IndexId, surface: &impl KeywordSurface) -> String {
        self.format_shape_term_at_precedence(index_id, surface, 0)
    }

    /// Render one shape term with precedence awareness (`0` root, `1` additive, `2` tighter than additive).
    fn format_shape_term_at_precedence(
        &self,
        index_id: IndexId,
        surface: &impl KeywordSurface,
        parent_precedence: u8,
    ) -> String {
        let (text, prec) = match self.types.get_index(index_id) {
            IndexExpr::Literal(value) => (value.to_string(), 3),
            IndexExpr::Param(symbol) => (self.interner.resolve(*symbol).to_owned(), 3),
            IndexExpr::LengthRange {
                min,
                max,
                inclusive,
            } => {
                let glyph = if *inclusive { "…" } else { "‥" };
                let high = max.map_or_else(
                    || "∞".to_owned(),
                    |value| {
                        let endpoint = if *inclusive { value } else { value + 1 };
                        endpoint.to_string()
                    },
                );
                (format!("{min} {glyph} {high}"), 3)
            }
            IndexExpr::Affine { base, offset } => {
                let base = self.format_shape_term_at_precedence(*base, surface, 1);
                let rendered = if *offset < 0 {
                    format!("{base} - {}", offset.unsigned_abs())
                } else {
                    format!("{base} + {offset}")
                };
                (rendered, 1)
            }
            IndexExpr::Add { lhs, rhs } => (
                format!(
                    "{} + {}",
                    self.format_shape_term_at_precedence(*lhs, surface, 1),
                    self.format_shape_term_at_precedence(*rhs, surface, 1)
                ),
                1,
            ),
            IndexExpr::Subtract { lhs, rhs } => (
                format!(
                    "{} - {}",
                    self.format_shape_term_at_precedence(*lhs, surface, 1),
                    self.format_shape_term_at_precedence(*rhs, surface, 2)
                ),
                1,
            ),
            IndexExpr::Divide { numerator, divisor } => (
                format!(
                    "({}) / {divisor}",
                    self.format_shape_term_at_precedence(*numerator, surface, 0)
                ),
                2,
            ),
            // Callers hand tuples to `format_figura`; recursing keeps the
            // match total without a panic arm.
            IndexExpr::Tuple(_) => (self.format_figura(index_id, surface), 3),
            IndexExpr::Runtime(source) => (self.format_runtime_extent(source), 3),
            IndexExpr::Infer(_) | IndexExpr::Unspecified => ("_".to_owned(), 3),
        };
        if prec < parent_precedence {
            format!("({text})")
        } else {
            text
        }
    }

    /// Recover a runtime scalar's source name from emission-local name maps.
    ///
    /// Binding IDs address the current module's names; parameter ordinals are
    /// zero-based positions in the enclosing function's declaration-order formals.
    /// Only `ScalarBinding` and `ScalarParameter` consult those maps. A missing
    /// scalar entry or any other runtime-origin variant records
    /// `runtime_extent_unrepresentable_in_source` and returns `<error>`; later
    /// failures do not replace the generator's first recorded error. Inventing a
    /// constant or axis access would discard the origin's semantic identity.
    ///
    /// A recovered symbol keeps its spelling and is not evaluated or checked for
    /// visibility here. The caller adds the localized size lift, if required.
    fn format_runtime_extent(&self, source: &RuntimeExtentId) -> String {
        let symbol = match source {
            RuntimeExtentId::ScalarBinding(def_id) => self.runtime_value_names.get(def_id).copied(),
            RuntimeExtentId::ScalarParameter { parameter } => {
                self.render_state.borrow().parameter_name(*parameter)
            }
            RuntimeExtentId::TensorBindingAxis { .. }
            | RuntimeExtentId::TensorBindingElementAxis { .. }
            | RuntimeExtentId::TensorFieldAxis { .. }
            | RuntimeExtentId::ScalarExpression { .. }
            | RuntimeExtentId::ExpressionAxis { .. }
            | RuntimeExtentId::ExpressionFieldAxis { .. }
            | RuntimeExtentId::CallArgumentAxis { .. }
            | RuntimeExtentId::CallArgumentElementAxis { .. }
            | RuntimeExtentId::CallArgumentFieldAxis { .. }
            | RuntimeExtentId::FunctionParameterAxis { .. }
            | RuntimeExtentId::FunctionParameterElementAxis { .. }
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
