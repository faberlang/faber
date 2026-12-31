//! Diagnostic specification catalogs for lex, parse, and semantic errors and warnings.

pub mod catalog;
pub mod catalog_semantic;
pub mod catalog_syntax;

pub use catalog::{arg_value, quote_arg};
pub use catalog_semantic::semantic_spec;
pub use catalog_syntax::{lex_spec, parse_message, parse_spec};

/// Assemble the diagnostic schema used to validate reader-locale templates.
pub fn all_diagnostic_specs() -> Vec<radix_diagnostics::DiagnosticSpec> {
    let mut specs = vec![
        radix_diagnostics::locale_suggestion_spec(),
        radix_diagnostics::locale_unknown_spec(),
        radix_diagnostics::mixed_script_identifier_spec(),
        radix_diagnostics::package_diagnostic_spec(),
        radix_diagnostics::generic_air_specialization_spec(),
        radix_diagnostics::serialized_by_backend_spec(),
        radix_diagnostics::host_interpreter_spec(),
        radix_diagnostics::lane_interpreter_spec(),
    ];
    specs.extend(
        catalog_syntax::LEX_ERROR_KINDS
            .iter()
            .copied()
            .map(catalog_syntax::lex_spec),
    );
    specs.extend(
        catalog_syntax::PARSE_ERROR_KINDS
            .iter()
            .copied()
            .map(catalog_syntax::parse_spec),
    );
    specs.extend(
        catalog_semantic::SEMANTIC_ERROR_KINDS
            .iter()
            .copied()
            .map(catalog_semantic::semantic_spec),
    );
    specs.extend(catalog_semantic::WARNING_KINDS.iter().copied().map(|kind| {
        catalog_semantic::semantic_spec(radix_diagnostics::SemanticErrorKind::Warning(kind))
    }));
    specs
}
