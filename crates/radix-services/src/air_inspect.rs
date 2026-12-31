//! Analyzed-source AIR inspection service for `faber debug air`.
//!
//! Runs frontend preparation and semantic analysis, then lowers and validates
//! AIR primal graphs and synthesized backward companions without bridging to
//! MIR or executing user code.

use super::inspect::{format_mir_frontend_diagnostics, format_optional_location, source_file};

/// Analyze source under the development locale root and render lowered AIR
/// primal graphs and synthesized backward companions.
///
/// # Errors
///
/// Returns source-load, import-preparation, analysis, AIR-lowering, validation,
/// or companion-synthesis failures as human-readable lines.
pub fn air_output_for_source(name: &str, raw_source: &str) -> Result<String, Vec<String>> {
    air_output_for_source_with_config(
        name,
        raw_source,
        crate::driver::Config::default().with_dev_locale_root(),
    )
}

/// [`air_output_for_source`] under a caller-chosen driver config, so the
/// product CLI can read the source in its active reader locale (with file
/// frontmatter `locale` still taking precedence during analysis).
///
/// # Errors
///
/// Returns source-load, import-preparation, analysis, AIR-lowering, validation,
/// or companion-synthesis failures as human-readable lines. No program is run.
pub fn air_output_for_source_with_config(
    name: &str,
    raw_source: &str,
    config: crate::driver::Config,
) -> Result<String, Vec<String>> {
    let source_file =
        source_file(name.to_owned(), raw_source.to_owned()).map_err(|error| vec![error])?;
    let session =
        crate::driver::Session::new(config.with_target(crate::codegen::Target::MirStepper));
    let prepared = match crate::program::prepare_program_module_for_name(
        &source_file.name,
        raw_source,
        &session,
    ) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return Err(format_mir_frontend_diagnostics(
                &source_file,
                vec![*diagnostic],
            ));
        }
    };

    let mut analysis = match crate::driver::analyze_source(
        &prepared.session,
        &source_file.name,
        raw_source,
        crate::driver::AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    ) {
        Ok(analysis) => analysis,
        Err(diagnostics) => return Err(format_mir_frontend_diagnostics(&source_file, diagnostics)),
    };

    crate::driver::dump_air_for_analysis(&mut analysis).map_err(|error| {
        vec![format!(
            "error: {}: {}",
            format_optional_location(&source_file, error.span),
            error.message
        )]
    })
}

#[cfg(test)]
#[path = "air_inspect_test.rs"]
mod tests;
