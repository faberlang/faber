//! Shared read-only on-demand IR emitter backing both `faber lsp` (`faber/viewIr`)
//! and `faber mcp serve` (`faber_emit_ir`).
//!
//! Runs the compiler's canonical in-memory HIR, MIR, KIR, and LIR emitters without
//! mutating files on disk or executing user code.

use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, render_message_with_pack};
use radix::module::driver::Config;
use radix::module::locale::LocalePack;
use radix_lsp::{IrStage, IrViewOutput, IrViewProvider, IrViewRequest, split_ir_document};

/// Default target profile for KIR emission when a caller omits `profile`.
const DEFAULT_KIR_PROFILE: &str = "cranelift";

/// Product-backed read-only IR emitter shared by `faber lsp` and `faber mcp serve`.
#[derive(Clone)]
pub struct FaberIrViewProvider {
    compiler_config: Config,
    diagnostics_pack: Option<LocalePack>,
}

impl FaberIrViewProvider {
    /// Construct an IR view provider using the host's base compiler config and diagnostic pack.
    #[must_use]
    pub fn new(compiler_config: Config, diagnostics_pack: Option<LocalePack>) -> Self {
        Self {
            compiler_config,
            diagnostics_pack,
        }
    }

    fn base_config_for(&self, request: &IrViewRequest<'_>, target: Target) -> Config {
        let mut config = self.compiler_config.clone().with_target(target);
        if let Some(overlays) = request.overlays
            && !overlays.is_empty()
        {
            config = config.with_source_overlay(overlays.clone());
        }
        if let Some(path) = request.path
            && let Ok(policy) =
                faber_cli::package::resolve_diagnostic_policy(&config.diagnostic_policy, path)
        {
            config = config.with_diagnostic_policy(policy);
        }
        config
    }

    fn render_diagnostics(&self, diagnostics: &[Diagnostic]) -> String {
        diagnostics
            .iter()
            .map(|diag| render_message_with_pack(diag, self.diagnostics_pack.as_ref()))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[cfg(feature = "hir-fhir")]
    fn emit_hir(&self, request: &IrViewRequest<'_>, source_name: &str) -> Result<String, String> {
        let config = self.base_config_for(request, Target::HirFhir);
        radix::services::emit_portable_hir_document_with_host_float_widen(
            &config,
            source_name,
            request.source,
            false,
        )
        .map(|output| output.text)
        .map_err(|diagnostics| self.render_diagnostics(&diagnostics))
    }

    #[cfg(not(feature = "hir-fhir"))]
    fn emit_hir(&self, _request: &IrViewRequest<'_>, _source_name: &str) -> Result<String, String> {
        Err(
            "HIR emission is not enabled in this faber build (requires the 'hir-fhir' feature)"
                .to_owned(),
        )
    }

    #[cfg(feature = "run")]
    fn emit_mir(&self, request: &IrViewRequest<'_>, source_name: &str) -> Result<String, String> {
        let config = self.base_config_for(request, Target::MirStepper);
        radix::services::mir_output_for_source_with_arena(
            source_name,
            request.source,
            config,
            false,
            false,
        )
        .map_err(|messages| messages.join("\n"))
    }

    #[cfg(not(feature = "run"))]
    fn emit_mir(&self, _request: &IrViewRequest<'_>, _source_name: &str) -> Result<String, String> {
        Err(
            "MIR emission is not enabled in this faber build (requires the 'run' feature)"
                .to_owned(),
        )
    }

    #[cfg(all(feature = "run", feature = "kir"))]
    fn emit_kir(&self, request: &IrViewRequest<'_>) -> Result<String, String> {
        let Some(path) = request.path else {
            return Err("KIR emission requires a workspace .fab file path".to_owned());
        };
        let profile = request
            .profile
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .unwrap_or(DEFAULT_KIR_PROFILE);
        let config = self.base_config_for(request, Target::MirStepper);
        faber_cli::package::kir_document::emit_documents(&config, path, profile)
            .map_err(|diagnostics| self.render_diagnostics(&diagnostics))
    }

    #[cfg(not(all(feature = "run", feature = "kir")))]
    fn emit_kir(&self, _request: &IrViewRequest<'_>) -> Result<String, String> {
        Err("KIR emission is not enabled in this faber build (requires the 'run' and 'kir' features)".to_owned())
    }

    #[cfg(feature = "lir")]
    fn emit_lir(&self, request: &IrViewRequest<'_>, source_name: &str) -> Result<String, String> {
        let config = self.base_config_for(request, Target::MirStepper);
        radix::services::emit_portable_lir_document(source_name, request.source, config)
            .map(|output| output.text)
            .map_err(|messages| messages.join("\n"))
    }

    #[cfg(not(feature = "lir"))]
    fn emit_lir(&self, _request: &IrViewRequest<'_>, _source_name: &str) -> Result<String, String> {
        Err(
            "LIR emission is not enabled in this faber build (requires the 'lir' feature)"
                .to_owned(),
        )
    }
}

impl IrViewProvider for FaberIrViewProvider {
    fn emit_ir(&self, request: &IrViewRequest<'_>) -> Result<IrViewOutput, String> {
        if request.stage != IrStage::Kir && request.profile.is_some() {
            return Err(format!(
                "'profile' is only supported for stage 'kir', not '{}'",
                request.stage.as_str()
            ));
        }
        let source_name = request
            .path
            .map_or_else(|| request.name.to_owned(), |p| p.display().to_string());
        let document = match request.stage {
            IrStage::Hir => self.emit_hir(request, &source_name)?,
            IrStage::Mir => self.emit_mir(request, &source_name)?,
            IrStage::Kir => self.emit_kir(request)?,
            IrStage::Lir => self.emit_lir(request, &source_name)?,
        };
        Ok(split_ir_document(request.stage, document))
    }
}
