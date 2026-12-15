//! Ingest identity-resolved shader contract assertions into graphics source facts.
//!
//! The driver supplies analyzed HIR, its type arena/interner, resolver, a diagnostic file label,
//! and a mutable diagnostic list. Top-level functions annotated `shader_contract` register a role
//! by `DefId`; selectively imported roles register by their consumer binding `DefId`. Only a call
//! that is the whole condition of an `Adfirma` expression can contribute a fact. Aliases/member
//! spellings alone do not establish contract identity: a namespace member call is recognized only
//! when its receiver resolves to a module whose file interface records the role, and indirect
//! callees are ignored by this collector.
//!
//! This is a structural HIR walk, not execution or reachability analysis. It visits assertions
//! in all walked bodies, including code that may not execute; declarations come from assertion
//! conditions, not failure-message text. Role-specific ingestion requires exact arity and integer
//! or string literals at fact positions; integer constants may use resolved values. The first two
//! vertex-layout arguments are not facts and are ignored. Registration checks role strings, not function signatures.
//!
//! MIR code-table conversions reject unknown enum codes. Numeric fields narrowed to `u32` use
//! `u32::MAX` on overflow; this layer does not separately reject that sentinel for locations,
//! binding indices, or counts. Duplicate keys reject the later fact, including identical
//! redeclarations, while independent facts remain in traversal order. Resource declarations
//! and bound-resource declarations share a `(group, binding)` uniqueness namespace.
//!
//! Errors append structured analysis diagnostics and collection continues; returned facts can
//! therefore be partial and are not an admission token. The caller must honor diagnostics
//! before output generation. Empty vectors mean no accepted declarations, not inferred defaults.
//! Facts retain callee identity and call span as provenance. The driver's
//! `collect_graphics_source_facts` carries them into the analyzed module for later MIR graphics
//! and reflection consumers; MIR owns the shared code enums and fact structures. Collection is
//! not shader ABI admission: it does not verify stage signatures, cross-stage agreement,
//! resource extents, or device limits. This module performs no I/O or shader execution.

use handroll::{FxHashMap, FxHashSet};

use crate::diagnostics::{Diagnostic, DiagnosticPhase, Span};
use crate::hir::visit::{HirVisitor, walk_expr};
use crate::hir::{DefId, HirCallArg, HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirModule};
use crate::lexer::Interner;
use crate::semantic::file_interface::InterfaceConstValue;
use crate::semantic::{Primitive, Resolver, SymbolKind, TypeTable};

use radix_mir::{
    ContractProvenance, MirAbiError, MirDepthStencilState, MirScalarLayout, MirStencilFaceState, MirType,
    ShaderBoundResourceBinding, ShaderFragmentOutput, ShaderPipelineState, ShaderResourceBinding, ShaderVarying,
    ShaderVertexAttribute, color_target_format_from_code, depth_compare_function_from_code, input_step_mode_from_code,
    primitive_topology_from_code, resource_access_from_code, resource_kind_from_code, resource_role_from_code,
    stage_io_role_from_code, varying_interpolation_from_code, vertex_format_from_code,
};

/// Compiler-owned annotation family used to register resolved contract-function identities.
/// Its argument selects a role; a matching family name alone is not a fact declaration.
pub(crate) const SHADER_CONTRACT_ANNOTATION: &str = "shader_contract";

/// A recognized role on the compiler-defined generic contract surface.
///
/// Roles select argument decoding and fact-key uniqueness. They do not certify that the
/// annotated function has a compatible callable signature or that its body returns true.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ShaderContractRole {
    /// Vertex input location, format, byte offset/stride, step mode, semantic, and IO role.
    VertexLayout,
    /// Inter-stage varying location, format, interpolation, semantic, and IO role.
    Varying,
    /// Fragment output location, format, and IO role, without a semantic name.
    FragmentOutput,
    /// One pipeline's color format, optional depth state, topology, and vertex count.
    Pipeline,
    /// Fully described resource slot, including scalar layout and source name.
    ResourceBinding,
    /// Resource slot and source name whose remaining metadata is supplied downstream.
    BoundResourceBinding,
}

impl ShaderContractRole {
    /// Parse the exact compiler-owned role string; unknown strings have no role.
    fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling {
            "vertex_layout" => Some(Self::VertexLayout),
            "varying" => Some(Self::Varying),
            "fragment_output" => Some(Self::FragmentOutput),
            "pipeline" => Some(Self::Pipeline),
            "resource_binding" => Some(Self::ResourceBinding),
            "bound_resource_binding" => Some(Self::BoundResourceBinding),
            _ => None,
        }
    }

    /// Canonical annotation/diagnostic spelling, independent of reader locale.
    #[must_use]
    pub(crate) fn spelling(self) -> &'static str {
        match self {
            Self::VertexLayout => "vertex_layout",
            Self::Varying => "varying",
            Self::FragmentOutput => "fragment_output",
            Self::Pipeline => "pipeline",
            Self::ResourceBinding => "resource_binding",
            Self::BoundResourceBinding => "bound_resource_binding",
        }
    }
}

/// Accepted contract facts in HIR traversal order, grouped by role.
///
/// Empty vectors carry no implicit defaults. Nonempty facts can coexist with errors in the
/// caller's diagnostic list; consumers must not treat this carrier as proof of successful
/// analysis. Every fact's provenance identifies the registered callee and assertion call span.
#[derive(Debug, Clone, Default)]
pub(crate) struct ShaderContractFacts {
    /// Vertex inputs, unique by location across this module's accepted declarations.
    pub vertex_attributes: Vec<ShaderVertexAttribute>,
    /// Inter-stage varyings, independently unique by location.
    pub varyings: Vec<ShaderVarying>,
    /// Fragment outputs, independently unique by location and carrying `semantic: None`.
    pub fragment_outputs: Vec<ShaderFragmentOutput>,
    /// Zero or one pipeline declaration; a later declaration produces a diagnostic.
    pub pipeline_states: Vec<ShaderPipelineState>,
    /// Explicit resource metadata, with element types from the supplied type arena.
    pub resource_bindings: Vec<ShaderResourceBinding>,
    /// Named resource slots awaiting downstream metadata; keys cannot overlap explicit slots.
    pub bound_resource_bindings: Vec<ShaderBoundResourceBinding>,
}

/// Collect shader-contract facts from the analyzed unit.
///
/// The contract surface is registered from `@ shader_contract "<role>"`
/// annotations on functions declared in the unit or imported through a file interface; contract
/// calls are recognized by the resolved callee `DefId` or, for namespace member calls, the
/// resolver's module binding and canonical member role, never by spelling alone. HIR IDs, symbols,
/// and types must belong to the same analysis. Existing diagnostics remain, with new analysis errors
/// appended under `file`; malformed recognized facts are skipped, not defaulted. Ordinary
/// assertions and non-direct calls produce no facts. Neither HIR nor the arenas are mutated.
///
/// The returned facts may be partial after errors. The caller owns the fail-closed decision
/// before emission; collection deliberately continues to expose independent source errors.
/// Positions refer to the existing `HirCallArg` order; labels, spread flags, and generic call
/// arguments do not participate in fact decoding. The caller must run semantic call checking
/// rather than use this collector to validate argument binding.
pub(crate) fn collect_shader_contract_facts(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    file: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> ShaderContractFacts {
    let mut surface: FxHashMap<DefId, ShaderContractRole> = FxHashMap::default();
    register_contract_surface(hir, interner, file, diagnostics, &mut surface);

    let mut constants = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Constant(konst) if konst.statica.is_some() && !konst.mutable => {
                if let Some(value) = crate::semantic::passes::const_int_value(&konst.value) {
                    constants.insert(item.def_id, value);
                }
            }
            HirItemKind::Import(import) if import.selective => {
                for binding in &import.items {
                    if let Some(InterfaceConstValue::Int(value)) =
                        resolver.namespace_file_const_value_canonical(import.path, binding.name)
                    {
                        constants.insert(binding.def_id, *value);
                    }
                }
            }
            _ => {}
        }
    }
    let mut collector = ContractCollector {
        types,
        interner,
        resolver,
        surface: &surface,
        constants: &constants,
        facts: ShaderContractFacts::default(),
        diagnostics,
        file,
        keys: FactKeys::default(),
    };
    let mut visitor = AdfirmaVisitor { collector: &mut collector };
    visitor.visit_program(hir);
    collector.facts
}

/// Register every `@ shader_contract "<role>"` function in the unit into the
/// recognized surface, keyed by its resolved definition identity.
///
/// Only top-level function items participate. Repeating the same role is harmless; a different
/// role diagnoses a conflict while retaining the first. Annotation recognition does not check
/// the annotated function's parameter list, return type, or implementation.
fn register_contract_surface(
    hir: &HirModule,
    interner: &Interner,
    file: &str,
    diagnostics: &mut Vec<Diagnostic>,
    surface: &mut FxHashMap<DefId, ShaderContractRole>,
) {
    for item in &hir.items {
        let HirItemKind::Function(_) = &item.kind else {
            continue;
        };
        for annotation in &item.annotations {
            if interner.resolve(annotation.family) != SHADER_CONTRACT_ANNOTATION {
                continue;
            }
            let Some(role) = contract_role_from_annotation(annotation, interner) else {
                diagnostics.push(role_unknown_diagnostic(annotation, interner, file));
                continue;
            };
            // A function may carry at most one contract role; a second,
            // different role on the same definition is a conflicting
            // declaration.
            if let Some(existing) = surface.get(&item.def_id) {
                if *existing != role {
                    diagnostics.push(
                        Diagnostic::from_id_bridged_with_message(
                            crate::diagnostics::DiagnosticId::ShaderContractFactConflict,
                            format!(
                                "shader contract function carries conflicting roles '{}' and '{}'",
                                existing.spelling(),
                                role.spelling()
                            ),
                        )
                        .with_phase(DiagnosticPhase::Analysis)
                        .with_arg("role", role.spelling())
                        .with_arg("key", "role-declaration")
                        .with_span(annotation.span)
                        .with_file(file.to_owned()),
                    );
                }
                continue;
            }
            surface.insert(item.def_id, role);
        }
    }
}

/// Read the role string from `@ shader_contract "<role>"`. The surface accepts
/// a single string argument carrying the contract identity.
fn contract_role_from_annotation(
    annotation: &crate::hir::HirAnnotation,
    interner: &Interner,
) -> Option<ShaderContractRole> {
    let symbol = annotation.shader_contract_role(interner)?;
    ShaderContractRole::from_spelling(interner.resolve(symbol))
}

/// Preserve the promoted role as diagnostic detail, or use `<missing>` otherwise.
/// This diagnostic also covers bad annotation arity, not just unknown string spellings.
fn role_unknown_diagnostic(annotation: &crate::hir::HirAnnotation, interner: &Interner, file: &str) -> Diagnostic {
    let role = annotation
        .shader_contract_role(interner)
        .map(|symbol| interner.resolve(symbol).to_owned())
        .unwrap_or_else(|| "<missing>".to_owned());
    Diagnostic::from_id_bridged_with_message(
        crate::diagnostics::DiagnosticId::ShaderContractRoleUnknown,
        format!("shader contract annotation declares unknown role '{role}'"),
    )
    .with_phase(DiagnosticPhase::Analysis)
    .with_arg("role", role)
    .with_arg("annotation", SHADER_CONTRACT_ANNOTATION)
    .with_span(annotation.span)
    .with_file(file.to_owned())
}

/// Walk the HIR and hand every `adfirma` assertion condition to the collector.
/// Walking continues into conditions and messages, so nested assertions are inspected too.
struct AdfirmaVisitor<'a, 'b> {
    /// Mutable fact/diagnostic sink shared for the complete program walk.
    collector: &'a mut ContractCollector<'b>,
}

impl HirVisitor for AdfirmaVisitor<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Assert(cond, _) = &expr.kind {
            self.collector.ingest_assertion(cond);
        }
        walk_expr(self, expr);
    }
}

/// Fact identity keys already declared, for duplicate/conflict rejection.
#[derive(Debug, Clone, Default)]
struct FactKeys {
    /// Vertex input locations; offsets and semantics do not distinguish duplicate keys.
    vertex_locations: FxHashSet<u32>,
    /// Varying locations, independent of the vertex-input key space.
    varying_locations: FxHashSet<u32>,
    /// Fragment-output locations, independent of both input and varying key spaces.
    fragment_output_locations: FxHashSet<u32>,
    /// `(group, binding)` slots claimed by `resource_binding` and
    /// `bound_resource_binding` calls alike: one slot, one declaration.
    resource_bindings: FxHashSet<(u32, u32)>,
    /// Set only after a pipeline's codes validate, permitting at most one accepted pipeline.
    pipeline_declared: bool,
}

/// Borrowed semantic context plus per-walk facts and uniqueness state.
/// Role methods validate a complete fact before claiming its key or appending it, so a bad
/// declaration does not reserve a key against a later valid declaration.
struct ContractCollector<'a> {
    /// Coherent semantic type arena used for resource element-type identities.
    types: &'a TypeTable,
    /// Symbol namespace for annotations and string-literal payloads in the walked HIR.
    interner: &'a Interner,
    /// Consumer resolver used to recognize imported selective bindings and namespace members.
    resolver: &'a Resolver,
    /// First accepted role for each annotated top-level function definition.
    surface: &'a FxHashMap<DefId, ShaderContractRole>,
    /// Folded local and selectively imported integer constants by resolved identity.
    constants: &'a FxHashMap<DefId, i128>,
    /// Accepted rows only; rejected declarations never append placeholder rows.
    facts: ShaderContractFacts,
    /// Caller-owned diagnostics, appended to rather than replaced.
    diagnostics: &'a mut Vec<Diagnostic>,
    /// Diagnostic source label; spans remain byte ranges from the supplied HIR.
    file: &'a str,
    /// Module-wide uniqueness state, independent of runtime scope or control flow.
    keys: FactKeys,
}

impl ContractCollector<'_> {
    /// Inspect one assertion condition. Only calls whose callee resolves to a
    /// registered contract-role function are contract facts; every other
    /// assertion is an ordinary program assertion and produces no facts.
    fn ingest_assertion(&mut self, cond: &HirExpression) {
        match &cond.kind {
            HirExpressionKind::Call(callee, _, args, _) => match &callee.kind {
                HirExpressionKind::Path(def_id) => {
                    if let Some(&role) = self.surface.get(def_id) {
                        self.ingest_contract_call(role, Some(*def_id), args, cond.span);
                    } else if let Some(role) = self
                        .resolver
                        .selective_shader_contract_role(*def_id)
                        .and_then(ShaderContractRole::from_spelling)
                    {
                        // A selectively imported role function keeps its binding `DefId`; its
                        // exporter-declared role travels through the installed file interface.
                        self.ingest_contract_call(role, Some(*def_id), args, cond.span);
                    }
                }
                HirExpressionKind::Field(object, member) => {
                    self.ingest_namespace_member_call(object, *member, args, cond.span);
                }
                _ => {
                    // Indirect callees are ordinary assertions here, not contract facts.
                }
            },
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.ingest_namespace_member_call(receiver, *method, args, cond.span);
            }
            _ => {}
        }
    }

    /// Recognize `module.member(...)` when the receiver resolves to a namespace module.
    ///
    /// The module's file interface supplies the role by canonical member identity, so a shadowing
    /// local receiver never inherits an imported role. Member facts carry no callee `DefId`
    /// because namespace exports are not lowered to consumer definitions.
    fn ingest_namespace_member_call(
        &mut self,
        object: &HirExpression,
        member: crate::lexer::Symbol,
        args: &[HirCallArg],
        span: Span,
    ) {
        let HirExpressionKind::Path(module_def) = &object.kind else {
            return;
        };
        let Some(symbol) = self.resolver.get_symbol(*module_def) else {
            return;
        };
        if symbol.kind != SymbolKind::Module {
            return;
        }
        let Some(role) = self
            .resolver
            .namespace_file_shader_contract_role_canonical(symbol.name, member)
            .and_then(ShaderContractRole::from_spelling)
        else {
            return;
        };
        self.ingest_contract_call(role, None, args, span);
    }

    /// Dispatch only after assertion shape and registered identity have been established.
    /// Each role owns its exact arity check before indexing positional arguments.
    fn ingest_contract_call(
        &mut self,
        role: ShaderContractRole,
        callee: Option<DefId>,
        args: &[HirCallArg],
        span: Span,
    ) {
        match role {
            ShaderContractRole::VertexLayout => self.ingest_vertex_layout(callee, args, span),
            ShaderContractRole::Varying => self.ingest_varying(callee, args, span),
            ShaderContractRole::FragmentOutput => self.ingest_fragment_output(callee, args, span),
            ShaderContractRole::Pipeline => self.ingest_pipeline(callee, args, span),
            ShaderContractRole::ResourceBinding => self.ingest_resource_binding(callee, args, span),
            ShaderContractRole::BoundResourceBinding => self.ingest_bound_resource_binding(callee, args, span),
        }
    }

    /// Record the declaration identity and call site rather than inventing backend provenance.
    fn provenance(callee: Option<DefId>, span: Span) -> ContractProvenance {
        ContractProvenance { source: callee, span }
    }

    /// Read an unsigned integer literal or resolved constant.
    /// `index` must be in bounds after the role's arity check; no arithmetic folding occurs here.
    fn int_arg(&mut self, args: &[HirCallArg], index: usize, role: ShaderContractRole, span: Span) -> Option<u64> {
        let value = match &args[index].expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value),
            HirExpressionKind::Path(def_id) => self
                .constants
                .get(def_id)
                .and_then(|value| u64::try_from(*value).ok()),
            HirExpressionKind::Field(object, member) => {
                if let HirExpressionKind::Path(module) = &object.kind {
                    self.resolver
                        .get_symbol(*module)
                        .filter(|symbol| symbol.kind == SymbolKind::Module)
                        .and_then(|symbol| {
                            self.resolver
                                .namespace_file_const_value_canonical(symbol.name, *member)
                        })
                        .and_then(|value| match value {
                            InterfaceConstValue::Int(value) => u64::try_from(*value).ok(),
                            _ => None,
                        })
                } else {
                    None
                }
            }
            _ => None,
        };
        if value.is_none() {
            self.push_non_constant_diagnostic(role, index, span);
        }
        value
    }

    /// Copy the interner's literal string payload without evaluating or unescaping expressions.
    /// `index` must be in bounds after the role's arity check; `None` includes a diagnostic.
    fn string_arg(
        &mut self,
        args: &[HirCallArg],
        index: usize,
        role: ShaderContractRole,
        span: Span,
    ) -> Option<String> {
        if let HirExpressionKind::Literal(HirLiteral::String(symbol)) = &args[index].expr.kind {
            Some(self.interner.resolve(*symbol).to_owned())
        } else {
            self.push_non_constant_diagnostic(role, index, span);
            None
        }
    }

    /// Unwrap a fail-closed code conversion; a rejected code pushes an
    /// unsupported-code diagnostic and aborts the current fact.
    fn convert_code<T>(
        &mut self,
        conversion: impl FnOnce(u32) -> Result<T, MirAbiError>,
        code: u32,
        span: Span,
    ) -> Option<T> {
        match conversion(code) {
            Ok(value) => Some(value),
            Err(error) => {
                self.push_unsupported_code_diagnostic(error.message, span);
                None
            }
        }
    }

    /// Report the zero-based fact argument position, using the whole call as the primary span.
    fn push_non_constant_diagnostic(&mut self, role: ShaderContractRole, index: usize, span: Span) {
        self.diagnostics.push(
            Diagnostic::from_id_bridged_with_message(
                crate::diagnostics::DiagnosticId::ShaderContractArgNonConstant,
                format!(
                    "shader contract '{}' fact argument {} must be a compile-time constant",
                    role.spelling(),
                    index
                ),
            )
            .with_phase(DiagnosticPhase::Analysis)
            .with_arg("role", role.spelling())
            .with_arg("arg_index", index.to_string())
            .with_span(span)
            .with_file(self.file.to_owned()),
        );
    }

    /// Preserve code-table rejection detail under a stable issue and diagnostic code.
    fn push_unsupported_code_diagnostic(&mut self, detail: impl Into<String>, span: Span) {
        let detail = detail.into();
        self.diagnostics.push(
            Diagnostic::from_id_bridged_with_message(
                crate::diagnostics::DiagnosticId::ShaderContractCodeUnsupported,
                format!("shader contract fact rejected: unsupported code: {detail}"),
            )
            .with_phase(DiagnosticPhase::Analysis)
            .with_arg("detail", detail)
            .with_span(span)
            .with_file(self.file.to_owned()),
        );
    }

    /// Distinguish malformed call shape from non-constant arguments before any indexing occurs.
    fn push_arg_count_diagnostic(&mut self, role: ShaderContractRole, expected: usize, span: Span) {
        self.diagnostics.push(
            Diagnostic::from_id_bridged_with_message(
                crate::diagnostics::DiagnosticId::ShaderContractArgCount,
                format!(
                    "shader contract '{}' fact call has the wrong argument count (expected {expected} arguments)",
                    role.spelling()
                ),
            )
            .with_phase(DiagnosticPhase::Analysis)
            .with_arg("role", role.spelling())
            .with_arg("expected", expected.to_string())
            .with_span(span)
            .with_file(self.file.to_owned()),
        );
    }

    /// Diagnose the later declaration without replacing the previously accepted fact.
    fn push_conflict_diagnostic(&mut self, role: ShaderContractRole, key: impl Into<String>, span: Span) {
        let key: String = key.into();
        self.diagnostics.push(
            Diagnostic::from_id_bridged_with_message(
                crate::diagnostics::DiagnosticId::ShaderContractFactConflict,
                format!(
                    "shader contract '{}' fact conflicts with an earlier declaration (key '{key}')",
                    role.spelling()
                ),
            )
            .with_phase(DiagnosticPhase::Analysis)
            .with_arg("role", role.spelling())
            .with_arg("key", key)
            .with_span(span)
            .with_file(self.file.to_owned()),
        );
    }

    /// Ingest `(geo, index, source_name, location, format, offset_bytes, stride_bytes, step, io)`.
    /// `geo` and `index` are outside the reflection fact and are not read or literal-checked.
    /// Format, step, and IO use MIR code tables; offsets and strides retain their `u64` units.
    /// No offset/stride alignment or extent relation is established by accepting the row.
    fn ingest_vertex_layout(&mut self, callee: Option<DefId>, args: &[HirCallArg], span: Span) {
        let role = ShaderContractRole::VertexLayout;
        if args.len() != 9 {
            self.push_arg_count_diagnostic(role, 9, span);
            return;
        }
        let Some(source_name) = self.string_arg(args, 2, role, span) else {
            return;
        };
        let Some(location) = self.int_arg(args, 3, role, span) else {
            return;
        };
        let Some(format_code) = self.int_arg(args, 4, role, span) else {
            return;
        };
        let Some(offset_bytes) = self.int_arg(args, 5, role, span) else {
            return;
        };
        let Some(stride_bytes) = self.int_arg(args, 6, role, span) else {
            return;
        };
        let Some(step_mode_code) = self.int_arg(args, 7, role, span) else {
            return;
        };
        let Some(stage_io_role_code) = self.int_arg(args, 8, role, span) else {
            return;
        };
        // Enum converters reject the overflow sentinel. Plain numeric fields instead retain
        // it; this ingestion layer does not separately validate target index limits.
        let location = u32::try_from(location).unwrap_or(u32::MAX);
        let format_code = u32::try_from(format_code).unwrap_or(u32::MAX);
        let step_mode_code = u32::try_from(step_mode_code).unwrap_or(u32::MAX);
        let stage_io_role_code = u32::try_from(stage_io_role_code).unwrap_or(u32::MAX);
        let Some(format) = self.convert_code(vertex_format_from_code, format_code, span) else {
            return;
        };
        let Some(step_mode) = self.convert_code(input_step_mode_from_code, step_mode_code, span) else {
            return;
        };
        let Some(io_role) = self.convert_code(stage_io_role_from_code, stage_io_role_code, span) else {
            return;
        };
        if !self.keys.vertex_locations.insert(location) {
            self.push_conflict_diagnostic(role, format!("location-{location}"), span);
            return;
        }
        self.facts.vertex_attributes.push(ShaderVertexAttribute {
            semantic: Some(source_name),
            location,
            format,
            offset_bytes,
            stride_bytes,
            step_mode,
            role: io_role,
            provenance: Self::provenance(callee, span),
        });
    }

    /// Ingest `(source_name, location, format, interpolation, io)` with explicit stage-IO role.
    /// Source names do not infer roles; all enum-like fields pass through shared MIR code tables.
    fn ingest_varying(&mut self, callee: Option<DefId>, args: &[HirCallArg], span: Span) {
        let role = ShaderContractRole::Varying;
        if args.len() != 5 {
            self.push_arg_count_diagnostic(role, 5, span);
            return;
        }
        let Some(semantic) = self.string_arg(args, 0, role, span) else {
            return;
        };
        let Some(location) = self.int_arg(args, 1, role, span) else {
            return;
        };
        let Some(format_code) = self.int_arg(args, 2, role, span) else {
            return;
        };
        let Some(interpolation_code) = self.int_arg(args, 3, role, span) else {
            return;
        };
        let Some(stage_io_role_code) = self.int_arg(args, 4, role, span) else {
            return;
        };
        let location = u32::try_from(location).unwrap_or(u32::MAX);
        let format_code = u32::try_from(format_code).unwrap_or(u32::MAX);
        let interpolation_code = u32::try_from(interpolation_code).unwrap_or(u32::MAX);
        let stage_io_role_code = u32::try_from(stage_io_role_code).unwrap_or(u32::MAX);
        let Some(format) = self.convert_code(vertex_format_from_code, format_code, span) else {
            return;
        };
        let Some(interpolation) = self.convert_code(varying_interpolation_from_code, interpolation_code, span) else {
            return;
        };
        let Some(io_role) = self.convert_code(stage_io_role_from_code, stage_io_role_code, span) else {
            return;
        };
        if !self.keys.varying_locations.insert(location) {
            self.push_conflict_diagnostic(role, format!("location-{location}"), span);
            return;
        }
        self.facts.varyings.push(ShaderVarying {
            semantic,
            location,
            format,
            interpolation,
            role: io_role,
            provenance: Self::provenance(callee, span),
        });
    }

    /// Ingest `(location, format, io)` without synthesizing a semantic name.
    /// Location uniqueness is local to fragment outputs, not shared with inputs or varyings.
    fn ingest_fragment_output(&mut self, callee: Option<DefId>, args: &[HirCallArg], span: Span) {
        let role = ShaderContractRole::FragmentOutput;
        if args.len() != 3 {
            self.push_arg_count_diagnostic(role, 3, span);
            return;
        }
        let Some(location) = self.int_arg(args, 0, role, span) else {
            return;
        };
        let Some(format_code) = self.int_arg(args, 1, role, span) else {
            return;
        };
        let Some(stage_io_role_code) = self.int_arg(args, 2, role, span) else {
            return;
        };
        let location = u32::try_from(location).unwrap_or(u32::MAX);
        let format_code = u32::try_from(format_code).unwrap_or(u32::MAX);
        let stage_io_role_code = u32::try_from(stage_io_role_code).unwrap_or(u32::MAX);
        let Some(format) = self.convert_code(vertex_format_from_code, format_code, span) else {
            return;
        };
        let Some(io_role) = self.convert_code(stage_io_role_from_code, stage_io_role_code, span) else {
            return;
        };
        if !self.keys.fragment_output_locations.insert(location) {
            self.push_conflict_diagnostic(role, format!("location-{location}"), span);
            return;
        }
        self.facts.fragment_outputs.push(ShaderFragmentOutput {
            semantic: None,
            location,
            format,
            role: io_role,
            provenance: Self::provenance(callee, span),
        });
    }

    /// Ingest `(color_format, depth_compare, depth_write, topology, vertex_count)`.
    /// Depth comparison zero means no depth attachment; otherwise any nonzero depth-write
    /// integer enables writes. Stencil faces are disabled and masks are filled with all bits.
    /// Exactly one color format is recorded; zero vertex count is not rejected here.
    fn ingest_pipeline(&mut self, callee: Option<DefId>, args: &[HirCallArg], span: Span) {
        let role = ShaderContractRole::Pipeline;
        if args.len() != 5 {
            self.push_arg_count_diagnostic(role, 5, span);
            return;
        }
        let Some(color_target_code) = self.int_arg(args, 0, role, span) else {
            return;
        };
        let Some(depth_compare_code) = self.int_arg(args, 1, role, span) else {
            return;
        };
        let Some(depth_write_code) = self.int_arg(args, 2, role, span) else {
            return;
        };
        let Some(topology_code) = self.int_arg(args, 3, role, span) else {
            return;
        };
        let Some(vertex_count) = self.int_arg(args, 4, role, span) else {
            return;
        };
        let color_target_code = u32::try_from(color_target_code).unwrap_or(u32::MAX);
        let topology_code = u32::try_from(topology_code).unwrap_or(u32::MAX);
        let depth_compare_code = u32::try_from(depth_compare_code).unwrap_or(u32::MAX);
        let Some(color_target) = self.convert_code(color_target_format_from_code, color_target_code, span) else {
            return;
        };
        let Some(topology) = self.convert_code(primitive_topology_from_code, topology_code, span) else {
            return;
        };
        if self.keys.pipeline_declared {
            self.push_conflict_diagnostic(role, "pipeline", span);
            return;
        }
        let depth_stencil = if depth_compare_code == 0 {
            None
        } else {
            let Some(depth_compare) = self.convert_code(depth_compare_function_from_code, depth_compare_code, span)
            else {
                return;
            };
            Some(MirDepthStencilState {
                depth_write_enabled: depth_write_code != 0,
                depth_compare,
                stencil_read_mask: u32::MAX,
                stencil_write_mask: u32::MAX,
                stencil_front: MirStencilFaceState::DISABLED,
                stencil_back: MirStencilFaceState::DISABLED,
            })
        };
        self.keys.pipeline_declared = true;
        self.facts.pipeline_states.push(ShaderPipelineState {
            topology,
            color_target_formats: vec![color_target],
            depth_stencil,
            vertex_count: u32::try_from(vertex_count).unwrap_or(u32::MAX),
            provenance: Self::provenance(callee, span),
        });
    }

    /// Ingest `(group, binding, source_name)` without guessing resource kind or layout.
    /// Shares slot uniqueness with fully specified resources even when names differ.
    fn ingest_bound_resource_binding(&mut self, callee: Option<DefId>, args: &[HirCallArg], span: Span) {
        let role = ShaderContractRole::BoundResourceBinding;
        if args.len() != 3 {
            self.push_arg_count_diagnostic(role, 3, span);
            return;
        }
        let Some(group) = self.int_arg(args, 0, role, span) else {
            return;
        };
        let Some(binding) = self.int_arg(args, 1, role, span) else {
            return;
        };
        let Some(source_name) = self.string_arg(args, 2, role, span) else {
            return;
        };
        let group = u32::try_from(group).unwrap_or(u32::MAX);
        let binding = u32::try_from(binding).unwrap_or(u32::MAX);
        if !self.keys.resource_bindings.insert((group, binding)) {
            self.push_conflict_diagnostic(role, format!("group-{group}-binding-{binding}"), span);
            return;
        }
        self.facts
            .bound_resource_bindings
            .push(ShaderBoundResourceBinding {
                group,
                binding,
                source_name,
                provenance: Self::provenance(callee, span),
            });
    }

    /// Ingest `(group, binding, kind, role, access, element_count, layout, source_name, io)`.
    /// Layout determines physical byte width and semantic primitive family independently;
    /// element count remains `u64`, and no buffer extent or binding-limit validation occurs here.
    fn ingest_resource_binding(&mut self, callee: Option<DefId>, args: &[HirCallArg], span: Span) {
        let role = ShaderContractRole::ResourceBinding;
        if args.len() != 9 {
            self.push_arg_count_diagnostic(role, 9, span);
            return;
        }
        let Some(group) = self.int_arg(args, 0, role, span) else {
            return;
        };
        let Some(binding) = self.int_arg(args, 1, role, span) else {
            return;
        };
        let Some(kind_code) = self.int_arg(args, 2, role, span) else {
            return;
        };
        let Some(role_code) = self.int_arg(args, 3, role, span) else {
            return;
        };
        let Some(access_code) = self.int_arg(args, 4, role, span) else {
            return;
        };
        let Some(element_count) = self.int_arg(args, 5, role, span) else {
            return;
        };
        let Some(layout_code) = self.int_arg(args, 6, role, span) else {
            return;
        };
        let Some(source_name) = self.string_arg(args, 7, role, span) else {
            return;
        };
        let Some(stage_io_role_code) = self.int_arg(args, 8, role, span) else {
            return;
        };
        let group = u32::try_from(group).unwrap_or(u32::MAX);
        let binding = u32::try_from(binding).unwrap_or(u32::MAX);
        let kind_code = u32::try_from(kind_code).unwrap_or(u32::MAX);
        let role_code = u32::try_from(role_code).unwrap_or(u32::MAX);
        let access_code = u32::try_from(access_code).unwrap_or(u32::MAX);
        let stage_io_role_code = u32::try_from(stage_io_role_code).unwrap_or(u32::MAX);
        let Some(kind) = self.convert_code(resource_kind_from_code, kind_code, span) else {
            return;
        };
        let Some(role_kind) = self.convert_code(resource_role_from_code, role_code, span) else {
            return;
        };
        let Some(access) = self.convert_code(resource_access_from_code, access_code, span) else {
            return;
        };
        let Some(stage_io_role) = self.convert_code(stage_io_role_from_code, stage_io_role_code, span) else {
            return;
        };
        let Some((element_layout, element_byte_width)) = scalar_layout_from_code(layout_code) else {
            // Unknown scalar layout is a rejected code; surface it as an
            // unsupported-code diagnostic.
            self.push_unsupported_code_diagnostic("unsupported shader resource layout code", span);
            return;
        };
        if !self.keys.resource_bindings.insert((group, binding)) {
            self.push_conflict_diagnostic(role, format!("group-{group}-binding-{binding}"), span);
            return;
        }
        // Keep physical layout separate from semantic identity: sized integer/float packing
        // comes from the layout fields, not a newly synthesized semantic primitive type.
        self.facts.resource_bindings.push(ShaderResourceBinding {
            group,
            binding,
            kind,
            role: role_kind,
            access,
            element_ty: MirType::semantic(self.types.primitive(primitive_for_layout(element_layout))),
            element_layout,
            element_byte_width,
            element_count,
            source_name: Some(source_name),
            stage_io_role,
            provenance: Self::provenance(callee, span),
        });
    }
}

/// Convert physical element layout to its semantic primitive family.
/// Width/signedness remain in the layout fact; both integer layouts use `Numerus` here.
fn primitive_for_layout(layout: MirScalarLayout) -> Primitive {
    match layout {
        MirScalarLayout::F32 | MirScalarLayout::F64 => Primitive::Float,
        _ => Primitive::Int,
    }
}

/// Decode resource element layout and byte width: 1 = f32, 2 = f64, 3 = i32, 4 = u32.
/// `None` means unsupported code; the caller adds a structured rejection diagnostic.
fn scalar_layout_from_code(code: u64) -> Option<(MirScalarLayout, u16)> {
    match code {
        1 => Some((MirScalarLayout::F32, 4)),
        2 => Some((MirScalarLayout::F64, 8)),
        3 => Some((MirScalarLayout::I32, 4)),
        4 => Some((MirScalarLayout::U32, 4)),
        _ => None,
    }
}
