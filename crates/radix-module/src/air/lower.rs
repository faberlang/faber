//! HIR-to-AIR translation for concrete functions assigned to the AIR lane.
//!
//! This file owns selection and translation, including tensor call-site contracts and the
//! conversion of locally handled throws into value-producing branches. Lane assignment, purity
//! admission, generic specialization, and compile-time loop expansion belong to semantic passes.
//! The AIR node model, structural validator, reverse differentiation, fusion, and AIR-to-MIR
//! bridge are supplied through [`crate::air`], not implemented here.
//!
//! Input is error-free analyzed HIR plus its coherent type table, interner, and lane metadata.
//! Definition IDs stay in that module's namespace, symbols borrow that interner's identity, and
//! type/index IDs must belong to the supplied table. The caller must have run semantic AIR
//! admission and settled executable specialization/unrolling; this translator does not recheck
//! mutable/awaited local flags or implement general return/control-flow semantics.
//!
//! Output owns its graph but still references those semantic types and symbols. Successful
//! functions have dense zero-based [`AirFunctionId`]s in item order; parameters and bindings use
//! fresh per-function [`AirValueId`]s, not HIR node IDs. Calls retain source definition IDs.
//! An empty selected set is a successful empty program. Construction does not invoke structural
//! validation: the driver's `air_mir_from_analysis` validates before bridging and installing MIR.
//!
//! Rejections carry text, a text-derived issue string, and a source byte span. Traversal continues
//! across functions, but some expression walks stop at their first failed child; the collected
//! errors are not necessarily exhaustive. Any recorded error discards the complete result.
//! Inputs are borrowed without mutation; this phase only allocates data and performs no I/O,
//! process launch, diagnostic rendering, or execution. Invalid companion IDs can panic rather
//! than become source diagnostics. See `lower_test.rs` for focused translation/rejection checks.

use crate::air::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFieldKey, AirForwardOriginFacts, AirFunction, AirFunctionId,
    AirLiteral, AirMatchArm, AirNameAllocator, AirOriginRole, AirParam, AirPattern, AirProgram, AirSymConst,
    AirTensorOp, AirUnOp, AirValueId, IndexedGatherContract, IndexedScatterContract, TENSOR_ADDITA, TENSOR_ADDITA_BIAS,
    TENSOR_ATTENTION, TENSOR_GATHER, TENSOR_RMS_NORM, TENSOR_ROPE_NORM, binding_forward_role,
    concrete_attention_policy, finalize_batched_attention_contract, finalize_indexed_gather_contract,
    finalize_indexed_scatter_contract, finalize_layernorm_contract, finalize_rms_norm_contract,
    finalize_rope_norm_contract, function_forward_role, resolve_binding_int_list, validate_addita_bias_contract,
    validate_addita_same_shape, validate_gather_contract, validate_gather_runtime_contract, validate_rms_norm_contract,
    validate_rope_norm_contract,
};
use crate::hir::{
    DefId, HirBinOp, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLiteral,
    HirLocal, HirMatchArm, HirObjectKey, HirPattern, HirStatement, HirStatementKind, HirUnOp,
};
use crate::lexer::{Interner, Span, Symbol};
use crate::semantic::{IndexExpr, NumericWidth, Primitive, RadixLane, RadixLaneMetadata, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};

/// One concrete imported `RadixLane::Air` function carried into a caller's
/// `AirProgram` for cross-package call-graph AD generation.
#[derive(Debug, Clone)]
pub struct ImportedAirFunction {
    /// Package synthetic `DefId` (or caller-scoped `DefId`) referenced by callers.
    pub def_id: DefId,
    /// Cloned concrete HIR function whose symbols/types/local-defs belong to the caller unit.
    pub function: HirFunction,
    /// Original declaration span for lowering error attribution.
    pub span: Span,
    /// Provider unroll facts rekeyed onto this function's fresh locals.
    ///
    /// Scoped to the materialized function: import lowering consults this table
    /// and does not write the rows into the caller's origin map.
    pub origins: AirForwardOriginFacts,
}

/// One AIR lowering rejection.
///
/// Self-contained diagnostic: `message` is the human text, `issue` the
/// machine-readable identity (tests assert on it, not on the prose), and
/// `span` the source range of the rejected form. The driver joins all errors
/// of a failed lowering into one spanned codegen error, keeping every error's
/// issue id as a diagnostic argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirLowerError {
    /// Human-readable rejection text, prefixed by the rejection family
    /// ("unsupported AIR lowering: ...", "invalid gather contract: ...").
    pub message: String,
    /// Machine-readable rejection identity: a family prefix plus slugified detail text.
    /// Changing only the human message prefix leaves it unchanged; rewording the detail can
    /// change it. Scalar-first broadcast rejections use explicit issue strings instead.
    pub issue: String,
    /// Source byte range of the rejected form. Synthesized expressions reuse their enclosing
    /// expression's span; pattern rejections without a HIR span use `Span::default()` instead.
    pub span: Span,
}

impl AirLowerError {
    /// Build a diagnostic whose human message and machine issue share a pair
    /// of prefixes; the detail is slugified into the issue id.
    fn new(span: Span, message_prefix: &str, issue_prefix: &str, what: impl Into<String>) -> Self {
        let what = what.into();
        Self { message: format!("{message_prefix}: {what}"), issue: air_lower_issue(issue_prefix, &what), span }
    }

    fn unsupported(span: Span, what: impl Into<String>) -> Self {
        Self::new(span, "unsupported AIR lowering", "unsupported_air_lowering", what)
    }

    /// A valid form this lowering has not implemented yet.
    ///
    /// The formatted issue keeps its unsupported stem and slugged detail, then
    /// carries the shared `_not_yet` suffix so the refusal reads as a gap.
    fn not_yet(span: Span, what: impl Into<String>) -> Self {
        let mut error = Self::unsupported(span, what);
        error.issue = radix_codegen_shared::not_yet_issue(error.issue);
        error
    }

    fn missing_type(span: Span, what: impl Into<String>) -> Self {
        Self::new(
            span,
            "missing type information for AIR lowering",
            "missing_type_information_for_air_lowering",
            what,
        )
    }

    fn layernorm_contract(span: Span, what: impl Into<String>) -> Self {
        Self::new(span, "invalid laminatio contract", "invalid_laminatio_contract", what)
    }

    fn addita_bias_contract(span: Span, what: impl Into<String>) -> Self {
        Self::new(span, "invalid addita_bias contract", "invalid_addita_bias_contract", what)
    }

    fn addita_same_shape(span: Span, what: impl Into<String>) -> Self {
        Self::new(span, "invalid addita contract", "invalid_addita_contract", what)
    }

    fn rms_norm_contract(span: Span, what: impl Into<String>) -> Self {
        Self::new(span, "invalid rms_norm contract", "invalid_rms_norm_contract", what)
    }

    fn rope_norm_contract(span: Span, what: impl Into<String>) -> Self {
        Self::new(span, "invalid rope_norm contract", "invalid_rope_norm_contract", what)
    }

    fn gather_contract(span: Span, what: impl Into<String>) -> Self {
        Self::new(span, "invalid gather contract", "invalid_gather_contract", what)
    }

    /// Scalar-first `-`/`/` over a tensor peer. The AIR tensor-op family
    /// carries the tensor operand first, and these operators do not commute,
    /// so there is no AIR node with the source value: the lowering refuses by
    /// name instead of emitting a swapped (wrong-valued) node.
    fn scalar_first_broadcast(span: Span, operator: &str, glyph: &str) -> Self {
        Self {
            message: format!("unsupported AIR lowering: `scalar {glyph} tensor` has no tensor-first AIR tensor op"),
            issue: format!("unsupported_air_lowering_scalar_first_{operator}"),
            span,
        }
    }
}

/// Form an issue suffix from ASCII alphanumerics, lowercased and separated by underscores.
///
/// Non-ASCII letters are separators too. Trailing underscores are trimmed; punctuation-only
/// details therefore add no suffix. Callers use fixed family prefixes without trailing separators.
///
/// Deterministic and independent of locale, so a test can pin the exact issue
/// string for a given detail text.
fn air_lower_issue(prefix: &str, detail: &str) -> String {
    let mut issue = prefix.to_owned();
    let mut separated = false;
    for ch in detail.chars() {
        if ch.is_ascii_alphanumeric() {
            if !separated {
                issue.push('_');
            }
            issue.push(ch.to_ascii_lowercase());
            separated = true;
        } else if !issue.ends_with('_') {
            issue.push('_');
            separated = true;
        }
    }
    issue.trim_end_matches('_').to_owned()
}

/// Lower every concrete `@ radix lane "air"` function in a checked HIR module.
///
/// Non-lane items, non-function items, and generic function declarations are
/// skipped: generic AIR declarations remain templates, and only their already-specialized
/// concrete instances are executable inputs. The module entry and functions nested in other
/// items are not visited. A missing lane entry is a skip, not an error; no selected functions
/// yields `Ok` with an empty function vector.
///
/// The caller must supply HIR after semantic AIR admission, specialization, and unrolling, with
/// type/index IDs, symbols, and definition-lane facts from the same analysis. The returned graph
/// retains those IDs and needs the corresponding arenas when bridged or inspected. Function IDs
/// are dense in item order and value IDs are fresh within each function. This is construction
/// only: `Ok` does not establish structural validation, differentiability, or target support.
/// No input is mutated and no diagnostics are emitted directly.
///
/// # Errors
///
/// Returns collected [`AirLowerError`]s for missing required types/bodies, out-of-scope values,
/// unsupported forms, or refused tensor contracts. It continues with later functions, but can
/// stop descending into a failed expression. No partial program is returned when any error is
/// recorded, even if other functions lowered successfully.
///
/// # Panics
///
/// Type/index and interner lookups can panic for out-of-bounds companion IDs. Referenced alias
/// chains must be acyclic. Value allocation assumes each function fits the `u32` value-ID space;
/// that allocator increments without a checked exhaustion diagnostic. Function count must also
/// fit `u32`, as IDs are currently assigned with a cast.
pub fn lower_program(
    hir: &crate::hir::HirModule,
    lanes: &RadixLaneMetadata,
    interner: &Interner,
    types: &TypeTable,
) -> Result<AirProgram, Vec<AirLowerError>> {
    lower_program_with_origins(hir, lanes, interner, types, &AirForwardOriginFacts::new())
}

/// [`lower_program`] with forward-origin facts from AIR HIR transforms.
///
/// # Errors
///
/// Returns every AIR lowering rejection collected across local functions.
pub fn lower_program_with_origins(
    hir: &crate::hir::HirModule,
    lanes: &RadixLaneMetadata,
    interner: &Interner,
    types: &TypeTable,
    origins: &AirForwardOriginFacts,
) -> Result<AirProgram, Vec<AirLowerError>> {
    lower_program_with_origins_and_imports(hir, lanes, interner, types, origins, &[])
}

/// [`lower_program`] plus concrete rehomed imported `RadixLane::Air` functions whose
/// bodies live in dependency units.
///
/// # Errors
///
/// Returns every AIR lowering rejection collected across local and imported functions.
pub fn lower_program_with_imports(
    hir: &crate::hir::HirModule,
    lanes: &RadixLaneMetadata,
    interner: &Interner,
    types: &TypeTable,
    imported: &[ImportedAirFunction],
) -> Result<AirProgram, Vec<AirLowerError>> {
    lower_program_with_origins_and_imports(hir, lanes, interner, types, &AirForwardOriginFacts::new(), imported)
}

/// [`lower_program_with_imports`] carrying forward-origin facts from AIR transforms.
///
/// # Errors
///
/// Returns every AIR lowering rejection collected across local and imported functions.
pub fn lower_program_with_origins_and_imports(
    hir: &crate::hir::HirModule,
    lanes: &RadixLaneMetadata,
    interner: &Interner,
    types: &TypeTable,
    origins: &AirForwardOriginFacts,
    imported: &[ImportedAirFunction],
) -> Result<AirProgram, Vec<AirLowerError>> {
    let imported_defs: FxHashSet<DefId> = imported.iter().map(|entry| entry.def_id).collect();
    let slots = AirStoreSlotTypes::collect(hir, imported);
    let tensor_namespaces: FxHashSet<DefId> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Import(import)
                if !import.selective
                    && import.target.is_none()
                    && matches!(interner.resolve(import.path), "norma:tensor" | "faber:tensor") =>
            {
                Some(import.items.iter().map(|item| item.def_id))
            }
            _ => None,
        })
        .flatten()
        .collect();
    let mut lowerer = AirProgramLowerer {
        lanes,
        imported_defs: &imported_defs,
        tensor_namespaces: &tensor_namespaces,
        interner,
        types,
        origins,
        slots: &slots,
        errors: Vec::new(),
        functions: Vec::new(),
    };
    lowerer.lower_items(hir);
    lowerer.lower_imported(imported);

    if lowerer.errors.is_empty() {
        Ok(AirProgram { functions: lowerer.functions })
    } else {
        Err(lowerer.errors)
    }
}

/// Slot types read from the whole module so per-function lowering can
/// materialize exact values at the remaining float stores of the numeric
/// contract (`docs/design/air-wire-v1-numeric-materialization.md` §4 lists
/// bindings, fields, elements, args and returns as host stores).
#[derive(Default)]
struct AirStoreSlotTypes {
    /// Parameter types of every concrete function by its definition id, so a
    /// call argument materializes into its parameter's storage width.
    callee_params: FxHashMap<DefId, Vec<TypeId>>,
    /// Declared field types of every genus by its definition id, so a
    /// construction field materializes into its declared storage width.
    struct_fields: FxHashMap<DefId, FxHashMap<Symbol, TypeId>>,
    struct_params: FxHashMap<DefId, Vec<Symbol>>,
}

impl AirStoreSlotTypes {
    fn collect(hir: &crate::hir::HirModule, imported: &[ImportedAirFunction]) -> Self {
        let mut slots = Self::default();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(function) => {
                    slots
                        .callee_params
                        .insert(item.def_id, function.params.iter().map(|param| param.ty).collect());
                }
                HirItemKind::Struct(decl) => {
                    let fields = decl
                        .fields
                        .iter()
                        .filter(|field| !field.is_static())
                        .map(|field| (field.name, field.ty))
                        .collect();
                    slots.struct_fields.insert(item.def_id, fields);
                    slots
                        .struct_params
                        .insert(item.def_id, decl.type_params.iter().map(|param| param.name).collect());
                }
                _ => {}
            }
        }
        for entry in imported {
            slots
                .callee_params
                .insert(entry.def_id, entry.function.params.iter().map(|param| param.ty).collect());
        }
        slots
    }
}

/// Extract a concrete natural generic argument from a specialized HIR call.
/// Magnitudo arguments use the ordinary `TypeId` carrier, with a marked
/// natural size (`size 4`) interned as `Type::Param`; symbolic parameters and
/// shapes return `None`, as do other type forms and natural sizes above `i64::MAX`. Zero is a
/// concrete value here; the consuming operation must enforce its own positivity/parity bounds.
/// The `TypeId` and its parameter symbol must belong to the supplied table and interner; an
/// out-of-bounds lookup panics. No general constant evaluation or alias peeling is attempted.
pub(super) fn concrete_generic_integer(type_id: TypeId, types: &TypeTable, interner: &Interner) -> Option<i64> {
    let Type::Param(symbol) = types.get(type_id) else {
        return None;
    };
    let radix_types::ExplicitSize::Natural(value) = radix_types::parse_explicit_size(interner.resolve(*symbol))? else {
        return None;
    };
    i64::try_from(value).ok()
}

/// Program-level walk: selects the AIR-lane functions of one module and
/// accumulates their lowered bodies or their errors.
struct AirProgramLowerer<'a> {
    lanes: &'a RadixLaneMetadata,
    imported_defs: &'a FxHashSet<DefId>,
    tensor_namespaces: &'a FxHashSet<DefId>,
    interner: &'a Interner,
    types: &'a TypeTable,
    origins: &'a AirForwardOriginFacts,
    slots: &'a AirStoreSlotTypes,
    errors: Vec<AirLowerError>,
    functions: Vec<AirFunction>,
}

impl AirProgramLowerer<'_> {
    /// Lower each AIR-lane function item in turn; a failing function yields
    /// its errors and is otherwise dropped, so the remaining functions still
    /// get diagnosed in the same pass.
    fn lower_items(&mut self, hir: &crate::hir::HirModule) {
        for item in &hir.items {
            if self.lanes.lane_for(item.def_id) != Some(RadixLane::Air) {
                continue;
            }
            let HirItemKind::Function(function) = &item.kind else {
                continue;
            };
            // Generic AIR declarations are retained as templates for FHIR and
            // later package demand. Only the pre-AIR concrete instances are
            // executable lowering inputs.
            if !function.type_params.is_empty() {
                continue;
            }
            #[expect(clippy::cast_possible_truncation, reason = "air function count is u32 by design")]
            match AirFunctionLowerer::new(
                self.lanes,
                self.imported_defs,
                self.tensor_namespaces,
                self.interner,
                self.types,
                self.origins,
                self.slots,
            )
            .lower_function(AirFunctionId(self.functions.len() as u32), item.def_id, function, item.span)
            {
                Ok(function) => self.functions.push(function),
                Err(errors) => self.errors.extend(errors),
            }
        }
    }

    /// Lower concrete rehomed imported AIR-lane functions so cross-package callees enter the
    /// caller's AIR call graph.
    fn lower_imported(&mut self, imported: &[ImportedAirFunction]) {
        for entry in imported {
            if !entry.function.type_params.is_empty() {
                continue;
            }
            #[expect(clippy::cast_possible_truncation, reason = "air function count is u32 by design")]
            match AirFunctionLowerer::new(
                self.lanes,
                self.imported_defs,
                self.tensor_namespaces,
                self.interner,
                self.types,
                &entry.origins,
                self.slots,
            )
            .lower_function(
                AirFunctionId(self.functions.len() as u32),
                entry.def_id,
                &entry.function,
                entry.span,
            ) {
                Ok(function) => self.functions.push(function),
                Err(errors) => self.errors.extend(errors),
            }
        }
    }
}

/// Per-function lowering state.
///
/// `values` maps source `DefId`s (parameters, locals, catch bindings) to the
/// AIR values bound for them. It is the name environment: block lowering
/// saves and restores it so HIR scopes shadow correctly instead of leaking a
/// binding past its block. `names` never rewinds at a scope boundary, so sibling blocks cannot
/// reuse a value ID. Pattern declarations are retained as definition IDs, but this environment
/// is not extended with pattern-bound values. `errors` retains the rejections encountered before
/// short-circuiting child walks; it is not an exhaustive source-error inventory.
struct AirFunctionLowerer<'a> {
    lanes: &'a RadixLaneMetadata,
    imported_defs: &'a FxHashSet<DefId>,
    tensor_namespaces: &'a FxHashSet<DefId>,
    interner: &'a Interner,
    types: &'a TypeTable,
    origins: &'a AirForwardOriginFacts,
    slots: &'a AirStoreSlotTypes,
    names: AirNameAllocator,
    values: FxHashMap<DefId, AirValueId>,
    errors: Vec<AirLowerError>,
}

impl<'a> AirFunctionLowerer<'a> {
    /// Start a fresh function-local value namespace over borrowed, coherent analyzed state.
    fn new(
        lanes: &'a RadixLaneMetadata,
        imported_defs: &'a FxHashSet<DefId>,
        tensor_namespaces: &'a FxHashSet<DefId>,
        interner: &'a Interner,
        types: &'a TypeTable,
        origins: &'a AirForwardOriginFacts,
        slots: &'a AirStoreSlotTypes,
    ) -> Self {
        Self {
            lanes,
            imported_defs,
            tensor_namespaces,
            interner,
            types,
            origins,
            slots,
            names: AirNameAllocator::new(),
            values: FxHashMap::default(),
            errors: Vec::new(),
        }
    }

    fn is_air_callable(&self, def_id: DefId) -> bool {
        self.lanes.lane_for(def_id) == Some(RadixLane::Air) || self.imported_defs.contains(&def_id)
    }

    /// Lower one function: bind each parameter to a fresh value, require a
    /// known return type and a body, then lower the body block. Any collected
    /// error turns the whole function into `Err` — the partially built
    /// function is not kept.
    fn lower_function(
        mut self,
        id: AirFunctionId,
        source: DefId,
        function: &HirFunction,
        span: Span,
    ) -> Result<AirFunction, Vec<AirLowerError>> {
        let params = function
            .params
            .iter()
            .map(|param| {
                let value = self.names.value();
                self.values.insert(param.def_id, value);
                AirParam {
                    value,
                    source: param.def_id,
                    name: Some(param.name),
                    ty: param.ty,
                    mode: param.mode,
                    span: param.span,
                }
            })
            .collect::<Vec<_>>();
        let return_ty = if let Some(ty) = function.ret_ty {
            ty
        } else {
            self.errors
                .push(AirLowerError::missing_type(span, "function return type"));
            // This placeholder permits body diagnostics to accumulate. The error above prevents
            // it from escaping in a successful function; zero is not an inferred return type.
            TypeId(0)
        };
        let body = if let Some(body) = &function.body {
            self.lower_block(body)
        } else {
            self.errors
                .push(AirLowerError::unsupported(span, "bodyless AIR function"));
            AirBlock::new(Vec::new(), None, span)
        };

        if self.errors.is_empty() {
            Ok(AirFunction {
                id,
                source,
                name: function.name,
                params,
                body,
                return_ty,
                span,
                role: function_forward_role(source, span),
                device: function.is_kernel,
            })
        } else {
            Err(self.errors)
        }
    }

    /// Lower a block with a saved definition environment and a fresh binding list.
    ///
    /// Its optional result is the tail expression, otherwise the last result-setting statement;
    /// `None` denotes no value. A normal `redde` sets that tentative result rather than ending
    /// this walk, so upstream AIR control-flow admission is essential. Restoring names prevents
    /// local definitions from escaping, without rewinding the per-function value allocator.
    fn lower_block(&mut self, block: &HirBlock) -> AirBlock {
        let saved_values = self.values.clone();
        let mut bindings = Vec::new();
        let mut result = None;

        for stmt in &block.statements {
            self.lower_stmt(stmt, &mut bindings, &mut result);
        }
        if let Some(expr) = &block.expr {
            result = self
                .lower_expr(expr, &mut bindings)
                .and_then(|value| self.maybe_materialize(value, expr.ty, expr.span, &mut bindings));
        }

        self.values = saved_values;
        AirBlock::new(bindings, result, block.span)
    }

    /// Lower one statement. `redde` and bare expression statements set the
    /// block's tentative result (a later statement or the tail expression
    /// overwrites it); locals bind into the current scope. Control and
    /// mutation statement variants listed below fail closed. This is not a general early-return
    /// implementation: the loop over statements continues after a normal `redde`.
    fn lower_stmt(&mut self, stmt: &HirStatement, bindings: &mut Vec<AirBinding>, result: &mut Option<AirValueId>) {
        match &stmt.kind {
            HirStatementKind::Local(local) => self.lower_local(local, stmt.span, bindings),
            HirStatementKind::Return(Some(expr)) | HirStatementKind::Expr(expr) => {
                *result = self
                    .lower_expr(expr, bindings)
                    .and_then(|value| self.maybe_materialize(value, expr.ty, expr.span, bindings));
            }
            HirStatementKind::Return(None) => *result = None,
            HirStatementKind::UnsupportedReduceStop => self
                .errors
                .push(AirLowerError::not_yet(stmt.span, "carried_stop_source_shape_not_lowered")),
            HirStatementKind::ReturnThread(_)
            | HirStatementKind::ReduceNext(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::Pass
            | HirStatementKind::IncDec(_)
            | HirStatementKind::Guard(_) => self
                .errors
                .push(AirLowerError::not_yet(stmt.span, "statement outside the accepted AIR subset")),
        }
    }

    /// Bind a local: only an initialized local has an AIR value. The binding
    /// stays in the enclosing block's scope. Mutability, runtime-provision, and await posture
    /// are upstream admission facts, not rechecked here; an initializer does not alone prove
    /// that an arbitrary HIR local is valid AIR input.
    fn lower_local(&mut self, local: &HirLocal, span: Span, bindings: &mut Vec<AirBinding>) {
        let Some(init) = &local.init else {
            self.errors
                .push(AirLowerError::unsupported(span, "local without initializer"));
            return;
        };
        let before = bindings.len();
        if let Some(value) = self.lower_expr(init, bindings) {
            let store_ty = local.ty.or(init.ty);
            let Some(value) = self.maybe_materialize(value, store_ty, span, bindings) else {
                return;
            };
            self.values.insert(local.def_id, value);
            // Only re-role bindings minted by this initializer. A Path init
            // adds no binding; searching the whole vector would flip an
            // earlier alias target to this local's Unroll role.
            if let Some(role) = binding_forward_role(self.origins, local.def_id)
                && let Some(binding) = bindings[before..]
                    .iter_mut()
                    .rev()
                    .find(|binding| binding.value == value)
            {
                // Overlapping candidates resolve through AirOriginRole::resolve when
                // a later slice adds more role sources; unroll facts win over primal.
                binding.role = AirOriginRole::resolve([binding.role, role]);
            }
        }
    }

    /// Resolve a local path or append typed bindings for an expression, preserving child order.
    ///
    /// Paths reuse the existing value without adding a binding; other successful forms return
    /// their new value. A failed child returns `None` and leaves prior tentative bindings in
    /// the scratch vector, but a recorded error prevents the function from escaping as output.
    /// Branch bodies keep separate binding lists so they are not flattened into unconditional
    /// work. This walk relies on prior admission rather than defining general HIR evaluation.
    fn lower_expr(&mut self, expr: &HirExpression, bindings: &mut Vec<AirBinding>) -> Option<AirValueId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                let Some(value) = self.values.get(def_id).copied() else {
                    self.errors
                        .push(AirLowerError::unsupported(expr.span, "path outside local AIR value scope"));
                    return None;
                };
                Some(value)
            }
            HirExpressionKind::Literal(literal) => {
                let literal = self.lower_literal(literal, expr.span)?;
                if literal.is_exact() {
                    // Widthless atoms bind under the bare float family; a
                    // concrete float store inserts Materialize at the local /
                    // return boundary (`maybe_materialize`).
                    let exact_ty = self.types.primitive(Primitive::Float);
                    self.bind_air(expr.span, Some(exact_ty), bindings, AirExpr::Literal(literal))
                } else {
                    self.bind(expr, bindings, AirExpr::Literal(literal))
                }
            }
            HirExpressionKind::Empty => self.bind(expr, bindings, AirExpr::Unit),
            HirExpressionKind::ShapedConversion(conversion) => {
                use radix_types::shaped_conversion::{ShapedFamily, lane_float, parts};
                if !conversion.params.is_empty()
                    || conversion.recovery.is_some()
                    || !conversion
                        .source
                        .ty
                        .and_then(|ty| parts(self.types, ty))
                        .is_some_and(|(family, from, _)| {
                            family == ShapedFamily::Tensor
                                && lane_float(self.types, from)
                                && lane_float(self.types, conversion.target_element)
                        })
                {
                    self.errors
                        .push(AirLowerError::unsupported(expr.span, "non-float or policy-bearing shaped cast"));
                    return None;
                }
                let source = self.lower_expr(&conversion.source, bindings)?;
                self.bind(expr, bindings, AirExpr::TensorOp { op: AirTensorOp::Cast, args: vec![source] })
            }
            HirExpressionKind::Unary(op, operand) => {
                // `non` over a `tensor<bivalens>` lowers to the elementwise
                // lifted negation, not the scalar `AirUnOp::Not`; unary `-`
                // over a typed tensor likewise lowers to `AirTensorOp::Neg`
                // (the operation the reverse-AD VJPs differentiate), not the
                // scalar `AirUnOp::Neg`. Both keep the scalar fallback below.
                let tensor_un_op = match op {
                    HirUnOp::Not if self.is_typed_tensor_receiver(operand) => Some(AirTensorOp::Not),
                    HirUnOp::Neg if self.is_typed_tensor_receiver(operand) => Some(AirTensorOp::Neg),
                    _ => None,
                };
                if let Some(tensor_op) = tensor_un_op {
                    let operand = self.lower_expr(operand, bindings)?;
                    return self.bind(expr, bindings, AirExpr::TensorOp { op: tensor_op, args: vec![operand] });
                }
                let operand = self.lower_expr(operand, bindings)?;
                // `-∞` is the closed `neg_inf` symbol, not Neg over `pos_inf`.
                if matches!(op, HirUnOp::Neg) && binding_is_sym_const(bindings, operand, AirSymConst::PosInf) {
                    let exact_ty = self.types.primitive(Primitive::Float);
                    return self.bind_air(
                        expr.span,
                        Some(exact_ty),
                        bindings,
                        AirExpr::Literal(AirLiteral::SymConst(AirSymConst::NegInf)),
                    );
                }
                let air = AirExpr::Unary { op: lower_un_op(*op), operand };
                if self.is_exact_value(operand, bindings) {
                    let exact_ty = self.types.primitive(Primitive::Float);
                    self.bind_air(expr.span, Some(exact_ty), bindings, air)
                } else {
                    self.bind(expr, bindings, air)
                }
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                // `⋅` over a lazy `scaled` view lowers to the fused scaled
                // contraction: peer, physical weights, scales, optional biases.
                if *op == HirBinOp::Dot {
                    if let Some(contract) = scaled_contraction_operands(lhs, rhs, self.types, self.interner) {
                        return self.lower_scaled_contraction(expr, lhs, rhs, contract, bindings);
                    }
                }
                // Tensor `+`/`-`/`⊙`/`⋅` are addita/subtrahe/multiplica/matmul
                // (`AirTensorOp::{Add,Sub,Mul,MatMul}`); scalar `+`/`-` stay
                // `AirBinOp::{Add,Sub}`. A tensor against a scalar peer — the
                // `+ - * /` spellings the typechecker sanctions for scalar
                // broadcast — lowers to the elementwise-or-scalar tensor op,
                // the same route the plain MIR lift takes, with the tensor
                // operand first (see `tensor_binop_for_operands`). Cross `×`
                // and Kronecker `⊗` stay fail-closed (no AIR node; same as
                // MIR for those shapes).
                if let Some((tensor_op, swap)) = self.tensor_binop_for_operands(*op, lhs, rhs, expr.span) {
                    let lhs = self.lower_expr(lhs, bindings)?;
                    let rhs = self.lower_expr(rhs, bindings)?;
                    // Swap references only after lowering children in source order: canonical
                    // tensor-first argument order must not reorder source computations.
                    let args = if swap { vec![rhs, lhs] } else { vec![lhs, rhs] };
                    return self.bind(expr, bindings, AirExpr::TensorOp { op: tensor_op, args });
                }
                // Lifted mask family: comparisons (`≺ ≻ ≼ ≽ ≅ ≇`) and the
                // logic words (`et`/`aut`) with at least one tensor operand
                // lower to elementwise AIR tensor ops, operands in source
                // order (a comparison distinguishes a scalar on the left
                // from one on the right, so nothing is swapped — the MIR
                // `TensorLift` route keeps the same order). A scalar peer is
                // broadcast by the intrinsic.
                if let Some(mask_op) = self.tensor_mask_op_for_operands(*op, lhs, rhs, expr.span) {
                    let lhs = self.lower_expr(lhs, bindings)?;
                    let rhs = self.lower_expr(rhs, bindings)?;
                    return self.bind(expr, bindings, AirExpr::TensorOp { op: mask_op, args: vec![lhs, rhs] });
                }
                let Some(op) = lower_bin_op(*op) else {
                    self.errors.push(AirLowerError::not_yet(
                        expr.span,
                        "glyph product binary operator is not supported on the AIR target (Phase 3 parity)",
                    ));
                    return None;
                };
                let lhs = self.lower_expr(lhs, bindings)?;
                let rhs = self.lower_expr(rhs, bindings)?;
                let air = AirExpr::Binary { op, lhs, rhs };
                // Exact arithmetic compounds stay widthless until a store inserts Materialize;
                // a comparison keeps its checked Boolean type.
                if exact_bin_op(op) && self.is_exact_value(lhs, bindings) && self.is_exact_value(rhs, bindings) {
                    let exact_ty = self.types.primitive(Primitive::Float);
                    self.bind_air(expr.span, Some(exact_ty), bindings, air)
                } else {
                    self.bind(expr, bindings, air)
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                let HirExpressionKind::Path(callee_def) = callee.kind else {
                    self.errors
                        .push(AirLowerError::not_yet(callee.span, "non-path AIR call callee"));
                    return None;
                };
                if !self.is_air_callable(callee_def) {
                    self.errors
                        .push(AirLowerError::not_yet(callee.span, "non-AIR-lane call callee"));
                    return None;
                }
                let args = self.lower_call_args(args, callee_def, bindings)?;
                self.bind(expr, bindings, AirExpr::Call { callee: callee_def, args })
            }
            HirExpressionKind::MethodCall(receiver, method, generic_args, args, _) => {
                self.lower_method_call(expr, receiver, *method, generic_args, args, bindings)
            }
            HirExpressionKind::Field(object, field) => {
                let object = self.lower_expr(object, bindings)?;
                self.bind(expr, bindings, AirExpr::Field { object, field: AirFieldKey::Name(*field) })
            }
            HirExpressionKind::Index(object, index) => {
                let object = self.lower_expr(object, bindings)?;
                let index = self.lower_expr(index, bindings)?;
                self.bind(expr, bindings, AirExpr::Index { object, index })
            }
            HirExpressionKind::Array(elements) => {
                // Each element is a store into the list's element width
                // (numeric contract §4); a non-list array lowers unchanged.
                let element_ty = expr.ty.and_then(|ty| array_element_type(self.types, ty));
                let mut values = Vec::new();
                for element in elements {
                    let value = match element {
                        crate::hir::HirArrayElement::Expr(expr) => {
                            let value = self.lower_expr(expr, bindings)?;
                            self.maybe_materialize(value, element_ty, expr.span, bindings)?
                        }
                        crate::hir::HirArrayElement::Spread(expr) => {
                            self.errors
                                .push(AirLowerError::not_yet(expr.span, "array spread"));
                            self.lower_expr(expr, bindings)?
                        }
                        crate::hir::HirArrayElement::Infer(span) => {
                            self.errors
                                .push(AirLowerError::unsupported(*span, "shape inference hole"));
                            return None;
                        }
                    };
                    values.push(value);
                }
                self.bind(expr, bindings, AirExpr::Array(values))
            }
            HirExpressionKind::Ascribe { target, entries: Some(fields), .. } => {
                let def_id = match self.types.get(*target) {
                    Type::Struct(def_id) => Some(*def_id),
                    Type::Applied(base, _) => match self.types.get(*base) {
                        Type::Struct(def_id) => Some(*def_id),
                        _ => None,
                    },
                    _ => None,
                };
                let Some(def_id) = def_id else {
                    self.errors
                        .push(AirLowerError::not_yet(expr.span, "non-struct verte construction"));
                    return None;
                };

                let field_tys = self.slots.struct_fields.get(&def_id).cloned();
                let mut lowered = Vec::with_capacity(fields.len());
                for field in fields {
                    let name = match &field.key {
                        HirObjectKey::Ident(name) | HirObjectKey::String(name) => *name,
                        HirObjectKey::Computed(key) | HirObjectKey::Spread(key) => {
                            self.errors
                                .push(AirLowerError::not_yet(key.span, "computed or spread struct construction field"));
                            return None;
                        }
                    };
                    let Some(value) = &field.value else {
                        self.errors
                            .push(AirLowerError::not_yet(expr.span, "struct construction field without a value"));
                        return None;
                    };
                    let checked_ty = value.ty;
                    let value_span = value.span;
                    let value = self.lower_expr(value, bindings)?;
                    // Resolve direct generic field parameters from the applied
                    // target; ordinary declarations remain authoritative. A
                    // missing imported declaration uses the checked initializer.
                    let declared = field_tys
                        .as_ref()
                        .and_then(|fields| fields.get(&name))
                        .copied();
                    let applied_target = expr.ty.unwrap_or(*target);
                    let applied_slot = declared.and_then(|ty| {
                        let Type::Param(param) = self.types.get(ty) else {
                            return None;
                        };
                        let Type::Applied(_, args) = self.types.get(applied_target) else {
                            return None;
                        };
                        let index = self
                            .slots
                            .struct_params
                            .get(&def_id)?
                            .iter()
                            .position(|name| name == param)?;
                        match args.get(index)? {
                            radix_types::AppliedArg::Type(ty) => Some(*ty),
                            _ => None,
                        }
                    });
                    let store_ty = applied_slot.or_else(|| match declared {
                        Some(ty) if matches!(self.types.get(ty), Type::Param(_)) => checked_ty,
                        Some(ty) => Some(ty),
                        // Only direct checked leaves are known to receive the
                        // field's float expectation; compounds can synthesize
                        // their own carrier instead of the destination.
                        None if matches!(
                            field.value.as_ref().map(|v| &v.kind),
                            Some(HirExpressionKind::Literal(_))
                        ) =>
                        {
                            checked_ty
                        }
                        None => None,
                    });
                    let value = self.maybe_materialize(value, store_ty, value_span, bindings)?;
                    lowered.push(crate::air::AirStructField { name, value });
                }
                self.bind(expr, bindings, AirExpr::Struct { def_id, fields: lowered })
            }
            HirExpressionKind::Tuple(elements, _) => {
                // Tuple members are stores into their declared widths (numeric
                // contract §4); a non-tuple construction lowers unchanged.
                let member_tys = expr
                    .ty
                    .and_then(|ty| tuple_member_types(self.types, ty))
                    .unwrap_or_default();
                let mut values = Vec::with_capacity(elements.len());
                for (index, element) in elements.iter().enumerate() {
                    let value = self.lower_expr(element, bindings)?;
                    let value =
                        self.maybe_materialize(value, member_tys.get(index).copied(), element.span, bindings)?;
                    values.push(value);
                }
                self.bind(expr, bindings, AirExpr::Tuple(values))
            }
            HirExpressionKind::If { cond, then_block, then_catch, else_block } => {
                // A tensor-conditioned `✓ ✗` is an elementwise select, not a
                // control-flow fork: every operand is evaluated, so it lowers
                // to the `Select` tensor op rather than `AirExpr::If`.
                if self.is_typed_tensor_receiver(cond) {
                    return self.lower_tensor_select(
                        expr,
                        cond,
                        then_block,
                        then_catch.as_deref(),
                        else_block.as_ref(),
                        bindings,
                    );
                }
                // A per-arm `cape` on the then arm lowers through the same
                // recovery machinery as `Handled`: a throwing arm becomes the
                // recovery arm, a throw-free arm lowers unchanged.
                let cond = self.lower_expr(cond, bindings)?;
                let then_block = match then_catch {
                    Some(catch) => Box::new(self.recover_block(then_block, catch, expr.ty)),
                    None => Box::new(self.lower_block(then_block)),
                };
                let else_block = else_block
                    .as_ref()
                    .map(|block| Box::new(self.lower_block(block)));
                self.bind(expr, bindings, AirExpr::If { cond, then_block, else_block })
            }
            HirExpressionKind::Handled { body, catch } => {
                // A locally-resolved handler lowers to ordinary union/If/Match
                // dataflow using existing node kinds only: a throw-terminal
                // branch arm is replaced by the recovery arm; a guarded throw
                // statement floats into an `If` whose taken side selects the
                // recovery; anything else fails closed.
                let block = self.recover_block(body, catch, expr.ty);
                if block.result.is_some() {
                    self.bind(expr, bindings, AirExpr::Block(Box::new(block)))
                } else {
                    self.errors
                        .push(AirLowerError::not_yet(expr.span, "handled block without a recoverable value"));
                    None
                }
            }
            HirExpressionKind::Match { scrutinees, arms, .. } => {
                let scrutinees = self.lower_exprs(scrutinees, bindings)?;
                let mut lowered_arms = Vec::new();
                for arm in arms {
                    lowered_arms.push(self.lower_arm(arm, expr.ty)?);
                }
                self.bind(expr, bindings, AirExpr::Match { scrutinees, arms: lowered_arms })
            }
            HirExpressionKind::Block(block) => {
                let block = self.lower_block(block);
                if block.result.is_some() {
                    self.bind(expr, bindings, AirExpr::Block(Box::new(block)))
                } else {
                    self.errors
                        .push(AirLowerError::unsupported(expr.span, "value block without result"));
                    None
                }
            }
            HirExpressionKind::Gradient { .. } => {
                // `∇` is not lowered on the AIR lane yet: the generated-
                // gradient pipeline routes it through the backward-companion
                // seam before any HIR→AIR translation, so an expression-form
                // gradient reaching this point is unsupported.
                self.errors.push(AirLowerError::not_yet(
                    expr.span,
                    "gradient expressions are not lowered on the AIR target in Phase 2A",
                ));
                None
            }
            HirExpressionKind::Conversion { source, recovery, .. } => {
                // A compile-time integer into a sized numeric cell folds to a
                // literal (`N ↦ f32` arrives here as `4 ↦ f32` after instance
                // specialization): the value is known, so no runtime fork
                // exists. The fold mirrors the air-purity admission exactly
                // (`const_numeric_conversio` there); every other conversion
                // keeps the inline-recovery requirement below.
                if let Some(literal) = const_numeric_conversio_literal(source, expr.ty, self.types) {
                    return self.bind(expr, bindings, AirExpr::Literal(literal));
                }
                // An inline `⊥` default resolves the conversion failure inside
                // its own expression, so the conversion lowers through the same
                // recovery fork as an admitted handler: the success branch
                // carries the conversion's value and the inline recovery arm is
                // the not-taken throw branch. AIR has no runtime-conversion
                // evaluation, so the fork's condition is unresolvable by
                // construction — reverse AD and the MIR bridge fail closed on
                // it instead of silently selecting an arm.
                let Some(recovery) = recovery else {
                    // A conversion without an inline default cannot be
                    // resolved locally: the semantic purity gate has already
                    // declined it inside and outside handler regions, so this
                    // is a fail-closed rejection, not a deferred decision.
                    self.errors
                        .push(AirLowerError::not_yet(expr.span, "conversio without inline recovery"));
                    return None;
                };
                let source_value = self.lower_expr(source, bindings)?;
                let mut success_bindings = Vec::new();
                let success = self.bind_air(expr.span, expr.ty, &mut success_bindings, AirExpr::Copy(source_value))?;
                let then_block = AirBlock::new(success_bindings, Some(success), expr.span);
                let mut recovery_bindings = Vec::new();
                let fallback = self.lower_expr(recovery, &mut recovery_bindings)?;
                let else_block = AirBlock::new(recovery_bindings, Some(fallback), expr.span);
                self.bind(
                    expr,
                    bindings,
                    AirExpr::If {
                        cond: source_value,
                        then_block: Box::new(then_block),
                        else_block: Some(Box::new(else_block)),
                    },
                )
            }
            HirExpressionKind::Reduction { .. } => {
                let Some((source, axis)) = crate::semantic::passes::air_purity::tensor_axis_sum(expr, self.types)
                else {
                    self.errors
                        .push(AirLowerError::unsupported(expr.span, "grouped reduction"));
                    return None;
                };
                let input = self.lower_expr(source, bindings)?;
                self.bind(
                    expr,
                    bindings,
                    AirExpr::TensorOp { op: AirTensorOp::SumAxis { axis }, args: vec![input] },
                )
            }
            HirExpressionKind::CarriedReduce { .. } => {
                // Carried-state reductions have no AIR node: the device fold needs the
                // run-time carried route MIR owns. Refuse by the same name the statement
                // forms use instead of the generic subset message. This refusal is reached
                // only for an `@ radix { lane = "air" }` body in a unit that also has a
                // backward lane; ordinary kernels execute the MIR-to-KIR route.
                self.errors
                    .push(AirLowerError::not_yet(expr.span, "carried_reduce_device_not_lowered"));
                None
            }
            _ => {
                self.errors
                    .push(AirLowerError::not_yet(expr.span, "expression outside the accepted AIR subset"));
                None
            }
        }
    }

    /// Dispatch tensor methods and finalize contracts while source types and literal bindings
    /// are still available together.
    ///
    /// Specialized `silu` and scan/reduction paths precede ordinary tensor dispatch. Other
    /// methods require a typed tensor receiver. Normalization removes axis/epsilon placeholders
    /// from runtime arguments after embedding their resolved values in the operation; gather
    /// requires statically resolvable IDs. Ordinary method arity/type legality remains partly
    /// an upstream semantic obligation, not a universal check implemented by this dispatcher.
    fn lower_method_call(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: crate::lexer::Symbol,
        generic_args: &[TypeId],
        args: &[crate::hir::HirCallArg],
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        let method_name = self.interner.resolve(method);
        if method_name == radix_intrinsics::IntrinsicId::Concat.canonical_key()
            && matches!(receiver.kind, HirExpressionKind::Path(id) if self.tensor_namespaces.contains(&id))
        {
            let [axis_arg, peers_arg] = args else {
                self.errors.push(AirLowerError::unsupported(
                    expr.span,
                    "concat requires a checked axis and peers",
                ));
                return None;
            };
            let axis = match axis_arg.expr.kind {
                HirExpressionKind::Literal(HirLiteral::Int(axis))
                    if axis_arg.marker == Some(radix_hir::HirArgMarker::Axis) =>
                {
                    usize::try_from(axis).ok()
                }
                _ => None,
            };
            let (Some(axis), HirExpressionKind::Array(peers)) = (axis, &peers_arg.expr.kind) else {
                self.errors.push(AirLowerError::unsupported(
                    expr.span,
                    "concat requires a checked axis and peers",
                ));
                return None;
            };
            let mut inputs = Vec::with_capacity(peers.len());
            for peer in peers {
                let radix_hir::HirArrayElement::Expr(peer) = peer else {
                    self.errors
                        .push(AirLowerError::unsupported(expr.span, "concat requires explicit peers"));
                    return None;
                };
                inputs.push(self.lower_expr(peer, bindings)?);
            }
            return self.bind(
                expr,
                bindings,
                AirExpr::TensorOp { op: AirTensorOp::Concat { axis }, args: inputs },
            );
        }
        if method_name == radix_intrinsics::IntrinsicId::Routed.canonical_key() {
            let [ids, gates, x] = args else {
                self.errors
                    .push(AirLowerError::unsupported(expr.span, "routed arity"));
                return None;
            };
            let (Some(bank_ty), Some(ids_ty), Some(gates_ty), Some(x_ty), Some(result_ty)) =
                (receiver.ty, ids.expr.ty, gates.expr.ty, x.expr.ty, expr.ty)
            else {
                self.errors
                    .push(AirLowerError::unsupported(expr.span, "routed operand types"));
                return None;
            };
            let peel = |ty| self.types.peel_access_marker(ty).1;
            let contract = match crate::semantic::routed_contraction::validate_routed_contraction(
                self.types,
                peel(bank_ty),
                peel(ids_ty),
                peel(gates_ty),
                peel(x_ty),
                peel(result_ty),
            ) {
                Ok(contract) => contract,
                Err(_) => {
                    self.errors
                        .push(AirLowerError::unsupported(expr.span, "routed operand contract"));
                    return None;
                }
            };
            let mut values = vec![self.lower_expr(receiver, bindings)?];
            values.extend(self.lower_raw_args(args, bindings)?);
            return self.bind(
                expr,
                bindings,
                AirExpr::RoutedContraction { contract: Box::new(contract), args: values },
            );
        }
        // Rounding carries the glyph marker for both spellings; AIR lowers the canonical twin.
        let stripped_round = method_name
            .strip_prefix("__faber_glyph_round:")
            .filter(|canonical| *canonical == AirTensorOp::Round.method_name());
        let method_name = stripped_round.unwrap_or(method_name);
        if method_name == "silu" {
            return self.lower_silu(expr, receiver, bindings);
        }
        if method_name == radix_intrinsics::IntrinsicId::Sigmoid.canonical_key() {
            return self.lower_sigmoid(expr, receiver, bindings);
        }
        if matches!(method_name, "reducta" | crate::air::TENSOR_CUMULATA) {
            return self.lower_reducta_or_cumulata(expr, receiver, method_name, args, bindings);
        }
        if (method_name == TENSOR_GATHER && args.len() == 2) || (method_name == "scatter" && args.len() == 3) {
            return self.lower_indexed_method(expr, receiver, method_name, generic_args, args, bindings);
        }
        if method_name == radix_intrinsics::IntrinsicId::LogSumExp.canonical_key() {
            let axis = match args {
                [arg] if arg.marker == Some(radix_hir::HirArgMarker::Axis) => match arg.expr.kind {
                    HirExpressionKind::Literal(HirLiteral::Int(axis)) => i64::try_from(axis).ok(),
                    _ => None,
                },
                _ => None,
            };
            let Some(axis) = axis else {
                self.errors
                    .push(AirLowerError::unsupported(expr.span, "logsumexp requires a checked axis"));
                return None;
            };
            let input = self.lower_expr(receiver, bindings)?;
            return self.bind(
                expr,
                bindings,
                AirExpr::TensorOp { op: AirTensorOp::LogSumExp { axis }, args: vec![input] },
            );
        }
        // Resolved permutation views precede name-based dispatch: the checked
        // target-to-source map comes from the receiver's semantic fact, and an
        // explicit two-axis swap builds its map from the checked literal axes.
        // Neither falls back to identity or to the trailing-pair transpose.
        if method_name == radix_intrinsics::IntrinsicId::Permute.canonical_key()
            || (method_name == AirTensorOp::Transpose.method_name() && args.len() == 2)
        {
            let op = match self.permute_tensor_op(expr, receiver, method_name, args) {
                Ok(op) => op,
                Err(error) => {
                    self.errors.push(error);
                    return None;
                }
            };
            let input = self.lower_expr(receiver, bindings)?;
            return self.bind(expr, bindings, AirExpr::TensorOp { op, args: vec![input] });
        }
        let Some(mut op) = AirTensorOp::from_method_name(method_name) else {
            self.errors
                .push(AirLowerError::not_yet(expr.span, "non-tensor AIR method call"));
            return None;
        };
        // Stop-gradient is the one shared name that also takes a float scalar receiver.
        if !self.is_typed_tensor_receiver(receiver)
            && !(op == AirTensorOp::Detach && self.is_float_scalar_receiver(receiver))
        {
            self.errors.push(AirLowerError::unsupported(
                expr.span,
                "tensor AIR method receiver is not a tensor",
            ));
            return None;
        }
        if op == AirTensorOp::CrossEntropy {
            let target = args.first().and_then(|arg| arg.expr.ty);
            match target.and_then(|target| radix_intrinsics::cross_entropy_mir_op(self.types, target, args.len())) {
                Some(radix_types::MirCollectionOp::TensorCruxEntropiaInteger) => {
                    op = AirTensorOp::CrossEntropyInteger;
                }
                Some(radix_types::MirCollectionOp::TensorCruxEntropia) => {}
                _ => {
                    self.errors
                        .push(AirLowerError::not_yet(expr.span, "cross-entropy operand layout"));
                    return None;
                }
            }
        }
        // The bounded bias-broadcast contract is validated at the call site,
        // where the operand shapes are visible: the receiver is the
        // higher-rank `[B,D]` and the single bias operand is the lower-rank
        // `[D]` (trailing dims). Any other pair fails closed. The general
        // `addita` stays same-shape only — a statically-known differing pair
        // fails closed, and the rank-extension pair is exclusively the
        // `addita_bias` contract.
        if method_name == TENSOR_ADDITA_BIAS {
            if let (Some(receiver_ty), Some(bias_ty)) = (receiver.ty, args.first().and_then(|arg| arg.expr.ty)) {
                if let Err(what) = validate_addita_bias_contract(receiver_ty, bias_ty, self.types) {
                    self.errors
                        .push(AirLowerError::addita_bias_contract(expr.span, what));
                    return None;
                }
            } else {
                self.errors.push(AirLowerError::addita_bias_contract(
                    expr.span,
                    "addita_bias requires a tensor receiver and exactly one tensor bias operand",
                ));
                return None;
            }
        } else if method_name == TENSOR_ADDITA
            && let (Some(receiver_ty), Some(operand_ty)) = (receiver.ty, args.first().and_then(|arg| arg.expr.ty))
            && let Err(what) = validate_addita_same_shape(receiver_ty, operand_ty, self.types)
        {
            self.errors
                .push(AirLowerError::addita_same_shape(expr.span, what));
            return None;
        }
        let mut lowered_args = Vec::with_capacity(args.len() + 1);
        lowered_args.push(self.lower_expr(receiver, bindings)?);
        lowered_args.extend(self.lower_raw_args(args, bindings)?);
        if op == AirTensorOp::Expand {
            let valid = match (receiver.ty, expr.ty, lowered_args.as_slice()) {
                (Some(source), Some(target), [_, shape]) => crate::air::resolve_binding_int_list(bindings, *shape)
                    .is_some_and(|dims| crate::air::valid_expansion(source, target, &dims, self.types)),
                _ => false,
            };
            if !valid {
                self.errors.push(AirLowerError::unsupported(
                    expr.span,
                    "unresolved or incompatible expansion shape",
                ));
                return None;
            }
        }
        // LayerNorm: finalize the explicit contract (axis/epsilon resolved
        // to literals, value-based None-aware flags) at the call site where
        // the argument list is visible. Canonical AIR args are [x, gamma?, beta?];
        // axis/epsilon/None placeholders are not carried.
        let op = if matches!(op, AirTensorOp::LayerNorm { .. }) {
            let resolved_bindings =
                with_resolved_norm_epsilon(bindings, lowered_args.get(2), self.interner, self.types);
            match finalize_layernorm_contract(&resolved_bindings, op, &lowered_args[1..]) {
                Ok((finalized_op, affine_args)) => {
                    lowered_args.truncate(1);
                    lowered_args.extend(affine_args);
                    finalized_op
                }
                Err(what) => {
                    self.errors
                        .push(AirLowerError::layernorm_contract(expr.span, what));
                    return None;
                }
            }
        } else if method_name == TENSOR_RMS_NORM {
            // rms_norm(axis, epsilon, gamma): the axis/epsilon constants are
            // resolved at the call site, and the axis-validity plus
            // gamma-width contract is a static proof against the typed
            // receiver and gamma shapes. Any unresolvable or wrong pair
            // fails closed — there is no silent seed default.
            let resolved_bindings =
                with_resolved_norm_epsilon(bindings, lowered_args.get(2), self.interner, self.types);
            match finalize_rms_norm_contract(&resolved_bindings, op, &lowered_args[1..]) {
                Ok((finalized_op, affine_args)) => {
                    if let AirTensorOp::RmsNorm { axis, .. } = finalized_op {
                        if let (Some(receiver_ty), Some(gamma_ty)) =
                            (receiver.ty, args.get(2).and_then(|arg| arg.expr.ty))
                        {
                            if let Err(what) = validate_rms_norm_contract(receiver_ty, gamma_ty, axis, self.types) {
                                self.errors
                                    .push(AirLowerError::rms_norm_contract(expr.span, what));
                                return None;
                            }
                        } else {
                            self.errors.push(AirLowerError::rms_norm_contract(
                                expr.span,
                                "rms_norm requires a tensor receiver and exactly one gamma tensor operand",
                            ));
                            return None;
                        }
                    }
                    lowered_args.truncate(1);
                    lowered_args.extend(affine_args);
                    finalized_op
                }
                Err(what) => {
                    self.errors
                        .push(AirLowerError::rms_norm_contract(expr.span, what));
                    return None;
                }
            }
        } else if method_name == TENSOR_ATTENTION {
            let Some(policy) = concrete_attention_policy(generic_args, self.types, self.interner) else {
                self.errors
                    .push(AirLowerError::not_yet(expr.span, "attention_policy_unresolved"));
                return None;
            };
            let (Some(q), Some(k), Some(v), Ok(values)) = (
                receiver.ty,
                args.first().and_then(|a| a.expr.ty),
                args.get(1).and_then(|a| a.expr.ty),
                <[AirValueId; 4]>::try_from(lowered_args.as_slice()),
            ) else {
                self.errors.push(AirLowerError {
                    message: "attention_shape_unsupported".into(),
                    issue: "attention_shape_unsupported".into(),
                    span: expr.span,
                });
                return None;
            };
            match finalize_batched_attention_contract(self.types, [q, k, v], values, policy) {
                Ok((finalized, values)) => {
                    lowered_args = values;
                    finalized
                }
                Err(issue) => {
                    self.errors
                        .push(AirLowerError { message: issue.into(), issue: issue.into(), span: expr.span });
                    return None;
                }
            }
        } else if method_name == TENSOR_ROPE_NORM {
            // rope_norm<dim>(pos, rope_table): `pos` is the position fact and
            // the caller-owned table stays an explicit AIR operand. `dim` must
            // already be concrete in the specialized generic instance before
            // AIR construction — a symbolic dimension has no node to land in.
            let generic_dim = generic_args
                .first()
                .and_then(|id| concrete_generic_integer(*id, self.types, self.interner));
            match finalize_rope_norm_contract(bindings, op, &lowered_args[1..], generic_dim) {
                Ok((finalized_op, rest_args)) => {
                    if let (Some(receiver_ty), Some(table_ty), AirTensorOp::Rope { dim, .. }) =
                        (receiver.ty, args.get(1).and_then(|arg| arg.expr.ty), finalized_op)
                    {
                        if let Err(what) = validate_rope_norm_contract(receiver_ty, table_ty, dim, self.types) {
                            self.errors
                                .push(AirLowerError::rope_norm_contract(expr.span, what));
                            return None;
                        }
                    } else {
                        self.errors.push(AirLowerError::rope_norm_contract(
                            expr.span,
                            "rope_norm requires a tensor receiver",
                        ));
                        return None;
                    }
                    lowered_args.truncate(1);
                    lowered_args.extend(rest_args);
                    finalized_op
                }
                Err(what) => {
                    self.errors
                        .push(AirLowerError::rope_norm_contract(expr.span, what));
                    return None;
                }
            }
        } else if method_name == TENSOR_GATHER {
            // gather(ids): the AIR lane admits two id operands. Literal ids
            // keep the value-proven contract (every id non-negative and below
            // the receiver's first-axis extent). A `tensor<u32, [n]>` ids
            // operand is runtime data: it is proven by type and rank instead,
            // with `n` static and the range left to the runtime check.
            let Some(ids_id) = lowered_args.get(1).copied() else {
                self.errors.push(AirLowerError::gather_contract(
                    expr.span,
                    "gather requires a tensor receiver and one tensor<u32, [n]> id operand",
                ));
                return None;
            };
            let Some(receiver_ty) = receiver.ty else {
                self.errors.push(AirLowerError::gather_contract(
                    expr.span,
                    "gather requires a typed tensor receiver",
                ));
                return None;
            };
            match resolve_binding_int_list(bindings, ids_id) {
                Some(ids) => {
                    if let Err(what) = validate_gather_contract(receiver_ty, &ids, self.types) {
                        self.errors
                            .push(AirLowerError::gather_contract(expr.span, what));
                        return None;
                    }
                }
                None => {
                    let ids_ty = args.first().and_then(|arg| arg.expr.ty);
                    let contract = match (ids_ty, expr.ty) {
                        (Some(ids_ty), Some(result_ty)) => validate_gather_runtime_contract(
                            receiver_ty,
                            ids_ty,
                            result_ty,
                            self.types,
                        ),
                        _ => Err(
                            "gather ids must be a literal integer array or a tensor<u32, [n]> (untyped ids fail closed)"
                                .to_owned(),
                        ),
                    };
                    if let Err(what) = contract {
                        self.errors
                            .push(AirLowerError::gather_contract(expr.span, what));
                        return None;
                    }
                }
            }
            op
        } else {
            op
        };
        self.bind(expr, bindings, AirExpr::TensorOp { op, args: lowered_args })
    }

    fn lower_indexed_method(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: &str,
        generic_args: &[TypeId],
        args: &[crate::hir::HirCallArg],
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        if !self.is_typed_tensor_receiver(receiver) {
            self.errors.push(AirLowerError::unsupported(
                expr.span,
                "tensor AIR method receiver is not a tensor",
            ));
            return None;
        }
        let receiver_value = self.lower_expr(receiver, bindings)?;
        let values = self.lower_raw_args(args, bindings)?;
        let policy = match generic_args {
            [] => None,
            [ty] => match self.types.get(*ty) {
                Type::Param(symbol) => match radix_types::parse_explicit_policy(self.interner.resolve(*symbol)) {
                    Some(word) => Some(word),
                    None => {
                        self.errors
                            .push(AirLowerError::unsupported(expr.span, "invalid indexed scatter policy"));
                        return None;
                    }
                },
                _ => {
                    self.errors
                        .push(AirLowerError::unsupported(expr.span, "invalid indexed scatter policy"));
                    return None;
                }
            },
            _ => {
                self.errors
                    .push(AirLowerError::unsupported(expr.span, "invalid indexed scatter policy"));
                return None;
            }
        };
        let finalized = if method == TENSOR_GATHER {
            if policy.is_some() {
                Err("indexed gather does not accept a policy".to_owned())
            } else {
                finalize_indexed_gather_contract(bindings, &values)
            }
        } else {
            finalize_indexed_scatter_contract(bindings, &values, policy)
        };
        let (op, operands) = match finalized {
            Ok(result) => result,
            Err(what) => {
                self.errors.push(AirLowerError::new(
                    expr.span,
                    "invalid indexed contract",
                    "invalid_indexed_contract",
                    what,
                ));
                return None;
            }
        };
        let types = receiver
            .ty
            .zip(args.get(1).and_then(|arg| arg.expr.ty))
            .zip(expr.ty);
        let contract = match (op, types) {
            (AirTensorOp::IndexedGather { axis }, Some(((source, ids), result))) => {
                IndexedGatherContract { source, ids, result, axis: axis as usize }.validate(self.types)
            }
            (AirTensorOp::IndexedScatter { axis, policy }, Some(((destination, ids), result))) => {
                match args.get(2).and_then(|arg| arg.expr.ty) {
                    Some(updates) => {
                        IndexedScatterContract { destination, ids, updates, result, axis: axis as usize, policy }
                            .validate(self.types)
                    }
                    None => Err("indexed scatter requires typed updates".to_owned()),
                }
            }
            _ => Err("indexed operation requires typed operands and result".to_owned()),
        };
        if let Err(what) = contract {
            let family = if method == TENSOR_GATHER {
                "invalid_indexed_gather_contract"
            } else {
                "invalid_indexed_scatter_contract"
            };
            self.errors
                .push(AirLowerError::new(expr.span, "invalid indexed contract", family, what));
            return None;
        }
        let mut lowered = vec![receiver_value];
        lowered.extend(operands);
        self.bind(expr, bindings, AirExpr::TensorOp { op, args: lowered })
    }

    /// Lower an arm body into its own binding vector, then translate its patterns.
    ///
    /// The match result is a store (numeric contract §4), so an exact arm
    /// value materializes into the match's concrete float width here even when
    /// no inner statement already materialized it. Patterns preserve source
    /// definition IDs but do not create AIR values in `values`. Thus an arm
    /// body using a pattern-bound definition reaches the out-of-scope path
    /// rejection; this helper does not implement pattern destructuring into
    /// the value environment.
    fn lower_arm(&mut self, arm: &HirMatchArm, match_ty: Option<TypeId>) -> Option<AirMatchArm> {
        let mut bindings = Vec::new();
        let result = self.lower_expr(&arm.body, &mut bindings);
        let result = result.and_then(|value| self.maybe_materialize(value, match_ty, arm.span, &mut bindings));
        Some(AirMatchArm {
            patterns: self.lower_patterns(&arm.patterns)?,
            body: AirBlock::new(bindings, result, arm.span),
            span: arm.span,
        })
    }

    /// Lower each pattern of one arm; an error in any pattern rejects the arm.
    fn lower_patterns(&mut self, patterns: &[HirPattern]) -> Option<Vec<AirPattern>> {
        patterns
            .iter()
            .map(|pattern| self.lower_pattern(pattern))
            .collect()
    }

    /// Lower one pattern. Or-patterns and type-test patterns have no AIR
    /// representation and fail closed; pattern rejections carry a default span
    /// because HIR patterns do not hold one of their own.
    fn lower_pattern(&mut self, pattern: &HirPattern) -> Option<AirPattern> {
        Some(match pattern {
            HirPattern::Wildcard => AirPattern::Wildcard,
            HirPattern::Binding(def_id, name) => AirPattern::Binding(*def_id, *name),
            HirPattern::Alias(def_id, name, inner) => {
                AirPattern::Alias(*def_id, *name, Box::new(self.lower_pattern(inner)?))
            }
            HirPattern::Variant(def_id, fields) => AirPattern::Variant(*def_id, self.lower_patterns(fields)?),
            HirPattern::Or(_) => {
                self.errors
                    .push(AirLowerError::unsupported(Span::default(), "or-patterns before AIR lowering"));
                return None;
            }
            HirPattern::TypeTest { .. } => {
                self.errors.push(AirLowerError::not_yet(
                    Span::default(),
                    "type-test patterns before AIR lowering",
                ));
                return None;
            }
            HirPattern::Family { .. } => {
                self.errors
                    .push(AirLowerError::not_yet(Span::default(), "family patterns before AIR lowering"));
                return None;
            }
            HirPattern::Literal(literal) => AirPattern::Literal(self.lower_literal(literal, Span::default())?),
            HirPattern::NegatedLiteral(literal) => AirPattern::Literal(match literal {
                // Negate the unsigned magnitude directly: `-9223372036854775808`
                // is an i64 although its magnitude is not.
                HirLiteral::Int(magnitude) | HirLiteral::IntText { value: magnitude, .. } => {
                    let Some(value) = 0i64.checked_sub_unsigned(*magnitude) else {
                        self.errors.push(AirLowerError::not_yet(
                            Span::default(),
                            "negated integer pattern below i64::MIN",
                        ));
                        return None;
                    };
                    AirLiteral::Int(value)
                }
                HirLiteral::Infinity => AirLiteral::SymConst(AirSymConst::NegInf),
                HirLiteral::Float(value) => AirLiteral::Float(-value),
                HirLiteral::FloatText { value, .. } => {
                    // Negated exact decimals keep digit text under Unary Neg at
                    // expression sites; patterns collapse to a machine float.
                    AirLiteral::Float(-value)
                }
                _ => {
                    self.errors
                        .push(AirLowerError::not_yet(Span::default(), "negated non-number literal pattern"));
                    return None;
                }
            }),
        })
    }

    /// Finalize the higher-order tensor call sites that carry a callback as a
    /// `DefId` rather than as an AIR value. `cumulata` keeps the scan result;
    /// `reducta` is the same scan followed by its statically-known last
    /// element, which is the shape consumed by reverse AD.
    fn lower_reducta_or_cumulata(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method_name: &str,
        args: &[crate::hir::HirCallArg],
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        if args.len() != 2 {
            self.errors.push(AirLowerError::unsupported(
                expr.span,
                format!("{method_name} requires exactly two arguments: combine and init"),
            ));
            return None;
        }
        let Some(combine) = (match &args[0].expr.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            _ => None,
        }) else {
            self.errors.push(AirLowerError::not_yet(
                args[0].span,
                format!("{method_name} combine must be an AIR-lane function path"),
            ));
            return None;
        };
        if !self.is_air_callable(combine) {
            self.errors.push(AirLowerError::not_yet(
                args[0].span,
                format!("{method_name} combine is not an AIR-lane function"),
            ));
            return None;
        }
        if args[0].name.is_some() || args[0].spread || args[1].name.is_some() || args[1].spread {
            self.errors
                .push(AirLowerError::not_yet(expr.span, "named or spread AIR call argument"));
            return None;
        }
        let Some(receiver_ty) = receiver.ty else {
            self.errors
                .push(AirLowerError::missing_type(expr.span, "higher-order tensor receiver"));
            return None;
        };
        let receiver_value = self.lower_expr(receiver, bindings)?;
        let init_value = self.lower_expr(&args[1].expr, bindings)?;
        let scan_value = self.bind_air(
            expr.span,
            Some(receiver_ty),
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Scan { combine }, args: vec![receiver_value, init_value] },
        )?;
        if method_name == crate::air::TENSOR_CUMULATA {
            return Some(scan_value);
        }

        let Some(last_index) = self.static_rank_one_last_index(receiver_ty) else {
            self.errors.push(AirLowerError::not_yet(
                expr.span,
                "reducta requires a statically-known non-empty rank-1 tensor receiver",
            ));
            return None;
        };
        let index_value = self.bind_air(
            expr.span,
            Some(self.types.primitive(Primitive::Int)),
            bindings,
            AirExpr::Literal(AirLiteral::Int(last_index)),
        )?;
        self.bind(expr, bindings, AirExpr::Index { object: scan_value, index: index_value })
    }

    /// Resolve the last valid index of a statically-known, non-empty, rank-1
    /// tensor type, looking through type aliases.
    ///
    /// `reducta` needs this as a literal: its result is the final element of
    /// the scan, and only a statically-known extent can supply that index at
    /// lowering time. Symbolic shapes, higher ranks, and empty tensors return
    /// `None`, and the caller rejects the form.
    fn static_rank_one_last_index(&self, ty: TypeId) -> Option<i64> {
        match self.types.get(ty) {
            Type::Tensor(_, shape) => {
                let count = match self.types.get_index(*shape) {
                    IndexExpr::Literal(count) => *count,
                    IndexExpr::Tuple(dims) if dims.len() == 1 => {
                        let dim = dims.first()?;
                        match self.types.get_index(*dim) {
                            IndexExpr::Literal(count) => *count,
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                if count == 0 {
                    return None;
                }
                i64::try_from(count - 1).ok()
            }
            Type::Alias(_, target) => self.static_rank_one_last_index(*target),
            _ => None,
        }
    }

    /// Lower call arguments positionally. Named and spread arguments have no
    /// AIR representation — an AIR call argument's identity is its position —
    /// so they fail closed. Each argument is a store (numeric contract §4):
    /// an exact argument materializes into its parameter's float width, and a
    /// callee outside the module map lowers unchanged (the call was admitted
    /// by `is_air_callable`, so the miss only skips an unneeded materialize).
    fn lower_call_args(
        &mut self,
        args: &[crate::hir::HirCallArg],
        callee: DefId,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<Vec<AirValueId>> {
        let param_tys = self
            .slots
            .callee_params
            .get(&callee)
            .cloned()
            .unwrap_or_default();
        self.lower_positional_args(args, Some(&param_tys), bindings)
    }

    /// Positionally lower argument expressions with no store policy: the
    /// tensor-method routes feed operands that round at the op width on
    /// device, not at a float slot.
    fn lower_raw_args(
        &mut self,
        args: &[crate::hir::HirCallArg],
        bindings: &mut Vec<AirBinding>,
    ) -> Option<Vec<AirValueId>> {
        self.lower_positional_args(args, None, bindings)
    }

    /// Shared positional argument walk: named and spread arguments fail
    /// closed; with slot types, each exact argument materializes into its
    /// position's float width before the call consumes it.
    fn lower_positional_args(
        &mut self,
        args: &[crate::hir::HirCallArg],
        slot_tys: Option<&[TypeId]>,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<Vec<AirValueId>> {
        let mut lowered = Vec::new();
        for (index, arg) in args.iter().enumerate() {
            if arg.name.is_some() || arg.spread {
                self.errors
                    .push(AirLowerError::not_yet(arg.span, "named or spread AIR call argument"));
                return None;
            }
            let value = self.lower_expr(&arg.expr, bindings)?;
            let value = match slot_tys {
                Some(tys) => self.maybe_materialize(value, tys.get(index).copied(), arg.span, bindings)?,
                None => value,
            };
            lowered.push(value);
        }
        Some(lowered)
    }

    /// Lower a list of expressions in order; used for scrutinees, tuple/array
    /// elements, and argument lists that need no extra policy.
    fn lower_exprs(&mut self, exprs: &[HirExpression], bindings: &mut Vec<AirBinding>) -> Option<Vec<AirValueId>> {
        let mut lowered = Vec::new();
        for expr in exprs {
            lowered.push(self.lower_expr(expr, bindings)?);
        }
        Some(lowered)
    }

    // ── Locally-resolved handler recovery as If/Match dataflow ─────────

    /// Lower a handled (or `si` then-arm) block with its recovery: a
    /// throw-terminal branch arm is replaced by the catch arm, a guarded
    /// throw statement floats into an `If` selecting the recovery, and
    /// throw-free statements lower unchanged. Fails closed on any throw in a
    /// non-branch position.
    fn recover_block(&mut self, block: &HirBlock, catch: &HirCatch, outer_ty: Option<TypeId>) -> AirBlock {
        let saved_values = self.values.clone();
        let mut inner = Vec::new();
        let result = self.recover_stmts(&block.statements, block.expr.as_deref(), catch, outer_ty, &mut inner);
        self.values = saved_values;
        AirBlock::new(inner, result, block.span)
    }

    /// Walk a handled region until a return, throw, or floated conditional chooses its value.
    ///
    /// A throwing statement-level branch must own the remaining statements as its continuation;
    /// emitting them unconditionally after the branch would also execute the non-recovery path.
    /// Unlike ordinary block lowering, explicit returns end this recovery walk. No tail means
    /// no result, even when an earlier discarded expression produced a value.
    fn recover_stmts(
        &mut self,
        statements: &[HirStatement],
        tail: Option<&HirExpression>,
        catch: &HirCatch,
        outer_ty: Option<TypeId>,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        for (index, stmt) in statements.iter().enumerate() {
            match &stmt.kind {
                HirStatementKind::Local(local) => self.lower_local(local, stmt.span, bindings),
                HirStatementKind::Return(Some(value)) => {
                    // The recovered return is a store (numeric contract §4),
                    // so an exact value materializes into its authored width
                    // here, matching lower_stmt's ordinary return path.
                    let recovered = self.recover_expr(value, catch, outer_ty, bindings);
                    return recovered
                        .and_then(|recovered| self.maybe_materialize(recovered, value.ty, value.span, bindings));
                }
                HirStatementKind::Return(None) => return None,
                HirStatementKind::Expr(expr) => match &expr.kind {
                    HirExpressionKind::Throw(payload) => {
                        return self.recovery_arm(payload, catch, outer_ty, expr.span, bindings);
                    }
                    HirExpressionKind::If { cond, then_block, then_catch, else_block } if then_catch.is_none() => {
                        let then_throws = contains_uncaught_throw(then_block);
                        let else_throws = else_block.as_ref().is_some_and(contains_uncaught_throw);
                        if then_throws || else_throws {
                            return self.lower_floated_si(
                                cond,
                                then_block,
                                else_block.as_ref(),
                                then_throws,
                                else_throws,
                                &statements[index + 1..],
                                tail,
                                catch,
                                outer_ty,
                                expr,
                                bindings,
                            );
                        }
                        self.lower_expr(expr, bindings)?;
                    }
                    HirExpressionKind::Match { .. } | HirExpressionKind::Block(_) => {
                        if contains_uncaught_throw_expr(expr) {
                            self.recover_expr(expr, catch, outer_ty, bindings)?;
                        } else {
                            self.lower_expr(expr, bindings)?;
                        }
                    }
                    _ => {
                        if contains_uncaught_throw_expr(expr) {
                            self.errors.push(AirLowerError::not_yet(
                                expr.span,
                                "iace in a non-branch position of a handled region",
                            ));
                            return None;
                        }
                        self.lower_expr(expr, bindings)?;
                    }
                },
                HirStatementKind::UnsupportedReduceStop => self
                    .errors
                    .push(AirLowerError::not_yet(stmt.span, "carried_stop_source_shape_not_lowered")),
                HirStatementKind::ReturnThread(_)
                | HirStatementKind::ReduceNext(_)
                | HirStatementKind::ReduceStop
                | HirStatementKind::Break(_)
                | HirStatementKind::Continue(_)
                | HirStatementKind::Pass
                | HirStatementKind::IncDec(_)
                | HirStatementKind::Guard(_) => self
                    .errors
                    .push(AirLowerError::not_yet(stmt.span, "statement outside the accepted AIR subset")),
            }
        }
        match tail {
            // The tail store matches lower_block: an exact recovered tail
            // value materializes into its authored width (numeric contract §4).
            Some(expr) => {
                let recovered = self.recover_expr(expr, catch, outer_ty, bindings);
                recovered.and_then(|recovered| self.maybe_materialize(recovered, expr.ty, expr.span, bindings))
            }
            None => None,
        }
    }

    /// Float a statement-position `si` whose arm terminates in a throw into a
    /// value-position `If`: the throwing side becomes the recovery arm and the
    /// non-throwing side continues into the rest of the block. `then_throws` and
    /// `else_throws` carry the caller's arm-throw scan so the blocks are not
    /// walked twice.
    fn lower_floated_si(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        else_block: Option<&HirBlock>,
        then_throws: bool,
        else_throws: bool,
        rest: &[HirStatement],
        tail: Option<&HirExpression>,
        catch: &HirCatch,
        outer_ty: Option<TypeId>,
        si_expr: &HirExpression,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        let cond_value = self.lower_expr(cond, bindings)?;
        let then_air = if then_throws {
            Box::new(self.recover_block(then_block, catch, outer_ty))
        } else {
            Box::new(self.continuation_block(&then_block.statements, rest, tail, then_block.span))
        };
        let else_air = match else_block {
            Some(block) if else_throws => Some(Box::new(self.recover_block(block, catch, outer_ty))),
            Some(block) => Some(Box::new(self.continuation_block(&block.statements, rest, tail, block.span))),
            None => {
                let span = then_block.span;
                Some(Box::new(self.continuation_block(&[], rest, tail, span)))
            }
        };
        self.bind_air(
            si_expr.span,
            si_expr.ty,
            bindings,
            AirExpr::If { cond: cond_value, then_block: then_air, else_block: else_air },
        )
    }

    /// Lower a fall-through continuation (leading statements of the
    /// non-throwing side plus the rest of the handled block) into a scoped
    /// block.
    fn continuation_block(
        &mut self,
        head: &[HirStatement],
        rest: &[HirStatement],
        tail: Option<&HirExpression>,
        span: Span,
    ) -> AirBlock {
        let saved_values = self.values.clone();
        let mut inner = Vec::new();
        let mut result = None;
        for stmt in head.iter().chain(rest.iter()) {
            self.lower_stmt(stmt, &mut inner, &mut result);
        }
        if let Some(expr) = tail {
            result = self.lower_expr(expr, &mut inner);
        }
        self.values = saved_values;
        AirBlock::new(inner, result, span)
    }

    /// Lower an expression-position value inside a handled region, replacing
    /// throwing branch arms with the recovery arm.
    fn recover_expr(
        &mut self,
        expr: &HirExpression,
        catch: &HirCatch,
        outer_ty: Option<TypeId>,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        match &expr.kind {
            HirExpressionKind::Throw(payload) => self.recovery_arm(payload, catch, outer_ty, expr.span, bindings),
            HirExpressionKind::If { cond, then_block, then_catch, else_block } => {
                let cond_value = self.lower_expr(cond, bindings)?;
                let then_air = match then_catch {
                    Some(own_catch) => Box::new(self.recover_block(then_block, own_catch, expr.ty)),
                    None if contains_uncaught_throw(then_block) => {
                        Box::new(self.recover_block(then_block, catch, outer_ty))
                    }
                    None => Box::new(self.lower_block(then_block)),
                };
                let else_air = else_block.as_ref().map(|block| {
                    if contains_uncaught_throw(block) {
                        Box::new(self.recover_block(block, catch, outer_ty))
                    } else {
                        Box::new(self.lower_block(block))
                    }
                });
                self.bind_air(
                    expr.span,
                    expr.ty,
                    bindings,
                    AirExpr::If { cond: cond_value, then_block: then_air, else_block: else_air },
                )
            }
            HirExpressionKind::Match { scrutinees, arms, .. } => {
                if scrutinees.iter().any(contains_uncaught_throw_expr) {
                    self.errors.push(AirLowerError::not_yet(
                        expr.span,
                        "iace in a discerne scrutinee of a handled region",
                    ));
                    return None;
                }
                let scrutinee_values = self.lower_exprs(scrutinees, bindings)?;
                let mut lowered_arms = Vec::new();
                for arm in arms {
                    lowered_arms.push(self.recover_arm(arm, catch, outer_ty)?);
                }
                self.bind_air(
                    expr.span,
                    expr.ty,
                    bindings,
                    AirExpr::Match { scrutinees: scrutinee_values, arms: lowered_arms },
                )
            }
            HirExpressionKind::Block(block) => {
                let block_air = self.recover_block(block, catch, outer_ty);
                if block_air.result.is_some() {
                    self.bind_air(expr.span, expr.ty, bindings, AirExpr::Block(Box::new(block_air)))
                } else {
                    self.errors
                        .push(AirLowerError::unsupported(expr.span, "handled value block without result"));
                    None
                }
            }
            _ => {
                if contains_uncaught_throw_expr(expr) {
                    self.errors.push(AirLowerError::not_yet(
                        expr.span,
                        "iace in a non-branch position of a handled region",
                    ));
                    return None;
                }
                self.lower_expr(expr, bindings)
            }
        }
    }

    /// Recover an arm body before translating its patterns, using a separate binding vector.
    /// As in `lower_arm`, pattern declarations do not extend the AIR value environment.
    fn recover_arm(&mut self, arm: &HirMatchArm, catch: &HirCatch, outer_ty: Option<TypeId>) -> Option<AirMatchArm> {
        let mut bindings = Vec::new();
        let result = self.recover_expr(&arm.body, catch, outer_ty, &mut bindings);
        Some(AirMatchArm {
            patterns: self.lower_patterns(&arm.patterns)?,
            body: AirBlock::new(bindings, result, arm.span),
            span: arm.span,
        })
    }

    /// Lower the recovery arm for a terminal throw: the thrown payload binds
    /// the catch binding, and the catch body becomes the arm's value block.
    /// The catch definition must be fresh relative to the active environment: it is removed
    /// afterwards, not restored to a previous value. The catch must produce a value and the
    /// synthesized block binding needs the enclosing expression's type.
    fn recovery_arm(
        &mut self,
        payload: &HirExpression,
        catch: &HirCatch,
        outer_ty: Option<TypeId>,
        span: Span,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        let payload_value = self.lower_expr(payload, bindings)?;
        self.values.insert(catch.binding_def_id, payload_value);
        let catch_air = self.lower_block(&catch.body);
        self.values.remove(&catch.binding_def_id);
        if catch_air.result.is_none() {
            self.errors
                .push(AirLowerError::unsupported(catch.span, "handled recovery arm without a value"));
            return None;
        }
        self.bind_air(span, outer_ty, bindings, AirExpr::Block(Box::new(catch_air)))
    }

    /// Bind an authored expression's lowered form, carrying its span and
    /// checked type onto the binding.
    fn bind(&mut self, expr: &HirExpression, bindings: &mut Vec<AirBinding>, air_expr: AirExpr) -> Option<AirValueId> {
        self.bind_air(expr.span, expr.ty, bindings, air_expr)
    }

    /// Append one binding with a supplied type, or the primitive type of an untyped literal.
    ///
    /// The literal fallback supports indices synthesized by unrolling; it is not general type
    /// inference. Regex literals have no fallback. Any other absent type records a rejection
    /// and returns `None` before allocating an ID. `Some(ty)` is trusted, not validated against
    /// the AIR expression here; callers must carry coherent checked types.
    fn bind_air(
        &mut self,
        span: Span,
        ty: Option<TypeId>,
        bindings: &mut Vec<AirBinding>,
        air_expr: AirExpr,
    ) -> Option<AirValueId> {
        let ty = ty.or_else(|| match &air_expr {
            // `air_unroll` synthesizes literal index expressions while
            // expanding a generic tensor/list iteration. Their source HIR
            // has no authored type site, but the AIR literal itself carries
            // an unambiguous primitive type.
            AirExpr::Literal(literal) => Some(self.types.primitive(match literal {
                AirLiteral::Int(_) => Primitive::Int,
                AirLiteral::Float(_) | AirLiteral::ExactDec(_) | AirLiteral::SymConst(_) => Primitive::Float,
                AirLiteral::String(_) => Primitive::String,
                AirLiteral::Ascii(_) => Primitive::Ascii,
                AirLiteral::Bytes(_) => Primitive::Bytes,
                AirLiteral::Bool(_) => Primitive::Bool,
                AirLiteral::Nil => Primitive::None,
                AirLiteral::Regex { .. } => return None,
            })),
            _ => None,
        });
        let Some(ty) = ty else {
            self.errors
                .push(AirLowerError::missing_type(span, "expression"));
            return None;
        };
        let value = self.names.value();
        bindings.push(AirBinding { value, expr: air_expr, ty, span, role: AirOriginRole::Primal });
        Some(value)
    }

    /// Expand the `silu` method into the existing AIR tensor surface.
    ///
    /// The expansion is deliberately a value graph rather than a new
    /// `AirTensorOp`: `x / (1 + exp(-x))` lowers to Neg, Exp, Add, and Div,
    /// then the existing AIR→MIR bridge supplies the same four collection
    /// operations plus the admitted tensor Exp unary.
    fn lower_silu(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        if !self.is_typed_tensor_receiver(receiver) {
            self.errors.push(AirLowerError::unsupported(
                expr.span,
                "tensor AIR method receiver is not a tensor",
            ));
            return None;
        }
        let receiver_ty = receiver.ty?;
        let element_ty = if let Type::Tensor(element, _) = self.types.get(receiver_ty) {
            *element
        } else {
            self.errors.push(AirLowerError::unsupported(
                expr.span,
                "silu tensor receiver has no element type",
            ));
            return None;
        };
        let tensor_value = self.lower_expr(receiver, bindings)?;
        let negated = self.bind_air(
            expr.span,
            Some(receiver_ty),
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Neg, args: vec![tensor_value] },
        )?;
        let exponent = self.bind_air(
            expr.span,
            Some(receiver_ty),
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Exp, args: vec![negated] },
        )?;
        let one = self.bind_air(expr.span, Some(element_ty), bindings, AirExpr::Literal(AirLiteral::Float(1.0)))?;
        let denominator = self.bind_air(
            expr.span,
            Some(receiver_ty),
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Add, args: vec![exponent, one] },
        )?;
        self.bind(
            expr,
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Div, args: vec![tensor_value, denominator] },
        )
    }

    /// Expand the `sigmoid` method into the existing AIR tensor surface.
    ///
    /// Like `silu`, the expansion is a value graph rather than a new
    /// `AirTensorOp`: `0.5 * (1.0 + tanh(0.5 * x))` lowers to Mul, Tanh, Add
    /// and Mul. It is the numerically stable identity the MIR lane uses, so
    /// large negative logits never overflow an `exp(-x)`, and the existing
    /// Tanh VJP differentiates it without a new reverse rule.
    fn lower_sigmoid(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        if !self.is_typed_tensor_receiver(receiver) {
            self.errors.push(AirLowerError::unsupported(
                expr.span,
                "tensor AIR method receiver is not a tensor",
            ));
            return None;
        }
        let receiver_ty = receiver.ty?;
        let element_ty = if let Type::Tensor(element, _) = self.types.get(receiver_ty) {
            *element
        } else {
            self.errors.push(AirLowerError::unsupported(
                expr.span,
                "sigmoid tensor receiver has no element type",
            ));
            return None;
        };
        let tensor_value = self.lower_expr(receiver, bindings)?;
        let half = self.bind_air(expr.span, Some(element_ty), bindings, AirExpr::Literal(AirLiteral::Float(0.5)))?;
        let one = self.bind_air(expr.span, Some(element_ty), bindings, AirExpr::Literal(AirLiteral::Float(1.0)))?;
        let half_x = self.bind_air(
            expr.span,
            Some(receiver_ty),
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Mul, args: vec![tensor_value, half] },
        )?;
        let tanh = self.bind_air(
            expr.span,
            Some(receiver_ty),
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Tanh, args: vec![half_x] },
        )?;
        let one_plus = self.bind_air(
            expr.span,
            Some(receiver_ty),
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Add, args: vec![tanh, one] },
        )?;
        // WHY a fresh literal: the reverse walk accumulates one gradient per
        // operand occurrence, and a scalar literal shared by two `Mul` nodes
        // takes a second, non-tensor accumulation. Each scale is its own
        // binding, exactly as the spelled-out source `0.5 * (1.0 + (0.5 * x).tanh())` binds it.
        let outer_half =
            self.bind_air(expr.span, Some(element_ty), bindings, AirExpr::Literal(AirLiteral::Float(0.5)))?;
        self.bind(
            expr,
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Mul, args: vec![one_plus, outer_half] },
        )
    }

    /// Whether the receiver's checked type is a tensor type (directly or
    /// through the semantic tensor-type view).
    /// Lower `lhs ⋅ rhs` where one side is a lazy `scaled` view into the fused
    /// scaled contraction, lowering the operands in source order: the peer
    /// first in the argument list, then physical weights, scales and biases.
    fn lower_scaled_contraction(
        &mut self,
        expr: &HirExpression,
        lhs: &HirExpression,
        rhs: &HirExpression,
        contract: std::boxed::Box<radix_types::scaled_contraction::ScaledContraction>,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        let mut peer = None;
        let mut weights = None;
        let mut scales_and_biases = Vec::new();
        for operand in [lhs, rhs] {
            match scaled_view_call(operand, self.interner) {
                Some(call) => {
                    if let HirExpressionKind::MethodCall(receiver, _, _, args, _) = &call.kind {
                        weights = Some(self.lower_expr(receiver, bindings)?);
                        for arg in args {
                            scales_and_biases.push(self.lower_expr(&arg.expr, bindings)?);
                        }
                    }
                }
                None => peer = Some(self.lower_expr(operand, bindings)?),
            }
        }
        let (Some(peer), Some(weights)) = (peer, weights) else {
            self.errors.push(AirLowerError::unsupported(
                expr.span,
                "scaled contraction needs one scaled view and one peer",
            ));
            return None;
        };
        let mut args = vec![peer, weights];
        args.append(&mut scales_and_biases);
        self.bind(expr, bindings, AirExpr::ScaledContraction { contract, args })
    }

    fn is_typed_tensor_receiver(&self, receiver: &HirExpression) -> bool {
        receiver
            .ty
            .is_some_and(|ty| crate::semantic::tensor_type_directed::is_tensor_type(ty, self.types))
    }

    /// Whether the receiver's static type is a float scalar, the non-tensor receiver
    /// `Detach` admits. Mirrors the purity pass so both sides fail closed alone.
    fn is_float_scalar_receiver(&self, receiver: &HirExpression) -> bool {
        receiver.ty.is_some_and(|ty| match self.types.get(ty) {
            Type::Primitive(Primitive::Float) => true,
            Type::SizedNumeric(Primitive::Float, width) => !width.is_unbounded(),
            _ => false,
        })
    }

    /// Whether both operands are typed tensors (the glyph-family case of
    /// `tensor_binop_for_operands`).
    fn is_tensor_plus_operands(&self, lhs: &HirExpression, rhs: &HirExpression) -> bool {
        self.is_typed_tensor_receiver(lhs) && self.is_typed_tensor_receiver(rhs)
    }

    /// The tensor op a binary arithmetic lowers to, with a flag telling
    /// whether the operands must swap so the AIR node carries the tensor
    /// operand first (the order the AIR→MIR bridge forwards to the tensor
    /// collection ops and their device spellings).
    ///
    /// The glyph family over two tensors keeps source order. For exactly one
    /// tensor operand — the scalar-broadcast `+ - * /` spellings the
    /// typechecker sanctions — `+` and `*` commute, so a scalar-first
    /// spelling lowers as the swapped, value-identical tensor-first node;
    /// a scalar-first `-` or `/` has no tensor-first spelling (swapping
    /// changes the value) and refuses by name. Both operands scalar (or the
    /// operator out of either family) returns `None` and the scalar `AirBinOp` path takes over.
    /// `None` can also follow a recorded scalar-first rejection; it is not itself a clean
    /// fallback signal. In that case the caller may build tentative scalar bindings, but the
    /// retained error still rejects the function.
    fn tensor_binop_for_operands(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        span: Span,
    ) -> Option<(AirTensorOp, bool)> {
        if self.is_tensor_plus_operands(lhs, rhs) {
            return tensor_binop_air_op(op).map(|air_op| (air_op, false));
        }
        let (lhs_tensor, rhs_tensor) = (self.is_typed_tensor_receiver(lhs), self.is_typed_tensor_receiver(rhs));
        if lhs_tensor == rhs_tensor {
            return None;
        }
        let scalar_first = rhs_tensor;
        let air_op = match op {
            HirBinOp::Add => AirTensorOp::Add,
            HirBinOp::Mul => AirTensorOp::Mul,
            HirBinOp::Sub if !scalar_first => AirTensorOp::Sub,
            HirBinOp::Div if !scalar_first => AirTensorOp::Div,
            HirBinOp::Sub => {
                self.errors
                    .push(AirLowerError::scalar_first_broadcast(span, "subtraction", "-"));
                return None;
            }
            HirBinOp::Div => {
                self.errors
                    .push(AirLowerError::scalar_first_broadcast(span, "division", "/"));
                return None;
            }
            _ => return None,
        };
        Some((air_op, scalar_first))
    }

    /// The elementwise mask op a comparison or logic word lowers to when at
    /// least one operand is a typed tensor, or `None` for the scalar path.
    ///
    /// Whole-value equality (`≡`/`≢` and their strict spellings) yields one
    /// verdict, not a mask: with a tensor operand it has no scalar `Binary`
    /// meaning on this lane, so it refuses by name instead of emitting a
    /// mis-shaped node. `Some` never swaps — comparisons and logic keep
    /// source order so a scalar on the left stays on the left.
    fn tensor_mask_op_for_operands(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        span: Span,
    ) -> Option<AirTensorOp> {
        let any_tensor = self.is_typed_tensor_receiver(lhs) || self.is_typed_tensor_receiver(rhs);
        if !any_tensor {
            return None;
        }
        let air_op = match op {
            HirBinOp::Lt => AirTensorOp::Lt,
            HirBinOp::Gt => AirTensorOp::Gt,
            HirBinOp::LtEq => AirTensorOp::LtEq,
            HirBinOp::GtEq => AirTensorOp::GtEq,
            // Per-lane equality/inequality (`≅`/`≇`): the elementwise lifts.
            HirBinOp::ApproxEq => AirTensorOp::Eq,
            HirBinOp::ApproxNotEq => AirTensorOp::NotEq,
            HirBinOp::And => AirTensorOp::And,
            HirBinOp::Or => AirTensorOp::Or,
            // Whole-value equality on tensors refuses here; the scalar path
            // below has no tensor meaning, so the recorded error rejects the
            // function (same posture as a scalar-first broadcast).
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => {
                self.errors.push(AirLowerError::unsupported(
                    span,
                    "whole-value tensor equality yields one verdict, not a mask; write the per-lane ≅/≇ spellings for an elementwise mask",
                ));
                return None;
            }
            _ => return None,
        };
        Some(air_op)
    }

    /// Lower a tensor-conditioned `cond ✓ then_value ✗ else_value` into the
    /// elementwise `Select` tensor op.
    ///
    /// The typechecker owns semantic select admission (boolean mask element,
    /// compatible branch shapes); this site keeps its own fail-closed guards:
    /// both arms must be lone tail expressions, because the elementwise node
    /// evaluates mask, then-value and else-value unconditionally — a
    /// statement-bearing arm would model the wrong evaluation structure. A
    /// `cape` recovery arm or a missing else arm has no elementwise spelling
    /// and refuses by name.
    #[allow(clippy::too_many_arguments)]
    fn lower_tensor_select(
        &mut self,
        expr: &HirExpression,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        let span = expr.span;
        if then_catch.is_some() {
            self.errors
                .push(AirLowerError::not_yet(span, "cape recovery on a tensor-select arm"));
            return None;
        }
        let Some(else_block) = else_block else {
            self.errors
                .push(AirLowerError::unsupported(span, "tensor select without a secus arm"));
            return None;
        };
        if !then_block.statements.is_empty() || !else_block.statements.is_empty() {
            self.errors.push(AirLowerError::unsupported(
                span,
                "tensor select branch carries statements; only lone tail expressions are admitted",
            ));
            return None;
        }
        let mask = self.lower_expr(cond, bindings)?;
        let then_value = then_block
            .expr
            .as_deref()
            .and_then(|value| self.lower_expr(value, bindings));
        let Some(then_value) = then_value else {
            self.errors
                .push(AirLowerError::unsupported(span, "tensor select then arm without a value"));
            return None;
        };
        let else_value = else_block
            .expr
            .as_deref()
            .and_then(|value| self.lower_expr(value, bindings));
        let Some(else_value) = else_value else {
            self.errors
                .push(AirLowerError::unsupported(span, "tensor select secus arm without a value"));
            return None;
        };
        self.bind(
            expr,
            bindings,
            AirExpr::TensorOp { op: AirTensorOp::Select, args: vec![mask, then_value, else_value] },
        )
    }

    /// Lower one literal to its AIR form, failing closed on literals AIR has
    /// no carrier for.
    ///
    /// Widthless HIR forms (`FloatText`, `Infinity`, `NaN`) become
    /// [`AirLiteral::ExactDec`] / [`AirLiteral::SymConst`]; only an authored π
    /// (`FloatText.atom`) becomes `SymConst(Pi)`, never a written decimal
    /// that happens to equal its digits.
    /// Already-folded [`HirLiteral::Float`] stays the post-materialize
    /// machine atom. Materialize is inserted at float stores, not here.
    fn lower_literal(&mut self, literal: &HirLiteral, span: Span) -> Option<AirLiteral> {
        Some(match literal {
            HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => {
                let Ok(value) = i64::try_from(*value) else {
                    self.errors.push(AirLowerError::not_yet(
                        span,
                        "unsigned integer literal above i64::MAX awaits the unsigned AIR/MIR carriers",
                    ));
                    return None;
                };
                AirLiteral::Int(value)
            }
            HirLiteral::Infinity => AirLiteral::SymConst(AirSymConst::PosInf),
            HirLiteral::NaN => AirLiteral::SymConst(AirSymConst::Nan),
            HirLiteral::Float(value) => AirLiteral::Float(*value),
            HirLiteral::FloatText { atom: Some(radix_lexer::MathAtom::Pi), .. } => {
                AirLiteral::SymConst(AirSymConst::Pi)
            }
            HirLiteral::FloatText { text, atom: None, .. } => AirLiteral::ExactDec(*text),
            HirLiteral::String(value) => AirLiteral::String(*value),
            HirLiteral::Ascii(value) => AirLiteral::Ascii(*value),
            HirLiteral::Bytes(value) => AirLiteral::Bytes(*value),
            HirLiteral::Regex(pattern, flags) => AirLiteral::Regex { pattern: *pattern, flags: *flags },
            HirLiteral::Bool(value) => AirLiteral::Bool(*value),
            HirLiteral::Nil => AirLiteral::Nil,
            HirLiteral::JsonValue(_) => {
                self.errors
                    .push(AirLowerError::not_yet(span, "JSON valor literal"));
                return None;
            }
            // AIR has no carrier for the unbounded integer literal, so a
            // literal beyond u64 fails closed rather than narrowing.
            HirLiteral::BigInt(_) => {
                self.errors
                    .push(AirLowerError::not_yet(span, "integer literal beyond u64"));
                return None;
            }
        })
    }

    /// Whether `value` is still widthless (exact leaf or exact compound).
    fn is_exact_value(&self, value: AirValueId, bindings: &[AirBinding]) -> bool {
        let Some(binding) = bindings.iter().rev().find(|b| b.value == value) else {
            return false;
        };
        match &binding.expr {
            AirExpr::Literal(literal) => literal.is_exact(),
            AirExpr::Unary { op: AirUnOp::Neg, operand } => self.is_exact_value(*operand, bindings),
            AirExpr::Binary { op, lhs, rhs } => {
                exact_bin_op(*op) && self.is_exact_value(*lhs, bindings) && self.is_exact_value(*rhs, bindings)
            }
            AirExpr::Copy(src) => self.is_exact_value(*src, bindings),
            _ => false,
        }
    }

    /// When `target_ty` is a concrete float width and `value` is still exact,
    /// bind `(materialize WIDTH value)` so the store is the rounding boundary.
    fn maybe_materialize(
        &mut self,
        value: AirValueId,
        target_ty: Option<TypeId>,
        span: Span,
        bindings: &mut Vec<AirBinding>,
    ) -> Option<AirValueId> {
        let Some(target_ty) = target_ty else {
            return Some(value);
        };
        let Some(width) = float_storage_width(self.types, target_ty) else {
            return Some(value);
        };
        if !self.is_exact_value(value, bindings) {
            return Some(value);
        }
        self.bind_air(span, Some(target_ty), bindings, AirExpr::Materialize { width, value })
    }
}

/// Whether a binary operator produces an exact number from exact operands. Comparisons,
/// logic and bit operators yield Booleans or integers and are never exact compounds.
fn exact_bin_op(op: AirBinOp) -> bool {
    matches!(
        op,
        AirBinOp::Add | AirBinOp::Sub | AirBinOp::Mul | AirBinOp::Div | AirBinOp::Mod
    )
}

/// Concrete float/decimal storage width of `ty`, if any.
fn float_storage_width(types: &TypeTable, mut ty: TypeId) -> Option<NumericWidth> {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Option(inner) => ty = *inner,
            Type::Primitive(Primitive::Float) => return Some(NumericWidth::F64),
            Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. }
                if width.is_float() || width.is_decimal() =>
            {
                return Some(*width);
            }
            Type::SizedNumeric(Primitive::Decimal | Primitive::Int, width) if width.is_decimal() => {
                return Some(*width);
            }
            Type::Primitive(Primitive::Decimal) => return Some(NumericWidth::D64),
            _ => return None,
        }
    }
}

/// Element storage type of a `lista<T>`-family container, if any.
fn array_element_type(types: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Array(element) | Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                return Some(*element);
            }
            _ => return None,
        }
    }
}

/// Declared member types of a tuple type, if any.
fn tuple_member_types(types: &TypeTable, mut ty: TypeId) -> Option<Vec<TypeId>> {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Tuple(members) => return Some(members.clone()),
            _ => return None,
        }
    }
}

fn binding_is_sym_const(bindings: &[AirBinding], value: AirValueId, want: AirSymConst) -> bool {
    bindings.iter().rev().any(|binding| {
        binding.value == value
            && matches!(
                &binding.expr,
                AirExpr::Literal(AirLiteral::SymConst(got)) if *got == want
            )
    })
}

/// Does this block contain a `Throw` not resolved by a nested handler?
///
/// `iace` is statement-carried, so the scan only needs statement positions:
/// direct expression statements, the tail, branch arms, match arms, and nested blocks.
/// Local initializers and return statements are not inspected by this block scan. This is a
/// targeted recovery-shape test, not a complete effect walk over arbitrary HIR. A nested
/// `Handled` or `Si.then_catch` owns its region; prior purity admission must reject rethrows.
fn contains_uncaught_throw(block: &HirBlock) -> bool {
    block.statements.iter().any(|stmt| match &stmt.kind {
        HirStatementKind::Expr(expr) => contains_uncaught_throw_expr(expr),
        _ => false,
    }) || block
        .expr
        .as_deref()
        .is_some_and(contains_uncaught_throw_expr)
}

/// Does this expression contain a `Throw` that no nested handler resolves?
///
/// The expression-level twin of `contains_uncaught_throw`: it descends into
/// branch arms, match scrutinees and arms, nested blocks, and the default
/// expressions of default calls, but not into self-resolved handler regions
/// (see the fall-through arm below).
fn contains_uncaught_throw_expr(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Throw(_) => true,
        // A default call's own failure channel is contained by the call
        // construct; only the default expression can still throw outward.
        HirExpressionKind::CallDefault { default, .. } => contains_uncaught_throw_expr(default),
        HirExpressionKind::If { then_block, then_catch, else_block, .. } => {
            (then_catch.is_none() && contains_uncaught_throw(then_block))
                || else_block.as_ref().is_some_and(contains_uncaught_throw)
        }
        HirExpressionKind::Block(block) => contains_uncaught_throw(block),
        HirExpressionKind::Match { scrutinees, arms, .. } => {
            scrutinees.iter().any(contains_uncaught_throw_expr)
                || arms
                    .iter()
                    .any(|arm| contains_uncaught_throw_expr(&arm.body))
        }
        // Self-resolved handler regions (`Handled`, `Trap`) reach this arm: the
        // purity gate declines rethrows, so nothing inside escapes to an
        // enclosing catch. A trap capture resolves its own region: a trapped throw becomes
        // the trap value rather than an escaping rethrow.
        _ => false,
    }
}

/// Fold a conversion whose source folds to a compile-time integer and whose
/// checked destination type is a float cell into an AIR literal. `None` keeps
/// the conversion on the inline-recovery fork path. The pair this accepts
/// mirrors the air-purity admission (`const_numeric_conversio` in
/// `radix-semantic`): the gate passes precisely what this fold lowers, and
/// each side fails closed alone. An integer destination is not folded — the
/// purity gate keeps refusing it, and this fold never sees it.
///
/// The float destination stores the integer's nearest `f64`; a size value is
/// exact in `f64` up to 2^53, and the AIR literal carrier is `f64` regardless
/// (the binding's own type carries the destination width).
fn const_numeric_conversio_literal(
    source: &crate::hir::HirExpression,
    ty: Option<TypeId>,
    types: &TypeTable,
) -> Option<AirLiteral> {
    let value = crate::semantic::passes::const_int_value(source)?;
    match types.get(ty?) {
        Type::Primitive(Primitive::Float) =>
        {
            #[expect(clippy::cast_precision_loss, reason = "an integer size value read as a float")]
            Some(AirLiteral::Float(value as f64))
        }
        Type::SizedNumeric(Primitive::Float, width) => {
            if width.is_unbounded() {
                return None;
            }
            #[expect(clippy::cast_precision_loss, reason = "an integer size value read as a float")]
            Some(AirLiteral::Float(value as f64))
        }
        _ => None,
    }
}

impl AirFunctionLowerer<'_> {
    /// The permutation op for a `.permute<T>()` view (the checker's pre-specialization
    /// map, keyed by the receiver) or a `.transpose(axis i, axis j)` swap (identity map
    /// with the two checked axes exchanged). A typed tensor receiver is required; a
    /// missing or unusable map is an error rather than a guess.
    fn permute_tensor_op(
        &self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method_name: &str,
        args: &[crate::hir::HirCallArg],
    ) -> Result<AirTensorOp, AirLowerError> {
        let invalid = |what: &str| AirLowerError::unsupported(expr.span, what);
        if !self.is_typed_tensor_receiver(receiver) {
            return Err(invalid("permutation AIR method receiver is not a tensor"));
        }
        let map = if method_name == radix_intrinsics::IntrinsicId::Permute.canonical_key() {
            self.types
                .tensor_permutations
                .get(&receiver.id.0)
                .cloned()
                .ok_or_else(|| invalid("permute requires a checked axis permutation"))?
        } else {
            let axis = |arg: &crate::hir::HirCallArg| -> Result<usize, AirLowerError> {
                match &arg.expr.kind {
                    HirExpressionKind::Literal(HirLiteral::Int(axis)) => {
                        usize::try_from(*axis).map_err(|_| invalid("transpose axes must be static axis indices"))
                    }
                    _ => Err(invalid("transpose axes must be static axis indices")),
                }
            };
            let (first, second) = (axis(&args[0])?, axis(&args[1])?);
            let Some(receiver_ty) = receiver.ty else {
                return Err(invalid("permutation AIR method receiver is not a tensor"));
            };
            let rank = match self.types.get(receiver_ty) {
                Type::Tensor(_, shape) => match self.types.get_index(*shape) {
                    IndexExpr::Tuple(dims) => dims.len(),
                    _ => 1,
                },
                _ => return Err(invalid("permutation AIR method receiver is not a tensor")),
            };
            let map = radix_semantic::axis_correspondence::AxisPermutation::transpose(rank, first, second).map_err(
                |error| match error {
                    radix_semantic::axis_correspondence::AxisPermutationError::InvalidAxis => {
                        invalid("transpose axis index is out of range")
                    }
                    _ => invalid("invalid tensor axis permutation"),
                },
            )?;
            map.as_slice()
                .iter()
                .map(|&axis| u8::try_from(axis))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| invalid("permute requires a checked axis permutation"))?
        };
        let permutation =
            crate::air::AirPermutation::new(&map).ok_or_else(|| invalid("permute requires a checked axis permutation"));
        permutation.map(AirTensorOp::Permute)
    }
}

/// The `scaled` method call behind a `⋅` operand, if there is one: at most one
/// transpose may sit between the view and the operator.
fn scaled_view_call<'a>(operand: &'a HirExpression, interner: &Interner) -> Option<&'a HirExpression> {
    let name = |symbol: &crate::lexer::Symbol| interner.resolve(*symbol);
    let target = match &operand.kind {
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if name(method) == "transpose" && args.is_empty() =>
        {
            receiver.as_ref()
        }
        _ => operand,
    };
    match &target.kind {
        HirExpressionKind::MethodCall(_, method, _, _, _) if name(method) == "scaled" => Some(target),
        _ => None,
    }
}

/// The validated scaled contraction of a `⋅` with a `scaled` view operand,
/// keyed by the view call's HIR id as the checker recorded it. `None` when
/// neither side is a view.
fn scaled_contraction_operands(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> Option<std::boxed::Box<radix_types::scaled_contraction::ScaledContraction>> {
    let call = scaled_view_call(lhs, interner).or_else(|| scaled_view_call(rhs, interner))?;
    types.scaled_contractions.get(&call.id.0).cloned()
}

/// The tensor op a glyph-family binary operator lowers to when both
/// operands are tensors. Operators outside the family return `None` and the
/// caller decides between the scalar path and a rejection.
fn tensor_binop_air_op(op: HirBinOp) -> Option<AirTensorOp> {
    match op {
        HirBinOp::Add => Some(AirTensorOp::Add),
        HirBinOp::Sub => Some(AirTensorOp::Sub),
        // Glyph product family (MIR `glyph_method_name`): ⊙ multiplica, · matmul.
        HirBinOp::Hadamard => Some(AirTensorOp::Mul),
        HirBinOp::HadamardDiv => Some(AirTensorOp::Div),
        HirBinOp::Dot => Some(AirTensorOp::MatMul),
        _ => None,
    }
}

/// Map a scalar binary operator to its AIR twin, or `None` when the operator
/// has no scalar AIR lowering (tensor-only glyphs and not-yet-lowered
/// spellings). Callers turn `None` into an unsupported-lowering rejection.
fn lower_bin_op(op: HirBinOp) -> Option<AirBinOp> {
    match op {
        HirBinOp::Add => Some(AirBinOp::Add),
        HirBinOp::Sub => Some(AirBinOp::Sub),
        HirBinOp::Mul => Some(AirBinOp::Mul),
        HirBinOp::Div => Some(AirBinOp::Div),
        HirBinOp::Mod => Some(AirBinOp::Mod),
        HirBinOp::Eq => Some(AirBinOp::Eq),
        HirBinOp::NotEq => Some(AirBinOp::NotEq),
        HirBinOp::ApproxEq => Some(AirBinOp::ApproxEq),
        HirBinOp::ApproxNotEq => Some(AirBinOp::ApproxNotEq),
        HirBinOp::FuzzyEq => Some(AirBinOp::FuzzyEq),
        HirBinOp::FuzzyNotEq => Some(AirBinOp::FuzzyNotEq),
        HirBinOp::StrictEq => Some(AirBinOp::StrictEq),
        HirBinOp::StrictNotEq => Some(AirBinOp::StrictNotEq),
        HirBinOp::Lt => Some(AirBinOp::Lt),
        HirBinOp::Gt => Some(AirBinOp::Gt),
        HirBinOp::LtEq => Some(AirBinOp::LtEq),
        HirBinOp::GtEq => Some(AirBinOp::GtEq),
        HirBinOp::And => Some(AirBinOp::And),
        HirBinOp::Or => Some(AirBinOp::Or),
        HirBinOp::Coalesce => Some(AirBinOp::Coalesce),
        HirBinOp::BitAnd => Some(AirBinOp::BitAnd),
        HirBinOp::BitOr => Some(AirBinOp::BitOr),
        HirBinOp::BitXor => Some(AirBinOp::BitXor),
        HirBinOp::Shl => Some(AirBinOp::Shl),
        HirBinOp::Shr => Some(AirBinOp::Shr),
        HirBinOp::Is => Some(AirBinOp::Is),
        HirBinOp::IsNot => Some(AirBinOp::IsNot),
        HirBinOp::InRange => Some(AirBinOp::InRange),
        HirBinOp::Between => Some(AirBinOp::Between),
        HirBinOp::NotInRange => Some(AirBinOp::NotInRange),
        HirBinOp::NotBetween => Some(AirBinOp::NotBetween),
        // Tensor ⊙/· are handled above (`tensor_binop_air_op`). Non-tensor
        // operands of those glyphs, Cross `×`, and Kronecker `⊗` stay
        // fail-closed — no AIR node exists for those shapes. True division
        // (`÷`) has no AIR lowering yet.
        HirBinOp::Dot
        | HirBinOp::Cross
        | HirBinOp::TensorProduct
        | HirBinOp::Hadamard
        | HirBinOp::HadamardDiv
        | HirBinOp::TrueDiv => None,
    }
}

/// Total unary mapping: every HIR unary operator has an AIR twin, so this
/// never fails.
fn lower_un_op(op: HirUnOp) -> AirUnOp {
    match op {
        HirUnOp::Neg => AirUnOp::Neg,
        HirUnOp::Not => AirUnOp::Not,
        HirUnOp::BitNot => AirUnOp::BitNot,
    }
}

fn with_resolved_norm_epsilon<'a>(
    bindings: &'a [AirBinding],
    eps_id: Option<&AirValueId>,
    interner: &Interner,
    types: &TypeTable,
) -> std::borrow::Cow<'a, [AirBinding]> {
    let Some(&eps_id) = eps_id else {
        return std::borrow::Cow::Borrowed(bindings);
    };
    let Some(index) = bindings.iter().rposition(|b| b.value == eps_id) else {
        return std::borrow::Cow::Borrowed(bindings);
    };
    let Some(value) = resolve_exact_float_for_epsilon(bindings, &bindings[index], interner, types) else {
        return std::borrow::Cow::Borrowed(bindings);
    };
    let mut resolved = bindings.to_vec();
    resolved[index].expr = AirExpr::Literal(AirLiteral::Float(value));
    std::borrow::Cow::Owned(resolved)
}

fn resolve_exact_float_for_epsilon(
    bindings: &[AirBinding],
    binding: &AirBinding,
    interner: &Interner,
    types: &TypeTable,
) -> Option<f64> {
    let (raw, width) = match &binding.expr {
        AirExpr::Literal(AirLiteral::ExactDec(sym)) => {
            let width = match types.get(binding.ty) {
                Type::SizedNumeric(Primitive::Float, width) => Some(*width),
                _ => None,
            };
            (interner.resolve(*sym).parse::<f64>().ok()?, width)
        }
        AirExpr::Materialize { width, value } => {
            let inner = bindings.iter().rev().find(|b| b.value == *value)?;
            let AirExpr::Literal(AirLiteral::ExactDec(sym)) = inner.expr else {
                return None;
            };
            (interner.resolve(sym).parse::<f64>().ok()?, Some(*width))
        }
        _ => return None,
    };
    // Preserve binary32-rounded f64 bits for f32 norm epsilons, matching
    // `float_literal_fold` when `keep_authored_constants` was previously false.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "intentional f64 -> f32 rounding for f32 norm epsilon bits"
    )]
    Some(match width {
        Some(NumericWidth::F32) => f64::from(raw as f32),
        _ => raw,
    })
}

#[cfg(test)]
#[path = "lower_test.rs"]
mod tests;

#[cfg(test)]
#[path = "lower_scaled_test.rs"]
mod lower_scaled_tests;

#[cfg(test)]
#[path = "lower_pi_provenance_test.rs"]
mod lower_pi_provenance_test;

#[cfg(test)]
#[path = "scatter_locale_test.rs"]
mod scatter_locale_test;

#[cfg(test)]
#[path = "lower_routed_test.rs"]
mod lower_routed_test;

#[cfg(test)]
#[path = "lower_expanded_test.rs"]
mod expanded_test;
