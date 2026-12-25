//! Validation entry points, owned proof tokens, and shared checking state.
//!
//! Borrowed entry points check a `MirProgram` against its coherent type/layout,
//! signature, field, closure, and optional symbol metadata. They collect errors
//! without rewriting MIR or declaration metadata; underlying type queries can
//! populate memo caches. The category modules implement the checks; this file
//! owns error aggregation and optional device-composition checks. Arena IDs must
//! already be in bounds; validation is not a hostile-input decoder.
//!
//! `ValidatedMir` consumes successfully checked parts, rebuilding function lookup
//! and grid-reduction helper summaries for execution consumers. Its read-only
//! accessors preserve that snapshot; extracting or patching the program gives up
//! the proof. Role-aware constructors add checks but do not store the role maps.
//! `DetachedMir` transfers a cloned snapshot to another thread through unique
//! ownership of its otherwise non-`Send` type-table handle.
//!
//! Rejection returns diagnostics, never a token for the rejected program. Checks
//! do no I/O, launch no processes, and do not render diagnostics; caller-supplied
//! patch and error-adapter callbacks control their own effects. Lowering and
//! linking supply the parts; runner/native-backend admission remains a separate
//! boundary and can refuse structurally valid MIR.

use super::context::{MirInterner, MirTypeTable, MirValidationContext};
use super::error::{MirFunctionSignature, MirParamSignature, MirValidationError};
use crate::device::{
    MirDeviceContext, MirDeviceFunctionMetadataMap, MirDeviceRole,
    reject_nucleum_fragment_survivors,
};
use crate::visit::MirVisitor;
use crate::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirFunctionIndex, MirGenericBindings,
    MirLocal, MirLocalId, MirParam, MirProgram, MirTemp, MirTempId, MirType, MirValueId,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::FuncSig;

/// An immutable MIR program paired with the context against which it validated.
///
/// Execution consumers use this token rather than accepting unchecked parts.
/// [`Self::new`] runs [`validate_program`] even for a caller's known-good context;
/// an empty context is sufficient only when the program validates against it.
/// IDs must refer to that context's arenas; an in-range ID from another arena
/// cannot be recognized as foreign merely from its numeric value. This proves
/// the implemented structural/type checks, not complete call resolution, runtime
/// safety, or support by any particular target.
///
/// No unrestricted mutable accessor exists. [`Self::into_parts`] forfeits the
/// proof, and [`Self::patch_program`] returns a replacement only after validation.
/// To change context metadata, extract or clone the context and construct a new
/// token. Cloning a token clones its program and context metadata but can share
/// the immutable arenas; the context's lifetime still constrains borrowed data.
///
/// Device-role checks are opt-in at construction and their maps are not retained.
/// A later patch reruns ordinary validation only. An empty program is permitted;
/// the token alone does not identify an executable entry function.
pub struct ValidatedMir<'a> {
    /// The immutable program snapshot to which this proof applies.
    program: MirProgram,
    /// ID-to-storage lookup rebuilt together with the program snapshot.
    function_index: MirFunctionIndex,
    /// Proving metadata, including summaries derived after validation.
    validation: MirValidationContext<'a>,
}

/// An owned, thread-movable form of a [`ValidatedMir`].
///
/// A `ValidatedMir` is not `Send` because its context can hold an `Rc` type
/// table. [`ValidatedMir::detach`] clones the program and metadata, always
/// deep-clones the type table into a unique allocation, and shares any owned
/// interner through an `Arc`. Borrowed interners are refused. [`Self::attach`]
/// restores a token on the receiving thread without rerunning validation or
/// lowering; the original token remains usable.
///
/// A `DetachedMir` is deliberately not `Sync`, has no accessors and is not
/// `Clone`: the only thing that can be done with it is move it and attach it.
pub struct DetachedMir {
    /// Already-validated snapshot, inaccessible while detached.
    program: MirProgram,
    /// Owns the unique type-table handle required by the `Send` safety argument.
    context: MirValidationContext<'static>,
}

// SAFETY: the only non-`Send` data reachable from a `DetachedMir` is the
// `Rc<TypeTable>` in `context.types`. `ValidatedMir::detach` creates that `Rc`
// itself from a fresh `TypeTable` clone and asserts it is the sole strong
// reference with no weak references; the field is private, the type has no
// accessor and no `Clone`, so no other handle to the `Rc` can exist or be
// created while the value is detached. Moving the whole value to another thread
// therefore moves the unique owner of the allocation (and `TypeTable` itself is
// `Send`). Every other context field is `Send`, checked by
// `detached_fields_are_send` below: the interner is an `Arc` or
// absent (a borrowed interner is refused by `detach`).
unsafe impl Send for DetachedMir {}

/// Compile-time proof behind the `unsafe impl Send for DetachedMir` above.
///
/// Destructures [`MirValidationContext`] exhaustively (no `..`), so adding a
/// field fails the build until it is classified here: `types` is covered by the
/// uniqueness argument, every other field must be `Send`.
#[allow(dead_code)]
fn detached_fields_are_send(context: &MirValidationContext<'static>, program: &MirProgram) {
    fn assert_send<T: Send>(_: &T) {}
    assert_send(program);
    let MirValidationContext {
        types: _,
        layouts,
        interner,
        functions,
        grid_reduce_helper_indexes,
        method_defs,
        contract_method_defs,
        external_function_identities,
        package_product,
        carried_ranges,
        proven_int_ranges,
        struct_fields,
        struct_field_order,
        variant_field_order,
        display_names,
        norma_symbols,
        display_tokens,
        struct_type_params,
        struct_contracts,
        enum_type_params,
        optional_struct_fields,
        nullable_struct_fields,
        mutable_struct_fields,
        opaque_structs,
        conversion_faults,
        sermo_def,
        meus_def,
        tuus_def,
        json_struct_field_keys,
        variant_parents,
        enum_variants,
        variant_positions,
        variant_fields,
        scalar_value_domains,
        closure_environments,
        ad_routes,
        wasm_route_aliases,
    } = context;
    assert_send(layouts);
    assert_send(interner);
    assert_send(functions);
    assert_send(grid_reduce_helper_indexes);
    assert_send(method_defs);
    assert_send(contract_method_defs);
    assert_send(external_function_identities);
    assert_send(package_product);
    assert_send(carried_ranges);
    assert_send(proven_int_ranges);
    assert_send(struct_fields);
    assert_send(struct_field_order);
    assert_send(variant_field_order);
    assert_send(display_names);
    assert_send(norma_symbols);
    assert_send(display_tokens);
    assert_send(struct_type_params);
    assert_send(struct_contracts);
    assert_send(enum_type_params);
    assert_send(optional_struct_fields);
    assert_send(nullable_struct_fields);
    assert_send(mutable_struct_fields);
    assert_send(opaque_structs);
    assert_send(conversion_faults);
    assert_send(sermo_def);
    assert_send(meus_def);
    assert_send(tuus_def);
    assert_send(json_struct_field_keys);
    assert_send(variant_parents);
    assert_send(enum_variants);
    assert_send(variant_positions);
    assert_send(variant_fields);
    assert_send(scalar_value_domains);
    assert_send(closure_environments);
    assert_send(ad_routes);
    assert_send(wasm_route_aliases);
}

impl DetachedMir {
    /// Consume the detached snapshot and restore its already-established proof.
    ///
    /// No validation is rerun: detached parts have no mutation surface and came
    /// from a validated token. Function lookup and grid-reduction summaries are
    /// rebuilt, just as after construction. The returned token owns its arenas
    /// and no longer has the detached wrapper's thread-transfer guarantee.
    #[must_use]
    pub fn attach(self) -> ValidatedMir<'static> {
        ValidatedMir::from_validated(self.program, self.context)
    }
}

/// Failure from a consuming [`ValidatedMir::patch_program`] transition.
///
/// Neither variant retains the consumed program, validation context, or proof
/// token, so a rejected patch cannot expose mutated MIR as validated.
#[derive(Debug)]
pub enum PatchProgramError<E> {
    /// The callback failed; validation was not attempted on its mutated program.
    Patch(E),
    /// The callback succeeded, but revalidation produced this nonempty error list.
    /// Manually constructing this variant does not enforce nonemptiness.
    Validation(Vec<MirValidationError>),
}

impl<E> PatchProgramError<E> {
    /// Consume the error through the adapter for its variant.
    ///
    /// Exactly one callback runs, receiving the owned error payload and producing
    /// the common result type. Neither callback can recover the discarded program,
    /// context, or token from this error. Callback effects are not rolled back.
    ///
    /// # Panics
    /// Propagates a panic from the selected callback.
    pub fn fold<T>(
        self,
        patch: impl FnOnce(E) -> T,
        validation: impl FnOnce(Vec<MirValidationError>) -> T,
    ) -> T {
        match self {
            Self::Patch(error) => patch(error),
            Self::Validation(errors) => validation(errors),
        }
    }
}

impl std::fmt::Debug for ValidatedMir<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValidatedMir")
            .field("program", &self.program)
            .finish_non_exhaustive()
    }
}

impl Clone for ValidatedMir<'_> {
    // Clone the program, its lookup index, and its proving metadata together;
    // sharing immutable arenas preserves their ID namespace without revalidation.
    fn clone(&self) -> Self {
        Self {
            program: self.program.clone(),
            function_index: self.function_index.clone(),
            validation: self.validation.clone(),
        }
    }
}

impl<'a> ValidatedMir<'a> {
    /// Consume a program/context pair and run ordinary structural/type validation.
    ///
    /// IDs, symbols, and declaration maps must describe the same lowered or linked
    /// program. Variant positions are rebuilt before checking; successful tokens
    /// also rebuild function lookup and grid-reduction summaries. Empty programs
    /// are accepted. Device-role survivor checks are not run by this constructor.
    ///
    /// # Errors
    /// Returns a nonempty list of accumulated [`MirValidationError`] values on
    /// rejection; neither consumed input is returned. Checks can stop locally
    /// when metadata is missing, so the list is not necessarily exhaustive.
    ///
    /// # Panics
    /// Has the panic conditions of [`validate_program`]: out-of-bounds arena
    /// references and malformed nullable unions are not reliably diagnostic
    /// failures. Construction is not a replacement for wire-format validation.
    pub fn new(
        program: MirProgram,
        mut context: MirValidationContext<'a>,
    ) -> Result<Self, Vec<MirValidationError>> {
        context.rebuild_variant_positions();
        validate_program(&program, &context)?;
        Ok(Self::from_validated(program, context))
    }

    /// Construct a token with structural checks and explicit definition-based roles.
    ///
    /// Uses the same ownership and arena preconditions as [`Self::new`], plus the
    /// survivor checks of [`validate_program_with_device_roles`]. No synthetic
    /// function metadata is supplied; use [`Self::with_device_roles_and_metadata`]
    /// when source-less functions need roles. The role map is not retained.
    ///
    /// # Errors
    /// Returns accumulated structural errors plus any
    /// [`crate::NUCLEUM_FRAGMENT_SURVIVED`] errors; consumed inputs are discarded.
    ///
    /// # Panics
    /// Has the same panic conditions as [`Self::new`].
    pub fn with_device_roles(
        program: MirProgram,
        context: MirValidationContext<'a>,
        roles: &FxHashMap<DefId, MirDeviceRole>,
    ) -> Result<Self, Vec<MirValidationError>> {
        Self::with_device_roles_and_metadata(
            program,
            context,
            roles,
            &MirDeviceFunctionMetadataMap::default(),
        )
    }

    /// Construct a token using definition roles and explicit function-ID metadata.
    ///
    /// The maps must refer to this program's identity namespaces. Explicit metadata
    /// supplies roles for synthetic functions and overrides source-derived roles.
    /// Neither names nor shader stages infer roles, and neither map is stored in
    /// the token. Other ownership/arena preconditions match [`Self::new`].
    ///
    /// # Errors
    /// Returns structural errors combined with device-composition survivor errors,
    /// as in [`validate_program_with_device_roles_and_metadata`]. Rejection discards
    /// the consumed program and context.
    ///
    /// # Panics
    /// Has the same panic conditions as [`Self::new`].
    pub fn with_device_roles_and_metadata(
        program: MirProgram,
        mut context: MirValidationContext<'a>,
        roles: &FxHashMap<DefId, MirDeviceRole>,
        metadata: &MirDeviceFunctionMetadataMap,
    ) -> Result<Self, Vec<MirValidationError>> {
        context.rebuild_variant_positions();
        validate_program_with_device_roles_and_metadata(&program, &context, roles, metadata)?;
        Ok(Self::from_validated(program, context))
    }

    /// Assemble a token only from validated parts or an unmodified detached clone.
    /// Performs no checks; the caller must establish validation. Only the owning
    /// constructors and `DetachedMir::attach` use this path. Rebuilds derived
    /// summaries rather than trusting cached indexes copied through transformations
    /// or thread transfer; variant positions must already describe the program.
    fn from_validated(program: MirProgram, mut context: MirValidationContext<'a>) -> Self {
        // Rebuild, rather than carry stale summaries through patches, linking
        // or specialization. This is derived metadata, not a serialized proof.
        context.grid_reduce_helper_indexes.clear();
        let helpers: FxHashSet<_> = program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                crate::MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, crate::MirIntrinsic::ThreadReduce(op)
                        if op.form == crate::MirFilumForm::Grid) =>
                {
                    Some(call)
                }
                _ => None,
            })
            .flat_map(|call| &call.args)
            .filter_map(|arg| match arg {
                crate::MirOperand::Constant(crate::MirConstant::Function(id)) => Some(*id),
                _ => None,
            })
            .collect();
        for helper in program
            .functions
            .iter()
            .filter(|function| helpers.contains(&function.id))
        {
            // An uncomposed call can index any capture; keep the conservative
            // fallback until its body is visible in this helper.
            if helper.blocks.iter().any(|block| {
                block
                    .statements
                    .iter()
                    .any(|statement| matches!(statement.kind, crate::MirStatementKind::Call { .. }))
                    || matches!(
                        block.terminator.kind,
                        crate::MirTerminatorKind::TryCall { .. }
                    )
            }) {
                continue;
            }
            // Summary values are parameter positions, not local IDs. Keep an
            // empty row when no unproven tensor indexes are found: consumers can
            // distinguish it from an absent row's conservative capture fallback.
            let indexes = crate::LaneIndexProof::for_helper(helper, &context)
                .unproven()
                .iter()
                .filter_map(|form| {
                    helper
                        .params
                        .iter()
                        .position(|param| param.local == form.tensor)
                        .and_then(|position| u32::try_from(position).ok())
                })
                .collect();
            context
                .grid_reduce_helper_indexes
                .insert(helper.id, indexes);
        }
        let function_index = program.function_index();
        Self {
            program,
            function_index,
            validation: context,
        }
    }

    /// Deep-clone this validated MIR into a `Send`-able [`DetachedMir`].
    ///
    /// The source token remains intact. The type table is always cloned into a
    /// freshly allocated, uniquely owned `Rc`, whether the context borrowed or
    /// owned it; metadata and program are cloned, while an owned interner's `Arc`
    /// is shared. An absent interner stays absent. No validation is rerun.
    ///
    /// # Errors
    /// Returns a message when the context carries a borrowed interner, which
    /// cannot outlive its owner.
    ///
    /// # Panics
    /// Panics when the freshly cloned type table is not uniquely owned.
    pub fn detach(&self) -> Result<DetachedMir, String> {
        let interner = match &self.validation.interner {
            MirInterner::Absent => MirInterner::Absent,
            MirInterner::Owned(interner) => MirInterner::Owned(std::sync::Arc::clone(interner)),
            MirInterner::Borrowed(_) => {
                return Err(
                    "cannot detach validated MIR: the context borrows its interner".to_string(),
                );
            }
        };
        let types = std::rc::Rc::new(self.validation.types.as_table().clone());
        assert!(
            std::rc::Rc::strong_count(&types) == 1 && std::rc::Rc::weak_count(&types) == 0,
            "detached type table must be uniquely owned"
        );
        let context = MirValidationContext {
            types: MirTypeTable::Owned(types),
            interner,
            ..self.validation.clone()
        };
        Ok(DetachedMir {
            program: self.program.clone(),
            context,
        })
    }

    /// Borrow the validated program snapshot without permitting mutation.
    /// An empty function list is valid; this accessor does not select an entry.
    #[must_use]
    pub fn program(&self) -> &MirProgram {
        &self.program
    }

    /// Resolve a program-scoped function ID through the snapshot's immutable index.
    /// Returns `None` when the ID is absent; IDs need not be dense or vector indices.
    #[must_use]
    pub fn function_by_id(&self, id: MirFunctionId) -> Option<&MirFunction> {
        self.program.indexed_function(&self.function_index, id)
    }

    /// Borrow the proving context, including rebuilt derived summaries.
    /// Borrowed arenas retain lifetime `'a`; owned arenas remain owned by the token.
    /// Changing metadata requires a new validated token, not a mutable borrow here.
    #[must_use]
    pub fn validation(&self) -> &MirValidationContext<'a> {
        &self.validation
    }

    /// Consume this proof token and return its now-unvalidated parts.
    ///
    /// The parts have not become malformed, but their type no longer carries the
    /// proof required by execution consumers. Function lookup is dropped; callers
    /// may mutate the program/context and validate them to obtain a new token.
    #[must_use]
    pub fn into_parts(self) -> (MirProgram, MirValidationContext<'a>) {
        (self.program, self.validation)
    }

    /// Consume this proof token, patch the unvalidated program, and validate
    /// it before returning a replacement token.
    ///
    /// The callback runs once with the owned program; the original context is
    /// preserved. On callback success, [`Self::new`] rechecks the program and
    /// rebuilds derived indexes. Role maps from role-aware construction are not
    /// retained, so this transition does not repeat their additional checks.
    /// The callback may mutate only the program through this API, not its context;
    /// transformations needing new arena entries or metadata must use
    /// [`Self::into_parts`] and construct a new token. Callback side effects are
    /// not rolled back if patching or validation fails.
    ///
    /// # Errors
    /// Returns [`PatchProgramError::Patch`] if the callback fails, otherwise
    /// [`PatchProgramError::Validation`] on failed revalidation. The consumed
    /// program, context, and proof token are never returned on rejection.
    ///
    /// # Panics
    /// Callback panics propagate. A callback that introduces invalid arena
    /// references can trigger the same panic conditions as [`Self::new`].
    pub fn patch_program<E>(
        self,
        patch: impl FnOnce(&mut MirProgram) -> Result<(), E>,
    ) -> Result<Self, PatchProgramError<E>> {
        let (mut program, context) = self.into_parts();
        patch(&mut program).map_err(PatchProgramError::Patch)?;
        Self::new(program, context).map_err(PatchProgramError::Validation)
    }
}

/// Check borrowed MIR against its companion semantic and representation metadata.
///
/// MIR and declaration metadata are not rewritten; type queries may fill memo
/// caches. IDs and symbols must belong to the supplied arenas; function, field,
/// and closure maps must describe the same lowered or linked program. Unlike
/// [`ValidatedMir::new`], this borrowed check does not rebuild variant positions
/// or derived execution summaries. Cached context facts must already be coherent.
///
/// An empty program succeeds. Ordinary validation does not inspect device-role
/// maps, prove runtime bounds, or require every definition callee to resolve.
/// This function returns diagnostics in memory and does not construct a token;
/// use [`ValidatedMir::new`] to carry successful validation into a consumer.
///
/// # Errors
/// Returns a nonempty vector of [`MirValidationError`] values when a check fails.
/// Independent failures accumulate; a check with missing inputs may stop locally,
/// so the vector is not necessarily exhaustive. No partial success token is issued.
///
/// # Panics
/// Can panic if a traversed type/index ID or resolved symbol is out of bounds in
/// the supplied arenas. Numeric bounds and arena provenance are caller obligations,
/// not checks performed by this entry point. Nullable-payload lookup can also
/// panic on a union containing null arms but no non-null arm in the type table.
pub fn validate_program(
    program: &MirProgram,
    context: &MirValidationContext<'_>,
) -> Result<(), Vec<MirValidationError>> {
    let mut validator = Validator {
        program,
        context,
        errors: Vec::new(),
        existing_type_index: std::cell::OnceCell::new(),
    };
    validator.validate_program();
    if validator.errors.is_empty() {
        Ok(())
    } else {
        Err(validator.errors)
    }
}

/// Check structural MIR and device-composition survivors using definition roles.
///
/// Equivalent to [`validate_program_with_device_roles_and_metadata`] with empty
/// explicit function metadata. `roles` maps source `DefId`s to device roles; an
/// empty map disables the survivor checks rather than inferring roles from MIR.
/// MIR and declaration metadata remain unchanged, and no proof token or persistent
/// role state is built. Type-query memoization and arena preconditions are the
/// same as for [`validate_program`].
///
/// # Errors
/// Returns structural errors followed by any [`crate::NUCLEUM_FRAGMENT_SURVIVED`]
/// errors for device-to-device calls or standalone fragment functions.
///
/// # Panics
/// Has the same panic conditions as [`validate_program`].
#[expect(
    clippy::implicit_hasher,
    reason = "FxHashMap is the crate-wide map type for device roles"
)]
pub fn validate_program_with_device_roles(
    program: &MirProgram,
    context: &MirValidationContext<'_>,
    roles: &FxHashMap<DefId, MirDeviceRole>,
) -> Result<(), Vec<MirValidationError>> {
    validate_program_with_device_roles_and_metadata(
        program,
        context,
        roles,
        &MirDeviceFunctionMetadataMap::default(),
    )
}

/// Check MIR with definition-based roles plus explicit per-function device facts.
///
/// `roles` uses source definition IDs; `metadata` uses this program's function IDs
/// and supplies roles even for source-less functions. Explicit facts override
/// source-derived roles. Empty maps do not infer roles from names or shader stage.
/// Neither MIR nor declaration metadata is rewritten; temporary device state is
/// discarded. Type queries have the same memo-cache effects as [`validate_program`].
///
/// Structural checking runs first, then the survivor scan runs even if structural
/// errors were found. The scan rejects direct device-to-device `Call`/`TryCall`
/// edges and standalone fragment functions. Host launch callers and kernel symbols
/// themselves are permitted; closures, value callees, and runtime intrinsics are
/// outside the survivor scan. This is not general target-capability validation.
///
/// # Errors
/// Returns structural errors followed by any [`crate::NUCLEUM_FRAGMENT_SURVIVED`]
/// errors. `Ok(())` means both checks accepted the supplied facts, not that the
/// maps exhaustively classify every function.
///
/// # Panics
/// Has the same panic conditions as [`validate_program`].
#[expect(
    clippy::implicit_hasher,
    reason = "FxHashMap is the crate-wide map type for device roles"
)]
pub fn validate_program_with_device_roles_and_metadata(
    program: &MirProgram,
    context: &MirValidationContext<'_>,
    roles: &FxHashMap<DefId, MirDeviceRole>,
    metadata: &MirDeviceFunctionMetadataMap,
) -> Result<(), Vec<MirValidationError>> {
    let mut errors = match validate_program(program, context) {
        Ok(()) => Vec::new(),
        Err(errors) => errors,
    };
    let mut device = MirDeviceContext::from_hir_roles_with_metadata(roles.clone(), metadata);
    device.attach_program_with_metadata(program, metadata);
    for function in &program.functions {
        if function.is_arena
            && function.shader_stage.is_none()
            && device.role_for_function(function) == Some(MirDeviceRole::Kernel)
        {
            errors.push(MirValidationError::with_issue(
                function.span,
                super::error::ARENA_FUNCTION_MODIFIER_INVALID,
                format!("arena MIR function f{} cannot be a kernel", function.id.0),
            ));
        }
    }
    errors.extend(reject_nucleum_fragment_survivors(program, &device));
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// State for one immutable program/context validation run.
/// Category modules append to one error list; they neither emit diagnostics nor
/// synthesize missing semantic types. The lifetime pair separates program and
/// context borrows while keeping every scope tied to the same run.
pub(crate) struct Validator<'a, 'ctx> {
    /// Program under examination; function IDs are interpreted within it.
    pub(crate) program: &'a MirProgram,
    /// Companion arenas and declaration facts, read-only throughout the walk.
    pub(crate) context: &'ctx MirValidationContext<'ctx>,
    /// Encounter-ordered failures; empty means no check has reported a failure.
    pub(crate) errors: Vec<MirValidationError>,
    /// Lazily built once per validation run: the context's type table is
    /// borrowed immutably for the whole walk, so the index never goes stale.
    pub(crate) existing_type_index: std::cell::OnceCell<crate::generic::ExistingTypeIndex>,
}

/// Declaration lookup for one function plus the current block's value products.
/// Declaration maps remain available after collision errors to support recovery;
/// their contents must not be mistaken for proof that declarations are unique.
pub(crate) struct FunctionScope<'prog, 'map> {
    /// Function whose parameter/local/temp/block namespaces are in use.
    pub(crate) function: &'prog MirFunction,
    /// Shared program-wide callee lookup, borrowed rather than cloned per scope.
    pub(crate) functions_by_id: &'map FxHashMap<MirFunctionId, &'prog MirFunction>,
    /// Parameter and declared-local slots in the shared local-ID namespace.
    pub(crate) locals: FxHashMap<MirLocalId, MirType>,
    /// Temporary storage slots, distinct from local and value IDs.
    pub(crate) temps: FxHashMap<MirTempId, MirType>,
    /// Declared block IDs used for successor membership tests.
    pub(crate) blocks: FxHashSet<MirBlockId>,
    /// Assignment products encountered so far in the current block. Cleared at
    /// each block boundary; this is not a cross-block SSA or dominance table.
    pub(crate) values: FxHashMap<MirValueId, MirType>,
}

/// Storage-order declaration scan, deliberately not a recursive body validator.
pub(crate) struct DuplicateFunctionFinder {
    /// IDs already encountered in this program.
    ids: FxHashSet<MirFunctionId>,
    /// Every repeated occurrence after the first, located at the repeated function.
    duplicates: Vec<(MirFunctionId, Span)>,
}

impl DuplicateFunctionFinder {
    /// Collect repeated function IDs and spans without visiting function bodies.
    /// Empty means all program-level function IDs were unique.
    pub(crate) fn find(program: &MirProgram) -> Vec<(MirFunctionId, Span)> {
        let mut finder = Self {
            ids: FxHashSet::default(),
            duplicates: Vec::new(),
        };
        finder.visit_program(program);
        finder.duplicates
    }
}

impl MirVisitor for DuplicateFunctionFinder {
    // Stop at the declaration: descending into bodies cannot discover another
    // program-level function and would add work unrelated to ID collisions.
    fn visit_function(&mut self, function: &MirFunction) {
        if !self.ids.insert(function.id) {
            self.duplicates.push((function.id, function.span));
        }
    }
}

/// Collected declarations and collision evidence before executable use checking.
/// Parameter locals and ordinary locals share slots but have separate duplicate
/// sets: one declaration in each set may describe the same slot if types agree.
pub(crate) struct FunctionShape {
    /// Shared parameter/local slot types; ordinary locals can overwrite entries.
    pub(crate) locals: FxHashMap<MirLocalId, MirType>,
    /// Temporary declarations; a repeated ID retains its last type.
    pub(crate) temps: FxHashMap<MirTempId, MirType>,
    /// Block declarations without storage-order assumptions.
    pub(crate) blocks: FxHashSet<MirBlockId>,
    /// Parameter slot IDs already seen; duplicate parameters do not overwrite.
    pub(crate) param_locals: FxHashSet<MirLocalId>,
    /// Ordinary local IDs already seen, separately from parameter slots.
    pub(crate) declared_locals: FxHashSet<MirLocalId>,
    /// Repeated parameter slots and the spans of their repeated declarations.
    pub(crate) duplicate_param_locals: Vec<(MirLocalId, Span)>,
    /// Repeated ordinary local declarations and their spans.
    pub(crate) duplicate_locals: Vec<(MirLocalId, Span)>,
    /// Local redeclarations whose semantic ID differs from the overwritten type.
    pub(crate) conflicting_locals: Vec<(MirLocalId, Span)>,
    /// Repeated temporary IDs and their declaration spans.
    pub(crate) duplicate_temps: Vec<(MirTempId, Span)>,
    /// Repeated block IDs and their declaration spans.
    pub(crate) duplicate_blocks: Vec<(MirBlockId, Span)>,
}

impl FunctionShape {
    /// Walk parameters, locals, temporaries, then block declarations in storage order.
    /// The block visitor stops before executable contents: this pass builds lookup
    /// facts and collision lists only, leaving diagnostics to `stmt`.
    pub(crate) fn collect(function: &MirFunction) -> Self {
        let mut shape = Self {
            locals: FxHashMap::default(),
            temps: FxHashMap::default(),
            blocks: FxHashSet::default(),
            param_locals: FxHashSet::default(),
            declared_locals: FxHashSet::default(),
            duplicate_param_locals: Vec::new(),
            duplicate_locals: Vec::new(),
            conflicting_locals: Vec::new(),
            duplicate_temps: Vec::new(),
            duplicate_blocks: Vec::new(),
        };
        shape.visit_function(function);
        shape
    }
}

impl MirVisitor for FunctionShape {
    /// Keep the first parameter declaration for a slot, recording repeats for reporting.
    /// A later ordinary local can describe that same slot, checked separately.
    fn visit_param(&mut self, param: &MirParam) {
        if !self.param_locals.insert(param.local) {
            self.duplicate_param_locals.push((param.local, param.span));
            return;
        }
        self.locals.insert(param.local, param.ty);
    }

    /// Retain the last local type for recovery, comparing semantic IDs only.
    /// Layout-only differences are not classified as conflicting declarations.
    fn visit_local(&mut self, local: &MirLocal) {
        if !self.declared_locals.insert(local.id) {
            self.duplicate_locals.push((local.id, local.span));
        }
        match self.locals.insert(local.id, local.ty) {
            Some(existing) if existing.semantic_id() != local.ty.semantic_id() => {
                self.conflicting_locals.push((local.id, local.span));
            }
            _ => {}
        }
    }

    /// Record repeats even when their types agree; temp IDs name unique slots.
    fn visit_temp(&mut self, temp: &MirTemp) {
        if self.temps.insert(temp.id, temp.ty).is_some() {
            self.duplicate_temps.push((temp.id, temp.span));
        }
    }

    /// Stop before statements: declaration collection must not publish values or
    /// perform use checks before all of the function's lookup maps are complete.
    fn visit_block(&mut self, block: &MirBlock) {
        if !self.blocks.insert(block.id) {
            self.duplicate_blocks.push((block.id, block.span));
        }
    }
}

/// Derive a direct function's callable slots, omitting implicit lane builtins.
/// All remaining MIR parameters are required; return/error types retain their
/// layout annotations, and `None` error type means no alternate exit.
pub(crate) fn signature_from_function(function: &MirFunction) -> MirFunctionSignature {
    MirFunctionSignature {
        params: function
            .params
            .iter()
            // The lane id is a launch builtin, not a call argument.
            .filter(|param| param.mode != crate::MirParamMode::Lane)
            .map(|param| MirParamSignature {
                ty: param.ty,
                optional: false,
            })
            .collect(),
        return_ty: function.return_ty,
        error_ty: function.error_ty,
    }
}

/// Translate a semantic callable signature without inventing layout annotations.
/// Parameter optionality and the optional alternate-exit type are preserved;
/// access-marker normalization, where needed, belongs to callee validation.
pub(crate) fn signature_from_func_sig(sig: &FuncSig) -> MirFunctionSignature {
    MirFunctionSignature {
        params: sig
            .params
            .iter()
            .map(|param| MirParamSignature {
                ty: MirType::semantic(param.ty),
                optional: param.optional,
            })
            .collect(),
        return_ty: MirType::semantic(sig.ret),
        error_ty: sig.err.map(MirType::semantic),
    }
}

/// Generic type witnesses shared across a call's arguments and destinations.
/// Shape witnesses are carried separately in `MirShapeBindings`.
pub(crate) type GenericTypeBindings = MirGenericBindings;
