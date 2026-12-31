//! Shared preparation and error boundary for host object and JIT emission.
//!
//! Normal callers supply `ValidatedMir` and the interner that owns its symbols. `prepare`
//! selects an explicit entry with `MirNames`, classifies statically reachable functions,
//! and copies aggregate, closure, handler-route and display metadata from the validation
//! context. A cloned type table holds any optional carriers inferred for those copies;
//! the validated program and its context are not changed or revalidated by this adapter.
//! Validation proves MIR well-formedness, not CLIF support, and the capability walk is not
//! a complete model of lowering's call discovery. Lowering can still return a named refusal.
//!
//! `lower` owns Cranelift instructions, host ISA configuration, runtime imports and shims.
//! Success returns relocatable bytes or a finalized executable image, never runs the program.
//! With no explicit entry, no MIR bodies are emitted, but entry shims still install default
//! display words and return zero. Reported capability and lowering failures become `ClifError`
//! without diagnostics or partial output; dependency panics are not caught. Neither route
//! launches tools or writes an artifact file. JIT compilation can write a Cranelift profiling
//! map on Unix when `PERF_BUILDID_DIR` is set, in addition to allocating executable memory.
//!
//! `emit_program` bypasses preparation for callers supplying all lowering inputs themselves;
//! it is not a substitute for MIR validation. `radix-mir-lower` and package MIR assembly own
//! upstream validation and identity coherence. Downstream, the module/package drivers render
//! errors, while `crates/faber/src/package/clif_build.rs` and `clif_jit.rs` own linking or launch.

use radix_lexer::Interner;
use radix_mir_core::names::MirNames;
use radix_mir_core::{MirProgram, MirType};
use radix_mir_validate::ValidatedMir;
use radix_types::vocabulary::{CapabilityGap, Lowerability};
use radix_types::{Type, TypeTable};

static NORMA_SYMBOLS: std::sync::OnceLock<std::collections::HashMap<String, String>> =
    std::sync::OnceLock::new();

pub(crate) fn install_norma_symbols(symbols: &[(&str, &str)]) -> Result<(), &'static str> {
    let mut registry = std::collections::HashMap::new();
    for &(symbol, signature) in symbols {
        if registry
            .insert(symbol.to_owned(), signature.to_owned())
            .is_some()
        {
            return Err("duplicate Norma symbol");
        }
    }
    let symbols = registry;
    if let Some(existing) = NORMA_SYMBOLS.get() {
        return if *existing == symbols {
            Ok(())
        } else {
            Err("Norma registry differs")
        };
    }
    NORMA_SYMBOLS
        .set(symbols)
        .map_err(|_| "Norma registry installation raced")
}

use crate::capability::{
    DeviceRoute, SLUG_CLIF_SUBSET, classify_clif_reachable, classify_clif_reachable_entries,
    classify_clif_reachable_for_object,
};
use crate::lower::{
    Decline, JitBundle, JitProgram, ProgramInput, StructMeta, lower_program, lower_program_jit,
    lower_program_jit_entries, lower_program_jit_value,
};

/// Owned relocatable object for the compiler process's host triple, not a linked executable.
///
/// Contains generated program/entry code and relocations for used runtime symbols. A later
/// link must provide the matching CLIF runtime and host toolchain libraries. Emission itself
/// does not persist the object or invoke that link. Even a program without an entry has an
/// object containing launch shims; it is not represented by an empty byte vector.
#[derive(Debug, Clone)]
pub struct ClifObject {
    /// Serialized native object bytes in the format selected by Cranelift for the host.
    /// The vector is an opaque binary artifact, not UTF-8 source or a portable MIR image.
    pub bytes: Vec<u8>,
}

/// A library object and the native ABI fingerprints of its exported functions.
#[derive(Debug, Clone)]
pub struct ClifLibraryObject {
    pub bytes: Vec<u8>,
    pub norma_signatures: Vec<(String, String)>,
}

/// Structured target refusal or dependency failure returned without emitting diagnostics.
///
/// A pre-pass refusal uses the first gap for `category` and `shape`; `detail` joins distinct
/// shape strings in first-occurrence order. Repeated gaps remain in the classifier's result
/// but appear only once here. A late lowering/Cranelift failure uses its own named
/// `clif_<construct>_not_yet` slug, or the subset category when it carries none, and
/// repeats its single description in `shape` and `detail`. There is no source span or full gap
/// list in this carrier; `shape` and `detail` are descriptions, not a machine-readable gap list.
/// Constructing this public struct directly does not enforce the emitter's field conventions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClifError {
    /// Human-readable summary for the driver; not a localized diagnostic or stable error code.
    pub message: String,
    /// First capability gap's slug, or the late decline's slug (default `clif-subset`).
    pub category: String,
    /// First capability gap's shape, or the single late-failure description.
    pub shape: String,
    /// Comma-separated distinct shapes in traversal order, or the late-failure description.
    /// This is display text, not a lossless encoding of the classifier's gap list.
    pub detail: String,
}

impl ClifError {
    /// Collapse a nonempty rejection into the driver's first-gap diagnostic fields.
    ///
    /// # Panics
    ///
    /// Panics for an empty slice. The classifier constructs `Rejected` only after finding
    /// at least one gap, so `prepare` supplies a nonempty slice.
    fn from_gaps(gaps: &[CapabilityGap]) -> Self {
        let first = gaps.first().expect("rejected carries a gap");
        let mut shapes: Vec<&str> = Vec::new();
        // Deduplicate descriptions, not gaps: different categories can name the same shape.
        // Keep the first gap separately so shortening the detail cannot change its category.
        for gap in gaps {
            if !shapes.contains(&gap.shape()) {
                shapes.push(gap.shape());
            }
        }
        let detail = shapes.join(", ");
        Self {
            message: format!("clif target declines: {}; gaps: {detail}", first.shape()),
            category: first.slug().to_owned(),
            shape: first.shape().to_owned(),
            detail,
        }
    }

    /// Wrap a late description in the decline's own named slug, or the subset category when the
    /// lowerer carried none.
    ///
    /// Dependency errors use this path too, so the subset slug alone does not imply
    /// unsupported MIR.
    fn late_decline(decline: &Decline) -> Self {
        let shape = decline.shape.as_str();
        Self {
            message: format!("clif target declines: {shape}; gaps: {shape}"),
            category: decline.slug.unwrap_or(SLUG_CLIF_SUBSET).to_owned(),
            shape: shape.to_owned(),
            detail: shape.to_owned(),
        }
    }
}

/// Lowering inputs derived once for both output routes, after capability classification.
///
/// The cloned table retains the original type IDs and may add optional types referenced
/// by `structs`. These extensions belong together and must outlive the lowering call;
/// they never replace the validated program's semantic arena. Function/definition IDs and
/// symbol handles still refer to the original program and caller-supplied interner.
struct Prepared {
    /// Selected MIR function ID, or no executable body (entry shims are still emitted).
    entry: Option<radix_mir_core::MirFunctionId>,
    /// Display words in true, false, none, tuple order.
    tokens: [String; 4],
    /// Original types plus any optional types needed by the copied metadata.
    table: TypeTable,
    /// Field/variant order, types, names, handlers and captured-closure environments.
    structs: StructMeta,
}

/// Select the entry, reject known reachable gaps, and copy coherent lowering metadata.
///
/// Classification precedes type-table extension so it inspects the validated input, not a
/// backend-adjusted approximation. An absent display-token entry uses the English defaults.
/// `device` admits bridge-backed device shapes for the JIT route; object preparation passes
/// `None` and keeps every device shape refused. Returns a first-gap `ClifError` on rejection,
/// before invoking Cranelift. The separate interner must own every symbol inspected by naming,
/// including names in unused functions. The helper trusts validation's metadata maps rather
/// than checking them again.
fn prepare(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    device: Option<&DeviceRoute>,
    object_runtime: bool,
    explicit_entry: Option<radix_mir_core::MirFunctionId>,
) -> Result<Prepared, ClifError> {
    let program = validated.program();
    let types = validated.validation().types.as_table();
    // Use explicit-entry selection, not the naming API's fallback to an arbitrary unit function:
    // a library with no synthetic entry must not execute one of its ordinary functions. A caller
    // that runs a chosen function (a test case) names it, and only what it reaches is classified.
    let entry = explicit_entry.or_else(|| {
        MirNames::new(program, types, interner)
            .explicit_entry_function()
            .map(|function| function.id)
    });
    let lowerability = if object_runtime {
        classify_clif_reachable_for_object(validated, entry, interner, device)
    } else {
        classify_clif_reachable(validated, entry, interner, device)
    };
    if let Lowerability::Rejected(gaps) = lowerability {
        return Err(ClifError::from_gaps(&gaps));
    }
    let tokens = match entry {
        Some(id) => display_tokens(validated, id),
        None => ["true", "false", "none", "tuple"].map(str::to_owned),
    };
    let (table, mut structs) = prepare_metadata(validated);
    exclude_uncapable_static_routes(validated, interner, device, object_runtime, &mut structs);
    Ok(Prepared {
        entry,
        tokens,
        table,
        structs,
    })
}

fn exclude_uncapable_static_routes(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    device: Option<&DeviceRoute>,
    object_runtime: bool,
    structs: &mut StructMeta,
) {
    for &handler_id in structs.handler_targets.values() {
        let lowerability = if object_runtime {
            classify_clif_reachable_for_object(validated, Some(handler_id), interner, device)
        } else {
            classify_clif_reachable(validated, Some(handler_id), interner, device)
        };
        if matches!(lowerability, Lowerability::Rejected(_)) {
            structs.excluded_static_routes.insert(handler_id);
        }
    }
}

fn prepare_metadata(validated: &ValidatedMir<'_>) -> (TypeTable, StructMeta) {
    let program = validated.program();
    let types = validated.validation().types.as_table();
    let validation = validated.validation();
    // Nullable declarations keep their plain semantic field type in the validation metadata.
    // Widen only the backend's copy, preserving existing IDs while allowing option allocation.
    let mut table = types.clone();
    // The route registry names source definitions, while CLIF dispatch needs program-local IDs.
    // Keep only unique, actually lowered handlers; unresolved/imported handlers fail closed.
    let handler_targets = validation
        .ad_routes
        .iter()
        .filter_map(|(route, source)| {
            let mut handlers = program
                .functions
                .iter()
                .filter(|function| function.source == Some(*source));
            let (Some(handler), None) = (handlers.next(), handlers.next()) else {
                return None;
            };
            Some((route.clone(), handler.id))
        })
        .collect();
    let mut structs = StructMeta {
        clif_bindings: Default::default(),
        conversion_faults: validation.conversion_faults.iter().copied().collect(),
        order: validation
            .struct_field_order
            .iter()
            .chain(validation.variant_field_order.iter())
            .map(|(def, order)| (*def, order.clone()))
            .collect(),
        fields: validation
            .struct_fields
            .iter()
            .chain(validation.variant_fields.iter())
            .map(|(def, fields)| (*def, fields.iter().map(|(n, t)| (*n, *t)).collect()))
            .collect(),
        names: validation
            .display_names
            .iter()
            .map(|(def, name)| (*def, name.clone()))
            .collect(),
        type_params: validation.struct_type_params.clone(),
        enum_type_params: validation.enum_type_params.clone(),
        json_keys: validation.json_struct_field_keys.clone(),
        enum_variants: validation
            .enum_variants
            .iter()
            .map(|(def, variants)| (*def, variants.clone()))
            .collect(),
        optional_params: handroll::FxHashMap::default(),
        // Native direct calls implement local routes; unresolved entries remain fail-closed.
        handler_targets,
        handler_routes: validation.ad_routes.keys().cloned().collect(),
        excluded_static_routes: handroll::FxHashSet::default(),
        environments: validation
            .closure_environments
            .iter()
            .map(|(id, environment)| (*id, environment.clone()))
            .collect(),
    };
    // Only replace a unique lowered definition whose native symbol is present
    // in the installed archive. Generic specializations sharing a source ID
    // retain their local bodies.
    if let Some(symbols) = NORMA_SYMBOLS.get() {
        let mut counts = std::collections::HashMap::new();
        for function in &program.functions {
            if let Some(source) = function.source {
                *counts.entry(source).or_insert(0usize) += 1;
            }
        }
        for function in &program.functions {
            let Some(source) = function.source else {
                continue;
            };
            if counts.get(&source) != Some(&1) {
                continue;
            }
            if let Some(symbol) = validation.norma_symbols.get(&source)
                && let Some(signature) = symbols.get(symbol)
            {
                structs.clif_bindings.insert(
                    function.id,
                    crate::ClifBinding::Archive {
                        symbol: symbol.clone(),
                        signature: signature.clone(),
                    },
                );
            }
        }
    }
    for (def, names) in &validation.nullable_struct_fields {
        // This adapter only adjusts fields present in the copied metadata; it does not repair
        // missing records or synthesize layouts from nullable-field names.
        let Some(fields) = structs.fields.get_mut(def) else {
            continue;
        };
        for name in names {
            if let Some(field) = fields.get_mut(name) {
                *field = optional_of(&mut table, *field);
            }
        }
    }
    structs.optional_params = optional_params(program, &mut table);
    (table, structs)
}

/// Emit separately linked functions identified by export bindings.
pub fn emit_library_object(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    exports: &[(radix_mir_core::MirFunctionId, String)],
    imports: &[(radix_mir_core::MirFunctionId, String)],
    target: &str,
) -> Result<ClifLibraryObject, ClifError> {
    for (id, _) in exports {
        if let Lowerability::Rejected(gaps) =
            classify_clif_reachable_for_object(validated, Some(*id), interner, None)
        {
            return Err(ClifError::from_gaps(&gaps));
        }
    }
    let (types, mut structs) = prepare_metadata(validated);
    for (id, symbol) in imports {
        structs
            .clif_bindings
            .insert(*id, crate::ClifBinding::Import(symbol.clone()));
    }
    for (id, symbol) in exports {
        structs
            .clif_bindings
            .insert(*id, crate::ClifBinding::Export(symbol.clone()));
    }
    let input = ProgramInput {
        structs: &structs,
        program: validated.program(),
        types: &types,
        interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    crate::lower::lower_library_for_target(&input, Some(target))
        .map(|(bytes, norma_signatures)| ClifLibraryObject {
            bytes,
            norma_signatures,
        })
        .map_err(|decline| ClifError::late_decline(&decline))
}

/// Emit a host-native relocatable object from validated MIR and its matching interner.
///
/// `MirNames` selects an unreferenced synthetic function with no source definition, name or
/// parameters. Unit-returning candidates take precedence over integer-status candidates;
/// the greatest function ID wins within either group. This does not fall back to an ordinary
/// named function. The interner must own symbols throughout the program, not just the entry.
/// An in-range symbol from a different interner can silently resolve to unrelated text.
/// Entry selection relies on upstream MIR lowering to provide an ordinary, non-generator
/// entry without an alternate exit or closure environment; the naming rule does not check
/// those ABI restrictions.
///
/// Classifies statically reachable functions, then lowers with copied validation metadata.
/// The entry's display tokens configure the runtime for the whole program; missing tokens
/// use English defaults. No entry yields no MIR bodies, but still produces the arena-taking
/// `faber_clif_incipit` and C `main` shims. These shims install display words even with no body;
/// the entry-less object therefore still needs the runtime at link time.
///
/// Under that entry convention, the shim returns zero for a unit entry or no entry, and the
/// low 32 bits of an integer entry's result otherwise. Success means object emission completed,
/// not that the runtime has been linked or the program executed. The token and interner are
/// borrowed without mutation; bytes are returned without filesystem I/O. There is no cross-target
/// parameter: code uses the compiler process's host ISA, speed optimization and
/// position-independent mode.
///
/// # Errors
///
/// Returns [`ClifError`] for known capability gaps before emission, or for a late unsupported
/// shape, host-ISA/configuration error, Cranelift definition error or object serialization
/// failure. Pre-pass errors retain the first gap's category and all distinct shape texts;
/// late failures use the subset category even for dependency errors.
///
/// # Panics
///
/// An out-of-range symbol panics during interner lookup. The validation token does not
/// establish that a separately supplied interner is the matching one. Cranelift panics are
/// not caught; the result channel covers reported failures, not dependency invariant failures.
pub fn emit_object(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
) -> Result<ClifObject, ClifError> {
    let prepared = prepare(validated, interner, None, true, None)?;
    emit_program(
        validated.program(),
        &prepared.table,
        interner,
        prepared.entry,
        prepared.tokens,
        &prepared.structs,
    )
}

/// [`emit_object`] with an embedder route, as [`emit_jit_with_device`] is to [`emit_jit`].
///
/// A route admits the host-tensor shapes the tensor ABI serves: dense tensor
/// values, shared-storage transpose views, tensor collection operations and the
/// elementwise add, subtract, multiply and matrix product lowerings. An empty
/// [`DeviceRoute`] keeps every kernel dispatch refused by name while the runtime
/// archive serves the supported tensor entries the object imports, so a
/// kernel-free tensor program links and runs against `runtime/clif` alone.
/// Everything else about [`emit_object`] applies unchanged, including the C `main` shim and
/// the object-return convention.
///
/// # Errors
///
/// As [`emit_object`]; a kernel the route did not take stays a named policy
/// refusal, and an unsupported tensor shape keeps its subset refusal.
pub fn emit_object_with_device(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    device: &crate::capability::DeviceRoute,
) -> Result<ClifObject, ClifError> {
    emit_object_with_cli_help(validated, interner, device, None)
}

/// [`emit_object_with_device`] for a program that has a generated `--help` text.
///
/// With `Some(text)` the object's `faber_clif_incipit` first asks the runtime to print `text`
/// (no trailing newline) when the process arguments request help, and then returns status zero
/// without running the entry or touching a device session. The caller renders the text from the
/// program's CLI declaration; nothing here parses or checks it. `None` is exactly
/// [`emit_object_with_device`].
///
/// # Errors
///
/// As [`emit_object_with_device`].
pub fn emit_object_with_cli_help(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    device: &crate::capability::DeviceRoute,
    cli_help: Option<String>,
) -> Result<ClifObject, ClifError> {
    let prepared = prepare(validated, interner, Some(device), true, None)?;
    emit_program_with_cli_help(
        validated.program(),
        &prepared.table,
        interner,
        prepared.entry,
        prepared.tokens,
        &prepared.structs,
        Some(device),
        cli_help,
    )
}

/// Compile validated MIR into finalized executable memory without running the program.
///
/// Requires the same coherent interner as [`emit_object`] and shares its entry selection,
/// capability pre-pass and metadata preparation. The JIT uses non-position-independent host
/// code and omits the C `main` shim; the returned [`JitProgram`] exposes the arena-taking program
/// entry via [`JitProgram::incipit`]. It retains the generated code and data, not borrows of the
/// input MIR, interner or metadata. Keep the image alive while it can run, and let the matching
/// runtime establish the arena and execution state before calling that entry. Emission itself
/// does not install runtime state or establish isolation between programs.
///
/// `runtime` supplies `(exact symbol name, host C function address)` pairs for every runtime
/// import the generated program uses. An empty table is not sufficient even for an entry-less
/// image, whose shim imports display-token setup. The JIT also registers its own libc/libm
/// helpers before adding this table. Duplicate names use the last supplied address, and runtime
/// entries can override those helpers. Runtime address validity and signature compatibility are
/// not verified: callers must supply the matching ABI implementations and keep them callable
/// for the image's life. The table itself is only borrowed for emission; the provider code must
/// remain available afterward. No generated program code is invoked and no external linker is
/// launched. Cranelift may append a profiling map on Unix when `PERF_BUILDID_DIR` is set; no
/// object artifact is written.
///
/// # Errors
///
/// Returns [`ClifError`] for the shared pre-pass gaps, late unsupported shapes or Cranelift
/// construction/finalization failures. A missing named import is a late subset-category
/// refusal before finalization, rather than a deferred lookup during execution. That check
/// covers named function imports declared by lowering, not every compiler-generated libcall;
/// Cranelift's platform symbol lookup remains enabled for those relocation targets.
///
/// # Panics
///
/// As with [`emit_object`], out-of-range symbols panic if the supplied interner does not match.
/// Cranelift can also panic on unresolved relocation targets outside the checked declarations,
/// or if its enabled profiling map cannot be opened. These dependency panics are not caught.
pub fn emit_jit(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    runtime: &[(&str, *const u8)],
) -> Result<JitProgram, ClifError> {
    emit_jit_inner(validated, interner, runtime, None, None)
}

/// [`emit_jit`] with an embedder-installed device-session route.
///
/// `device` lists the functions the embedder's kernel dispatcher serves; their calls lower
/// to the [`crate::abi::device`] bridge symbols and their bodies are neither classified nor
/// emitted, and dense tensor host values, the tensor collection operations, shape checks
/// and extent reads become admissible. The runtime table must then also carry the bridge
/// symbols the lowered program declares; the JIT completeness check enforces that by name
/// before finalization. Everything else about [`emit_jit`] applies unchanged.
///
/// # Errors
///
/// As [`emit_jit`]; a shape-check descriptor with field-axis expressions declines by name.
pub fn emit_jit_with_device(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    runtime: &[(&str, *const u8)],
    device: &DeviceRoute,
) -> Result<JitProgram, ClifError> {
    emit_jit_inner(validated, interner, runtime, Some(device), None)
}

/// [`emit_jit`] (or [`emit_jit_with_device`] when `device` is given) with `function` as the entry
/// instead of the program's synthetic entry.
///
/// `function` must be parameterless with the program-entry return convention (unit or integer
/// status). Only what it reaches is classified and lowered, so a refusal names a shape that
/// function can actually execute; the rest of the program is not examined. This is how a test
/// case runs: each case is one image entered at its own body.
///
/// # Errors
///
/// As [`emit_jit`]; a function that is missing or takes parameters declines by name.
pub fn emit_jit_function(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    runtime: &[(&str, *const u8)],
    device: Option<&DeviceRoute>,
    function: radix_mir_core::MirFunctionId,
) -> Result<JitProgram, ClifError> {
    emit_jit_inner(validated, interner, runtime, device, Some(function))
}

/// Compile multiple parameterless MIR entrypoints into a single finalized [`JitBundle`].
///
/// Every helper function reached by multiple entrypoints is classified, lowered, and JIT-compiled
/// once; each entry receives its own `(arena) -> i32` shim installing that entry's display tokens.
/// Shared helpers that render typed tuples read the active runtime tuple word (via
/// `__faber_clif_v1_text_tuple_prefix`) after the shim installs tokens, so per-entry
/// vocabularies stay honored even when the helper graph is compiled only once.
///
/// # Errors
///
/// As [`emit_jit_function`]; declines if any function reachable from `functions` has a capability
/// gap, is missing, takes parameters, or declines during lowering/finalization.
pub fn emit_jit_functions(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    runtime: &[(&str, *const u8)],
    device: Option<&DeviceRoute>,
    functions: &[radix_mir_core::MirFunctionId],
) -> Result<JitBundle, ClifError> {
    if let Lowerability::Rejected(gaps) =
        classify_clif_reachable_entries(validated, functions, interner, device)
    {
        return Err(ClifError::from_gaps(&gaps));
    }
    let (table, mut structs) = prepare_metadata(validated);
    exclude_uncapable_static_routes(validated, interner, device, false, &mut structs);
    let entries: Vec<(radix_mir_core::MirFunctionId, [String; 4])> = functions
        .iter()
        .copied()
        .map(|id| (id, display_tokens(validated, id)))
        .collect();
    // Shared helpers no longer bake display tokens at lower time; these defaults only fill the
    // `ProgramInput` slot that single-entry shims still read when this path is not used.
    let default_tokens = entries.first().map_or_else(
        || ["true", "false", "none", "tuple"].map(str::to_owned),
        |(_, t)| t.clone(),
    );
    let input = ProgramInput {
        structs: &structs,
        program: validated.program(),
        types: &table,
        interner,
        entry: None,
        tokens: default_tokens,
        cli_help: None,
        device,
    };
    lower_program_jit_entries(&input, runtime, &entries)
        .map_err(|decline| ClifError::late_decline(&decline))
}

/// Shared JIT emission over an optional device route; see the public entries above.
fn emit_jit_inner(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    runtime: &[(&str, *const u8)],
    device: Option<&DeviceRoute>,
    entry_override: Option<radix_mir_core::MirFunctionId>,
) -> Result<JitProgram, ClifError> {
    let prepared = prepare(validated, interner, device, false, entry_override)?;
    // Lowering consumes borrowed metadata synchronously; the finished image owns its emitted
    // code and data, so these preparation-owned types and strings need not escape this call.
    let input = ProgramInput {
        structs: &prepared.structs,
        program: validated.program(),
        types: &prepared.table,
        interner,
        entry: prepared.entry,
        tokens: prepared.tokens.clone(),
        cli_help: None,
        device,
    };
    lower_program_jit(&input, runtime).map_err(|decline| ClifError::late_decline(&decline))
}

/// The late-decline shape of a value entry that returns no value (a unit result).
pub const NO_VALUE_SHAPE: &str = "value entry returns no value";

/// Emit an in-process image whose entry is the zero-parameter function `function`, exported as a
/// value shim ([`JitProgram::value_entry`]) that hands back the function's result as a tagged
/// runtime cell instead of a process status.
///
/// This is the build-time evaluation route: the function is an ordinary MIR function, not a
/// program entry, and need not be unreferenced or unit-returning. Capability classification
/// starts from `function`, so a shape the JIT does not support declines by name exactly as for
/// [`emit_jit`]. The image never runs here; the caller owns runtime setup, the root arena and
/// reading the result before the arena is released. Everything else about [`emit_jit`] applies.
///
/// # Errors
///
/// As [`emit_jit`]; additionally a function that returns no value or can fail declines.
///
/// # Panics
///
/// As [`emit_jit`].
pub fn emit_jit_value(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    runtime: &[(&str, *const u8)],
    function: radix_mir_core::MirFunctionId,
) -> Result<JitProgram, ClifError> {
    let prepared = prepare(validated, interner, None, false, Some(function))?;
    let input = ProgramInput {
        structs: &prepared.structs,
        program: validated.program(),
        types: &prepared.table,
        interner,
        entry: prepared.entry,
        tokens: prepared.tokens.clone(),
        cli_help: None,
        device: None,
    };
    lower_program_jit_value(&input, runtime).map_err(|decline| ClifError::late_decline(&decline))
}

/// Give `ty` an optional representation in the lowering-owned table when needed.
///
/// Alias/reference wrappers are peeled for the new option's inner type. If that inner type
/// already admits none, retain the original `MirType` (including any layout handle);
/// otherwise return a semantic-only option type allocated or reused by the cloned table.
/// Dropping the old layout on widening avoids claiming that a plain field's physical layout
/// also describes its option carrier. The input type ID and terminating wrappers are trusted.
fn optional_of(table: &mut TypeTable, ty: MirType) -> MirType {
    let mut inner = ty.semantic_id();
    while let Type::Alias(_, next) | Type::Ref(_, next) = table.get(inner) {
        inner = *next;
    }
    if admits_none(table, inner) {
        return ty;
    }
    MirType::semantic(table.option(inner))
}

/// Recognize explicit option/none/unknown types and unions containing one, through aliases.
///
/// This is a representation test, not flow analysis: unknown slots can receive none even
/// though they do not establish a usable concrete runtime value. Unlike `optional_of`, this
/// predicate does not peel reference wrappers; only the explicitly matched forms count.
/// Type IDs and terminating alias/union traversal are caller preconditions.
fn admits_none(table: &TypeTable, ty: radix_types::TypeId) -> bool {
    match table.get(ty) {
        Type::Alias(_, inner) => admits_none(table, *inner),
        Type::Option(_)
        | Type::Primitive(radix_types::Primitive::None | radix_types::Primitive::Unknown) => true,
        Type::Union(members) => members.iter().any(|member| admits_none(table, *member)),
        _ => false,
    }
}

/// Infer optional parameter carriers from none-like operands at statically resolved calls.
///
/// Scans all functions and blocks, not only the entry's reachable set. Direct function IDs
/// and source definitions with exactly one body are resolved; ambiguous definitions and
/// indirect calls are skipped. Only literal nil and unprojected none-admitting local/temp
/// operands count, not arbitrary value IDs. This uses declared storage types rather than
/// proving that a particular call actually passes none.
///
/// The result is keyed by program-scoped callee ID and zero-based parameter index; absence
/// means no widening was inferred, not proof that an argument is always present. Only pairs
/// whose parameter type changes are stored. Adds optional types to `table` without changing
/// MIR. Lowering passes and holds each such parameter as its optional box; an ordinary read
/// unwraps it and option operations read the box. Thus an unreachable call can still make a
/// reachable callee's parameter boxed; this is not reachability-sensitive omission analysis.
/// An omitted argument staged as `%t = const nil` in a plain-typed temp counts as none-like.
fn optional_params(
    program: &MirProgram,
    table: &mut TypeTable,
) -> handroll::FxHashMap<(radix_mir_core::MirFunctionId, usize), MirType> {
    use radix_mir_core::{
        MirCallee, MirConstant, MirOperand, MirPlaceBase, MirStatementKind, MirTerminatorKind,
    };
    let mut found = handroll::FxHashMap::default();
    for function in &program.functions {
        let locals: handroll::FxHashMap<_, _> = function
            .locals
            .iter()
            .map(|local| (local.id, local.ty))
            .collect();
        let temps: handroll::FxHashMap<_, _> = function
            .temps
            .iter()
            .map(|temp| (temp.id, temp.ty))
            .collect();
        // EDGE: an omitted bare-optional argument is staged as `%t = const nil` in a temp typed
        // by the parameter's plain type, so the slot's declared type alone does not show it.
        let mut nil_locals = handroll::FxHashSet::default();
        let mut nil_temps = handroll::FxHashSet::default();
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Assign { place, value } = &statement.kind
                    && place.projections.is_empty()
                    && matches!(
                        value.kind,
                        radix_mir_core::MirValueKind::Operand(MirOperand::Constant(
                            MirConstant::Nil
                        ))
                    )
                {
                    match place.base {
                        MirPlaceBase::Local(id) => nil_locals.insert(id),
                        MirPlaceBase::Temp(id) => nil_temps.insert(id),
                    };
                }
            }
        }
        // These are declared slot types, not the last assigned values: an option-typed slot
        // counts even if this particular path happens to contain a present value.
        let none_like = |table: &TypeTable, operand: &MirOperand| match operand {
            MirOperand::Constant(MirConstant::Nil) => true,
            MirOperand::Place(place) if place.projections.is_empty() => {
                let (staged, ty) = match place.base {
                    MirPlaceBase::Local(id) => (nil_locals.contains(&id), locals.get(&id)),
                    MirPlaceBase::Temp(id) => (nil_temps.contains(&id), temps.get(&id)),
                };
                staged || ty.is_some_and(|ty| admits_none(table, ty.semantic_id()))
            }
            MirOperand::Temp(id) => {
                nil_temps.contains(id)
                    || temps
                        .get(id)
                        .is_some_and(|ty| admits_none(table, ty.semantic_id()))
            }
            _ => false,
        };
        let mut calls: Vec<(radix_mir_core::MirFunctionId, &[MirOperand])> = Vec::new();
        // A source definition can name several specialized bodies. Without one unique
        // candidate, attributing omitted arguments to a particular signature would guess.
        let resolve = |callee: &MirCallee| match callee {
            MirCallee::Function(id) => Some(*id),
            MirCallee::Definition { source, .. } => {
                let mut matches = program
                    .functions
                    .iter()
                    .filter(|candidate| candidate.source == Some(*source));
                match (matches.next(), matches.next()) {
                    (Some(only), None) => Some(only.id),
                    _ => None,
                }
            }
            _ => None,
        };
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Call { callee, args, .. } = &statement.kind
                    && let Some(id) = resolve(callee)
                {
                    calls.push((id, args));
                }
            }
            // Failable calls live in terminators, not statements. Both call forms can pass
            // an omitted argument, regardless of which continuation will run afterward.
            if let MirTerminatorKind::TryCall { callee, args, .. } = &block.terminator.kind
                && let Some(id) = resolve(callee)
            {
                calls.push((id, args));
            }
        }
        for (id, args) in calls {
            let Some(target) = program
                .functions
                .iter()
                .find(|candidate| candidate.id == id)
            else {
                continue;
            };
            for (index, arg) in args.iter().enumerate() {
                let Some(param) = target.params.get(index) else {
                    continue;
                };
                if none_like(table, arg) && !found.contains_key(&(id, index)) {
                    let optional = optional_of(table, param.ty);
                    // A map entry is also a lowering refusal flag. Already-optional parameters
                    // need no widening and must not be flagged merely for accepting nil.
                    if optional != param.ty {
                        found.insert((id, index), optional);
                    }
                }
            }
        }
    }
    found
}

/// Copy the entry's display words in true/false/none/tuple order, defaulting if absent.
///
/// The selected entry alone supplies this program-wide runtime setting; per-function words
/// are not installed when individual function bodies are entered. An existing token set is
/// copied verbatim, including any empty strings; only an absent set triggers the defaults.
fn display_tokens(
    validated: &ValidatedMir<'_>,
    entry: radix_mir_core::MirFunctionId,
) -> [String; 4] {
    let table = &validated.validation().display_tokens;
    match table.for_function(entry) {
        Some(tokens) => [
            tokens.true_.clone(),
            tokens.false_.clone(),
            tokens.none.clone(),
            tokens.tuple.clone(),
        ],
        None => ["true", "false", "none", "tuple"].map(str::to_owned),
    }
}

/// Emit an object from caller-prepared MIR, arenas and lowering metadata.
///
/// This low-level fixture boundary does not validate, classify capabilities, infer an entry
/// or derive metadata. Callers must provide well-formed MIR already checked against the CLIF
/// subset, a matching type table/interner, and `StructMeta` whose definition/symbol/type IDs
/// belong to those inputs. Empty metadata is suitable only when the program needs none of
/// its facts. Prefer [`emit_object`] for validated compiler output.
///
/// `entry` selects the program-scoped function ID to lower and must name a parameterless,
/// non-generator function without an alternate exit or captured environment, using the
/// program-entry return convention (unit or integer status). The shim supplies only an arena
/// pointer; it does not validate the full entry ABI. `None` omits MIR bodies but still emits
/// runtime-dependent entry shims returning zero, not an empty object. Callees and closure
/// bodies are emitted on demand from the selected entry rather than in program-vector order.
///
/// `tokens` is ordered true, false, none, tuple. Strings, including empty ones, are used
/// verbatim with no locale lookup or implicit defaults here. The incipit installs them before
/// entering any MIR body. Returns owned object bytes without writing files, linking or
/// executing program code; unit/no-entry yields status zero, integer status uses its low
/// 32 bits. This route uses the host ISA and position-independent code, as [`emit_object`] does.
///
/// # Errors
///
/// Returns [`ClifError`] with the subset category for named lowering refusals (including
/// missing entries/callees or required metadata), Cranelift errors and object-emission
/// failures. Success does not replace MIR validation or prove the later host link succeeds.
///
/// # Panics
///
/// This is not a checked boundary for arbitrary MIR. Out-of-range type IDs or symbols can
/// panic in arena lookup; callers must establish the coherence normally carried by
/// `ValidatedMir` and its matching interner. Alias/reference traversals must terminate.
/// Cranelift invariant panics are not caught by the `ClifError` adapter.
pub fn emit_program(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    entry: Option<radix_mir_core::MirFunctionId>,
    tokens: [String; 4],
    structs: &StructMeta,
) -> Result<ClifObject, ClifError> {
    emit_program_with_device(program, types, interner, entry, tokens, structs, None)
}

/// [`emit_program`] with an optional embedder device route; see [`emit_object_with_device`].
///
/// # Errors
///
/// As [`emit_program`]: a named late lowering refusal returns the subset
/// category, and host-ISA or object-serialization failures return their
/// Cranelift error.
pub fn emit_program_with_device(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    entry: Option<radix_mir_core::MirFunctionId>,
    tokens: [String; 4],
    structs: &StructMeta,
    device: Option<&crate::capability::DeviceRoute>,
) -> Result<ClifObject, ClifError> {
    emit_program_with_cli_help(
        program, types, interner, entry, tokens, structs, device, None,
    )
}

/// [`emit_program_with_device`] with the program's generated `--help` text; see
/// [`emit_object_with_cli_help`].
///
/// # Errors
///
/// As [`emit_program_with_device`].
#[allow(clippy::too_many_arguments)]
pub fn emit_program_with_cli_help(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    entry: Option<radix_mir_core::MirFunctionId>,
    tokens: [String; 4],
    structs: &StructMeta,
    device: Option<&crate::capability::DeviceRoute>,
    cli_help: Option<String>,
) -> Result<ClifObject, ClifError> {
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry,
        tokens,
        cli_help,
        device,
    };
    lower_program(&input)
        .map(|bytes| ClifObject { bytes })
        .map_err(|decline| ClifError::late_decline(&decline))
}

#[cfg(test)]
mod tests {
    use super::{ClifError, admits_none, optional_of};
    use crate::lower::decline_not_yet;
    use radix_mir_core::MirType;
    use radix_types::{Primitive, Type, TypeTable};

    /// A named late decline keeps its construct slug; `Decline::new` uses the subset fallback.
    #[test]
    fn late_decline_uses_the_named_slug_or_the_subset_fallback() {
        let named = decline_not_yet!("sized_numeric", "sized numeric value");
        let error = ClifError::late_decline(&named);
        assert_eq!(error.category, "clif_sized_numeric_not_yet");
        assert_eq!(error.shape, "sized numeric value");

        let unnamed = crate::lower::Decline::new("late failure");
        let error = ClifError::late_decline(&unnamed);
        assert_eq!(error.category, crate::capability::SLUG_CLIF_SUBSET);
    }

    /// Pin semantic type widening and reuse, without asserting native layout or execution.
    #[test]
    fn a_plain_type_becomes_optional_and_an_optional_stays_itself() {
        let mut table = TypeTable::new();
        let text = table.primitive(Primitive::String);
        let plain = MirType::semantic(text);
        let optional = optional_of(&mut table, plain);
        assert_ne!(optional, plain);
        assert!(matches!(table.get(optional.semantic_id()), Type::Option(inner) if *inner == text));
        assert!(admits_none(&table, optional.semantic_id()));
        assert_eq!(optional_of(&mut table, optional), optional);
    }

    /// Distinguish a bare integer from none and from a union with a none member.
    #[test]
    fn none_and_unions_with_none_admit_none() {
        let mut table = TypeTable::new();
        let nihil = table.primitive(Primitive::None);
        let number = table.primitive(Primitive::Int);
        assert!(admits_none(&table, nihil));
        assert!(!admits_none(&table, number));
        let union = table.intern(Type::Union(vec![number, nihil]));
        assert!(admits_none(&table, union));
    }
}
