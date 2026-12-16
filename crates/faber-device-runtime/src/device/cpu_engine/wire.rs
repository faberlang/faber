//! Serialization and admission of worker-owned CPU execution images.
//!
//! `CpuImage::export_portable` captures device-form MIR, its type/symbol arenas,
//! validation side tables and CPU entry metadata. This is not FMIR or a source
//! compiler: `cpu_engine` builds the image and executes admitted entries. Local
//! cache tokens, active launch ordering and prepared runner indexes are not
//! serialized. Hash-backed tables are sorted so insertion order does not alter
//! exported bytes; ordered field/parameter vectors retain their semantic order.
//!
//! Import checks an envelope version, package version, exact executable SHA-256
//! and payload digest before reconstructing arenas and validating MIR. It then
//! cross-checks reflected kernels, aliases, support entries and lane-write maps
//! against that program. Only after these checks does it allocate a process-local
//! image ID and detach the validated program for workers. "Portable" here means
//! independent of the coordinator's token registry, not cross-build compatibility.
//! Digests detect mismatches/corruption; they do not authenticate the sender.
//!
//! Failures return `String`s rather than diagnostics or partial images. The first
//! executable-identity request reads the running executable and caches success or
//! failure for the process lifetime. Export also uses the master's worker-copy
//! mutex; import creates fresh launch-order state. No source files are consulted,
//! no artifact files are written and no processes or kernels are launched.

// The interpreted lane path of the CPU engine is retired (the native executor is the only
// launch path), and the cluster client ran the host program on the interpreter; their scaffolding
// is unreachable until it is deleted.
#![allow(dead_code)]

use super::super::element::ScalarKind;
use super::{
    Arc, BTreeMap, BTreeSet, CpuImage, CpuKernel, CpuLanePlan, CpuOutput, CpuParam, DefId,
    ElementKind, Interner, LaneWriteMap, LaunchOrder, MirFunctionId, MirKernelBuiltinInput,
    MirKernelResourceAccess, MirStructLayout, Mutex, NEXT_IMAGE_ID, OnceLock, Ordering, Primitive,
    Type, TypeTable, ValidatedMir, grid_reduce_combine_entry, scan_apply_entry, scan_carries_entry,
    tensor_rank,
};
use handroll::{FxHashMap, FxHashSet};
use radix::module::lexer::Symbol;
use radix_mir::abi::LaneWriteSelector;
use radix_mir::{MirInterner, MirProgram, MirType, MirValidationContext};
use radix_types::{TypeId, TypeTableSnapshot};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Schema revision checked before payload decoding; independent of package version.
const VERSION: u32 = 2;
/// Envelope discriminator separating CPU images from other postcard payloads.
const MAGIC: &str = "faber-cpu-image";

/// Admission envelope. `digest` covers only `payload`, while `build` binds it
/// to the running executable. Neither hash is a signature or authorization check.
#[derive(Serialize, Deserialize)]
struct Envelope {
    magic: String,
    version: u32,
    toolchain: String,
    build: String,
    digest: String,
    payload: Vec<u8>,
}

/// Self-contained arena snapshot plus CPU-specific reflection. All IDs and
/// symbols refer to these serialized arenas; no coordinator registry is needed.
#[derive(Serialize, Deserialize)]
struct Payload {
    program: MirProgram,
    types: TypeTableSnapshot,
    interner: Vec<String>,
    validation: ValidationWire,
    kernels: BTreeMap<String, KernelWire>,
    aliases: BTreeMap<String, String>,
    combine_entries: BTreeSet<String>,
    refused: BTreeMap<String, String>,
}

/// SHA-256 of the running executable, shared by worker admission and CPU image checks.
///
/// Reads the executable on first use and caches the entire result, including
/// errors. Later calls do not re-read a replaced binary. This is build identity,
/// not a hash of source, target features alone, or serialized program contents.
///
/// # Errors
/// Returns the cached error if the executable path cannot be found or read.
pub fn executable_digest() -> Result<[u8; 32], String> {
    static IDENTITY: OnceLock<Result<[u8; 32], String>> = OnceLock::new();
    IDENTITY
        .get_or_init(|| {
            let path = std::env::current_exe().map_err(|error| error.to_string())?;
            let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
            Ok(handroll::sha256(&bytes))
        })
        .clone()
}

/// Envelope spelling of the executable hash: algorithm tag and lowercase hex.
fn build_identity() -> Result<String, String> {
    let digest = executable_digest()?;
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(&mut hex, "{byte:02x}").ok();
    }
    Ok(format!("sha256:{hex}"))
}

/// Encode a postcard value, retaining a CPU-image context in serializer errors.
fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, String> {
    postcard::to_allocvec(value).map_err(|error| format!("cpu image encoding: {error}"))
}

/// Decode exactly one postcard value. Rejecting a suffix prevents an accepted
/// prefix from silently hiding a second payload or bytes from another format.
fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    let (value, tail) =
        postcard::take_from_bytes(bytes).map_err(|error| format!("cpu image decoding: {error}"))?;
    if !tail.is_empty() {
        return Err("cpu image has trailing bytes".to_owned());
    }
    Ok(value)
}

/// Check arena-local handles before MIR validation or layout queries can dereference them.
/// Type-table snapshots validate their own child references during reconstruction; this pass
/// covers handles carried separately by MIR and its restored validation metadata.
struct ArenaPreflight<'a> {
    types: &'a TypeTable,
    layouts: &'a radix_mir::MirLayoutTable,
    interner: &'a Interner,
    error: Option<String>,
}

impl<'a> ArenaPreflight<'a> {
    fn new(context: &'a MirValidationContext<'_>) -> Result<Self, String> {
        let interner = context
            .interner
            .as_interner()
            .ok_or_else(|| "cpu image validation interner is missing".to_owned())?;
        Ok(Self {
            types: context.types.as_table(),
            layouts: &context.layouts,
            interner,
            error: None,
        })
    }

    fn record(&mut self, result: Result<(), String>) {
        if self.error.is_none() {
            self.error = result.err();
        }
    }

    fn check_type(&self, ty: radix_mir::MirType, where_: &str) -> Result<(), String> {
        let semantic = ty.semantic_id();
        if semantic.0 as usize >= self.types.type_count() {
            return Err(format!("{where_} has out-of-range TypeId {}", semantic.0));
        }
        if let Some(layout) = ty.layout_id()
            && self.layouts.layout(layout).is_none()
        {
            return Err(format!(
                "{where_} has out-of-range MirLayoutId {}",
                layout.0
            ));
        }
        Ok(())
    }

    fn check_symbol(&self, symbol: Symbol, where_: &str) -> Result<(), String> {
        if symbol.0 as usize >= self.interner.strings().len() {
            return Err(format!("{where_} has out-of-range Symbol {}", symbol.0));
        }
        Ok(())
    }

    fn check_constant(
        &self,
        constant: &radix_mir::MirConstant,
        where_: &str,
    ) -> Result<(), String> {
        match constant {
            radix_mir::MirConstant::String(symbol) | radix_mir::MirConstant::Ascii(symbol) => {
                self.check_symbol(*symbol, where_)
            }
            radix_mir::MirConstant::Regex { pattern, flags } => {
                self.check_symbol(*pattern, where_)?;
                if let Some(flags) = flags {
                    self.check_symbol(*flags, where_)?;
                }
                Ok(())
            }
            radix_mir::MirConstant::ShapeSize { shape, .. }
                if shape.0 as usize >= self.types.index_count() =>
            {
                Err(format!("{where_} has out-of-range IndexId {}", shape.0))
            }
            _ => Ok(()),
        }
    }

    fn check_place_symbols(&self, place: &radix_mir::MirPlace) -> Result<(), String> {
        for projection in &place.projections {
            match projection {
                radix_mir::MirProjection::Field(field)
                | radix_mir::MirProjection::VariantField { field, .. } => {
                    self.check_symbol(*field, "MIR field projection")?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn check_shape_expr(&self, expr: &radix_mir::MirShapeExpr) -> Result<(), String> {
        match expr {
            radix_mir::MirShapeExpr::Product(parts) => {
                for part in parts {
                    self.check_shape_expr(part)?;
                }
            }
            radix_mir::MirShapeExpr::TensorFieldAxis { fields, .. } => {
                for field in fields {
                    self.check_symbol(*field, "MIR shape field path")?;
                }
            }
            radix_mir::MirShapeExpr::Affine { base, .. } => self.check_shape_expr(base)?,
            radix_mir::MirShapeExpr::Divide { numerator, .. } => {
                self.check_shape_expr(numerator)?;
            }
            radix_mir::MirShapeExpr::Literal(_)
            | radix_mir::MirShapeExpr::ScalarArgument { .. }
            | radix_mir::MirShapeExpr::TensorAxis { .. } => {}
        }
        Ok(())
    }

    fn check_context(&mut self, context: &MirValidationContext<'_>) {
        for signature in context.functions.values() {
            for param in &signature.params {
                self.record(self.check_type(param.ty, "validation function parameter"));
            }
            self.record(self.check_type(signature.return_ty, "validation function return"));
            if let Some(error_ty) = signature.error_ty {
                self.record(self.check_type(error_ty, "validation function error"));
            }
        }
        for fields in context.struct_fields.values() {
            for ty in fields.values() {
                self.record(self.check_type(*ty, "struct field metadata"));
            }
        }
        for fields in context.variant_fields.values() {
            for ty in fields.values() {
                self.record(self.check_type(*ty, "variant field metadata"));
            }
        }
        for ty in context.scalar_value_domains.keys() {
            if ty.0 as usize >= self.types.type_count() {
                self.record(Err(format!(
                    "validation scalar domain has out-of-range TypeId {}",
                    ty.0
                )));
            }
        }
        for environment in context.closure_environments.values() {
            self.record(self.check_type(environment.value_ty, "closure environment metadata"));
            for capture in &environment.captures {
                self.record(self.check_type(capture.ty, "closure capture metadata"));
                self.record(self.check_symbol(capture.name, "closure capture metadata"));
                <Self as radix_mir::visit::MirVisitor>::visit_place(self, &capture.source_place);
            }
        }
        for fields in context.struct_fields.values() {
            for field in fields.keys() {
                self.record(self.check_symbol(*field, "struct field metadata"));
            }
        }
        for fields in context.variant_fields.values() {
            for field in fields.keys() {
                self.record(self.check_symbol(*field, "variant field metadata"));
            }
        }
        for fields in context.json_struct_field_keys.values() {
            for (field, _) in fields {
                self.record(self.check_symbol(*field, "JSON field metadata"));
            }
        }
        for fields in context.struct_field_order.values() {
            for field in fields {
                self.record(self.check_symbol(*field, "struct field order metadata"));
            }
        }
        for fields in context.variant_field_order.values() {
            for field in fields {
                self.record(self.check_symbol(*field, "variant field order metadata"));
            }
        }
        for params in context
            .struct_type_params
            .values()
            .chain(context.enum_type_params.values())
        {
            for symbol in params {
                self.record(self.check_symbol(*symbol, "generic parameter metadata"));
            }
        }
        for fields in context
            .optional_struct_fields
            .values()
            .chain(context.nullable_struct_fields.values())
            .chain(context.mutable_struct_fields.values())
        {
            for field in fields {
                self.record(self.check_symbol(*field, "struct field policy metadata"));
            }
        }
    }

    fn run(
        mut self,
        program: &radix_mir::MirProgram,
        context: &MirValidationContext<'_>,
    ) -> Result<(), String> {
        self.check_context(context);
        radix_mir::visit::MirVisitor::visit_program(&mut self, program);
        self.error.map_or(Ok(()), Err)
    }
}

impl radix_mir::visit::MirVisitor for ArenaPreflight<'_> {
    fn visit_function(&mut self, function: &radix_mir::MirFunction) {
        if let Some(name) = function.name {
            self.record(self.check_symbol(name, "MIR function name"));
        }
        self.record(self.check_type(function.return_ty, "MIR function return"));
        if let Some(error_ty) = function.error_ty {
            self.record(self.check_type(error_ty, "MIR function error"));
        }
        radix_mir::visit::walk_function(self, function);
    }

    fn visit_param(&mut self, param: &radix_mir::MirParam) {
        self.record(self.check_type(param.ty, "MIR parameter"));
        if let Some(name) = param.name {
            self.record(self.check_symbol(name, "MIR parameter name"));
        }
    }

    fn visit_local(&mut self, local: &radix_mir::MirLocal) {
        self.record(self.check_type(local.ty, "MIR local"));
        if let Some(name) = local.name {
            self.record(self.check_symbol(name, "MIR local name"));
        }
    }

    fn visit_temp(&mut self, temp: &radix_mir::MirTemp) {
        self.record(self.check_type(temp.ty, "MIR temporary"));
    }

    fn visit_terminator(&mut self, terminator: &radix_mir::MirTerminator) {
        if let radix_mir::MirTerminatorKind::Switch { cases, .. } = &terminator.kind {
            for case in cases {
                self.record(self.check_constant(&case.value, "MIR switch constant"));
            }
        }
        radix_mir::visit::walk_terminator(self, terminator);
    }

    fn visit_value(&mut self, value: &radix_mir::MirValue) {
        self.record(self.check_type(value.ty, "MIR value"));
        radix_mir::visit::walk_value(self, value);
    }

    fn visit_operand(&mut self, operand: &radix_mir::MirOperand) {
        if let radix_mir::MirOperand::Constant(constant) = operand {
            self.record(self.check_constant(constant, "MIR constant"));
        }
        radix_mir::visit::walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &radix_mir::MirPlace) {
        self.record(self.check_place_symbols(place));
        radix_mir::visit::walk_place(self, place);
    }

    fn visit_callee(&mut self, callee: &radix_mir::MirCallee) {
        if let radix_mir::MirCallee::Definition { type_args, .. } = callee {
            for ty in type_args {
                self.record(self.check_type(*ty, "MIR call type argument"));
            }
        }
        radix_mir::visit::walk_callee(self, callee);
    }

    fn visit_runtime_call(&mut self, call: &radix_mir::MirRuntimeCall) {
        self.record(self.check_type(call.return_ty, "MIR runtime-call result"));
        match &call.intrinsic {
            radix_mir::MirIntrinsic::FormatString { template } => {
                self.record(self.check_symbol(*template, "MIR format template"));
            }
            radix_mir::MirIntrinsic::FormatValue { spec } => {
                self.record(self.check_symbol(*spec, "MIR format specification"));
            }
            radix_mir::MirIntrinsic::Convert(conversion) => {
                self.record(self.check_type(conversion.source_ty, "MIR conversion source"));
                self.record(self.check_type(conversion.target_ty, "MIR conversion target"));
                for symbol in &conversion.params {
                    self.record(self.check_symbol(*symbol, "MIR conversion policy"));
                }
                for defaults in &conversion.struct_defaults {
                    for field in &defaults.fields {
                        self.record(self.check_symbol(field.name, "MIR conversion field default"));
                    }
                }
            }
            radix_mir::MirIntrinsic::Provider(provider) => {
                self.record(self.check_symbol(provider.name, "MIR provider name"));
                for symbol in &provider.module {
                    self.record(self.check_symbol(*symbol, "MIR provider module"));
                }
            }
            radix_mir::MirIntrinsic::TypeCheck(check) => {
                self.record(self.check_type(check.ty, "MIR type-check target"));
            }
            radix_mir::MirIntrinsic::TensorShapeCheck(check) => {
                for relation in &check.relations {
                    self.record(self.check_shape_expr(&relation.left));
                    self.record(self.check_shape_expr(&relation.right));
                }
                for binding in &check.size_bindings {
                    self.record(self.check_shape_expr(&binding.witness));
                }
            }
            radix_mir::MirIntrinsic::TensorShapeSize(expr) => {
                self.record(self.check_shape_expr(expr));
            }
            radix_mir::MirIntrinsic::ThreadReduce(reduce) => {
                self.record(self.check_type(reduce.term_ty, "MIR reduction term"));
                if let Some(name) = reduce.filum_binder {
                    self.record(self.check_symbol(name, "MIR reduction binder"));
                }
                if let Some(name) = reduce.term_binder_name {
                    self.record(self.check_symbol(name, "MIR reduction term binder"));
                }
                for coordinate in &reduce.coordinates {
                    if let Some(name) = coordinate.name {
                        self.record(self.check_symbol(name, "MIR reduction coordinate"));
                    }
                }
                if let Some(group) = &reduce.group {
                    self.record(
                        self.check_type(group.result_element_ty, "MIR grouped reduction result"),
                    );
                    for key in &group.keys {
                        self.record(self.check_type(key.key_ty, "MIR grouped reduction key"));
                    }
                }
                for statement in &reduce.term_body {
                    <Self as radix_mir::visit::MirVisitor>::visit_stmt(self, statement);
                }
            }
            radix_mir::MirIntrinsic::Scan(scan) => {
                self.record(self.check_type(scan.term_ty, "MIR scan term"));
                self.record(self.check_type(scan.result_element_ty, "MIR scan result"));
                if let Some(group) = &scan.group {
                    for axis in &group.axes {
                        self.record(self.check_type(axis.key_ty, "MIR grouped scan key"));
                    }
                }
            }
            _ => {}
        }
        radix_mir::visit::walk_runtime_call(self, call);
    }

    fn visit_aggregate(&mut self, aggregate: &radix_mir::MirAggregate) {
        self.record(self.check_type(aggregate.ty, "MIR aggregate"));
        if let radix_mir::MirAggregateFields::Named(fields) = &aggregate.fields {
            for field in fields {
                self.record(self.check_symbol(field.name, "MIR aggregate field"));
            }
        }
        radix_mir::visit::walk_aggregate(self, aggregate);
    }

    fn visit_option_chain_link(&mut self, link: &radix_mir::MirOptionChainLink) {
        match link {
            radix_mir::MirOptionChainLink::Field(field)
            | radix_mir::MirOptionChainLink::VariantField { field, .. } => {
                self.record(self.check_symbol(*field, "MIR optional-chain field"));
            }
            _ => {}
        }
        radix_mir::visit::walk_option_chain_link(self, link);
    }
}

fn preflight_arena_references(
    program: &radix_mir::MirProgram,
    context: &MirValidationContext<'_>,
) -> Result<(), String> {
    ArenaPreflight::new(context)?.run(program, context)
}

impl CpuImage {
    /// Export one validated MIR snapshot with the metadata needed for CPU execution.
    ///
    /// The image's interner and validation context must describe the same symbol
    /// table. Only layouts reconstructible from the type table are supported.
    /// Returned bytes carry no process-local token or in-flight launch state.
    /// Export obtains a worker copy of the master and may read the executable
    /// through the cached build-identity helper; it writes no artifact file.
    ///
    /// # Errors
    /// Returns worker-copy/detach errors, custom-layout or interner mismatch,
    /// executable-identity I/O failures, or postcard encoding failures.
    pub fn export_portable(&self) -> Result<Vec<u8>, String> {
        let validated = self.worker_copy()?;
        let context = validated.validation();
        // Layout handles are meaningful only if the importer can reconstruct the same table;
        // custom tables cannot be replaced by a merely similar semantic type snapshot.
        if context.layouts != radix_mir::MirLayoutTable::from_types(&context.types) {
            return Err("cpu image has non-reconstructible custom MIR layouts".to_owned());
        }
        let strings = self.interner.to_string_table();
        if context
            .interner
            .as_interner()
            .is_none_or(|interner| interner.strings() != strings)
        {
            return Err("cpu image interner differs from its validation context".to_owned());
        }
        let payload = Payload {
            program: validated.program().clone(),
            types: context.types.snapshot(),
            interner: strings,
            validation: ValidationWire::capture(context),
            kernels: self
                .kernels
                .iter()
                .map(|(entry, kernel)| (entry.clone(), KernelWire::capture(kernel)))
                .collect(),
            aliases: self.aliases.clone(),
            combine_entries: self.combine_entries.clone(),
            refused: self.refused.clone(),
        };
        let payload = encode(&payload)?;
        encode(&Envelope {
            magic: MAGIC.to_owned(),
            version: VERSION,
            toolchain: env!("CARGO_PKG_VERSION").to_owned(),
            build: build_identity()?,
            digest: radix_mir_fmir::sha256_digest(&payload),
            payload,
        })
    }

    /// Reconstruct a CPU image without source files or the coordinator's token registry.
    ///
    /// Requires bytes exported by the same executable build. Restores one coherent
    /// type/symbol context, revalidates MIR and checks CPU reflection before
    /// assigning a fresh local cache ID. Launch-order state starts empty; success
    /// does not install the image in an engine or execute any entry.
    ///
    /// # Errors
    /// Returns strings for decoding/trailing bytes, format/package/build/digest
    /// mismatches, invalid type or symbol snapshots, validation/display metadata,
    /// rejected MIR, inconsistent kernel/name/write-map metadata, or detach failure.
    /// Executable identity may also fail on its first filesystem read.
    pub fn import_portable(bytes: &[u8]) -> Result<Self, String> {
        let envelope: Envelope = decode(bytes)?;
        if envelope.magic != MAGIC || envelope.version != VERSION {
            return Err("cpu image format/version mismatch".to_owned());
        }
        if envelope.toolchain != env!("CARGO_PKG_VERSION") {
            return Err("cpu image toolchain mismatch".to_owned());
        }
        if envelope.build != build_identity()? {
            return Err("cpu image executable build mismatch".to_owned());
        }
        if envelope.digest != radix_mir_fmir::sha256_digest(&envelope.payload) {
            return Err("cpu image content digest mismatch".to_owned());
        }
        let payload: Payload = decode(&envelope.payload)?;
        let types = TypeTable::from_snapshot(payload.types)
            .map_err(|error| format!("cpu image types: {error}"))?;
        let interner = Interner::from_strings(payload.interner.clone());
        // Symbol IDs depend on string-table positions. Deduplication during reconstruction
        // would silently retarget IDs, so require an index-preserving round trip.
        if interner.strings() != payload.interner {
            return Err("cpu image interner contains duplicate symbols".to_owned());
        }
        let context = payload.validation.restore(&types, &interner)?;
        preflight_arena_references(&payload.program, &context)?;
        let validated = ValidatedMir::new(payload.program, context)
            .map_err(|errors| format!("cpu image MIR validation: {errors:?}"))?;
        let mut kernels = BTreeMap::new();
        for (entry, wire) in payload.kernels {
            let kernel = wire.restore()?;
            validate_kernel(&entry, &kernel, &validated)?;
            kernels.insert(entry, Arc::new(kernel));
        }
        validate_names(
            &kernels,
            &payload.aliases,
            &payload.combine_entries,
            &payload.refused,
        )?;
        Ok(Self {
            id: NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed),
            master: Mutex::new(Some(validated.detach()?)),
            kernels,
            aliases: payload.aliases,
            order: LaunchOrder::default(),
            combine_entries: payload.combine_entries,
            refused: payload.refused,
            interner,
            #[cfg(feature = "mir-clif")]
            native_declines: BTreeMap::new(),
            #[cfg(feature = "mir-clif")]
            kir: std::sync::OnceLock::new(),
        })
    }
}

/// Canonical ordering for identity wrappers that lack `Ord`.
/// The portable wire uses sorted vectors so randomized hash insertion order
/// cannot affect digests. Restoration rebuilds runtime hash maps and sets.
trait CanonicalKey {
    /// Compare the serialized identity/key, not a display name resolved elsewhere.
    fn canonical_cmp(&self, other: &Self) -> std::cmp::Ordering;
}

impl CanonicalKey for DefId {
    fn canonical_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl CanonicalKey for Symbol {
    fn canonical_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl CanonicalKey for TypeId {
    fn canonical_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl CanonicalKey for radix_mir::MirClosureEnvironmentId {
    fn canonical_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

impl CanonicalKey for String {
    fn canonical_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp(other)
    }
}

/// Clone map entries in canonical key order, preserving each value's internal order.
fn ordered_map<K, V>(map: &FxHashMap<K, V>) -> Vec<(K, V)>
where
    K: CanonicalKey + Clone,
    V: Clone,
{
    let mut entries = map
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<Vec<_>>();
    entries.sort_by(|(left, _), (right, _)| left.canonical_cmp(right));
    entries
}

/// Rebuild a lookup table; duplicate wire keys are collected with last-value-wins
/// behavior, not rejected by this helper. Boundary validators check specific invariants.
fn hash_map<K, V>(map: Vec<(K, V)>) -> FxHashMap<K, V>
where
    K: Eq + std::hash::Hash,
{
    map.into_iter().collect()
}

/// Canonicalize a set without changing the identity namespace of its members.
fn ordered_set<T>(set: &FxHashSet<T>) -> Vec<T>
where
    T: CanonicalKey + Clone,
{
    let mut entries = set.iter().cloned().collect::<Vec<_>>();
    entries.sort_by(CanonicalKey::canonical_cmp);
    entries
}

/// Rebuild set membership; duplicate wire members collapse during collection.
fn hash_set<T>(set: Vec<T>) -> FxHashSet<T>
where
    T: Eq + std::hash::Hash,
{
    set.into_iter().collect()
}

/// Canonicalize both map levels; sorting only the outer level would leave
/// serialized bytes dependent on inner hash-map iteration order.
fn ordered_nested_map<K1, K2, V>(map: &FxHashMap<K1, FxHashMap<K2, V>>) -> Vec<(K1, Vec<(K2, V)>)>
where
    K1: CanonicalKey + Clone,
    K2: CanonicalKey + Clone,
    V: Clone,
{
    ordered_map(map)
        .into_iter()
        .map(|(key, value)| (key, ordered_map(&value)))
        .collect()
}

/// Restore both lookup levels using the same duplicate-key policy as `hash_map`.
fn hash_nested_map<K1, K2, V>(map: Vec<(K1, Vec<(K2, V)>)>) -> FxHashMap<K1, FxHashMap<K2, V>>
where
    K1: Eq + std::hash::Hash,
    K2: Eq + std::hash::Hash,
{
    map.into_iter()
        .map(|(key, value)| (key, hash_map(value)))
        .collect()
}

/// Canonicalize outer keys and each inner membership set independently.
fn ordered_nested_set<K, T>(map: &FxHashMap<K, FxHashSet<T>>) -> Vec<(K, Vec<T>)>
where
    K: CanonicalKey + Clone,
    T: CanonicalKey + Clone,
{
    ordered_map(map)
        .into_iter()
        .map(|(key, value)| (key, ordered_set(&value)))
        .collect()
}

/// Restore outer lookup and inner set membership, collapsing duplicate set entries.
fn hash_nested_set<K, T>(map: Vec<(K, Vec<T>)>) -> FxHashMap<K, FxHashSet<T>>
where
    K: Eq + std::hash::Hash,
    T: Eq + std::hash::Hash,
{
    map.into_iter()
        .map(|(key, value)| (key, hash_set(value)))
        .collect()
}

/// Capture a non-container field through the same macro interface as maps/sets.
fn clone_value<T: Clone>(value: &T) -> T {
    value.clone()
}

/// Restore a field whose wire and runtime representations are identical.
fn identity<T>(value: T) -> T {
    value
}

/// Declare matching capture/restore operations for validation side tables.
/// Keep the field list paired: omitting a semantic table can make restored MIR
/// validate or execute with different facts. Layouts and derived indexes are
/// deliberately reconstructed rather than included in this list.
macro_rules! validation_maps {
    ($( $field:ident : $ty:ty => ($capture:expr, $restore:expr) ),* $(,)?) => {
        #[derive(Serialize, Deserialize)]
        struct ValidationMaps { $( $field: $ty, )* }
        impl ValidationMaps {
            fn capture(context: &MirValidationContext<'_>) -> Self {
                Self { $( $field: ($capture)(&context.$field), )* }
            }
            fn apply(self, context: &mut MirValidationContext<'_>) {
                $( context.$field = ($restore)(self.$field); )*
            }
        }
    }
}
validation_maps! {
    method_defs: Vec<DefId> => (ordered_set, hash_set),
    external_function_identities: Vec<(DefId, radix_mir::MirExternalFunctionIdentity)> => (ordered_map, hash_map),
    package_product: Option<String> => (clone_value, identity),
    struct_fields: Vec<(DefId, Vec<(Symbol, MirType)>)> => (ordered_nested_map, hash_nested_map),
    struct_field_order: Vec<(DefId, Vec<Symbol>)> => (ordered_map, hash_map),
    variant_field_order: Vec<(DefId, Vec<Symbol>)> => (ordered_map, hash_map),
    display_names: Vec<(DefId, String)> => (ordered_map, hash_map),
    struct_type_params: Vec<(DefId, Vec<Symbol>)> => (ordered_map, hash_map),
    struct_contracts: Vec<(DefId, Vec<DefId>)> => (ordered_nested_set, hash_nested_set),
    enum_type_params: Vec<(DefId, Vec<Symbol>)> => (ordered_map, hash_map),
    optional_struct_fields: Vec<(DefId, Vec<Symbol>)> => (ordered_nested_set, hash_nested_set),
    nullable_struct_fields: Vec<(DefId, Vec<Symbol>)> => (ordered_nested_set, hash_nested_set),
    mutable_struct_fields: Vec<(DefId, Vec<Symbol>)> => (ordered_nested_set, hash_nested_set),
    opaque_structs: Vec<DefId> => (ordered_set, hash_set),
    conversion_faults: Vec<DefId> => (ordered_set, hash_set),
    json_struct_field_keys: Vec<(DefId, Vec<(Symbol, String)>)> => (ordered_nested_map, hash_nested_map),
    variant_parents: Vec<(DefId, DefId)> => (ordered_map, hash_map),
    enum_variants: Vec<(DefId, Vec<DefId>)> => (ordered_map, hash_map),
    variant_fields: Vec<(DefId, Vec<(Symbol, MirType)>)> => (ordered_nested_map, hash_nested_map),
    closure_environments: Vec<(radix_mir::MirClosureEnvironmentId, radix_mir::MirClosureEnvironment)> => (ordered_map, hash_map),
    ad_routes: Vec<(String, DefId)> => (ordered_map, hash_map),
}

/// Function signature in parameter order; each bool is the parameter's optional
/// flag, and `error_ty = None` means there is no alternate error result type.
#[derive(Serialize, Deserialize)]
struct SignatureWire {
    params: Vec<(MirType, bool)>,
    return_ty: MirType,
    error_ty: Option<MirType>,
}

/// Scalar-domain refinements keyed by the payload's semantic type IDs.
#[derive(Serialize, Deserialize)]
enum DomainWire {
    IntegerRange(i128, i128),
    FloatNonNan,
    FloatFinite,
}

/// Validation facts not reconstructed solely from the type table. Display token
/// rows retain index order; function mappings store indices into those rows.
#[derive(Serialize, Deserialize)]
struct ValidationWire {
    maps: ValidationMaps,
    functions: Vec<(DefId, SignatureWire)>,
    domains: Vec<(TypeId, DomainWire)>,
    display_tokens: Vec<[String; 4]>,
    display_functions: Vec<(MirFunctionId, u32)>,
}

impl ValidationWire {
    /// Snapshot semantic facts, sorting hash-backed tables but leaving positional
    /// parameter lists and display-token rows intact.
    fn capture(context: &MirValidationContext<'_>) -> Self {
        Self {
            maps: ValidationMaps::capture(context),
            functions: {
                let mut functions = context
                    .functions
                    .iter()
                    .map(|(def, signature)| {
                        (
                            *def,
                            SignatureWire {
                                params: signature
                                    .params
                                    .iter()
                                    .map(|param| (param.ty, param.optional))
                                    .collect(),
                                return_ty: signature.return_ty,
                                error_ty: signature.error_ty,
                            },
                        )
                    })
                    .collect::<Vec<_>>();
                functions.sort_by_key(|(def, _)| def.0);
                functions
            },
            domains: {
                let mut domains = context
                    .scalar_value_domains
                    .iter()
                    .map(|(ty, domain)| {
                        (
                            *ty,
                            match domain {
                                radix_mir::MirScalarValueDomain::IntegerRange { min, max } => {
                                    DomainWire::IntegerRange(*min, *max)
                                }
                                radix_mir::MirScalarValueDomain::FloatNonNan => {
                                    DomainWire::FloatNonNan
                                }
                                radix_mir::MirScalarValueDomain::FloatFinite => {
                                    DomainWire::FloatFinite
                                }
                            },
                        )
                    })
                    .collect::<Vec<_>>();
                domains.sort_by_key(|(ty, _)| ty.0);
                domains
            },
            display_tokens: context
                .display_tokens
                .tokens
                .iter()
                .map(|tokens| {
                    [
                        tokens.true_.clone(),
                        tokens.false_.clone(),
                        tokens.none.clone(),
                        tokens.tuple.clone(),
                    ]
                })
                .collect(),
            display_functions: {
                let mut functions = context
                    .display_tokens
                    .by_function
                    .iter()
                    .map(|(function, id)| (*function, id.0))
                    .collect::<Vec<_>>();
                functions.sort_by_key(|(function, _)| *function);
                functions
            },
        }
    }

    /// Rebuild context over the restored type table and an owned interner copy.
    /// Layouts come from context construction; `ValidatedMir::new` rebuilds indexes.
    /// Reject out-of-range display indices and duplicate function assignments.
    /// Other vector-backed maps are collected without duplicate-key rejection;
    /// this is reconstruction, not a substitute for the later MIR validator.
    fn restore<'a>(
        self,
        types: &'a TypeTable,
        interner: &Interner,
    ) -> Result<MirValidationContext<'a>, String> {
        let mut context = MirValidationContext::new(types);
        context.interner = MirInterner::Owned(Arc::new(interner.clone()));
        self.maps.apply(&mut context);
        context.functions = self
            .functions
            .into_iter()
            .map(|(def, signature)| {
                (
                    def,
                    radix_mir::MirFunctionSignature {
                        params: signature
                            .params
                            .into_iter()
                            .map(|(ty, optional)| radix_mir::MirParamSignature { ty, optional })
                            .collect(),
                        return_ty: signature.return_ty,
                        error_ty: signature.error_ty,
                    },
                )
            })
            .collect();
        context.scalar_value_domains = self
            .domains
            .into_iter()
            .map(|(ty, domain)| {
                (
                    ty,
                    match domain {
                        DomainWire::IntegerRange(min, max) => {
                            radix_mir::MirScalarValueDomain::IntegerRange { min, max }
                        }
                        DomainWire::FloatNonNan => radix_mir::MirScalarValueDomain::FloatNonNan,
                        DomainWire::FloatFinite => radix_mir::MirScalarValueDomain::FloatFinite,
                    },
                )
            })
            .collect();
        for [true_, false_, none, tuple] in self.display_tokens {
            context.display_tokens.tokens.push(
                radix::module::runtime_contract::display_tokens::DisplayTokens {
                    true_,
                    false_,
                    none,
                    tuple,
                },
            );
        }
        for (function, id) in self.display_functions {
            if id as usize >= context.display_tokens.tokens.len()
                || context
                    .display_tokens
                    .by_function
                    .insert(function, radix_mir::DisplayTokensId(id))
                    .is_some()
            {
                return Err("cpu image display metadata is invalid".to_owned());
            }
        }
        // Positions and helper index summaries are derived by ValidatedMir::new.
        Ok(context)
    }
}

/// Wire tags for scalar cells, including opaque record row widths. Width and
/// record/vector compatibility are checked by `KindWire::restore`, not conversion.
#[derive(Serialize, Deserialize)]
enum ScalarWire {
    Bool,
    F32,
    F64,
    I8,
    I32,
    I64,
    U8,
    U32,
    U64,
    Record(u32),
    F16,
    Bf16,
    PackedWord { bits: u8, signed: bool },
    I16,
    U16,
}
/// Keep scalar tag conversion symmetric without making the runtime codec serializable.
macro_rules! scalar_conversion {
    ($($variant:ident),*) => {
        impl From<ScalarKind> for ScalarWire {
            fn from(kind: ScalarKind) -> Self { match kind {
                $(ScalarKind::$variant => Self::$variant,)* ScalarKind::Record(bytes) => Self::Record(bytes),
                ScalarKind::PackedWord { bits, signed } => Self::PackedWord { bits, signed },
            }}
        }
        impl From<ScalarWire> for ScalarKind {
            fn from(kind: ScalarWire) -> Self { match kind {
                $(ScalarWire::$variant => Self::$variant,)* ScalarWire::Record(bytes) => Self::Record(bytes),
                ScalarWire::PackedWord { bits, signed } => Self::PackedWord { bits, signed },
            }}
        }
    }
}
scalar_conversion!(
    Bool, F32, F64, I8, I16, I32, I64, U8, U16, U32, U64, F16, Bf16
);

/// Packed element descriptor; absent lanes means one scalar or record row.
#[derive(Serialize, Deserialize)]
struct KindWire {
    scalar: ScalarWire,
    lanes: Option<u8>,
}
impl From<ElementKind> for KindWire {
    fn from(kind: ElementKind) -> Self {
        Self {
            scalar: kind.scalar.into(),
            lanes: kind.lanes,
        }
    }
}
impl KindWire {
    /// Admit packed 2/3/4-lane vectors and nonzero, bounded, non-vector record rows.
    /// A valid byte layout here does not yet prove agreement with a MIR parameter.
    fn restore(self) -> Result<ElementKind, String> {
        if self.lanes.is_some_and(|lanes| !matches!(lanes, 2 | 3 | 4))
            || (self.lanes == Some(3)
                && !matches!(
                    &self.scalar,
                    ScalarWire::F32 | ScalarWire::I32 | ScalarWire::U32
                ))
            || matches!(self.scalar, ScalarWire::PackedWord { .. })
            || matches!(self.scalar, ScalarWire::Record(0))
            || matches!(self.scalar, ScalarWire::Record(bytes) if bytes > radix_mir::MAX_STRUCT_LAYOUT_BYTES)
            || (matches!(self.scalar, ScalarWire::Record(_)) && self.lanes.is_some())
        {
            return Err("cpu image element metadata is invalid".to_owned());
        }
        Ok(ElementKind {
            scalar: self.scalar.into(),
            lanes: self.lanes,
        })
    }
}

/// Ordinary CPU argument reflection, excluding builtins and generated bindings.
/// Tensor rank counts axes, `written` controls capture, and scalar `as_bool`
/// requests restoration from a numeric slot. Genus layouts carry their `DefId`.
#[derive(Serialize, Deserialize)]
enum ParamWire {
    Tensor {
        kind: KindWire,
        rank: usize,
        written: bool,
    },
    Scalar {
        kind: KindWire,
        as_bool: bool,
    },
    Genus {
        layout: MirStructLayout,
        def: DefId,
    },
}
impl ParamWire {
    /// Copy parameter reflection without dereferencing arena IDs.
    fn capture(param: &CpuParam) -> Self {
        match param {
            CpuParam::Tensor {
                kind,
                rank,
                written,
            } => Self::Tensor {
                kind: (*kind).into(),
                rank: *rank,
                written: *written,
            },
            CpuParam::Scalar { kind, as_bool } => Self::Scalar {
                kind: (*kind).into(),
                as_bool: *as_bool,
            },
            CpuParam::Class { layout, def } => Self::Genus {
                layout: layout.clone(),
                def: *def,
            },
        }
    }
    /// Restore element descriptors; rank, access, boolean and genus-layout
    /// agreement with MIR is checked later by `validate_kernel`.
    fn restore(self) -> Result<CpuParam, String> {
        Ok(match self {
            Self::Tensor {
                kind,
                rank,
                written,
            } => CpuParam::Tensor {
                kind: kind.restore()?,
                rank,
                written,
            },
            Self::Scalar { kind, as_bool } => CpuParam::Scalar {
                kind: kind.restore()?,
                as_bool,
            },
            Self::Genus { layout, def } => CpuParam::Class { layout, def },
        })
    }
}

/// Grid domain is an ordinary tensor-parameter index; `Call` executes once.
#[derive(Serialize, Deserialize)]
enum PlanWire {
    Grid { domain: usize },
    Call,
}
/// Leading write-map coordinate: a literal or an ordinary scalar argument index.
#[derive(Serialize, Deserialize)]
enum SelectorWire {
    Constant(u64),
    Argument(usize),
}
/// Lane-local write proof for one tensor binding, with coordinates before the
/// lane-domain suffix. It is compared with recovered MIR facts during import.
#[derive(Serialize, Deserialize)]
struct WriteWire {
    binding: u32,
    prefix: Vec<SelectorWire>,
}
/// Builtin parameter identity and semantic type. `source_name = None` retains
/// an unnamed input rather than inventing a symbol during reconstruction.
#[derive(Serialize, Deserialize)]
struct BuiltinWire {
    local: radix_mir::MirLocalId,
    source_name: Option<String>,
    builtin: radix_mir::MirKernelBuiltin,
    ty: MirType,
}
/// Execution reflection for one logical entry. `write_maps = None` carries no
/// lane-locality proof; an empty vector is a present, empty proof. An output
/// length of `None` denotes a scan result sized from its runtime buffer.
/// `fault_record = None` means no record binding (no recoverable or checked
/// site); recoverable pairs are site word indices and exact throw text, and
/// checked slots are the word indices of the checked run-time sites.
#[derive(Serialize, Deserialize)]
struct KernelWire {
    function: MirFunctionId,
    entry: String,
    plan: PlanWire,
    builtins: Vec<BuiltinWire>,
    params: Vec<ParamWire>,
    write_maps: Option<Vec<WriteWire>>,
    outputs: Vec<(KindWire, Option<usize>)>,
    scratch_slots: usize,
    fault_record: Option<usize>,
    recoverable: Vec<(u32, String)>,
    checked_slots: Vec<u32>,
}
impl KernelWire {
    /// Copy execution metadata in binding/reflection order; never sort vectors
    /// whose positions are argument indices, output slots or throw-match priority.
    fn capture(kernel: &CpuKernel) -> Self {
        Self {
            function: kernel.function,
            entry: kernel.entry.clone(),
            plan: match kernel.plan {
                CpuLanePlan::Grid { domain } => PlanWire::Grid { domain },
                CpuLanePlan::Call => PlanWire::Call,
            },
            builtins: kernel
                .builtins
                .iter()
                .map(|input| BuiltinWire {
                    local: input.local,
                    source_name: input.source_name.clone(),
                    builtin: input.builtin,
                    ty: input.ty,
                })
                .collect(),
            params: kernel.params.iter().map(ParamWire::capture).collect(),
            write_maps: kernel.write_maps.as_ref().map(|maps| {
                maps.iter()
                    .map(|map| WriteWire {
                        binding: map.binding,
                        prefix: map
                            .prefix
                            .iter()
                            .map(|selector| match selector {
                                LaneWriteSelector::Constant(value) => {
                                    SelectorWire::Constant(*value)
                                }
                                LaneWriteSelector::Argument(position) => {
                                    SelectorWire::Argument(*position)
                                }
                            })
                            .collect(),
                    })
                    .collect()
            }),
            outputs: kernel
                .outputs
                .iter()
                .map(|output| (output.kind.into(), output.len))
                .collect(),
            scratch_slots: kernel.scratch_slots,
            fault_record: kernel.fault_record,
            recoverable: kernel.recoverable.clone(),
            checked_slots: kernel.checked_slots.clone(),
        }
    }
    /// Reconstruct runtime tables, checking element kinds but not MIR agreement.
    /// The importer must call `validate_kernel` before exposing this kernel.
    fn restore(self) -> Result<CpuKernel, String> {
        Ok(CpuKernel {
            function: self.function,
            entry: self.entry,
            // Wire images predate native chunks; a deserialized kernel has no executor and is
            // refused (`ENGINE002`) where the image is installed.
            #[cfg(feature = "mir-clif")]
            native: None,
            plan: match self.plan {
                PlanWire::Grid { domain } => CpuLanePlan::Grid { domain },
                PlanWire::Call => CpuLanePlan::Call,
            },
            builtins: self
                .builtins
                .into_iter()
                .map(|input| MirKernelBuiltinInput {
                    local: input.local,
                    source_name: input.source_name,
                    builtin: input.builtin,
                    ty: input.ty,
                })
                .collect(),
            params: self
                .params
                .into_iter()
                .map(ParamWire::restore)
                .collect::<Result<_, _>>()?,
            write_maps: self.write_maps.map(|maps| {
                maps.into_iter()
                    .map(|map| LaneWriteMap {
                        binding: map.binding,
                        prefix: map
                            .prefix
                            .into_iter()
                            .map(|selector| match selector {
                                SelectorWire::Constant(value) => LaneWriteSelector::Constant(value),
                                SelectorWire::Argument(position) => {
                                    LaneWriteSelector::Argument(position)
                                }
                            })
                            .collect(),
                    })
                    .collect()
            }),
            outputs: self
                .outputs
                .into_iter()
                .map(|(kind, len)| {
                    Ok(CpuOutput {
                        kind: kind.restore()?,
                        len,
                    })
                })
                .collect::<Result<_, String>>()?,
            scratch_slots: self.scratch_slots,
            fault_record: self.fault_record,
            recoverable: self.recoverable,
            checked_slots: self.checked_slots,
        })
    }
}

/// Check the shared entry namespace and exact reduction/scan support-entry set.
/// Aliases must target admitted logical entries and must not shadow other entry
/// classes. Scratch counts determine support names: zero for none, one for a
/// reduction combine, two for scan carries/apply; other counts are refused.
/// Refused entries require a nonempty name/reason and cannot shadow a kernel.
fn validate_names(
    kernels: &BTreeMap<String, Arc<CpuKernel>>,
    aliases: &BTreeMap<String, String>,
    combines: &BTreeSet<String>,
    refused: &BTreeMap<String, String>,
) -> Result<(), String> {
    for (alias, target) in aliases {
        if alias.is_empty()
            || !kernels.contains_key(target)
            || kernels.contains_key(alias)
            || combines.contains(alias)
            || refused.contains_key(alias)
        {
            return Err("cpu image alias metadata is invalid".to_owned());
        }
    }
    let mut expected = BTreeSet::new();
    for (entry, kernel) in kernels {
        match kernel.scratch_slots {
            0 => {}
            1 => {
                expected.insert(grid_reduce_combine_entry(entry));
            }
            2 => {
                expected.insert(scan_carries_entry(entry));
                expected.insert(scan_apply_entry(entry));
            }
            _ => return Err("cpu image scratch metadata is invalid".to_owned()),
        }
    }
    if &expected != combines
        || combines
            .iter()
            .any(|entry| kernels.contains_key(entry) || refused.contains_key(entry))
        || refused.iter().any(|(entry, reason)| {
            entry.is_empty() || reason.is_empty() || kernels.contains_key(entry)
        })
    {
        return Err("cpu image entry metadata is invalid".to_owned());
    }
    Ok(())
}

/// Cross-check restored CPU reflection against one revalidated compute function.
/// Verifies builtin identity/type uniqueness, ordinary parameter kinds/ranks and
/// genus layouts, grid-domain restrictions, optional write proofs and fault-slot
/// arithmetic. When a storage-buffer signature can be recovered, also compare
/// builtin lists and reflected tensor access. Signature recovery failure alone
/// is not a rejection unless write maps require it. This checks metadata; it
/// neither executes the kernel nor proves runtime shapes and buffer capacities.
fn validate_kernel(
    entry: &str,
    kernel: &CpuKernel,
    validated: &ValidatedMir<'_>,
) -> Result<(), String> {
    let bad = || format!("cpu image kernel metadata is invalid: {entry}");
    if entry.is_empty() || kernel.entry != entry {
        return Err(bad());
    }
    let function = validated.function_by_id(kernel.function).ok_or_else(bad)?;
    if function.shader_stage != Some(radix_mir::MirKernelShaderStage::Compute) {
        return Err(bad());
    }
    let types = &validated.validation().types;
    let mut builtin_locals = BTreeSet::new();
    let mut builtins = BTreeSet::new();
    for input in &kernel.builtins {
        let param = function
            .params
            .iter()
            .find(|param| param.local == input.local)
            .ok_or_else(bad)?;
        if param.ty != input.ty
            || !builtin_locals.insert(input.local)
            || !builtins.insert(format!("{:?}", input.builtin))
        {
            return Err(bad());
        }
    }
    let params: Vec<_> = function
        .params
        .iter()
        .filter(|param| !builtin_locals.contains(&param.local))
        .collect();
    if params.len() != kernel.params.len() {
        return Err(bad());
    }
    let signature = validated
        .validation()
        .interner
        .as_interner()
        .and_then(|interner| {
            radix_mir::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                function,
                validated.validation(),
                interner,
            )
            .ok()
        });
    if let Some(signature) = &signature {
        if signature.builtin_inputs != kernel.builtins {
            return Err(bad());
        }
        if !written_flags_match(&kernel.params, signature.resources_by_binding()) {
            return Err(bad());
        }
    }
    let mut extents = 0usize;
    for (param, reflected) in params.iter().zip(&kernel.params) {
        match reflected {
            CpuParam::Tensor { kind, rank, .. } => {
                let Type::Tensor(element, shape) = types.get(param.ty.semantic_id()) else {
                    return Err(bad());
                };
                if tensor_rank(types, *shape) != Some(*rank)
                    || ElementKind::of(types, *element).map_err(|_| bad())? != *kind
                {
                    return Err(bad());
                }
                extents = extents.checked_add(*rank).ok_or_else(bad)?;
            }
            CpuParam::Scalar { kind, as_bool } => {
                if ElementKind::of(types, param.ty.semantic_id()).map_err(|_| bad())? != *kind
                    || *as_bool
                        != matches!(
                            types.get(param.ty.semantic_id()),
                            Type::Primitive(Primitive::Bool)
                        )
                {
                    return Err(bad());
                }
            }
            CpuParam::Class { layout, def } => {
                if radix_mir::class_param::struct_def_of_type(param.ty, validated.validation())
                    != Some(*def)
                    || radix_mir::resolve_struct_layout(param.ty, validated.validation())
                        .map_err(|_| bad())?
                        != *layout
                {
                    return Err(bad());
                }
            }
        }
    }
    if let CpuLanePlan::Grid { domain } = kernel.plan {
        if !matches!(kernel.params.get(domain), Some(CpuParam::Tensor { .. }))
            || !kernel.outputs.is_empty()
            || kernel.scratch_slots != 0
        {
            return Err(bad());
        }
    }
    validate_write_maps(kernel, &params, function, validated, signature.as_ref())
        .map_err(|()| bad())?;
    // Fault bindings follow ordinary parameters, outputs, scratch and every tensor-axis
    // extent. Recompute the position rather than trusting a serialized buffer index.
    let fault_slot = params
        .len()
        .checked_add(kernel.outputs.len())
        .and_then(|n| n.checked_add(kernel.scratch_slots))
        .and_then(|n| n.checked_add(extents))
        .ok_or_else(bad)?;
    let has_record = !kernel.recoverable.is_empty() || !kernel.checked_slots.is_empty();
    if kernel.fault_record != has_record.then_some(fault_slot) {
        return Err(bad());
    }
    if kernel.checked_slots.len() != radix_mir::checked_sites(function, types).len() {
        return Err(bad());
    }
    let mut sites = BTreeSet::new();
    if kernel
        .recoverable
        .iter()
        .map(|(site, _)| site)
        .chain(
            kernel
                .checked_slots
                .iter()
                .filter(|slot| !kernel.recoverable.iter().any(|(site, _)| site == *slot)),
        )
        .any(|site| !sites.insert(*site))
    {
        return Err(bad());
    }
    Ok(())
}

fn written_flags_match<'a>(
    params: &[CpuParam],
    mut resources: impl Iterator<Item = &'a radix_mir::abi::MirKernelResource>,
) -> bool {
    resources.all(|resource| {
        !matches!(
            params.get(resource.binding as usize),
            Some(CpuParam::Tensor { written, .. })
                if *written != (resource.access != MirKernelResourceAccess::Read)
        )
    })
}

#[cfg(test)]
#[path = "class_field_written_test.rs"]
mod class_field_written_tests;

#[cfg(test)]
#[path = "packed_vec3_wire_test.rs"]
mod packed_vec3_wire_tests;

/// If a proof is present, require a grid domain and exact equality with write
/// maps recovered from this function/signature. Bindings must be unique writable
/// tensors, prefixes must leave at least one axis for lanes, and argument
/// selectors must name scalar parameters. `None` leaves the conservative full
/// diff available; runtime shape/coordinate feasibility is checked by `workspace`.
fn validate_write_maps(
    kernel: &CpuKernel,
    params: &[&radix_mir::MirParam],
    function: &radix_mir::MirFunction,
    validated: &ValidatedMir<'_>,
    signature: Option<&radix_mir::MirKernelSignature>,
) -> Result<(), ()> {
    if let Some(maps) = &kernel.write_maps {
        let CpuLanePlan::Grid { domain } = kernel.plan else {
            return Err(());
        };
        let source = params.get(domain).ok_or(())?.local;
        let signature = signature.ok_or(())?;
        let recovered =
            radix_mir::abi::lane_write_maps(function, validated.validation(), signature, source);
        if recovered.as_ref() != Some(maps) {
            return Err(());
        }
        let mut bindings = BTreeSet::new();
        for map in maps {
            let Some(CpuParam::Tensor {
                rank,
                written: true,
                ..
            }) = kernel.params.get(map.binding as usize)
            else {
                return Err(());
            };
            if !bindings.insert(map.binding) || map.prefix.len() >= *rank {
                return Err(());
            }
            for selector in &map.prefix {
                if let LaneWriteSelector::Argument(position) = selector
                    && !matches!(kernel.params.get(*position), Some(CpuParam::Scalar { .. }))
                {
                    return Err(());
                }
            }
        }
    }
    Ok(())
}
