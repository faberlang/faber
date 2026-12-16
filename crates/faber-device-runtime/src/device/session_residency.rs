use super::*;

/// A download of at least this many bytes reads through chunked async
/// readback instead of one blocking range read.
const CHUNKED_DOWNLOAD_THRESHOLD_BYTES: u64 = 4 << 20;

/// Bytes per async readback piece of a chunked download.
const DOWNLOAD_CHUNK_BYTES: u64 = 1 << 20;

impl SessionKernelDispatcher {
    /// Construct a test dispatcher without record layouts or extra entry symbols.
    ///
    /// The session must accept `artifact` and the entries implied by `kernels`. Function and
    /// type IDs must belong to the same lowered program; unit order within each function is
    /// preserved. An empty kernel list registers no callable functions. Unsupported resource
    /// element kinds are retained as per-call refusals, not constructor errors. Reflection
    /// tables start empty and must be installed separately when the emitted ABI needs them.
    ///
    /// # Errors
    ///
    /// Returns a session compilation error unchanged; no dispatcher is returned on failure.
    #[cfg(feature = "test-device")]
    pub fn new(
        session: DeviceSession,
        artifact: Vec<u8>,
        kernels: Vec<KernelUnit>,
        types: &TypeTable,
    ) -> HostResult<Rc<RefCell<Self>>> {
        Self::with_kir_owned_and_records(
            session,
            artifact,
            kernels,
            &BTreeSet::new(),
            types,
            HashMap::new(),
        )
    }

    /// Construct a test dispatcher with resolved row layouts for record tensor elements.
    ///
    /// Follows the same artifact, identity, and metadata contract as [`Self::new`]. `records`
    /// maps semantic element type IDs to layouts resolved from the matching MIR validation
    /// context; a `TypeTable` alone does not describe struct fields. Empty/missing entries do
    /// not invent a layout: affected record resources remain unsupported until called.
    /// This map is for tensor rows, not the by-value struct layouts installed separately.
    ///
    /// # Errors
    ///
    /// Returns a session compilation error unchanged.
    #[cfg(test)]
    pub fn with_records(
        session: DeviceSession,
        artifact: Vec<u8>,
        kernels: Vec<KernelUnit>,
        types: &TypeTable,
        records: HashMap<radix_types::TypeId, Arc<RecordLayout>>,
    ) -> HostResult<Rc<RefCell<Self>>> {
        Self::with_kir_owned_and_records(
            session,
            artifact,
            kernels,
            &BTreeSet::new(),
            types,
            records,
        )
    }

    /// Compile and index the artifact for the package run route, without launching any work.
    ///
    /// The session receives entry names implied by each plan: combine for grid reduction,
    /// every class for runtime matmul, and carries/apply for scans; all must exist in
    /// `artifact`. A unit in
    /// `kir_owned` has no body in `artifact` (KIR prints it), so its entry is not registered.
    /// Grouping preserves each function's unit order without checking sequence executability here.
    ///
    /// `types` and `records` must resolve the semantic element IDs in those units. Kinds are
    /// cached, including unsupported-kind errors deferred until dispatch. The returned shared
    /// dispatcher owns the session and allocations; its weak self-reference permits residency
    /// hooks. Reflection, refusal, and routing tables are initially empty, so the run route
    /// must install all applicable image facts before handing the hook to the runner.
    ///
    /// # Errors
    ///
    /// Returns the session's compilation error unchanged. The owned session is dropped on
    /// construction failure, allowing its teardown to release any registered handles.
    pub fn with_kir_owned_and_records(
        mut session: DeviceSession,
        artifact: Vec<u8>,
        kernels: Vec<KernelUnit>,
        kir_owned: &BTreeSet<String>,
        types: &TypeTable,
        records: HashMap<radix_types::TypeId, Arc<RecordLayout>>,
    ) -> HostResult<Rc<RefCell<Self>>> {
        // Register auxiliary entries even if no call will select them: the compiled module
        // must expose the same symbol set as the artifact, including staged and class entries.
        let entries: Vec<String> = kernels
            .iter()
            .filter(|unit| !kir_owned.contains(&unit.entry))
            .flat_map(launched_entries)
            .collect();
        let private_facts_enabled = session.requires_private_partition_facts();
        // A session whose kernels are all KIR-owned registers no artifact entry, and a device
        // refuses a module with none: there is nothing to compile.
        let module = if entries.is_empty() {
            None
        } else {
            Some(session.compile(&ModuleSource::new(artifact, entries))?)
        };
        let mut grouped: BTreeMap<MirFunctionId, Vec<Arc<KernelBinding>>> = BTreeMap::new();
        for unit in kernels {
            let kinds = unit
                .resources
                .iter()
                .map(|resource| {
                    ElementKind::of_resource(
                        types,
                        resource.version.element_ty.semantic_id(),
                        &records,
                        crate::device::element::resource_is_tensor(resource),
                    )
                })
                .collect();
            grouped
                .entry(unit.function)
                .or_default()
                .push(Arc::new(KernelBinding { unit, kinds }));
        }
        let grouped: BTreeMap<MirFunctionId, Arc<[Arc<KernelBinding>]>> = grouped
            .into_iter()
            .map(|(function, bindings)| (function, Arc::from(bindings)))
            .collect();
        Ok(Rc::new_cyclic(|me| {
            RefCell::new(Self {
                me: me.clone(),
                session,
                retain_session: false,
                settlement_proven: true,
                module,
                kernels: grouped,
                backward: BTreeSet::new(),
                inferred_entries: BTreeMap::new(),
                prelaunch_checks: BTreeMap::new(),
                #[cfg(feature = "test-device")]
                launch_log: Vec::new(),
                #[cfg(test)]
                encode_timing_override: None,
                call_launches: 0,
                call_ordinal: None,
                call_by_launch: BTreeMap::new(),
                omitted: BTreeMap::new(),
                refused: BTreeMap::new(),
                refusal_facts: BTreeMap::new(),
                extents: BTreeMap::new(),
                empty_reductions: BTreeMap::new(),
                result_layouts: BTreeMap::new(),
                genus: BTreeMap::new(),
                resource_sources: BTreeMap::new(),
                interner: None,
                records,
                residency: ResidencyTable::default(),
                next_stream_token: u64::MAX,
                output_spares: HashSet::new(),
                partials: BTreeMap::new(),
                scan_prefixes: BTreeMap::new(),
                transfers: TransferStats::default(),
                transfer_timing: TransferTiming::default(),
                peak_host_transfer_staging_bytes: 0,
                host_fresh_output_bytes: 0,
                deferred: None,
                recoverable: None,
                faults: FaultChannel::new(),
                prefix_replay: None,
                scalars_by_buffer: false,
                cuda_kir_inline: false,
                scalar_arena: ScalarArena::default(),
                encode_scratch: Vec::new(),
                const_scratch: Vec::new(),
                host_encode_ns: 0,
                launch_plan_ns: 0,
                launch_submit_ns: 0,
                host_blocked_ns: 0,
                spanned: false,
                stream_chunk_bytes: None,
                stream_partitions: 1,
                stream: crate::receipt::StreamReceipt::default(),
                stream_ring: Ring::new(2, 0),
                private_facts_enabled,
                lane_ranges: BTreeMap::new(),
                slab_origins: BTreeMap::new(),
                param_buffers: BTreeMap::new(),
                mut_params: BTreeMap::new(),
                return_shapes: BTreeMap::new(),
                result_buffers: BTreeMap::new(),
                write_maps: BTreeMap::new(),
                group_full_writes: BTreeMap::new(),
                read_maps: BTreeMap::new(),
                identity_sums: BTreeMap::new(),
                advised: BTreeSet::new(),
                kir: BTreeMap::new(),
                kir_modules: Vec::new(),
                #[cfg(feature = "mir-clif")]
                cpu_image: None,
                kir_not_yet: Vec::new(),
                kir_attention: BTreeMap::new(),
                kir_rope_operands: BTreeMap::new(),
                kir_reduction_tails: BTreeMap::new(),
                kir_launches: BTreeMap::new(),
                kir_stage_launches: 0,
                old_path: BTreeMap::new(),
                kir_scratch: BTreeMap::new(),
                kir_scratch_slots: Vec::new(),
                kir_extents: radix_kir::ExtentBindings::new(),
                span_audit: span_plan::SpanAudit::default(),
                placement: None,
                releases: Arc::new(ReleaseQueue::new()),
            })
        }))
    }

    /// Project the session's compilation clocks without exposing its backend receipt type.
    /// Read immediately after construction, before the dispatcher starts executing kernels.
    pub fn module_compile_timing(&self) -> (u64, u64) {
        let timing = self.session.module_compile_timing();
        (timing.library_compile_ns, timing.pipeline_compile_ns)
    }

    /// Install the stream admission policy and admitted partition count.
    ///
    /// This only affects eligibility accounting; stream decisions still use ordinary dispatch.
    pub fn set_streaming(&mut self, chunk: Option<std::num::NonZeroU64>, partitions: usize) {
        self.stream_chunk_bytes = chunk;
        self.stream_partitions = partitions;
    }

    /// Enable spanned launches and replace their reflected range/origin input tables.
    ///
    /// Install before dispatch, only for an artifact emitted with the corresponding ABI.
    /// Keys are physical entry symbols, including auxiliary stages when applicable. Range
    /// bindings and slab-origin positions must be the next argument positions when appended;
    /// dispatch rejects a mismatched position. Empty tables still enable spanning but provide
    /// no range/origin inputs, so the span planner may confine work to one partition.
    pub fn set_span(
        &mut self,
        lane_ranges: BTreeMap<String, u32>,
        slab_origins: BTreeMap<String, Vec<MirSlabOriginBinding>>,
    ) {
        self.spanned = true;
        self.lane_ranges = lane_ranges;
        self.slab_origins = slab_origins;
    }

    /// Replace the placement plan keyed by this program's buffer identities.
    ///
    /// Install before first dispatch. A slab verdict is admitted only for a whole backing
    /// that can be cut into axis-zero rows; otherwise binding uses a named replica. Later
    /// conflicting layout kinds cause an audited host round trip through `relayout`. No
    /// allocations or transfers occur in this setter.
    pub fn set_placement(&mut self, plan: span_plan::PlacementPlan) {
        self.placement = Some(plan);
    }

    /// Replace parameter-to-program-buffer rows used to bind decomposed functions.
    ///
    /// Each row follows original call-argument order, not a unit's resource order. `Some(id)`
    /// seeds that program buffer with the supplied argument; `None` leaves the argument
    /// unmapped without shifting later positions. Missing/empty rows seed no buffers. IDs
    /// must match the same image's resources. Single-unit calls without genus parameters use
    /// the same identities when decomposition removed or reordered parameters; install before
    /// dispatch.
    pub fn set_param_buffers(&mut self, rows: BTreeMap<MirFunctionId, Vec<Option<u32>>>) {
        self.param_buffers = rows;
    }

    /// Replace the per-function `mut` parameter rows a decomposed call binds explicit outputs by.
    pub fn set_mut_params(&mut self, rows: BTreeMap<MirFunctionId, Vec<bool>>) {
        self.mut_params = rows;
    }

    /// Replace function-level return shapes retained from typed MIR. Tuple arity is authoritative,
    /// including one- and zero-element tuples; missing rows retain the ordinary value behavior.
    pub fn set_return_shapes(&mut self, shapes: BTreeMap<MirFunctionId, FunctionReturnShape>) {
        self.return_shapes = shapes;
    }

    /// Replace source-ordered return-tuple buffer rows for decomposed functions.
    ///
    /// A nonempty row makes sequence dispatch return a tuple in exactly that order, even for
    /// one element; every ID must have a value by sequence end or the call fails closed.
    /// An absent/empty row returns the last unit's result instead. Rows use program buffer
    /// IDs, not binding numbers, and do not affect single-unit calls. Install matching image
    /// rows before dispatch; this setter does not validate them.
    pub fn set_result_buffers(&mut self, rows: BTreeMap<MirFunctionId, Vec<u32>>) {
        self.result_buffers = rows;
    }

    /// Install full-domain write bindings; a missing row requires full coverage.
    pub fn set_group_full_writes(&mut self, writes: BTreeMap<MirFunctionId, BTreeSet<u32>>) {
        self.group_full_writes = writes;
    }

    /// Replace typed lane-write proofs used by the span planner.
    pub fn set_write_maps(
        &mut self,
        maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneWriteMap>>,
    ) {
        self.write_maps = maps;
    }

    /// Hand the launch of these kernels to KIR: per entry, its class
    /// programs in selection order (the last is `always`), each with the
    /// printed module it compiles into at its first selection.
    ///
    /// A kernel whose class list is malformed or whose class has no module is
    /// refused by name (added to the refusals), and the rest are installed.
    /// A class's module compiles when a call first selects it; a compile
    /// failure then fails that call with the device's reason.
    #[cfg(any(
        feature = "mir-metal",
        feature = "kir-amdgcn",
        feature = "kir-amdgcn-direct",
        feature = "device",
        feature = "mir-clif"
    ))]
    pub fn set_kir_units(&mut self, units: super::KirRowUnits) {
        #[cfg(feature = "mir-clif")]
        let cpu_image = units.cpu_image.clone();
        let super::KirRowUnits {
            units,
            modules,
            isolated,
            attention_shapes,
            rope_operands,
            reduction_tails,
            refused,
            refusal_classes,
            not_yet,
            ..
        } = units;
        self.kir_attention = attention_shapes;
        self.kir_rope_operands = rope_operands;
        self.kir_reduction_tails = reduction_tails;
        for (function, reason) in refused {
            self.refusal_facts.remove(&function);
            let class = match refusal_classes
                .get(&function)
                .copied()
                .unwrap_or(radix_kir_lower::RefusalClass::Impossible)
            {
                radix_kir_lower::RefusalClass::Impossible => DeviceRefusalClass::Impossible,
                radix_kir_lower::RefusalClass::NotYet => DeviceRefusalClass::NotYet,
                radix_kir_lower::RefusalClass::Internal => DeviceRefusalClass::Internal,
            };
            self.refused
                .insert(function, RefusedKernel { reason, class });
        }
        self.kir_not_yet = not_yet;
        // A Metal class compiles from its own library: compiling only the classes a call
        // selects must not compile every entry of the session's shared library. Other targets
        // already print one module per class. No module compiles here; the selected class's
        // module compiles when a call first selects it.
        let mut lazy_modules = Vec::new();
        let mut class_ids = 0usize;
        for (entry, printed) in units {
            let mut classes = Vec::with_capacity(printed.classes.len());
            let mut missing = None;
            for (record, index) in printed.classes {
                let source = record
                    .stages
                    .first()
                    .and_then(|stage| isolated.get(&stage.entry))
                    .cloned()
                    .or_else(|| modules.get(index).cloned());
                match source {
                    Some(source) => classes.push((record, source)),
                    None => {
                        missing = Some(record.program);
                        break;
                    }
                }
            }
            if let Some(program) = missing {
                self.refused.insert(
                    printed.function,
                    RefusedKernel {
                        reason: format!("kernel `{entry}` cannot launch through KIR: class `{program}` has no module"),
                        class: DeviceRefusalClass::Internal,
                    },
                );
                continue;
            }
            let records: Vec<radix_kir::DispatchRecord> =
                classes.iter().map(|(record, _)| record.clone()).collect();
            if let Err(error) = radix_kir::check_classes(&records) {
                self.refused.insert(
                    printed.function,
                    RefusedKernel {
                        reason: format!("kernel `{entry}` cannot launch through KIR: {error}"),
                        class: DeviceRefusalClass::Internal,
                    },
                );
                continue;
            }
            let classes: Vec<KirClass> = classes
                .into_iter()
                .map(|(record, source)| {
                    lazy_modules.push(KirModule {
                        source: Some(source),
                        compiled: None,
                        failure: None,
                    });
                    let resolved = record.resolve(&mut binding_slot);
                    let class_id = class_ids;
                    class_ids += 1;
                    KirClass {
                        record,
                        resolved,
                        module: lazy_modules.len() - 1,
                        class_id,
                        template: KirLaunchTemplate {
                            stages: Vec::new(),
                            scratch: Vec::new(),
                            fault_stages: 0,
                        },
                    }
                })
                .collect();
            self.kir.insert(entry, Arc::new(classes));
        }
        self.kir_modules = lazy_modules;
        #[cfg(feature = "mir-clif")]
        {
            self.cpu_image = cpu_image;
        }
        // The classes' launch templates resolve the unit's resources against
        // the genus bindings installed so far; a later genus layout re-resolves
        // them (see `refresh_kir_templates`).
        self.refresh_kir_templates();
        if self.launches_only_through_kir() {
            self.refuse_kernels_without_kir(&refusal_classes);
        }
    }

    /// Build every installed KIR class's launch template from the unit the
    /// dispatcher holds for its entry and the entry's genus bindings.
    ///
    /// A class's bound positions state where its unit's resources and genus
    /// arguments land in a call's `bound`, so the template is built after both
    /// the classes and the genus layouts are installed.
    fn refresh_kir_templates(&mut self) {
        // PERF: one pass over the units for every installed entry, not one
        // scan per entry.
        let resources: BTreeMap<&str, &[DeviceResource]> = self
            .kernels
            .values()
            .flat_map(|units| units.iter())
            .map(|binding| {
                (
                    binding.unit.entry.as_str(),
                    binding.unit.resources.as_slice(),
                )
            })
            .collect();
        let entries: Vec<String> = self.kir.keys().cloned().collect();
        for entry in entries {
            let Some(resources) = resources.get(entry.as_str()) else {
                continue;
            };
            // PERF: the genus bindings of an entry are shared across launches;
            // this row is the build-time form of that list.
            let genus_bindings: Vec<u32> = self
                .genus
                .get(&entry)
                .map(|layout| layout.iter().map(|arg| arg.binding).collect())
                .unwrap_or_default();
            let Some(classes) = self.kir.get_mut(&entry) else {
                continue;
            };
            for class in Arc::make_mut(classes) {
                class.template = kir_launch_template(&class.record, resources, &genus_bindings);
            }
        }
    }

    /// Whether this session's device launches only through KIR (operator decision 2026-11-20):
    /// Metal, CUDA, AMD and the CPU. A kernel on such a device with no class program has no body
    /// to run.
    pub(super) fn launches_only_through_kir(&self) -> bool {
        use radix_device_core::backend::{DeviceBackend, DeviceClass};
        matches!(
            self.session.class(),
            DeviceClass::Cpu
                | DeviceClass::Backend(
                    DeviceBackend::Metal | DeviceBackend::Cuda | DeviceBackend::Amd
                )
        )
    }

    /// A device that launches only through KIR refuses a kernel with no class program by name
    /// with the reason its old-path row would carry, so no launch runs an old body. A kernel
    /// already refused keeps its own reason.
    #[cfg(any(
        feature = "mir-metal",
        feature = "kir-amdgcn",
        feature = "kir-amdgcn-direct",
        feature = "device",
        feature = "mir-clif"
    ))]
    fn refuse_kernels_without_kir(
        &mut self,
        refusal_classes: &BTreeMap<MirFunctionId, radix_kir_lower::RefusalClass>,
    ) {
        let mut refusals = Vec::new();
        let mut facts = Vec::new();
        for (function, bindings) in &self.kernels {
            if self.refused.contains_key(function) {
                continue;
            }
            let Some(unit) = bindings
                .iter()
                .map(|binding| &binding.unit)
                .find(|unit| !self.kir.contains_key(&unit.entry))
            else {
                continue;
            };
            // A statically empty, recipe-less unit needs no device program. Keep every
            // explicit capability refusal, and defer the call's shape checks to geometry.
            if bindings.len() == 1
                && !matches!(
                    refusal_classes.get(function),
                    Some(
                        radix_kir_lower::RefusalClass::Impossible
                            | radix_kir_lower::RefusalClass::Internal
                    )
                )
                && unit.plan.validate().is_ok()
                && match &unit.plan {
                    CollectionKernelPlan::GroupedMatMul(plan) => {
                        [plan.m, plan.k, plan.n, plan.groups].contains(&0)
                    }
                    CollectionKernelPlan::SsmConv1d(plan) => plan.length == 0 || plan.channels == 0,
                    CollectionKernelPlan::SsmScan(plan) => plan.length == 0 || plan.state_dim == 0,
                    CollectionKernelPlan::BatchedAttention(plan) => {
                        plan.seq == 0
                            && radix_kir_lower::attention_operands::attention_form(plan.kind)
                                .is_some()
                    }
                    _ => false,
                }
            {
                let expected = match &unit.plan {
                    CollectionKernelPlan::BatchedAttention(plan) => {
                        radix_kir_lower::attention_operands::attention_form(plan.kind)
                            .map(str::to_owned)
                    }
                    _ => Some(
                        radix_kir_lower::LowerError::NotYet {
                            recipe: radix_kir_lower::recipes::recipe_name(&unit.plan),
                        }
                        .to_string(),
                    ),
                };
                let mut refusals = self
                    .kir_not_yet
                    .iter()
                    .filter(|(entry, _, _)| entry == &unit.entry);
                if let Some(expected) = expected
                    && let Some((_, reason, class)) = refusals.next()
                    && *class == DeviceRefusalClass::NotYet
                    && *reason == expected
                    && refusals.all(|(_, reason, class)| {
                        *class == DeviceRefusalClass::NotYet && *reason == expected
                    })
                {
                    continue;
                }
            }
            let reason = old_path::reason(
                &unit.entry,
                &unit.plan,
                self.session.class(),
                &self.kir_not_yet,
            );
            refusals.push((
                *function,
                RefusedKernel {
                    reason: old_path::kir_only_refusal(&unit.entry, self.session.class(), &reason),
                    class: match refusal_classes.get(function) {
                        Some(radix_kir_lower::RefusalClass::Impossible) => {
                            DeviceRefusalClass::Impossible
                        }
                        Some(radix_kir_lower::RefusalClass::NotYet) => DeviceRefusalClass::NotYet,
                        Some(radix_kir_lower::RefusalClass::Internal) => {
                            DeviceRefusalClass::Internal
                        }
                        None if self
                            .kir_not_yet
                            .iter()
                            .any(|(entry, _, _)| entry == &unit.entry) =>
                        {
                            DeviceRefusalClass::NotYet
                        }
                        None => DeviceRefusalClass::Impossible,
                    },
                },
            ));
            facts.push((
                *function,
                RefusalFacts {
                    kernel: unit.entry.clone(),
                    reason,
                },
            ));
        }
        self.refused.extend(refusals);
        self.refusal_facts.extend(facts);
    }

    /// The kernels a call can never launch on this session, by function, with the reason a call
    /// to one fails with. A run admits only when no reachable kernel is among them.
    #[cfg(feature = "run")]
    pub fn refused_kernels(&self) -> BTreeMap<MirFunctionId, String> {
        self.refused
            .iter()
            .map(|(function, refusal)| (*function, refusal.reason.clone()))
            .collect()
    }

    /// The compiled artifact module an image kernel launches from.
    ///
    /// # Errors
    /// A session whose kernels all launch through KIR compiled no artifact module, so an image
    /// launch has nothing to run.
    pub(super) fn image_module(&self) -> HostResult<SessionHandle> {
        self.module.ok_or_else(|| {
            HostError::invalid_args(
                "no artifact module is compiled: every kernel of the session launches through KIR",
            )
        })
    }

    /// Compile the module behind a KIR class, once, at the class's first selection.
    ///
    /// # Errors
    /// The device's compile error, cached so a later call fails with the same reason.
    #[cfg(any(
        feature = "mir-metal",
        feature = "kir-amdgcn",
        feature = "kir-amdgcn-direct",
        feature = "device",
        feature = "mir-clif"
    ))]
    pub(super) fn compile_kir_module(&mut self, index: usize) -> Result<SessionHandle, String> {
        let module = self
            .kir_modules
            .get_mut(index)
            .ok_or_else(|| "its module is not installed".to_owned())?;
        if let Some(handle) = module.compiled {
            return Ok(handle);
        }
        if let Some(reason) = &module.failure {
            return Err(reason.clone());
        }
        let source = module
            .source
            .take()
            .ok_or_else(|| "its module has no printed text".to_owned())?;
        match self.session.compile(&source) {
            Ok(handle) => {
                self.kir_modules[index].compiled = Some(handle);
                Ok(handle)
            }
            Err(error) => {
                let reason = format!("its module does not compile: {error:?}");
                self.kir_modules[index].failure = Some(reason.clone());
                Err(reason)
            }
        }
    }

    /// Select pointer-backed count-one arguments instead of inline bytes.
    ///
    /// The choice must match the compiled ABI and remain fixed during a run. AMD's entries take
    /// scalars, vectors, by-value structs and extents as pointers, so its arena path writes them
    /// with a stream-ordered copy preceding the consuming launch; slots are reused only after a
    /// flush synchronizes queued work. CUDA KIR entries override this choice for their inline
    /// parameters. `false` is the initial inline mode; changing it performs no device I/O.
    pub fn set_scalars_by_buffer(&mut self, by_buffer: bool) {
        self.scalars_by_buffer = by_buffer;
    }

    /// CUDA KIR entries use inline parameter bytes; other entries retain their ABI.
    pub fn set_cuda_kir_inline(&mut self, inline: bool) {
        self.cuda_kir_inline = inline;
    }

    pub(super) fn scalar_slot_for(
        &mut self,
        bytes: &[u8],
        entry: &str,
        span: Span,
    ) -> Result<LaunchSlot, RunnerError> {
        if self.cuda_kir_inline && self.kir.contains_key(entry) {
            return Ok(LaunchSlot::Bytes(SlotBytes::from_slice(bytes)));
        }
        self.scalar_slot(bytes, span)
    }

    /// The launch slot of one scalar's bytes: inline, or a slot of one
    /// persistent arena, written with a stream-ordered copy and recycled at
    /// each flush. The copy is enqueued before the launch that reads it on
    /// the same stream; slots are never reused before a flush's sync, which
    /// is the lifetime safety.
    pub(super) fn scalar_slot(
        &mut self,
        bytes: &[u8],
        span: Span,
    ) -> Result<LaunchSlot, RunnerError> {
        if !self.scalars_by_buffer {
            return Ok(LaunchSlot::Bytes(SlotBytes::from_slice(bytes)));
        }
        let (handle, offset) = self
            .scalar_arena
            .take(&mut self.session, bytes.len() as u64)
            .map_err(|e| device_error(span, &e))?;
        self.settlement_proven = false;
        self.session
            .write_async(handle, offset, bytes)
            .map_err(|e| device_error(span, &e))?;
        Ok(LaunchSlot::ScalarBuffer {
            id: handle.id(),
            offset,
            span_bytes: bytes.len() as u64,
            bytes: SlotBytes::from_slice(bytes),
        })
    }

    /// Replace reasons for functions omitted from the device image.
    ///
    /// A call with no indexed kernel uses its stored reason in `E_DEVICE_UNSUPPORTED` instead
    /// of the generic unknown-function message. This is not a refusal for an indexed kernel;
    /// use [`Self::set_refusals`] for that. Empty input clears reasons, and duplicate function
    /// IDs retain the last supplied reason. Install before dispatch.
    pub fn set_omissions(&mut self, omitted: impl IntoIterator<Item = (MirFunctionId, String)>) {
        self.omitted = omitted.into_iter().collect();
    }

    /// Register host prelaunch verification functions paired with dispatched kernels.
    pub fn set_prelaunch_checks(
        &mut self,
        checks: impl IntoIterator<Item = (MirFunctionId, MirFunctionId)>,
    ) {
        self.prelaunch_checks = checks.into_iter().collect();
    }

    /// Replace reasons forbidding execution of otherwise indexed functions.
    ///
    /// Ordinary dispatch checks these before any unit of the requested function launches and
    /// returns `E_DEVICE_UNSUPPORTED`; symbols remain in the compiled module. A prior pending
    /// producer settles first, and fused routes must already exclude refused callees because
    /// their fast path precedes this check. IDs name concrete device functions, including inferred
    /// variants after remapping. Empty input clears refusals; duplicate IDs keep the last
    /// reason. Install before dispatch; no sequence validation happens in this setter.
    pub fn set_refusals(&mut self, refused: impl IntoIterator<Item = (MirFunctionId, String)>) {
        self.refused = refused
            .into_iter()
            .map(|(function, reason)| {
                (
                    function,
                    RefusedKernel {
                        reason,
                        class: DeviceRefusalClass::Impossible,
                    },
                )
            })
            .collect();
        self.refusal_facts.clear();
    }

    /// Replace the set of backward companion function IDs used by test launch logs.
    ///
    /// Membership labels physical launches as backward rather than forward; it does not
    /// construct a gradient, change argument binding, or admit a function for execution.
    /// Empty input labels all launches forward. Install concrete image IDs before dispatch.
    pub fn set_backward_functions(&mut self, ids: impl IntoIterator<Item = MirFunctionId>) {
        self.backward = ids.into_iter().collect();
    }

    /// Replace ordinary-function to device-candidate routing.
    ///
    /// Keys name original MIR functions; values name inferred entries or identity-mapped image
    /// units in this program. `claims_dispatch` checks candidate presence and refusal status, not argument
    /// shapes. Runner eligibility policy decides when to consult that claim. Dispatch remaps
    /// the ID once, so mappings must target final entries rather than form chains. Empty
    /// input clears routing; duplicate original IDs keep the last candidate.
    pub fn set_inferred_entries(
        &mut self,
        entries: impl IntoIterator<Item = (MirFunctionId, MirFunctionId)>,
    ) {
        self.inferred_entries = entries.into_iter().collect();
    }

    /// Replace per-entry extent input layouts with this artifact's reflection order.
    ///
    /// Rows contain [`ExtentArg`] selectors, not precomputed values. Dispatch derives values
    /// from bound shapes and rejects missing resources/axes or counts outside `u32`. Missing
    /// or empty rows append no extent inputs. The setter preserves row order without checking
    /// it against the emitted ABI; install the complete matching table before dispatch.
    pub fn set_extents(&mut self, extents: BTreeMap<String, Vec<ExtentArg>>) {
        self.extents = extents
            .into_iter()
            .map(|(entry, extents)| (entry, Arc::from(extents)))
            .collect();
    }

    /// Replace plain-store fallbacks recognized by image construction for empty reductions.
    ///
    /// An empty grid reduction uses its entry's constant and destination element without a
    /// kernel launch. An absent row refuses the empty case; it does not synthesize an identity
    /// value or evaluate a computed fallback. Output kind and bounds are checked at dispatch.
    pub fn set_empty_reductions(&mut self, empty: BTreeMap<String, EmptyReduction>) {
        self.empty_reductions = empty;
    }

    /// Replace per-entry kernel result layouts recognized by image construction.
    ///
    /// A `Tuple { arity }` layout makes `finish_dispatch` assemble the call's result from
    /// `arity` host-current output cells of the layout's element type. An absent or `Scalar`
    /// row keeps the scalar and tensor result paths. The setter does not check the row against
    /// the emitted ABI; install the complete matching table before dispatch.
    pub fn set_result_layouts(&mut self, layouts: BTreeMap<String, MirKernelResultLayout>) {
        self.result_layouts = layouts;
    }

    /// Every successful launch so far, in launch order, each with its role.
    #[cfg(feature = "test-device")]
    pub fn launch_log(&self) -> &[(String, KernelLaunchRole)] {
        &self.launch_log
    }

    /// Replace by-value struct argument layouts and their field-name interner.
    ///
    /// Rows must be in increasing declared binding order and share the artifact's layout law.
    /// The interner must resolve the symbols in those layouts; it is retained for launch-time
    /// packing. Missing/empty rows bind no structs. This is distinct from record tensor row
    /// layouts passed to the constructor, and no packing or validation happens in this setter.
    pub fn set_genus_layouts(
        &mut self,
        genus: BTreeMap<String, Vec<GenusArg>>,
        interner: radix::module::lexer::Interner,
    ) {
        self.genus = genus
            .into_iter()
            .map(|(entry, layout)| (entry, Arc::from(layout)))
            .collect();
        self.interner = Some(interner);
        // A class's bound positions include the genus arguments, so the
        // templates installed before this layout resolve again here.
        self.refresh_kir_templates();
    }

    /// Install entry-keyed `(param_index, field)` origins for `StorageBuffer` resources so
    /// flattened `class` tensor fields and dead-stripped kernels resolve to host call arguments.
    pub fn set_resource_sources(&mut self, sources: BTreeMap<String, Vec<Option<ResourceSource>>>) {
        self.resource_sources = sources
            .into_iter()
            .map(|(entry, rows)| (entry, Arc::from(rows)))
            .collect();
    }

    /// Replace one entry's reflected fault sites before any launches use them.
    ///
    /// Site IDs must match the emitted record slots and be below `u32::MAX`; kinds/text must
    /// describe the same artifact. Empty input removes the table, so no record argument is
    /// bound. Otherwise launches reserve an aligned record containing `max(id) + 1` `u32`
    /// slots, appended before spanned-only inputs. Allocation is lazy; a record exceeding
    /// arena capacity fails at dispatch. Replacing sites while records are queued would
    /// change their interpretation, so callers must not do that.
    pub fn set_fault_sites(&mut self, entry: &str, sites: Vec<FaultSite>) {
        self.faults.set_sites(entry, sites);
    }

    /// Override the fault-arena delivery threshold for tests.
    ///
    /// Set before first reservation to change the allocation size too. After allocation only
    /// the threshold changes; a record larger than the threshold is refused during dispatch.
    #[cfg(test)]
    pub fn set_fault_arena_capacity(&mut self, bytes: u64) {
        self.faults.set_capacity(bytes);
    }

    /// Read and consume the queued fault-record batch, returning its first firing launch.
    ///
    /// Unlike [`KernelDispatcher::deliver_faults`], this inherent method performs device I/O:
    /// it reads the used arena, re-zeroes it, and returns a decoded [`Delivered`]. Fatal sites
    /// are `Ok(Some(Delivered::Fatal(..)))`, not transport errors. `Ok(None)` means no queued
    /// fault fired, or there was no queued batch; the latter performs no device I/O. Later
    /// faults in an inspected batch are not delivered by subsequent calls.
    ///
    /// This method does not settle an unissued producer, cache a recoverable fault, or reset
    /// fusion scratch. Normal runner delivery goes through host-read/flush paths, which add
    /// that policy. The first fault is by launch order, then lowest recorded lane within it.
    ///
    /// # Errors
    ///
    /// Returns a session read/re-zero or replay error as [`RunnerError`] with a default
    /// source span. The inspected batch is removed on transfer failure. A transactional
    /// launch restores its snapshot if delivery fails; a failed restore or replay closes
    /// the session rather than exposing partially published writes.
    pub fn deliver_faults(&mut self) -> Result<Option<Delivered>, RunnerError> {
        let read_pending = self.faults.has_pending();
        let was_settled = self.settlement_proven;
        let delivered = self
            .faults
            .deliver_tracked(&mut self.session, &mut self.settlement_proven);
        let replay = self.prefix_replay.take();
        // If fault delivery fails, no winning lane is available for replay.
        // Do not leave the speculative writes visible in a reusable session.
        if delivered.is_err() && !self.session.is_closed() {
            if let Some(replay) = &replay {
                for (handle, offset, bytes) in &replay.snapshots {
                    if let Err(error) = self.session.write(*handle, *offset, bytes) {
                        // A partial restore must not escape through a retained session.
                        drop(self.session.teardown());
                        return Err(device_error(Span::default(), &error));
                    }
                }
            }
        }
        if let (Some(mut replay), Ok(Some(Delivered::Recoverable { lane, .. }))) =
            (replay, &delivered)
        {
            let result = (|| -> Result<(), RunnerError> {
                let span = Span::default();
                let end = u32::try_from(*lane)
                    .ok()
                    .and_then(|lane| lane.checked_add(1))
                    .ok_or_else(|| {
                        missing_fact(span, E_INVALID_ARGS, "fault lane exceeds replay window")
                    })?;
                for (handle, offset, bytes) in &replay.snapshots {
                    self.session
                        .write(*handle, *offset, bytes)
                        .map_err(|error| device_error(span, &error))?;
                }
                let LaunchSlot::Bytes(bytes) = &mut replay.slots[replay.window_arg] else {
                    return Err(missing_fact(
                        span,
                        E_INVALID_ARGS,
                        "replay window is not inline",
                    ));
                };
                let mut patched = bytes.as_slice().to_vec();
                if patched
                    .get(replay.window_offset..replay.window_offset + 8)
                    .is_none()
                {
                    return Err(missing_fact(
                        span,
                        E_INVALID_ARGS,
                        "replay window is out of bounds",
                    ));
                }
                // A prefix launch alone does not order lanes across workgroups (or
                // even within one workgroup). Replay one logical lane per launch so
                // overlapping writes and reads see the sequential prefix.
                replay.geometry.grid[0] = 1;
                for first in 0..end {
                    let window = &mut patched[replay.window_offset..replay.window_offset + 8];
                    window[..4].copy_from_slice(&first.to_le_bytes());
                    window[4..].copy_from_slice(&(first + 1).to_le_bytes());
                    replay.slots[replay.window_arg] =
                        LaunchSlot::Bytes(SlotBytes::from_slice(&patched));
                    let args: Vec<_> = replay.slots.iter().map(LaunchSlot::arg).collect();
                    self.settlement_proven = false;
                    self.session
                        .launch(replay.module, &replay.entry, &args, replay.geometry)
                        .map_err(|error| device_error(span, &error))?;
                    // Dispatch order alone does not establish cross-dispatch memory
                    // visibility on every backend.
                    self.session
                        .sync()
                        .map_err(|error| device_error(span, &error))?;
                    self.settlement_proven = true;
                }
                // Replay wrote the original arena record again; it is deliberately discarded.
                for slot in &replay.slots {
                    if let LaunchSlot::Record {
                        id,
                        offset,
                        span_bytes,
                    } = slot
                    {
                        let arena = self.faults.arena_for_replay(*id).ok_or_else(|| {
                            missing_fact(span, E_INVALID_ARGS, "replay fault arena disappeared")
                        })?;
                        self.session
                            .clear_range(arena, *offset, *span_bytes)
                            .map_err(|error| device_error(span, &error))?;
                        self.settlement_proven = false;
                    }
                }
                Ok(())
            })();
            if let Err(error) = result {
                // Restores and replay are not atomic on transport failure.
                // A partially published prefix must never escape a retained session.
                drop(self.session.teardown());
                return Err(error);
            }
        }
        // A nonzero fault record queues a stream-ordered clear after the
        // covering sync. Settle that clear for retained sessions only, and
        // never retry a sync that already failed.
        let cleared = if self.retain_session && was_settled && !self.settlement_proven {
            let synced = self.session.sync();
            self.settlement_proven = synced.is_ok();
            synced.map_err(|e| device_error(Span::default(), &e))
        } else {
            Ok(())
        };
        if (read_pending && delivered.is_ok()) || self.session.is_closed() {
            self.call_by_launch.clear();
        }
        match delivered.map_err(|e| device_error(Span::default(), &e)) {
            // The original fatal fault takes precedence over a clear-sync error.
            Ok(Some(Delivered::Fatal(error))) => Ok(Some(Delivered::Fatal(error))),
            other => other.and_then(|value| cleared.map(|()| value)),
        }
    }

    /// `deliver_faults` for the trait delivery points: a fatal fault is an
    /// error; a recoverable one is kept (first wins) for the runner to route
    /// through [`KernelDispatcher::deliver_faults`].
    pub(super) fn deliver_faults_as_error(&mut self) -> Result<(), RunnerError> {
        let delivered = self.deliver_faults()?;
        match delivered {
            None => Ok(()),
            Some(Delivered::Fatal(error)) => Err(error),
            Some(Delivered::Recoverable { text, launch, .. }) => {
                if self.recoverable.is_none() {
                    self.recoverable = Some(DeviceFault {
                        text,
                        owner: launch.owner,
                    });
                }
                Ok(())
            }
        }
    }

    /// Number of live session handles, including the module, scratch, and scalar/fault arenas.
    ///
    /// This test-only snapshot performs no synchronization; pooled runtime allocations are not
    /// necessarily represented by live session handles.
    #[must_use]
    #[cfg(feature = "test-device")]
    pub fn live_handle_count(&self) -> usize {
        self.session.live_handle_count()
    }

    /// Copy the current tensor-transfer counters without synchronizing queued work.
    ///
    /// This test-only view has the accounting scope described by `TransferStats`.
    #[must_use]
    #[cfg(feature = "test-device")]
    pub const fn transfers(&self) -> TransferStats {
        self.transfers
    }

    /// Snapshot session runtime counters without waiting or delivering faults (tests only).
    ///
    /// Unlike `transfers`, these include non-tensor session activity.
    #[must_use]
    #[cfg(feature = "test-device")]
    pub fn runtime_stats(&self) -> radix_device_core::runtime::RuntimeStats {
        self.session.stats()
    }

    /// Snapshot receipts without synchronizing or consuming their counters.
    ///
    /// Test builds also clone the ordered launch log. Span-audit rows are empty until a
    /// spanned call records an avoidable synchronization or placement class.
    #[must_use]
    pub fn receipt(&self) -> DispatcherReceipt {
        DispatcherReceipt {
            runtime: self.session.stats(),
            transfers: self.transfers,
            transfer_timing: self.transfer_timing,
            peak_host_transfer_staging_bytes: self.peak_host_transfer_staging_bytes,
            host_transfer_memory_scope: HostTransferMemoryScope::TransferStagingVecCapacities,
            host_fresh_output_bytes: self.host_fresh_output_bytes,
            #[cfg(feature = "test-device")]
            launch_log: self.launch_log.clone(),
            host_encode_ns: self.host_encode_ns,
            launch_plan_ns: self.launch_plan_ns,
            launch_submit_ns: self.launch_submit_ns,
            host_blocked_ns: self.host_blocked_ns,
            driver_module_load_ns: self.session.module_compile_timing().driver_module_load_ns,
            span_avoidable: self.span_audit.rows(),
            kir_launches: {
                let mut launches: Vec<(String, String, String, u64)> = Vec::new();
                for (entry, counts) in &self.kir_launches {
                    let Some(classes) = self.kir.get(entry) else {
                        continue;
                    };
                    for (class, calls) in classes.iter().zip(counts) {
                        if *calls > 0 {
                            launches.push((
                                entry.clone(),
                                class.record.program.clone(),
                                class.record.target.0.clone(),
                                *calls,
                            ));
                        }
                    }
                }
                launches.sort();
                launches
            },
            kir_not_yet: self.kir_not_yet.clone(),
            kir_stage_launches: self.kir_stage_launches,
            old_path: {
                let target = self.session.class().spelling();
                self.old_path
                    .iter()
                    .map(|((entry, reason), (calls, launches))| {
                        (
                            entry.clone(),
                            target.to_owned(),
                            reason.clone(),
                            *calls,
                            *launches,
                            self.kir_not_yet
                                .iter()
                                .find(|(named, _, _)| named == entry)
                                .map(|(_, _, class)| *class),
                        )
                    })
                    .collect()
            },
            stream: self.stream.clone(),
        }
    }

    /// Record a kernel call whose launch ran an older body: `launches` session launches, for
    /// `reason`, or the one this kernel's plan gives when `reason` is `None`.
    pub(super) fn note_old_path(&mut self, unit: &KernelUnit, launches: u64, reason: Option<&str>) {
        let reason = reason.map_or_else(
            || {
                old_path::reason(
                    &unit.entry,
                    &unit.plan,
                    self.session.class(),
                    &self.kir_not_yet,
                )
            },
            str::to_owned,
        );
        let row = self
            .old_path
            .entry((unit.entry.clone(), reason))
            .or_default();
        row.0 += 1;
        row.1 += launches;
    }

    /// Upgrade the constructor's weak self-reference to the hook shared by output tensors.
    ///
    /// A failed upgrade returns `E_INVALID_ARGS` rather than constructing an ownerless token.
    /// The weak reference does not form a strong cycle with the dispatcher's buffer table.
    pub(super) fn hook(&self, span: Span) -> Result<ResidencyHook, RunnerError> {
        self.me
            .upgrade()
            .map(|me| me as ResidencyHook)
            .ok_or_else(|| missing_fact(span, E_INVALID_ARGS, "dispatcher is being dropped"))
    }

    /// Drop registrations whose host backing has no owners, before binding a new call.
    ///
    /// Each backing reports its token to `releases` when it drops, so the work here is the
    /// number of buffers that died since the last call, however many are live.
    ///
    /// Scratch/arenas have no host twins and are intentionally outside this table. Release
    /// results are ignored here; any resulting session failure affects later operations.
    /// Forwarding entries survive only while their immediate destinations are live.
    pub(super) fn sweep(&mut self) {
        let released = self.releases.take();
        if released.is_empty() {
            return;
        }
        for residency in self.residency.sweep(released, |residency| match residency {
            Residency::Resident(state) => state.data.strong_count() == 0,
            Residency::Streamed(backing) => backing.data.strong_count() == 0,
        }) {
            match residency {
                Residency::Resident(state) => {
                    self.session.release(state.handle).ok();
                }
                Residency::Streamed(_) => {}
            }
        }
    }

    /// Allocate a unique dispatcher-local ID for a streamed entry that has no
    /// session handle yet.
    fn next_stream_token(&mut self) -> Result<DeviceToken, RunnerError> {
        loop {
            let token = self.next_stream_token;
            self.next_stream_token = token.checked_sub(1).ok_or_else(|| {
                missing_fact(
                    Span::default(),
                    E_INVALID_ARGS,
                    "streamed residency token space is exhausted",
                )
            })?;
            if !self.residency.contains_key(token) && self.residency.resolve(token) == token {
                return Ok(DeviceToken(token));
            }
        }
    }

    /// Register a host backing that has been streamed but has not yet been
    /// allocated on this session. The false-current marker prevents host reads
    /// from trying to download data that has no device handle.
    #[allow(dead_code)]
    pub fn mark_streamed(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        kind: ElementKind,
        streamed_by: impl Into<String>,
    ) -> Result<DeviceToken, RunnerError> {
        let hook = self.hook(Span::default())?;
        let token = self.next_stream_token()?;
        let tensor = tensor.borrow();
        self.residency.insert(
            token.0,
            Residency::Streamed(StreamedBacking {
                kind,
                len: tensor.data.len(),
                data: Arc::downgrade(&tensor.data),
                streamed_by: streamed_by.into(),
            }),
        );
        tensor.data.watch_release(&self.releases, token.0);
        tensor.mark_device_stale(token, hook);
        Ok(token)
    }

    /// Make `tensor`'s backing device-current and return its buffer token and
    /// the bound byte range: the byte offset of the view's first element in
    /// the backing and the counted span of its elements. The whole backing is
    /// uploaded once (and shared by every view of it, which share one
    /// residency slot); a view binds its own range of that one buffer. A
    /// non-contiguous view has no byte range and is refused, as is an offset
    /// that is not a multiple of the 16-byte binding alignment (the alignment
    /// every device binding requires), both before any upload.
    #[cfg(test)]
    pub(super) fn bind_tensor(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        kind: ElementKind,
        span: Span,
    ) -> Result<(DeviceToken, u64, u64), RunnerError> {
        let (token, offset, span_bytes, _) = self.bind_tensor_for(tensor, kind, None, span, 0)?;
        Ok((token, offset, span_bytes))
    }

    /// Bind one contiguous tensor view, returning a session token, byte offset, and byte span.
    ///
    /// The first device use uploads the whole backing; views share its residency slot but bind
    /// only their own ranges. Host writes make the device copy stale and force a re-upload.
    /// Before any upload, invalid view bounds return `E_INVALID_ARGS`, while non-contiguity or
    /// misaligned offsets return `E_DEVICE_UNSUPPORTED`. A token must belong to this dispatcher,
    /// and its cached element encoding must agree with `kind` on subsequent uses.
    ///
    /// A non-contiguous view bound to a `Read` resource is first materialized into a fresh
    /// contiguous tensor (its logical elements, row-major) and that copy is bound whole;
    /// writable or packed non-contiguous views keep the `E_DEVICE_UNSUPPORTED` refusal.
    ///
    /// `binding` supplies the entry/resource placement fact; `None` uses the ordinary replica
    /// path. A different requested layout kind moves the backing through `relayout`. Session
    /// failures retain their device codes. Success updates shared residency and counters.
    ///
    /// `reserved_bytes` are the launch bytes already placed before this binding; the
    /// placement policy reads them when choosing replica versus slab. Success returns
    /// `(token, offset, span, occupied)`, the per-partition bytes the settled layout
    /// occupies; the caller adds them to the launch's accumulator.
    #[cfg(test)]
    pub(super) fn bind_tensor_for(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        kind: ElementKind,
        binding: Option<(&str, &DeviceResource)>,
        span: Span,
        reserved_bytes: u64,
    ) -> Result<(DeviceToken, u64, u64, u64), RunnerError> {
        self.bind_tensor_with_layout(tensor, kind, binding, span, reserved_bytes, None)
    }

    /// Bind one contiguous tensor view, optionally applying a pre-planned batch layout computed
    /// across all bindings of a launch via `PlacementPlan::layouts_for_backings`.
    pub(super) fn bind_tensor_with_layout(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        kind: ElementKind,
        binding: Option<(&str, &DeviceResource)>,
        span: Span,
        reserved_bytes: u64,
        planned_layout: Option<Option<Layout>>,
    ) -> Result<(DeviceToken, u64, u64, u64), RunnerError> {
        let hook = self.hook(span)?;
        if !tensor.borrow().is_contiguous() {
            // A read-only non-contiguous view (a transpose, a strided slice) has no byte
            // range of its backing to bind, so it is materialized into a fresh contiguous
            // tensor and bound whole. A writable view stays refused: a launch would write
            // the copy and lose the view's storage. Packed views keep the refusal, since a
            // materialized copy has no packed word backing to bind.
            if !binding
                .is_some_and(|(_, resource)| resource.access == MirKernelResourceAccess::Read)
                || tensor.borrow().data.packed_facts().is_some()
            {
                return Err(not_yet(
                    span,
                    "kernel tensor argument is a non-contiguous view",
                ));
            }
            // Host access through the residency hook would re-enter this mutably borrowed
            // dispatcher. Synchronize here and mark the shared backing host-current first.
            if let Some((token, true)) = tensor.borrow().device_residency() {
                let len = tensor.borrow().data.len();
                self.make_host_current(token, 0..len)?;
                tensor
                    .borrow()
                    .mark_device_resident(token, hook.clone(), true);
            }
            let shape = tensor.borrow().shape.clone();
            let values = tensor.borrow().logical_values().ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "kernel tensor argument's non-contiguous view cannot be read for binding",
                )
            })?;
            let materialized = TensorValue::try_contiguous(values, shape).ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "kernel tensor argument's non-contiguous view has no representable layout",
                )
            })?;
            // Binding registers the buffer with the normal backing-drop queue. The host
            // copy can drop now: the session keeps the handle through this call's encoding,
            // and the next dispatch sweeps it with the runtime's ordered buffer release.
            let materialized = Rc::new(RefCell::new(materialized));
            return self.bind_tensor_with_layout(
                &materialized,
                kind,
                binding,
                span,
                reserved_bytes,
                planned_layout,
            );
        }
        let tensor = tensor.borrow();
        let len = tensor.data.len();
        let width = kind.width() as u64;
        let packed = match kind.scalar {
            ScalarKind::PackedWord { bits, signed } => Some((bits, signed)),
            _ => None,
        };
        let (offset_bytes, span_bytes, backing_bytes) = match packed {
            Some((bits, signed)) => {
                if tensor.offset != 0 {
                    let mut error = missing_fact(
                        span,
                        E_DEVICE_UNSUPPORTED,
                        "packed tensor bindings must start at element zero",
                    );
                    error.args.push((
                        "reason".to_owned(),
                        "packed_tensor_view_offset_not_supported".to_owned(),
                    ));
                    return Err(error);
                }
                let shape: Option<Vec<u64>> = tensor
                    .shape
                    .iter()
                    .map(|extent| u64::try_from(*extent).ok())
                    .collect();
                let words = shape
                    .as_deref()
                    .and_then(|shape| radix_types::packed_tensor_word_count(shape, bits))
                    .ok_or_else(|| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            "packed tensor argument has no representable word count",
                        )
                    })?;
                let bytes = words.checked_mul(4).ok_or_else(|| {
                    missing_fact(
                        span,
                        E_INVALID_ARGS,
                        "packed tensor argument overflows its byte length",
                    )
                })?;
                // Empty views address no elements, so their row width cannot change
                // the interpretation of the (empty) word backing.
                if words != 0
                    && tensor.data.packed_facts().is_some_and(|facts| {
                        shape.as_ref().and_then(|dims| dims.last()).copied()
                            != Some(facts.inner_cols)
                    })
                {
                    let mut error = missing_fact(
                        span,
                        E_DEVICE_UNSUPPORTED,
                        "packed tensor view row geometry differs from its backing",
                    );
                    error.args.push((
                        "reason".to_owned(),
                        "packed_tensor_row_geometry_not_supported".to_owned(),
                    ));
                    return Err(error);
                }
                let backing_words = tensor
                    .data
                    .packed_facts()
                    .filter(|facts| facts.bits == bits && facts.signed == signed)
                    .and_then(|_| tensor.data.to_bytes_le_be(false))
                    .map(|bytes| bytes.len());
                if backing_words.is_none_or(|backing| backing as u64 != bytes) {
                    let mut error = missing_fact(
                        span,
                        E_DEVICE_UNSUPPORTED,
                        "packed tensor element requires packed word backing",
                    );
                    error.args.push((
                        "reason".to_owned(),
                        "packed_tensor_backing_not_packed".to_owned(),
                    ));
                    return Err(error);
                }
                (0, bytes, bytes)
            }
            None => {
                let count = tensor.logical_len().unwrap_or(len);
                let range = usize::try_from(tensor.offset)
                    .ok()
                    .and_then(|first| first.checked_add(count).map(|end| (first, end)))
                    .filter(|(_, end)| *end <= len)
                    .ok_or_else(|| {
                        missing_fact(
                            span,
                            E_INVALID_ARGS,
                            "kernel tensor argument's view lies outside its backing",
                        )
                    })?;
                let offset_bytes = range.0 as u64 * width;
                if !offset_bytes.is_multiple_of(BUFFER_BINDING_ALIGNMENT_BYTES) {
                    // target: a device binding starts at its alignment
                    let mut error = impossible(
                        span,
                        "kernel tensor argument's view starts at a byte offset that is not a multiple of the binding alignment",
                    );
                    error.args.extend([
                        ("offset_bytes".to_owned(), offset_bytes.to_string()),
                        (
                            "binding_alignment".to_owned(),
                            BUFFER_BINDING_ALIGNMENT_BYTES.to_string(),
                        ),
                    ]);
                    return Err(error);
                }
                (offset_bytes, count as u64 * width, len as u64 * width)
            }
        };
        let wanted = if packed.is_some() {
            None
        } else if let Some(planned) = planned_layout {
            planned
        } else {
            binding.and_then(|(_, resource)| {
                self.wanted_layout(
                    resource,
                    &tensor.shape,
                    backing_bytes,
                    offset_bytes == 0 && span_bytes == backing_bytes,
                    reserved_bytes,
                )
            })
        };
        let occupied = span_plan::layout_occupancy_bytes(
            wanted.as_ref(),
            backing_bytes,
            self.placement
                .as_ref()
                .map_or(0, span_plan::PlacementPlan::partitions),
        );
        let mut marker = tensor.device_residency();
        let mut resolved = marker.and_then(|(token, _)| self.residency.get_resolved(token.0));
        if let (
            Some((_, current)),
            Some((token, Residency::Resident(state))),
            Some(want),
            Some((entry, _)),
        ) = (marker, resolved, &wanted, binding)
            && state.layout != want.kind()
        {
            let moved = self.relayout(DeviceToken(token), current, want, entry, span)?;
            tensor.mark_device_resident(moved, hook.clone(), true);
            marker = Some((moved, true));
            resolved = self.residency.get(moved.0).map(|state| (moved.0, state));
        }
        match resolved {
            Some((token, Residency::Streamed(_))) => {
                let entry = binding.map_or_else(String::new, |(entry, _)| entry.to_owned());
                // Transition policy (state-machine rule 2): kind, len and the
                // weak host data are kept; layout is reset to `wanted_layout`
                // (or replica when there is no plan), `laid_out_by` is reset
                // to this materializing entry, and the handle is newly allocated.
                let mut table = std::mem::take(&mut self.residency);
                let transition = table.transition(token, |state| {
                    let backing = match state {
                        Residency::Streamed(backing) => backing,
                        Residency::Resident(state) => {
                            return Err((
                                Residency::Resident(state),
                                missing_fact(
                                    span,
                                    E_INVALID_ARGS,
                                    "resident tensor entered streamed materialization",
                                ),
                            ));
                        }
                    };
                    if backing.kind != kind {
                        return Err((Residency::Streamed(backing), tensor_encoding_error(span)));
                    }
                    let Some(data) = backing.data.upgrade() else {
                        return Err((
                            Residency::Streamed(backing),
                            missing_fact(
                                span,
                                E_DEVICE_INVALID_HANDLE,
                                "streamed tensor backing was dropped before materialization",
                            ),
                        ));
                    };
                    let layout = wanted.unwrap_or_else(Layout::replica);
                    let bytes = backing.len as u64 * backing.kind.width() as u64;
                    let handle = match self.alloc_and_upload_first_use(
                        bytes,
                        &layout,
                        backing.kind,
                        &data,
                        span,
                    ) {
                        Ok(handle) => handle,
                        Err(error) => return Err((Residency::Streamed(backing), error)),
                    };
                    let moved = handle.id();
                    Ok((
                        moved,
                        Residency::Resident(BufferState {
                            handle,
                            kind: backing.kind,
                            len: backing.len,
                            data: backing.data,
                            layout: layout.kind(),
                            laid_out_by: entry,
                        }),
                    ))
                });
                self.residency = table;
                let transition = transition?;
                let Some(moved) = transition else {
                    return Err(missing_fact(
                        span,
                        E_DEVICE_INVALID_HANDLE,
                        "streamed tensor residency disappeared during materialization",
                    ));
                };
                let moved = DeviceToken(moved);
                tensor.data.watch_release(&self.releases, moved.0);
                tensor.mark_device_resident(moved, hook, true);
                Ok((moved, offset_bytes, span_bytes, occupied))
            }

            _ => {
                let resident = resolved.and_then(|(_, state)| match state {
                    Residency::Resident(state) => Some((state.handle, state.layout)),
                    Residency::Streamed(_) => None,
                });
                let layout = wanted.unwrap_or_else(Layout::replica);
                let write_api_before = self.transfer_timing.write_api_ns;
                let (handle, transfer) = self.backing_transfer().bind(
                    ResidentBinding {
                        layout: &layout,
                        marker: marker.map(|(token, current)| (token.0, current)),
                        resolve: |_| resident, // already resolved for the relayout check above
                    },
                    &EncodedBacking {
                        bytes: backing_bytes,
                        kind,
                        data: &tensor.data,
                    },
                    |id| tensor.mark_device_resident(DeviceToken(id), hook, true),
                    |error| device_error(span, error),
                    |transfer, handle, shares| {
                        upload_encoded(transfer, handle, kind, &tensor.data, shares, span)
                    },
                )?;
                let token = DeviceToken(handle.id());
                match transfer {
                    BindingTransfer::Reused => {}
                    BindingTransfer::Reuploaded { typed } => {
                        self.count_transfer(backing_bytes, typed, false)
                    }
                    BindingTransfer::FirstUse { typed, cleared } => {
                        self.count_first_use(backing_bytes, typed, cleared, write_api_before);
                        self.residency.insert(
                            token.0,
                            Residency::Resident(BufferState {
                                handle,
                                kind,
                                len,
                                data: Arc::downgrade(&tensor.data),
                                layout: layout.kind(),
                                laid_out_by: binding
                                    .map_or_else(String::new, |(entry, _)| entry.to_owned()),
                            }),
                        );
                        tensor.data.watch_release(&self.releases, token.0);
                    }
                }
                Ok((token, offset_bytes, span_bytes, occupied))
            }
        }
    }

    /// The layout the placement plan gives the buffer of `resource` when its
    /// backing of `backing_bytes` is bound with `shape` and `reserved_bytes` are
    /// already placed earlier in the same launch; `None` without a
    /// plan (every buffer is then a plain replica). A slab verdict needs the
    /// bound tensor to be the whole backing with a nonempty first axis the
    /// backing divides into whole rows; any other tensor stays a replica
    /// and says so.
    pub(super) fn wanted_layout(
        &self,
        resource: &DeviceResource,
        shape: &[i64],
        backing_bytes: u64,
        whole_backing: bool,
        reserved_bytes: u64,
    ) -> Option<Layout> {
        let plan = self.placement.as_ref()?;
        let placement = plan.buffer(resource.buffer.id)?;
        Some(plan.layout_for_backing(
            placement,
            shape,
            backing_bytes,
            whole_backing,
            reserved_bytes,
        ))
    }

    /// Allocate and upload a backing, returning its handle, whether encoding was typed, and
    /// whether the device cleared the buffer instead (no bytes sent; see
    /// [`Self::count_transfer`]).
    ///
    /// `bytes` must match `data.len() * kind.width()`. A transfer/encoding error releases the
    /// new handle best-effort before returning, because it is not yet owned by `buffers`. The
    /// caller registers success and increments logical transfer counters, not this helper.
    pub(super) fn alloc_and_upload(
        &mut self,
        bytes: u64,
        layout: &Layout,
        kind: ElementKind,
        data: &DenseCell,
        span: Span,
    ) -> Result<(SessionHandle, bool, bool), RunnerError> {
        self.backing_transfer().allocate(
            layout,
            &EncodedBacking { bytes, kind, data },
            |error| device_error(span, error),
            |transfer, handle, shares| upload_encoded(transfer, handle, kind, data, shares, span),
        )
    }

    fn backing_transfer(&mut self) -> BackingTransfer<'_> {
        BackingTransfer {
            session: &mut self.session,
            settlement_proven: &mut self.settlement_proven,
            write_api_ns: &mut self.transfer_timing.write_api_ns,
            peak_staging_bytes: &mut self.peak_host_transfer_staging_bytes,
        }
    }

    /// Allocate and upload a first-use backing, timing the write API window and
    /// counting both logical transfer totals and first-use model bytes.
    fn alloc_and_upload_first_use(
        &mut self,
        bytes: u64,
        layout: &Layout,
        kind: ElementKind,
        data: &DenseCell,
        span: Span,
    ) -> Result<SessionHandle, RunnerError> {
        let write_api_before = self.transfer_timing.write_api_ns;
        let (handle, typed, cleared) = self.alloc_and_upload(bytes, layout, kind, data, span)?;
        self.count_first_use(bytes, typed, cleared, write_api_before);
        Ok(handle)
    }

    fn count_first_use(&mut self, bytes: u64, typed: bool, cleared: bool, write_api_before: u64) {
        self.transfer_timing.first_use_write_api_ns = self
            .transfer_timing
            .first_use_write_api_ns
            .saturating_add(self.transfer_timing.write_api_ns - write_api_before);
        // Model bytes are first-use uploads only; a buffer the device
        // cleared sent no bytes, and the relayout path (which shares
        // `count_transfer`) re-sends an already-counted backing.
        if !cleared {
            self.transfers.first_use_bytes += bytes;
        }
        self.count_transfer(bytes, typed, cleared);
    }

    /// Count an upload, or a fresh backing cleared by the device without sending bytes.
    fn count_transfer(&mut self, bytes: u64, typed: bool, cleared: bool) {
        if cleared {
            self.transfers.device_cleared_bytes += bytes;
            return;
        }
        self.transfers.uploads += 1;
        self.transfers.typed_uploads += u64::from(typed);
        self.transfers.uploaded_bytes += bytes;
    }

    /// Move a resident buffer to the layout a later binding asks for. The
    /// device copy is read back first when it is the current one; the old
    /// allocation is released before the new one is made (so a slab and its
    /// replica never coexist); the host bytes are uploaded into the new
    /// layout. Later bindings can follow the old token through `resolve`; the move records a
    /// `span_plan::Avoidable::LayoutConflict`. A current device copy therefore incurs a whole
    /// backing host round trip. An unknown token or dropped backing is left unchanged; session
    /// or transfer failure propagates, and failure after releasing the old handle is not a
    /// transactional rollback to the previous layout.
    fn relayout(
        &mut self,
        token: DeviceToken,
        current: bool,
        want: &Layout,
        entry: &str,
        span: Span,
    ) -> Result<DeviceToken, RunnerError> {
        let Some(state) = self.residency.get(token.0) else {
            return Ok(token);
        };
        let (old, kind, len, first_entry, data) = match state {
            Residency::Resident(state) => (
                state.handle,
                state.kind,
                state.len,
                state.laid_out_by.clone(),
                state.data.upgrade(),
            ),
            Residency::Streamed(_) => return Ok(token),
        };
        let Some(data) = data else {
            return Ok(token);
        };
        if current {
            self.download(token, 0..len)?;
        }
        self.session
            .release(old)
            .map_err(|e| device_error(span, &e))?;
        let bytes = len as u64 * kind.width() as u64;
        // Run replacement inside `ResidencyTable::relayout` so an allocation
        // failure after releasing `old` prunes all aliases targeting `old`
        // instead of leaving dangling forwarding edges.
        let mut residency = std::mem::take(&mut self.residency);
        let relayout_result = residency.relayout(token.0, || {
            let (handle, typed, cleared) = self.alloc_and_upload(bytes, want, kind, &data, span)?;
            self.count_transfer(bytes, typed, cleared);
            Ok((
                handle.id(),
                Residency::Resident(BufferState {
                    handle,
                    kind,
                    len,
                    data: Arc::downgrade(&data),
                    layout: want.kind(),
                    laid_out_by: entry.to_owned(),
                }),
            ))
        });
        self.residency = residency;
        let moved = DeviceToken(relayout_result?);
        data.watch_release(&self.releases, moved.0);
        self.span_audit.layout_conflict(&first_entry, entry);
        Ok(moved)
    }
}

impl SessionKernelDispatcher {
    /// Reserve one compatible device buffer for a fresh output shape. The
    /// runner keeps the previous destination alive as the next call's input,
    /// so the ordinary sweep cannot put it in the pool before that call needs
    /// a new output. Parking this spare after the first output allocation
    /// gives that next call a pool hit without aliasing a live input.
    pub(super) fn reserve_output_spare(
        &mut self,
        len_bytes: u64,
        layout: &Layout,
        span: Span,
    ) -> Result<(), RunnerError> {
        if self.output_spares.contains(&(len_bytes, layout.clone())) {
            return Ok(());
        }
        let spare = match layout {
            Layout::Replica { forced_by: None } => self.session.alloc(len_bytes),
            _ => self.session.alloc_laid_out(len_bytes, layout),
        }
        .map_err(|error| device_error(span, &error))?;
        self.session
            .release(spare)
            .map_err(|error| device_error(span, &error))?;
        self.output_spares.insert((len_bytes, layout.clone()));
        Ok(())
    }

    /// Deferred zero storage for a fresh output of `len` elements of `kind`:
    /// the dense kind for a scalar element, the resolved row layout for a
    /// record element, or lane-kind/width metadata for vectors. Each form
    /// reads as zeros and allocates its host array only when a host write
    /// materializes it, so a launch spends no host memory on the output.
    pub(super) fn fresh_storage(
        &self,
        kind: ElementKind,
        element_ty: radix_types::TypeId,
        len: usize,
    ) -> Option<DenseStorage> {
        if kind.record_size().is_some() {
            let layout = self.records.get(&element_ty)?;
            return Some(DenseStorage::fresh_zeros_record(Arc::clone(layout), len));
        }
        if let Some((lane_kind, lanes)) = dense_lane_kind_of(kind) {
            return Some(DenseStorage::fresh_zeros_vector(lane_kind, lanes, len));
        }
        dense_kind_of(kind).map(|dense| DenseStorage::fresh_zeros(dense, len))
    }

    /// The launch slot of one genus argument: the packed parameter bytes,
    /// bound as a scalar is (see `Self::scalar_slot`). The argument sits at
    /// its binding (the declared parameter position); a
    /// failed pack is `E_INVALID_ARGS` before any launch.
    pub(super) fn genus_slot(
        &mut self,
        genus: &GenusArg,
        args: &[Value],
        entry: &str,
        span: Span,
    ) -> Result<LaunchSlot, RunnerError> {
        let bytes = self.genus_bytes(genus, args, entry, span)?;
        // The same binding rule as a scalar: inline bytes, or (AMD, where
        // every count-one resource is a pointer) a run of arena slots.
        self.scalar_slot_for(&bytes, entry, span)
    }

    /// The packed bytes of one genus argument, in its layout.
    pub(super) fn genus_bytes(
        &self,
        genus: &GenusArg,
        args: &[Value],
        entry: &str,
        span: Span,
    ) -> Result<Vec<u8>, RunnerError> {
        let invalid = |message: String| {
            missing_fact(
                span,
                E_INVALID_ARGS,
                format!(
                    "kernel `{entry}`: genus argument {}: {message}",
                    genus.binding
                ),
            )
        };
        let value = args
            .get(genus.param_index)
            .ok_or_else(|| invalid("missing".to_owned()))?;
        let interner = self
            .interner
            .as_ref()
            .ok_or_else(|| invalid("no field names recorded for the layout".to_owned()))?;
        pack_genus(value, &genus.layout, interner).map_err(invalid)
    }

    /// Read a physical backing-element range for a currently registered token.
    ///
    /// Unknown tokens return `E_DEVICE_INVALID_HANDLE`. A dropped backing or empty/clipped
    /// range returns `false` without device I/O; the end is clipped to allocation length.
    /// A successful nonempty read returns `true`, updates the host twin and transfer receipt,
    /// and may materialize its deferred zero storage. Session errors retain a default span.
    ///
    /// Matching typed storage accepts little-endian bytes directly; other scalar/vector
    /// storage decodes element-wise. Record rows require a matching typed backing or fail
    /// with `E_DEVICE_UNSUPPORTED`. This helper does not settle pending producers, resolve
    /// forwarding tokens, mark host-current ranges, or deliver faults; its caller owns those
    /// ordering and residency obligations.
    pub(super) fn download(
        &mut self,
        token: DeviceToken,
        range: ElementRange,
    ) -> Result<bool, RunnerError> {
        let span = Span::default();
        let Some((_, residency)) = self.residency.get_resolved(token.0) else {
            return Err(missing_fact(
                span,
                E_DEVICE_INVALID_HANDLE,
                "host read names an unknown device buffer",
            ));
        };
        let (kind, len, handle, data) = match residency {
            Residency::Resident(state) => {
                (state.kind, state.len, state.handle, state.data.upgrade())
            }
            Residency::Streamed(_) => return Ok(false),
        };
        let Some(data) = data else {
            return Ok(false);
        };
        let end = range.end.min(len);
        if range.start >= end {
            return Ok(false);
        }
        if let ScalarKind::PackedWord { bits, signed } = kind.scalar {
            let facts = data
                .packed_facts()
                .filter(|facts| facts.bits == bits && facts.signed == signed);
            let word_bytes = data.to_bytes_le_be(false);
            let Some((_facts, word_bytes)) = facts.zip(word_bytes) else {
                let mut error = missing_fact(
                    span,
                    E_DEVICE_UNSUPPORTED,
                    "packed tensor readback needs packed word backing",
                );
                error.args.push((
                    "reason".to_owned(),
                    "packed_tensor_backing_not_packed".to_owned(),
                ));
                return Err(error);
            };
            if range.start != 0 || end != len {
                let mut error = missing_fact(
                    span,
                    E_DEVICE_UNSUPPORTED,
                    "packed tensor readback must cover the whole tensor",
                );
                error.args.push((
                    "reason".to_owned(),
                    "packed_partial_download_not_supported".to_owned(),
                ));
                return Err(error);
            }
            let word_count = u64::try_from(word_bytes.len() / 4).unwrap_or(u64::MAX);
            let read_bytes = word_count.checked_mul(4).ok_or_else(|| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "packed tensor readback overflows its byte length",
                )
            })?;
            let backing_before = data.backing_bytes();
            let read_started = std::time::Instant::now();
            let read = self.session.read(handle, 0, read_bytes);
            self.transfer_timing.read_api_ns = self.transfer_timing.read_api_ns.saturating_add(
                u64::try_from(read_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
            let bytes = self.settled_result(read, span)?;
            self.peak_host_transfer_staging_bytes =
                self.peak_host_transfer_staging_bytes.max(bytes.capacity());
            if !data.packed_write_word_bytes_le(0, &bytes) {
                let mut error = missing_fact(
                    span,
                    E_DEVICE_UNSUPPORTED,
                    "packed tensor readback could not write its word backing",
                );
                error.args.push((
                    "reason".to_owned(),
                    "packed_tensor_readback_write_failed".to_owned(),
                ));
                return Err(error);
            }
            self.account_twin_materialization(&data, backing_before);
            self.transfers.downloads += 1;
            self.transfers.typed_downloads += 1;
            self.transfers.downloaded_elements += word_count;
            self.transfers.downloaded_bytes += read_bytes;
            return Ok(true);
        }
        // The write landing the read bytes is where a fresh output's deferred
        // zeros materialize; the dispatcher accounts the growth once.
        let backing_before = data.backing_bytes();
        let width = kind.width();
        let read_bytes = ((end - range.start) * width) as u64;
        let read_started = std::time::Instant::now();
        if read_bytes >= CHUNKED_DOWNLOAD_THRESHOLD_BYTES {
            self.download_chunked(
                handle,
                range.start,
                read_bytes,
                kind,
                &data,
                span,
                read_started,
            )?;
            return Ok(true);
        }
        let read = self
            .session
            .read(handle, (range.start * width) as u64, read_bytes);
        self.transfer_timing.read_api_ns = self
            .transfer_timing
            .read_api_ns
            .saturating_add(u64::try_from(read_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let bytes = self.settled_result(read, span)?;
        self.peak_host_transfer_staging_bytes =
            self.peak_host_transfer_staging_bytes.max(bytes.capacity());
        if backing_is_typed_for(kind, &data) && data.write_le_bytes(range.start..end, &bytes) {
            self.account_twin_materialization(&data, backing_before);
            self.transfers.downloads += 1;
            self.transfers.typed_downloads += 1;
            self.transfers.downloaded_elements += (end - range.start) as u64;
            self.transfers.downloaded_bytes += read_bytes;
            return Ok(true);
        }
        if kind.record_size().is_some() {
            return Err(not_yet(
                span,
                "record tensor readback needs a record-typed host backing of the same row width",
            ));
        }
        let values = kind
            .decode(&bytes)
            .map_err(|refusal| not_yet(span, refusal.message))?;
        let mut decoded_staging_bytes = bytes.capacity().saturating_add(
            values
                .capacity()
                .saturating_mul(std::mem::size_of::<Value>()),
        );
        if let Some(lanes) = kind.lanes {
            decoded_staging_bytes = decoded_staging_bytes.saturating_add(
                values
                    .len()
                    .saturating_mul(usize::from(lanes))
                    .saturating_mul(std::mem::size_of::<Value>()),
            );
        }
        self.peak_host_transfer_staging_bytes = self
            .peak_host_transfer_staging_bytes
            .max(decoded_staging_bytes);
        self.transfers.downloads += 1;
        self.transfers.downloaded_elements += values.len() as u64;
        self.transfers.downloaded_bytes += read_bytes;
        for (offset, value) in values.iter().enumerate() {
            data.set(range.start + offset, value);
        }
        self.account_twin_materialization(&data, backing_before);
        Ok(true)
    }

    /// Read a large range through [`DeviceSession::read_chunked`], applying
    /// every piece to the backing as it completes, then commit with
    /// [`DeviceSession::sync`] so the download stays the read that observes
    /// queued device work.
    ///
    /// Typed storage takes each piece's little-endian bytes directly; other
    /// scalar/vector storage decodes each piece element-wise. The transfer
    /// receipt counts one download, the whole byte length, and the staged peak
    /// of one piece, as the blocking path does for the whole range. Record rows
    /// require a matching typed backing or fail with `E_DEVICE_UNSUPPORTED`
    /// before any device I/O.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn download_chunked(
        &mut self,
        handle: SessionHandle,
        start: usize,
        read_bytes: u64,
        kind: ElementKind,
        data: &DenseCell,
        span: Span,
        read_started: std::time::Instant,
    ) -> Result<(), RunnerError> {
        let typed = backing_is_typed_for(kind, data);
        if !typed && kind.record_size().is_some() {
            return Err(not_yet(
                span,
                "record tensor readback needs a record-typed host backing of the same row width",
            ));
        }
        let width = kind.width();
        let width_bytes = width as u64;
        // Never split an element, including a record wider than the target chunk.
        let chunk_bytes = (DOWNLOAD_CHUNK_BYTES / width_bytes).max(1) * width_bytes;
        let offset_bytes = (start * width) as u64;
        let mut write_failed = false;
        let mut decode_refusal = None;
        let backing_before = data.backing_bytes();
        let mut staged_peak_bytes = 0usize;
        let mut downloaded_elements = 0u64;
        let result = {
            let mut sink = |piece_offset: u64, bytes: &[u8]| {
                let piece_start = start
                    + usize::try_from(piece_offset.saturating_sub(offset_bytes)).unwrap_or(0)
                        / width;
                let mut staged = bytes.len();
                if typed {
                    let piece_end = piece_start + bytes.len() / width;
                    if !data.write_le_bytes(piece_start..piece_end, bytes) {
                        write_failed = true;
                    }
                    downloaded_elements = downloaded_elements
                        .saturating_add(u64::try_from(piece_end - piece_start).unwrap_or(u64::MAX));
                } else {
                    let values = match kind.decode(bytes) {
                        Ok(values) => values,
                        Err(refusal) => {
                            decode_refusal = Some(refusal);
                            return;
                        }
                    };
                    downloaded_elements = downloaded_elements
                        .saturating_add(u64::try_from(values.len()).unwrap_or(u64::MAX));
                    staged = staged.saturating_add(
                        values
                            .capacity()
                            .saturating_mul(std::mem::size_of::<Value>()),
                    );
                    if let Some(lanes) = kind.lanes {
                        staged = staged.saturating_add(
                            values
                                .len()
                                .saturating_mul(usize::from(lanes))
                                .saturating_mul(std::mem::size_of::<Value>()),
                        );
                    }
                    for (index, value) in values.iter().enumerate() {
                        data.set(piece_start + index, value);
                    }
                }
                staged_peak_bytes = staged_peak_bytes.max(staged);
            };
            let read =
                self.session
                    .read_chunked(handle, offset_bytes, read_bytes, chunk_bytes, &mut sink);
            self.settled_result(read, span)
        };
        self.transfer_timing.read_api_ns = self
            .transfer_timing
            .read_api_ns
            .saturating_add(u64::try_from(read_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        result?;
        if let Some(refusal) = decode_refusal {
            return Err(not_yet(span, refusal.message));
        }
        if write_failed {
            return Err(not_yet(
                span,
                "typed tensor readback could not write host backing",
            ));
        }
        self.peak_host_transfer_staging_bytes =
            self.peak_host_transfer_staging_bytes.max(staged_peak_bytes);
        self.transfers.downloads += 1;
        if typed {
            self.transfers.typed_downloads += 1;
        }
        self.transfers.downloaded_elements += downloaded_elements;
        self.transfers.downloaded_bytes += read_bytes;
        self.account_twin_materialization(data, backing_before);
        let synced = self.session.sync();
        self.settled_result(synced, span)
    }

    /// Add to `Self::host_fresh_output_bytes` whatever backing bytes the
    /// cell gained since `before`: a fresh output twin's deferred zeros
    /// materialize at the download that first writes it, never at launch.
    fn account_twin_materialization(&mut self, cell: &DenseCell, before: usize) {
        let grown = cell.backing_bytes().saturating_sub(before);
        self.host_fresh_output_bytes = self
            .host_fresh_output_bytes
            .saturating_add(u64::try_from(grown).unwrap_or(u64::MAX));
    }
}

/// Convert bound device extents to host shape coordinates, saturating at `i64::MAX`.
///
/// Used for placement decisions; this conversion itself neither validates a shape nor allocates
/// tensor storage. Fresh tensor construction separately checks its shape/backing agreement.
pub(super) fn dims_of(shape: &[u64]) -> Vec<i64> {
    shape
        .iter()
        .map(|extent| i64::try_from(*extent).unwrap_or(i64::MAX))
        .collect()
}

struct EncodedBacking<'a> {
    bytes: u64,
    kind: ElementKind,
    data: &'a DenseCell,
}

impl BackingSource for EncodedBacking<'_> {
    fn byte_len(&self) -> u64 {
        self.bytes
    }

    fn is_deferred_zeros(&self) -> bool {
        self.data.is_deferred_zeros()
    }

    fn with_typed_bytes<R>(&self, use_bytes: impl FnOnce(Cow<'_, [u8]>) -> R) -> Option<R> {
        if !backing_is_typed_for(self.kind, self.data) {
            return None;
        }
        self.data.with_le_bytes(0..self.data.len(), use_bytes)
    }
}

/// Encode slab shares or fall back to whole-backing element-wise encoding.
fn upload_encoded(
    transfer: &mut BackingTransfer<'_>,
    handle: SessionHandle,
    kind: ElementKind,
    data: &DenseCell,
    shares: Option<&[u64]>,
    span: Span,
) -> Result<bool, RunnerError> {
    if let Some(shares) = shares {
        return upload_shares(
            transfer.session,
            handle,
            kind,
            data,
            shares,
            span,
            transfer.write_api_ns,
            transfer.peak_staging_bytes,
        );
    }
    let (bytes, typed, auxiliary_staging_bytes) = encode_upload(kind, data, span)?;
    *transfer.peak_staging_bytes = (*transfer.peak_staging_bytes)
        .max(bytes.capacity().saturating_add(auxiliary_staging_bytes));
    transfer
        .write(handle, 0, &bytes)
        .map_err(|e| device_error(span, &e))?;
    Ok(typed)
}

/// Upload a slab in partition order, skipping zero-byte shares.
///
/// `shares` must be whole-element byte lengths whose sum covers the backing; each share starts
/// at the cumulative preceding length. Matching typed/value storage stages only that range.
/// A representation requiring whole-backing conversion is encoded whole and sliced, with both
/// temporary capacities counted. Returns whether all nonempty shares used typed encoding
/// (vacuously true for all-empty shares). Range conversion and session errors propagate.
#[allow(clippy::too_many_arguments)]
pub(super) fn upload_shares(
    session: &mut DeviceSession,
    handle: SessionHandle,
    kind: ElementKind,
    data: &DenseCell,
    shares: &[u64],
    span: Span,
    write_api_ns: &mut u64,
    peak_staging_bytes: &mut usize,
) -> Result<bool, RunnerError> {
    // Shares are expressed in bytes but the range encoder interprets them as
    // logical elements. Packed rows have padding, so refuse before any write.
    if data.packed_facts().is_some() {
        let mut error = missing_fact(
            span,
            E_DEVICE_UNSUPPORTED,
            "packed slab shares are unsupported",
        );
        error
            .args
            .push(("reason".to_owned(), "packed_slab_shares_not_yet".to_owned()));
        return Err(error);
    }
    let width = kind.width() as u64;
    let mut typed_all = true;
    let mut start = 0u64;
    for share in shares {
        let (lo, hi) = (start, start + share);
        start = hi;
        if lo == hi {
            continue;
        }
        let range = usize::try_from(lo / width)
            .ok()
            .zip(usize::try_from(hi / width).ok())
            .map(|(lo, hi)| lo..hi)
            .ok_or_else(|| missing_fact(span, E_INVALID_ARGS, "slab share exceeds the host"))?;
        let (bytes, typed, auxiliary) = encode_upload_range(kind, data, range, span)?;
        typed_all &= typed;
        *peak_staging_bytes = (*peak_staging_bytes).max(bytes.capacity().saturating_add(auxiliary));
        let write_started = std::time::Instant::now();
        let result = session
            .write(handle, lo, &bytes)
            .map_err(|e| device_error(span, &e));
        *write_api_ns = write_api_ns
            .saturating_add(u64::try_from(write_started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        result?;
    }
    Ok(typed_all)
}

/// Encode a valid backing-element range, returning bytes, typed-path status, and extra capacity.
///
/// The caller must provide an in-bounds range with byte products that fit `usize`. A mismatched
/// typed representation may require whole-backing conversion before slicing; its temporary byte
/// capacity is included alongside any boxed-value staging in the third result component.
fn encode_upload_range(
    kind: ElementKind,
    data: &DenseCell,
    range: std::ops::Range<usize>,
    span: Span,
) -> Result<(Vec<u8>, bool, usize), RunnerError> {
    let expected_len = range.len() * kind.width();
    if backing_is_typed_for(kind, data)
        && let Some(bytes) = data.as_le_bytes(range.clone())
        && bytes.len() == expected_len
    {
        return Ok((bytes, true, 0));
    }
    let encoded = data.with_values(|values| {
        let mut bytes = Vec::with_capacity(expected_len);
        kind.encode(values.get(range.clone())?, &mut bytes)?;
        Some(bytes)
    });
    if let Some(Some(bytes)) = encoded {
        return Ok((bytes, false, 0));
    }
    // A typed backing of another width: only a whole-tensor encode reads it.
    let (whole, typed, auxiliary) = encode_upload(kind, data, span)?;
    let from = range.start * kind.width();
    let bytes = whole[from..from + expected_len].to_vec();
    Ok((bytes, typed, whole.capacity().saturating_add(auxiliary)))
}

pub(super) fn tensor_encoding_error(span: Span) -> RunnerError {
    let mut error = missing_fact(
        span,
        E_DEVICE_UNSUPPORTED,
        "tensor element does not fit the device type",
    );
    error.args.push((
        "reason".to_owned(),
        "tensor_element_does_not_fit_device_type".to_owned(),
    ));
    error
}

/// Encode one tensor backing into its upload bytes, sized for its element
/// kind; an element that does not fit the device type fails closed. The typed
/// byte view is used only when its scalar representation exactly matches the
/// device kind and its byte width matches; equal-width kinds are not aliases.
/// The auxiliary capacity covers any temporary `Vec<Value>` used by fallback
/// encoding while the byte staging buffer is also live.
pub(super) fn encode_upload(
    kind: ElementKind,
    data: &DenseCell,
    span: Span,
) -> Result<(Vec<u8>, bool, usize), RunnerError> {
    if let ScalarKind::PackedWord { bits, signed } = kind.scalar {
        if kind.lanes.is_some() {
            return Err(tensor_encoding_error(span));
        }
        return encode_packed_upload(bits, signed, data, span);
    }
    let expected_len = data.len() * kind.width();
    if backing_is_typed_for(kind, data)
        && let Some(bytes) = data.as_le_bytes(0..data.len())
        && bytes.len() == expected_len
    {
        return Ok((bytes, true, 0));
    }

    let mut bytes = Vec::with_capacity(expected_len);
    let auxiliary_staging_bytes =
        encode_backing(kind, data, &mut bytes).ok_or_else(|| tensor_encoding_error(span))?;
    Ok((bytes, false, auxiliary_staging_bytes))
}

/// Stage one packed tensor backing as its whole little-endian word image.
///
/// The image is the row-padded word buffer (`packed_tensor_word_count` words of
/// four bytes each), never one word per logical element: row padding makes the
/// two lengths differ. The backing must carry the same width and signedness;
/// a whole word image cannot be derived element by element, so an incompatible
/// backing fails closed instead of falling back to a per-element codec.
fn encode_packed_upload(
    bits: u8,
    signed: bool,
    data: &DenseCell,
    span: Span,
) -> Result<(Vec<u8>, bool, usize), RunnerError> {
    let typed = data
        .packed_facts()
        .is_some_and(|facts| facts.bits == bits && facts.signed == signed);
    if !typed {
        let mut error = missing_fact(
            span,
            E_DEVICE_UNSUPPORTED,
            "packed tensor element requires packed word backing",
        );
        error.args.push((
            "reason".to_owned(),
            "packed_tensor_backing_not_packed".to_owned(),
        ));
        return Err(error);
    }
    let word_count = data
        .with_words_b32(<[u32]>::len)
        .ok_or_else(|| tensor_encoding_error(span))?;
    let byte_len = word_count.checked_mul(4).ok_or_else(|| {
        missing_fact(
            span,
            E_INVALID_ARGS,
            "packed tensor upload overflows its byte length",
        )
    })?;
    let bytes = data
        .with_packed_word_bytes_le(<[u8]>::to_vec)
        .or_else(|| data.to_bytes_le_be(false))
        .ok_or_else(|| tensor_encoding_error(span))?;
    if bytes.len() != byte_len {
        return Err(tensor_encoding_error(span));
    }
    Ok((bytes, true, 0))
}

/// Tensor alias evidence independent of device allocation or residency state.
///
/// Backing allocation identity detects overlap before upload and remains stable across relayouts.
/// Views of that backing may expose disjoint byte ranges; only an overlapping pair with at least
/// one written binding is refused. No raw pointer is dereferenced by the check.
struct BindingExtent {
    /// Original argument position, retained for structured error arguments.
    arg_index: usize,
    /// Allocation identity only; never dereferenced through this raw pointer.
    backing: *const DenseCell,
    /// Half-open byte range in the backing, not coordinates relative to the view.
    bytes: std::ops::Range<u64>,
    /// True for both write-only and read-write resource access.
    written: bool,
}

/// Convert one tensor's call-site dimensions to the dispatcher shape representation.
pub(super) fn call_shape_from_dims(dims: &[i64]) -> Option<Vec<u64>> {
    dims.iter()
        .map(|extent| u64::try_from(*extent).ok())
        .collect()
}

/// Call-site shape shared by streaming's pre-pass and ordinary argument binding.
pub(super) fn call_shape(value: Option<&Value>, resource: &DeviceResource) -> Option<Vec<u64>> {
    match value {
        Some(Value::Tensor(tensor)) => call_shape_from_dims(&tensor.borrow().shape),
        Some(
            Value::Int(_) | Value::UInt(_) | Value::Float(_) | Value::Bool(_) | Value::Vector(_),
        ) => Some(vec![1]),
        Some(Value::Unit) | None => resource.version.shape.clone(),
        Some(_) => None,
    }
}

/// Select the same KIR class used by launch encoding, given the call's resource shapes.
pub(super) fn select_kir_class_index(
    classes: &[KirClass],
    unit: &KernelUnit,
    shapes: &[Vec<u64>],
    extents: &mut radix_kir::ExtentBindings,
) -> Result<usize, String> {
    fill_kir_extents(&unit.resources, shapes, extents)?;
    radix_kir::select_resolved(classes.iter().map(|class| &class.resolved), extents)
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "no class admits this call".to_owned())
}

/// How many genus parameters are bound below `binding`.
pub(super) fn genus_below(genus_bindings: &[u32], binding: u32) -> usize {
    genus_bindings.iter().filter(|b| **b < binding).count()
}

pub(super) fn resolve_resource_source_slot(
    slot: usize,
    resource: &DeviceResource,
    sources: Option<&[Option<ResourceSource>]>,
    genus_bindings: &[u32],
) -> ResourceSource {
    if let Some(Some(source)) = sources.and_then(|rows| rows.get(slot)) {
        return *source;
    }
    ResourceSource {
        param_index: slot + genus_below(genus_bindings, resource.binding.binding),
        field: None,
    }
}

pub(super) fn resolve_resource_value(
    slot: usize,
    resource: &DeviceResource,
    args: &[Value],
    sources: Option<&[Option<ResourceSource>]>,
    genus_bindings: &[u32],
) -> Option<(usize, Value)> {
    let source = resolve_resource_source_slot(slot, resource, sources, genus_bindings);
    let arg = args.get(source.param_index)?;
    let value = match source.field {
        None => arg.clone(),
        Some(field) => match arg {
            Value::Struct(_, fields) => fields.borrow().get(&field).cloned()?,
            _ => return None,
        },
    };
    Some((source.param_index, value))
}

pub(super) fn mark_written_value_residency(
    value: &Value,
    token: DeviceToken,
    hook: &ResidencyHook,
) {
    match value {
        Value::Tensor(tensor) => {
            let borrow = tensor.borrow();
            if borrow.device_residency().map(|(t, _)| t) == Some(token) {
                borrow.mark_device_resident(token, Rc::clone(hook), false);
            }
        }
        Value::Struct(_, fields) => {
            for field in fields.borrow().values() {
                mark_written_value_residency(field, token, hook);
            }
        }
        _ => {}
    }
}

fn push_binding_extent(
    extents: &mut Vec<BindingExtent>,
    arg_index: usize,
    slot: usize,
    resource: &DeviceResource,
    kinds: &[Result<ElementKind, UnsupportedElement>],
    tensor: &Rc<RefCell<TensorValue>>,
) {
    let tensor = tensor.borrow();
    let kind = kinds.get(slot).and_then(|kind| kind.as_ref().ok());
    let width = kind.map_or(1, |kind| kind.width()) as u64;
    // A packed binding addresses its whole little-endian word image: row
    // padding makes that span `packed_tensor_word_count * 4`, never logical
    // elements times a scalar width.
    if matches!(
        kind.map(|kind| kind.scalar),
        Some(ScalarKind::PackedWord { .. })
    ) {
        let bytes = tensor
            .data
            .with_words_b32(<[u32]>::len)
            .and_then(|words| u64::try_from(words).ok())
            .and_then(|words| words.checked_mul(4))
            .unwrap_or(u64::MAX);
        extents.push(BindingExtent {
            arg_index,
            backing: Arc::as_ptr(&tensor.data),
            bytes: 0..bytes,
            written: resource.access != MirKernelResourceAccess::Read,
        });
        return;
    }
    // A non-contiguous view has no single bound byte range. Use the whole
    // backing conservatively when checking it against writable arguments.
    let backing_len = tensor.data.len();
    let (first, count) = match usize::try_from(tensor.offset) {
        Ok(first) if tensor.is_contiguous() => (first, tensor.logical_len().unwrap_or(backing_len)),
        _ => (0, backing_len),
    };
    let first = first.min(backing_len);
    let count = count.min(backing_len - first);
    extents.push(BindingExtent {
        arg_index,
        backing: Arc::as_ptr(&tensor.data),
        bytes: first as u64 * width..(first + count) as u64 * width,
        written: resource.access != MirKernelResourceAccess::Read,
    });
}

/// Refuse the launch when a written tensor binding's byte range
/// overlaps any other tensor binding's range on the same backing storage
/// (`E_INVALID_ARGS`, naming both argument positions and the kernel). This is
/// the per-launch check that makes `noalias` on every device binding sound.
/// Two read-only bindings of one backing are fine, and so are disjoint ranges
/// of one backing even when one is written. The ranges are the bound ranges
/// (offset plus counted span), not the whole backings.
pub(super) fn refuse_written_overlap(
    unit: &KernelUnit,
    kinds: &[Result<ElementKind, UnsupportedElement>],
    tensors: &[usize],
    args: &[Value],
    genus_bindings: &[u32],
    sources: Option<&[Option<ResourceSource>]>,
    span: Span,
) -> Result<(), RunnerError> {
    let mut extents: Vec<BindingExtent> = Vec::with_capacity(unit.resources.len());
    if let Some(sources) = sources {
        for (slot, resource) in unit.resources.iter().enumerate() {
            let Some((arg_index, Value::Tensor(tensor))) =
                resolve_resource_value(slot, resource, args, Some(sources), genus_bindings)
            else {
                continue;
            };
            push_binding_extent(&mut extents, arg_index, slot, resource, kinds, &tensor);
        }
    } else {
        for &arg_index in tensors {
            // A scalar parameter is also a resource, so the slot is the argument
            // position, not the tensor ordinal.
            // A genus parameter is not a data resource: the resource slot is the
            // argument position minus the genus parameters declared before it.
            let binding = u32::try_from(arg_index).map_err(|_| {
                missing_fact(
                    span,
                    E_INVALID_ARGS,
                    "tensor argument index exceeds the device binding range",
                )
            })?;
            let slot = arg_index - genus_below(genus_bindings, binding);
            let (Value::Tensor(tensor), Some(resource)) =
                (&args[arg_index], unit.resources.get(slot))
            else {
                continue;
            };
            push_binding_extent(&mut extents, arg_index, slot, resource, kinds, tensor);
        }
    }
    for (i, a) in extents.iter().enumerate() {
        for b in &extents[i + 1..] {
            let overlap = a.backing == b.backing
                && a.bytes.start < b.bytes.end
                && b.bytes.start < a.bytes.end;
            if overlap && (a.written || b.written) {
                let mut error = missing_fact(
                    span,
                    E_INVALID_ARGS,
                    format!(
                        "kernel `{}`: written argument overlaps another argument on the same backing storage (arguments {} and {})",
                        unit.entry, a.arg_index, b.arg_index
                    ),
                );
                error.args.extend([
                    ("kernel".to_owned(), unit.entry.clone()),
                    ("argument".to_owned(), a.arg_index.to_string()),
                    ("overlapping_argument".to_owned(), b.arg_index.to_string()),
                ]);
                return Err(error);
            }
        }
    }
    Ok(())
}
