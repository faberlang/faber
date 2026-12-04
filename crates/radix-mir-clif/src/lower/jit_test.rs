//! The implicit return area of the `enable_multi_ret_implicit_sret` flag: a
//! signature with more return values than the host has return registers
//! compiles and round-trips its values.

use super::*;
use crate::lower::check_runtime_boundary;
use cranelift_codegen::ir::{AbiParam, InstBuilder, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{Linkage, Module, default_libcall_names};
use cranelift_object::{ObjectBuilder, ObjectModule};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirCaptureMode, MirClosureCapture, MirClosureEnvironment,
    MirClosureEnvironmentId, MirClosureValue, MirCollectionOp, MirConstant, MirConversion,
    MirConversionFlavor, MirFunction, MirFunctionId, MirHostLaneCaptureMode, MirHostLaneLaunch,
    MirIntrinsic, MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirParam, MirParamMode,
    MirPlace, MirPlaceBase, MirProgram, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirUnOp,
    MirValue, MirValueId, MirValueKind,
};
use radix_types::{MirMathFunction, NumericWidth, Primitive, TypeTable};
use std::process::Command;
use std::sync::atomic::{AtomicI64, Ordering};

/// Ten integer returns overflow every host's integer return-register budget
/// (x86-64 `SystemV` returns in two, arm64 in eight), so the callee hands them
/// back through the hidden return area the flag installs. Without the flag
/// the same module fails to compile with "Too many return values to fit in
/// registers", the x86-64 failure this guards against: the flag is what lets
/// a failable Faber function return status, result and error payload. The non-PIC JIT run
/// compares every return by position; the PIC route is compiled to an object only because the
/// arm64 JIT rejects `is_pic=true`.
#[test]
fn return_values_beyond_the_register_budget_round_trip() {
    let values: Vec<i64> = (0..10).map(|index| i64::from(index) * 7 + 1).collect();
    round_trip_values(&values, false);
    compile_position_independent_object(&values);
}

fn compile_position_independent_object(values: &[i64]) {
    let isa = host_isa(true).expect("host isa");
    let builder = ObjectBuilder::new(isa, "multi-return-test", default_libcall_names())
        .expect("object builder");
    let mut module = ObjectModule::new(builder);
    let mut inner_signature = module.make_signature();
    inner_signature
        .returns
        .extend(values.iter().map(|_| AbiParam::new(types::I64)));
    let inner = module
        .declare_function("multi_return_callee", Linkage::Export, &inner_signature)
        .expect("declare inner");
    let mut context = module.make_context();
    context.func.signature = inner_signature;
    {
        let mut builder_context = FunctionBuilderContext::new();
        let mut function = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = function.create_block();
        function.switch_to_block(block);
        let returns = values
            .iter()
            .map(|value| function.ins().iconst(types::I64, *value))
            .collect::<Vec<_>>();
        function.ins().return_(&returns);
        function.seal_all_blocks();
        function.finalize(module.isa().frontend_config());
    }
    module
        .define_function(inner, &mut context)
        .expect("define inner");

    let mut entry_signature = module.make_signature();
    entry_signature.returns.push(AbiParam::new(types::I64));
    let entry = module
        .declare_function("multi_return_entry", Linkage::Export, &entry_signature)
        .expect("declare entry");
    let mut context = module.make_context();
    context.func.signature = entry_signature;
    {
        let mut builder_context = FunctionBuilderContext::new();
        let mut function = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = function.create_block();
        function.switch_to_block(block);
        let reference = module.declare_func_in_func(inner, function.func);
        let call = function.ins().call(reference, &[]);
        let mut weighted = function.ins().iconst(types::I64, 0);
        for (index, result) in function.inst_results(call).to_vec().into_iter().enumerate() {
            let weight = function.ins().iconst(
                types::I64,
                i64::try_from(index + 1).expect("fixture return index fits i64"),
            );
            let term = function.ins().imul(result, weight);
            weighted = function.ins().iadd(weighted, term);
        }
        function.ins().return_(&[weighted]);
        function.seal_all_blocks();
        function.finalize(module.isa().frontend_config());
    }
    module
        .define_function(entry, &mut context)
        .expect("define entry");
    let bytes = module.finish().emit().expect("emit PIC object");
    assert_ne!(bytes.len(), 0);
}

/// A failable scalar MIR body lowers to status, result, and error-payload returns. Unlike the
/// direct Cranelift fixtures, this exercises `lower_program` and its production `lower_module`
/// path, so the failable ABI stays covered by the actual MIR lowerer.
#[test]
fn failable_mir_multi_return_lowers_through_the_production_path() {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        42,
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: integer,
            error_ty: Some(integer),
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    let object = lower_program(&input).expect("failable MIR compiles with its three-value ABI");
    assert_ne!(object.len(), 0);
}

#[test]
fn runtime_boundary_rejects_imported_multi_return_signature() {
    let isa = host_isa(true).expect("host isa");
    let builder =
        ObjectBuilder::new(isa, "boundary-test", default_libcall_names()).expect("object builder");
    let mut module = ObjectModule::new(builder);
    let mut signature = module.make_signature();
    signature.returns.push(AbiParam::new(types::I64));
    signature.returns.push(AbiParam::new(types::I64));
    module
        .declare_function("imported_multi_return", Linkage::Import, &signature)
        .expect("declare import");

    let decline = check_runtime_boundary(&module, &FxHashSet::default())
        .expect_err("must reject runtime multi-return");
    assert!(decline.shape.contains("runtime boundary multi-return"));
}

#[test]
fn runtime_boundary_rejects_local_multi_return_address() {
    let isa = host_isa(true).expect("host isa");
    let builder = ObjectBuilder::new(isa, "local-address-boundary-test", default_libcall_names())
        .expect("object builder");
    let mut module = ObjectModule::new(builder);
    let mut signature = module.make_signature();
    signature.returns.push(AbiParam::new(types::I64));
    signature.returns.push(AbiParam::new(types::I64));
    let local = module
        .declare_function("local_callback", Linkage::Local, &signature)
        .expect("declare local callback");
    let mut import_signature = module.make_signature();
    import_signature
        .params
        .push(AbiParam::new(module.isa().pointer_type()));
    let import = module
        .declare_function(
            "runtime_accept_callback",
            Linkage::Import,
            &import_signature,
        )
        .expect("declare runtime import");
    define_address_passing_caller(&mut module, local, import);
    let mut addresses = FxHashSet::default();
    addresses.insert(local);

    let decline = check_runtime_boundary(&module, &addresses)
        .expect_err("a local callback passed to runtime must be rejected");
    assert!(decline.shape.contains("runtime boundary multi-return"));
}

#[test]
fn runtime_boundary_allows_unaddressed_local_multi_return_signature() {
    let isa = host_isa(true).expect("host isa");
    let builder = ObjectBuilder::new(isa, "local-multi-return-test", default_libcall_names())
        .expect("object builder");
    let mut module = ObjectModule::new(builder);
    let mut signature = module.make_signature();
    signature.returns.push(AbiParam::new(types::I64));
    signature.returns.push(AbiParam::new(types::I64));
    module
        .declare_function("internal_multi_return", Linkage::Local, &signature)
        .expect("declare local function");

    check_runtime_boundary(&module, &FxHashSet::default())
        .expect("internal multi-return functions remain supported");
}

#[test]
fn runtime_boundary_allows_single_return_local_address() {
    let isa = host_isa(true).expect("host isa");
    let builder = ObjectBuilder::new(isa, "single-local-address-test", default_libcall_names())
        .expect("object builder");
    let mut module = ObjectModule::new(builder);
    let mut signature = module.make_signature();
    signature.returns.push(AbiParam::new(types::I64));
    let local = module
        .declare_function("single_return_entry", Linkage::Local, &signature)
        .expect("declare local entry");
    let mut import_signature = module.make_signature();
    import_signature
        .params
        .push(AbiParam::new(module.isa().pointer_type()));
    let import = module
        .declare_function("runtime_accept_entry", Linkage::Import, &import_signature)
        .expect("declare runtime import");
    define_address_passing_caller(&mut module, local, import);
    let mut addresses = FxHashSet::default();
    addresses.insert(local);

    check_runtime_boundary(&module, &addresses)
        .expect("single-return runtime callback remains supported");
}

fn define_address_passing_caller(module: &mut ObjectModule, local: FuncId, import: FuncId) {
    let signature = module.make_signature();
    let caller = module
        .declare_function("address_passing_caller", Linkage::Local, &signature)
        .expect("declare caller");
    let mut context = module.make_context();
    context.func.signature = signature;
    let mut builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = builder.create_block();
        builder.switch_to_block(block);
        let local_ref = module.declare_func_in_func(local, builder.func);
        let import_ref = module.declare_func_in_func(import, builder.func);
        let address = builder
            .ins()
            .func_addr(module.isa().pointer_type(), local_ref);
        builder.ins().call(import_ref, &[address]);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize(module.isa().frontend_config());
    }
    module
        .define_function(caller, &mut context)
        .expect("define address-passing caller");
}

fn round_trip_values(values: &[i64], position_independent: bool) {
    let isa = host_isa(position_independent).expect("host isa");
    let builder = JITBuilder::with_isa(isa, default_libcall_names());
    let mut module = JITModule::new(builder);

    let mut inner_signature = module.make_signature();
    for _ in values {
        inner_signature.returns.push(AbiParam::new(types::I64));
    }
    let inner = module
        .declare_anonymous_function(&inner_signature)
        .expect("declare inner");
    let mut context = module.make_context();
    context.func.signature = inner_signature;
    {
        let mut builder_context = FunctionBuilderContext::new();
        let mut function = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = function.create_block();
        function.switch_to_block(block);
        let returns = values
            .iter()
            .map(|value| function.ins().iconst(types::I64, *value))
            .collect::<Vec<_>>();
        function.ins().return_(&returns);
        function.seal_all_blocks();
        function.finalize(module.isa().frontend_config());
    }
    module
        .define_function(inner, &mut context)
        .expect("define inner");

    let pointer_type = module.isa().pointer_type();
    let mut entry_signature = module.make_signature();
    entry_signature.params.push(AbiParam::new(pointer_type));
    let entry = module
        .declare_anonymous_function(&entry_signature)
        .expect("declare entry");
    let mut context = module.make_context();
    context.func.signature = entry_signature;
    {
        let mut builder_context = FunctionBuilderContext::new();
        let mut function = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = function.create_block();
        function.append_block_params_for_function_params(block);
        function.switch_to_block(block);
        let output = function.block_params(block)[0];
        let reference = module.declare_func_in_func(inner, function.func);
        let call = function.ins().call(reference, &[]);
        for (index, result) in function.inst_results(call).to_vec().into_iter().enumerate() {
            let address = function.ins().iadd_imm_s(
                output,
                i64::try_from(index * 8).expect("fixture output offset fits i64"),
            );
            function.ins().store(
                cranelift_codegen::ir::MemFlagsData::new(),
                result,
                address,
                0,
            );
        }
        function.ins().return_(&[]);
        function.seal_all_blocks();
        function.finalize(module.isa().frontend_config());
    }
    module
        .define_function(entry, &mut context)
        .expect("define entry");
    module.finalize_definitions().expect("finalize definitions");

    let code = module.get_finalized_function(entry);
    // SAFETY: `entry` writes exactly `values.len()` i64s through its pointer parameter.
    let call: unsafe extern "C" fn(*mut i64) = unsafe { std::mem::transmute(code) };
    let mut actual = vec![0; values.len()];
    // SAFETY: `actual` has enough aligned writable space and the image remains alive in `module`.
    unsafe { call(actual.as_mut_ptr()) };
    assert_eq!(
        actual, values,
        "position_independent={position_independent}"
    );
}

/// x86-64 only: the arm64 JIT is non-PIC and its page-relative data references have the same
/// 2 GiB reach limit, which this fixture would trip. See `jit_isa`.
#[cfg(target_arch = "x86_64")]
mod far_data {
    use super::*;
    use cranelift_jit::{ArenaMemoryProvider, BranchProtection, JITMemoryKind, JITMemoryProvider};

    /// Memory provider that puts everything but code more than 2 GiB past the first code allocation,
    /// the layout the system provider reaches by chance when the OS places separate mappings far apart.
    struct FarDataProvider {
        arena: ArenaMemoryProvider,
        spaced: bool,
    }

    impl JITMemoryProvider for FarDataProvider {
        fn allocate(
            &mut self,
            size: usize,
            align: u64,
            kind: JITMemoryKind,
        ) -> std::io::Result<*mut u8> {
            if !self.spaced && !matches!(kind, JITMemoryKind::Executable) {
                // An untouched read-only filler: address space only, no physical memory.
                self.spaced = true;
                self.arena
                    .allocate(FAR_GAP, 4096, JITMemoryKind::ReadOnly)?;
            }
            self.arena.allocate(size, align, kind)
        }

        unsafe fn free_memory(&mut self) {
            // SAFETY: forwarded to the arena under the caller's contract.
            unsafe { JITMemoryProvider::free_memory(&mut self.arena) };
        }

        fn finalize(
            &mut self,
            branch_protection: BranchProtection,
        ) -> cranelift_module::ModuleResult<()> {
            JITMemoryProvider::finalize(&mut self.arena, branch_protection)
        }
    }

    /// More than the 2 GiB a 4-byte PC-relative relocation reaches.
    const FAR_GAP: usize = 5 << 29;

    /// A module-local data object more than 2 GiB from the code that reads it is addressable by the
    /// production JIT ISA.
    ///
    /// Without PIC on x86-64, the address of a module-local symbol is a 4-byte RIP-relative
    /// relocation, and finalization panicked in `compiled_blob.rs` whenever the system memory provider
    /// put the data that far from the code, a layout-dependent fraction of real runs. This forces that
    /// layout. The data is reached through a GOT entry instead.
    #[test]
    fn local_data_beyond_two_gibibytes_resolves() {
        let provider = FarDataProvider {
            arena: ArenaMemoryProvider::new_with_size(FAR_GAP + (1 << 24)).expect("reserve arena"),
            spaced: false,
        };
        let isa = jit_isa().expect("jit isa");
        let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
        builder.memory_provider(Box::new(provider));
        let mut module = JITModule::new(builder);

        let data = module
            .declare_data("far_data", Linkage::Local, false, false)
            .expect("declare data");
        let mut signature = module.make_signature();
        signature.returns.push(AbiParam::new(types::I64));
        let entry = module
            .declare_anonymous_function(&signature)
            .expect("declare entry");
        let mut context = module.make_context();
        context.func.signature = signature;
        {
            let mut builder_context = FunctionBuilderContext::new();
            let mut function = FunctionBuilder::new(&mut context.func, &mut builder_context);
            let block = function.create_block();
            function.switch_to_block(block);
            let global = module.declare_data_in_func(data, function.func);
            let pointer_type = module.isa().pointer_type();
            let address = function.ins().symbol_value(pointer_type, global);
            let value = function.ins().load(
                types::I64,
                cranelift_codegen::ir::MemFlagsData::new(),
                address,
                0,
            );
            function.ins().return_(&[value]);
            function.seal_all_blocks();
            function.finalize(module.isa().frontend_config());
        }
        module
            .define_function(entry, &mut context)
            .expect("define entry");
        // Defined after the code, so the provider's first allocation is the code.
        let mut description = cranelift_module::DataDescription::new();
        description.define(0x1234_5678_u64.to_le_bytes().to_vec().into_boxed_slice());
        module.define_data(data, &description).expect("define data");
        module.finalize_definitions().expect("finalize definitions");

        let (data_address, _) = module.get_finalized_data(data);
        let code = module.get_finalized_function(entry);
        assert!(
            (data_address as usize).abs_diff(code as usize) > 1 << 31,
            "fixture must place the data beyond 32-bit PC-relative reach"
        );
        // SAFETY: `entry` takes no arguments and returns an `i64`; the image stays alive in `module`.
        let call: unsafe extern "C" fn() -> i64 = unsafe { std::mem::transmute(code) };
        // SAFETY: as above.
        assert_eq!(unsafe { call() }, 0x1234_5678);
    }
}

#[derive(Default)]
struct EmptyEntryProbe {
    tokens_installed: bool,
}

unsafe extern "C" fn probe_tokens(
    arena: *mut EmptyEntryProbe,
    _true_bytes: *const u8,
    _true_len: i64,
    _false_bytes: *const u8,
    _false_len: i64,
    _none_bytes: *const u8,
    _none_len: i64,
    _tuple_bytes: *const u8,
    _tuple_len: i64,
) {
    // SAFETY: the test supplies its live, exclusively borrowed probe as the hidden arena.
    unsafe { (*arena).tokens_installed = true };
}

#[test]
fn entryless_jit_image_marks_its_non_executable_shim() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let program = MirProgram {
        functions: Vec::new(),
    };
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let symbols = [(
        crate::abi::SET_DISPLAY_TOKENS.name,
        probe_tokens as *const u8,
    )];
    let jit = lower_program_jit(&input, &symbols).expect("entryless image emits");
    assert!(!jit.has_entry());
    let mut probe = EmptyEntryProbe::default();
    // SAFETY: the supplied token callback uses the hidden arena only as this live probe; the JIT
    // remains alive and no MIR body can access an actual runtime arena.
    assert_eq!(unsafe { (jit.incipit())((&raw mut probe).cast()) }, 0);
    assert!(probe.tokens_installed);

    let object = lower_program(&input).expect("entryless process object still emits");
    assert!(
        !object
            .windows(crate::abi::TRAP.name.len())
            .any(|bytes| bytes == crate::abi::TRAP.name.as_bytes())
    );
}

/// A value image hands the entry's integer result back as a runtime cell (the integer tag, then
/// the payload bits) and a unit entry declines by the named shape; the entry need not be an
/// unreferenced program entry, and the shim replaces the incipit.
#[test]
fn value_image_stores_the_entry_result_as_a_tagged_cell() {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let function = |ret: Option<MirOperand>, return_ty| MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(ret),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
    ];
    let image = |program: &MirProgram| {
        let input = ProgramInput {
            structs: &structs,
            program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        lower_program_jit_value(&input, &symbols)
    };

    let program = MirProgram {
        functions: vec![function(
            Some(MirOperand::Constant(MirConstant::Int(-9))),
            integer,
        )],
    };
    let jit = image(&program).expect("an integer-returning entry emits a value image");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert!(probe.tokens_installed);
    assert_eq!(cell, [crate::abi::TAG_INT, -9]);

    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let program = MirProgram {
        functions: vec![function(None, unit)],
    };
    let Err(decline) = image(&program) else {
        panic!("a unit entry has no value to hand back");
    };
    assert_eq!(decline.shape, crate::NO_VALUE_SHAPE);
}

unsafe extern "C" fn trap_value(_arena: *mut std::ffi::c_void, _text: *const u8, _len: i64) {}

/// Never called by the in-range boundary images; present so the emitted store
/// trap references resolve.
unsafe extern "C" fn trap_store_value(
    _arena: *mut std::ffi::c_void,
    _value: i64,
    _suffix: *const u8,
    _length: i64,
    _unsigned: i8,
) {
}
unsafe extern "C" fn trap_store_wide_value(
    _arena: *mut std::ffi::c_void,
    _low: i64,
    _high: i64,
    _suffix: *const u8,
    _length: i64,
    _unsigned: i8,
) {
    panic!("unexpected wide store trap")
}
/// A test list whose prefix is the shared [`radix_runtime_contract::clif_shapes::FaberClifListHeader`]
/// layout, so inline element access reads the same bytes a runtime list holds.
#[repr(C)]
struct TestList {
    header: radix_runtime_contract::clif_shapes::FaberClifListHeader,
    backing: Vec<radix_runtime_contract::clif_shapes::FaberClifListCell>,
}

impl TestList {
    fn new_boxed() -> *mut Self {
        let mut list = Box::new(Self {
            header: radix_runtime_contract::clif_shapes::FaberClifListHeader {
                items: std::ptr::null_mut(),
                len: 0,
                capacity: 0,
                wide_storage: std::ptr::null_mut(),
                wide_len: 0,
                wide_capacity: 0,
            },
            backing: Vec::new(),
        });
        list.sync();
        Box::into_raw(list)
    }

    fn sync(&mut self) {
        self.header.items = self.backing.as_mut_ptr();
        self.header.len = self.backing.len();
        self.header.capacity = self.backing.capacity();
    }

    fn push(&mut self, tag: i32, bits: i64) {
        self.backing
            .push(radix_runtime_contract::clif_shapes::FaberClifListCell { tag, _pad: 0, bits });
        self.sync();
    }

    fn get(&self, index: i64) -> i64 {
        self.backing[usize::try_from(index).expect("negative list index")].bits
    }

    fn set(&mut self, index: i64, tag: i32, bits: i64) {
        self.backing[usize::try_from(index).expect("negative list index")] =
            radix_runtime_contract::clif_shapes::FaberClifListCell { tag, _pad: 0, bits };
        self.sync();
    }
}

unsafe extern "C" fn list_new_value(_arena: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
    TestList::new_boxed().cast()
}
unsafe extern "C" fn list_push_value(
    _arena: *mut std::ffi::c_void,
    list: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) {
    // SAFETY: the handle came from `list_new_value` in this same call.
    unsafe { &mut *list.cast::<TestList>() }.push(tag, bits);
}
unsafe extern "C" fn list_get_value(
    _arena: *mut std::ffi::c_void,
    list: *mut std::ffi::c_void,
    index: i64,
) -> i64 {
    // SAFETY: the handle came from `list_new_value` in this same call.
    unsafe { &*list.cast::<TestList>() }.get(index)
}
unsafe extern "C" fn list_set_value(
    _arena: *mut std::ffi::c_void,
    list: *mut std::ffi::c_void,
    index: i64,
    tag: i32,
    bits: i64,
) {
    // SAFETY: the handle came from `list_new_value` in this same call.
    unsafe { &mut *list.cast::<TestList>() }.set(index, tag, bits);
}
#[repr(C)]
struct TestRecord {
    header: radix_runtime_contract::clif_shapes::FaberClifRecordHeader,
    backing: Vec<radix_runtime_contract::clif_shapes::FaberClifRecordField>,
}

impl TestRecord {
    fn new_boxed() -> *mut Self {
        let mut backing = Vec::new();
        let header = radix_runtime_contract::clif_shapes::FaberClifRecordHeader {
            fields: backing.as_mut_ptr(),
            len: backing.len(),
            capacity: backing.capacity(),
        };
        Box::into_raw(Box::new(Self { header, backing }))
    }

    fn set(&mut self, position: usize, name: *const u8, tag: i32, bits: i64) {
        if self.backing.len() <= position {
            self.backing.resize(
                position + 1,
                radix_runtime_contract::clif_shapes::FaberClifRecordField {
                    name,
                    tag: 0,
                    initialized: 0,
                    bits: 0,
                },
            );
        }
        self.backing[position] = radix_runtime_contract::clif_shapes::FaberClifRecordField {
            name,
            tag,
            initialized: 1,
            bits,
        };
        self.header.fields = self.backing.as_mut_ptr();
        self.header.len = self.backing.len();
        self.header.capacity = self.backing.capacity();
    }

    fn get(&self, position: usize) -> i64 {
        self.backing.get(position).map_or(0, |field| field.bits)
    }
}

unsafe extern "C" fn record_new_value(
    _arena: *mut std::ffi::c_void,
    _name: *mut std::ffi::c_void,
    _variant: i32,
) -> *mut std::ffi::c_void {
    TestRecord::new_boxed().cast()
}
unsafe extern "C" fn record_set_value(
    _arena: *mut std::ffi::c_void,
    record: *mut std::ffi::c_void,
    position: i64,
    text: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) {
    let position = usize::try_from(position).expect("record position");
    // SAFETY: the handle came from `record_new_value` in this same call.
    let record = unsafe { &mut *record.cast::<TestRecord>() };
    record.set(position, text.cast(), tag, bits);
}
unsafe extern "C" fn record_get_value(
    _arena: *mut std::ffi::c_void,
    record: *mut std::ffi::c_void,
    position: i64,
) -> i64 {
    let position = usize::try_from(position).expect("record position");
    // SAFETY: the handle came from `record_new_value` in this same call.
    let record = unsafe { &*record.cast::<TestRecord>() };
    record.get(position)
}

static LAST_TENSOR_MAP_OPERATION: AtomicI64 = AtomicI64::new(-1);

/// Open a root frame whose words the image may write; the test leaks it.
unsafe extern "C" fn frame_enter_value(_arena: *mut std::ffi::c_void, words: i64) -> *mut i64 {
    let count = usize::try_from(words).unwrap_or(0);
    Box::into_raw(vec![0_i64; count].into_boxed_slice()).cast::<i64>()
}

unsafe extern "C" fn frame_leave_value(_arena: *mut std::ffi::c_void, _base: *mut i64) {}

/// `TENSOR_MAP(handle, operation, kind) -> handle`, recording the operation and returning a
/// handle distinct from the zero an uninitialized tensor local starts with.
unsafe extern "C" fn tensor_map_value(
    _arena: *mut std::ffi::c_void,
    _handle: i64,
    operation: i64,
    _kind: i64,
) -> i64 {
    LAST_TENSOR_MAP_OPERATION.store(operation, Ordering::SeqCst);
    77
}

/// Run a production-lowered value image and return the entry cell it stores.
fn run_unit_parameter_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
) -> [i64; 2] {
    unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            trap_store_wide_value as *const u8,
        ),
        (crate::abi::LIST_NEW.name, list_new_value as *const u8),
        (crate::abi::LIST_PUSH.name, list_push_value as *const u8),
        (crate::abi::LIST_GET.name, list_get_value as *const u8),
        (crate::abi::LIST_SET.name, list_set_value as *const u8),
        (crate::abi::RECORD_NEW.name, record_new_value as *const u8),
        (crate::abi::RECORD_SET.name, record_set_value as *const u8),
        (crate::abi::RECORD_GET.name, record_get_value as *const u8),
        (
            crate::abi::device::FRAME_ENTER.name,
            frame_enter_value as *const u8,
        ),
        (
            crate::abi::device::FRAME_LEAVE.name,
            frame_leave_value as *const u8,
        ),
        (
            crate::abi::device::TENSOR_MAP.name,
            tensor_map_value as *const u8,
        ),
    ];
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols)
        .expect("a unit parameter crosses the erased host ABI");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

fn integer_local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: Span::default(),
    }
}

fn owned_param(local: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

/// A unit parameter is erased from the host ABI, exactly as a unit return is: a
/// backward-companion-shaped call `(x, nil(), dy)` hands only `x` and `dy`, the callee
/// binds them to the matching locals, and the entry result proves the layout.
#[test]
fn unit_parameter_is_erased_from_the_host_abi() {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let binary = |id: u32, op, lhs: MirOperand, rhs: MirOperand| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty: integer,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            owned_param(0, integer),
            owned_param(1, unit),
            owned_param(2, integer),
        ],
        locals: vec![
            integer_local(0, integer),
            integer_local(1, unit),
            integer_local(2, integer),
        ],
        temps: (0..2)
            .map(|id| MirTemp {
                id: MirTempId(id),
                ty: integer,
                span: Span::default(),
            })
            .collect(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                binary(
                    0,
                    MirBinOp::Mul,
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(10)),
                ),
                binary(
                    1,
                    MirBinOp::Add,
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![
                        MirOperand::Constant(MirConstant::Int(4)),
                        MirOperand::Constant(MirConstant::Unit),
                        MirOperand::Constant(MirConstant::Int(2)),
                    ],
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    let cell = run_unit_parameter_image(
        &types,
        &Interner::new(),
        &crate::StructMeta::default(),
        &program,
    );
    assert_eq!(cell, [crate::abi::TAG_INT, 42]);
}

static WIDE_DIV_CALLS: AtomicI64 = AtomicI64::new(0);
static WIDE_DIV_HIGH: AtomicI64 = AtomicI64::new(0);

/// Floor quotient or remainder over the runtime `wide_div` ABI: the low half returns, the
/// high half parks in the `WIDE_HI`-shaped slot, and every call is counted so a test can
/// tell the inline floor path from the runtime one.
unsafe extern "C" fn wide_div_value(
    _arena: *const std::ffi::c_void,
    alo: i64,
    ahi: i64,
    blo: i64,
    bhi: i64,
    remainder: i32,
) -> i64 {
    WIDE_DIV_CALLS.fetch_add(1, Ordering::SeqCst);
    let a = (i128::from(ahi) << 64) | i128::from(alo as u64);
    let b = (i128::from(bhi) << 64) | i128::from(blo as u64);
    let quotient = a / b;
    let floored = if a % b != 0 && ((a < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    };
    let value = if remainder == 0 {
        floored
    } else {
        a - b * floored
    };
    WIDE_DIV_HIGH.store((value >> 64) as i64, Ordering::Relaxed);
    value as i64
}

unsafe extern "C" fn wide_hi_value(_arena: *const std::ffi::c_void) -> i64 {
    WIDE_DIV_HIGH.load(Ordering::Relaxed)
}

static WIDE_MUL_CALLS: AtomicI64 = AtomicI64::new(0);
static WIDE_MUL_HIGH: AtomicI64 = AtomicI64::new(0);

/// Checked product over the runtime `wide_mul` ABI: the low half returns, the high half
/// parks in the `WIDE_HI`-shaped slot, and every call is counted so a test can tell the
/// inline multiply path from the runtime one.
unsafe extern "C" fn wide_mul_value(
    _arena: *const std::ffi::c_void,
    alo: i64,
    ahi: i64,
    blo: i64,
    bhi: i64,
) -> i64 {
    WIDE_MUL_CALLS.fetch_add(1, Ordering::SeqCst);
    let a = (i128::from(ahi) << 64) | i128::from(alo as u64);
    let b = (i128::from(bhi) << 64) | i128::from(blo as u64);
    let product = a
        .checked_mul(b)
        .expect("the runtime arm keeps its products in the i128 carrier");
    WIDE_MUL_HIGH.store((product >> 64) as i64, Ordering::Relaxed);
    product as i64
}

unsafe extern "C" fn wide_hi_mul_value(_arena: *const std::ffi::c_void) -> i64 {
    WIDE_MUL_HIGH.load(Ordering::Relaxed)
}

/// Run `(a * b) * c` through an entry calling a three-parameter callee and return the
/// entry's result cell. The first product lands in a wide temp without the static
/// sign-extension proof, so the second multiply routes by its dynamic carrier; the stub
/// counter distinguishes the inline multiply path from the runtime `i128` product.
fn run_wide_product_image(a: i64, b: i64, c: i64) -> [i64; 2] {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let binary = |id: u32, op, lhs: MirOperand, rhs: MirOperand| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty: integer,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            owned_param(0, integer),
            owned_param(1, integer),
            owned_param(2, integer),
        ],
        locals: vec![
            integer_local(0, integer),
            integer_local(1, integer),
            integer_local(2, integer),
        ],
        temps: (0..2)
            .map(|id| MirTemp {
                id: MirTempId(id),
                ty: integer,
                span: Span::default(),
            })
            .collect(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                binary(
                    0,
                    MirBinOp::Mul,
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ),
                binary(
                    1,
                    MirBinOp::Mul,
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![
                        MirOperand::Constant(MirConstant::Int(a)),
                        MirOperand::Constant(MirConstant::Int(b)),
                        MirOperand::Constant(MirConstant::Int(c)),
                    ],
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::WIDE_MUL.name, wide_mul_value as *const u8),
        (crate::abi::WIDE_HI.name, wide_hi_mul_value as *const u8),
    ];
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols)
        .expect("a wide product entry crosses the erased host ABI");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

/// Run `(a * b) op c` through an entry calling a three-parameter callee and return the
/// entry's result cell. The product lands in a wide temp without the static
/// sign-extension proof, so the division routes by its dynamic carrier; the stub counter
/// distinguishes the inline floor path from the runtime `i128` divide.
fn run_wide_division_image(a: i64, b: i64, c: i64, op: MirBinOp) -> [i64; 2] {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let binary = |id: u32, op, lhs: MirOperand, rhs: MirOperand| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty: integer,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            owned_param(0, integer),
            owned_param(1, integer),
            owned_param(2, integer),
        ],
        locals: vec![
            integer_local(0, integer),
            integer_local(1, integer),
            integer_local(2, integer),
        ],
        temps: (0..2)
            .map(|id| MirTemp {
                id: MirTempId(id),
                ty: integer,
                span: Span::default(),
            })
            .collect(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                binary(
                    0,
                    MirBinOp::Mul,
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ),
                binary(
                    1,
                    op,
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![
                        MirOperand::Constant(MirConstant::Int(a)),
                        MirOperand::Constant(MirConstant::Int(b)),
                        MirOperand::Constant(MirConstant::Int(c)),
                    ],
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::WIDE_DIV.name, wide_div_value as *const u8),
        (crate::abi::WIDE_HI.name, wide_hi_value as *const u8),
    ];
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols)
        .expect("a wide division entry crosses the erased host ABI");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

/// A division whose wide temp dividend is an `i64` at run time divides inline with the
/// floor results of the static narrow path (remainder following the divisor's sign) and
/// no runtime call, while a dividend beyond `i64` but inside the exact interval stays on
/// the runtime `i128` divide with the same floor results.
#[test]
fn wide_division_routes_by_its_dynamic_carrier() {
    WIDE_DIV_CALLS.store(0, Ordering::SeqCst);
    let cell = run_wide_division_image(101, 7, 5, MirBinOp::Mod);
    assert_eq!(cell, [crate::abi::TAG_INT, 2]);
    let cell = run_wide_division_image(101, 7, 5, MirBinOp::Div);
    assert_eq!(cell, [crate::abi::TAG_INT, 141]);
    let cell = run_wide_division_image(0 - 101, 7, 5, MirBinOp::Mod);
    assert_eq!(cell, [crate::abi::TAG_INT, 3]);
    let cell = run_wide_division_image(101, 7, 0 - 5, MirBinOp::Div);
    assert_eq!(cell, [crate::abi::TAG_INT, -142]);
    assert_eq!(WIDE_DIV_CALLS.load(Ordering::SeqCst), 0);

    // A dividend beyond `i64` but inside the exact interval stays on the runtime `i128`
    // divide, with the same floor results the inline path produces for narrow operands.
    let cell = run_wide_division_image(4_000_000_000, 3_000_000_000, 7, MirBinOp::Mod);
    assert_eq!(cell, [crate::abi::TAG_INT, 5]);
    let cell = run_wide_division_image(4_000_000_000, 3_000_000_000, 7, MirBinOp::Div);
    assert_eq!(cell, [crate::abi::TAG_INT, 1_714_285_714_285_714_285]);
    let cell = run_wide_division_image(4_000_000_000, 3_000_000_000, 0 - 7, MirBinOp::Mod);
    assert_eq!(cell, [crate::abi::TAG_INT, -2]);
    let cell = run_wide_division_image(4_000_000_000, 3_000_000_000, 0 - 7, MirBinOp::Div);
    assert_eq!(cell, [crate::abi::TAG_INT, -1_714_285_714_285_714_286]);
    assert_eq!(WIDE_DIV_CALLS.load(Ordering::SeqCst), 4);
}

/// A product whose wide temp factor is an `i64` at run time multiplies inline with the
/// static narrow path's result and no runtime call, while a factor beyond `i64` but
/// inside the exact interval stays on the runtime `i128` product with the same result.
#[test]
fn wide_product_routes_by_its_dynamic_carrier() {
    WIDE_MUL_CALLS.store(0, Ordering::SeqCst);
    // A product that stays inside `i64` after its first factor is a wide temp: the
    // dynamic carrier check takes the inline multiply.
    let cell = run_wide_product_image(101, 7, 5);
    assert_eq!(cell, [crate::abi::TAG_INT, 3535]);
    let cell = run_wide_product_image(0 - 101, 7, 5);
    assert_eq!(cell, [crate::abi::TAG_INT, -3535]);
    let cell = run_wide_product_image(4_000_000_000, 2, 5);
    assert_eq!(cell, [crate::abi::TAG_INT, 40_000_000_000]);
    let cell = run_wide_product_image(0 - 4_000_000_000, 2, 5);
    assert_eq!(cell, [crate::abi::TAG_INT, -40_000_000_000]);
    assert_eq!(WIDE_MUL_CALLS.load(Ordering::SeqCst), 0);

    // A factor beyond `i64` but inside the exact interval stays on the runtime `i128`
    // product; a zero co-factor keeps the returned product inside `i64`. A negative factor
    // beyond `i64` would already be outside the exact interval, whose negative half ends at
    // `i64::MIN`, so the runtime arm serves only the unsigned upper half in fact.
    let cell = run_wide_product_image(4_000_000_000, 3_000_000_000, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 0]);
    assert_eq!(WIDE_MUL_CALLS.load(Ordering::SeqCst), 1);
}

/// Run `(a + b) + c` through an entry calling a three-parameter callee and return the
/// entry's result cell. The first sum takes two `i64` locals, so both operands carry the
/// sign-extension proof; the second adds a wide temp to a local, which keeps both guard
/// edges. No runtime wide helper serves an add, so the cell is the only observable.
fn run_wide_sum_image(a: i64, b: i64, c: i64) -> [i64; 2] {
    let types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let binary = |id: u32, op, lhs: MirOperand, rhs: MirOperand| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty: integer,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            owned_param(0, integer),
            owned_param(1, integer),
            owned_param(2, integer),
        ],
        locals: vec![
            integer_local(0, integer),
            integer_local(1, integer),
            integer_local(2, integer),
        ],
        temps: (0..2)
            .map(|id| MirTemp {
                id: MirTempId(id),
                ty: integer,
                span: Span::default(),
            })
            .collect(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                binary(
                    0,
                    MirBinOp::Add,
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ),
                binary(
                    1,
                    MirBinOp::Add,
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![
                        MirOperand::Constant(MirConstant::Int(a)),
                        MirOperand::Constant(MirConstant::Int(b)),
                        MirOperand::Constant(MirConstant::Int(c)),
                    ],
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    unsafe extern "C" fn boundary(_arena: *const std::ffi::c_void) {}
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (crate::abi::CALL_ENTER.name, boundary as *const u8),
        (crate::abi::CALL_LEAVE.name, boundary as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols)
        .expect("a wide sum entry crosses the erased host ABI");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

/// A sum of two `i64` locals keeps its exact result on the inline `i128` carrier with the
/// lower-edge guard only: values on both edges of the `i64` range (including sums that sit
/// one below `i64::MAX` and one above `i64::MIN`) return the same bits as before, and the
/// unproven second add (a wide temp plus a local) keeps its full two-edge guard.
#[test]
fn wide_sum_of_proven_i64_operands_keeps_exact_results_on_both_edges() {
    let cell = run_wide_sum_image(2, 3, 4);
    assert_eq!(cell, [crate::abi::TAG_INT, 9]);
    let cell = run_wide_sum_image(0 - 2, 0 - 3, 0 - 4);
    assert_eq!(cell, [crate::abi::TAG_INT, 0 - 9]);
    // One under the upper `i64` edge: the proven-narrow sum reaches `i64::MAX` without a
    // false upper-edge trap, and the unproven add of zero keeps the value whole.
    let cell = run_wide_sum_image(i64::MAX - 1, 1, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, i64::MAX]);
    // One above the lower `i64` edge: the proven-narrow sum reaches `i64::MIN + 1`.
    let cell = run_wide_sum_image(i64::MIN, 1, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, i64::MIN + 1]);
    // Opposite extremes cancel through both routes: `i64::MAX + i64::MIN` is `-1`.
    let cell = run_wide_sum_image(i64::MAX, i64::MIN, 5);
    assert_eq!(cell, [crate::abi::TAG_INT, 4]);
}

/// A tensor-valued MIR unary (the generated backward companion's gelu) crosses to the
/// elementwise tensor bridge instead of declining as a scalar-only operation.
#[test]
fn tensor_gelu_unary_crosses_to_the_tensor_map() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.intern(radix_types::Type::Tensor(float, extent)));
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![owned_param(0, tensor)],
        locals: vec![integer_local(0, tensor)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: tensor,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Unary {
                            op: MirUnOp::Gelu,
                            operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                        ty: tensor,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![integer_local(0, tensor)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: tensor,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    LAST_TENSOR_MAP_OPERATION.store(-1, Ordering::SeqCst);
    let cell = run_unit_parameter_image(
        &types,
        &Interner::new(),
        &crate::StructMeta::default(),
        &program,
    );
    assert_eq!(cell, [crate::abi::TAG_TENSOR, 77]);
    assert_eq!(LAST_TENSOR_MAP_OPERATION.load(Ordering::SeqCst), 101);
}

/// The same erased parameter crosses the function-value ABI: an indirect call through a
/// function constant omits the `nil()` argument, and the shim forwards the carried ones.
#[test]
fn unit_parameter_crosses_a_function_value_call() {
    let mut types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let function_ty = MirType::semantic(types.function(radix_types::FuncSig {
        type_params: Vec::new(),
        params: vec![radix_types::ParamType {
            ty: unit.semantic_id(),
            mode: radix_types::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: integer.semantic_id(),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![owned_param(0, unit)],
        locals: vec![integer_local(0, unit)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(7)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![integer_local(0, function_ty)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(
                                MirConstant::Function(MirFunctionId(1)),
                            )),
                            ty: function_ty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                        args: vec![MirOperand::Constant(MirConstant::Unit)],
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    let cell = run_unit_parameter_image(
        &types,
        &Interner::new(),
        &crate::StructMeta::default(),
        &program,
    );
    assert_eq!(cell, [crate::abi::TAG_INT, 7]);
}

/// A failable indirect call erases a unit parameter from its ABI signature and omits its
/// argument, while its full-length parameter list keeps the carried arguments aligned. The
/// success edge returns a value built from both carried arguments.
#[test]
fn unit_parameter_crosses_a_failable_function_value_call() {
    let mut types = TypeTable::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let param = |ty: MirType| radix_types::ParamType {
        ty: ty.semantic_id(),
        mode: radix_types::SemanticParamMode::Owned,
        optional: false,
        sponte: false,
    };
    let function_ty = MirType::semantic(types.function(radix_types::FuncSig {
        type_params: Vec::new(),
        params: vec![param(integer), param(unit), param(integer)],
        ret: integer.semantic_id(),
        err: Some(integer.semantic_id()),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let binary = |id: u32, op, lhs: MirOperand, rhs: MirOperand| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty: integer,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            owned_param(0, integer),
            owned_param(1, unit),
            owned_param(2, integer),
        ],
        locals: vec![
            integer_local(0, integer),
            integer_local(1, unit),
            integer_local(2, integer),
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: integer,
                span: Span::default(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: integer,
                span: Span::default(),
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                binary(
                    0,
                    MirBinOp::Mul,
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(10)),
                ),
                binary(
                    1,
                    MirBinOp::Add,
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: Some(integer),
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![integer_local(0, function_ty), integer_local(1, integer)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span: Span::default(),
        }],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(
                                MirConstant::Function(MirFunctionId(1)),
                            )),
                            ty: function_ty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                        args: vec![
                            MirOperand::Constant(MirConstant::Int(4)),
                            MirOperand::Constant(MirConstant::Unit),
                            MirOperand::Constant(MirConstant::Int(2)),
                        ],
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(1)),
                        error_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        99,
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    let cell = run_unit_parameter_image(
        &types,
        &Interner::new(),
        &crate::StructMeta::default(),
        &program,
    );
    // 4 * 10 + 2: the unit argument was omitted and both carried arguments kept their places.
    assert_eq!(cell, [crate::abi::TAG_INT, 42]);
}

/// A trap result whose returned arm is unit builds its payload and crosses to a unit
/// parameter as the same erased placeholder, without being read as a scalar value.
#[test]
fn unit_armed_trap_result_crosses_to_a_unit_parameter() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let field = interner.intern("value");
    let enum_def = radix_hir::DefId(13);
    let variant = radix_hir::DefId(14);
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let trap_ty = MirType::semantic(types.intern(radix_types::Type::Enum(enum_def)));
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![owned_param(0, unit)],
        locals: vec![integer_local(0, unit)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(7)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![integer_local(0, trap_ty)],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: unit,
                span: Span::default(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: integer,
                span: Span::default(),
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(variant),
                            ty: trap_ty,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: field,
                                value: MirOperand::Constant(MirConstant::Unit),
                            }]),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::VariantField { variant, field }],
                            })),
                            ty: unit,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(1))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Temp(MirTempId(0))],
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    let mut structs = crate::StructMeta::default();
    structs.order.insert(variant, vec![field]);
    structs
        .fields
        .insert(variant, [(field, unit)].into_iter().collect());
    structs.enum_variants.insert(enum_def, vec![variant]);
    let cell = run_unit_parameter_image(&types, &interner, &structs, &program);
    assert_eq!(cell, [crate::abi::TAG_INT, 7]);
}

/// A closure body with a captured environment and a unit parameter binds its environment
/// before the carried parameters; the erased `nil()` consumes no entry-block parameter. The
/// result depends on the capture and on both carried arguments, so a wrong cursor order
/// changes the number rather than merely declining.
#[test]
fn unit_parameter_crosses_a_captured_closure_call() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let capture_name = interner.intern("captured");
    let capture_source = radix_hir::DefId(21);
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let unknown = MirType::semantic(types.primitive(Primitive::Unknown));
    let param = |ty: MirType| radix_types::ParamType {
        ty: ty.semantic_id(),
        mode: radix_types::SemanticParamMode::Owned,
        optional: false,
        sponte: false,
    };
    let function_ty = MirType::semantic(types.function(radix_types::FuncSig {
        type_params: Vec::new(),
        params: vec![param(integer), param(unit), param(integer)],
        ret: integer.semantic_id(),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let environment_id = MirClosureEnvironmentId(1);
    let binary = |id: u32, op, lhs: MirOperand, rhs: MirOperand| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty: integer,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            owned_param(0, integer),
            owned_param(1, unit),
            owned_param(2, integer),
        ],
        locals: vec![
            integer_local(0, integer),
            integer_local(1, unit),
            integer_local(2, integer),
            integer_local(3, function_ty),
        ],
        temps: (0..4)
            .map(|id| MirTemp {
                id: MirTempId(id),
                ty: integer,
                span: Span::default(),
            })
            .collect(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(3)),
                                projections: vec![MirProjection::ClosureCapture {
                                    environment: environment_id,
                                    source: capture_source,
                                }],
                            })),
                            ty: integer,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                binary(
                    1,
                    MirBinOp::Mul,
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(10)),
                ),
                binary(
                    2,
                    MirBinOp::Add,
                    MirOperand::Temp(MirTempId(0)),
                    MirOperand::Temp(MirTempId(1)),
                ),
                binary(
                    3,
                    MirBinOp::Add,
                    MirOperand::Temp(MirTempId(2)),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(3)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![integer_local(0, integer), integer_local(1, function_ty)],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: unknown,
                span: Span::default(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: integer,
                span: Span::default(),
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(5))),
                            ty: integer,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::ClosureEnvironment(environment_id),
                            ty: unknown,
                            fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                name: capture_name,
                                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            }]),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Closure(MirClosureValue {
                                function: MirFunctionId(1),
                                environment: MirOperand::Temp(MirTempId(0)),
                                environment_id,
                            }),
                            ty: function_ty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(1))),
                        callee: MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                        args: vec![
                            MirOperand::Constant(MirConstant::Int(4)),
                            MirOperand::Constant(MirConstant::Unit),
                            MirOperand::Constant(MirConstant::Int(2)),
                        ],
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, callee],
    };
    let mut structs = crate::StructMeta::default();
    structs.environments.insert(
        environment_id,
        MirClosureEnvironment {
            id: environment_id,
            function: MirFunctionId(1),
            value_ty: function_ty,
            environment_local: MirLocalId(3),
            captures: vec![MirClosureCapture {
                source: capture_source,
                name: capture_name,
                ty: integer,
                source_place: MirPlace::local(MirLocalId(0)),
                mode: MirCaptureMode::Value,
            }],
        },
    );
    let cell = run_unit_parameter_image(&types, &interner, &structs, &program);
    // 5 captured + 4 * 10 + 2: every carried binding contributed.
    assert_eq!(cell, [crate::abi::TAG_INT, 47]);
}

/// How a math value image computes its one result.
enum MathCompute {
    /// A `ScalarMath` collection intrinsic.
    Scalar(MirMathFunction),
    /// A unary `Exp`/`Log` construct.
    Unary(MirUnOp),
}

/// How many times the image's MATH_F64 route ran; zero for a switched function.
static MATH_F64_CALLS: AtomicI64 = AtomicI64::new(0);

/// The runtime's `__faber_clif_v1_math_f64` arms (runtime/clif `lib.rs`): the
/// std calls its match makes, the same libm functions the direct imports name.
fn reference_math_value(op: i32, value: f64) -> f64 {
    match op {
        0 => value.exp(),
        1 => value.ln(),
        2 => value.log10(),
        3 => value.sin(),
        4 => value.cos(),
        6 => value.cbrt(),
        7 => value.asin(),
        8 => value.acos(),
        9 => value.atan(),
        10 => value.sinh(),
        11 => value.cosh(),
        12 => value.tanh(),
        13 => value.asinh(),
        14 => value.acosh(),
        15 => value.atanh(),
        16 => value.exp2(),
        17 => value.log2(),
        18 => value.exp_m1(),
        19 => value.ln_1p(),
        _ => value.tan(),
    }
}

/// The MATH_F64 symbol the images link against: the reference body plus a call
/// count that separates the direct-libm functions from the runtime-routed ones.
unsafe extern "C" fn reference_math_f64(
    _arena: *const std::ffi::c_void,
    op: i32,
    value: f64,
) -> f64 {
    MATH_F64_CALLS.fetch_add(1, Ordering::SeqCst);
    reference_math_value(op, value)
}

/// The call-boundary pair the entry frame declares; neither side runs here.
unsafe extern "C" fn call_boundary_value(_arena: *const std::ffi::c_void) {}

/// One float local holding the grid value, one computed result, returned.
fn math_value_program(float: MirType, value: f64, compute: MathCompute) -> MirProgram {
    let load = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(0)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))),
                ty: float,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let computed = match compute {
        MathCompute::Scalar(function) => MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::ScalarMath(function)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: float,
                },
            },
            span: Span::default(),
        },
        MathCompute::Unary(op) => MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Unary {
                        op,
                        operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                    ty: float,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, float), integer_local(1, float)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![load, computed],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: float,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// Lower a math value image against the MATH_F64 reference and return its cell.
fn run_math_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
) -> [i64; 2] {
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::MATH_F64.name, reference_math_f64 as *const u8),
    ];
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols).expect("a math value image emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

#[test]
fn scalar_rsqrt_uses_reciprocal_root_and_preserves_signed_zero() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let float = MirType::semantic(types.primitive(Primitive::Float));
    for (input, expected) in [
        (4.0, 0.5_f64),
        (0.0, f64::INFINITY),
        (-0.0, f64::NEG_INFINITY),
    ] {
        let [tag, bits] = run_math_image(
            &types,
            &interner,
            &structs,
            &math_value_program(float, input, MathCompute::Scalar(MirMathFunction::Rsqrt)),
        );
        assert_eq!(tag, crate::abi::TAG_FLOAT);
        assert_eq!(
            f64::from_bits(bits.cast_unsigned()).to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn scalar_fma_preserves_fused_cancellation_across_float_formats() {
    extern "C" fn reference_float_fma(
        _arena: *const std::ffi::c_void,
        a: f64,
        b: f64,
        c: f64,
        packed_fmt: i32,
    ) -> f64 {
        let raw = packed_fmt.cast_unsigned();
        let signed = ((raw >> 16) & 1) != 0;
        let exp = ((raw >> 8) & 0xFF) as u8;
        let mant = (raw & 0xFF) as u8;
        radix_types::FloatFormat::new(signed, exp, mant)
            .map_or_else(|| a.mul_add(b, c), |fmt| fmt.fma(a, b, c))
    }
    extern "C" fn reference_f16_to_bits(_arena: *const std::ffi::c_void, value: f64) -> i64 {
        radix_types::FloatFormat::F16
            .encode_f64(value)
            .cast_signed()
    }
    extern "C" fn reference_f16_from_bits(_arena: *const std::ffi::c_void, raw: i64) -> f64 {
        radix_types::FloatFormat::F16.decode_to_f64(raw.cast_unsigned())
    }
    extern "C" fn reference_param_round(
        _arena: *const std::ffi::c_void,
        value: f64,
        packed_fmt: i32,
    ) -> f64 {
        let raw = packed_fmt.cast_unsigned();
        let signed = ((raw >> 16) & 1) != 0;
        let exp = ((raw >> 8) & 0xFF) as u8;
        let mant = (raw & 0xFF) as u8;
        radix_types::FloatFormat::new(signed, exp, mant).map_or(value, |fmt| fmt.round_f64(value))
    }

    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let cases = [
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F64),
            1.0_f64 + f64::EPSILON,
            1.0_f64 - f64::EPSILON,
            -1.0_f64,
            (1.0_f64 + f64::EPSILON).mul_add(1.0_f64 - f64::EPSILON, -1.0_f64),
        ),
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32),
            f64::from(1.0_f32 + f32::EPSILON),
            f64::from(1.0_f32 - f32::EPSILON),
            -1.0_f64,
            f64::from((1.0_f32 + f32::EPSILON).mul_add(1.0_f32 - f32::EPSILON, -1.0_f32)),
        ),
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F16),
            1.0 + 2.0_f64.powi(-10),
            1.0 - 2.0_f64.powi(-10),
            -1.0,
            -2.0_f64.powi(-20),
        ),
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::BF16),
            1.0 + 2.0_f64.powi(-7),
            1.0 - 2.0_f64.powi(-7),
            -1.0,
            -2.0_f64.powi(-14),
        ),
        (
            types.sized_numeric(Primitive::Float, radix_types::NumericWidth::BF16),
            1.0078125,
            1.5,
            -2.0_f64.powi(-30),
            1.5078125,
        ),
    ];

    for (ty_id, a, b, c, expected) in cases {
        let float = MirType::semantic(ty_id);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![
                    integer_local(0, float),
                    integer_local(1, float),
                    integer_local(2, float),
                    integer_local(3, float),
                ],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Float(a),
                                    )),
                                    ty: float,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(1)),
                                value: MirValue {
                                    id: MirValueId(1),
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Float(b),
                                    )),
                                    ty: float,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(2)),
                                value: MirValue {
                                    id: MirValueId(2),
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Float(c),
                                    )),
                                    ty: float,
                                    span: Span::default(),
                                },
                            },
                            span: Span::default(),
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(3))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Fma),
                                    args: vec![
                                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                    ],
                                    return_ty: float,
                                },
                            },
                            span: Span::default(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(3),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: float,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let symbols = [
            (
                crate::abi::SET_DISPLAY_TOKENS.name,
                probe_tokens as *const u8,
            ),
            (
                crate::abi::CALL_ENTER.name,
                call_boundary_value as *const u8,
            ),
            (
                crate::abi::CALL_LEAVE.name,
                call_boundary_value as *const u8,
            ),
            (crate::abi::TRAP.name, trap_value as *const u8),
            (crate::abi::FLOAT_FMA.name, reference_float_fma as *const u8),
            (
                crate::abi::F16_TO_BITS.name,
                reference_f16_to_bits as *const u8,
            ),
            (
                crate::abi::F16_FROM_BITS.name,
                reference_f16_from_bits as *const u8,
            ),
            (
                crate::abi::PARAM_FLOAT_ROUND.name,
                reference_param_round as *const u8,
            ),
        ];
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let jit = lower_program_jit_value(&input, &symbols).expect("fma value image emits");
        let mut probe = EmptyEntryProbe::default();
        let mut cell = [0_i64; 2];
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert!(
            cell[0] == crate::abi::TAG_FLOAT || cell[0] == crate::abi::TAG_FLOAT32,
            "unexpected float tag {}",
            cell[0]
        );
        assert_eq!(
            f64::from_bits(cell[1].cast_unsigned()).to_bits(),
            expected.to_bits()
        );
    }
}

/// The 13 libm-backed scalar math functions and the unary exp/log construct
/// call libm directly and must stay bit-identical to the runtime's
/// `__faber_clif_v1_math_f64` arms on the value grid: signed zeros, subnormals,
/// infinities, NaN and the domain edges, including the `cbrt(-0.0)` sign.
/// asinh, acosh and atanh keep the runtime route: std computes them with Rust
/// formulas, so a libm switch would change program results. The unary construct
/// keeps its domain guards, so its grid holds positive finite inputs whose
/// results stay finite on both sides of the trap checks.
#[test]
fn scalar_math_and_exp_log_call_libm_directly_and_match_the_runtime_bit_for_bit() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let float = MirType::semantic(types.primitive(Primitive::Float));
    let grid = [
        0.0,
        -0.0,
        5e-324,
        -5e-324,
        2.225_073_858_507_201_4e-308,
        1.0,
        -1.0,
        0.5,
        2.0,
        -2.0,
        8.0,
        -8.0,
        1e10,
        -1e10,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let switched = [
        (MirMathFunction::Exp, 0, "exp"),
        (MirMathFunction::Ln, 1, "log"),
        (MirMathFunction::Log10, 2, "log10"),
        (MirMathFunction::Sin, 3, "sin"),
        (MirMathFunction::Cos, 4, "cos"),
        (MirMathFunction::Tan, 5, "tan"),
        (MirMathFunction::Cbrt, 6, "cbrt"),
        (MirMathFunction::Asin, 7, "asin"),
        (MirMathFunction::Acos, 8, "acos"),
        (MirMathFunction::Atan, 9, "atan"),
        (MirMathFunction::Sinh, 10, "sinh"),
        (MirMathFunction::Cosh, 11, "cosh"),
        (MirMathFunction::Tanh, 12, "tanh"),
    ];
    for (function, code, name) in switched {
        let before = MATH_F64_CALLS.load(Ordering::SeqCst);
        for value in grid {
            let [tag, bits] = run_math_image(
                &types,
                &interner,
                &structs,
                &math_value_program(float, value, MathCompute::Scalar(function)),
            );
            assert_eq!(tag, crate::abi::TAG_FLOAT, "{name}({value})");
            let got = f64::from_bits(bits.cast_unsigned());
            let want = reference_math_value(code, value);
            // A NaN result's payload is the domain's, not the route's; every
            // non-NaN result must match bit for bit.
            let identical = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
            assert!(
                identical,
                "{name}({value}): bit pattern {} against {}",
                got.to_bits(),
                want.to_bits()
            );
        }
        assert_eq!(
            MATH_F64_CALLS.load(Ordering::SeqCst),
            before,
            "{name} must call libm directly, not __faber_clif_v1_math_f64"
        );
    }

    // The Rust-formula inverses keep the runtime route, one call each.
    for (function, code, name) in [
        (MirMathFunction::Asinh, 13, "asinh"),
        (MirMathFunction::Acosh, 14, "acosh"),
        (MirMathFunction::Atanh, 15, "atanh"),
    ] {
        let before = MATH_F64_CALLS.load(Ordering::SeqCst);
        let [tag, bits] = run_math_image(
            &types,
            &interner,
            &structs,
            &math_value_program(float, 1.0, MathCompute::Scalar(function)),
        );
        assert_eq!(tag, crate::abi::TAG_FLOAT, "{name}(1.0)");
        let got = f64::from_bits(bits.cast_unsigned());
        assert_eq!(
            got.to_bits(),
            reference_math_value(code, 1.0).to_bits(),
            "{name}(1.0)"
        );
        assert_eq!(
            MATH_F64_CALLS.load(Ordering::SeqCst),
            before + 1,
            "{name} keeps __faber_clif_v1_math_f64"
        );
    }

    // The unary construct: same direct imports behind the guarded route. Its
    // grid holds inputs the guards admit: exp may go negative, log stays
    // positive, and every result on either side remains finite.
    let finite_pairs = [5e-324, 1e-308, 1e-30, 0.5, 1.0, 2.5, 10.0, 709.0, -709.0];
    for (op, code, name) in [(MirUnOp::Exp, 0, "exp"), (MirUnOp::Log, 1, "log")] {
        for value in finite_pairs {
            if op == MirUnOp::Log && value <= 0.0 {
                continue;
            }
            let [tag, bits] = run_math_image(
                &types,
                &interner,
                &structs,
                &math_value_program(float, value, MathCompute::Unary(op)),
            );
            assert_eq!(tag, crate::abi::TAG_FLOAT, "{name}({value})");
            let got = f64::from_bits(bits.cast_unsigned());
            assert_eq!(
                got.to_bits(),
                reference_math_value(code, value).to_bits(),
                "{name}({value})"
            );
        }
    }
}

struct NonNativeParityHost;

impl radix_mir_values::Host for NonNativeParityHost {
    fn scribe(
        &mut self,
        _: radix_mir::MirDiagnosticKind,
        _: &str,
    ) -> Result<(), radix_mir_values::RunnerError> {
        Ok(())
    }
    fn read_line(&mut self) -> Result<Option<String>, radix_mir_values::RunnerError> {
        Ok(None)
    }
    fn abort(&mut self, reason: &str) -> ! {
        panic!("runner abort: {reason}")
    }
    fn provider(
        &mut self,
        _: &radix_mir::MirProvider,
    ) -> Result<radix_mir_values::Value, radix_mir_values::RunnerError> {
        Err(radix_mir_values::RunnerError::unsupported(
            Span::default(),
            "provider",
        ))
    }
    fn exit(&mut self, code: i32) -> ! {
        panic!("runner exit: {code}")
    }
}

fn run_non_native_in_interpreter(
    types: &TypeTable,
    interner: &Interner,
    program: &MirProgram,
) -> radix_mir_interpreter::RunnerRunOutcome {
    let mut context = radix_mir::MirValidationContext::new(types);
    context.interner = radix_mir::MirInterner::Borrowed(interner);
    let validated =
        radix_mir::ValidatedMir::new(program.clone(), context).expect("parity MIR validates");
    radix_mir_interpreter::run_function_with_stats(
        &validated,
        MirFunctionId(0),
        &mut NonNativeParityHost,
    )
    .expect("interpreter setup")
}

/// A non-native integer cell program: a whole-word constant lands in the cell
/// through a checked store site of `kind` and the cell is the entry result.
fn non_native_store_program(
    cell: MirType,
    number: MirType,
    value: i64,
    slot: radix_lexer::Symbol,
    kind: radix_hir::HirStoreKind,
) -> MirProgram {
    let store = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind,
                        slot: Some(slot),
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: number.clone(),
                    target_ty: cell.clone(),
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Constant(MirConstant::Int(value))],
                return_ty: cell.clone(),
            },
        },
        span: Span::default(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, cell.clone())],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: number,
                span: Span::default(),
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![store],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: cell,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// Lower and run one non-native store image, returning the tagged result cell.
fn run_non_native_store_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
) -> [i64; 2] {
    run_non_native_arithmetic_image(types, interner, structs, program, false, false)
}

fn run_non_native_arithmetic_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
    trap_probe: bool,
    message_probe: bool,
) -> [i64; 2] {
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::TRAP.name,
            if message_probe {
                non_native_message_trap_probe as *const u8
            } else {
                trap_value as *const u8
            },
        ),
        (
            crate::abi::TRAP_STORE.name,
            if trap_probe {
                trap_store_probe as *const u8
            } else {
                trap_store_value as *const u8
            },
        ),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            if trap_probe {
                trap_store_wide_probe as *const u8
            } else {
                trap_store_wide_value as *const u8
            },
        ),
    ];
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit =
        lower_program_jit_value(&input, &symbols).expect("a non-native scalar store image emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

/// A non-native scalar occupies the whole-word `i64` carrier, and a checked
/// store keeps the exact K-bit boundary on the values it admits: every carrier
/// band (1..8, 9..16, 17..32, 33..63 bits) stores and hands back its extreme
/// in-range value unchanged, in the same range contract the MIR runner
/// enforces. The out-of-range trap itself is only reachable at runtime; the
/// emission test pins its emitted boundary.
#[test]
fn non_native_cells_store_their_exact_boundary_values() {
    let structs = crate::StructMeta::default();
    let bands = [
        (NumericWidth::UnsignedBits(1), 1_i64),
        (NumericWidth::UnsignedBits(7), 127),
        (NumericWidth::UnsignedBits(9), 511),
        (NumericWidth::UnsignedBits(15), 32_767),
        (NumericWidth::UnsignedBits(17), 131_071),
        (NumericWidth::UnsignedBits(31), 2_147_483_647),
        (NumericWidth::UnsignedBits(33), 8_589_934_591),
        (NumericWidth::SignedBits(7), -64),
        (NumericWidth::SignedBits(9), -256),
        (NumericWidth::SignedBits(15), -16_384),
        (NumericWidth::SignedBits(17), -65_536),
        (NumericWidth::SignedBits(31), -(1_i64 << 30)),
        (NumericWidth::SignedBits(33), -(1_i64 << 32)),
        (NumericWidth::UnsignedBits(24), 16_777_215),
        (NumericWidth::UnsignedBits(63), i64::MAX),
        (NumericWidth::SignedBits(2), -2),
        (NumericWidth::SignedBits(2), 1),
        (NumericWidth::SignedBits(20), -524_288),
        (NumericWidth::SignedBits(20), 524_287),
        (NumericWidth::SignedBits(40), -(1_i64 << 39)),
        (NumericWidth::SignedBits(40), (1_i64 << 39) - 1),
        (NumericWidth::SignedBits(63), -(1_i64 << 62)),
        (NumericWidth::SignedBits(63), (1_i64 << 62) - 1),
    ];
    for (width, value) in bands {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_store_program(
            cell,
            number,
            value,
            slot,
            radix_hir::HirStoreKind::Declaration,
        );
        let [tag, bits] = run_non_native_store_image(&types, &interner, &structs, &program);
        assert_eq!(tag, crate::abi::TAG_INT, "{width:?} store tag");
        assert_eq!(bits, value, "{width:?} exact store boundary");
    }
}

/// Exercise the typed argument and return boundaries as well as the entry result cell.
/// These value checks do not establish the physical type of the local slots.
#[test]
fn non_native_calls_round_trip_carrier_transition_values() {
    let structs = crate::StructMeta::default();
    for bits in [7, 8, 9, 15, 16, 17, 31, 32, 33, 63] {
        for signed in [false, true] {
            let width = if signed {
                NumericWidth::SignedBits(bits)
            } else {
                NumericWidth::UnsignedBits(bits)
            };
            let value = if signed {
                -(1_i64 << (bits - 1))
            } else {
                i64::try_from((1_u64 << bits) - 1).expect("u63 fits i64")
            };
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let slot = interner.intern("cell");
            let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
            let number = MirType::semantic(types.primitive(Primitive::Int));
            let mut program = non_native_store_program(
                cell,
                number,
                value,
                slot,
                radix_hir::HirStoreKind::Declaration,
            );
            let mut callee = program.functions[0].clone();
            callee.id = MirFunctionId(1);
            callee.params = vec![owned_param(0, cell)];
            callee.blocks[0].statements.clear();
            program.functions[0].temps[0].ty = cell;
            program.functions[0].blocks[0]
                .statements
                .push(MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    },
                    span: Span::default(),
                });
            program.functions[0].blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
            program.functions.push(callee);
            let result = run_non_native_store_image(&types, &interner, &structs, &program);
            assert_eq!(result, [crate::abi::TAG_INT, value], "{width:?}");
        }
    }
}

/// A call result written through a variant field crosses a runtime record cell.
#[test]
fn non_native_projected_call_results_round_trip() {
    for (width, value) in [
        (NumericWidth::SignedBits(7), -64),
        (NumericWidth::UnsignedBits(9), 511),
        (NumericWidth::SignedBits(17), -65_536),
        (NumericWidth::UnsignedBits(33), 8_589_934_591),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let field = interner.intern("value");
        let enum_def = radix_hir::DefId(13);
        let variant = radix_hir::DefId(14);
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let record = MirType::semantic(types.intern(radix_types::Type::Enum(enum_def)));
        let projected = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::VariantField { variant, field }],
        };
        let mut program = non_native_store_program(
            cell,
            cell,
            value,
            field,
            radix_hir::HirStoreKind::Declaration,
        );
        let mut callee = program.functions[0].clone();
        callee.id = MirFunctionId(1);
        callee.params = vec![owned_param(0, cell)];
        callee.blocks[0].statements.clear();
        let entry = &mut program.functions[0];
        entry.locals = vec![integer_local(0, record)];
        entry.blocks[0].statements = vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::EnumVariant(variant),
                        ty: record,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: field,
                            value: MirOperand::Constant(MirConstant::Int(0)),
                        }]),
                    },
                },
                span: Span::default(),
            },
            MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(projected.clone()),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Constant(MirConstant::Int(value))],
                },
                span: Span::default(),
            },
        ];
        entry.blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Place(projected)));
        program.functions.push(callee);
        let mut structs = crate::StructMeta::default();
        structs.order.insert(variant, vec![field]);
        structs
            .fields
            .insert(variant, [(field, cell)].into_iter().collect());
        structs.enum_variants.insert(enum_def, vec![variant]);
        let result = run_unit_parameter_image(&types, &interner, &structs, &program);
        assert_eq!(result, [crate::abi::TAG_INT, value], "{width:?}");
    }
}

#[test]
fn non_native_wrapping_stores_and_arithmetic_reduce_exact_width() {
    let structs = crate::StructMeta::default();
    for (width, value, expected) in [
        (NumericWidth::UnsignedBits(63), -1, i64::MAX),
        (NumericWidth::UnsignedBits(7), 128, 0),
        (NumericWidth::SignedBits(7), 64, -64),
        (NumericWidth::SignedBits(7), -65, 63),
        (NumericWidth::UnsignedBits(1), 2, 0),
        (NumericWidth::SignedBits(2), 2, -2),
        (NumericWidth::SignedBits(2), -3, 1),
        (NumericWidth::UnsignedBits(17), 1 << 17, 0),
        (NumericWidth::SignedBits(17), 1 << 16, -(1 << 16)),
        (NumericWidth::UnsignedBits(33), 1 << 33, 0),
        (NumericWidth::SignedBits(33), 1 << 32, -(1_i64 << 32)),
        (NumericWidth::SignedBits(63), 1 << 62, -(1_i64 << 62)),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_store_program(
            cell,
            number,
            value,
            slot,
            radix_hir::HirStoreKind::Declaration,
        );
        let [tag, bits] = run_non_native_store_image(&types, &interner, &structs, &program);
        assert_eq!((tag, bits), (crate::abi::TAG_INT, expected), "{width:?}");
    }
    for (width, lhs, rhs, expected) in [
        (NumericWidth::UnsignedBits(63), i64::MAX, 1, 0),
        (NumericWidth::SignedBits(7), 63, 1, -64),
        (NumericWidth::UnsignedBits(1), 1, 1, 0),
        (NumericWidth::SignedBits(2), 1, 1, -2),
        (NumericWidth::SignedBits(2), -2, -2, 0),
        (NumericWidth::UnsignedBits(17), 131_071, 1, 0),
        (NumericWidth::SignedBits(17), 65_535, 1, -65_536),
        (NumericWidth::UnsignedBits(33), 8_589_934_591, 1, 0),
        (
            NumericWidth::SignedBits(33),
            (1_i64 << 32) - 1,
            1,
            -(1_i64 << 32),
        ),
        (
            NumericWidth::SignedBits(63),
            (1_i64 << 62) - 1,
            1,
            -(1_i64 << 62),
        ),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let mut program =
            non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
        program.functions[0].blocks[0].statements = vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                        rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                    },
                    ty: cell,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }];
        program.functions[0].blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
        let [tag, bits] = run_non_native_store_image(&types, &interner, &structs, &program);
        assert_eq!(
            (tag, bits),
            (crate::abi::TAG_INT, expected),
            "{width:?} add"
        );
    }
}

#[test]
fn non_native_modular_binary_operations_reduce_results() {
    let structs = crate::StructMeta::default();
    for (width, op, lhs, rhs, expected) in [
        (NumericWidth::SignedBits(7), MirBinOp::Shr, 512, 9, 4),
        (NumericWidth::SignedBits(7), MirBinOp::Shr, -513, 9, -5),
        (NumericWidth::SignedBits(7), MirBinOp::Shr, 63, 2, 15),
        (NumericWidth::I8, MirBinOp::Shr, 1024, 10, 4),
        (NumericWidth::UnsignedBits(9), MirBinOp::Shr, 4096, -1, 8),
        (NumericWidth::SignedBits(7), MirBinOp::Sub, -64, 1, 63),
        (NumericWidth::SignedBits(7), MirBinOp::Mul, 32, 3, -32),
        (NumericWidth::UnsignedBits(9), MirBinOp::Mul, 511, 2, 510),
        (NumericWidth::SignedBits(2), MirBinOp::Div, -2, -1, -2),
        (NumericWidth::SignedBits(7), MirBinOp::Mod, -7, 3, 2),
        (
            NumericWidth::UnsignedBits(33),
            MirBinOp::Shr,
            (1_i64 << 32),
            1,
            1_i64 << 31,
        ),
        (NumericWidth::UnsignedBits(1), MirBinOp::Shl, 1, 1, 0),
        (NumericWidth::SignedBits(63), MirBinOp::BitXor, -1, 1, -2),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let mut program =
            non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
        program.functions[0].blocks[0].statements = vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                        rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                    },
                    ty: cell,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }];
        program.functions[0].blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
        assert_eq!(
            run_non_native_store_image(&types, &interner, &structs, &program),
            [crate::abi::TAG_INT, expected],
            "{width:?} {op:?}"
        );
    }
}

#[test]
fn non_native_modular_operations_match_runner_value_semantics() {
    use radix_mir_values::{
        Value,
        value::{
            modular_word_bitnot, modular_word_bitwise_binop, modular_word_neg,
            modular_word_numeric_binop,
        },
    };

    let structs = crate::StructMeta::default();
    for width in [
        NumericWidth::UnsignedBits(1),
        NumericWidth::SignedBits(2),
        NumericWidth::SignedBits(7),
        NumericWidth::UnsignedBits(9),
        NumericWidth::SignedBits(17),
        NumericWidth::UnsignedBits(33),
        NumericWidth::SignedBits(63),
        NumericWidth::UnsignedBits(63),
        NumericWidth::I8,
        NumericWidth::U8,
        NumericWidth::I16,
        NumericWidth::U16,
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let (bits, min, max) = match width {
            NumericWidth::SignedBits(bits) => {
                (bits, -(1_i64 << (bits - 1)), (1_i64 << (bits - 1)) - 1)
            }
            NumericWidth::UnsignedBits(bits) => (bits, 0, ((1_u64 << bits) - 1) as i64),
            NumericWidth::I8 => (8, -128, 127),
            NumericWidth::U8 => (8, 0, 255),
            NumericWidth::I16 => (16, -32768, 32767),
            NumericWidth::U16 => (16, 0, 65535),
            _ => unreachable!(),
        };
        for (op, lhs, rhs) in [
            (MirBinOp::Add, max, 1),
            (MirBinOp::Sub, min, 1),
            (MirBinOp::Mul, max, 2),
            (MirBinOp::Div, min, -1),
            (MirBinOp::Shl, max, i64::from(bits - 1)),
            (MirBinOp::Shl, max, i64::from(bits)),
            (MirBinOp::Shr, min, i64::from(bits - 1)),
            (MirBinOp::Shr, min, i64::from(bits)),
            (MirBinOp::Add, i64::MAX, 1),
            (MirBinOp::Sub, i64::MIN, 1),
            (MirBinOp::Mul, i64::MAX, 3),
            (MirBinOp::Div, -17, 3),
            (MirBinOp::Div, i64::MIN, -1),
            (MirBinOp::Mod, -17, 3),
            (MirBinOp::Mod, 17, -3),
            (MirBinOp::BitAnd, -7, 13),
            (MirBinOp::BitOr, -7, 13),
            (MirBinOp::BitXor, -7, 13),
            (MirBinOp::Shl, 3, 63),
            (MirBinOp::Shl, -7, -1),
            (MirBinOp::Shr, 1024, 80),
            (MirBinOp::Shr, -1025, -1),
        ] {
            let reference = if matches!(
                op,
                MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div | MirBinOp::Mod
            ) {
                modular_word_numeric_binop(
                    Value::Int(lhs),
                    Value::Int(rhs),
                    op,
                    width,
                    Span::default(),
                )
            } else {
                modular_word_bitwise_binop(
                    Value::Int(lhs),
                    Value::Int(rhs),
                    op,
                    width,
                    Span::default(),
                )
            }
            .expect("runner value operation");
            let Value::Int(expected) = reference else {
                panic!("unexpected runner carrier")
            };
            let mut program =
                non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
            program.functions[0].blocks[0].statements = vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op,
                            lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                            rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                        },
                        ty: cell,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }];
            program.functions[0].blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
            assert_eq!(
                run_non_native_store_image(&types, &interner, &structs, &program),
                [crate::abi::TAG_INT, expected],
                "{width:?} {lhs} {op:?} {rhs}"
            );
            let outcome = run_non_native_in_interpreter(&types, &interner, &program);
            assert_eq!(outcome.result, Ok(()), "{width:?} {lhs} {op:?} {rhs}");
            assert_eq!(
                outcome.return_value,
                Some(Value::Int(expected)),
                "{width:?} {lhs} {op:?} {rhs}"
            );
        }
        for (op, operand) in [
            (MirUnOp::Neg, min),
            (MirUnOp::Neg, max),
            (MirUnOp::BitNot, min),
            (MirUnOp::BitNot, max),
            (MirUnOp::BitNot, -1),
        ] {
            let reference = match op {
                MirUnOp::Neg => modular_word_neg(Value::Int(operand), width, Span::default()),
                MirUnOp::BitNot => modular_word_bitnot(Value::Int(operand), width, Span::default()),
                _ => unreachable!(),
            }
            .expect("runner value operation");
            let Value::Int(expected) = reference else {
                panic!("unexpected runner carrier")
            };
            let mut program =
                non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
            program.functions[0].blocks[0].statements = vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Unary {
                            op,
                            operand: MirOperand::Constant(MirConstant::Int(operand)),
                        },
                        ty: cell,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }];
            program.functions[0].blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
            assert_eq!(
                run_non_native_store_image(&types, &interner, &structs, &program),
                [crate::abi::TAG_INT, expected],
                "{width:?} {op:?} {operand}"
            );
            let outcome = run_non_native_in_interpreter(&types, &interner, &program);
            assert_eq!(outcome.result, Ok(()), "{width:?} {op:?} {operand}");
            assert_eq!(
                outcome.return_value,
                Some(Value::Int(expected)),
                "{width:?} {op:?} {operand}"
            );
        }
    }
}

/// Compute exactly, then apply the destination policy at the typed store.
fn non_native_arithmetic_program(
    cell: MirType,
    number: MirType,
    slot: radix_lexer::Symbol,
    op: MirBinOp,
    lhs: i64,
    rhs: i64,
) -> MirProgram {
    let mut program =
        non_native_store_program(cell, number, 0, slot, radix_hir::HirStoreKind::Declaration);
    let store = &mut program.functions[0].blocks[0].statements[0];
    let MirStatementKind::RuntimeCall { call, .. } = &mut store.kind else {
        unreachable!()
    };
    call.args = vec![MirOperand::Temp(MirTempId(0))];
    program.functions[0].blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op,
                        lhs: MirOperand::Constant(MirConstant::Int(lhs)),
                        rhs: MirOperand::Constant(MirConstant::Int(rhs)),
                    },
                    ty: number,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    );
    program
}

unsafe extern "C" fn non_native_message_trap_probe(
    _arena: *mut std::ffi::c_void,
    message: *const u8,
    length: i64,
) {
    use std::io::Write;
    let bytes = unsafe { std::slice::from_raw_parts(message, usize::try_from(length).unwrap()) };
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "trap={}", String::from_utf8_lossy(bytes)).unwrap();
    stdout.flush().unwrap();
    std::process::exit(88);
}

#[test]
fn non_native_division_by_zero_failure_parity() {
    const CHILD: &str = "FABER_CLIF_DIV_ZERO_CASE";
    let cases = [
        (false, MirBinOp::Div),
        (false, MirBinOp::Mod),
        (true, MirBinOp::Div),
        (true, MirBinOp::Mod),
    ];
    let run_case = |index: usize| {
        let (modular, op) = cases[index];
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let width = NumericWidth::SignedBits(7);
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let mut program = non_native_arithmetic_program(cell, number, slot, op, 1, 0);
        if modular {
            program =
                non_native_store_program(cell, cell, 0, slot, radix_hir::HirStoreKind::Declaration);
            program.functions[0].blocks[0].statements = vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op,
                            lhs: MirOperand::Constant(MirConstant::Int(1)),
                            rhs: MirOperand::Constant(MirConstant::Int(0)),
                        },
                        ty: cell,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }];
            program.functions[0].blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
        }
        (types, interner, program)
    };
    if let Ok(index) = std::env::var(CHILD) {
        let (types, interner, program) = run_case(index.parse().unwrap());
        run_non_native_arithmetic_image(
            &types,
            &interner,
            &crate::StructMeta::default(),
            &program,
            false,
            true,
        );
        panic!("zero divisor returned");
    }
    let name = format!(
        "{}::non_native_division_by_zero_failure_parity",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    for (index, (modular, _)) in cases.iter().enumerate() {
        let (types, interner, program) = run_case(index);
        let outcome = run_non_native_in_interpreter(&types, &interner, &program);
        let errors = outcome.result.expect_err("interpreter division by zero");
        assert_eq!(errors.len(), 1);
        let (issue, message) = if *modular {
            (
                "modular_division_by_zero",
                radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED,
            )
        } else {
            (
                "runner_numerus_division_failed",
                radix_runtime_contract::trap::text::NUMERUS_DIVISION_FAILED,
            )
        };
        assert_eq!(errors[0].issue, issue);
        let child = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(&name)
            .arg("--nocapture")
            .env(CHILD, index.to_string())
            .output()
            .unwrap();
        assert_eq!(child.status.code(), Some(88), "{:?}", child);
        assert!(
            String::from_utf8_lossy(&child.stdout)
                .lines()
                .any(|line| line == format!("trap={message}"))
        );
    }
}

#[test]
fn signed_shift_sign_bit_is_exact_in_jit() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let slot = interner.intern("cell");
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let cell = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let structs = crate::StructMeta::default();
    for (lhs, rhs, expected) in [(-1, 63, i64::MIN), (-1, 62, -(1_i64 << 62)), (0, 64, 0)] {
        let program = non_native_arithmetic_program(cell, number, slot, MirBinOp::Shl, lhs, rhs);
        let [tag, value] =
            run_non_native_arithmetic_image(&types, &interner, &structs, &program, false, false);
        assert_eq!((tag, value), (crate::abi::TAG_INT, expected));
    }
}

#[test]
fn non_native_policy_arithmetic_matches_interpreter() {
    let structs = crate::StructMeta::default();
    for width in [
        NumericWidth::UnsignedBits(1),
        NumericWidth::SignedBits(2),
        NumericWidth::SignedBits(7),
        NumericWidth::UnsignedBits(9),
        NumericWidth::SignedBits(17),
        NumericWidth::UnsignedBits(33),
        NumericWidth::SignedBits(63),
        NumericWidth::UnsignedBits(63),
        NumericWidth::I8,
        NumericWidth::U8,
        NumericWidth::I16,
        NumericWidth::U16,
    ] {
        for policy in 0..3 {
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let slot = interner.intern("cell");
            let cell = MirType::semantic(match policy {
                0 => types.intern(radix_types::Type::ModularWord(width)),
                1 => types.intern(radix_types::Type::SaturatingWord(width)),
                _ => types.sized_numeric(Primitive::Int, width),
            });
            let number = MirType::semantic(types.primitive(Primitive::Int));
            let (min, max) = radix_mir_values::value::int_width_range(width);
            for (op, lhs, rhs) in [
                (MirBinOp::Add, 0, 1),
                (MirBinOp::Sub, 1, 1),
                (MirBinOp::Mul, 1, 1),
                (MirBinOp::Div, 1, 1),
                (MirBinOp::Mod, 1, 1),
                (MirBinOp::Shl, 1, 0),
                (MirBinOp::Shr, 1, 1),
                (MirBinOp::BitAnd, 1, 0),
                (MirBinOp::BitOr, 0, 1),
                (MirBinOp::BitXor, 1, 1),
                (MirBinOp::Add, max as i64, 1),
                (MirBinOp::Sub, min as i64, 1),
                (MirBinOp::Mul, max as i64, 2),
                (MirBinOp::Add, -1, 0),
                (MirBinOp::Add, min as i64, 0),
                (MirBinOp::Sub, max as i64, 0),
                (MirBinOp::Mul, min as i64, 1),
                (MirBinOp::Div, max as i64, 2),
                (MirBinOp::Div, min as i64, 2),
                (MirBinOp::Mod, max as i64, 2),
                (MirBinOp::Mod, min as i64, 2),
                (MirBinOp::Shl, 1, 1),
                (MirBinOp::Shl, max as i64, 1),
                (MirBinOp::Shl, min as i64, 1),
                (MirBinOp::Shr, max as i64, 1),
                (MirBinOp::Shr, min as i64, 1),
                (MirBinOp::BitAnd, min as i64, max as i64),
                (MirBinOp::BitOr, min as i64, max as i64),
                (MirBinOp::BitXor, min as i64, max as i64),
                (MirBinOp::BitAnd, -1, max as i64),
                (MirBinOp::BitOr, -1, 0),
                (MirBinOp::BitXor, -1, 0),
            ] {
                let exact = match op {
                    MirBinOp::Add => Some(i128::from(lhs) + i128::from(rhs)),
                    MirBinOp::Sub => Some(i128::from(lhs) - i128::from(rhs)),
                    MirBinOp::Mul => Some(i128::from(lhs) * i128::from(rhs)),
                    MirBinOp::Div => Some(i128::from(lhs).div_euclid(i128::from(rhs))),
                    MirBinOp::Mod => Some(i128::from(lhs).rem_euclid(i128::from(rhs))),
                    MirBinOp::Shl => Some(i128::from(lhs) << rhs),
                    MirBinOp::Shr => Some(i128::from(lhs) >> rhs),
                    MirBinOp::BitAnd => Some(i128::from(lhs) & i128::from(rhs)),
                    MirBinOp::BitOr => Some(i128::from(lhs) | i128::from(rhs)),
                    MirBinOp::BitXor => Some(i128::from(lhs) ^ i128::from(rhs)),
                    _ => unreachable!(),
                };
                // Out-of-range checked stores terminate in the JIT; the subprocess test below
                // checks representative failures. Never execute them in this process.
                if policy == 2 && exact.is_some_and(|value| !(min..=max).contains(&value)) {
                    continue;
                }
                let program = non_native_arithmetic_program(cell, number, slot, op, lhs, rhs);
                let outcome = run_non_native_in_interpreter(&types, &interner, &program);
                assert_eq!(
                    outcome.result,
                    Ok(()),
                    "{width:?} policy={policy} {op:?} {lhs} {rhs}"
                );
                let expected = match outcome.return_value {
                    Some(radix_mir_values::Value::Int(value)) => value,
                    Some(radix_mir_values::Value::UInt(value)) => value as i64,
                    other => panic!("unexpected interpreter value: {other:?}"),
                };
                if policy == 1
                    && let Some(exact) = exact
                {
                    assert_eq!(
                        outcome.return_value,
                        Some(radix_mir_values::value::saturating_word_result(
                            exact, width
                        ))
                    );
                }
                assert_eq!(
                    run_non_native_store_image(&types, &interner, &structs, &program),
                    [crate::abi::TAG_INT, expected],
                    "{width:?} policy={policy} {op:?}"
                );
            }
        }
    }
}

#[test]
fn non_native_saturating_and_trapping_arithmetic() {
    let structs = crate::StructMeta::default();
    for width in [
        NumericWidth::UnsignedBits(1),
        NumericWidth::SignedBits(2),
        NumericWidth::SignedBits(7),
        NumericWidth::UnsignedBits(9),
        NumericWidth::SignedBits(17),
        NumericWidth::UnsignedBits(33),
        NumericWidth::SignedBits(63),
        NumericWidth::UnsignedBits(63),
    ] {
        let (min, max) = match width {
            NumericWidth::SignedBits(bits) => (-(1_i64 << (bits - 1)), (1_i64 << (bits - 1)) - 1),
            NumericWidth::UnsignedBits(bits) => (0, ((1_u64 << bits) - 1) as i64),
            _ => unreachable!(),
        };
        for saturating in [false, true] {
            let mut types = TypeTable::new();
            let mut interner = Interner::new();
            let slot = interner.intern("cell");
            let cell = MirType::semantic(if saturating {
                types.intern(radix_types::Type::SaturatingWord(width))
            } else {
                types.sized_numeric(Primitive::Int, width)
            });
            for (op, lhs, rhs, expected) in [
                (MirBinOp::Add, max, 0, max),
                (MirBinOp::Sub, min, 0, min),
                (MirBinOp::Mul, max, 1, max),
            ] {
                let number = MirType::semantic(types.primitive(Primitive::Int));
                let program = non_native_arithmetic_program(cell, number, slot, op, lhs, rhs);
                assert_eq!(
                    run_non_native_store_image(&types, &interner, &structs, &program),
                    [crate::abi::TAG_INT, expected],
                    "{width:?} saturating={saturating}"
                );
                let outcome = run_non_native_in_interpreter(&types, &interner, &program);
                assert_eq!(outcome.result, Ok(()), "{width:?} {op:?}");
                assert_eq!(
                    outcome.return_value,
                    Some(radix_mir_values::Value::Int(expected)),
                    "{width:?} {op:?}"
                );
            }
            if saturating {
                for (op, lhs, rhs, expected) in [
                    (MirBinOp::Add, max, 1, max),
                    (MirBinOp::Sub, min, 1, min),
                    (MirBinOp::Mul, max, 2, max),
                ] {
                    let number = MirType::semantic(types.primitive(Primitive::Int));
                    let program = non_native_arithmetic_program(cell, number, slot, op, lhs, rhs);
                    assert_eq!(
                        run_non_native_store_image(&types, &interner, &structs, &program),
                        [crate::abi::TAG_INT, expected],
                        "{width:?} saturating overflow"
                    );
                    let outcome = run_non_native_in_interpreter(&types, &interner, &program);
                    assert_eq!(outcome.result, Ok(()), "{width:?} {op:?}");
                    assert_eq!(
                        outcome.return_value,
                        Some(radix_mir_values::Value::Int(expected)),
                        "{width:?} {op:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn non_native_trapping_arithmetic_overflow_reports_identity() {
    const CHILD: &str = "FABER_CLIF_ARITH_OVERFLOW_CASE";
    let cases = [
        (NumericWidth::UnsignedBits(1), MirBinOp::Add, 1, 1),
        (NumericWidth::UnsignedBits(1), MirBinOp::Sub, 0, 1),
        (NumericWidth::SignedBits(2), MirBinOp::Add, 1, 1),
        (NumericWidth::SignedBits(2), MirBinOp::Sub, -2, 1),
        (NumericWidth::SignedBits(7), MirBinOp::Mul, 63, 2),
        (NumericWidth::UnsignedBits(9), MirBinOp::Add, 511, 1),
        (NumericWidth::SignedBits(17), MirBinOp::Sub, -65536, 1),
        (
            NumericWidth::UnsignedBits(33),
            MirBinOp::Mul,
            (1_i64 << 33) - 1,
            2,
        ),
        (
            NumericWidth::SignedBits(63),
            MirBinOp::Add,
            (1_i64 << 62) - 1,
            1,
        ),
        (NumericWidth::UnsignedBits(63), MirBinOp::Add, i64::MAX, 1),
        (NumericWidth::I8, MirBinOp::Add, 127, 1),
        (NumericWidth::U8, MirBinOp::Sub, 0, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::Div, 512, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::Mod, 1023, 1024),
        (NumericWidth::UnsignedBits(9), MirBinOp::Shl, 511, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::Shr, 1024, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::BitAnd, -1, 1023),
        (NumericWidth::UnsignedBits(9), MirBinOp::BitOr, 512, 1),
        (NumericWidth::UnsignedBits(9), MirBinOp::BitXor, 512, 1),
    ];
    if let Ok(index) = std::env::var(CHILD) {
        let (width, op, lhs, rhs) = cases[index.parse::<usize>().unwrap()];
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_arithmetic_program(cell, number, slot, op, lhs, rhs);
        let structs = crate::StructMeta::default();
        let result =
            run_non_native_arithmetic_image(&types, &interner, &structs, &program, true, false);
        panic!("overflow must trap, returned {result:?}");
    }
    let name = format!(
        "{}::non_native_trapping_arithmetic_overflow_reports_identity",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    for (index, case) in cases.iter().enumerate() {
        let child = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(&name)
            .arg("--nocapture")
            .env(CHILD, index.to_string())
            .output()
            .expect("spawn overflow child");
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert_eq!(
            child.status.code(),
            Some(TRAP_STORE_EXIT),
            "case {case:?}, stdout={stdout:?}, stderr={:?}",
            String::from_utf8_lossy(&child.stderr)
        );
        let (width, op, lhs, rhs) = *case;
        let (lhs, rhs) = (i128::from(lhs), i128::from(rhs));
        let value = match op {
            MirBinOp::Add => lhs + rhs,
            MirBinOp::Sub => lhs - rhs,
            MirBinOp::Mul => lhs * rhs,
            MirBinOp::Div => lhs / rhs,
            MirBinOp::Mod => lhs % rhs,
            MirBinOp::Shl => lhs << rhs,
            MirBinOp::Shr => lhs >> rhs,
            MirBinOp::BitAnd => lhs & rhs,
            MirBinOp::BitOr => lhs | rhs,
            MirBinOp::BitXor => lhs ^ rhs,
            _ => unreachable!(),
        };
        let (prefix, unsigned) = match width {
            NumericWidth::SignedBits(bits) => (format!("i{bits}"), 0),
            NumericWidth::UnsignedBits(bits) => (format!("u{bits}"), 1),
            NumericWidth::I8 => ("i8".to_owned(), 0),
            NumericWidth::U8 => ("u8".to_owned(), 1),
            _ => unreachable!(),
        };
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_arithmetic_program(cell, number, slot, op, lhs as i64, rhs as i64);
        let outcome = run_non_native_in_interpreter(&types, &interner, &program);
        let errors = outcome.result.expect_err("interpreter store must trap");
        assert_eq!(errors.len(), 1);
        let error = &errors[0];
        assert_eq!(error.issue, "implicit_store_out_of_range");
        assert_eq!(error.arg("value"), Some(value.to_string().as_str()));
        assert_eq!(error.arg("type"), Some(prefix.as_str()));
        assert_eq!(error.arg("store"), Some("declaration"));
        assert_eq!(error.arg("slot"), Some("cell"));
        let expected = format!(
            "trap_store value={value} unsigned={unsigned} suffix= does not fit in `{prefix}` (declaration of `cell`)"
        );
        assert!(
            stdout.lines().any(|line| line == expected),
            "case {case:?}: {stdout:?}"
        );
    }
}

/// Status the store-trap probe exits the child with: the trap runtime
/// contract never returns, and neither libtest nor a panic produces it.
const TRAP_STORE_EXIT: i32 = 86;

/// Record one store-trap call and honor its never-returns contract: write
/// `trap_store value=<v> unsigned=<flag> suffix=<suffix>` and exit the child
/// before the emitted backstop trap ends the process with a signal.
unsafe extern "C" fn trap_store_probe(
    _arena: *mut std::ffi::c_void,
    value: i64,
    suffix: *const u8,
    length: i64,
    unsigned: i8,
) {
    use std::io::Write;
    let suffix = usize::try_from(length)
        .ok()
        .map(|length| unsafe { std::slice::from_raw_parts(suffix, length) })
        .map_or_else(String::new, |bytes| {
            String::from_utf8_lossy(bytes).into_owned()
        });
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(
        stdout,
        "trap_store value={value} unsigned={unsigned} suffix={suffix}"
    );
    let _ = stdout.flush();
    std::process::exit(TRAP_STORE_EXIT);
}

unsafe extern "C" fn trap_store_wide_probe(
    _arena: *mut std::ffi::c_void,
    low: i64,
    high: i64,
    suffix: *const u8,
    length: i64,
    unsigned: i8,
) {
    use std::io::Write;
    let value = ((u128::from(high as u64) << 64) | u128::from(low as u64)) as i128;
    let suffix = unsafe { std::slice::from_raw_parts(suffix, length as usize) };
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(
        stdout,
        "trap_store value={value} unsigned={unsigned} suffix={}",
        String::from_utf8_lossy(suffix)
    );
    let _ = stdout.flush();
    std::process::exit(TRAP_STORE_EXIT);
}

/// One out-of-range non-native store: the width, the value one past an edge,
/// the checked store site and the trap record the run must produce.
struct OutOfRangeCase {
    width: NumericWidth,
    value: i64,
    kind: radix_hir::HirStoreKind,
    slot: &'static str,
    suffix: &'static str,
    unsigned: i8,
}

/// Out-of-range non-native stores reach the runtime store trap when executed:
/// one past each edge of `u24` (declaration of `cell`) and `i40` (assignment
/// to `moved`), and a negative `u24` store, is lowered and run in a spawned
/// child of this test binary, and the probe records the exact value, the
/// exact-width suffix and the unsigned-slot flag. The child is required
/// because the store-trap contract never returns: the probe records the call
/// and exits before the backstop trap. The in-range extremes store unchanged
/// in `non_native_cells_store_their_exact_boundary_values`, so a trap at one
/// past the edge and unchanged storage at the edge itself pin the exact-width
/// bound at runtime; the emitted comparison constants and branch are
/// inspected in `non_native_trapping_stores_emit_the_exact_width_boundary`.
#[test]
fn non_native_out_of_range_stores_reach_the_store_trap() {
    const CHILD_CASE: &str = "FABER_CLIF_TRAP_STORE_CASE";
    let cases = [
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(24),
            value: 16_777_216,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `u24` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(24),
            value: -1,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `u24` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(40),
            value: -(1_i64 << 39) - 1,
            kind: radix_hir::HirStoreKind::Assignment,
            slot: "moved",
            suffix: " does not fit in `i40` (assignment to `moved`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(40),
            value: 1_i64 << 39,
            kind: radix_hir::HirStoreKind::Assignment,
            slot: "moved",
            suffix: " does not fit in `i40` (assignment to `moved`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(1),
            value: 2,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `u1` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(2),
            value: 2,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `i2` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(2),
            value: -3,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `i2` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(17),
            value: 1 << 17,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `u17` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(17),
            value: -(1_i64 << 16) - 1,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `i17` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(33),
            value: 1 << 33,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `u33` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(33),
            value: 1 << 32,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `i33` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::UnsignedBits(63),
            value: -1,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `u63` (declaration of `cell`)",
            unsigned: 1,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(63),
            value: 1 << 62,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `i63` (declaration of `cell`)",
            unsigned: 0,
        },
        OutOfRangeCase {
            width: NumericWidth::SignedBits(63),
            value: -(1_i64 << 62) - 1,
            kind: radix_hir::HirStoreKind::Declaration,
            slot: "cell",
            suffix: " does not fit in `i63` (declaration of `cell`)",
            unsigned: 0,
        },
    ];
    if let Ok(child) = std::env::var(CHILD_CASE) {
        // Child: run the selected case; the trap probe exits the process from
        // inside the runtime call.
        let case = &cases[child.parse::<usize>().expect("a child case index")];
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern(case.slot);
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, case.width));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_store_program(cell, number, case.value, slot, case.kind);
        let structs = crate::StructMeta::default();
        let symbols = [
            (
                crate::abi::SET_DISPLAY_TOKENS.name,
                probe_tokens as *const u8,
            ),
            (
                crate::abi::CALL_ENTER.name,
                call_boundary_value as *const u8,
            ),
            (
                crate::abi::CALL_LEAVE.name,
                call_boundary_value as *const u8,
            ),
            (crate::abi::TRAP.name, trap_value as *const u8),
            (crate::abi::TRAP_STORE.name, trap_store_probe as *const u8),
        ];
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let jit =
            lower_program_jit_value(&input, &symbols).expect("a non-native store image emits");
        let mut probe = EmptyEntryProbe::default();
        let mut result = [0_i64; 2];
        // SAFETY: the token callback uses the hidden arena only as this live probe, and `result`
        // has room for the two words the shim stores.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), result.as_mut_ptr()) };
        panic!("the out-of-range store must reach the trap, not return {status}");
    }
    let name = format!(
        "{}::non_native_out_of_range_stores_reach_the_store_trap",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    for (index, case) in cases.iter().enumerate() {
        let child = Command::new(std::env::current_exe().expect("the test binary path"))
            .arg("--exact")
            .arg(&name)
            .arg("--nocapture")
            .env(CHILD_CASE, index.to_string())
            .output()
            .expect("spawn the trap-store child");
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert_eq!(
            child.status.code(),
            Some(TRAP_STORE_EXIT),
            "case {index} must end inside the store trap, stdout: {stdout}"
        );
        let expected = format!(
            "trap_store value={} unsigned={} suffix={}",
            case.value, case.unsigned, case.suffix
        );
        assert!(
            stdout.lines().any(|line| line == expected),
            "case {index} recorded {stdout:?}"
        );
    }
}

/// A float constant converting into a non-native integer cell through the
/// plain (store-free) explicit conversion, the entry result being the cell.
fn non_native_float_conversion_program(types: &TypeTable, cell: MirType, value: f64) -> MirProgram {
    let float_ty = MirType::semantic(types.primitive(Primitive::Float));
    let conversion = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: float_ty.clone(),
                    target_ty: cell.clone(),
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Constant(MirConstant::Float(value))],
                return_ty: cell.clone(),
            },
        },
        span: Span::default(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, cell.clone())],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: float_ty,
                span: Span::default(),
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![conversion],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: cell,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// Lower and run one non-native float-conversion image. The image's cold trap
/// path calls the conversion-fault runtime symbol, so the symbol list carries
/// a probe for it even on runs that never take the branch.
fn run_non_native_float_conversion_image(
    types: &TypeTable,
    interner: &Interner,
    structs: &crate::StructMeta,
    program: &MirProgram,
) -> [i64; 2] {
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            probe_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (
            crate::abi::TRAP_CONVERSION_FAULT.name,
            trap_conversion_probe as *const u8,
        ),
    ];
    let input = ProgramInput {
        structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit =
        lower_program_jit_value(&input, &symbols).expect("a non-native float conversion emits");
    let mut probe = EmptyEntryProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback uses the hidden arena only as this live probe, and `cell` has
    // room for the two words the shim stores.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

#[test]
fn non_native_float_wrapping_residues() {
    let structs = crate::StructMeta::default();
    let two64 = 18_446_744_073_709_551_616.0;
    let two63 = 9_223_372_036_854_775_808.0;
    for (width, value, expected) in [
        (NumericWidth::UnsignedBits(8), two64, 0),
        (NumericWidth::UnsignedBits(8), -2.0, 254),
        (NumericWidth::UnsignedBits(8), -300.0, 212),
        (NumericWidth::I64, two64, 0),
        (NumericWidth::I64, two64 + 4096.0, 4096),
        (NumericWidth::I64, two63, i64::MIN),
        (
            NumericWidth::I64,
            -(two63 + 2048.0),
            9_223_372_036_854_773_760,
        ),
        (NumericWidth::I64, -2.0, -2),
        (NumericWidth::UnsignedBits(8), f64::INFINITY, 255),
        (NumericWidth::UnsignedBits(8), f64::NEG_INFINITY, 0),
        (NumericWidth::UnsignedBits(8), f64::NAN, 0),
    ] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let cell = MirType::semantic(types.intern(radix_types::Type::ModularWord(width)));
        for store in [false, true] {
            let mut program = non_native_float_conversion_program(&types, cell, value);
            if store {
                let MirStatementKind::RuntimeCall { call, .. } =
                    &mut program.functions[0].blocks[0].statements[0].kind
                else {
                    unreachable!()
                };
                let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
                    unreachable!()
                };
                conversion.store = Some(radix_hir::HirStoreSite {
                    kind: radix_hir::HirStoreKind::Declaration,
                    slot: None,
                    inferred_from: None,
                    inferred_text: None,
                });
            }
            let result =
                run_non_native_float_conversion_image(&types, &interner, &structs, &program);
            assert_eq!(
                result,
                [crate::abi::TAG_INT, expected],
                "{width:?}: {value}, store={store}"
            );
        }
    }
}

/// A float truncating into a non-native integer keeps the interpreter's
/// contract: finite values whose truncation toward zero lies in the exact
/// K-bit range store the truncated value (`fractus ↦ numerus` rounds toward
/// zero), across signed and unsigned widths and both sides of zero.
#[test]
fn non_native_float_conversions_truncate_into_the_exact_width() {
    let structs = crate::StructMeta::default();
    for (width, value, expected) in [
        (NumericWidth::SignedBits(7), 12.9, 12),
        (NumericWidth::SignedBits(7), -12.9, -12),
        (NumericWidth::SignedBits(7), -64.0, -64),
        (NumericWidth::SignedBits(7), 63.9, 63),
        (NumericWidth::SignedBits(9), -64.5, -64),
        (NumericWidth::UnsignedBits(9), 511.9, 511),
        (NumericWidth::UnsignedBits(9), 0.5, 0),
        (NumericWidth::UnsignedBits(9), -0.5, 0),
        (
            NumericWidth::UnsignedBits(33),
            8_589_934_591.0,
            8_589_934_591,
        ),
        (NumericWidth::UnsignedBits(1), 1.9, 1),
        (NumericWidth::UnsignedBits(1), -0.5, 0),
        (NumericWidth::SignedBits(2), 1.9, 1),
        (NumericWidth::SignedBits(2), -2.9, -2),
        (NumericWidth::UnsignedBits(17), 131_071.9, 131_071),
        (NumericWidth::SignedBits(17), -65_536.5, -65_536),
        (
            NumericWidth::SignedBits(33),
            -4_294_967_296.5,
            -4_294_967_296,
        ),
        (
            NumericWidth::SignedBits(63),
            (-(1_i64 << 62)) as f64,
            -(1_i64 << 62),
        ),
        (
            NumericWidth::SignedBits(63),
            (1_i64 << 62) as f64 - 512.0,
            (1_i64 << 62) - 512,
        ),
        (
            NumericWidth::UnsignedBits(63),
            (1_u64 << 63) as f64 - 1024.0,
            i64::MAX - 1023,
        ),
    ] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let program = non_native_float_conversion_program(&types, cell, value);
        let [tag, bits] =
            run_non_native_float_conversion_image(&types, &interner, &structs, &program);
        assert_eq!(tag, crate::abi::TAG_INT, "{width:?} conversion tag");
        assert_eq!(
            bits, expected,
            "{width:?} trunc({value}) exact-width conversion"
        );
        let outcome = run_non_native_in_interpreter(&types, &interner, &program);
        assert_eq!(outcome.result, Ok(()), "{width:?} trunc({value})");
        let actual = match outcome.return_value {
            Some(radix_mir_values::Value::Int(value)) => value,
            Some(radix_mir_values::Value::UInt(value)) => value as i64,
            other => panic!("unexpected interpreter value: {other:?}"),
        };
        assert_eq!(actual, expected, "{width:?} trunc({value})");
    }
}

/// Conversion results survive a typed call and the I64 entry cell on both sides
/// of each carrier transition. These value checks do not assert slot types.
#[test]
fn non_native_float_conversion_results_cross_calls_and_cells() {
    let structs = crate::StructMeta::default();
    for bits in [7, 8, 9, 15, 16, 17, 31, 32, 33] {
        for signed in [false, true] {
            let width = if signed {
                NumericWidth::SignedBits(bits)
            } else {
                NumericWidth::UnsignedBits(bits)
            };
            let expected = if signed {
                -(1_i64 << (bits - 1))
            } else {
                (1_i64 << bits) - 1
            };
            let mut types = TypeTable::new();
            let interner = Interner::new();
            let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
            let mut program = non_native_float_conversion_program(&types, cell, expected as f64);
            let mut callee = program.functions[0].clone();
            callee.id = MirFunctionId(1);
            callee.params = vec![owned_param(0, cell)];
            callee.blocks[0].statements.clear();
            let entry = &mut program.functions[0];
            entry.temps[0].ty = cell;
            entry.blocks[0].statements.push(MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                },
                span: Span::default(),
            });
            entry.blocks[0].terminator.kind =
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
            program.functions.push(callee);
            let result =
                run_non_native_float_conversion_image(&types, &interner, &structs, &program);
            assert_eq!(result, [crate::abi::TAG_INT, expected], "{width:?}");
        }
    }
}

/// Status the conversion-fault probe exits the child with: the trap runtime
/// contract never returns, and neither libtest nor a panic produces it.
const TRAP_CONVERSION_EXIT: i32 = 87;

/// Record one conversion-fault call and honor its never-returns contract:
/// write `trap_conversion out_of_range=<flag>` and exit the child before the
/// emitted backstop trap ends the process with a signal. The flag is the
/// failure class the interpreter also reports for a float truncation outside
/// the exact width range (out of range, not a generic failure).
unsafe extern "C" fn trap_conversion_probe(
    _arena: *mut std::ffi::c_void,
    _from: *const u8,
    _to: *const u8,
    out_of_range: i8,
) {
    use std::io::Write;
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "trap_conversion out_of_range={out_of_range}");
    let _ = stdout.flush();
    std::process::exit(TRAP_CONVERSION_EXIT);
}

/// Float conversions that the exact K-bit range refuses reach the conversion
/// fault at runtime, with the out-of-range failure class: a finite value one
/// truncation step past each edge, and nonfinite payloads (NaN, ±∞), which
/// the interpreter also refuses (`float_truncation_fits_width`). Each case
/// lowers and runs in a spawned child of this test binary because the trap
/// contract never returns.
#[test]
fn non_native_float_conversions_out_of_range_reach_the_conversion_fault() {
    const CHILD_CASE: &str = "FABER_CLIF_FLOAT_TRAP_CASE";
    let cases = [
        (NumericWidth::SignedBits(7), -64.5 - 1.0),
        (NumericWidth::SignedBits(7), 64.0),
        (NumericWidth::UnsignedBits(9), 512.5),
        (NumericWidth::UnsignedBits(9), f64::NAN),
        (NumericWidth::UnsignedBits(9), f64::INFINITY),
        (NumericWidth::UnsignedBits(1), 2.0),
        (NumericWidth::SignedBits(2), 2.0),
        (NumericWidth::SignedBits(2), -3.0),
        (NumericWidth::UnsignedBits(17), 131_072.0),
        (NumericWidth::SignedBits(17), -(1_i64 << 16) as f64 - 1.0),
        (NumericWidth::UnsignedBits(33), 8_589_934_592.0),
        (NumericWidth::SignedBits(33), (1_i64 << 32) as f64),
        (NumericWidth::UnsignedBits(63), (1_u64 << 63) as f64),
        (NumericWidth::SignedBits(63), (1_i64 << 62) as f64),
        (NumericWidth::SignedBits(63), -(1_i64 << 62) as f64 - 1024.0),
    ];
    if let Ok(child) = std::env::var(CHILD_CASE) {
        // Child: run the selected case; the trap probe exits the process from
        // inside the runtime call.
        let (width, value) = cases[child.parse::<usize>().expect("a child case index")];
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let cell = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let program = non_native_float_conversion_program(&types, cell, value);
        let structs = crate::StructMeta::default();
        let [tag, _] = run_non_native_float_conversion_image(&types, &interner, &structs, &program);
        panic!("the out-of-range conversion must reach the trap, not return tag {tag}");
    }
    let name = format!(
        "{}::non_native_float_conversions_out_of_range_reach_the_conversion_fault",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    for (index, (width, value)) in cases.iter().enumerate() {
        let child = Command::new(std::env::current_exe().expect("the test binary path"))
            .arg("--exact")
            .arg(&name)
            .arg("--nocapture")
            .env(CHILD_CASE, index.to_string())
            .output()
            .expect("spawn the conversion-trap child");
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert_eq!(
            child.status.code(),
            Some(TRAP_CONVERSION_EXIT),
            "case {index} ({width:?}, {value}) must end inside the conversion trap, stdout: {stdout}"
        );
        let expected = "trap_conversion out_of_range=1";
        assert!(
            stdout.lines().any(|line| line == expected),
            "case {index} recorded {stdout:?}"
        );
    }
}

/// A saturating store at a non-native width clamps into the exact K-bit range,
/// matching the interpreter's saturating-word carrier: out-of-range values
/// clamp to the nearest edge, in-range values (including the edges themselves)
/// store unchanged.
#[test]
fn non_native_saturating_stores_clamp_to_the_exact_width() {
    let structs = crate::StructMeta::default();
    for (width, value, expected) in [
        (NumericWidth::SignedBits(7), 64, 63),
        (NumericWidth::SignedBits(7), -65, -64),
        (NumericWidth::SignedBits(9), 256, 255),
        (NumericWidth::SignedBits(9), -257, -256),
        (NumericWidth::SignedBits(9), -1, -1),
        (NumericWidth::SignedBits(2), 1, 1),
        (NumericWidth::SignedBits(2), -2, -2),
        (NumericWidth::UnsignedBits(1), 1, 1),
        (NumericWidth::UnsignedBits(9), 512, 511),
        (NumericWidth::UnsignedBits(9), -1, 0),
        (NumericWidth::UnsignedBits(33), 1 << 33, (1_i64 << 33) - 1),
        (NumericWidth::SignedBits(40), 1_i64 << 39, (1_i64 << 39) - 1),
        (
            NumericWidth::SignedBits(40),
            -(1_i64 << 39) - 1,
            -(1_i64 << 39),
        ),
        (NumericWidth::SignedBits(2), 2, 1),
        (NumericWidth::SignedBits(2), -3, -2),
        (NumericWidth::UnsignedBits(1), 2, 1),
        (NumericWidth::UnsignedBits(17), 1 << 17, (1 << 17) - 1),
        (NumericWidth::UnsignedBits(17), -1, 0),
        (NumericWidth::SignedBits(17), 1 << 16, (1 << 16) - 1),
        (
            NumericWidth::SignedBits(17),
            -(1_i64 << 16) - 1,
            -(1_i64 << 16),
        ),
        (NumericWidth::SignedBits(33), 1 << 32, (1_i64 << 32) - 1),
        (
            NumericWidth::SignedBits(33),
            -(1_i64 << 32) - 1,
            -(1_i64 << 32),
        ),
        (NumericWidth::UnsignedBits(63), -1, 0),
        (NumericWidth::SignedBits(63), 1 << 62, (1_i64 << 62) - 1),
        (
            NumericWidth::SignedBits(63),
            -(1_i64 << 62) - 1,
            -(1_i64 << 62),
        ),
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let slot = interner.intern("cell");
        let cell = MirType::semantic(types.intern(radix_types::Type::SaturatingWord(width)));
        let number = MirType::semantic(types.primitive(Primitive::Int));
        let program = non_native_store_program(
            cell,
            number,
            value,
            slot,
            radix_hir::HirStoreKind::Declaration,
        );
        let [tag, bits] = run_non_native_store_image(&types, &interner, &structs, &program);
        assert_eq!(
            (tag, bits),
            (crate::abi::TAG_INT, expected),
            "{width:?} saturating store of {value}"
        );
    }
}

#[test]
fn returned_u64_shift_crosses_failable_call_as_exact_value() {
    let mut types = TypeTable::new();
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let span = Span::default();
    let temp = |id, ty| MirTemp {
        id: MirTempId(id),
        ty,
        span,
    };
    let block = |id, statements, kind| MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span },
        span,
    };
    let assign = |id, ty, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(id),
                ty,
                kind,
                span,
            },
        },
        span,
    };
    let function = |id, temps, blocks, return_ty, error_ty| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps,
        blocks,
        return_ty,
        error_ty,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
    let mut helper = function(
        1,
        vec![temp(0, u64_ty)],
        vec![block(
            0,
            vec![assign(
                0,
                u64_ty,
                MirValueKind::Binary {
                    op: MirBinOp::Shl,
                    lhs: MirOperand::Constant(MirConstant::Int(1)),
                    rhs: MirOperand::Constant(MirConstant::Int(63)),
                },
            )],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        )],
        u64_ty,
        Some(text),
    );
    helper.params.push(MirParam {
        local: MirLocalId(0),
        name: None,
        ty: u64_ty,
        mode: MirParamMode::Owned,
        span,
    });
    helper.locals.push(integer_local(0, u64_ty));
    if let MirStatementKind::Assign {
        value:
            MirValue {
                kind: MirValueKind::Binary { lhs, .. },
                ..
            },
        ..
    } = &mut helper.blocks[0].statements[0].kind
    {
        *lhs = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    }
    let store = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(3))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind: radix_hir::HirStoreKind::Assignment,
                        slot: None,
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: u64_ty,
                    target_ty: u64_ty,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Temp(MirTempId(0))],
                return_ty: u64_ty,
            },
        },
        span,
    };
    let save = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(0)),
            value: MirValue {
                id: MirValueId(4),
                ty: u64_ty,
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(3))),
                span,
            },
        },
        span,
    };
    let initial = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(0)),
            value: MirValue {
                id: MirValueId(5),
                ty: u64_ty,
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                span,
            },
        },
        span,
    };
    let mut entry = function(
        0,
        vec![
            temp(0, u64_ty),
            temp(1, text),
            temp(2, boolean),
            temp(3, u64_ty),
        ],
        vec![
            block(
                0,
                vec![initial],
                MirTerminatorKind::TryCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    ok_block: MirBlockId(1),
                    error_place: MirPlace::temp(MirTempId(1)),
                    error_block: MirBlockId(3),
                },
            ),
            block(
                1,
                vec![
                    store,
                    save,
                    assign(
                        2,
                        boolean,
                        MirValueKind::Binary {
                            op: MirBinOp::Eq,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::UInt(1_u64 << 63)),
                        },
                    ),
                ],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(2)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(3),
                },
            ),
            block(
                2,
                vec![],
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(1)))),
            ),
            block(
                3,
                vec![],
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
            ),
        ],
        number,
        None,
    );
    entry.locals.push(integer_local(0, u64_ty));
    let program = MirProgram {
        functions: vec![entry.clone(), helper.clone()],
    };
    let cell = run_unit_parameter_image(
        &types,
        &Interner::new(),
        &crate::StructMeta::default(),
        &program,
    );
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);

    // A wrapper must forward the high bit through its own failable return.
    let wrapper = function(
        2,
        vec![temp(0, u64_ty), temp(1, text)],
        vec![
            block(
                0,
                vec![],
                MirTerminatorKind::TryCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Constant(MirConstant::Int(1))],
                    ok_block: MirBlockId(1),
                    error_place: MirPlace::temp(MirTempId(1)),
                    error_block: MirBlockId(2),
                },
            ),
            block(
                1,
                vec![],
                MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
            ),
            block(
                2,
                vec![],
                MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
            ),
        ],
        u64_ty,
        Some(text),
    );
    if let MirTerminatorKind::TryCall { callee, args, .. } = &mut entry.blocks[0].terminator.kind {
        *callee = MirCallee::Function(MirFunctionId(2));
        args.clear();
    } else {
        panic!("expected entry call");
    }
    let program = MirProgram {
        functions: vec![entry, wrapper, helper],
    };
    let cell = run_unit_parameter_image(
        &types,
        &Interner::new(),
        &crate::StructMeta::default(),
        &program,
    );
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
}

#[derive(Default)]
struct BareIntProbe {
    printed: Vec<String>,
}

unsafe extern "C" fn bare_int_set_tokens(
    _arena: *mut std::ffi::c_void,
    _t: *const u8,
    _tl: i64,
    _f: *const u8,
    _fl: i64,
    _n: *const u8,
    _nl: i64,
    _u: *const u8,
    _ul: i64,
) {
}

unsafe extern "C" fn bare_int_print_i64(arena: *mut std::ffi::c_void, _stream: i32, value: i64) {
    // SAFETY: tests pass `&mut BareIntProbe` as the hidden arena pointer.
    let probe = unsafe { &mut *arena.cast::<BareIntProbe>() };
    probe.printed.push(value.to_string());
}

unsafe extern "C" fn bare_int_print_wide(
    arena: *mut std::ffi::c_void,
    _stream: i32,
    low: i64,
    high: i64,
) {
    // SAFETY: tests pass `&mut BareIntProbe` as the hidden arena pointer.
    let probe = unsafe { &mut *arena.cast::<BareIntProbe>() };
    let exact =
        ((u128::from(high.cast_unsigned()) << 64) | u128::from(low.cast_unsigned())).cast_signed();
    probe.printed.push(exact.to_string());
}

const BARE_INT_OVERFLOW_EXIT: i32 = 87;

unsafe extern "C" fn bare_int_trap_probe(
    _arena: *mut std::ffi::c_void,
    ptr: *const u8,
    length: i64,
) {
    use std::io::Write;
    let message = usize::try_from(length)
        .ok()
        .map(|len| unsafe { std::slice::from_raw_parts(ptr, len) })
        .map_or_else(String::new, |bytes| {
            String::from_utf8_lossy(bytes).into_owned()
        });
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "trap={message}");
    let _ = stdout.flush();
    std::process::exit(BARE_INT_OVERFLOW_EXIT);
}

fn bare_int_store_stmt(
    destination: MirPlace,
    source: MirOperand,
    source_ty: MirType,
    target_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind: radix_hir::HirStoreKind::Declaration,
                        slot: None,
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![source],
                return_ty: target_ty,
            },
        },
        span: Span::default(),
    }
}

fn bare_int_print_stmt(operand: MirOperand, void_ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Diagnostic(radix_mir::MirDiagnosticKind::Print),
                args: vec![operand],
                return_ty: void_ty,
            },
        },
        span: Span::default(),
    }
}

#[test]
fn bare_int_unsigned_store_and_print_preserve_exact_high_values() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let unsigned = MirType::semantic(types.primitive(Primitive::Unsigned));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    // Compute 2^63 via `i64::MAX + 1`, store into bare `unsigned`, print it,
    // then store `u64::MAX` into bare `unsigned`, print it, and return it.
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, unsigned), integer_local(1, unsigned)],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: int_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                ty: int_ty,
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Constant(MirConstant::Int(i64::MAX)),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                span,
                            },
                        },
                        span,
                    },
                    bare_int_store_stmt(
                        MirPlace::local(MirLocalId(0)),
                        MirOperand::Temp(MirTempId(0)),
                        int_ty,
                        unsigned,
                    ),
                    bare_int_print_stmt(MirOperand::Place(MirPlace::local(MirLocalId(0))), void_ty),
                    bare_int_store_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                        unsigned,
                        unsigned,
                    ),
                    bare_int_print_stmt(MirOperand::Place(MirPlace::local(MirLocalId(1))), void_ty),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: unsigned,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::PRINT_I64.name, bare_int_print_i64 as *const u8),
        (
            crate::abi::PRINT_WIDE.name,
            bare_int_print_wide as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            trap_store_wide_value as *const u8,
        ),
    ];
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit =
        lower_program_jit_value(&input, &symbols).expect("bare unsigned store+print image lowers");
    let mut probe = BareIntProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the callbacks use the hidden arena pointer solely as this live probe.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(
        probe.printed,
        vec![
            "9223372036854775808".to_owned(),
            "18446744073709551615".to_owned(),
        ]
    );
    assert_eq!(cell, [crate::abi::TAG_U64, u64::MAX.cast_signed()]);
}

#[test]
fn bare_int_signed_store_preserves_negative_value_and_prints() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let signed = MirType::semantic(types.primitive(Primitive::Signed));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    for value in [-3_i64, i64::MIN] {
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![integer_local(0, signed)],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        bare_int_store_stmt(
                            MirPlace::local(MirLocalId(0)),
                            MirOperand::Constant(MirConstant::Int(value)),
                            int_ty,
                            signed,
                        ),
                        bare_int_print_stmt(
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            void_ty,
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(0),
                        )))),
                        span,
                    },
                    span,
                }],
                return_ty: signed,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            }],
        };
        let symbols = [
            (
                crate::abi::SET_DISPLAY_TOKENS.name,
                bare_int_set_tokens as *const u8,
            ),
            (
                crate::abi::CALL_ENTER.name,
                call_boundary_value as *const u8,
            ),
            (
                crate::abi::CALL_LEAVE.name,
                call_boundary_value as *const u8,
            ),
            (crate::abi::PRINT_I64.name, bare_int_print_i64 as *const u8),
            (
                crate::abi::PRINT_WIDE.name,
                bare_int_print_wide as *const u8,
            ),
            (crate::abi::TRAP.name, trap_value as *const u8),
            (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
        ];
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let jit = lower_program_jit_value(&input, &symbols)
            .expect("bare signed store+print image lowers");
        let mut probe = BareIntProbe::default();
        let mut cell = [0_i64; 2];
        // SAFETY: the callbacks use the hidden arena pointer solely as this live probe.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert_eq!(probe.printed, vec![value.to_string()]);
        assert_eq!(cell, [crate::abi::TAG_INT, value]);
    }
}

#[test]
fn bare_int_unsigned_max_plus_one_traps_integer_overflow() {
    const CHILD_FLAG: &str = "FABER_CLIF_BARE_INT_OVERFLOW_CHILD";
    if std::env::var_os(CHILD_FLAG).is_some() {
        let types = TypeTable::new();
        let interner = Interner::new();
        let structs = crate::StructMeta::default();
        let unsigned = MirType::semantic(types.primitive(Primitive::Unsigned));
        let span = Span::default();
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![integer_local(0, unsigned)],
                temps: vec![MirTemp {
                    id: MirTempId(0),
                    ty: unsigned,
                    span,
                }],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        bare_int_store_stmt(
                            MirPlace::local(MirLocalId(0)),
                            MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                            unsigned,
                            unsigned,
                        ),
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::temp(MirTempId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    ty: unsigned,
                                    kind: MirValueKind::Binary {
                                        op: MirBinOp::Add,
                                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                                    },
                                    span,
                                },
                            },
                            span,
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                        span,
                    },
                    span,
                }],
                return_ty: unsigned,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            }],
        };
        let symbols = [
            (
                crate::abi::SET_DISPLAY_TOKENS.name,
                bare_int_set_tokens as *const u8,
            ),
            (
                crate::abi::CALL_ENTER.name,
                call_boundary_value as *const u8,
            ),
            (
                crate::abi::CALL_LEAVE.name,
                call_boundary_value as *const u8,
            ),
            (crate::abi::TRAP.name, bare_int_trap_probe as *const u8),
            (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
            (
                crate::abi::TRAP_STORE_WIDE.name,
                trap_store_wide_value as *const u8,
            ),
        ];
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let jit =
            lower_program_jit_value(&input, &symbols).expect("bare unsigned overflow image lowers");
        let mut probe = BareIntProbe::default();
        let mut cell = [0_i64; 2];
        // SAFETY: `bare_int_trap_probe` exits the child before the backstop trap executes.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        panic!("u64::MAX + 1 must trap NUMERUS_OVERFLOW, not return {status}");
    }
    let name = format!(
        "{}::bare_int_unsigned_max_plus_one_traps_integer_overflow",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    let child = Command::new(std::env::current_exe().expect("test binary path"))
        .arg("--exact")
        .arg(&name)
        .arg("--nocapture")
        .env(CHILD_FLAG, "1")
        .output()
        .expect("spawn bare unsigned overflow child");
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert_eq!(
        child.status.code(),
        Some(BARE_INT_OVERFLOW_EXIT),
        "expected overflow trap exit, stdout={stdout:?}, stderr={:?}",
        String::from_utf8_lossy(&child.stderr),
    );
    let expected = format!("trap={}", crate::lower::trap_text::NUMERUS_OVERFLOW);
    assert!(
        stdout.lines().any(|line| line == expected),
        "expected {expected:?} in stdout, got {stdout:?}"
    );
}

#[repr(C)]
struct BareIntPresent {
    tag: i32,
    bits: i64,
}

unsafe extern "C" fn bare_int_opt_some(
    _arena: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) -> *mut BareIntPresent {
    Box::into_raw(Box::new(BareIntPresent { tag, bits }))
}

unsafe extern "C" fn bare_int_opt_bits_or(
    _arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
    fallback: i64,
) -> i64 {
    unsafe { handle.as_ref() }.map_or(fallback, |present| present.bits)
}

unsafe extern "C" fn bare_int_union_has_tag(
    _arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
    tag: i32,
) -> i8 {
    i8::from(unsafe { handle.as_ref() }.is_some_and(|present| present.tag == tag))
}

#[test]
fn bare_int_union_membership_matches_boxed_unsigned_above_i64_max() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let unsigned_id = types.primitive(Primitive::Unsigned);
    let signed_id = types.primitive(Primitive::Signed);
    let text_id = types.primitive(Primitive::String);
    let union_id = types.intern(radix_types::Type::Union(vec![unsigned_id, text_id]));
    let unsigned = MirType::semantic(unsigned_id);
    let signed = MirType::semantic(signed_id);
    let union_ty = MirType::semantic(union_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    // Box `u64::MAX` into `unsigned ∪ string`, verify `is unsigned` holds while `is signed` fails.
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                integer_local(0, unsigned),
                integer_local(1, union_ty),
                integer_local(2, bool_ty),
                integer_local(3, bool_ty),
            ],
            temps: Vec::new(),
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        bare_int_store_stmt(
                            MirPlace::local(MirLocalId(0)),
                            MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                            unsigned,
                            unsigned,
                        ),
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(1)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    ty: union_ty,
                                    kind: MirValueKind::Operand(MirOperand::Place(
                                        MirPlace::local(MirLocalId(0)),
                                    )),
                                    span,
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(2))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                        positive: true,
                                        ty: unsigned,
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                    return_ty: bool_ty,
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(3))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                        positive: true,
                                        ty: signed,
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                    return_ty: bool_ty,
                                },
                            },
                            span,
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            then_block: MirBlockId(1),
                            else_block: MirBlockId(3),
                        },
                        span,
                    },
                    span,
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            then_block: MirBlockId(3),
                            else_block: MirBlockId(2),
                        },
                        span,
                    },
                    span,
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(1),
                        ))),
                        span,
                    },
                    span,
                },
                MirBlock {
                    id: MirBlockId(3),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))),
                        span,
                    },
                    span,
                },
            ],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::OPT_SOME.name, bare_int_opt_some as *const u8),
        (
            crate::abi::UNION_HAS_TAG.name,
            bare_int_union_has_tag as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (
            crate::abi::TRAP_CONVERSION_FAULT.name,
            trap_conversion_probe as *const u8,
        ),
        (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            trap_store_wide_value as *const u8,
        ),
    ];
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols)
        .expect("bare unsigned union membership image lowers");
    let mut probe = BareIntProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: callbacks ignore the arena or treat it as no-op and allocate boxed cells on heap.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
}

#[derive(Default)]
struct BareIntJsonProbe {
    map_entries: Vec<(String, i32, i64)>,
    record_fields: Vec<(usize, i32, i64)>,
    schemas: Vec<String>,
    /// Optional forced entry returned by `MAP_GET_OPEN` instead of looking up the map.
    forced_open_entry: Option<(i32, i64)>,
}

fn bare_int_read_text(ptr: *const u8) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: `text_data` lays out an `i64` length followed by UTF-8 bytes.
    let len = usize::try_from(unsafe { *ptr.cast::<i64>() }).unwrap_or(0);
    let bytes = unsafe { std::slice::from_raw_parts(ptr.add(crate::abi::TEXT_HEADER), len) };
    String::from_utf8_lossy(bytes).into_owned()
}

unsafe extern "C" fn bare_int_map_new(
    _arena: *mut std::ffi::c_void,
    _flag: i32,
) -> *mut Vec<(String, i32, i64)> {
    Box::into_raw(Box::new(Vec::new()))
}

unsafe extern "C" fn bare_int_map_set(
    arena: *mut std::ffi::c_void,
    map: *mut Vec<(String, i32, i64)>,
    _key_tag: i32,
    key_bits: i64,
    val_tag: i32,
    val_bits: i64,
) {
    let key = bare_int_read_text(key_bits as *const u8);
    // SAFETY: `map` came from `bare_int_map_new` and `arena` is `&mut BareIntJsonProbe`.
    unsafe { (*map).push((key.clone(), val_tag, val_bits)) };
    unsafe { &mut *arena.cast::<BareIntJsonProbe>() }
        .map_entries
        .push((key, val_tag, val_bits));
}

unsafe extern "C" fn bare_int_dyn_box(
    _arena: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) -> *mut BareIntPresent {
    Box::into_raw(Box::new(BareIntPresent { tag, bits }))
}

unsafe extern "C" fn bare_int_dyn_json(
    _arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
) -> i32 {
    i32::from(
        unsafe { handle.as_ref() }
            .is_some_and(|present| present.tag == i32::try_from(crate::abi::TAG_MAP).unwrap_or(0)),
    )
}

unsafe extern "C" fn bare_int_dyn_map(
    _arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
    _flag: i32,
) -> *mut Vec<(String, i32, i64)> {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        return std::ptr::null_mut();
    };
    if present.tag != i32::try_from(crate::abi::TAG_MAP).unwrap_or(0) {
        return std::ptr::null_mut();
    }
    present.bits as *mut Vec<(String, i32, i64)>
}

unsafe extern "C" fn bare_int_map_get_open(
    arena: *mut std::ffi::c_void,
    map: *const Vec<(String, i32, i64)>,
    _key_tag: i32,
    key_bits: i64,
) -> *mut BareIntPresent {
    let probe = unsafe { &*arena.cast::<BareIntJsonProbe>() };
    if let Some((tag, bits)) = probe.forced_open_entry {
        return Box::into_raw(Box::new(BareIntPresent { tag, bits }));
    }
    let wanted = bare_int_read_text(key_bits as *const u8);
    let entries = unsafe { &*map };
    entries
        .iter()
        .rev()
        .find(|(key, _, _)| key == &wanted)
        .map_or(std::ptr::null_mut(), |&(_, tag, bits)| {
            Box::into_raw(Box::new(BareIntPresent { tag, bits }))
        })
}

unsafe extern "C" fn bare_int_record_new(
    _arena: *mut std::ffi::c_void,
    _name: *const u8,
    _variant: i32,
) -> *mut TestRecord {
    TestRecord::new_boxed()
}

unsafe extern "C" fn bare_int_record_set(
    arena: *mut std::ffi::c_void,
    record: *mut TestRecord,
    position: i64,
    name: *const u8,
    tag: i32,
    bits: i64,
) {
    let position = usize::try_from(position).expect("record field position");
    unsafe { &mut *record }.set(position, name, tag, bits);
    unsafe { &mut *arena.cast::<BareIntJsonProbe>() }
        .record_fields
        .push((position, tag, bits));
}

unsafe extern "C" fn bare_int_record_get(
    _arena: *mut std::ffi::c_void,
    record: *const TestRecord,
    position: i64,
) -> i64 {
    let position = usize::try_from(position).expect("record field position");
    unsafe { &*record }.get(position)
}

unsafe extern "C" fn bare_int_dyn_json_record_list(
    arena: *mut std::ffi::c_void,
    _entry: *const BareIntPresent,
    _name: *const u8,
    schema: *const u8,
) -> *mut Vec<i64> {
    let decoded = bare_int_read_text(schema);
    unsafe { &mut *arena.cast::<BareIntJsonProbe>() }
        .schemas
        .push(decoded);
    Box::into_raw(Box::new(Vec::new()))
}

#[test]
fn bare_int_open_data_and_json_record_fields_preserve_high_unsigned() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let unsigned_id = types.primitive(Primitive::Unsigned);
    let unsigned = MirType::semantic(unsigned_id);
    let json_ty = MirType::semantic(types.primitive(Primitive::Json));
    let span = Span::default();

    let row_def = radix_hir::DefId(10);
    let row_id = types.intern(radix_types::Type::Struct(row_def));
    let row_ty = MirType::semantic(row_id);
    let count_sym = interner.intern("count");
    let rows_sym = interner.intern("rows");
    let batch_def = radix_hir::DefId(11);
    let batch_id = types.intern(radix_types::Type::Struct(batch_def));
    let batch_ty = MirType::semantic(batch_id);
    let row_list_ty = MirType::semantic(types.intern(radix_types::Type::Array(row_id)));

    let mut structs = crate::StructMeta::default();
    structs.names.insert(row_def, "Row".to_owned());
    structs.order.insert(row_def, vec![count_sym]);
    structs
        .fields
        .insert(row_def, [(count_sym, unsigned)].into_iter().collect());
    structs.names.insert(batch_def, "Batch".to_owned());
    structs.order.insert(batch_def, vec![rows_sym]);
    structs
        .fields
        .insert(batch_def, [(rows_sym, row_list_ty)].into_iter().collect());

    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::MAP_NEW.name, bare_int_map_new as *const u8),
        (crate::abi::MAP_SET.name, bare_int_map_set as *const u8),
        (
            crate::abi::MAP_GET_OPEN.name,
            bare_int_map_get_open as *const u8,
        ),
        (crate::abi::DYN_BOX.name, bare_int_dyn_box as *const u8),
        (crate::abi::DYN_JSON.name, bare_int_dyn_json as *const u8),
        (crate::abi::DYN_MAP.name, bare_int_dyn_map as *const u8),
        (crate::abi::OPT_SOME.name, bare_int_opt_some as *const u8),
        (
            crate::abi::OPT_BITS_OR.name,
            bare_int_opt_bits_or as *const u8,
        ),
        (
            crate::abi::UNION_HAS_TAG.name,
            bare_int_union_has_tag as *const u8,
        ),
        (
            crate::abi::RECORD_NEW.name,
            bare_int_record_new as *const u8,
        ),
        (
            crate::abi::RECORD_SET.name,
            bare_int_record_set as *const u8,
        ),
        (
            crate::abi::RECORD_GET.name,
            bare_int_record_get as *const u8,
        ),
        (
            crate::abi::DYN_JSON_RECORD_LIST.name,
            bare_int_dyn_json_record_list as *const u8,
        ),
        (crate::abi::LIST_NEW.name, list_new_value as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (
            crate::abi::TRAP_CONVERSION_FAULT.name,
            trap_conversion_probe as *const u8,
        ),
        (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            trap_store_wide_value as *const u8,
        ),
    ];

    // 1. Round-trip `Row { count: u64::MAX }` -> `json` -> `Row` and read `Row.count` back.
    for value in [1_u64 << 63, u64::MAX] {
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![
                    integer_local(0, unsigned),
                    integer_local(1, row_ty),
                    integer_local(2, json_ty),
                    integer_local(3, row_ty),
                    integer_local(4, row_ty),
                ],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        bare_int_store_stmt(
                            MirPlace::local(MirLocalId(0)),
                            MirOperand::Constant(MirConstant::UInt(value)),
                            unsigned,
                            unsigned,
                        ),
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(1)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Struct(row_def),
                                    ty: row_ty,
                                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                        name: count_sym,
                                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    }]),
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(4)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Struct(row_def),
                                    ty: row_ty,
                                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                        name: count_sym,
                                        value: MirOperand::Constant(MirConstant::UInt(0)),
                                    }]),
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(2))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: row_ty,
                                        target_ty: json_ty,
                                        params: Vec::new(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                    return_ty: json_ty,
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(3))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: json_ty,
                                        target_ty: row_ty,
                                        params: Vec::new(),
                                        recovery: Some(MirOperand::Place(MirPlace::local(
                                            MirLocalId(4),
                                        ))),
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                                    return_ty: row_ty,
                                },
                            },
                            span,
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(3)),
                            projections: vec![MirProjection::Field(count_sym)],
                        }))),
                        span,
                    },
                    span,
                }],
                return_ty: unsigned,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            }],
        };
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let jit = lower_program_jit_value(&input, &symbols)
            .expect("bare unsigned struct json round-trip lowers");
        let mut probe = BareIntJsonProbe::default();
        let mut cell = [0_i64; 2];
        // SAFETY: probe lives for the entire JIT invocation.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        let u64_tag = i32::try_from(crate::abi::TAG_U64).expect("u64 tag fits i32");
        assert_eq!(
            probe.map_entries,
            vec![("count".to_owned(), u64_tag, value.cast_signed())]
        );
        assert_eq!(cell, [crate::abi::TAG_U64, value.cast_signed()]);
        assert_eq!(
            probe.record_fields.last(),
            Some(&(0, u64_tag, value.cast_signed()))
        );

        // Negative signed integer in JSON must fail decoding and select the fallback `0`.
        let mut neg_probe = BareIntJsonProbe {
            forced_open_entry: Some((i32::try_from(crate::abi::TAG_INT).expect("int tag"), -1)),
            ..BareIntJsonProbe::default()
        };
        let mut neg_cell = [0_i64; 2];
        let neg_status =
            unsafe { (jit.value_entry())((&raw mut neg_probe).cast(), neg_cell.as_mut_ptr()) };
        assert_eq!(neg_status, 0);
        assert_eq!(neg_cell, [crate::abi::TAG_U64, 0]);
    }

    // 2. Decoding `Batch { rows: list<Row> }` emits the `'u'` JSON record schema for `count`.
    let batch_program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                integer_local(0, row_ty),
                integer_local(1, json_ty),
                integer_local(2, batch_ty),
                integer_local(3, batch_ty),
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Struct(row_def),
                                ty: row_ty,
                                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                    name: count_sym,
                                    value: MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                                }]),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: row_ty,
                                    target_ty: json_ty,
                                    params: Vec::new(),
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: json_ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: json_ty,
                                    target_ty: batch_ty,
                                    params: Vec::new(),
                                    recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(
                                        3,
                                    )))),
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                return_ty: batch_ty,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        1,
                    )))),
                    span,
                },
                span,
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Int)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let batch_input = ProgramInput {
        structs: &structs,
        program: &batch_program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let batch_jit = lower_program_jit_value(&batch_input, &symbols)
        .expect("bare unsigned nested json record schema lowers");
    let mut batch_probe = BareIntJsonProbe::default();
    let mut batch_cell = [0_i64; 2];
    let status = unsafe {
        (batch_jit.value_entry())((&raw mut batch_probe).cast(), batch_cell.as_mut_ptr())
    };
    assert_eq!(status, 0);
    assert_eq!(
        batch_probe.schemas,
        vec!["u0000000500000005countcount".to_owned()]
    );
}

#[test]
fn bare_int_call_boxes_constant_unsigned_argument_with_u64_tag() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let unsigned_id = types.primitive(Primitive::Unsigned);
    let signed_id = types.primitive(Primitive::Signed);
    let text_id = types.primitive(Primitive::String);
    let union_id = types.intern(radix_types::Type::Union(vec![unsigned_id, text_id]));
    let opt_unsigned_id = types.intern(radix_types::Type::Option(unsigned_id));
    let unsigned = MirType::semantic(unsigned_id);
    let signed = MirType::semantic(signed_id);
    let union_ty = MirType::semantic(union_id);
    let opt_unsigned = MirType::semantic(opt_unsigned_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    // Helper checking that a boxed parameter matches `is unsigned` (TAG_U64) and not `is signed`.
    let make_checker = |id: u32, param_ty: MirType| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: param_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            integer_local(0, param_ty),
            integer_local(1, bool_ty),
            integer_local(2, bool_ty),
        ],
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                    positive: true,
                                    ty: unsigned,
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: bool_ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                    positive: true,
                                    ty: signed,
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: bool_ty,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(3),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        then_block: MirBlockId(3),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        1,
                    )))),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span,
                },
                span,
            },
        ],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };

    // Call union helper with constant `UInt(u64::MAX)` and option helper with constant `Int(42)`.
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![
            integer_local(0, int_ty),
            integer_local(1, int_ty),
            integer_local(2, int_ty),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Constant(MirConstant::UInt(u64::MAX))],
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        callee: MirCallee::Function(MirFunctionId(2)),
                        args: vec![MirOperand::Constant(MirConstant::Int(42))],
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            ty: int_ty,
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![
            entry,
            make_checker(1, union_ty),
            make_checker(2, opt_unsigned),
        ],
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::OPT_SOME.name, bare_int_opt_some as *const u8),
        (
            crate::abi::UNION_HAS_TAG.name,
            bare_int_union_has_tag as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols)
        .expect("constant unsigned call-argument boxing lowers");
    let mut probe = BareIntProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: callbacks allocate boxed cells on the heap and ignore the arena pointer.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 2]);
}

#[derive(Default)]
struct BareIntBoxTagProbe {
    tags: Vec<i32>,
}

unsafe extern "C" fn bare_int_recording_opt_some(
    arena: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) -> *mut BareIntPresent {
    // SAFETY: test passes `&mut BareIntBoxTagProbe` as the hidden arena pointer.
    unsafe { &mut *arena.cast::<BareIntBoxTagProbe>() }
        .tags
        .push(tag);
    Box::into_raw(Box::new(BareIntPresent { tag, bits }))
}

#[test]
fn bare_int_union_assignment_preserves_constant_f32_and_u64_tags() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let text_id = types.primitive(Primitive::String);
    let signed_id = types.primitive(Primitive::Signed);
    let unsigned_id = types.primitive(Primitive::Unsigned);
    let f32_union_id = types.intern(radix_types::Type::Union(vec![f32_id, text_id]));
    let int_union_id = types.intern(radix_types::Type::Union(vec![signed_id, unsigned_id]));
    let f32_ty = MirType::semantic(f32_id);
    let unsigned_ty = MirType::semantic(unsigned_id);
    let f32_union = MirType::semantic(f32_union_id);
    let int_union = MirType::semantic(int_union_id);
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, f32_union), integer_local(1, int_union)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                ty: f32_ty,
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Float(1.5),
                                )),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                ty: unsigned_ty,
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(42),
                                )),
                                span,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        1,
                    )))),
                    span,
                },
                span,
            }],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::OPT_SOME.name,
            bare_int_recording_opt_some as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit =
        lower_program_jit_value(&input, &symbols).expect("constant union assignment boxing lowers");
    let mut probe = BareIntBoxTagProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(
        probe.tags,
        vec![
            i32::try_from(crate::abi::TAG_FLOAT32).expect("f32 tag"),
            i32::try_from(crate::abi::TAG_U64).expect("u64 tag"),
        ]
    );
}

#[derive(Default)]
struct InlineRecordProbe {
    record_set_calls: usize,
    record_get_calls: usize,
}

unsafe extern "C" fn counting_record_set(
    arena: *mut std::ffi::c_void,
    record: *mut TestRecord,
    position: i64,
    name: *const u8,
    tag: i32,
    bits: i64,
) {
    let position = usize::try_from(position).expect("record position");
    unsafe { &mut *record }.set(position, name, tag, bits);
    unsafe { &mut *arena.cast::<InlineRecordProbe>() }.record_set_calls += 1;
}

unsafe extern "C" fn counting_record_get(
    arena: *mut std::ffi::c_void,
    record: *const TestRecord,
    position: i64,
) -> i64 {
    let position = usize::try_from(position).expect("record position");
    unsafe { &mut *arena.cast::<InlineRecordProbe>() }.record_get_calls += 1;
    unsafe { &*record }.get(position)
}

#[test]
fn inline_record_field_read_and_write_bypass_runtime_calls() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let span = Span::default();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let def = radix_hir::DefId(4200);
    let x_sym = interner.intern("x");
    let y_sym = interner.intern("y");
    let struct_ty = MirType::semantic(types.intern(radix_types::Type::Struct(def)));

    let mut structs = crate::StructMeta::default();
    structs.names.insert(def, "Point".to_owned());
    structs.order.insert(def, vec![x_sym, y_sym]);
    structs.fields.insert(
        def,
        [(x_sym, int_ty), (y_sym, int_ty)].into_iter().collect(),
    );

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: struct_ty,
                    mutable: true,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: int_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: int_ty,
                    mutable: false,
                    span,
                },
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: int_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Struct(def),
                                ty: struct_ty,
                                fields: MirAggregateFields::Named(vec![
                                    MirNamedOperand {
                                        name: x_sym,
                                        value: MirOperand::Constant(MirConstant::Int(10)),
                                    },
                                    MirNamedOperand {
                                        name: y_sym,
                                        value: MirOperand::Constant(MirConstant::Int(20)),
                                    },
                                ]),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::Field(x_sym)],
                            },
                            value: MirValue {
                                id: MirValueId(0),
                                ty: int_ty,
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(35),
                                )),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                ty: int_ty,
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![MirProjection::Field(x_sym)],
                                })),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(2)),
                            value: MirValue {
                                id: MirValueId(2),
                                ty: int_ty,
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![MirProjection::Field(y_sym)],
                                })),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: MirValue {
                                id: MirValueId(3),
                                ty: int_ty,
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                },
                                span,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                    span,
                },
                span,
            }],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::RECORD_NEW.name,
            bare_int_record_new as *const u8,
        ),
        (
            crate::abi::RECORD_SET.name,
            counting_record_set as *const u8,
        ),
        (
            crate::abi::RECORD_GET.name,
            counting_record_get as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit =
        lower_program_jit_value(&input, &symbols).expect("inline record field program lowers");
    let mut probe = InlineRecordProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[1], 55);
    assert_eq!(
        probe.record_set_calls, 2,
        "only initial struct construction calls RECORD_SET; field mutation runs inline"
    );
    assert_eq!(
        probe.record_get_calls, 0,
        "field reads run inline without calling RECORD_GET"
    );
}

#[derive(Default)]
struct InlineListProbe {
    list_get_calls: usize,
    list_set_calls: usize,
}

unsafe extern "C" fn counting_list_get(
    arena: *mut std::ffi::c_void,
    list: *const std::ffi::c_void,
    index: i64,
) -> i64 {
    unsafe { &mut *arena.cast::<InlineListProbe>() }.list_get_calls += 1;
    // SAFETY: the handle came from `list_new_value` in this same call.
    unsafe { &*list.cast::<TestList>() }
        .backing
        .get(index as usize)
        .map_or(0, |cell| cell.bits)
}

unsafe extern "C" fn counting_list_set(
    arena: *mut std::ffi::c_void,
    list: *mut std::ffi::c_void,
    index: i64,
    tag: i32,
    bits: i64,
) {
    unsafe { &mut *arena.cast::<InlineListProbe>() }.list_set_calls += 1;
    // SAFETY: the handle came from `list_new_value` in this same call.
    let list = unsafe { &mut *list.cast::<TestList>() };
    if let Some(cell) = list.backing.get_mut(index as usize) {
        *cell = radix_runtime_contract::clif_shapes::FaberClifListCell { tag, _pad: 0, bits };
    }
}

#[test]
fn test_list_rejects_invalid_get_and_set_indexes() {
    let mut list = unsafe { Box::from_raw(TestList::new_boxed()) };
    list.push(0, 42);
    assert_eq!(list.get(0), 42);
    for index in [-1, 1] {
        assert!(std::panic::catch_unwind(|| list.get(index)).is_err());
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| list.set(index, 0, 7)))
                .is_err()
        );
    }
    assert_eq!(list.get(0), 42);
}

/// Build a two-element list local, read/write it through index projections, and
/// return `first + second`.
fn lower_index_program(
    int_ty: MirType,
    list_ty: MirType,
    reads: [(u32, MirOperand); 2],
    write: Option<(MirOperand, i64)>,
) -> MirProgram {
    let span = Span::default();
    let mut statements = vec![MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list_ty,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(10))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(20))),
                ]),
            },
        },
        span,
    }];
    let mut value_id = 0_u32;
    let mut assign = |statements: &mut Vec<MirStatement>, place, operand: MirOperand| {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(value_id),
                    ty: int_ty,
                    kind: MirValueKind::Operand(operand),
                    span,
                },
            },
            span,
        });
        value_id += 1;
    };
    if let Some((index, value)) = write {
        assign(
            &mut statements,
            MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: vec![MirProjection::Index(index)],
            },
            MirOperand::Constant(MirConstant::Int(value)),
        );
    }
    for (local, index) in reads {
        assign(
            &mut statements,
            MirPlace::local(MirLocalId(local)),
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: vec![MirProjection::Index(index)],
            }),
        );
    }
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(0)),
            value: MirValue {
                id: MirValueId(value_id),
                ty: int_ty,
                kind: MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                },
                span,
            },
        },
        span,
    });
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: list_ty,
                    mutable: true,
                    span,
                },
                integer_local(1, int_ty),
                integer_local(2, int_ty),
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: int_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                    span,
                },
                span,
            }],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    }
}

fn run_index_program(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
) -> (i64, usize, usize) {
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::LIST_NEW.name, list_new_value as *const u8),
        (crate::abi::LIST_PUSH.name, list_push_value as *const u8),
        (crate::abi::LIST_GET.name, counting_list_get as *const u8),
        (crate::abi::LIST_SET.name, counting_list_set as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols).expect("index projection program lowers");
    let mut probe = InlineListProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    (cell[1], probe.list_get_calls, probe.list_set_calls)
}

#[test]
fn inline_list_element_read_and_write_bypass_runtime_calls() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_id = types.primitive(Primitive::Int);
    let int_ty = MirType::semantic(int_id);
    let list_ty = MirType::semantic(types.array(int_id));
    let program = lower_index_program(
        int_ty,
        list_ty,
        [
            (1, MirOperand::Constant(MirConstant::Int(1))),
            (2, MirOperand::Constant(MirConstant::Int(0))),
        ],
        Some((MirOperand::Constant(MirConstant::Int(0)), 35)),
    );
    let (result, get_calls, set_calls) = run_index_program(&program, &types, &interner);
    assert_eq!(result, 55, "20 is read before the slot is rewritten to 35");
    assert_eq!(
        (get_calls, set_calls),
        (0, 0),
        "in-range element reads and writes run inline without runtime calls"
    );
}

#[test]
fn out_of_range_list_indexes_take_the_runtime_fallback() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_id = types.primitive(Primitive::Int);
    let int_ty = MirType::semantic(int_id);
    let list_ty = MirType::semantic(types.array(int_id));
    let program = lower_index_program(
        int_ty,
        list_ty,
        [
            (1, MirOperand::Constant(MirConstant::Int(5))),
            (2, MirOperand::Constant(MirConstant::Int(-1))),
        ],
        None,
    );
    let (result, get_calls, set_calls) = run_index_program(&program, &types, &interner);
    assert_eq!(result, 0);
    assert_eq!(
        (get_calls, set_calls),
        (2, 0),
        "past-the-end and negative indexes branch to the trapping runtime read"
    );
}

#[test]
fn decimal_sqrt_jit_value_calls_runtime_and_computes_d64_carrier() {
    extern "C" fn stub_dec_stored(_arena: *const u8, carrier: i64) -> *const u8 {
        carrier as usize as *const u8
    }
    extern "C" fn stub_dec_sqrt(_arena: *const u8, handle: *const u8) -> *const u8 {
        let carrier = handle as usize as i64;
        let root = radix_runtime_contract::decimal::sqrt_d64_carrier(carrier).unwrap_or(0);
        root as usize as *const u8
    }

    let mut types = TypeTable::new();
    let d64 = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::D64));
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, d64), integer_local(1, d64)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(200_000_000),
                                )),
                                ty: d64,
                                span: Span::default(),
                            },
                        },
                        span: Span::default(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::ScalarMath(
                                    radix_types::MirMathFunction::Sqrt,
                                )),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: d64,
                            },
                        },
                        span: Span::default(),
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: d64,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::DEC_STORED.name, stub_dec_stored as *const u8),
        (crate::abi::DEC_SQRT.name, stub_dec_sqrt as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols).expect("d64 sqrt JIT lowers");
    let mut cell = [0_i64; 2];
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[1], 141_421_356);
}

#[path = "host_lane_test.rs"]
mod host_lane_test;
