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
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirOperand, MirProgram,
    MirTerminator, MirTerminatorKind, MirType,
};
use radix_types::{Primitive, TypeTable};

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
    let integer = MirType::semantic(types.primitive(Primitive::Numerus));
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
    let integer = MirType::semantic(types.primitive(Primitive::Numerus));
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

    let unit = MirType::semantic(types.primitive(Primitive::Vacuum));
    let program = MirProgram {
        functions: vec![function(None, unit)],
    };
    let Err(decline) = image(&program) else {
        panic!("a unit entry has no value to hand back");
    };
    assert_eq!(decline.shape, crate::NO_VALUE_SHAPE);
}
