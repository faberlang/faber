//! The implicit return area of the `enable_multi_ret_implicit_sret` flag: a
//! signature with more return values than the host has return registers
//! compiles and round-trips its values.

#[path = "jit_optional_json_test.rs"]
mod jit_optional_json_test;

#[path = "jit_bundle_test.rs"]
mod jit_bundle_test;

#[path = "jit_bare_console_test.rs"]
mod jit_bare_console_test;

#[path = "jit_scalar_f32_math_test.rs"]
mod jit_scalar_f32_math_test;

#[path = "jit_call_depth_test.rs"]
mod jit_call_depth_test;
#[path = "jit_mixed_family_test.rs"]
mod jit_mixed_family_test;
#[path = "jit_unsigned_return_test.rs"]
mod jit_unsigned_return_test;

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
            is_arena: false,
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
fn library_objects_use_the_requested_target_format() {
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
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let mut structs = crate::StructMeta::default();
    structs.clif_bindings.insert(
        MirFunctionId(0),
        crate::ClifBinding::Export("test_norma".into()),
    );
    let interner = Interner::new();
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
    for (target, magic) in [
        ("aarch64-apple-darwin", &[0xcf, 0xfa, 0xed, 0xfe][..]),
        ("x86_64-unknown-linux-gnu", &[0x7f, b'E', b'L', b'F'][..]),
        ("x86_64-pc-windows-msvc", &[0x64, 0x86][..]),
    ] {
        let (bytes, signatures) =
            super::lower_library_for_target(&input, Some(target)).expect("target object");
        assert!(bytes.starts_with(magic), "{target}");
        assert!(
            bytes
                .windows(b"test_norma".len())
                .any(|bytes| bytes == b"test_norma")
        );
        assert_eq!(signatures.len(), 1);
        assert_eq!(signatures[0].0, "test_norma");
    }

    // The same source symbol is only imported when the independently computed
    // native signature agrees. A stale archive must leave the body local.
    let builder = ObjectBuilder::new(
        host_isa(true).unwrap(),
        "signature",
        default_libcall_names(),
    )
    .unwrap();
    let mut module = ObjectModule::new(builder);
    let state = super::super::build_module_state(&mut module, &input, EntryMode::Process);
    let signature = state.binding_signature(&program.functions[0]).unwrap();
    drop(state);
    for (expected, linkage) in [
        (signature, Linkage::Import),
        ("stale".into(), Linkage::Local),
    ] {
        let mut bindings = structs.clone();
        bindings.clif_bindings.insert(
            MirFunctionId(0),
            crate::ClifBinding::Archive {
                symbol: "test_norma".into(),
                signature: expected,
            },
        );
        let input = ProgramInput {
            structs: &bindings,
            program: &program,
            types: &types,
            interner: &interner,
            entry: None,
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let builder =
            ObjectBuilder::new(host_isa(true).unwrap(), "binding", default_libcall_names())
                .unwrap();
        let mut module = ObjectModule::new(builder);
        let mut state = super::super::build_module_state(&mut module, &input, EntryMode::Process);
        let id = state.function_id(MirFunctionId(0)).unwrap();
        let declaration = state
            .module
            .declarations()
            .get_functions()
            .find(|(found, _)| *found == id)
            .unwrap()
            .1;
        assert_eq!(declaration.linkage, linkage);
    }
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
        is_arena: false,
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

/// The registered-fault trap entry (`error[ERRnnn]: <text>`); a cold edge, never taken by
/// the in-range images, present so a wide shift's shift-count guard resolves.
unsafe extern "C" fn trap_fault_value(
    _arena: *mut std::ffi::c_void,
    _code: *const u8,
    _code_len: i64,
    _text: *const u8,
    _len: i64,
) {
}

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
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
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
/// backward-companion-shaped call `(x, dy)` hands only `x` and `dy`, the callee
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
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
        is_arena: false,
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
        is_arena: false,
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
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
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
        is_arena: false,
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
        is_arena: false,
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
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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
        is_arena: false,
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

#[path = "jit_math_test.rs"]
mod jit_math_test;

#[path = "jit_nonnative_test.rs"]
mod jit_nonnative_test;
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
        is_arena: false,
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

#[path = "jit_bare_test.rs"]
mod jit_bare_test;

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
            is_arena: false,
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
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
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

#[path = "wide_index_test.rs"]
mod wide_index_test;

/// The call-boundary pair the entry frame declares; neither side runs here.
unsafe extern "C" fn call_boundary_value(_arena: *const std::ffi::c_void) {}

use jit_bare_test::{
    BareIntPresent, bare_int_dyn_box, bare_int_opt_bits_or, bare_int_opt_some, bare_int_read_text,
    bare_int_store_stmt, bare_int_union_has_tag,
};
use jit_math_test::{MathCompute, math_value_program, run_math_image};
use jit_nonnative_test::trap_conversion_probe;
