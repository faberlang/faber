#![cfg(feature = "private-tests")]
//! Source-to-MIR shape of the scalar `x.sincos()` pair.
//!
//! The method remains one paired operation with a tuple result.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::clif_shapes::{FaberClifListCell, FaberClifListHeader};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalysisStamp;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

#[derive(Debug, PartialEq)]
enum Shape {
    Call(MirIntrinsic, Option<MirPlace>, Vec<MirOperand>),
    Construct,
}

fn with_lowered<T>(source: &str, locale: &str, test: impl FnOnce(LoweredMirUnit<'_>) -> T) -> T {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("lowered MIR");
    test(lowered)
}

/// Read the calls and tuple constructions in statement order.
fn shapes(source: &str) -> Vec<Shape> {
    with_lowered(source, "la", |lowered| {
        let program = lowered.validated.program();
        program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { destination, call, .. } => {
                    Some(Shape::Call(call.intrinsic.clone(), destination.clone(), call.args.clone()))
                }
                MirStatementKind::Construct { .. } => Some(Shape::Construct),
                _ => None,
            })
            .collect()
    })
}

fn sincos_function(prefix: &str, ty: &str) -> String {
    format!("{prefix}functio sc({ty} x) → vacuum {{\n    sit [s, c] ← x.sincos()\n}}\nincipit {{}}")
}

fn assert_sine_first_pair(shapes: &[Shape]) {
    let [Shape::Call(MirIntrinsic::Collection(MirCollectionOp::SinCos), Some(_), args)] = shapes else {
        panic!("expected one paired operation: {shapes:?}");
    };
    assert_eq!(args.len(), 1);
}

#[test]
fn sincos_is_one_sine_first_tuple_over_a_shared_receiver() {
    for ty in ["f16", "bf16", "f32", "f64", "fractus"] {
        let source = sincos_function("", ty);
        let shapes = shapes(&source);

        assert_sine_first_pair(&shapes);
    }
}

#[test]
fn kernel_sincos_is_one_sine_first_tuple_over_a_shared_receiver() {
    for ty in ["f16", "bf16", "f32", "f64", "fractus"] {
        let source = sincos_function("@ nucleum\n", ty);
        let shapes = shapes(&source);

        assert_sine_first_pair(&shapes);
    }
}

#[test]
fn separate_sine_and_cosine_do_not_form_a_tuple() {
    let source = "functio duae(f32 x) → vacuum {\n    sit f32 s ← x.sin()\n    sit f32 c ← x.cos()\n}\nincipit {}";
    let shapes = shapes(source);
    assert_eq!(shapes.len(), 2, "{shapes:?}");
}

#[test]
fn host_sincos_does_not_import_standalone_sin_or_cos() {
    let source = |paired| {
        let compute = if paired {
            "let [s, c] ← x.sincos()"
        } else {
            "let f64 s ← x.sin()\n    let f64 c ← x.cos()"
        };
        format!("fn sc(f64 x) → f64 {{\n    {compute}\n    return s + c\n}}\nmain {{\n    print sc(1.25)\n}}")
    };
    for paired in [true, false] {
        with_lowered(&source(paired), "en", |lowered| {
            let object = radix_mir_clif::emit_object(&lowered.validated, &lowered.interner).expect("host object");
            for symbol in [b"sin\0", b"cos\0"] {
                assert_eq!(object.bytes.windows(symbol.len()).any(|w| w == symbol), !paired);
            }
        });
    }
}

struct HostProbe {
    tuple: std::mem::MaybeUninit<FaberClifListHeader>,
    cells: [FaberClifListCell; 2],
    printed: Vec<f64>,
}

// Minimal host ABI for this program. Use the shared layout because CLIF can
// read tuple cells inline rather than calling list_get.
unsafe extern "C" fn list_new(probe: *mut HostProbe) -> *mut FaberClifListHeader {
    // SAFETY: the entry receives a live HostProbe and uses one tuple at a time.
    unsafe {
        (*probe).tuple.write(FaberClifListHeader {
            items: (*probe).cells.as_mut_ptr(),
            len: 0,
            capacity: (*probe).cells.len(),
            wide_storage: std::ptr::null_mut(),
            wide_len: 0,
            wide_capacity: 0,
        })
    }
}

unsafe extern "C" fn list_push(_: *mut HostProbe, tuple: *mut FaberClifListHeader, tag: i32, bits: i64) {
    use radix_mir_clif::abi;
    assert!(i64::from(tag) == abi::TAG_FLOAT || i64::from(tag) == abi::TAG_FLOAT32);
    // SAFETY: the header and cells come from list_new and live through the entry call.
    unsafe {
        let header = &mut *tuple;
        assert!(header.len < header.capacity);
        header
            .items
            .add(header.len)
            .write(FaberClifListCell { tag, _pad: 0, bits });
        header.len += 1;
    }
}

unsafe extern "C" fn list_get(_: *mut HostProbe, tuple: *const FaberClifListHeader, index: i64) -> i64 {
    // SAFETY: the header and cells come from list_new; bounds are checked before access.
    unsafe {
        let index = usize::try_from(index).unwrap();
        assert!(index < (*tuple).len);
        (*(*tuple).items.add(index)).bits
    }
}

unsafe extern "C" fn capture_float(probe: *mut HostProbe, _: i32, value: f64, _: i32) {
    // SAFETY: the entry receives a live HostProbe.
    unsafe { (*probe).printed.push(value) };
}

extern "C" fn call_frame(_: *mut HostProbe) {}

extern "C" fn set_tokens(
    _: *mut HostProbe,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}

extern "C" fn f16_to_bits(_: *mut HostProbe, value: f64) -> i64 {
    // Match the host ABI's f32 intermediate for the legacy f16 conversion.
    radix_types::FloatFormat::F16
        .encode_f64(radix_types::FloatFormat::F32.round_f64(value))
        .cast_signed()
}

extern "C" fn f16_from_bits(_: *mut HostProbe, bits: i64) -> f64 {
    radix_types::FloatFormat::F16.decode_to_f64(bits.cast_unsigned())
}

extern "C" fn round_float(_: *mut HostProbe, value: f64, packed: i32) -> f64 {
    assert_eq!(packed, 0x1_08_07, "packed bfloat16 format");
    radix_types::FloatFormat::BF16.round_f64(value)
}

fn host_symbols() -> [(&'static str, *const u8); 10] {
    use radix_mir_clif::abi;
    [
        (abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (abi::CALL_ENTER.name, call_frame as *const u8),
        (abi::CALL_LEAVE.name, call_frame as *const u8),
        (abi::LIST_NEW.name, list_new as *const u8),
        (abi::LIST_PUSH.name, list_push as *const u8),
        (abi::LIST_GET.name, list_get as *const u8),
        (abi::PRINT_F64.name, capture_float as *const u8),
        (abi::F16_TO_BITS.name, f16_to_bits as *const u8),
        (abi::F16_FROM_BITS.name, f16_from_bits as *const u8),
        (abi::PARAM_FLOAT_ROUND.name, round_float as *const u8),
    ]
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "expected NaN, got {actual}");
    } else if expected == 0.0 || expected.is_infinite() {
        assert_eq!(actual.to_bits(), expected.to_bits());
    } else {
        assert!(
            (actual - expected).abs() <= tolerance,
            "got {actual}, expected {expected} (tolerance {tolerance})"
        );
    }
}

fn precision(ty: &str) -> (radix_types::FloatFormat, f64) {
    use radix_types::FloatFormat as F;
    match ty {
        "f16" => (F::F16, 0.0005),
        "bf16" => (F::BF16, 0.004),
        "f32" => (F::F32, 0.000_000_3),
        "f64" | "float" => (F::F64, 0.000_000_000_000_003),
        _ => panic!("unknown type {ty}"),
    }
}

#[test]
fn host_sincos_jit_matches_standalone_for_five_float_types() {
    for ty in ["f16", "bf16", "f32", "f64", "float"] {
        let [lower, upper] = quadrant_neighbors(ty);
        let large = angles(ty)[7];
        let source = format!(
            r#"
fn check(f64 v) → void {{
    let {ty} x ← v ↦ {ty}
    let [s, c] ← x.sincos()
    print s ↦ f64
    print c ↦ f64
    print x.sin() ↦ f64
    print x.cos() ↦ f64
}}
main {{
    check(1.25)
    check(-2.5)
    check({lower:e})
    check({upper:e})
    check({large:e})
    check(-0.0)
    check(0.0)
    check((1000.0).exp())
    check(-(1000.0).exp())
    check((-1.0).sqrt())
}}
"#
        );
        with_lowered(&source, "en", |lowered| {
            let image =
                radix_mir_clif::emit_jit(&lowered.validated, &lowered.interner, &host_symbols()).expect("host JIT");
            let mut probe = HostProbe {
                tuple: std::mem::MaybeUninit::uninit(),
                cells: [FaberClifListCell { tag: 0, _pad: 0, bits: 0 }; 2],
                printed: Vec::new(),
            };
            // SAFETY: the entry is live and its installed ABI callbacks accept this probe.
            assert_eq!(unsafe { (image.incipit())((&raw mut probe).cast()) }, 0);
            let values = probe.printed;
            assert_eq!(values.len(), 40, "{ty}");
            let (_, tolerance) = precision(ty);
            for pair in values.chunks_exact(4) {
                assert_close(pair[0], pair[2], tolerance);
                assert_close(pair[1], pair[3], tolerance);
            }
            assert_eq!(values[20].to_bits(), (-0.0f64).to_bits());
            assert_eq!(values[21], 1.0);
            assert!(values[28..].iter().all(|v| v.is_nan()));
        });
    }
}

fn quadrant_neighbors(ty: &str) -> [f64; 2] {
    let (format, _) = precision(ty);
    let midpoint = format.encode_f64(std::f64::consts::FRAC_PI_2);
    [format.decode_to_f64(midpoint - 1), format.decode_to_f64(midpoint + 1)]
}

fn angles(ty: &str) -> [f64; 12] {
    let large = match ty {
        "f16" => 65_504.0,
        "bf16" | "f32" => 1e30,
        _ => 1e300,
    };
    let [lower, upper] = quadrant_neighbors(ty);
    [
        0.0,
        -0.0,
        0.25,
        -2.5,
        lower,
        upper,
        std::f64::consts::PI,
        large,
        -large,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]
}
