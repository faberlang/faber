//! CLIF capability and lowering tests for fused block-scaled contractions.

use super::*;
use crate::abi::{self, AbiTy, RUNTIME_SYMBOLS};
use crate::capability::{DeviceRoute, classify_with_types_and_device};
use crate::lower::lower_program_jit;
use radix_runtime_contract::scaled_contraction::{QUOTIENT_GROUP_WIDTH, ScaledOrientationCode};
use radix_types::TypeId;
use radix_types::scaled_contraction::{
    AxisSize, CountTerm, GroupWidth, ScaledContraction, ScaledEvidence, ScaledOperand,
    ScaledOrientation,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, Ordering};

#[allow(clippy::too_many_arguments)]
fn build_scaled_program(
    types: &mut TypeTable,
    interner: &mut Interner,
    weight_elem: TypeId,
    scale_elem: TypeId,
    peer_elem: TypeId,
    result_elem: TypeId,
    orientation: ScaledOrientation,
    with_bias: bool,
    vector_peer: bool,
    quotient_width: bool,
    seed_handles: bool,
) -> MirProgram {
    let n_idx = types.intern_index(IndexExpr::Literal(2));
    let k_sym = interner.intern("K");
    let k_idx = types.intern_index(if quotient_width {
        IndexExpr::Param(k_sym)
    } else {
        IndexExpr::Literal(6)
    });
    let g_idx = types.intern_index(IndexExpr::Literal(3));
    let p_idx = types.intern_index(IndexExpr::Literal(4));
    let m_idx = types.intern_index(IndexExpr::Literal(5));

    let w_shape = types.intern_index(IndexExpr::Tuple(vec![n_idx, k_idx]));
    let s_shape = types.intern_index(IndexExpr::Tuple(vec![n_idx, g_idx]));
    let (peer_shape, out_shape) = if vector_peer {
        match orientation {
            ScaledOrientation::Left | ScaledOrientation::TransposedRight => (k_idx, n_idx),
            ScaledOrientation::TransposedLeft | ScaledOrientation::UntransposedRight => {
                (n_idx, k_idx)
            }
        }
    } else {
        match orientation {
            ScaledOrientation::Left => (
                types.intern_index(IndexExpr::Tuple(vec![k_idx, p_idx])),
                types.intern_index(IndexExpr::Tuple(vec![n_idx, p_idx])),
            ),
            ScaledOrientation::TransposedLeft => (
                types.intern_index(IndexExpr::Tuple(vec![n_idx, p_idx])),
                types.intern_index(IndexExpr::Tuple(vec![k_idx, p_idx])),
            ),
            ScaledOrientation::TransposedRight => (
                types.intern_index(IndexExpr::Tuple(vec![m_idx, k_idx])),
                types.intern_index(IndexExpr::Tuple(vec![m_idx, n_idx])),
            ),
            ScaledOrientation::UntransposedRight => (
                types.intern_index(IndexExpr::Tuple(vec![m_idx, n_idx])),
                types.intern_index(IndexExpr::Tuple(vec![m_idx, k_idx])),
            ),
        }
    };

    let weights_ty = types.tensor_with_shape(weight_elem, w_shape);
    let scales_ty = types.tensor_with_shape(scale_elem, s_shape);
    let biases_ty = with_bias.then(|| types.tensor_with_shape(scale_elem, s_shape));
    let peer_ty = types.tensor_with_shape(peer_elem, peer_shape);
    let out_ty = types.tensor_with_shape(result_elem, out_shape);

    let gw_sym = interner.intern("GW");
    let contract = ScaledContraction {
        operand: ScaledOperand {
            weights: weights_ty,
            scales: scales_ty,
            biases: biases_ty,
        },
        peer: peer_ty,
        element: scale_elem,
        orientation,
        evidence: ScaledEvidence {
            rows: AxisSize::Literal(2),
            contracted: if quotient_width {
                AxisSize::Parameter(k_sym)
            } else {
                AxisSize::Literal(6)
            },
            groups: 3,
            group_width: if quotient_width {
                GroupWidth::Quotient(CountTerm {
                    coefficient: 1,
                    factors: vec![gw_sym],
                })
            } else {
                GroupWidth::Literal(2)
            },
        },
    };

    let mir_peer = MirType::semantic(peer_ty);
    let mir_weights = MirType::semantic(weights_ty);
    let mir_scales = MirType::semantic(scales_ty);
    let mir_out = MirType::semantic(out_ty);

    let mut locals = vec![
        local(0, mir_peer),
        local(1, mir_weights),
        local(2, mir_scales),
    ];
    let mut statements = Vec::new();
    let mut args = vec![
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
        MirOperand::Place(MirPlace::local(MirLocalId(2))),
    ];
    if seed_handles {
        for (id, slot_ty) in [(0, mir_peer), (1, mir_weights), (2, mir_scales)] {
            statements.push(MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(id)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: slot_ty,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            });
        }
    }
    let out_local = if let Some(b_ty) = biases_ty {
        let mir_biases = MirType::semantic(b_ty);
        locals.push(local(3, mir_biases));
        if seed_handles {
            statements.push(MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(3)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: mir_biases,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            });
        }
        args.push(MirOperand::Place(MirPlace::local(MirLocalId(3))));
        MirLocalId(4)
    } else {
        MirLocalId(3)
    };
    locals.push(local(out_local.0, mir_out));
    statements.push(runtime_call(
        MirIntrinsic::ScaledContraction(Box::new(contract)),
        args,
        Some(MirPlace::local(out_local)),
        mir_out,
    ));

    single_function(FunctionShape {
        params: Vec::new(),
        locals,
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    })
}

#[test]
fn scaled_contraction_abi_symbol_is_registered_and_collects_tensors() {
    let symbol = &abi::device::TENSOR_SCALED_CONTRACTION;
    assert_eq!(symbol.name, "__faber_clif_v1_tensor_scaled_contraction");
    assert_eq!(
        symbol.params,
        &[
            AbiTy::I64,
            AbiTy::I64,
            AbiTy::I64,
            AbiTy::I64,
            AbiTy::I64,
            AbiTy::I64,
            AbiTy::I64,
            AbiTy::I64
        ]
    );
    assert_eq!(symbol.ret, Some(AbiTy::I64));
    assert!(abi::device::collects_tensors(symbol));
    assert!(
        RUNTIME_SYMBOLS
            .iter()
            .any(|entry| entry.name == symbol.name)
    );
}

#[test]
fn scaled_contraction_lowers_to_dedicated_fused_symbol_without_dequant_or_matmul() {
    let route = DeviceRoute::default();
    let orientations = [
        ScaledOrientation::Left,
        ScaledOrientation::TransposedLeft,
        ScaledOrientation::TransposedRight,
        ScaledOrientation::UntransposedRight,
    ];
    for orientation in orientations {
        for with_bias in [false, true] {
            for vector_peer in [true, false] {
                for quotient_width in [false, true] {
                    let mut types = TypeTable::new();
                    let mut interner = Interner::new();
                    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
                    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
                    let program = build_scaled_program(
                        &mut types,
                        &mut interner,
                        i8_ty,
                        f32_ty,
                        f32_ty,
                        f32_ty,
                        orientation,
                        with_bias,
                        vector_peer,
                        quotient_width,
                        false,
                    );
                    let verdict = classify_with_types_and_device(&program, &types, &route);
                    assert!(
                        verdict.is_capable(),
                        "expected Capable for {orientation:?} bias={with_bias} vec={vector_peer} quotient={quotient_width}: {verdict:?}"
                    );
                    let input = ProgramInput {
                        structs: &StructMeta::default(),
                        program: &program,
                        types: &types,
                        interner: &interner,
                        entry: Some(MirFunctionId(0)),
                        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
                        cli_help: None,
                        device: Some(&route),
                    };
                    let object = lower_program(&input).expect("scaled contraction lowers");
                    assert!(
                        names(&object, abi::device::TENSOR_SCALED_CONTRACTION.name),
                        "must emit dedicated fused symbol"
                    );
                    assert!(
                        !names(&object, abi::device::TENSOR_MATMUL.name),
                        "must not decompose into separate matmul"
                    );
                    assert!(
                        !names(&object, abi::device::TENSOR_MAP.name),
                        "must not emit separate dequantization map"
                    );
                    assert!(
                        !names(&object, abi::device::TENSOR_LIFT.name),
                        "must not emit separate scale/bias lift"
                    );
                    assert!(
                        !names(&object, abi::device::TENSOR_ARITHMETIC.name),
                        "must not emit separate arithmetic op"
                    );
                }
            }
        }
    }
}

#[test]
fn scaled_contraction_jit_passes_canonical_handles_optional_bias_and_metadata() {
    static NEXT_HANDLE: AtomicI64 = AtomicI64::new(101);
    static RECORDED: Mutex<Vec<[i64; 8]>> = Mutex::new(Vec::new());

    extern "C" fn stub_tensor_empty(_arena: *const std::ffi::c_void) -> i64 {
        NEXT_HANDLE.fetch_add(1, Ordering::SeqCst)
    }

    #[allow(clippy::too_many_arguments)]
    extern "C" fn capture_scaled(
        _arena: *const std::ffi::c_void,
        peer: i64,
        weights: i64,
        scales: i64,
        biases: i64,
        orientation: i64,
        groups: i64,
        expected_group_width: i64,
        result_kind: i64,
    ) -> i64 {
        RECORDED.lock().expect("lock").push([
            peer,
            weights,
            scales,
            biases,
            orientation,
            groups,
            expected_group_width,
            result_kind,
        ]);
        9001
    }

    extern "C" fn stub_frame_enter(_arena: *const std::ffi::c_void, _words: i64) -> *mut i64 {
        static mut FRAME: [i64; 16] = [0; 16];
        std::ptr::addr_of_mut!(FRAME).cast::<i64>()
    }

    extern "C" fn stub_frame_leave(_arena: *const std::ffi::c_void, _base: *mut i64) {}

    extern "C" fn stub_device_finish(_arena: *const std::ffi::c_void) {}

    extern "C" fn stub_call_enter(_arena: *const std::ffi::c_void) {}

    extern "C" fn stub_call_leave(_arena: *const std::ffi::c_void) {}

    extern "C" fn stub_set_display_tokens(
        _arena: *const std::ffi::c_void,
        _a: *const u8,
        _al: i64,
        _b: *const u8,
        _bl: i64,
        _c: *const u8,
        _cl: i64,
        _d: *const u8,
        _dl: i64,
    ) {
    }

    let route = DeviceRoute::default();
    let symbols: Vec<(&'static str, *const u8)> = vec![
        (abi::CALL_ENTER.name, stub_call_enter as *const u8),
        (abi::CALL_LEAVE.name, stub_call_leave as *const u8),
        (
            abi::SET_DISPLAY_TOKENS.name,
            stub_set_display_tokens as *const u8,
        ),
        (
            abi::device::TENSOR_EMPTY.name,
            stub_tensor_empty as *const u8,
        ),
        (
            abi::device::TENSOR_SCALED_CONTRACTION.name,
            capture_scaled as *const u8,
        ),
        (abi::device::FRAME_ENTER.name, stub_frame_enter as *const u8),
        (abi::device::FRAME_LEAVE.name, stub_frame_leave as *const u8),
        (
            abi::device::DEVICE_FINISH.name,
            stub_device_finish as *const u8,
        ),
    ];

    for (orientation, expected_code, with_bias, quotient, use_f64) in [
        (
            ScaledOrientation::Left,
            ScaledOrientationCode::Left.as_i64(),
            false,
            false,
            false,
        ),
        (
            ScaledOrientation::TransposedLeft,
            ScaledOrientationCode::TransposedLeft.as_i64(),
            true,
            false,
            false,
        ),
        (
            ScaledOrientation::TransposedRight,
            ScaledOrientationCode::TransposedRight.as_i64(),
            false,
            true,
            true,
        ),
        (
            ScaledOrientation::UntransposedRight,
            ScaledOrientationCode::UntransposedRight.as_i64(),
            true,
            true,
            true,
        ),
    ] {
        NEXT_HANDLE.store(101, Ordering::SeqCst);
        RECORDED.lock().expect("lock").clear();
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let w_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
        let s_ty = types.sized_numeric(
            Primitive::Float,
            if use_f64 {
                NumericWidth::F64
            } else {
                NumericWidth::F32
            },
        );
        let program = build_scaled_program(
            &mut types,
            &mut interner,
            w_ty,
            s_ty,
            s_ty,
            s_ty,
            orientation,
            with_bias,
            true,
            quotient,
            true,
        );
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: Some(&route),
        };
        let jit = lower_program_jit(&input, &symbols).expect("jit scaled contraction lowers");
        let arena_dummy: usize = 0;
        let status = unsafe { (jit.incipit())(std::ptr::addr_of!(arena_dummy).cast()) };
        assert_eq!(status, 0);
        let calls = RECORDED.lock().expect("lock");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0],
            [
                101,
                102,
                103,
                if with_bias { 104 } else { 0 },
                expected_code,
                3,
                if quotient { QUOTIENT_GROUP_WIDTH } else { 2 },
                if use_f64 {
                    abi::device::DENSE_KIND_F64
                } else {
                    abi::device::DENSE_KIND_F32
                },
            ]
        );
        drop(jit);
    }
}

#[test]
fn scaled_contraction_refuses_unsupported_storage_representation() {
    let route = DeviceRoute::default();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let f16_ty = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let program = build_scaled_program(
        &mut types,
        &mut interner,
        i8_ty,
        f16_ty,
        f16_ty,
        f16_ty,
        ScaledOrientation::Left,
        false,
        true,
        false,
        false,
    );
    let verdict = classify_with_types_and_device(&program, &types, &route);
    assert!(
        !verdict.is_capable(),
        "f16 scale/result storage must be refused by capability"
    );
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    assert!(
        lower_program(&input).is_err(),
        "f16 scale/result storage must also decline in lowering"
    );
}
