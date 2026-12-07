//! `MirConstant` Hash/Eq contract: values that compare equal hash equal.

use crate::MirConstant;
use crate::names::MirNames;
use crate::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirProgram, MirTerminator, MirTerminatorKind,
    MirType,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

#[test]
fn renamed_mir_variants_keep_existing_serialized_tags() {
    use crate::{MirBuiltinEdgePolicy, MirDiagnosticKind, MirEdgePolicy, MirIntrinsic, MirSermoOp};

    fn check<T: serde::Serialize + serde::de::DeserializeOwned + std::fmt::Debug + PartialEq>(
        value: T,
        expected: serde_json::Value,
    ) {
        let encoded = serde_json::to_value(&value).expect("encode");
        assert_eq!(encoded, expected);
        assert_eq!(serde_json::from_value::<T>(encoded).expect("decode"), value);
    }
    check(
        MirConstant::Bytes(vec![1, 2]),
        serde_json::json!({"Octeti": [1, 2]}),
    );
    check(MirIntrinsic::ChannelOpen, serde_json::json!("SermoOpen"));
    check(
        MirIntrinsic::ChannelSetOpener,
        serde_json::json!("SermoSetOpener"),
    );
    check(
        MirIntrinsic::Channel(MirSermoOp::SendView),
        serde_json::json!({"Sermo": "ViewMeus"}),
    );
    check(
        MirIntrinsic::Channel(MirSermoOp::ReceiveView),
        serde_json::json!({"Sermo": "ViewTuus"}),
    );
    check(MirIntrinsic::Suspend, serde_json::json!("Cede"));
    check(crate::MirVectorOp::Create, serde_json::json!("Crea"));
    check(
        MirIntrinsic::TensorPermute(crate::MirTensorPermute::from_usizes(&[1, 0]).unwrap()),
        serde_json::json!({"TensorPermute": [1, 0]}),
    );
    assert_eq!(crate::MirVectorOp::Create.name(), "crea");
    check(
        MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp)),
        serde_json::json!({"TensorLimes": {"Builtin": "Clamp"}}),
    );
    let reduction = MirIntrinsic::ThreadReduce(crate::MirFilumReduceOp {
        ordered: false,
        op: crate::MirReduceOp::Sum,
        form: crate::MirFilumForm::Declared,
        filum_binder: None,
        term_binder: crate::MirLocalId(0),
        term_binder_name: None,
        coordinates: Vec::new(),
        lane_width: 1,
        term_body: Vec::new(),
        term_captures: None,
        term_result: crate::MirLocalId(0),
        term_ty: MirType::semantic(radix_types::TypeId(0)),
        group: None,
    });
    let encoded = serde_json::to_value(&reduction).expect("encode reduction");
    assert!(encoded.get("FilumReduce").is_some());
    assert_eq!(
        serde_json::from_value::<MirIntrinsic>(encoded).expect("decode reduction"),
        reduction
    );
    for (kind, tag) in [
        (MirDiagnosticKind::Print, "Nota"),
        (MirDiagnosticKind::Debug, "Vide"),
        (MirDiagnosticKind::Warn, "Mone"),
        (MirDiagnosticKind::Write, "Scribe"),
    ] {
        check(kind, serde_json::json!(tag));
    }
}

/// The permutation carrier admits only bijections, on construction and on
/// every deserialization path; a malformed wire map cannot produce one.
#[test]
fn tensor_permute_rejects_malformed_maps() {
    use crate::{MirIntrinsic, MirTensorPermute, MirTensorPermuteError};

    // Construction checks both directions.
    let swap = MirTensorPermute::from_usizes(&[1, 0]).expect("swap is a bijection");
    assert_eq!(swap.as_slice(), &[1, 0]);
    assert_eq!(swap.rank(), 2);
    assert_eq!(
        MirTensorPermute::from_usizes(&[]),
        Err(MirTensorPermuteError::Empty)
    );
    assert_eq!(
        MirTensorPermute::from_usizes(&[0, 1, 256]),
        Err(MirTensorPermuteError::TooLarge(256))
    );
    // A rank above the u8 index space is refused even when every axis fits.
    let oversize: Vec<usize> = (0..=u8::MAX as usize).collect();
    assert_eq!(
        MirTensorPermute::from_usizes(&oversize),
        Err(MirTensorPermuteError::TooLarge(256))
    );
    assert_eq!(
        MirTensorPermute::try_from(vec![1, 1]),
        Err(MirTensorPermuteError::NotBijective(1))
    );
    assert_eq!(
        MirTensorPermute::try_from(vec![0, 2]),
        Err(MirTensorPermuteError::NotBijective(2))
    );
    assert_eq!(
        MirTensorPermute::try_from(vec![255, 0]),
        Err(MirTensorPermuteError::NotBijective(255))
    );

    // Deserialization re-runs the same checks: each malformed map fails closed.
    for bad in [
        vec![1u8, 1],
        vec![0, 2],
        vec![],
        vec![255, 0],
        vec![0, 1, 1],
    ] {
        let encoded = serde_json::json!({"TensorPermute": bad});
        assert!(
            serde_json::from_value::<MirIntrinsic>(encoded).is_err(),
            "{bad:?} must not deserialize"
        );
    }
    // And a well-formed map round-trips through the checked path.
    let intrinsic = MirIntrinsic::TensorPermute(swap);
    let encoded = serde_json::to_value(&intrinsic).expect("encode");
    assert_eq!(
        serde_json::from_value::<MirIntrinsic>(encoded).expect("decode"),
        intrinsic
    );
}

fn hash_of(constant: &MirConstant) -> u64 {
    let mut hasher = DefaultHasher::new();
    constant.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn signed_zero_float_constants_hash_equal_because_they_compare_equal() {
    let positive = MirConstant::Float(0.0);
    let negative = MirConstant::Float(-0.0);
    assert_eq!(positive, negative, "derived PartialEq treats ±0.0 as equal");
    assert_eq!(
        hash_of(&positive),
        hash_of(&negative),
        "equal constants must hash equal"
    );
}

#[test]
fn distinct_float_constants_keep_distinct_hashes() {
    assert_ne!(
        hash_of(&MirConstant::Float(0.0)),
        hash_of(&MirConstant::Float(1.0))
    );
}

fn entry_candidate(id: u32, return_ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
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
    }
}

#[test]
fn explicit_entry_function_finds_number_returning_sourceless_entry() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let program = MirProgram {
        functions: vec![entry_candidate(
            0,
            MirType::semantic(types.primitive(Primitive::Int)),
        )],
    };
    let names = MirNames::new(&program, &types, &interner);

    let explicit = names
        .explicit_entry_function()
        .expect("numerus-returning sourceless entry must be found");
    assert_eq!(explicit.id, MirFunctionId(0));
    let inherited = names
        .entry_function()
        .expect("entry_function must inherit the numerus fallback");
    assert_eq!(inherited.id, MirFunctionId(0));
}

#[test]
fn explicit_entry_function_prefers_vacuum_candidate_over_number() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let program = MirProgram {
        functions: vec![
            entry_candidate(0, MirType::semantic(types.primitive(Primitive::Void))),
            entry_candidate(1, MirType::semantic(types.primitive(Primitive::Int))),
        ],
    };
    let names = MirNames::new(&program, &types, &interner);

    let explicit = names
        .explicit_entry_function()
        .expect("vacuum candidate must win");
    assert_eq!(explicit.id, MirFunctionId(0));
}

#[test]
fn host_lane_descriptor_round_trips_modes_and_threshold() {
    use crate::{MirHostLaneCaptureMode as Mode, MirHostLaneLaunch};

    for captures in [vec![], vec![Mode::Owned, Mode::Ref, Mode::MutRef]] {
        let launch = MirHostLaneLaunch {
            body: MirFunctionId(42),
            captures,
            min_parallel_lanes: u64::MAX,
        };
        let text = serde_json::to_string(&launch).unwrap();
        assert_eq!(
            serde_json::from_str::<MirHostLaneLaunch>(&text).unwrap(),
            launch
        );
    }
}

#[test]
fn host_lane_capture_modes_require_matching_parameter_and_storage() {
    use crate::{
        MirHostLaneCaptureMode as Mode, MirLocalId, MirOperand, MirParamMode, MirPlace, MirTempId,
        MirValueId,
    };

    let operands = [
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Temp(MirTempId(0)),
        MirOperand::Value(MirValueId(0)),
        MirOperand::Constant(MirConstant::Int(1)),
    ];
    for (mode, param, expected) in [
        (Mode::Owned, MirParamMode::Owned, [true, true, true, true]),
        (Mode::Ref, MirParamMode::Ref, [true, false, false, false]),
        (
            Mode::MutRef,
            MirParamMode::MutRef,
            [true, false, false, false],
        ),
    ] {
        assert_eq!(mode.parameter_mode(), param);
        for (operand, allowed) in operands.iter().zip(expected) {
            assert_eq!(mode.accepts_operand(operand), allowed);
        }
        for forbidden in [
            MirParamMode::Move,
            MirParamMode::Lane,
            MirParamMode::LaneInherited,
        ] {
            assert_ne!(mode.parameter_mode(), forbidden);
        }
    }
}

#[test]
fn host_lane_capture_list_checks_order_arity_and_storage() {
    use crate::{
        MirHostLaneCaptureMode as Mode, MirHostLaneLaunch, MirLocalId, MirOperand, MirParam,
        MirParamMode, MirPlace,
    };

    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let param = |mode| MirParam {
        local: MirLocalId(0),
        name: None,
        ty,
        mode,
        span: Span::default(),
    };
    let launch = MirHostLaneLaunch {
        body: MirFunctionId(1),
        captures: vec![Mode::Owned, Mode::Ref, Mode::MutRef],
        min_parallel_lanes: 2,
    };
    let params = [
        param(MirParamMode::Owned),
        param(MirParamMode::Ref),
        param(MirParamMode::MutRef),
    ];
    let place = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let args = [
        MirOperand::Constant(MirConstant::Int(1)),
        place.clone(),
        place.clone(),
    ];
    assert!(launch.accepts_captures(&params, &args));
    assert!(!launch.accepts_captures(&params[..2], &args));
    assert!(!launch.accepts_captures(&params, &args[..2]));
    assert!(!launch.accepts_captures(
        &[params[0].clone(), params[2].clone(), params[1].clone()],
        &args
    ));
    assert!(!launch.accepts_captures(&params, &[args[0].clone(), args[0].clone(), place]));
    let empty = MirHostLaneLaunch {
        captures: vec![],
        ..launch
    };
    assert!(empty.accepts_captures(&[], &[]));
    assert!(!empty.accepts_captures(&[], &args));
}

#[test]
fn host_lane_body_signature_checks_identity_lane_and_ordered_captures() {
    use crate::{
        MirHostLaneCaptureMode as Mode, MirHostLaneLaunch, MirLocalId, MirOperand, MirParam,
        MirParamMode, MirPlace,
    };
    use radix_types::NumericWidth;

    let mut types = TypeTable::new();
    let lane = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let other = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let param = |ty, mode| MirParam {
        local: MirLocalId(0),
        name: None,
        ty,
        mode,
        span: Span::default(),
    };
    let launch = MirHostLaneLaunch {
        body: MirFunctionId(3),
        captures: vec![Mode::Owned, Mode::Ref, Mode::MutRef],
        min_parallel_lanes: 4,
    };
    let mut body = entry_candidate(3, vacuum);
    body.params = vec![
        param(lane, MirParamMode::Owned),
        param(other, MirParamMode::Owned),
        param(lane, MirParamMode::Ref),
        param(other, MirParamMode::MutRef),
    ];
    let place = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let args = [
        MirOperand::Constant(MirConstant::Bool(true)),
        place.clone(),
        place,
    ];
    let capture_types = [other, lane, other];
    let check = |body: &MirFunction, args: &[MirOperand], types: &[MirType]| {
        launch.accepts_body_signature(body, args, types, lane, vacuum)
    };
    assert!(check(&body, &args, &capture_types));
    let mut invalid = body.clone();
    invalid.id = MirFunctionId(4);
    assert!(!check(&invalid, &args, &capture_types));
    invalid = body.clone();
    invalid.return_ty = other;
    assert!(!check(&invalid, &args, &capture_types));
    invalid = body.clone();
    invalid.params[0].ty = other;
    assert!(!check(&invalid, &args, &capture_types));
    invalid = body.clone();
    invalid.params[0].mode = MirParamMode::Lane;
    assert!(!check(&invalid, &args, &capture_types));
    invalid = body.clone();
    invalid.params[1].mode = MirParamMode::Move;
    assert!(!check(&invalid, &args, &capture_types));
    assert!(!check(&body, &args, &[lane, other, other]));
    assert!(!check(&body, &args, &capture_types[..2]));
    let laid_out = MirType::with_layout(other.semantic_id(), crate::MirLayoutId(7));
    assert!(check(&body, &args, &[laid_out, lane, other]));
    assert!(!check(&body, &args[..2], &capture_types));
    assert!(!check(
        &body,
        &[args[0].clone(), args[0].clone(), args[2].clone()],
        &capture_types
    ));
    invalid = body.clone();
    invalid.params.clear();
    assert!(!check(&invalid, &[], &[]));

    let empty = MirHostLaneLaunch {
        captures: vec![],
        ..launch
    };
    body.params.truncate(1);
    assert!(empty.accepts_body_signature(&body, &[], &[], lane, vacuum));
    assert!(!empty.accepts_body_signature(&body, &args, &capture_types, lane, vacuum));
}

#[test]
fn host_lane_call_signature_checks_extent_result_and_destination() {
    use crate::{
        MirHostLaneCaptureMode as Mode, MirHostLaneLaunch, MirLocalId, MirOperand, MirParam,
        MirParamMode, MirPlace,
    };
    use radix_types::NumericWidth;

    let mut types = TypeTable::new();
    let lane = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let other = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let param = |ty, mode| MirParam {
        local: MirLocalId(0),
        name: None,
        ty,
        mode,
        span: Span::default(),
    };
    let launch = MirHostLaneLaunch {
        body: MirFunctionId(3),
        captures: vec![Mode::Ref],
        min_parallel_lanes: 0,
    };
    let mut body = entry_candidate(3, vacuum);
    body.params = vec![
        param(lane, MirParamMode::Owned),
        param(other, MirParamMode::Ref),
    ];
    let args = [
        MirOperand::Constant(MirConstant::Int(1)),
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
    ];
    let check = |args: &[MirOperand], arg_types: &[MirType], result, destination| {
        launch.accepts_call_signature(&body, args, arg_types, result, destination, lane, vacuum)
    };
    assert!(check(&args, &[lane, other], vacuum, false));
    assert!(!check(&args, &[other, other], vacuum, false));
    assert!(!check(&args, &[lane, other], other, false));
    assert!(!check(&args, &[lane, other], vacuum, true));
    assert!(!check(&[], &[], vacuum, false));
    assert!(!check(&args, &[], vacuum, false));
    assert!(!check(&args[..1], &[lane, other], vacuum, false));
    assert!(!check(&args, &[lane], vacuum, false));
    assert!(!check(&args, &[lane, lane], vacuum, false));
    assert!(!check(
        &[args[0].clone(), args[0].clone()],
        &[lane, other],
        vacuum,
        false
    ));

    let empty = MirHostLaneLaunch {
        captures: vec![],
        ..launch
    };
    body.params.truncate(1);
    assert!(empty.accepts_call_signature(&body, &args[..1], &[lane], vacuum, false, lane, vacuum));
    assert!(!empty.accepts_call_signature(
        &body,
        &args,
        &[lane, other],
        vacuum,
        false,
        lane,
        vacuum
    ));
}
