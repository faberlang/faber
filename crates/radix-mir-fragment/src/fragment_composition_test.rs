use super::*;
use radix_mir::{MirConstant, MirFunctionId, MirHostLaneCaptureMode, MirHostLaneLaunch};
use radix_types::TypeId;

#[test]
fn host_lane_fragment_remaps_operands_but_not_body() {
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
            body: MirFunctionId(7),
            captures: vec![MirHostLaneCaptureMode::Ref, MirHostLaneCaptureMode::MutRef],
            min_parallel_lanes: 3,
        }),
        args: vec![
            MirOperand::Constant(MirConstant::Int(4)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let mut alpha = Alpha::default();
    alpha.locals.insert(MirLocalId(1), MirLocalId(11));
    alpha.locals.insert(MirLocalId(2), MirLocalId(12));
    let mut ids = IdGen {
        local: 13,
        temp: 0,
        block: 0,
        value: 0,
    };
    let result = alpha.runtime(&call, &mut ids);
    assert_eq!(result.intrinsic, call.intrinsic);
    assert_eq!(
        result.args,
        vec![
            call.args[0].clone(),
            MirOperand::Place(MirPlace::local(MirLocalId(11))),
            MirOperand::Place(MirPlace::local(MirLocalId(12)))
        ]
    );
}
