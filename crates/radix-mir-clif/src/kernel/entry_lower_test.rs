//! Entry ABI rejects malformed scalar wiring before emitting a load.

use super::{BindingFact, CellCodec, LaneKernelRequest, ParamSeed, compile_lane_kernel};
use radix_mir::{MirBinOp, MirFunctionId, MirLocalId, MirValidationContext, ValidatedMir};

#[test]
fn scalar_seed_rejects_non_scalar_and_missing_bindings() {
    let (types, interner, program) = super::lower_tests::lane_decimal_kernel(MirBinOp::Add, true);
    let validated = ValidatedMir::new(program, MirValidationContext::new(&types)).unwrap();
    for binding in [0, 3] {
        let request = LaneKernelRequest {
            validated: &validated,
            types: &types,
            interner: &interner,
            function: MirFunctionId(0),
            params: vec![
                ParamSeed::Tensor {
                    local: MirLocalId(0),
                    binding: 0,
                },
                ParamSeed::Tensor {
                    local: MirLocalId(1),
                    binding: 1,
                },
                ParamSeed::Tensor {
                    local: MirLocalId(2),
                    binding: 2,
                },
                ParamSeed::Scalar {
                    local: MirLocalId(3),
                    binding,
                },
            ],
            bindings: (0..3)
                .map(|_| BindingFact::Tensor {
                    codec: CellCodec::I64,
                    extent_args: Vec::new(),
                })
                .collect(),
            recoverable: Vec::new(),
            checked_slots: Vec::new(),
        };
        let error = match compile_lane_kernel(&request) {
            Ok(_) => panic!("malformed scalar binding accepted"),
            Err(error) => error,
        };
        assert_eq!(error, "scalar parameter binding is not a scalar");
    }
}
