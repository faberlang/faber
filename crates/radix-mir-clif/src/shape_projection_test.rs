//! Field-axis shape extents reach the shape bridge as tensor axes of projected operands.

use crate::abi::{encode_shape_check, project_shape_check, project_shape_size};
use radix_lexer::Symbol;
use radix_mir::{
    MirConstant, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection, MirShapeBinding,
    MirShapeCheck, MirShapeExpr, MirShapeRelation, MirTempId,
};

const FIELD: Symbol = Symbol(7);
const INNER: Symbol = Symbol(9);

fn field_axis(argument: u32, fields: Vec<Symbol>, axis: u32) -> MirShapeExpr {
    MirShapeExpr::TensorFieldAxis {
        argument,
        fields,
        axis,
    }
}

#[test]
fn a_field_axis_of_a_temp_record_reads_the_projected_field() {
    // `construct Weights { out_norm = n }` checked against the size local `D`.
    let check = MirShapeCheck {
        relations: vec![MirShapeRelation {
            left: field_axis(0, vec![FIELD], 0),
            right: MirShapeExpr::ScalarArgument { argument: 1 },
        }],
        size_bindings: Vec::new(),
    };
    let args = [
        MirOperand::Temp(MirTempId(4)),
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    ];
    assert!(
        encode_shape_check(&check).is_none(),
        "a raw field axis has no wire opcode"
    );

    let (projected, operands) = project_shape_check(&check, &args).expect("a temp record projects");
    assert_eq!(
        projected.relations,
        [MirShapeRelation {
            left: MirShapeExpr::TensorAxis {
                argument: 0,
                axis: 0
            },
            right: MirShapeExpr::ScalarArgument { argument: 1 },
        }]
    );
    assert_eq!(
        operands,
        [
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Temp(MirTempId(4)),
                projections: vec![MirProjection::Field(FIELD)],
            }),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        "the bridge receives the field's tensor, not the record"
    );
    assert!(encode_shape_check(&projected).is_some());
}

#[test]
fn a_field_path_extends_a_projected_place_and_shares_repeated_reads() {
    let capture = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Field(Symbol(3))],
    };
    let check = MirShapeCheck {
        relations: vec![MirShapeRelation {
            left: field_axis(1, vec![FIELD, INNER], 1),
            right: MirShapeExpr::Product(vec![
                field_axis(1, vec![FIELD, INNER], 0),
                MirShapeExpr::Literal(2),
            ]),
        }],
        size_bindings: vec![MirShapeBinding {
            parameter: 0,
            witness: field_axis(1, Vec::new(), 0),
        }],
    };
    // Operand 0 is never read by the check, so it is dropped and operand 1 renumbers to 0.
    let args = [
        MirOperand::Constant(MirConstant::Int(5)),
        MirOperand::Place(capture.clone()),
    ];

    let (projected, operands) = project_shape_check(&check, &args).expect("a place projects");
    let mut through = capture.clone();
    through
        .projections
        .extend([MirProjection::Field(FIELD), MirProjection::Field(INNER)]);
    assert_eq!(
        operands,
        [MirOperand::Place(through), MirOperand::Place(capture)]
    );
    assert_eq!(
        projected.relations[0].right,
        MirShapeExpr::Product(vec![
            MirShapeExpr::TensorAxis {
                argument: 0,
                axis: 0
            },
            MirShapeExpr::Literal(2)
        ])
    );
    assert_eq!(
        projected.size_bindings[0].witness,
        MirShapeExpr::TensorAxis {
            argument: 1,
            axis: 0
        },
        "an empty field path reads the operand itself"
    );
}

#[test]
fn a_field_axis_over_a_constant_operand_declines() {
    let expression = field_axis(0, vec![FIELD], 0);
    assert!(
        project_shape_size(&expression, &[MirOperand::Constant(MirConstant::Int(1))]).is_none()
    );
}
