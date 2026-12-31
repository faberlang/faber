use crate::kernel_shift_view::ShiftViewEdge;
use crate::{
    MirConstant, MirOperand, MirStatement, MirStatementKind, MirType, MirValidationContext,
    MirValue, MirValueKind,
};
use radix_lexer::Span;
use radix_types::{NumericWidth, Primitive, TypeTable};

/// The `MirConstant::Int` payloads minted as plain operand assignments.
fn minted_constants(statements: &[MirStatement]) -> Vec<i64> {
    statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign {
                value:
                    MirValue {
                        kind: MirValueKind::Operand(operand),
                        ..
                    },
                ..
            } => match operand {
                MirOperand::Constant(MirConstant::Int(value)) => Some(*value),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn clamp_offset_magnitude_survives_to_the_index_arithmetic_constant() {
    let offset: i64 = 2_500_000_000;
    let extent = MirOperand::Constant(MirConstant::Int(3_000_000_000));
    let coordinate = MirOperand::Constant(MirConstant::Int(7));

    // A machine-width index carries the full magnitude up to the u32 extent
    // range: capping at the old 32-bit-signed limit truncated the coordinate
    // whenever the axis extent exceeded 2^31-1.
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    for edge in [ShiftViewEdge::Clamp] {
        let mut rewriter = super::Rewriter {
            coordinates: Vec::new(),
            next_temp: 0,
            next_value: 0,
            new_temps: Vec::new(),
            validation: &MirValidationContext::new(&types),
        };
        let mut out = Vec::new();
        let _moved = rewriter.moved_coordinate(
            &mut out,
            edge,
            coordinate.clone(),
            &extent,
            offset,
            int_ty.clone(),
            Span::default(),
        );
        assert!(minted_constants(&out).contains(&offset));
    }

    // A magnitude above the u32 extent range clamps to u32::MAX: the shapes
    // saturate against the extent, so the moved coordinate is unchanged.
    let mut rewriter = super::Rewriter {
        coordinates: Vec::new(),
        next_temp: 0,
        next_value: 0,
        new_temps: Vec::new(),
        validation: &MirValidationContext::new(&types),
    };
    let mut out = Vec::new();
    let _moved = rewriter.moved_coordinate(
        &mut out,
        ShiftViewEdge::Clamp,
        coordinate,
        &extent,
        9_000_000_000,
        int_ty,
        Span::default(),
    );
    assert!(minted_constants(&out).contains(&i64::from(u32::MAX)));

    // A 32-bit index arithmetic type caps at its own bound: its representable
    // extents cap there too, so the saturation lands on the same element.
    let mut types = TypeTable::new();
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let mut rewriter = super::Rewriter {
        coordinates: Vec::new(),
        next_temp: 0,
        next_value: 0,
        new_temps: Vec::new(),
        validation: &MirValidationContext::new(&types),
    };
    let mut out = Vec::new();
    let _moved = rewriter.moved_coordinate(
        &mut out,
        ShiftViewEdge::Clamp,
        MirOperand::Constant(MirConstant::Int(0)),
        &MirOperand::Constant(MirConstant::Int(100)),
        offset,
        i32_ty,
        Span::default(),
    );
    assert!(minted_constants(&out).contains(&i64::from(i32::MAX)));
}
