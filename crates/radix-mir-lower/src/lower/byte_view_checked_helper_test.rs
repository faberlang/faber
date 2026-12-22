#![cfg(feature = "private-tests")]
//! The sized byte-view helper owns its bounds decision in MIR.

use super::failable_copy_test::lower_case;
use super::*;

const VIEW_CASE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let list<b8> raw ← |00 01 02 03|\n    let ref list<b8, size 2> view ← raw.slice<size 2>(1)\n    let u8 used ← view[1] ↦ u8\n}\n";

/// The helper that runs the `ByteView` operation.
fn view_helper(lowered: &super::failable_copy_test::LoweredCase) -> &MirFunction {
    lowered
        .program
        .functions
        .iter()
        .find(|function| {
            function.blocks.iter().any(|block| {
                block.statements.iter().any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall {
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::ByteViewChecked),
                                ..
                            },
                            ..
                        }
                    )
                })
            })
        })
        .expect("a lowered helper calls the ByteView operation")
}

fn runtime_calls(function: &MirFunction, op: MirCollectionOp) -> usize {
    function
        .blocks
        .iter()
        .map(|block| block_calls(block, op))
        .sum()
}

fn block_calls(block: &MirBlock, op: MirCollectionOp) -> usize {
    block
        .statements
        .iter()
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall {
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(candidate),
                        ..
                    },
                    ..
                } if *candidate == op
            )
        })
        .count()
}

fn binary_ops(function: &MirFunction, op: MirBinOp) -> usize {
    function
        .blocks
        .iter()
        .map(|block| {
            block
                .statements
                .iter()
                .filter(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::Assign {
                            value: MirValue { kind: MirValueKind::Binary { op: candidate, .. }, .. },
                            ..
                        } if *candidate == op
                    )
                })
                .count()
        })
        .sum()
}

/// One length read, one guarded subtraction, one error edge, and a view constructed
/// only on the success path of the bounds decision.
#[test]
fn byte_view_helper_decides_bounds_in_mir_before_the_single_construction() {
    let lowered = lower_case(VIEW_CASE);
    let helper = view_helper(&lowered);

    assert_eq!(runtime_calls(helper, MirCollectionOp::Length), 1, "one visible-length read");
    assert_eq!(runtime_calls(helper, MirCollectionOp::ByteViewChecked), 1, "one construction");
    assert_eq!(binary_ops(helper, MirBinOp::Sub), 1, "one guarded subtraction");
    for op in [MirCollectionOp::Slice, MirCollectionOp::Index] {
        assert_eq!(runtime_calls(helper, op), 0, "no copying or window list operation");
    }
    let errors: Vec<_> = helper
        .blocks
        .iter()
        .filter(|block| matches!(block.terminator.kind, MirTerminatorKind::ReturnError(_)))
        .map(|block| block.id)
        .collect();
    let [error]: [MirBlockId; 1] = errors.try_into().expect("exactly one error block");
    let payload = match &helper
        .blocks
        .iter()
        .find(|block| block.id == error)
        .expect("error block")
        .terminator
        .kind
    {
        MirTerminatorKind::ReturnError(payload) => payload,
        _ => unreachable!(),
    };
    let MirOperand::Temp(payload) = payload else {
        panic!("the fault payload is the formatted template");
    };
    let expected_template = lowered
        .interner
        .lookup("slice_view_out_of_range § § §")
        .expect("`slice_view_out_of_range` is interned by lowering");
    let format_call = helper
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(place),
                call: MirRuntimeCall { intrinsic: MirIntrinsic::FormatString { template }, args, .. },
                ..
            } if matches!(place.base, MirPlaceBase::Temp(id) if id == *payload) => Some((*template, args.as_slice())),
            _ => None,
        })
        .expect("the alternate exit formats a fault template");
    assert_eq!(
        format_call.0, expected_template,
        "fault template must be `slice_view_out_of_range`, not a sibling like `slice_out_of_range`"
    );
    assert_eq!(
        format_call.1.len(),
        3,
        "the alternate exit carries `slice_view_out_of_range off end len`"
    );
    let offset_param = helper.params[1].local;
    assert!(
        matches!(
            &format_call.1[0],
            MirOperand::Place(place) if matches!(&place.base, MirPlaceBase::Local(id) if *id == offset_param)
        ),
        "operand order is off(offset param local) / end(local) / len"
    );
    assert!(
        matches!(
            &format_call.1[1],
            MirOperand::Place(place)
                if matches!(&place.base, MirPlaceBase::Local(id) if *id != offset_param)
        ),
        "second operand is end (a distinct local)"
    );
    assert!(matches!(&format_call.1[2], MirOperand::Temp(_)), "third operand is len (temp)");

    // entry: `off < 0 || off > len` → failure, else the size check; both comparisons
    // share one failure block, whose only exits lead to the single error block.
    let entry = &helper.blocks[0];
    let MirTerminatorKind::Branch { then_block: first_fail, else_block: fits, .. } = &entry.terminator.kind else {
        panic!("the entry block decides the offset range");
    };
    let fits = helper
        .blocks
        .iter()
        .find(|block| block.id == *fits)
        .expect("size-check block");
    let MirTerminatorKind::Branch { then_block: second_fail, else_block: ok, .. } = &fits.terminator.kind else {
        panic!("the second comparison decides the size");
    };
    assert_eq!(first_fail, second_fail, "both comparisons share one failure block");
    let successors = |id: MirBlockId| match &helper
        .blocks
        .iter()
        .find(|block| block.id == id)
        .expect("block")
        .terminator
        .kind
    {
        MirTerminatorKind::Branch { then_block, else_block, .. } => vec![then_block, else_block],
        MirTerminatorKind::Goto(target) => vec![target],
        _ => Vec::new(),
    };
    let reaches_error = |start: MirBlockId| {
        let mut seen = Vec::new();
        let mut queue = successors(start);
        while let Some(id) = queue.pop() {
            if *id == error {
                return true;
            }
            if seen.contains(&id) {
                continue;
            }
            seen.push(id);
            queue.extend(successors(*id));
        }
        false
    };
    assert!(reaches_error(*first_fail), "the shared failure block reaches the error block");
    assert!(!reaches_error(*ok), "the success block never reaches the error block");
    let ok = helper
        .blocks
        .iter()
        .find(|block| block.id == *ok)
        .expect("success block");
    assert_eq!(block_calls(ok, MirCollectionOp::ByteViewChecked), 1, "success alone constructs");
    assert_eq!(block_calls(ok, MirCollectionOp::Length), 0, "the length is not re-read");
    assert_eq!(
        helper
            .blocks
            .iter()
            .filter(|block| block_calls(block, MirCollectionOp::ByteViewChecked) > 0)
            .count(),
        1
    );
}

#[test]
fn forwarded_size_instantiations_each_materialize_their_own_checked_bounds() {
    const FORWARDED_CASE: &str = r#"+++ toml
locale = "en"

+++ faber
fn readFirst<size N>(ref list<b8> raw, signed off) → u8 ⇥ string {
    let ref list<b8, [N]> view ← raw.slice<size N>(off)
    return view[0] ↦ u8
}

main {
    let list<b8> raw ← |10 20 30 40 50|
    let u8 a ← readFirst<size 2>(raw, 1) ⊥ 0 ↦ u8
    let u8 b ← readFirst<size 4>(raw, 1) ⊥ 0 ↦ u8
    let u8 used ← a + b
}
"#;
    let lowered = lower_case(FORWARDED_CASE);
    assert!(
        lowered
            .program
            .functions
            .iter()
            .all(|function| runtime_calls(function, MirCollectionOp::ByteView) == 0),
        "no bare ByteView may survive specialization"
    );
    let helpers: Vec<&MirFunction> = lowered
        .program
        .functions
        .iter()
        .filter(|function| runtime_calls(function, MirCollectionOp::ByteViewChecked) > 0)
        .collect();
    let mut checked_sizes: Vec<i64> = helpers
        .iter()
        .map(|helper| {
            helper
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .find_map(|statement| match &statement.kind {
                    MirStatementKind::Assign {
                        value:
                            MirValue {
                                kind:
                                    MirValueKind::Binary {
                                        op: MirBinOp::Gt,
                                        lhs: MirOperand::Constant(MirConstant::Int(size)),
                                        ..
                                    },
                                ..
                            },
                        ..
                    } => Some(*size),
                    _ => None,
                })
                .expect("checked size constant")
        })
        .collect();
    checked_sizes.sort_unstable();
    assert!(
        checked_sizes.contains(&2) && checked_sizes.contains(&4),
        "each instantiated size gets its own checked helper; got {checked_sizes:?}"
    );
}
