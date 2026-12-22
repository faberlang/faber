use super::*;
use radix_lexer::Interner;
use radix_types::TypeTable;

#[test]
fn vacua_mentions_distinguish_axes_from_whole_shapes() {
    let mut interner = Interner::new();
    let axis = interner.intern("Axis");
    let whole = interner.intern("Shape");
    let mut types = TypeTable::new();
    let axis_index = types.intern_index(IndexExpr::Param(axis));
    let whole_index = types.intern_index(IndexExpr::Param(whole));
    let literal = types.intern_index(IndexExpr::Literal(2));
    let tuple = types.intern_index(IndexExpr::Tuple(vec![axis_index, literal]));
    let mut mentions = VacuaSizes {
        types: &types,
        axes: FxHashSet::default(),
        whole_shapes: FxHashSet::default(),
        ranged: FxHashSet::default(),
    };
    mentions.record_shape(tuple);
    mentions.record_shape(whole_index);
    assert!(mentions.axes.contains(&axis));
    assert!(!mentions.whole_shapes.contains(&axis));
    assert!(mentions.whole_shapes.contains(&whole));
    assert!(!mentions.axes.contains(&whole));
    assert!(mentions.contains(&axis));
    assert!(mentions.contains(&whole));
    mentions.record_shape(axis_index);
    assert!(mentions.axes.contains(&axis) && mentions.whole_shapes.contains(&axis));
}
