use super::*;
use radix_hir::DefId;
use radix_types::{TypeTable, record_projection::ParameterKey};

#[test]
fn class_record_field_traversal_preserves_ancestors() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let a = interner.intern("a");
    let b = interner.intern("b");
    let class = types.intern(Type::Struct(DefId(7)));
    let inner = types.intern(Type::Record([(b, class)].into_iter().collect()));
    let outer = types.intern(Type::Record([(a, inner)].into_iter().collect()));
    let ctx = MirValidationContext::new(&types);
    // Synthetic leaf: the current projection schema refuses class leaves before
    // traversal, but traversal must retain the stack if that restriction changes.
    let leaves = [RecordLeaf {
        key: ParameterKey {
            root: DefId::INVALID,
            path: vec![a, b],
        },
        ty: class,
        tensor: None,
    }];
    let mut visiting = vec![DefId(7)];
    assert!(matches!(
        record_field_specs(&ctx, &leaves, 0, outer, &interner, &mut visiting),
        Err(StructLayoutRefusal::NestedClass)
    ));
    assert_eq!(visiting, vec![DefId(7)]);
}
