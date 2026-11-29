use super::*;
use radix_types::TypeTable;

#[test]
fn link_aggregate_metadata_requires_companions() {
    let types = TypeTable::new();
    let mut context = MirValidationContext::new(&types);
    let strukt = DefId(11);
    let variant = DefId(12);
    let parent = DefId(13);
    let check = |context: &MirValidationContext<'_>| {
        validate_link_aggregate_metadata(context, [strukt], [variant])
    };
    assert_eq!(
        check(&context).unwrap_err(),
        MissingLinkMetadata {
            def: strukt,
            table: "struct_fields"
        }
    );
    context.struct_fields.insert(strukt, Default::default());
    assert_eq!(check(&context).unwrap_err().table, "struct_field_order");
    context.struct_field_order.insert(strukt, vec![]);
    assert_eq!(check(&context).unwrap_err().table, "variant_parents");
    context.variant_parents.insert(variant, parent);
    assert_eq!(check(&context).unwrap_err().table, "enum_variants");
    context.enum_variants.insert(parent, vec![]);
    assert_eq!(check(&context).unwrap_err().table, "enum_variants");
    context.enum_variants.insert(parent, vec![variant]);
    assert_eq!(check(&context).unwrap_err().table, "variant_fields");
    context.variant_fields.insert(variant, Default::default());
    assert_eq!(check(&context).unwrap_err().table, "variant_field_order");
    context.variant_field_order.insert(variant, vec![]);
    assert_eq!(check(&context), Ok(()));
}
