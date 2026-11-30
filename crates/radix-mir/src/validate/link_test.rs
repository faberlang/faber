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

#[test]
fn link_nominal_metadata_requires_enum_companions() {
    let types = TypeTable::new();
    let mut context = MirValidationContext::new(&types);
    let strukt = DefId(21);
    let enumeration = DefId(22);
    let variant = DefId(23);
    let referenced = DefId(24);
    let check = |context: &MirValidationContext<'_>| {
        validate_link_metadata(context, [strukt], [enumeration], [referenced])
    };
    assert_eq!(
        check(&context).unwrap_err(),
        MissingLinkMetadata {
            def: strukt,
            table: "struct_fields"
        }
    );
    context.struct_fields.insert(strukt, Default::default());
    context.struct_field_order.insert(strukt, vec![]);
    assert_eq!(
        check(&context).unwrap_err(),
        MissingLinkMetadata {
            def: enumeration,
            table: "enum_variants"
        }
    );
    context.enum_variants.insert(enumeration, vec![variant]);
    assert_eq!(
        check(&context).unwrap_err(),
        MissingLinkMetadata {
            def: variant,
            table: "variant_parents"
        }
    );
    context.variant_parents.insert(variant, enumeration);
    context.variant_fields.insert(variant, Default::default());
    context.variant_field_order.insert(variant, vec![]);
    assert_eq!(
        check(&context).unwrap_err(),
        MissingLinkMetadata {
            def: referenced,
            table: "variant_parents"
        }
    );
    context.variant_parents.insert(referenced, enumeration);
    context
        .variant_fields
        .insert(referenced, Default::default());
    context.variant_field_order.insert(referenced, vec![]);
    assert_eq!(
        check(&context).unwrap_err(),
        MissingLinkMetadata {
            def: referenced,
            table: "enum_variants"
        }
    );
    context
        .enum_variants
        .insert(enumeration, vec![variant, referenced]);
    assert_eq!(check(&context), Ok(()));
}

#[test]
fn link_metadata_rejects_misowned_variant() {
    let types = TypeTable::new();
    let mut context = MirValidationContext::new(&types);
    let enumeration = DefId(31);
    let variant = DefId(32);
    let stranger = DefId(33);
    context.enum_variants.insert(enumeration, vec![variant]);
    context.variant_parents.insert(variant, enumeration);
    context.variant_fields.insert(variant, Default::default());
    context.variant_field_order.insert(variant, vec![]);
    context.variant_parents.insert(variant, stranger);
    assert_eq!(
        validate_link_metadata(&context, [], [enumeration], []).unwrap_err(),
        MissingLinkMetadata {
            def: variant,
            table: "variant_parents"
        }
    );
    context.variant_parents.insert(variant, enumeration);
    context.enum_variants.insert(enumeration, vec![]);
    assert_eq!(
        validate_link_metadata(&context, [], [], [variant]).unwrap_err(),
        MissingLinkMetadata {
            def: variant,
            table: "enum_variants"
        }
    );
}

#[test]
fn link_function_metadata_accepts_context_and_body_sources() {
    let types = TypeTable::new();
    let mut context = MirValidationContext::new(&types);
    let context_def = DefId(41);
    let body_def = DefId(42);
    let builtin = DefId(1);
    context.functions.insert(
        context_def,
        crate::MirFunctionSignature {
            params: vec![],
            return_ty: crate::MirType::semantic(types.primitive(radix_types::Primitive::Vacuum)),
            error_ty: None,
        },
    );
    assert_eq!(
        validate_link_function_metadata(&context, [context_def, body_def, builtin], [body_def]),
        Ok(())
    );
}

#[test]
fn link_function_metadata_rejects_unresolved_definition() {
    let types = TypeTable::new();
    let context = MirValidationContext::new(&types);
    let missing = DefId(4951);
    assert_eq!(
        validate_link_function_metadata(&context, [missing], []).unwrap_err(),
        MissingLinkMetadata {
            def: missing,
            table: "functions"
        }
    );
}
