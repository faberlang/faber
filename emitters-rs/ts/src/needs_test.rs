use super::*;
use radix_hir::HirModule;
use radix_lexer::Interner;

fn empty_program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn ignores_latent_type_table_carriers() {
    let hir = empty_program();
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let rank0 = types.rank0_shape();
    types.tensor_with_shape(element, rank0);
    types.sparsa_with_shape(element, rank0);
    types.intervallum(element);
    types.atomic(element);
    let _ = types.primitive(Primitive::Regex);

    let needs = collect_ts_needs(
        &TsCodegen::new(&hir, &types, &Interner::new()),
        &hir,
        FxHashSet::default(),
    );

    assert_eq!(
        needs,
        TsNeeds::default(),
        "latent types require no inline helpers"
    );
    assert!(
        !needs.contains(TsNeedsKind::IntervalHelper),
        "latent interval types must not emit helpers: {needs:?}"
    );
    assert!(
        !needs.contains(TsNeedsKind::RegexHelper),
        "latent regex types must not emit helpers: {needs:?}"
    );
}
