//! Alias-chain struct defaults: `collect_type_struct_defaults` must peel every
//! `Alias`/`Ref` layer before matching the target family.
//!
//! A conversion target reached through two aliases (alias of alias of struct)
//! used to stop at the second alias and silently drop the struct's
//! construction defaults from the `valor`/`json` conversion, so the runtime
//! decode missed them.

use super::*;

const RECORD: DefId = DefId(71);
const INNER_ALIAS: DefId = DefId(72);
const OUTER_ALIAS: DefId = DefId(73);

#[test]
fn defaults_survive_a_two_alias_chain() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let record = types.intern(Type::Struct(RECORD));
    let inner = types.intern(Type::Alias(INNER_ALIAS, record));
    let outer = types.intern(Type::Alias(OUTER_ALIAS, inner));

    let field = HirField {
        def_id: RECORD,
        name: Symbol(5),
        ty: numerus,
        modifier: None,
        sponte: false,
        annotations: Vec::new(),
        init: Some(HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
            ty: Some(numerus),
            span: Span::default(),
        }),
        span: Span::default(),
    };
    let mut structs: FxHashMap<DefId, Vec<&HirField>> = FxHashMap::default();
    structs.insert(RECORD, vec![&field]);

    let interner = Interner::new();
    let mut builder = FunctionBuilder::new(&types);
    builder.context = FunctionBuilderContext {
        interner: Some(&interner),
        structs: Arc::new(structs),
        ..FunctionBuilderContext::empty()
    };

    let mut seen = FxHashSet::default();
    let mut defaults = Vec::new();
    builder
        .collect_type_struct_defaults(outer, &mut seen, &mut defaults, Span::default())
        .expect("defaults lower");
    assert_eq!(
        defaults.len(),
        1,
        "the aliased struct's defaults must be collected, got {defaults:?}"
    );
    assert_eq!(defaults[0].def_id, RECORD);
    assert_eq!(defaults[0].fields.len(), 1);
    assert_eq!(defaults[0].fields[0].name, Symbol(5));

    // A single alias still collects, and the struct target itself is unchanged.
    let mut through_one_alias = Vec::new();
    builder
        .collect_type_struct_defaults(inner, &mut FxHashSet::default(), &mut through_one_alias, Span::default())
        .expect("defaults lower");
    assert_eq!(through_one_alias.len(), 1);
    assert_eq!(through_one_alias[0].def_id, RECORD);
}
