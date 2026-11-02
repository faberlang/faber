//! Declared struct defaults survive semantic wrappers during MIR conversion lowering.
//!
//! Local and imported defaults are collected once per reachable definition, including
//! definitions held in nullable fields and containers.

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

#[test]
fn json_and_valor_defaults_reach_local_and_imported_nullable_payloads() {
    const IMPORTED: DefId = DefId(81);
    const ENVELOPE: DefId = DefId(82);
    let mut types = TypeTable::new();
    let fractus = types.primitive(Primitive::Fractus);
    let nihil = types.primitive(Primitive::Nihil);
    let textus = types.primitive(Primitive::Textus);
    let json = types.primitive(Primitive::Json);
    let valor = types.primitive(Primitive::Valor);
    let local = types.intern(Type::Struct(RECORD));
    let imported = types.intern(Type::Struct(IMPORTED));
    let envelope = types.intern(Type::Struct(ENVELOPE));
    let local_union = types.intern(Type::Union(vec![local, nihil]));
    let local_alias = types.intern(Type::Alias(INNER_ALIAS, local_union));
    let imported_union = types.intern(Type::Union(vec![nihil, imported]));
    let imported_alias = types.intern(Type::Alias(OUTER_ALIAS, imported_union));
    let local_option = types.option(local);
    let imported_option = types.option(imported);
    let local_list = types.array(local_union);
    let imported_list = types.array(imported_alias);
    let local_map = types.intern(Type::Map(textus, local_option));
    let imported_map = types.intern(Type::Map(textus, imported_option));
    let initializer = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Float(0.5)),
        ty: Some(fractus),
        span: Span::default(),
    };
    let cfl = HirField {
        def_id: RECORD,
        name: Symbol(5),
        ty: fractus,
        modifier: None,
        sponte: false,
        annotations: Vec::new(),
        init: Some(initializer.clone()),
        span: Span::default(),
    };
    let fields: Vec<_> = [
        local_alias,
        imported_union,
        local_list,
        imported_list,
        local_map,
        imported_map,
    ]
    .into_iter()
    .enumerate()
    .map(|(index, ty)| HirField {
        def_id: ENVELOPE,
        name: Symbol(u32::try_from(index).expect("field index") + 10),
        ty,
        modifier: None,
        sponte: false,
        annotations: Vec::new(),
        init: None,
        span: Span::default(),
    })
    .collect();
    let structs = [(RECORD, vec![&cfl]), (ENVELOPE, fields.iter().collect())]
        .into_iter()
        .collect();
    let imported_defaults = [(IMPORTED, vec![(cfl.name, initializer)])]
        .into_iter()
        .collect();
    let interner = Interner::new();
    let mut builder = FunctionBuilder::new(&types);
    builder.context = FunctionBuilderContext {
        interner: Some(&interner),
        structs: Arc::new(structs),
        imported_struct_defaults: Arc::new(imported_defaults),
        ..FunctionBuilderContext::empty()
    };

    for source in [json, valor] {
        let defaults = builder
            .valor_genus_struct_defaults(source, envelope, Span::default())
            .expect("nullable payload defaults lower");
        assert_eq!(defaults.len(), 2, "one row per reachable default-bearing genus");
        for def_id in [RECORD, IMPORTED] {
            let row = defaults
                .iter()
                .find(|row| row.def_id == def_id)
                .expect("genus defaults");
            assert_eq!(row.fields.len(), 1);
            assert_eq!(row.fields[0].name, cfl.name);
            assert_eq!(row.fields[0].value, MirOperand::Constant(MirConstant::Float(0.5)));
        }
    }
}
