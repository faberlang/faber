use super::*;
use crate::OutputMode;
use crate::decl::{generate_enum, generate_union_carriers};
use crate::types::generate_record_type_declarations;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirEnum, HirId, HirInterface, HirItem, HirItemKind, HirModule, HirStruct, HirTypeAlias,
    HirTypeParam, HirTypeParamConstraint, HirVariant, HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_types::{
    BitsWidth, FloatPolicy, FuncSig, IndexExpr, InferVar, InstansPrecision, NumericWidth,
    ParamType, Primitive, SemanticMutability, SemanticParamMode, Type, TypeId, TypeTable,
};

fn empty_hir() -> HirModule {
    HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn make_codegen_with_items(
    items: Vec<HirItem>,
    table: TypeTable,
    interner: Interner,
    mode: OutputMode,
) -> crate::SwiftCodegen<'static> {
    let mut hir = empty_hir();
    hir.items = items;
    let hir = Box::leak(Box::new(hir));
    let table = Box::leak(Box::new(table));
    let interner = Box::leak(Box::new(interner));
    let mut codegen = crate::SwiftCodegen::new(hir, table, interner);
    codegen.set_output_mode(mode, None);
    codegen.prepare_record_type_names();
    codegen
}

fn make_codegen(
    table: TypeTable,
    interner: Interner,
    mode: OutputMode,
) -> crate::SwiftCodegen<'static> {
    make_codegen_with_items(vec![], table, interner, mode)
}

fn alias_item(id: u32, def_id: u32, name: radix_lexer::Symbol, ty: TypeId) -> HirItem {
    HirItem {
        annotations: vec![],
        id: HirId(id),
        def_id: DefId(def_id),
        kind: HirItemKind::TypeAlias(HirTypeAlias {
            name,
            type_params: vec![],
            ty,
        }),
        span: Span::default(),
    }
}

fn make_record(
    table: &mut TypeTable,
    interner: &mut Interner,
    fields: &[(&str, TypeId)],
) -> TypeId {
    let mut map = FxHashMap::default();
    for (name, ty) in fields {
        map.insert(interner.intern(name), *ty);
    }
    table.intern(Type::Record(map))
}

fn emit_records(codegen: &crate::SwiftCodegen<'_>) -> String {
    let mut writer = CodeWriter::new();
    generate_record_type_declarations(codegen, &mut writer).expect("record declarations emit");
    writer.finish()
}

fn simple_func_sig(ret: TypeId) -> FuncSig {
    FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: ret,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

#[test]
fn safe_scalars_strings_collections_and_nested_record_are_sendable() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();

    let int_ty = table.primitive(Primitive::Int);
    let i64_ty = table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let u8_ty = table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let i128_ty = table.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    ));
    let u128_ty = table.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    ));
    let f16_ty = table.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F16));
    let f32_ty = table.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let f64_ty = table.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64));
    let bool_ty = table.primitive(Primitive::Bool);
    let str_ty = table.primitive(Primitive::String);
    let ascii_ty = table.primitive(Primitive::Ascii);
    let bytes_ty = table.primitive(Primitive::Bytes);
    let instant_ty = table.primitive(Primitive::Instant);
    let none_ty = table.primitive(Primitive::None);
    let bits_ty = table.intern(Type::Bits(BitsWidth::B32));
    let cap16 = table.intern_index(IndexExpr::Literal(16));
    let cap8 = table.intern_index(IndexExpr::Literal(8));
    let dim4 = table.intern_index(IndexExpr::Literal(4));
    let step1 = table.intern_index(IndexExpr::Literal(1));
    let bstr_ty = table.intern(Type::BoundedString { capacity: cap16 });
    let bascii_ty = table.intern(Type::BoundedAscii { capacity: cap8 });
    let bbytes_ty = table.intern(Type::BoundedBytes { capacity: cap8 });
    let mod_ty = table.intern(Type::ModularWord(NumericWidth::U16));
    let sat_ty = table.intern(Type::SaturatingWord(NumericWidth::I32));
    let pfloat_ty = table.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F64,
    ));

    let nested = make_record(
        &mut table,
        &mut interner,
        &[("label", str_ty), ("value", f64_ty)],
    );
    let arr_nested = table.intern(Type::Array(nested));
    let opt_nested = table.intern(Type::Option(nested));
    let union_opt = table.intern(Type::Union(vec![str_ty, none_ty]));
    let map_ty = table.intern(Type::Map(str_ty, nested));
    let set_ty = table.intern(Type::Set(str_ty));
    let vec_ty = table.intern(Type::Vector(f32_ty, dim4));
    let sparse_ty = table.intern(Type::Sparse(f64_ty, dim4));
    let tuple_ty = table.intern(Type::Tuple(vec![int_ty, str_ty]));
    let range_ty = table.intern(Type::Range(int_ty, step1));
    let imm_ref_ty = table.intern(Type::Ref(SemanticMutability::Immutable, str_ty));
    let alias_ty = table.intern(Type::Alias(DefId(10), i64_ty));

    let summary = make_record(
        &mut table,
        &mut interner,
        &[
            ("a_int", int_ty),
            ("b_i64", i64_ty),
            ("c_u8", u8_ty),
            ("d_i128", i128_ty),
            ("e_u128", u128_ty),
            ("f_f16", f16_ty),
            ("g_f32", f32_ty),
            ("h_f64", f64_ty),
            ("i_bool", bool_ty),
            ("j_str", str_ty),
            ("k_ascii", ascii_ty),
            ("l_bytes", bytes_ty),
            ("m_instant", instant_ty),
            ("n_bits", bits_ty),
            ("o_bstr", bstr_ty),
            ("p_bascii", bascii_ty),
            ("q_bbytes", bbytes_ty),
            ("r_mod", mod_ty),
            ("s_sat", sat_ty),
            ("t_pfloat", pfloat_ty),
            ("u_nested", nested),
            ("v_nested_copy", nested),
            ("w_arr", arr_nested),
            ("x_opt", opt_nested),
            ("y_uopt", union_opt),
            ("z_map", map_ty),
            ("za_set", set_ty),
            ("zb_vec", vec_ty),
            ("zc_sparse", sparse_ty),
            ("zd_tuple", tuple_ty),
            ("ze_range", range_ty),
            ("zf_ref", imm_ref_ty),
            ("zg_alias", alias_ty),
        ],
    );

    let alias_name = interner.intern("MetricId");
    let items = vec![alias_item(1, 10, alias_name, i64_ty)];
    let codegen = make_codegen_with_items(items, table, interner, OutputMode::Library);
    assert!(record_is_sendable(&codegen, nested));
    assert!(record_is_sendable(&codegen, summary));

    let decls = emit_records(&codegen);
    assert!(
        decls.contains("public struct __FaberRecord0: Sendable {"),
        "{decls}"
    );
    assert!(
        decls.contains("public struct __FaberRecord1: Sendable {"),
        "{decls}"
    );
    assert!(decls.contains("__faber_written_order: [String]"), "{decls}");
    assert!(!decls.contains("@unchecked"), "{decls}");
    assert!(!decls.contains("nonisolated(unsafe)"), "{decls}");
    assert!(!decls.contains("@MainActor"), "{decls}");
}

#[test]
fn empty_record_and_description_collision_record_are_sendable() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let str_ty = table.primitive(Primitive::String);

    let empty = make_record(&mut table, &mut interner, &[]);
    let described = make_record(
        &mut table,
        &mut interner,
        &[("description", str_ty), ("__faber_written_order", str_ty)],
    );

    let codegen = make_codegen(table, interner, OutputMode::Library);
    assert!(record_is_sendable(&codegen, empty));
    assert!(record_is_sendable(&codegen, described));

    let decls = emit_records(&codegen);
    assert!(
        decls.contains("public struct __FaberRecord0: Sendable {"),
        "{decls}"
    );
    assert!(
        decls.contains("public struct __FaberRecord1: Sendable {"),
        "{decls}"
    );
    assert!(
        decls.contains("public var __faber_written_order_: [String] = [\"__faber_written_order\", \"description\"]"),
        "{decls}"
    );
    assert!(
        decls.contains("extension __FaberRecord1: __FaberRecordDescribable"),
        "{decls}"
    );
}

#[test]
fn unsafe_representations_prevent_unconditional_sendable() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let str_ty = table.primitive(Primitive::String);

    let class_ty = table.intern(Type::Struct(DefId(1)));
    let unresolved_enum_ty = table.intern(Type::Enum(DefId(99)));
    let unsafe_enum_ty = table.intern(Type::Enum(DefId(2)));
    let iface_ty = table.intern(Type::Interface(DefId(3)));
    let applied_ty = table.intern(Type::Applied(
        unsafe_enum_ty,
        vec![radix_types::AppliedArg::Type(int_ty)],
    ));
    let param_ty = table.intern(Type::Param(interner.intern("T")));
    let func_ty = table.intern(Type::Func(simple_func_sig(int_ty)));
    let mut_ref_ty = table.intern(Type::Ref(SemanticMutability::Mutable, int_ty));
    let unknown_ty = table.primitive(Primitive::Unknown);
    let regex_ty = table.primitive(Primitive::Regex);
    let match_ty = table.primitive(Primitive::Match);
    let json_ty = table.primitive(Primitive::Json);
    let value_ty = table.primitive(Primitive::Value);
    let inf_ty = table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let mod_inf_ty = table.intern(Type::ModularWord(NumericWidth::Inf));
    let sat_inf_ty = table.intern(Type::SaturatingWord(NumericWidth::Inf));
    let sized_inst_ty = table.intern(Type::SizedInstant(InstansPrecision::Millis));
    let dim4 = table.intern_index(IndexExpr::Literal(4));
    let matrix_ty = table.intern(Type::Matrix(int_ty, dim4));
    let tensor_ty = table.intern(Type::Tensor(int_ty, dim4));
    let cursor_ty = table.intern(Type::Cursor(int_ty));
    let unsafe_union_ty = table.intern(Type::Union(vec![int_ty, class_ty]));
    let arr_mut_ref = table.intern(Type::Array(mut_ref_ty));
    let map_closure = table.intern(Type::Map(str_ty, func_ty));
    let set_unknown = table.intern(Type::Set(unknown_ty));
    let opt_class = table.intern(Type::Option(class_ty));
    let tuple_param = table.intern(Type::Tuple(vec![int_ty, param_ty]));
    let tuple_key = table.intern(Type::Tuple(vec![int_ty, str_ty]));
    let map_tuple_key = table.intern(Type::Map(tuple_key, int_ty));
    let set_tuple_key = table.intern(Type::Set(tuple_key));

    let unsafe_cases = [
        ("class", class_ty),
        ("unresolved_enum", unresolved_enum_ty),
        ("unsafe_enum", unsafe_enum_ty),
        ("iface", iface_ty),
        ("applied", applied_ty),
        ("param", param_ty),
        ("func", func_ty),
        ("mut_ref", mut_ref_ty),
        ("unknown", unknown_ty),
        ("regex", regex_ty),
        ("match", match_ty),
        ("json", json_ty),
        ("value", value_ty),
        ("inf", inf_ty),
        ("mod_inf", mod_inf_ty),
        ("sat_inf", sat_inf_ty),
        ("sized_inst", sized_inst_ty),
        ("matrix", matrix_ty),
        ("tensor", tensor_ty),
        ("cursor", cursor_ty),
        ("unsafe_union", unsafe_union_ty),
        ("arr_mut_ref", arr_mut_ref),
        ("map_closure", map_closure),
        ("set_unknown", set_unknown),
        ("opt_class", opt_class),
        ("tuple_param", tuple_param),
        ("map_tuple_key", map_tuple_key),
        ("set_tuple_key", set_tuple_key),
    ];

    let mut records = Vec::new();
    for (label, field_ty) in unsafe_cases {
        records.push((
            label,
            make_record(&mut table, &mut interner, &[(label, field_ty)]),
        ));
    }
    let safe_rec = make_record(&mut table, &mut interner, &[("ok", int_ty)]);

    let class_name = interner.intern("RefBox");
    let enum_name = interner.intern("MixedKind");
    let safe_variant = interner.intern("Safe");
    let unsafe_variant = interner.intern("Unsafe");
    let box_field = interner.intern("box");
    let iface_name = interner.intern("Proto");
    let items = vec![
        HirItem {
            annotations: vec![],
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(HirStruct {
                name: class_name,
                type_params: vec![],
                fields: vec![],
                methods: vec![],
                implements: vec![],
            }),
            span: Span::default(),
        },
        HirItem {
            annotations: vec![],
            id: HirId(2),
            def_id: DefId(2),
            kind: HirItemKind::Enum(HirEnum {
                name: enum_name,
                type_params: vec![],
                commune_fields: vec![],
                variants: vec![
                    HirVariant {
                        def_id: DefId(21),
                        name: safe_variant,
                        fields: vec![],
                        span: Span::default(),
                    },
                    HirVariant {
                        def_id: DefId(22),
                        name: unsafe_variant,
                        fields: vec![HirVariantField {
                            name: box_field,
                            ty: class_ty,
                            span: Span::default(),
                        }],
                        span: Span::default(),
                    },
                ],
            }),
            span: Span::default(),
        },
        HirItem {
            annotations: vec![],
            id: HirId(3),
            def_id: DefId(3),
            kind: HirItemKind::Interface(HirInterface {
                name: iface_name,
                type_params: vec![],
                methods: vec![],
                sizes: vec![],
            }),
            span: Span::default(),
        },
    ];
    let codegen = make_codegen_with_items(items, table, interner, OutputMode::Application);
    assert!(record_is_sendable(&codegen, safe_rec));
    for (label, rec_ty) in records {
        assert!(
            !record_is_sendable(&codegen, rec_ty),
            "expected record containing `{label}` to be non-Sendable"
        );
    }

    // Verify emission of concrete Swift-lowerable unsafe records omits `: Sendable`
    let mut emit_interner = Interner::new();
    let mut emit_table = TypeTable::new();
    let e_int = emit_table.primitive(Primitive::Int);
    let e_str = emit_table.primitive(Primitive::String);
    let e_class = emit_table.intern(Type::Struct(DefId(1)));
    let e_mut_ref = emit_table.intern(Type::Ref(SemanticMutability::Mutable, e_int));
    let e_func = emit_table.intern(Type::Func(simple_func_sig(e_int)));
    let e_unknown = emit_table.primitive(Primitive::Unknown);
    let e_inf = emit_table.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let e_class_name = emit_interner.intern("RefBox");
    let emit_safe = make_record(&mut emit_table, &mut emit_interner, &[("ok", e_str)]);
    for (label, ty) in [
        ("class", e_class),
        ("mut_ref", e_mut_ref),
        ("func", e_func),
        ("unknown", e_unknown),
        ("inf", e_inf),
    ] {
        make_record(&mut emit_table, &mut emit_interner, &[(label, ty)]);
    }
    let emit_codegen = make_codegen_with_items(
        vec![HirItem {
            annotations: vec![],
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(HirStruct {
                name: e_class_name,
                type_params: vec![],
                fields: vec![],
                methods: vec![],
                implements: vec![],
            }),
            span: Span::default(),
        }],
        emit_table,
        emit_interner,
        OutputMode::Application,
    );
    assert!(record_is_sendable(&emit_codegen, emit_safe));
    let decls = emit_records(&emit_codegen);
    assert!(
        decls.contains("struct __FaberRecord0: Sendable {"),
        "{decls}"
    );
    assert_eq!(decls.matches(": Sendable").count(), 1, "{decls}");
    assert!(!decls.contains("@unchecked"), "{decls}");
    assert!(!decls.contains("nonisolated(unsafe)"), "{decls}");
    assert!(!decls.contains("@MainActor"), "{decls}");
}

#[test]
fn unresolved_and_unnamed_records_are_not_sendable() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let infer_ty = table.intern(Type::Infer(InferVar(0)));
    let error_ty = table.intern(Type::Error);

    let with_infer = make_record(&mut table, &mut interner, &[("x", infer_ty)]);
    let with_error = make_record(&mut table, &mut interner, &[("x", error_ty)]);
    let nested_infer = make_record(&mut table, &mut interner, &[("r", with_infer)]);
    let ok_rec = make_record(&mut table, &mut interner, &[("x", int_ty)]);

    let hir = Box::leak(Box::new(empty_hir()));
    let table_ref = Box::leak(Box::new(table));
    let interner_ref = Box::leak(Box::new(interner));
    let unprepared = crate::SwiftCodegen::new(hir, table_ref, interner_ref);
    assert!(!record_is_sendable(&unprepared, ok_rec));

    let prepared = crate::SwiftCodegen::new(hir, table_ref, interner_ref);
    prepared.prepare_record_type_names();
    assert!(!record_is_sendable(&prepared, with_infer));
    assert!(!record_is_sendable(&prepared, with_error));
    assert!(!record_is_sendable(&prepared, nested_infer));
    assert!(record_is_sendable(&prepared, ok_rec));
}

#[test]
fn cycles_terminate_safely_and_do_not_emit_sendable() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let str_ty = table.primitive(Primitive::String);

    // Self-referential alias cycle: A -> A
    let self_alias_id = TypeId(u32::try_from(table.type_count()).expect("fits u32"));
    let self_alias = table.intern(Type::Alias(DefId(100), self_alias_id));
    assert_eq!(self_alias, self_alias_id);
    let rec_self_alias = make_record(&mut table, &mut interner, &[("a", self_alias)]);

    // Mutual alias cycle: B -> C -> B
    let b_id = TypeId(u32::try_from(table.type_count()).expect("fits u32"));
    let c_id = TypeId(b_id.0 + 1);
    let b = table.intern(Type::Alias(DefId(101), c_id));
    let c = table.intern(Type::Alias(DefId(102), b_id));
    assert_eq!(b, b_id);
    assert_eq!(c, c_id);
    let rec_mutual_alias = make_record(&mut table, &mut interner, &[("b", b)]);

    // Self-referential record via Array<Self>
    let self_rec_id = TypeId(u32::try_from(table.type_count()).expect("fits u32"));
    let arr_self_id = TypeId(self_rec_id.0 + 1);
    let self_rec = make_record(
        &mut table,
        &mut interner,
        &[("value", int_ty), ("children", arr_self_id)],
    );
    let arr_self = table.intern(Type::Array(self_rec_id));
    assert_eq!(self_rec, self_rec_id);
    assert_eq!(arr_self, arr_self_id);

    // Cycle inside a map key alias must terminate without hanging
    let map_cyclic_key = table.intern(Type::Map(self_alias, str_ty));
    let rec_cyclic_key = make_record(&mut table, &mut interner, &[("m", map_cyclic_key)]);

    // Safe sibling record sharing an analyzer with cyclic checks stays Sendable
    let safe = make_record(&mut table, &mut interner, &[("ok", str_ty)]);

    let a_name = interner.intern("CycleA");
    let b_name = interner.intern("CycleB");
    let c_name = interner.intern("CycleC");
    let items = vec![
        alias_item(1, 100, a_name, self_alias),
        alias_item(2, 101, b_name, b),
        alias_item(3, 102, c_name, c),
    ];
    let codegen = make_codegen_with_items(items, table, interner, OutputMode::Library);
    let mut analyzer = SendableAnalyzer::new(&codegen);
    assert!(!analyzer.record_is_sendable(rec_self_alias));
    assert!(!analyzer.record_is_sendable(rec_mutual_alias));
    assert!(!analyzer.record_is_sendable(self_rec));
    assert!(!analyzer.record_is_sendable(rec_cyclic_key));
    assert!(analyzer.record_is_sendable(safe));

    // Verify emission of the cyclic `self_rec` (`Array<Self>`) does not emit `: Sendable`,
    // while `safe` does. (Skip synthetic unresolvable alias map key in `type_to_swift`.)
    let mut emit_interner = Interner::new();
    let mut emit_table = TypeTable::new();
    let e_int = emit_table.primitive(Primitive::Int);
    let e_str = emit_table.primitive(Primitive::String);
    let e_self_id = TypeId(u32::try_from(emit_table.type_count()).expect("fits u32"));
    let e_arr_id = TypeId(e_self_id.0 + 1);
    let e_self = make_record(
        &mut emit_table,
        &mut emit_interner,
        &[("value", e_int), ("children", e_arr_id)],
    );
    let e_arr = emit_table.intern(Type::Array(e_self_id));
    assert_eq!(e_self, e_self_id);
    assert_eq!(e_arr, e_arr_id);
    let e_safe = make_record(&mut emit_table, &mut emit_interner, &[("ok", e_str)]);
    let emit_codegen = make_codegen(emit_table, emit_interner, OutputMode::Library);
    assert!(!record_is_sendable(&emit_codegen, e_self));
    assert!(record_is_sendable(&emit_codegen, e_safe));
    let decls = emit_records(&emit_codegen);
    assert_eq!(decls.matches(": Sendable").count(), 1, "{decls}");
}

fn enum_item(
    id: u32,
    def_id: u32,
    name: radix_lexer::Symbol,
    type_params: Vec<HirTypeParam>,
    commune_fields: Vec<HirVariantField>,
    variants: Vec<HirVariant>,
) -> (HirItem, HirEnum) {
    let e = HirEnum {
        name,
        type_params,
        commune_fields,
        variants,
    };
    let item = HirItem {
        annotations: vec![],
        id: HirId(id),
        def_id: DefId(def_id),
        kind: HirItemKind::Enum(e.clone()),
        span: Span::default(),
    };
    (item, e)
}

fn vfield(name: radix_lexer::Symbol, ty: TypeId) -> HirVariantField {
    HirVariantField {
        name,
        ty,
        span: Span::default(),
    }
}

fn variant(def_id: u32, name: radix_lexer::Symbol, fields: Vec<HirVariantField>) -> HirVariant {
    HirVariant {
        def_id: DefId(def_id),
        name,
        fields,
        span: Span::default(),
    }
}

fn emit_enum(codegen: &crate::SwiftCodegen<'_>, def_id: DefId, item: &HirEnum) -> String {
    let mut writer = CodeWriter::new();
    generate_enum(codegen, item, def_id, &mut writer).expect("enum emits");
    writer.finish()
}

#[test]
fn plain_enums_and_safe_payload_enums_emit_sendable_and_preserve_conformances() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let str_ty = table.primitive(Primitive::String);
    let bool_ty = table.primitive(Primitive::Bool);

    let safe_rec = make_record(
        &mut table,
        &mut interner,
        &[("label", str_ty), ("count", int_ty)],
    );
    let safe_union = table.intern(Type::Union(vec![int_ty, str_ty]));
    let plain_ty = table.intern(Type::Enum(DefId(1)));
    let arr_plain = table.intern(Type::Array(plain_ty));
    let opt_rec = table.intern(Type::Option(safe_rec));

    let s_plain = interner.intern("Color");
    let s_red = interner.intern("Red");
    let s_green = interner.intern("Green");
    let s_event = interner.intern("Event");
    let s_id = interner.intern("id");
    let s_ping = interner.intern("Ping");
    let s_data = interner.intern("Data");
    let s_payload = interner.intern("payload");
    let s_colors = interner.intern("colors");
    let s_choice = interner.intern("choice");
    let s_ok = interner.intern("ok");
    let s_err = interner.intern("ParseFault");
    let s_bad = interner.intern("Bad");
    let s_reason = interner.intern("reason");

    let (plain_item, plain_enum) = enum_item(
        1,
        1,
        s_plain,
        vec![],
        vec![],
        vec![variant(11, s_red, vec![]), variant(12, s_green, vec![])],
    );
    let (event_item, event_enum) = enum_item(
        2,
        2,
        s_event,
        vec![],
        vec![vfield(s_id, int_ty)],
        vec![
            variant(21, s_ping, vec![vfield(s_ok, bool_ty)]),
            variant(
                22,
                s_data,
                vec![
                    vfield(s_payload, opt_rec),
                    vfield(s_colors, arr_plain),
                    vfield(s_choice, safe_union),
                ],
            ),
        ],
    );
    let (err_item, err_enum) = enum_item(
        3,
        3,
        s_err,
        vec![],
        vec![],
        vec![variant(31, s_bad, vec![vfield(s_reason, str_ty)])],
    );
    let s_tag = interner.intern("SimpleTag");
    let s_num = interner.intern("num");
    let (tag_item, tag_enum) = enum_item(
        4,
        4,
        s_tag,
        vec![],
        vec![],
        vec![variant(
            41,
            s_ping,
            vec![vfield(s_num, int_ty), vfield(s_reason, str_ty)],
        )],
    );
    let event_ty = table.intern(Type::Enum(DefId(2)));
    let wrapper_rec = make_record(&mut table, &mut interner, &[("event", event_ty)]);

    // Library mode
    let codegen = make_codegen_with_items(
        vec![
            plain_item.clone(),
            event_item.clone(),
            err_item.clone(),
            tag_item.clone(),
        ],
        table.clone(),
        interner.clone(),
        OutputMode::Library,
    );
    codegen.error_type_defs.borrow_mut().insert(DefId(3));
    assert!(enum_is_sendable(&codegen, DefId(1), &plain_enum));
    assert!(enum_is_sendable(&codegen, DefId(2), &event_enum));
    assert!(enum_is_sendable(&codegen, DefId(3), &err_enum));
    assert!(enum_is_sendable(&codegen, DefId(4), &tag_enum));
    assert!(record_is_sendable(&codegen, wrapper_rec));

    let plain_swift = emit_enum(&codegen, DefId(1), &plain_enum);
    let event_swift = emit_enum(&codegen, DefId(2), &event_enum);
    let err_swift = emit_enum(&codegen, DefId(3), &err_enum);
    let tag_swift = emit_enum(&codegen, DefId(4), &tag_enum);
    assert!(
        plain_swift.contains("public enum Color: Sendable {"),
        "{plain_swift}"
    );
    assert!(
        event_swift.contains("public enum Event: Sendable {"),
        "{event_swift}"
    );
    assert!(
        event_swift.contains("extension Event: CustomStringConvertible {"),
        "{event_swift}"
    );
    assert!(
        tag_swift.contains("public enum SimpleTag: Sendable {"),
        "{tag_swift}"
    );
    assert!(
        tag_swift.contains("extension SimpleTag: Hashable {}"),
        "{tag_swift}"
    );
    assert!(
        err_swift.contains("public enum ParseFault: Error, Sendable {"),
        "{err_swift}"
    );
    for text in [&plain_swift, &event_swift, &err_swift, &tag_swift] {
        assert!(!text.contains("@unchecked"), "{text}");
        assert!(!text.contains("nonisolated(unsafe)"), "{text}");
        assert!(!text.contains("@MainActor"), "{text}");
    }

    // PackageMember mode with library_exports keeps public visibility and Sendable inside namespace
    let mut pkg_codegen = make_codegen_with_items(
        vec![plain_item, event_item, err_item, tag_item],
        table,
        interner,
        OutputMode::PackageMember,
    );
    pkg_codegen.set_output_mode(OutputMode::PackageMember, Some("Events"));
    pkg_codegen.set_library_exports(true);
    pkg_codegen.error_type_defs.borrow_mut().insert(DefId(3));
    let pkg_plain = emit_enum(&pkg_codegen, DefId(1), &plain_enum);
    let pkg_err = emit_enum(&pkg_codegen, DefId(3), &err_enum);
    assert!(
        pkg_plain.contains("public enum Color: Sendable {"),
        "{pkg_plain}"
    );
    assert!(
        pkg_err.contains("public enum ParseFault: Error, Sendable {"),
        "{pkg_err}"
    );
    assert!(
        pkg_codegen
            .pending_extensions
            .borrow()
            .iter()
            .any(|ext| ext.contains("extension Events.Color: CustomStringConvertible")),
        "{:?}",
        pkg_codegen.pending_extensions.borrow()
    );
}

#[test]
fn mixed_commune_generic_unresolved_and_recursive_enums_stay_ineligible() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let str_ty = table.primitive(Primitive::String);
    let class_ty = table.intern(Type::Struct(DefId(1)));
    let func_ty = table.intern(Type::Func(simple_func_sig(int_ty)));
    let unresolved_enum_ty = table.intern(Type::Enum(DefId(77)));
    let t_sym = interner.intern("T");
    let param_ty = table.intern(Type::Param(t_sym));

    let s_ref = interner.intern("RefBox");
    let s_mixed = interner.intern("Mixed");
    let s_commune_bad = interner.intern("CommuneBad");
    let s_generic = interner.intern("MaybeVal");
    let s_phantom = interner.intern("Phantom");
    let s_unresolved_wrap = interner.intern("UnresolvedWrap");
    let s_self_rec = interner.intern("Expr");
    let s_arr_rec = interner.intern("Tree");
    let s_mut_a = interner.intern("MutA");
    let s_mut_b = interner.intern("MutB");
    let s_rec_cycle = interner.intern("RecCycle");
    let s_safe = interner.intern("SafeSibling");
    let s_v1 = interner.intern("Ok");
    let s_v2 = interner.intern("Bad");
    let s_f = interner.intern("val");
    let s_inner = interner.intern("inner");

    let self_rec_ty = table.intern(Type::Enum(DefId(14)));
    let arr_rec_ty = table.intern(Type::Enum(DefId(15)));
    let arr_of_rec = table.intern(Type::Array(arr_rec_ty));
    let mut_a_ty = table.intern(Type::Enum(DefId(16)));
    let mut_b_ty = table.intern(Type::Enum(DefId(17)));
    let rec_cycle_enum_ty = table.intern(Type::Enum(DefId(18)));
    let cycle_record = make_record(&mut table, &mut interner, &[("e", rec_cycle_enum_ty)]);

    let class_item = HirItem {
        annotations: vec![],
        id: HirId(1),
        def_id: DefId(1),
        kind: HirItemKind::Struct(HirStruct {
            name: s_ref,
            type_params: vec![],
            fields: vec![],
            methods: vec![],
            implements: vec![],
        }),
        span: Span::default(),
    };
    let (mixed_item, mixed_enum) = enum_item(
        10,
        10,
        s_mixed,
        vec![],
        vec![],
        vec![
            variant(101, s_v1, vec![vfield(s_f, int_ty)]),
            variant(102, s_v2, vec![vfield(s_f, class_ty)]),
        ],
    );
    let (commune_item, commune_enum) = enum_item(
        11,
        11,
        s_commune_bad,
        vec![],
        vec![vfield(s_f, func_ty)],
        vec![variant(111, s_v1, vec![vfield(s_inner, str_ty)])],
    );
    let generic_param = HirTypeParam {
        def_id: DefId(120),
        kind: radix_syntax::GenericParamKind::Type,
        name: t_sym,
        span: Span::default(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
        domain: None,
    };
    let (generic_item, generic_enum) = enum_item(
        12,
        12,
        s_generic,
        vec![generic_param.clone()],
        vec![],
        vec![variant(121, s_v1, vec![vfield(s_f, param_ty)])],
    );
    let (phantom_item, phantom_enum) = enum_item(
        19,
        19,
        s_phantom,
        vec![generic_param],
        vec![],
        vec![variant(191, s_v1, vec![vfield(s_f, int_ty)])],
    );
    let (unres_item, unres_enum) = enum_item(
        13,
        13,
        s_unresolved_wrap,
        vec![],
        vec![],
        vec![variant(131, s_v1, vec![vfield(s_f, unresolved_enum_ty)])],
    );
    let (self_rec_item, self_rec_enum) = enum_item(
        14,
        14,
        s_self_rec,
        vec![],
        vec![],
        vec![
            variant(141, s_v1, vec![vfield(s_f, int_ty)]),
            variant(142, s_v2, vec![vfield(s_inner, self_rec_ty)]),
        ],
    );
    let (arr_rec_item, arr_rec_enum) = enum_item(
        15,
        15,
        s_arr_rec,
        vec![],
        vec![],
        vec![
            variant(151, s_v1, vec![vfield(s_f, int_ty)]),
            variant(152, s_v2, vec![vfield(s_inner, arr_of_rec)]),
        ],
    );
    let (mut_a_item, mut_a_enum) = enum_item(
        16,
        16,
        s_mut_a,
        vec![],
        vec![],
        vec![variant(161, s_v1, vec![vfield(s_inner, mut_b_ty)])],
    );
    let (mut_b_item, mut_b_enum) = enum_item(
        17,
        17,
        s_mut_b,
        vec![],
        vec![],
        vec![variant(171, s_v1, vec![vfield(s_inner, mut_a_ty)])],
    );
    let (rec_cycle_item, rec_cycle_enum) = enum_item(
        18,
        18,
        s_rec_cycle,
        vec![],
        vec![],
        vec![variant(181, s_v1, vec![vfield(s_inner, cycle_record)])],
    );
    let (safe_item, safe_enum) = enum_item(
        20,
        20,
        s_safe,
        vec![],
        vec![],
        vec![variant(201, s_v1, vec![vfield(s_f, str_ty)])],
    );

    let codegen = make_codegen_with_items(
        vec![
            class_item,
            mixed_item,
            commune_item,
            generic_item,
            phantom_item,
            unres_item,
            self_rec_item,
            arr_rec_item,
            mut_a_item,
            mut_b_item,
            rec_cycle_item,
            safe_item,
        ],
        table,
        interner,
        OutputMode::Library,
    );

    let mut analyzer = SendableAnalyzer::new(&codegen);
    for (label, def_id, item) in [
        ("mixed", DefId(10), &mixed_enum),
        ("commune_bad", DefId(11), &commune_enum),
        ("generic", DefId(12), &generic_enum),
        ("phantom", DefId(19), &phantom_enum),
        ("unresolved_wrap", DefId(13), &unres_enum),
        ("self_rec", DefId(14), &self_rec_enum),
        ("arr_rec", DefId(15), &arr_rec_enum),
        ("mut_a", DefId(16), &mut_a_enum),
        ("mut_b", DefId(17), &mut_b_enum),
        ("rec_cycle", DefId(18), &rec_cycle_enum),
    ] {
        assert!(
            !analyzer.enum_is_sendable(def_id, item),
            "expected enum `{label}` to be non-Sendable"
        );
    }
    assert!(analyzer.enum_is_sendable(DefId(20), &safe_enum));
    assert!(!analyzer.record_is_sendable(cycle_record));

    // Verify emission omits `: Sendable` for unsafe/generic/recursive enums
    for (label, def_id, item) in [
        ("mixed", DefId(10), &mixed_enum),
        ("generic", DefId(12), &generic_enum),
        ("phantom", DefId(19), &phantom_enum),
        ("self_rec", DefId(14), &self_rec_enum),
    ] {
        let swift = emit_enum(&codegen, def_id, item);
        assert!(
            !swift.contains(": Sendable") && !swift.contains(", Sendable"),
            "unexpected Sendable on `{label}`:\n{swift}"
        );
        assert!(!swift.contains("@unchecked"), "{swift}");
    }
    let self_rec_swift = emit_enum(&codegen, DefId(14), &self_rec_enum);
    assert!(
        self_rec_swift.contains("indirect public enum Expr {"),
        "{self_rec_swift}"
    );
}

#[test]
fn tagged_union_carriers_emit_sendable_only_when_all_members_are_safe() {
    let mut interner = Interner::new();
    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let str_ty = table.primitive(Primitive::String);
    let bool_ty = table.primitive(Primitive::Bool);
    let class_ty = table.intern(Type::Struct(DefId(1)));
    let class_b_ty = table.intern(Type::Struct(DefId(2)));
    let iface_ty = table.intern(Type::Interface(DefId(3)));
    let unresolved_enum_ty = table.intern(Type::Enum(DefId(88)));
    let func_ty = table.intern(Type::Func(simple_func_sig(int_ty)));
    let safe_rec = make_record(&mut table, &mut interner, &[("label", str_ty)]);
    let safe_enum_ty = table.intern(Type::Enum(DefId(4)));
    let safe_members = vec![int_ty, safe_rec, safe_enum_ty];
    let nested_safe_union = table.intern(Type::Union(vec![int_ty, bool_ty]));
    let outer_safe_members = vec![str_ty, nested_safe_union];
    let unsafe_class_members = vec![int_ty, class_ty];
    let unsafe_func_members = vec![str_ty, func_ty];
    let unsafe_unres_members = vec![int_ty, unresolved_enum_ty];
    let shared_proto_members = vec![class_ty, class_b_ty];
    let _ = iface_ty;

    let s_a = interner.intern("ClassA");
    let s_b = interner.intern("ClassB");
    let s_iface = interner.intern("Proto");
    let s_safe_enum = interner.intern("Tag");
    let s_ok = interner.intern("Ok");
    let (tag_item, _) = enum_item(
        4,
        4,
        s_safe_enum,
        vec![],
        vec![],
        vec![variant(41, s_ok, vec![])],
    );
    let bound = radix_types::ContractRef {
        contract: DefId(3),
        args: vec![],
    };
    let items = vec![
        HirItem {
            annotations: vec![],
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Struct(HirStruct {
                name: s_a,
                type_params: vec![],
                fields: vec![],
                methods: vec![],
                implements: vec![bound.clone()],
            }),
            span: Span::default(),
        },
        HirItem {
            annotations: vec![],
            id: HirId(2),
            def_id: DefId(2),
            kind: HirItemKind::Struct(HirStruct {
                name: s_b,
                type_params: vec![],
                fields: vec![],
                methods: vec![],
                implements: vec![bound],
            }),
            span: Span::default(),
        },
        HirItem {
            annotations: vec![],
            id: HirId(3),
            def_id: DefId(3),
            kind: HirItemKind::Interface(HirInterface {
                name: s_iface,
                type_params: vec![],
                methods: vec![],
                sizes: vec![],
            }),
            span: Span::default(),
        },
        tag_item,
    ];
    let codegen = make_codegen_with_items(items, table, interner, OutputMode::Library);
    assert!(union_is_sendable(&codegen, &safe_members));
    assert!(union_is_sendable(&codegen, &outer_safe_members));
    assert!(!union_is_sendable(&codegen, &unsafe_class_members));
    assert!(!union_is_sendable(&codegen, &unsafe_func_members));
    assert!(!union_is_sendable(&codegen, &unsafe_unres_members));
    assert!(!union_is_sendable(&codegen, &shared_proto_members));
    // Verify `shared_proto_members` was not registered as a tagged carrier.
    assert!(codegen.union_carrier_entries().is_empty());

    // Register concrete carriers and emit them.
    let _ = codegen.union_carrier_name_for(&safe_members);
    let _ = codegen.union_carrier_name_for(&unsafe_class_members);
    let _ = codegen.union_carrier_name_for(&unsafe_func_members);
    let mut writer = CodeWriter::new();
    generate_union_carriers(&codegen, &mut writer).expect("union carriers emit");
    let decls = writer.finish();
    assert_eq!(
        decls
            .matches(": CustomStringConvertible, Sendable {")
            .count(),
        1,
        "{decls}"
    );
    assert_eq!(
        decls.matches(": CustomStringConvertible {").count(),
        2,
        "{decls}"
    );
    assert!(decls.contains("public enum __U_"), "{decls}");
    assert!(!decls.contains("@unchecked"), "{decls}");
    assert!(!decls.contains("nonisolated(unsafe)"), "{decls}");
    assert!(!decls.contains("@MainActor"), "{decls}");
}
