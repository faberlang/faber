//! Value-side `b ← copy c` on the Swift target: a genus value (bare or applied
//! generic) is rebuilt as a fresh instance, list/map/set values are Swift value
//! types, and unmarked assignment shares.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLocal, HirModule, HirParam, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, SemanticMutability, Type, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    }
}

/// One local `HirStatement` for the declaration-form fixtures.
fn decl_local(
    interner: &mut Interner,
    id: u32,
    def: u32,
    name: &str,
    ty: radix_types::TypeId,
    init: Option<HirExpression>,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def),
            name: interner.intern(name),
            ty: Some(ty),
            init,
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::new(0, 1),
    }
}

fn emit_collection_binding(
    types: &TypeTable,
    source_ty: radix_types::TypeId,
    target_ty: radix_types::TypeId,
    init: HirExpression,
    target_mutable: bool,
) -> String {
    let mut interner = Interner::new();
    let span = Span::new(0, 1);
    let source = decl_local(&mut interner, 1, 1, "a", source_ty, None);
    let target = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(2),
            name: interner.intern("b"),
            ty: Some(target_ty),
            init: Some(init),
            mutable: target_mutable,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![source, target], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(&hir, types, &interner)
        .generate(&hir, types, &interner)
        .expect("Swift emits the collection binding")
        .code
}

/// Swift text of `func mutate(c: param_ty) -> ret_ty { }` with the genus
/// `Holder` (`DefId` 9, no fields) declared. Shared by the parameter entry-copy
/// tests; the caller supplies the HIR type recorded for `c` and the return.
fn emit_param_function(
    param_ty: radix_types::TypeId,
    ret_ty: radix_types::TypeId,
    types: &TypeTable,
) -> String {
    let mut interner = Interner::new();
    let span = Span::new(0, 1);
    let holder = HirStruct {
        name: interner.intern("Holder"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let func = HirFunction {
        name: interner.intern("mutate"),
        type_params: vec![],
        params: vec![HirParam {
            def_id: DefId(1),
            name: interner.intern("c"),
            ty: param_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(HirBlock {
            discipline: Default::default(),
            statements: vec![],
            expr: None,
            span,
            breakable: None,
            end: None,
        }),
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(10),
                def_id: DefId(9),
                kind: HirItemKind::Struct(holder),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(11),
                def_id: DefId(2),
                kind: HirItemKind::Function(Box::new(func)),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(&hir, types, &interner)
        .generate(&hir, types, &interner)
        .expect("Swift emits the function")
        .code
}

/// Negative coverage: only `copy`/`own` over a genus (bare or applied) gets
/// the `var p_c = <copy>` entry prologue. A borrowed parameter (`Holder` or
/// `Ref(Immutable, Holder)`) shares the caller's instance. A `copy` over a
/// Swift value collection (`list<int>`) takes no genus rebuild; it gets the
/// writable `var p_c = p_c` carrier that a mutating body needs (BUG-25).
#[test]
fn borrowed_genus_param_emits_no_entry_copy() {
    let mut types = TypeTable::new();
    let genus = types.intern(Type::Struct(DefId(9)));

    let borrowed = emit_param_function(genus, genus, &types);
    assert!(borrowed.contains("func "), "{borrowed}");
    assert!(!borrowed.contains("var p_c = "), "{borrowed}");
    assert!(!borrowed.contains("return Holder("), "{borrowed}");

    let immutable = types.intern(Type::Ref(SemanticMutability::Immutable, genus));
    let immutable_out = emit_param_function(immutable, genus, &types);
    assert!(immutable_out.contains("func "), "{immutable_out}");
    assert!(!immutable_out.contains("var p_c = "), "{immutable_out}");
    assert!(!immutable_out.contains("return Holder("), "{immutable_out}");

    let number = types.intern(Type::Primitive(Primitive::Int));
    let list = types.array(number);
    let value = types.intern(Type::Ref(SemanticMutability::Copy, list));
    let value_out = emit_param_function(value, genus, &types);
    assert!(value_out.contains("func "), "{value_out}");
    assert!(
        value_out.contains("var p_c = p_c"),
        "a copy collection parameter takes a writable carrier: {value_out}"
    );
    assert!(
        !value_out.contains("return Holder("),
        "a copy collection parameter takes no genus rebuild: {value_out}"
    );
}

#[test]
fn immutable_collection_bind_captures_read_only_value_at_initialization() {
    let mut types = TypeTable::new();
    let number = types.intern(Type::Primitive(Primitive::Int));
    let list = types.array(number);
    let source_ty = types.intern(Type::Ref(SemanticMutability::Mutable, list));
    let target_ty = types.intern(Type::Ref(SemanticMutability::Immutable, list));
    let source = expr(3, HirExpressionKind::Path(DefId(1)), source_ty);
    let out = emit_collection_binding(&types, source_ty, target_ty, source, false);

    assert!(out.contains("let l_b: [Int] = l_a"), "{out}");
    assert!(
        !out.contains("{ get { l_a }"),
        "an immutable binding must not follow later source rebindings: {out}"
    );
    assert!(!out.contains("set {"), "{out}");
}

#[test]
fn ref_collection_local_emits_var_without_setter() {
    let mut types = TypeTable::new();
    let number = types.intern(Type::Primitive(Primitive::Int));
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_list = types.intern(Type::BoundedArray {
        element: number,
        capacity: cap,
    });
    let target_ty = types.intern(Type::Ref(SemanticMutability::Immutable, bounded_list));
    let source = expr(3, HirExpressionKind::Path(DefId(1)), bounded_list);
    let out = emit_collection_binding(&types, bounded_list, target_ty, source, true);

    assert!(out.contains("var l_b: [Int] = l_a"), "{out}");
    assert!(!out.contains("get {"), "{out}");
    assert!(!out.contains("set {"), "{out}");
}
