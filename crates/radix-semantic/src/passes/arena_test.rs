//! Semantic soundness tests for `arena` functions and `genus` methods (#518).

use std::collections::HashSet;

use radix_diagnostics::{DiagnosticArg, DiagnosticId};
use radix_hir::{
    DefId, HirBlock, HirFunction, HirItem, HirItemKind, HirMethod, HirReceiver, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{BitsWidth, NumericWidth, SemanticMutability};

use super::arena::{self, is_arena_boundary_scalar, is_arena_promotable};
use crate::locale::LocalePack;
use crate::test_support::{analyze_source_la, analyze_source_with_config};
use crate::{PassConfig, Primitive, Resolver, SemanticError, Type, TypeTable};

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = PassConfig::base();
    config.locale_pack =
        Some(LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap());
    analyze_source_with_config(source, config)
}

fn assert_ok_en(source: &str) {
    let fixture = analyze_en(source);
    let errors: Vec<_> = fixture
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

fn assert_diagnostic_en(source: &str, expected: DiagnosticId) {
    let fixture = analyze_en(source);
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .any(|d| d.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        fixture.result.diagnostics
    );
}

fn assert_diagnostic_with_arg_en(
    source: &str,
    expected: DiagnosticId,
    key: &'static str,
    value: &str,
) {
    let fixture = analyze_en(source);
    let matching: Vec<&SemanticError> = fixture
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error() && d.diagnostic_id == Some(expected))
        .collect();
    assert!(
        !matching.is_empty(),
        "expected diagnostic {expected:?}, got: {:?}",
        fixture.result.diagnostics
    );
    let expected_arg = DiagnosticArg::new(key, value);
    assert!(
        matching.iter().any(|d| d.args.contains(&expected_arg)),
        "expected {expected:?} with arg {key}={value}, got: {matching:?}"
    );
}

fn assert_diagnostic_la(source: &str, expected: DiagnosticId) {
    let fixture = analyze_source_la(source);
    assert!(
        fixture
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .any(|d| d.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        fixture.diagnostics
    );
}

fn check_synthetic_arena_return(
    build_ty: impl FnOnce(&mut TypeTable) -> crate::TypeId,
) -> Vec<SemanticError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let ret_ty = build_ty(&mut types);
    let func = HirFunction {
        name: interner.intern("f"),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
        posture: CallablePosture::default(),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: true,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    };
    let hir = radix_hir::HirModule {
        items: vec![HirItem {
            id: radix_types::HirId(1),
            def_id: DefId(10),
            annotations: Vec::new(),
            kind: HirItemKind::Function(Box::new(func)),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    arena::check(&hir, &resolver, &types, &interner)
}

#[test]
fn boundary_scalar_predicate_matches_phase_1_contract() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();

    for prim in [
        Primitive::Void,
        Primitive::Never,
        Primitive::Bool,
        Primitive::Int,
        Primitive::Signed,
        Primitive::Unsigned,
        Primitive::Float,
    ] {
        let ty = types.primitive(prim);
        assert!(
            is_arena_boundary_scalar(&types, ty),
            "{prim:?} should be scalar"
        );
    }

    for (prim, width) in [
        (Primitive::Int, NumericWidth::I8),
        (Primitive::Int, NumericWidth::I16),
        (Primitive::Int, NumericWidth::I32),
        (Primitive::Int, NumericWidth::I64),
        (Primitive::Signed, NumericWidth::SignedBits(24)),
        (Primitive::Unsigned, NumericWidth::U8),
        (Primitive::Unsigned, NumericWidth::U16),
        (Primitive::Unsigned, NumericWidth::U32),
        (Primitive::Unsigned, NumericWidth::U64),
        (Primitive::Unsigned, NumericWidth::UnsignedBits(12)),
        (Primitive::Float, NumericWidth::F16),
        (Primitive::Float, NumericWidth::BF16),
        (Primitive::Float, NumericWidth::F32),
        (Primitive::Float, NumericWidth::F64),
    ] {
        let ty = types.intern(Type::SizedNumeric(prim, width));
        assert!(
            is_arena_boundary_scalar(&types, ty),
            "{prim:?}/{width:?} should be scalar"
        );
    }

    for bits in [
        BitsWidth::B8,
        BitsWidth::B16,
        BitsWidth::B32,
        BitsWidth::B64,
        BitsWidth::Width(17),
    ] {
        let ty = types.intern(Type::Bits(bits));
        assert!(
            is_arena_boundary_scalar(&types, ty),
            "{bits:?} should be scalar"
        );
    }

    let alias_int = types.intern(Type::Alias(DefId(1), types.primitive(Primitive::Int)));
    assert!(is_arena_boundary_scalar(&types, alias_int));

    for (prim, width) in [
        (Primitive::Int, NumericWidth::SignedBits(128)),
        (Primitive::Unsigned, NumericWidth::UnsignedBits(128)),
        (Primitive::Int, NumericWidth::Inf),
        (Primitive::Decimal, NumericWidth::D64),
    ] {
        let ty = types.intern(Type::SizedNumeric(prim, width));
        assert!(
            !is_arena_boundary_scalar(&types, ty),
            "{prim:?}/{width:?} must not be scalar"
        );
    }

    let b128 = types.intern(Type::Bits(BitsWidth::Width(128)));
    assert!(!is_arena_boundary_scalar(&types, b128));

    let str_ty = types.primitive(Primitive::String);
    let instant_ty = types.primitive(Primitive::Instant);
    let decimal_ty = types.primitive(Primitive::Decimal);
    let list_ty = types.intern(Type::Array(types.primitive(Primitive::Int)));
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let complex_ty = types.intern(Type::Complex(f32_ty));
    let enum_ty = types.intern(Type::Enum(DefId(2)));
    let struct_ty = types.intern(Type::Struct(DefId(3)));
    let n4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let vec_ty = types.intern(Type::Vector(f32_ty, n4));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, n4));
    let pages_ty = types.intern(Type::Pages { count: n4 });
    let error_ty = types.intern(Type::Error);
    let param_ty = types.intern(Type::Param(interner.intern("T")));

    for non_scalar in [
        str_ty, instant_ty, decimal_ty, list_ty, complex_ty, enum_ty, struct_ty, vec_ty, tensor_ty,
        pages_ty, error_ty, param_ty,
    ] {
        assert!(!is_arena_boundary_scalar(&types, non_scalar));
    }
}

#[test]
fn promotable_predicate_classifies_structural_types() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let b8_ty = types.intern(Type::Bits(BitsWidth::B8));
    let b128_ty = types.intern(Type::Bits(BitsWidth::Width(128)));
    let i128_ty = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    ));
    let inf_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let d64_ty = types.intern(Type::SizedNumeric(Primitive::Decimal, NumericWidth::D64));
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let n4 = types.intern_index(radix_types::IndexExpr::Literal(4));
    let list_b8 = types.intern(Type::Array(b8_ty));

    for ok_ty in [
        types.primitive(Primitive::Void),
        types.primitive(Primitive::Never),
        types.primitive(Primitive::Bool),
        types.primitive(Primitive::String),
        types.primitive(Primitive::Ascii),
        types.primitive(Primitive::Bytes),
        types.primitive(Primitive::Instant),
        types.primitive(Primitive::Decimal),
        b128_ty,
        i128_ty,
        inf_ty,
        d64_ty,
        types.intern(Type::Complex(f32_ty)),
        types.intern(Type::Option(int_ty)),
        types.intern(Type::Array(int_ty)),
        types.intern(Type::Map(str_ty, int_ty)),
        types.intern(Type::Ledger(str_ty, int_ty)),
        types.intern(Type::Set(int_ty)),
        types.intern(Type::Tuple(vec![int_ty, str_ty])),
        types.intern(Type::Vector(f32_ty, n4)),
        types.intern(Type::Matrix(f32_ty, n4)),
        types.intern(Type::Tensor(f32_ty, n4)),
        types.intern(Type::Pages { count: n4 }),
        types.intern(Type::BoundedString { capacity: n4 }),
        types.intern(Type::BoundedAscii { capacity: n4 }),
        types.intern(Type::BoundedBytes { capacity: n4 }),
        list_b8,
    ] {
        assert!(
            is_arena_promotable(&types, ok_ty, &mut HashSet::new()),
            "{:?} should be promotable",
            types.get(ok_ty)
        );
    }

    let func_ty = types.intern(Type::Func(radix_types::FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let byte_view = types.intern(Type::Ref(SemanticMutability::Immutable, list_b8));
    for bad_ty in [
        func_ty,
        types.intern(Type::Interface(DefId(5))),
        types.primitive(Primitive::Unknown),
        types.primitive(Primitive::Value),
        types.primitive(Primitive::Json),
        types.primitive(Primitive::Regex),
        types.primitive(Primitive::Match),
        types.intern(Type::Rational),
        types.intern(Type::Cursor(int_ty)),
        types.intern(Type::AsyncCursor(int_ty, str_ty)),
        types.intern(Type::Promise(int_ty)),
        types.intern(Type::PromiseFailable(int_ty, str_ty)),
        types.intern(Type::Param(interner.intern("T"))),
        types.intern(Type::Error),
        byte_view,
    ] {
        assert!(
            !is_arena_promotable(&types, bad_ty, &mut HashSet::new()),
            "{:?} must not be promotable",
            types.get(bad_ty)
        );
    }
}

#[test]
fn arena_accepts_scalars_aggregates_recursive_types_and_local_closures() {
    assert_ok_en(
        r#"
union ParseFault {
    BadSyntax { string msg }
}

class Node {
    let signed value
    let Node ∪ none next
}

fn plain_helper(signed x) → signed {
    return x + 1
}

fn scalar_int(mut signed x) arena → signed {
    x ← plain_helper(x)
    return x
}

fn scalar_bool(bool b) arena → bool {
    return ¬b
}

fn scalar_float(f64 x) arena → f64 {
    return x + 1.0
}

fn scalar_bits(b32 x) arena → b32 {
    return x
}

fn scalar_void() arena → void {
    pass
}

fn opt_int(signed x) arena → signed ∪ none {
    if x ≻ 0 {
        return x
    }
    return null
}

fn make_decimal(d64 x) arena → d64 {
    return x
}

fn make_complex(cf64 z) arena → cf64 {
    return z
}

fn make_enum() arena → ParseFault {
    return variant BadSyntax { msg ← "oops" }
}

fn make_vector(vector<f32, [4]> v) arena → vector<f32, [4]> {
    return v
}

fn make_matrix(matrix<f32, [2, 2]> m) arena → matrix<f32, [2, 2]> {
    return m
}

fn make_map(signed n) arena → map<string, signed> {
    mut map<string, signed> m ← {}
    m["n"] ← n
    return m
}

fn make_node(signed v) arena → Node {
    return Node { value ← v, next ← null }
}

fn make_pages(pages[1] p) arena → pages[1] {
    return p
}

fn make_inf(inf n) arena → inf {
    return n
}

fn make_tensor(tensor<f32, [4]> t) arena → tensor<f32, [4]> {
    return t
}

fn local_mut_and_closure(signed bias) arena → signed {
    mut list<signed> xs ← [1, 2, 3]
    xs.append(4)
    let _ f ← fn (signed v) capture → signed {
        return v + bias
    }
    return f(xs[0])
}

fn pure_arena_fn(signed x) pure arena → signed {
    return x * 2
}

fn readonly_arena_fn(list<signed> xs) readonly arena → signed {
    return xs.length()
}

fn failable_arena(signed x) arena → signed ⇥ ParseFault {
    if x ≺ 0 {
        throw variant BadSyntax { msg ← "neg" }
    }
    return x
}

fn non_capturing_param(signed x, (signed) → signed f) arena → signed {
    return f(x)
}

fn pure_capturing_param(signed x, (signed) capture pure → signed f) arena → signed {
    return f(x)
}

class Point {
    let signed x
    let signed y

    fn sum() arena → signed {
        return self.x + self.y
    }
}
"#,
    );
}

#[test]
fn arena_rejects_mut_non_scalar_param_and_mut_receiver() {
    assert_diagnostic_en(
        r#"
fn mutate_list(mut list<signed> xs) arena → signed {
    xs.append(1)
    return xs.length()
}
"#,
        DiagnosticId::ArenaMutNonScalarParam,
    );

    assert_diagnostic_en(
        r#"
class Counter {
    mut signed n

    fn bump() arena → void {
        self.n ← self.n + 1
    }
}
"#,
        DiagnosticId::ArenaMutReceiverForbidden,
    );

    // Explicit HirReceiver::MutRef must also be rejected even without body writes.
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let resolver = Resolver::new();
    let int_ty = types.primitive(Primitive::Int);
    let method = HirMethod {
        def_id: DefId(21),
        func: HirFunction {
            name: interner.intern("read"),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(int_ty),
            err_ty: None,
            body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
            posture: CallablePosture::default(),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: true,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        },
        annotations: Vec::new(),
        receiver: HirReceiver::MutRef,
        span: Span::default(),
    };
    let hir = radix_hir::HirModule {
        items: vec![HirItem {
            id: radix_types::HirId(1),
            def_id: DefId(20),
            annotations: Vec::new(),
            kind: HirItemKind::Struct(HirStruct {
                name: interner.intern("Box"),
                type_params: Vec::new(),
                fields: Vec::new(),
                methods: vec![method],
                implements: Vec::new(),
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let diags = arena::check(&hir, &resolver, &types, &interner);
    assert!(
        diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaMutReceiverForbidden)),
        "expected ArenaMutReceiverForbidden, got: {diags:?}"
    );
}

#[test]
fn arena_rejects_forbidden_input_types_transitively() {
    // Non-pure capturing closure parameter.
    assert_diagnostic_en(
        r#"
fn with_capture((signed) capture → signed f) arena → signed {
    return f(1)
}
"#,
        DiagnosticId::ArenaInputTypeForbidden,
    );

    // Non-pure capturing closure nested in a struct parameter.
    assert_diagnostic_en(
        r#"
class Holder {
    let (signed) capture → signed cb
}

fn with_holder(Holder h) arena → signed {
    return 1
}
"#,
        DiagnosticId::ArenaInputTypeForbidden,
    );

    // Non-pure capturing closure nested in a genus receiver field.
    assert_diagnostic_en(
        r#"
class Service {
    let (signed) capture → signed hook

    fn run() arena → signed {
        return 1
    }
}
"#,
        DiagnosticId::ArenaInputTypeForbidden,
    );

    // Interface parameter.
    assert_diagnostic_en(
        r#"
interface Drawable {
    fn draw() → void
}

fn with_iface(Drawable d) arena → void {
    pass
}
"#,
        DiagnosticId::ArenaInputTypeForbidden,
    );

    // value / unknown parameter.
    assert_diagnostic_en(
        r#"
fn with_value(value v) arena → signed {
    return 1
}
"#,
        DiagnosticId::ArenaInputTypeForbidden,
    );

    // sermo parameter (Latin).
    assert_diagnostic_la(
        r#"
functio cum_sermone(sermo s) arena → signatus {
    redde 1
}
"#,
        DiagnosticId::ArenaInputTypeForbidden,
    );
}

#[test]
fn arena_rejects_non_promotable_return_and_error_types() {
    // Direct closure return.
    assert_diagnostic_en(
        r#"
fn ret_closure() arena → (signed) → signed {
    return fn (signed x) → signed { return x }
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Closure nested inside returned struct.
    assert_diagnostic_en(
        r#"
class WrappedFn {
    let (signed) → signed cb
}

fn ret_struct_with_fn() arena → WrappedFn {
    return WrappedFn { cb ← fn (signed x) → signed { return x } }
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Closure nested inside returned list.
    assert_diagnostic_en(
        r#"
fn ret_list_of_fn() arena → list<(signed) → signed> {
    return []
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Closure nested inside returned map.
    assert_diagnostic_en(
        r#"
fn ret_map_of_fn() arena → map<string, (signed) → signed> {
    return {}
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Non-promotable error channel.
    assert_diagnostic_en(
        r#"
fn bad_err() arena → signed ⇥ (signed) → signed {
    return 1
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Interface, value, regex, rational returns.
    assert_diagnostic_en(
        r#"
interface Item {
    fn id() → signed
}

fn ret_iface(Item x) arena → Item {
    return x
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    assert_diagnostic_en(
        r#"
fn ret_value(value x) arena → value {
    return x
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    assert_diagnostic_en(
        r#"
fn ret_regex(regex r) arena → regex {
    return r
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    assert_diagnostic_en(
        r#"
fn ret_rational(rational q) arena → rational {
    return q
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Synthetic checks for internal-only `match` and `ref list<b8>` (ByteView) returns.
    let match_diags = check_synthetic_arena_return(|types| types.primitive(Primitive::Match));
    assert!(
        match_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaExitTypeNotPromotable)),
        "expected ArenaExitTypeNotPromotable for Match, got: {match_diags:?}"
    );

    let byte_view_diags = check_synthetic_arena_return(|types| {
        let b8 = types.intern(Type::Bits(BitsWidth::B8));
        let list_b8 = types.intern(Type::Array(b8));
        types.intern(Type::Ref(SemanticMutability::Immutable, list_b8))
    });
    assert!(
        byte_view_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaExitTypeNotPromotable)),
        "expected ArenaExitTypeNotPromotable for ByteView, got: {byte_view_diags:?}"
    );
}

#[test]
fn arena_rejects_forbidden_postures_and_generics() {
    assert_diagnostic_with_arg_en(
        r#"
fn f() static arena → signed {
    return 1
}
"#,
        DiagnosticId::ArenaPostureForbidden,
        "modifier",
        "static",
    );

    assert_diagnostic_with_arg_en(
        r#"
fn f() arena async → signed {
    return 1
}
"#,
        DiagnosticId::ArenaPostureForbidden,
        "modifier",
        "async",
    );

    assert_diagnostic_with_arg_en(
        r#"
fn f() arena generator → signed {
    yield 1
}
"#,
        DiagnosticId::ArenaPostureForbidden,
        "modifier",
        "generator",
    );

    // External / bodyless arena function.
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let resolver = Resolver::new();
    let func = HirFunction {
        name: interner.intern("ext"),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(types.primitive(Primitive::Int)),
        err_ty: None,
        body: None,
        posture: CallablePosture::default(),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: true,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    };
    let hir = radix_hir::HirModule {
        items: vec![HirItem {
            id: radix_types::HirId(1),
            def_id: DefId(30),
            annotations: Vec::new(),
            kind: HirItemKind::Function(Box::new(func)),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let diags = arena::check(&hir, &resolver, &types, &interner);
    assert!(
        diags.iter().any(|d| {
            d.diagnostic_id == Some(DiagnosticId::ArenaPostureForbidden)
                && d.args.contains(&DiagnosticArg::new("modifier", "external"))
        }),
        "expected ArenaPostureForbidden(external), got: {diags:?}"
    );

    // Generic arena function.
    assert_diagnostic_en(
        r#"
fn identity<T>(T x) arena → T {
    return x
}
"#,
        DiagnosticId::ArenaGenericForbidden,
    );

    // Arena method on generic genus.
    assert_diagnostic_en(
        r#"
class Wrap<T> {
    let T item

    fn get() arena → signed {
        return 1
    }
}
"#,
        DiagnosticId::ArenaGenericForbidden,
    );
}

#[test]
fn arena_rejects_thread_and_do_device_in_body() {
    assert_diagnostic_en(
        r#"
fn with_thread(list<signed> xs) arena → signed {
    mut signed total ← 0
    for from xs thread lane let x {
        total ← total + x
    }
    return total
}
"#,
        DiagnosticId::ArenaThreadForbidden,
    );

    assert_diagnostic_en(
        r#"
fn with_do_device() arena → signed {
    do device {
        pass
    }
    return 1
}
"#,
        DiagnosticId::ArenaDoDeviceForbidden,
    );
}

fn check_synthetic_arena_param(
    mode: radix_hir::HirParamMode,
    build_ty: impl FnOnce(&mut TypeTable) -> crate::TypeId,
) -> Vec<SemanticError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let param_ty = build_ty(&mut types);
    let func = HirFunction {
        name: interner.intern("f"),
        type_params: Vec::new(),
        params: vec![radix_hir::HirParam {
            def_id: DefId(11),
            name: interner.intern("x"),
            ty: param_ty,
            mode,
            optional: false,
            sponte: false,
            default: None,
            span: Span::default(),
        }],
        cli_args: None,
        ret_ty: Some(types.primitive(Primitive::Void)),
        err_ty: None,
        body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
        posture: CallablePosture::default(),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: true,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    };
    let hir = radix_hir::HirModule {
        items: vec![HirItem {
            id: radix_types::HirId(1),
            def_id: DefId(10),
            annotations: Vec::new(),
            kind: HirItemKind::Function(Box::new(func)),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    arena::check(&hir, &resolver, &types, &interner)
}

#[test]
fn arena_rejects_own_and_from_non_scalar_params() {
    assert_diagnostic_en(
        r#"
fn take_own_list(own list<signed> xs) arena → signed {
    xs.append(1)
    return xs.length()
}
"#,
        DiagnosticId::ArenaMutNonScalarParam,
    );

    assert_diagnostic_en(
        r#"
class Bucket {
    mut list<signed> items
}

fn take_own_class(own Bucket b) arena → signed {
    return b.items.length()
}
"#,
        DiagnosticId::ArenaMutNonScalarParam,
    );

    assert_diagnostic_en(
        r#"
fn take_own_string(own string s) arena → string {
    return s
}
"#,
        DiagnosticId::ArenaMutNonScalarParam,
    );

    // Legacy `HirParamMode::From` rejects non-scalars and admits scalars.
    let from_list_diags = check_synthetic_arena_param(radix_hir::HirParamMode::From, |types| {
        let int_ty = types.primitive(Primitive::Int);
        types.intern(Type::Array(int_ty))
    });
    assert!(
        from_list_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaMutNonScalarParam)),
        "expected ArenaMutNonScalarParam for From list<signed>, got: {from_list_diags:?}"
    );

    let from_int_diags = check_synthetic_arena_param(radix_hir::HirParamMode::From, |types| {
        types.primitive(Primitive::Int)
    });
    assert!(
        from_int_diags.is_empty(),
        "expected From signed to pass, got: {from_int_diags:?}"
    );

    // Mutable ref type with `Owned` param mode must still be rejected.
    let mut_ref_diags = check_synthetic_arena_param(radix_hir::HirParamMode::Owned, |types| {
        let int_ty = types.primitive(Primitive::Int);
        let list_ty = types.intern(Type::Array(int_ty));
        types.intern(Type::Ref(SemanticMutability::Mutable, list_ty))
    });
    assert!(
        mut_ref_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaMutNonScalarParam)),
        "expected ArenaMutNonScalarParam for Owned ref mut list<signed>, got: {mut_ref_diags:?}"
    );
}

#[test]
fn arena_receiver_fails_closed_on_imported_methods() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
        InterfaceStructExport, InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;

    let source = r#"
import from "./util" let util

class Holder {
    mut util.Widget w

    fn touch() arena → void {
        self.w.grow()
    }
}
"#;

    for (mutates_receiver, rejected) in [(Some(true), true), (None, true), (Some(false), false)] {
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "Widget".into(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                name: "Widget".into(),
                is_json: false,
                implements: vec![],
                params: vec![],
                fields: vec![],
                methods: vec![InterfaceMethodExport {
                    name: "grow".into(),
                    visibility: radix_syntax::MemberVisibility::Public,
                    unavailable: vec![],
                    callable: InterfaceCallable {
                        mutates_receiver,
                        type_params: vec![],
                        tensor_edge_policy_requirements: vec![],
                        params: vec![],
                        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
                        err: None,
                        is_async: false,
                        is_generator: false,
                        eligibility: None,
                        device: None,
                        is_capturing: false,
                        is_pure: false,
                        is_readonly: false,
                        is_static: false,
                    },
                }],
                annotation_contract: None,
            }),
        });
        let mut config = PassConfig::base();
        config.locale_pack = Some(
            LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
        );
        config.namespace_exports = BTreeMap::from([(
            "util".into(),
            BTreeMap::from([("Widget".into(), VisibilityTier::Public)]),
        )]);
        config.file_interfaces = BTreeMap::from([("util".into(), interface)]);

        let fixture = analyze_source_with_config(source, config);
        let has_mut_recv = fixture
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaMutReceiverForbidden));
        assert_eq!(
            has_mut_recv, rejected,
            "mutates_receiver={mutates_receiver:?}: {:?}",
            fixture.result.diagnostics
        );
        if !rejected {
            let errors: Vec<_> = fixture
                .result
                .diagnostics
                .iter()
                .filter(|d| d.is_error())
                .collect();
            assert!(
                errors.is_empty(),
                "expected no errors for mutates_receiver=Some(false), got: {errors:?}"
            );
        }
    }
}

#[test]
fn arena_receiver_fails_closed_on_aliased_self() {
    // Aliasing `self` through a tuple.
    assert_diagnostic_en(
        r#"
class Counter {
    mut signed n

    fn via_tuple() arena → void {
        let tuple<Counter, signed> pair ← tuple<Counter, signed> [self, 0]
        pair[0].n ← 1
    }
}
"#,
        DiagnosticId::ArenaMutReceiverForbidden,
    );

    // Aliasing `self` through a list.
    assert_diagnostic_en(
        r#"
class Counter {
    mut signed n

    fn via_list() arena → void {
        let list<Counter> xs ← [self]
        xs[0].n ← 1
    }
}
"#,
        DiagnosticId::ArenaMutReceiverForbidden,
    );

    // Aliasing `self` through a branch.
    assert_diagnostic_en(
        r#"
class Counter {
    mut signed n

    fn via_branch(bool flag, Counter other) arena → void {
        mut Counter target ← other
        if flag {
            target ← self
        }
        target.n ← 1
    }
}
"#,
        DiagnosticId::ArenaMutReceiverForbidden,
    );

    // Calling a local helper method that aliases `self` through a tuple.
    assert_diagnostic_en(
        r#"
class Counter {
    mut signed n

    fn sneaky() → void {
        let tuple<Counter, signed> pair ← tuple<Counter, signed> [self, 0]
        pair[0].n ← 1
    }

    fn run() arena → void {
        self.sneaky()
    }
}
"#,
        DiagnosticId::ArenaMutReceiverForbidden,
    );

    // Mutating intrinsic on a field of `self` is rejected; non-mutating intrinsic passes.
    assert_diagnostic_en(
        r#"
class Bag {
    mut list<signed> items

    fn push_one() arena → void {
        self.items.append(1)
    }
}
"#,
        DiagnosticId::ArenaMutReceiverForbidden,
    );

    assert_ok_en(
        r#"
class Bag {
    let list<signed> items
    let signed bias

    fn read_bias() → signed {
        return self.bias + 1
    }

    fn size_plus_bias() arena → signed {
        return self.items.length() + self.read_bias()
    }
}
"#,
    );
}

#[test]
fn arena_rejects_ranged_byte_views_and_mutable_refs_at_exit() {
    let mut types = TypeTable::new();
    let b8 = types.intern(Type::Bits(BitsWidth::B8));
    let ranged_b8 = types.intern(Type::RangedArray {
        element: b8,
        min: 1,
        max: Some(4),
    });
    let ranged_byte_view = types.intern(Type::Ref(SemanticMutability::Immutable, ranged_b8));
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let bytes_ty = types.primitive(Primitive::Bytes);

    // Owned ranged byte list remains promotable; borrowed immutable view is forbidden.
    assert!(is_arena_promotable(&types, ranged_b8, &mut HashSet::new()));
    assert!(!is_arena_promotable(
        &types,
        ranged_byte_view,
        &mut HashSet::new()
    ));

    // Mutable references cannot cross an arena exit boundary.
    for payload in [int_ty, str_ty, bytes_ty, ranged_b8] {
        let mut_ref = types.intern(Type::Ref(SemanticMutability::Mutable, payload));
        assert!(
            !is_arena_promotable(&types, mut_ref, &mut HashSet::new()),
            "mutable ref to {:?} must not be promotable",
            types.get(payload)
        );
    }

    let ranged_diags = check_synthetic_arena_return(|types| {
        let b8 = types.intern(Type::Bits(BitsWidth::B8));
        let ranged = types.intern(Type::RangedArray {
            element: b8,
            min: 1,
            max: Some(4),
        });
        types.intern(Type::Ref(SemanticMutability::Immutable, ranged))
    });
    assert!(
        ranged_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaExitTypeNotPromotable)),
        "expected ArenaExitTypeNotPromotable for RangedArray<b8> ref, got: {ranged_diags:?}"
    );

    let mut_ref_bytes_diags = check_synthetic_arena_return(|types| {
        let bytes = types.primitive(Primitive::Bytes);
        types.intern(Type::Ref(SemanticMutability::Mutable, bytes))
    });
    assert!(
        mut_ref_bytes_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaExitTypeNotPromotable)),
        "expected ArenaExitTypeNotPromotable for mut ref Bytes, got: {mut_ref_bytes_diags:?}"
    );
}

#[test]
fn arena_admits_concrete_generic_structs_and_enums_and_rejects_bad_args() {
    assert_ok_en(
        r#"
class Box<T> {
    let T value
}

class WrapList<T> {
    let list<T> items
}

class Swap<A, B> {
    let A first
    let B second
}

class Pair<A, B> {
    let Swap<B, A> swapped
}

class GenNode<T> {
    let T value
    let GenNode<T> ∪ none next
}

union GenResult<T> {
    Ok { T value },
    Err { string msg }
}

union GenTree<T> {
    Leaf { T value },
    Branch { list<GenTree<T>> children }
}

fn ret_box_int(Box<signed> b) arena → Box<signed> {
    return b
}

fn ret_nested_box(Box<Box<signed>> b) arena → Box<Box<signed>> {
    return b
}

fn ret_wrap_list(WrapList<signed> w) arena → WrapList<signed> {
    return w
}

fn ret_pair_swapped(Pair<signed, string> p) arena → Pair<signed, string> {
    return p
}

fn ret_gen_node(GenNode<signed> n) arena → GenNode<signed> {
    return n
}

fn ret_gen_result(GenResult<signed> r) arena → GenResult<signed> {
    return r
}

fn err_gen_result() arena → signed ⇥ GenResult<signed> {
    return 1
}

fn ret_gen_tree(GenTree<signed> t) arena → GenTree<signed> {
    return t
}
"#,
    );

    // Non-promotable type argument on generic struct return.
    assert_diagnostic_en(
        r#"
class Box<T> {
    let T value
}

fn ret_box_regex(Box<regex> b) arena → Box<regex> {
    return b
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Nested generic struct carrying a non-promotable type argument.
    assert_diagnostic_en(
        r#"
class Box<T> {
    let T value
}

fn ret_nested_box_regex(Box<Box<regex>> b) arena → Box<Box<regex>> {
    return b
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Generic struct with a hardcoded non-promotable field stays rejected.
    assert_diagnostic_en(
        r#"
class BadBox<T> {
    let T value
    let regex pat
}

fn ret_bad_box(BadBox<signed> b) arena → BadBox<signed> {
    return b
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Non-promotable type argument on recursive generic struct.
    assert_diagnostic_en(
        r#"
class GenNode<T> {
    let T value
    let GenNode<T> ∪ none next
}

fn ret_gen_node_regex(GenNode<regex> n) arena → GenNode<regex> {
    return n
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Non-promotable type argument on generic enum return and error channel.
    assert_diagnostic_en(
        r#"
union GenResult<T> {
    Ok { T value },
    Err { string msg }
}

fn ret_gen_result_regex(GenResult<regex> r) arena → GenResult<regex> {
    return r
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    assert_diagnostic_en(
        r#"
union GenResult<T> {
    Ok { T value },
    Err { string msg }
}

fn err_gen_result_regex() arena → signed ⇥ GenResult<regex> {
    return 1
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );

    // Non-promotable type argument through swapped/shadowed generic params.
    assert_diagnostic_en(
        r#"
class Swap<A, B> {
    let A first
    let B second
}

class Pair<A, B> {
    let Swap<B, A> swapped
}

fn ret_pair_regex(Pair<signed, regex> p) arena → Pair<signed, regex> {
    return p
}
"#,
        DiagnosticId::ArenaExitTypeNotPromotable,
    );
}

#[test]
fn arena_handles_synthetic_applied_uninstantiated_nonregular_and_ref_params() {
    use radix_hir::{HirField, HirTypeParam, HirTypeParamConstraint};
    use radix_syntax::{FieldModifier, GenericParamKind};
    use radix_types::AppliedArg;

    let check_generic_struct =
        |build: &dyn Fn(
            &mut Interner,
            &mut TypeTable,
            DefId,
        ) -> (Vec<HirTypeParam>, Vec<HirField>, crate::TypeId)| {
            let mut interner = Interner::new();
            let mut types = TypeTable::new();
            let resolver = Resolver::new();
            let struct_def = DefId(40);
            let (type_params, fields, ret_ty) = build(&mut interner, &mut types, struct_def);
            let struct_item = HirStruct {
                name: interner.intern("Generic"),
                type_params,
                fields,
                methods: Vec::new(),
                implements: Vec::new(),
            };
            let func = HirFunction {
                name: interner.intern("f"),
                type_params: Vec::new(),
                params: Vec::new(),
                cli_args: None,
                ret_ty: Some(ret_ty),
                err_ty: None,
                body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
                posture: CallablePosture::default(),
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: true,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
            };
            let hir = radix_hir::HirModule {
                items: vec![
                    HirItem {
                        id: radix_types::HirId(1),
                        def_id: struct_def,
                        annotations: Vec::new(),
                        kind: HirItemKind::Struct(struct_item),
                        span: Span::default(),
                    },
                    HirItem {
                        id: radix_types::HirId(2),
                        def_id: DefId(41),
                        annotations: Vec::new(),
                        kind: HirItemKind::Function(Box::new(func)),
                        span: Span::default(),
                    },
                ],
                entry: None,
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            };
            arena::check(&hir, &resolver, &types, &interner)
        };

    let make_type_param = |interner: &mut Interner, name: &str, id: u32| HirTypeParam {
        def_id: DefId(id),
        kind: GenericParamKind::Type,
        name: interner.intern(name),
        span: Span::default(),
        constraint: HirTypeParamConstraint::Any,
        default: None,
        domain: None,
    };

    let make_field = |interner: &mut Interner, name: &str, ty: crate::TypeId| HirField {
        def_id: DefId(99),
        name: interner.intern(name),
        ty,
        modifier: Some(FieldModifier::Let),
        sponte: false,
        annotations: Vec::new(),
        init: None,
        span: Span::default(),
    };

    // Uninstantiated Type::Param inside Type::Applied(Box, [T]) stays rejected.
    let uninstantiated_diags = check_generic_struct(&|interner, types, struct_def| {
        let tp = make_type_param(interner, "T", 50);
        let t_ty = types.intern(Type::Param(tp.name));
        let base = types.intern(Type::Struct(struct_def));
        let applied = types.intern(Type::Applied(base, vec![AppliedArg::Type(t_ty)]));
        (vec![tp], vec![make_field(interner, "value", t_ty)], applied)
    });
    assert!(
        uninstantiated_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaExitTypeNotPromotable)),
        "expected E1974 for uninstantiated Box<T>, got: {uninstantiated_diags:?}"
    );

    // Non-regular recursive generic `Inf<T> { value: T, next: Inf<list<T>>? }` terminates.
    let nonregular_ok_diags = check_generic_struct(&|interner, types, struct_def| {
        let tp = make_type_param(interner, "T", 51);
        let t_ty = types.intern(Type::Param(tp.name));
        let list_t = types.intern(Type::Array(t_ty));
        let base = types.intern(Type::Struct(struct_def));
        let rec = types.intern(Type::Applied(base, vec![AppliedArg::Type(list_t)]));
        let next = types.intern(Type::Option(rec));
        let int_ty = types.primitive(Primitive::Int);
        let applied = types.intern(Type::Applied(base, vec![AppliedArg::Type(int_ty)]));
        (
            vec![tp],
            vec![
                make_field(interner, "value", t_ty),
                make_field(interner, "next", next),
            ],
            applied,
        )
    });
    assert!(
        nonregular_ok_diags.is_empty(),
        "expected non-regular Inf<signed> to pass without overflowing, got: {nonregular_ok_diags:?}"
    );

    let nonregular_bad_diags = check_generic_struct(&|interner, types, struct_def| {
        let tp = make_type_param(interner, "T", 52);
        let t_ty = types.intern(Type::Param(tp.name));
        let list_t = types.intern(Type::Array(t_ty));
        let base = types.intern(Type::Struct(struct_def));
        let rec = types.intern(Type::Applied(base, vec![AppliedArg::Type(list_t)]));
        let next = types.intern(Type::Option(rec));
        let regex_ty = types.primitive(Primitive::Regex);
        let applied = types.intern(Type::Applied(base, vec![AppliedArg::Type(regex_ty)]));
        (
            vec![tp],
            vec![
                make_field(interner, "value", t_ty),
                make_field(interner, "next", next),
            ],
            applied,
        )
    });
    assert!(
        nonregular_bad_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaExitTypeNotPromotable)),
        "expected E1974 for Inf<regex>, got: {nonregular_bad_diags:?}"
    );

    // Borrowed view through generic parameter (`ref T` with `T = bytes`) stays rejected.
    let view_bytes_diags = check_generic_struct(&|interner, types, struct_def| {
        let tp = make_type_param(interner, "T", 53);
        let t_ty = types.intern(Type::Param(tp.name));
        let ref_t = types.intern(Type::Ref(SemanticMutability::Immutable, t_ty));
        let base = types.intern(Type::Struct(struct_def));
        let bytes_ty = types.primitive(Primitive::Bytes);
        let applied = types.intern(Type::Applied(base, vec![AppliedArg::Type(bytes_ty)]));
        (vec![tp], vec![make_field(interner, "view", ref_t)], applied)
    });
    assert!(
        view_bytes_diags
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ArenaExitTypeNotPromotable)),
        "expected E1974 for View<bytes>, got: {view_bytes_diags:?}"
    );

    let view_int_diags = check_generic_struct(&|interner, types, struct_def| {
        let tp = make_type_param(interner, "T", 54);
        let t_ty = types.intern(Type::Param(tp.name));
        let ref_t = types.intern(Type::Ref(SemanticMutability::Immutable, t_ty));
        let base = types.intern(Type::Struct(struct_def));
        let int_ty = types.primitive(Primitive::Int);
        let applied = types.intern(Type::Applied(base, vec![AppliedArg::Type(int_ty)]));
        (vec![tp], vec![make_field(interner, "view", ref_t)], applied)
    });
    assert!(
        view_int_diags.is_empty(),
        "expected View<signed> to pass, got: {view_int_diags:?}"
    );
}

#[test]
fn is_arena_promotable_does_not_pollute_visiting_set() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let regex_ty = types.primitive(Primitive::Regex);
    let nominal_ty = types.intern(Type::Struct(DefId(77)));
    let error_ty = types.intern(Type::Error);
    let bad_tuple_ty = types.intern(Type::Tuple(vec![int_ty, regex_ty]));

    for bad_ty in [regex_ty, nominal_ty, error_ty, bad_tuple_ty] {
        let mut visiting = HashSet::new();
        assert!(
            !is_arena_promotable(&types, bad_ty, &mut visiting),
            "first call on {:?} must return false",
            types.get(bad_ty)
        );
        assert!(
            visiting.is_empty(),
            "failed query on {:?} must not leave entries in visiting: {visiting:?}",
            types.get(bad_ty)
        );
        assert!(
            !is_arena_promotable(&types, bad_ty, &mut visiting),
            "second call on {:?} with same HashSet must still return false",
            types.get(bad_ty)
        );
    }

    // Querying a composite forbidden type must not poison subsequent queries for its children.
    let mut shared = HashSet::new();
    assert!(!is_arena_promotable(&types, bad_tuple_ty, &mut shared));
    assert!(!is_arena_promotable(&types, regex_ty, &mut shared));
    assert!(is_arena_promotable(&types, int_ty, &mut shared));
    assert!(!is_arena_promotable(&types, regex_ty, &mut shared));

    // Caller-seeded active cycle entries remain intact without retaining extra entries.
    let list_int = types.intern(Type::Array(int_ty));
    let mut active = HashSet::new();
    active.insert(list_int);
    assert!(is_arena_promotable(&types, int_ty, &mut active));
    assert!(!is_arena_promotable(&types, regex_ty, &mut active));
    assert_eq!(active, HashSet::from([list_int]));
}
