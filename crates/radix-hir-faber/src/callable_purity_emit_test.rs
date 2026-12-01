use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirId, HirInterface, HirInterfaceMethod,
    HirInterfaceSize,
};
use radix_lexer::{Interner, Span, TokenKind};
use radix_types::{FuncSig, Primitive, TypeTable};

struct Surface;

impl KeywordSurface for Surface {
    fn keyword(&self, kind: TokenKind) -> &str {
        match kind {
            TokenKind::Liber => "free",
            TokenKind::Purus => "pure",
            TokenKind::Immutata => "readonly",
            TokenKind::Fixum => "fixum",
            TokenKind::Magnitudo => "magnitudo",
            _ => panic!("unexpected keyword: {kind:?}"),
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::Primitive(Primitive::Int) => "int",
            _ => panic!("unexpected type: {kind:?}"),
        }
    }
}

fn sig(ret: radix_types::TypeId) -> FuncSig {
    FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret,
        err: None,
        is_async: false,
        is_generator: false,
        is_free: true,
        is_pure: true,
        is_readonly: false,
    }
}

#[test]
fn function_declarations_and_interface_methods_emit_both_purity_modifiers() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let function_name = interner.intern("compute");
    let contract_name = interner.intern("Operations");
    let method_name = interner.intern("apply");
    let function = HirFunction {
        name: function_name,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(int),
        err_ty: None,
        body: None,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_free: true,
        is_pure: true,
        is_readonly: false,
        is_kernel: false,
        field_walk_instance: false,
        field_walk_template: false,
        test: None,
    };
    let codegen = crate::FaberCodegen::new(&types, &interner);
    let mut function_writer = CodeWriter::new();
    codegen.generate_function(
        &function,
        &[],
        None,
        &FxHashMap::default(),
        &Surface,
        &mut function_writer,
    );
    assert_eq!(
        function_writer.finish(),
        "functio compute() free pure → int\n"
    );

    let method = HirInterfaceMethod {
        def_id: DefId(1),
        availability: Vec::new(),
        name: method_name,
        params: Vec::new(),
        ret_ty: Some(int),
        err_ty: None,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_free: true,
        is_pure: true,
        is_readonly: false,
        span: Span::new(0, 0),
    };
    let interface = HirInterface {
        sizes: Vec::new(),
        name: contract_name,
        type_params: Vec::new(),
        methods: vec![method],
    };
    let mut interface_writer = CodeWriter::new();
    codegen.generate_interface(
        &interface,
        &FxHashMap::default(),
        &Surface,
        &mut interface_writer,
    );
    assert!(
        interface_writer
            .finish()
            .contains("functio apply() free pure → int"),
        "interface methods retain their localized callable modifiers"
    );
}

#[test]
fn interface_emits_associated_size_rows_bodyless() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let contract_name = interner.intern("Mensuratum");
    let size_name = interner.intern("N");
    let method_name = interner.intern("lege");
    let method = HirInterfaceMethod {
        def_id: DefId(1),
        availability: Vec::new(),
        name: method_name,
        params: Vec::new(),
        ret_ty: Some(int),
        err_ty: None,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_free: false,
        is_pure: false,
        is_readonly: false,
        span: Span::new(0, 0),
    };
    let interface = HirInterface {
        sizes: vec![HirInterfaceSize {
            def_id: DefId(42),
            annotations: Vec::new(),
            name: size_name,
            span: Span::new(0, 0),
        }],
        name: contract_name,
        type_params: Vec::new(),
        methods: vec![method],
    };
    let codegen = crate::FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.generate_interface(&interface, &FxHashMap::default(), &Surface, &mut writer);
    assert_eq!(
        writer.finish(),
        "implendum Mensuratum {\n    fixum magnitudo N\n    functio lege() → int\n}\n"
    );
}

#[test]
fn closure_emits_purity_from_its_function_signature() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let signature = types.function(sig(int));
    let interner = Interner::new();
    let closure = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Closure(
            Vec::new(),
            Some(int),
            None,
            Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
                ty: Some(int),
                span: Span::new(0, 0),
            }),
        ),
        ty: Some(signature),
        span: Span::new(0, 0),
    };
    let codegen = crate::FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.write_expr(&closure, &FxHashMap::default(), &Surface, &mut writer);
    assert_eq!(writer.finish(), "() free pure → int ∴ 1");
}

#[test]
fn function_types_emit_purity_before_the_return_arrow() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let function = types.function(sig(int));
    let interner = Interner::new();
    let codegen = crate::FaberCodegen::new(&types, &interner);
    assert_eq!(
        codegen.type_to_faber(function, &FxHashMap::default(), &Surface),
        "() free pure → int"
    );
}

#[test]
fn unqualified_function_types_remain_unqualified() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut signature = sig(int);
    signature.is_free = false;
    signature.is_pure = false;
    let function = types.function(signature);
    let interner = Interner::new();
    let codegen = crate::FaberCodegen::new(&types, &interner);
    assert_eq!(
        codegen.type_to_faber(function, &FxHashMap::default(), &Surface),
        "() → int"
    );
}

#[test]
fn readonly_modifier_emits_before_free_and_pure() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let function_name = interner.intern("compute");
    let function = HirFunction {
        name: function_name,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(int),
        err_ty: None,
        body: None,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_free: true,
        is_pure: true,
        is_readonly: true,
        is_kernel: false,
        field_walk_instance: false,
        field_walk_template: false,
        test: None,
    };
    let codegen = crate::FaberCodegen::new(&types, &interner);
    let mut writer = CodeWriter::new();
    codegen.generate_function(
        &function,
        &[],
        None,
        &FxHashMap::default(),
        &Surface,
        &mut writer,
    );
    assert_eq!(
        writer.finish(),
        "functio compute() readonly free pure → int\n"
    );
}
