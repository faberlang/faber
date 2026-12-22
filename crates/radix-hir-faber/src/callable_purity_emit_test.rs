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
            TokenKind::Functio => "fn",
            TokenKind::Captura => "capture",
            TokenKind::Purus => "pure",
            TokenKind::Immutata => "readonly",
            TokenKind::Generis => "static",
            TokenKind::Fixum => "fixum",
            TokenKind::Magnitudo => "magnitudo",
            _ => panic!("unexpected keyword: {kind:?}"),
        }
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        match kind {
            TypeBindingKind::ParamSigned => "signed",
            TypeBindingKind::Primitive(Primitive::Int) => "signed",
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
        is_capturing: true,
        is_pure: true,
        is_readonly: false,
        is_static: false,
    }
}

#[test]
fn function_declarations_and_interface_methods_emit_purity_modifiers() {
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
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: false,
        is_arena: false,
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
        "functio compute() pure → signed\n"
    );

    let method = HirInterfaceMethod {
        def_id: DefId(1),
        availability: Vec::new(),
        name: method_name,
        params: Vec::new(),
        ret_ty: Some(int),
        err_ty: None,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: false,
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
            .contains("functio apply() pure → signed"),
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
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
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
        "implendum Mensuratum {\n    fixum magnitudo N\n\n    functio lege() → signed\n}\n"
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
    assert_eq!(writer.finish(), "fn () capture pure → signed ∴ 1");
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
        "() capture pure → signed"
    );
}

#[test]
fn unqualified_function_types_remain_unqualified() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut signature = sig(int);
    signature.is_capturing = false;
    signature.is_pure = false;
    let function = types.function(signature);
    let interner = Interner::new();
    let codegen = crate::FaberCodegen::new(&types, &interner);
    assert_eq!(
        codegen.type_to_faber(function, &FxHashMap::default(), &Surface),
        "() → signed"
    );
}

#[test]
fn readonly_modifier_emits_before_capture_and_pure() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut signature = sig(int);
    signature.is_readonly = true;
    let function_ty = types.function(signature);
    let interner = Interner::new();
    let codegen = crate::FaberCodegen::new(&types, &interner);
    assert_eq!(
        codegen.type_to_faber(function_ty, &FxHashMap::default(), &Surface),
        "() readonly capture pure → signed"
    );
}

#[test]
fn interface_sizes_emit_in_order_before_methods_with_localized_keywords() {
    struct English;
    impl KeywordSurface for English {
        fn keyword(&self, kind: TokenKind) -> &str {
            match kind {
                TokenKind::Magnitudo => "size",
                TokenKind::Fixum => "const",
                _ => panic!("unexpected keyword: {kind:?}"),
            }
        }
        fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
            match id {
                radix_lexer::KeywordId::Implendum => "interface",
                radix_lexer::KeywordId::Fixum => "const",
                radix_lexer::KeywordId::Functio => "fn",
                _ => panic!("unexpected contextual keyword: {id:?}"),
            }
        }
        fn type_surface(&self, _: TypeBindingKind) -> &str {
            panic!("unexpected type")
        }
    }
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let name = interner.intern("Shape");
    let width = interner.intern("Width");
    let height = interner.intern("Height");
    let method = interner.intern("draw");
    let interface = HirInterface {
        name,
        type_params: vec![],
        sizes: vec![
            radix_hir::HirInterfaceSize {
                def_id: DefId(2),
                annotations: vec![],
                name: width,
                span: Span::new(0, 0),
            },
            radix_hir::HirInterfaceSize {
                def_id: DefId(3),
                annotations: vec![],
                name: height,
                span: Span::new(0, 0),
            },
        ],
        methods: vec![HirInterfaceMethod {
            def_id: DefId(1),
            availability: vec![],
            name: method,
            params: vec![],
            ret_ty: None,
            err_ty: None,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            span: Span::new(0, 0),
        }],
    };
    let codegen = crate::FaberCodegen::new(&types, &interner);
    struct Reader(bool);
    impl radix_lexer::KeywordPack for Reader {
        fn pack_id(&self) -> &'static str {
            if self.0 { "en" } else { "la" }
        }
        fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
            None
        }
        fn keyword_latin_key(&self, text: &str) -> Option<&str> {
            if !self.0 {
                return None;
            }
            match text {
                "interface" => Some("implendum"),
                "const" => Some("fixum"),
                "size" => Some("magnitudo"),
                "fn" => Some("functio"),
                _ => None,
            }
        }
        fn type_latin_key(&self, _: &str) -> Option<&str> {
            None
        }
        fn type_surfaces(&self) -> Vec<(String, String)> {
            Vec::new()
        }
        fn keyword_suggestion(&self, _: &str) -> Option<String> {
            None
        }
    }
    let mut writer = CodeWriter::new();
    codegen.generate_interface(&interface, &FxHashMap::default(), &English, &mut writer);
    let english = writer.finish();
    assert_eq!(
        english,
        "interface Shape {\n    const size Width\n    const size Height\n\n    fn draw()\n}\n"
    );
    let mut writer = CodeWriter::new();
    codegen.generate_interface(&interface, &FxHashMap::default(), &Surface, &mut writer);
    let latin = writer.finish();
    assert_eq!(
        latin,
        "implendum Shape {\n    fixum magnitudo Width\n    fixum magnitudo Height\n\n    functio draw()\n}\n"
    );
    for (source, english) in [(&english, true), (&latin, false)] {
        let parsed =
            radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &Reader(english)));
        assert!(parsed.success(), "{source}: {:?}", parsed.errors);
        let radix_syntax::StmtKind::Interface(interface) =
            &parsed.program.as_ref().unwrap().statements[0].kind
        else {
            panic!("expected interface");
        };
        assert_eq!(interface.sizes.len(), 2);
        assert_eq!(
            parsed.interner.resolve(interface.sizes[0].name.name),
            "Width"
        );
        assert_eq!(
            parsed.interner.resolve(interface.sizes[1].name.name),
            "Height"
        );
        assert_eq!(interface.methods.len(), 1);
    }
}

#[test]
fn emits_static_modifier_in_canonical_order_on_functions_methods_and_types() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let function_name = interner.intern("decode");
    let method_name = interner.intern("step");
    let contract_name = interner.intern("Stepper");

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
        is_capturing: false,
        is_pure: true,
        is_readonly: true,
        is_static: true,
        is_arena: false,
        is_kernel: false,
        field_walk_instance: false,
        field_walk_template: false,
        test: None,
    };
    let mut signature = sig(int);
    signature.is_readonly = true;
    signature.is_capturing = true;
    signature.is_pure = true;
    signature.is_static = true;
    let func_ty = types.function(signature);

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
        "functio decode() readonly pure static → signed\n"
    );

    assert_eq!(
        codegen.type_to_faber(func_ty, &FxHashMap::default(), &Surface),
        "() readonly capture pure static → signed"
    );

    let interface = HirInterface {
        name: contract_name,
        type_params: Vec::new(),
        sizes: Vec::new(),
        methods: vec![HirInterfaceMethod {
            def_id: DefId(1),
            availability: Vec::new(),
            name: method_name,
            params: Vec::new(),
            ret_ty: Some(int),
            err_ty: None,
            posture: radix_syntax::CallablePosture::SyncFinite,
            is_capturing: false,
            is_pure: true,
            is_readonly: false,
            is_static: true,
            span: Span::new(0, 0),
        }],
    };
    let mut iface_writer = CodeWriter::new();
    codegen.generate_interface(
        &interface,
        &FxHashMap::default(),
        &Surface,
        &mut iface_writer,
    );
    assert_eq!(
        iface_writer.finish(),
        "implendum Stepper {\n    functio step() pure static → signed\n}\n"
    );
}

#[test]
fn function_declaration_emits_arena_after_purity_modifiers() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let mut interner = Interner::new();
    let function_name = interner.intern("scratch");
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
        is_capturing: false,
        is_pure: true,
        is_readonly: false,
        is_static: false,
        is_arena: true,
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
    assert_eq!(writer.finish(), "functio scratch() pure arena → signed\n");
}
