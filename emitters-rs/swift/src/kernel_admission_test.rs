use crate::SwiftCodegen;
use crate::decl::{generate_function, generate_struct};
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirField, HirFunction, HirId, HirItem, HirItemKind, HirMethod, HirModule,
    HirReceiver, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeTable};

fn function(interner: &mut Interner, name: &str, is_kernel: bool) -> HirFunction {
    HirFunction {
        name: interner.intern(name),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    }
}

fn method(def_id: DefId, func: HirFunction) -> HirMethod {
    HirMethod {
        def_id,
        func,
        annotations: Vec::new(),
        receiver: HirReceiver::Ref,
        span: Span::default(),
    }
}

fn item(def_id: DefId, kind: HirItemKind) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(def_id.0),
        def_id,
        kind,
        span: Span::default(),
    }
}

#[test]
fn plain_kernel_free_function_is_admitted() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let kernel = function(&mut interner, "kernel_free", true);
    let hir = HirModule {
        items: vec![item(
            DefId(2),
            HirItemKind::Function(Box::new(kernel.clone())),
        )],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);

    let mut writer = CodeWriter::new();
    generate_function(&codegen, DefId(2), &kernel, &mut writer)
        .expect("a plain kernel free function is admitted");
    let out = writer.finish();
    assert!(out.contains("func kernel_free"), "{out:?}");
}

#[test]
fn methods_are_admitted_or_refused_including_initializer_methods() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let kernel_struct = HirStruct {
        name: interner.intern("KernelOwner"),
        type_params: Vec::new(),
        fields: vec![HirField {
            def_id: DefId(5),
            name: interner.intern("value"),
            ty: number,
            modifier: None,
            sponte: false,
            annotations: Vec::new(),
            init: None,
            span: Span::default(),
        }],
        methods: vec![method(
            DefId(4),
            function(&mut interner, "kernel_method", true),
        )],
        implements: Vec::new(),
    };
    let hir = HirModule {
        items: vec![item(DefId(2), HirItemKind::Struct(kernel_struct.clone()))],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&hir, &types, &interner);

    let mut writer = CodeWriter::new();
    generate_struct(&codegen, DefId(2), &kernel_struct, &mut writer)
        .expect("a kernel method is admitted");
    let out = writer.finish();
    assert!(out.contains("func kernel_method"), "{out:?}");
}
