use super::*;
use radix_hir::{DefId, HirBlock, HirFunction, HirId, HirItem, HirItemKind, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

/// A module with one empty function returning `ret`, collected for needs.
fn needs_for_return(ret: Primitive) -> SwiftNeeds {
    let mut interner = Interner::new();
    let name = interner.intern("f");
    let types: &'static TypeTable = Box::leak(Box::new(TypeTable::new()));
    let func = HirFunction {
        name,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(types.primitive(ret)),
        err_ty: None,
        body: Some(HirBlock::simple(vec![], None, Span::new(0, 0))),
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir: &'static HirModule = Box::leak(Box::new(HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(0),
            kind: HirItemKind::Function(Box::new(func)),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let codegen = SwiftCodegen::new(hir, types, interner);
    collect_swift_needs(&codegen, hir)
}

/// The type table interns every primitive, so the regex runtime is needed
/// only where a declaration or expression actually carries the type.
#[test]
fn a_program_without_a_regex_does_not_need_the_regex_runtime() {
    assert!(!needs_for_return(Primitive::String).imports.regex_runtime);
}
