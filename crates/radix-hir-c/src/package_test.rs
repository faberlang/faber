//! Package emission: facts, exports, module-only units, and the import
//! refusals that stay named.
//!
//! Each case drives [`CCodegen`] directly the way the package assembly does
//! (facts installed by hand, arena decision passed in), so the emitter's
//! package behavior is pinned without a resolver. The whole-package path —
//! real interfaces, real units — is proven in `radix-program` and in the
//! product build test.

use crate::error::UNSUPPORTED_ISSUE;
use crate::{CCodegen, CImportedFunction, CImportedParam};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule,
    HirStatement, HirStatementKind,
};
use radix_module::codegen::Target;
use radix_module::driver::{AnalyzeRequest, Config as DriverConfig, Session, analyze_source};
use radix_types::{Primitive, SemanticParamMode, TypeId, TypeTable};

const BINDING: DefId = DefId(7);
const MEMBER: &str = "double_it";

fn member_symbol(interner: &mut radix_lexer::Interner) -> radix_lexer::Symbol {
    interner.intern(MEMBER)
}

/// A module whose entry calls `binding.double_it(21)` as a namespace member
/// call: the shape the lowerer writes for `u.double_it(21)` in an importer.
fn importing_module(interner: &mut radix_lexer::Interner) -> HirModule {
    let member = member_symbol(interner);
    let arg = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(21)),
        ty: None,
        span: radix_diagnostics::Span::new(0, 2),
    };
    let call = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::MethodCall(
            Box::new(HirExpression {
                id: HirId(0),
                kind: HirExpressionKind::Path(BINDING),
                ty: None,
                span: radix_diagnostics::Span::new(0, 1),
            }),
            member,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: arg,
                span: radix_diagnostics::Span::new(0, 2),
            }],
            None,
        ),
        ty: None,
        span: radix_diagnostics::Span::new(0, 2),
    };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(3),
                kind: HirStatementKind::Expr(call),
                span: radix_diagnostics::Span::new(0, 2),
            }],
            None,
            radix_diagnostics::Span::new(0, 2),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// A default type table plus the `TypeId` its integer primitive landed at:
/// the ids the hand-installed facts must name to agree with the table a
/// [`CCodegen::generate_package_unit`] call classifies against.
fn int_type_table() -> (TypeTable, TypeId) {
    let mut types = TypeTable::default();
    let numerus = types.intern(radix_types::Type::Primitive(Primitive::Int));
    (types, numerus)
}

/// The fact for a plain `fn double_it(int) → int` export, typed in the
/// caller's own type space.
fn plain_function_fact(numerus: TypeId) -> CImportedFunction {
    CImportedFunction {
        c_name: "f_double_it".to_owned(),
        params: vec![CImportedParam {
            ty: numerus,
            mode: SemanticParamMode::Owned,
            optional: false,
        }],
        ret: Some(numerus),
        err: None,
        is_static: false,
        unsupported_reason: None,
    }
}

fn codegen_with_fact<'a>(
    module: &'a HirModule,
    interner: &'a mut radix_lexer::Interner,
    fact: CImportedFunction,
) -> CCodegen<'a> {
    let member = member_symbol(interner);
    let mut emitter = CCodegen::new(module, interner);
    let mut facts = FxHashMap::default();
    facts.insert((BINDING, member), fact);
    emitter.set_imported_functions(facts);
    emitter
}

/// The `construct` fact of the leaf rejection `error` carries.
fn rejected_construct(error: CodegenError) -> String {
    assert!(
        error.args.iter().any(|arg| arg.name == "issue"
            && (arg.value == UNSUPPORTED_ISSUE
                || arg.value == radix_codegen_shared::not_yet_issue(UNSUPPORTED_ISSUE))),
        "rejection must carry the leaf issue: {:?}",
        error.args
    );
    error
        .args
        .iter()
        .find(|arg| arg.name == "construct")
        .map_or_else(String::new, |arg| arg.value.clone())
}

#[test]
fn an_imported_call_writes_the_extern_prototype_and_the_exported_symbol() {
    let mut interner = radix_lexer::Interner::new();
    let (types, numerus) = int_type_table();
    let module = importing_module(&mut interner);
    let mut emitter = codegen_with_fact(&module, &mut interner, plain_function_fact(numerus));
    let code = emitter
        .generate_package_unit(&module, &types, false)
        .expect("package unit")
        .code;
    assert!(code.contains("int64_t f_double_it(int64_t);\n"), "{code}");
    assert!(
        code.contains("f_double_it(INT64_C(21))"),
        "the call names the export's symbol: {code}"
    );
}

#[test]
fn an_exported_function_defines_with_external_linkage() {
    let session = Session::new(
        DriverConfig::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let analyzed = analyze_source(
        &session,
        "unit.fab",
        "fn double_it(int n) → int {\n    return n * 2\n}\n",
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let mut emitter = CCodegen::new(&analyzed.hir, &analyzed.interner);
    let mut exports = FxHashSet::default();
    exports.insert("double_it".to_owned());
    emitter.set_exported_functions(exports);
    emitter.set_module_only(true);
    let unit = emitter
        .generate_package_unit(&analyzed.hir, &analyzed.types, false)
        .expect("package unit");
    assert!(
        unit.code.contains("int64_t f_double_it(int64_t);\n"),
        "{}",
        unit.code
    );
    assert!(
        unit.code.contains("\nint64_t f_double_it(int64_t p_n) {"),
        "external linkage, no `static`: {}",
        unit.code
    );
    assert!(!unit.code.contains("int main("), "{}", unit.code);
    assert!(!unit.code.contains("faber_trap"), "{}", unit.code);
}

#[test]
fn a_private_function_stays_static_in_a_module_unit() {
    let session = Session::new(
        DriverConfig::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let analyzed = analyze_source(
        &session,
        "unit.fab",
        "fn helper(int n) → int {\n    return n\n}\n",
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let mut emitter = CCodegen::new(&analyzed.hir, &analyzed.interner);
    emitter.set_module_only(true);
    let unit = emitter
        .generate_package_unit(&analyzed.hir, &analyzed.types, false)
        .expect("package unit");
    assert!(
        unit.code
            .contains("static __attribute__((unused)) int64_t f_helper"),
        "a private function keeps internal linkage: {}",
        unit.code
    );
}

#[test]
fn an_export_annotation_is_ignorable_in_package_emission() {
    // Export markers need no C representation in either emission route. Package linkage
    // still depends on the assembly's resolved export facts, not on these annotations.
    let session = Session::new(
        DriverConfig::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let analyzed = analyze_source(
        &session,
        "unit.fab",
        "@ public\nfn double_it(int n) → int {\n    return n * 2\n}\n",
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let mut emitter = CCodegen::new(&analyzed.hir, &analyzed.interner);
    emitter.set_package_emission();
    let unit = emitter
        .generate_package_unit(&analyzed.hir, &analyzed.types, false)
        .expect("an export annotation is ignorable in package emission");
    assert!(
        unit.code.contains("int64_t f_double_it(int64_t p_n) {"),
        "{}",
        unit.code
    );
}

#[test]
fn a_private_function_sharing_an_imports_symbol_takes_a_distinct_name() {
    // A1: the importer's private `double_it` sanitizes to the same C symbol
    // the import declares (`f_double_it`). The import's symbol is reserved
    // file-scope, so the private function must take a suffixed C name —
    // otherwise its `static` definition owns the identifier and the import
    // call would run the local body.
    let session = Session::new(
        DriverConfig::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let mut analyzed = analyze_source(
        &session,
        "unit.fab",
        "fn double_it(int n) → int {\n    return n * 3\n}\n\nmain {\n    print double_it(7)\n}\n",
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let mut interner = radix_lexer::Interner::new();
    let member = member_symbol(&mut interner);
    let mut emitter = CCodegen::new(&analyzed.hir, &analyzed.interner);
    let mut facts = FxHashMap::default();
    let numerus = analyzed
        .types
        .intern(radix_types::Type::Primitive(radix_types::Primitive::Int));
    facts.insert((BINDING, member), plain_function_fact(numerus));
    emitter.set_imported_functions(facts);
    let code = emitter
        .generate_package_unit(&analyzed.hir, &analyzed.types, false)
        .expect("package unit")
        .code;
    assert!(
        code.contains("static int64_t f_double_it_1(int64_t);"),
        "the private function takes a distinct C name: {code}"
    );
    assert!(
        code.contains("f_double_it_1(INT64_C(7))"),
        "its calls follow the distinct name: {code}"
    );
    assert!(
        !code.contains(" f_double_it(") && !code.contains(" f_double_it;"),
        "no definition or prototype may claim the import's symbol: {code}"
    );
}

#[test]
fn a_package_wide_arena_forces_the_runtime_include() {
    // A3: the package-wide arena decision re-emits a unit that uses nothing
    // from the runtime with `faber_arena` in every signature; the type lives
    // in `faber.h`, so the arena forces the include.
    let session = Session::new(
        DriverConfig::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let analyzed = analyze_source(
        &session,
        "unit.fab",
        "main {\n}\n",
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let mut emitter = CCodegen::new(&analyzed.hir, &analyzed.interner);
    let without_arena = emitter
        .generate_package_unit(&analyzed.hir, &analyzed.types, false)
        .expect("package unit without the arena")
        .code;
    assert!(
        !without_arena.contains("#include \"faber.h\""),
        "a unit that uses nothing includes nothing: {without_arena}"
    );
    let with_arena = emitter
        .generate_package_unit(&analyzed.hir, &analyzed.types, true)
        .expect("package unit with the arena")
        .code;
    assert!(
        with_arena.contains("#include \"faber.h\""),
        "the forced arena threads `faber_arena` through the unit: {with_arena}"
    );
}

#[test]
fn an_imported_error_channel_refuses_by_name() {
    let mut interner = radix_lexer::Interner::new();
    let (types, numerus) = int_type_table();
    let mut fact = plain_function_fact(numerus);
    fact.err = Some(numerus);
    let module = importing_module(&mut interner);
    let mut emitter = codegen_with_fact(&module, &mut interner, fact);
    let error = emitter
        .generate_package_unit(&module, &types, false)
        .expect_err("failable imports refuse");
    assert_eq!(
        rejected_construct(error),
        "imported function with an error channel"
    );
}

#[test]
fn an_imported_optional_parameter_refuses_by_name() {
    let mut interner = radix_lexer::Interner::new();
    let (types, numerus) = int_type_table();
    let mut fact = plain_function_fact(numerus);
    fact.params[0].optional = true;
    let module = importing_module(&mut interner);
    let mut emitter = codegen_with_fact(&module, &mut interner, fact);
    let error = emitter
        .generate_package_unit(&module, &types, false)
        .expect_err("optional imports refuse");
    assert_eq!(
        rejected_construct(error),
        "imported function with an optional parameter"
    );
}

#[test]
fn an_import_marked_unsupported_refuses_with_its_own_reason() {
    let mut interner = radix_lexer::Interner::new();
    let (types, numerus) = int_type_table();
    let mut fact = plain_function_fact(numerus);
    fact.unsupported_reason = Some("imported async function");
    let module = importing_module(&mut interner);
    let mut emitter = codegen_with_fact(&module, &mut interner, fact);
    let error = emitter
        .generate_package_unit(&module, &types, false)
        .expect_err("async imports refuse");
    assert_eq!(rejected_construct(error), "imported async function");
}

#[test]
fn a_member_of_an_imported_module_that_is_not_a_function_refuses() {
    let mut interner = radix_lexer::Interner::new();
    let (types, _) = int_type_table();
    let module = importing_module(&mut interner);
    let mut emitter = CCodegen::new(&module, &interner);
    let mut bindings = FxHashSet::default();
    bindings.insert(BINDING);
    emitter.set_module_bindings(bindings);
    let error = emitter
        .generate_package_unit(&module, &types, false)
        .expect_err("non-function members refuse");
    assert_eq!(
        rejected_construct(error),
        "member of an imported module that is not a plain function"
    );
}

#[test]
fn exported_size_creator_is_refused_without_a_package_size_abi() {
    let session = Session::new(
        DriverConfig::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    let analyzed = analyze_source(
        &session,
        "unit.fab",
        "fn extent<size N>() → int { return N }\n",
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let mut emitter = CCodegen::new(&analyzed.hir, &analyzed.interner);
    let mut exports = FxHashSet::default();
    exports.insert("extent".to_owned());
    emitter.set_exported_functions(exports);
    emitter.set_module_only(true);
    let result = emitter.generate_package_unit(&analyzed.hir, &analyzed.types, false);
    let error = result.err().expect("exported creator must be refused");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "exported size creator")
    );
}
