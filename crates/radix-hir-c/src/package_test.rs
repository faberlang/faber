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
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirModule, HirStatement, HirStatementKind,
};
use radix_module::driver::{AnalyzeRequest, Config as DriverConfig, Session, analyze_source};
use radix_module::codegen::Target;
use radix_types::{Primitive, SemanticParamMode, TypeId, TypeTable};

const BINDING: DefId = DefId(7);
const MEMBER: &str = "double_it";

fn member_symbol(interner: &radix_lexer::Interner) -> radix_lexer::Symbol {
    interner.intern(MEMBER)
}

/// A module whose entry calls `binding.double_it(21)` as a namespace member
/// call: the shape the lowerer writes for `u.double_it(21)` in an importer.
fn importing_module(interner: &radix_lexer::Interner) -> HirModule {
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

/// The fact for a plain `fn double_it(int) → int` export, typed through a
/// one-entry type table the test owns.
fn plain_function_fact() -> CImportedFunction {
    CImportedFunction {
        c_name: "f_double_it".to_owned(),
        params: vec![CImportedParam {
            ty: TypeId(0),
            mode: SemanticParamMode::Owned,
            optional: false,
        }],
        ret: Some(TypeId(0)),
        err: None,
        unsupported_reason: None,
    }
}

fn int_type_table() -> TypeTable {
    let mut types = TypeTable::default();
    types.insert(
        0,
        radix_types::Type::Primitive(Primitive::IntUSize)
            .into(),
    );
    types
}

fn codegen_with_fact(
    interner: &radix_lexer::Interner,
    fact: CImportedFunction,
) -> CCodegen<'_> {
    let mut gen = CCodegen::new(&importing_module(interner), interner);
    let mut facts = FxHashMap::default();
    facts.insert((BINDING, member_symbol(interner)), fact);
    gen.set_imported_functions(facts);
    gen
}

/// The `construct` fact of the leaf rejection `error` carries.
fn rejected_construct(error: CodegenError) -> String {
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == UNSUPPORTED_ISSUE),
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
    let interner = radix_lexer::Interner::new();
    let types = int_type_table();
    let code = codegen_with_fact(&interner, plain_function_fact())
        .generate_package_unit(&importing_module(&interner), &types, false)
        .expect("package unit")
        .code;
    assert!(code.contains("int64_t f_double_it(int64_t);\n"), "{code}");
    assert!(
        code.contains("f_double_it(INT64_C(21))"),
        "the call names the export's symbol: {code}"
    );
    // No `main`: a fact-only unit is not the entry.
    assert!(!code.contains("int main("), "{code}");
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
    let mut gen = CCodegen::new(&analyzed.hir, &analyzed.interner);
    let mut exports = FxHashSet::default();
    exports.insert("double_it".to_owned());
    gen.set_exported_functions(exports);
    gen.set_module_only(true);
    let unit = gen
        .generate_package_unit(&analyzed.hir, &analyzed.types, false)
        .expect("package unit");
    assert!(unit.code.contains("int64_t f_double_it(int64_t);\n"), "{}", unit.code);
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
    let mut gen = CCodegen::new(&analyzed.hir, &analyzed.interner);
    gen.set_module_only(true);
    let unit = gen
        .generate_package_unit(&analyzed.hir, &analyzed.types, false)
        .expect("package unit");
    assert!(
        unit.code.contains("static __attribute__((unused)) int64_t f_helper"),
        "a private function keeps internal linkage: {}",
        unit.code
    );
}

#[test]
fn an_imported_error_channel_refuses_by_name() {
    let interner = radix_lexer::Interner::new();
    let types = int_type_table();
    let mut fact = plain_function_fact();
    fact.err = Some(TypeId(0));
    let error = codegen_with_fact(&interner, fact)
        .generate_package_unit(&importing_module(&interner), &types, false)
        .expect_err("failable imports refuse");
    assert_eq!(rejected_construct(error), "imported function with an error channel");
}

#[test]
fn an_imported_optional_parameter_refuses_by_name() {
    let interner = radix_lexer::Interner::new();
    let types = int_type_table();
    let mut fact = plain_function_fact();
    fact.params[0].optional = true;
    let error = codegen_with_fact(&interner, fact)
        .generate_package_unit(&importing_module(&interner), &types, false)
        .expect_err("optional imports refuse");
    assert_eq!(
        rejected_construct(error),
        "imported function with an optional parameter"
    );
}

#[test]
fn an_import_marked_unsupported_refuses_with_its_own_reason() {
    let interner = radix_lexer::Interner::new();
    let types = int_type_table();
    let mut fact = plain_function_fact();
    fact.unsupported_reason = Some("imported async function");
    let error = codegen_with_fact(&interner, fact)
        .generate_package_unit(&importing_module(&interner), &types, false)
        .expect_err("async imports refuse");
    assert_eq!(rejected_construct(error), "imported async function");
}

#[test]
fn a_member_of_an_imported_module_that_is_not_a_function_refuses() {
    let interner = radix_lexer::Interner::new();
    let types = int_type_table();
    let mut gen = CCodegen::new(&importing_module(&interner), &interner);
    let mut bindings = FxHashSet::default();
    bindings.insert(BINDING);
    gen.set_module_bindings(bindings);
    let error = gen
        .generate_package_unit(&importing_module(&interner), &types, false)
        .expect_err("non-function members refuse");
    assert_eq!(
        rejected_construct(error),
        "member of an imported module that is not a plain function"
    );
}
