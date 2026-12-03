//! Alias-binding the receiver borrows the receiver place in Rust.
//!
//! `ego` lowers to the enclosing struct definition path, so a local alias bind
//! (`mut Genus alias ← ego`) must emit a borrow of `self`: `&mut *self` for a
//! mutating method and `&*self` for a read-only one. Emitting the struct name
//! instead puts a type in value position and rustc rejects the output (E0423).

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::locale::LocalePack;

/// The corpus helper behind the imported receiver-write reject cases: a public
/// genus whose method mutates its receiver through a local alias.
const UTIL_CASE: &str = include_str!("../../../../corpus/reference/reject/callable-purity/util.fab");

const ALIAS_MUTATED_BY_CALL: &str = "class Widget {
    mut int value

    fn grow() pure → void { self.value ↑ }

    fn grow_via_alias() pure → void {
        mut Widget alias ← self
        alias.grow()
    }
}
main {}
";

fn faber_section(case: &str) -> &str {
    case.split_once("+++ faber\n")
        .expect("corpus case has a faber section")
        .1
}

fn emit_rust(source: &str) -> String {
    let pack = LocalePack::from_toml_str(include_str!("../../../../locale/en/pack.toml")).expect("en pack parses");
    let session = Session::new(
        Config::default()
            .with_locale_pack(pack)
            .with_target(Target::HirRust)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };
    output.code
}

#[test]
fn receiver_alias_bind_borrows_the_receiver_not_the_struct_name() {
    let code = emit_rust(faber_section(UTIL_CASE));

    assert!(
        code.contains("let mut l_alias: &mut Widget = &mut *self;"),
        "a mutating receiver alias reborrows `self`:\n{code}"
    );
    assert!(
        !code.contains("= &mut Widget;"),
        "the struct name must not be emitted in value position:\n{code}"
    );
    // The sibling call keeps writing through the receiver.
    assert!(
        code.contains("self.grow_alias();"),
        "the alias-mutating method stays a receiver call:\n{code}"
    );
}

#[test]
fn receiver_alias_bind_mutated_by_a_method_call_borrows_the_receiver() {
    let code = emit_rust(ALIAS_MUTATED_BY_CALL);

    assert!(
        !code.contains("= &mut Widget;"),
        "the struct name must not be emitted in value position:\n{code}"
    );
    assert!(
        code.contains("let mut l_alias: &mut Widget = &mut *self;"),
        "a method call through the alias still reborrows `self`:\n{code}"
    );
}
