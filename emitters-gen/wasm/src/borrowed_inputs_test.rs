//! Test actual generated types. A byte comparison alone cannot catch a return
//! to cloning the entire arena on each read.
use super::{emit_state, module_builder, sexp, units};
use faber::FaberZero;

#[test]
fn norma_accessors_borrow_the_arena_and_explicit_clones_are_independent() {
    let tree = sexp::parse("(hello world)".into()).expect("parse fixture");
    let mut other = tree.clone();
    let nodes = tree.nodes.as_ptr();
    let kids = tree.kids.as_ptr();
    assert_eq!(sexp::kid_count(&other, other.root), 2);
    let first = sexp::kid_at(&other, other.root, 0);
    other.root = first;
    assert_ne!(tree.root, other.root);
    assert_eq!(tree.nodes.as_ptr(), nodes);
    assert_eq!(tree.kids.as_ptr(), kids);
    assert_eq!(sexp::text(&other, first), "hello");
    assert_eq!(sexp::kid_count(&tree, tree.root), 2);
}

#[test]
fn wasm_helpers_borrow_records_and_snapshots_stay_independent() {
    // These calls fail to compile if the generated ABI takes ownership again.
    let unit = units::UnitInfo::faber_zero();
    let mut snapshot = unit.clone();
    assert_eq!(
        units::find_unit_by_key(std::slice::from_ref(&unit), "missing".into()),
        -1
    );
    snapshot.type_nodes.push(42);
    assert!(unit.type_nodes.is_empty());

    let decl = emit_state::FnDecl::faber_zero();
    let mut updated = decl.clone();
    assert_eq!(
        super::emit_control::find_fn_key(std::slice::from_ref(&decl), 0, 0, String::new()),
        0
    );
    updated.param_defs.push(12);
    assert!(decl.param_defs.is_empty());

    let module = module_builder::WasmModule::faber_zero();
    let mut next = module.clone();
    assert_eq!(
        super::emit_aggregates::find_struct_by_unit_name(&module, 0, "absent".into()),
        -1
    );
    next.data_bytes.push(1);
    assert!(module.data_bytes.is_empty());
}

#[test]
fn positional_hole_before_json_keeps_the_object_literal() {
    use super::emit_control::{parse_template_plan, template_needs_indexed};
    assert!(!template_needs_indexed(r#"§{"item":§}"#.into()));
    let plan = parse_template_plan(r#"§{"item":§1}"#.into());
    assert_eq!(plan.lits, ["", r#"{"item":"#, "}"]);
    assert_eq!(plan.holes, [0, 1]);
}
