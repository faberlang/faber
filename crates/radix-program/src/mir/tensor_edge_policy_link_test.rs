//! Generic `limes<P>()` dispatch survives a package boundary.

use super::*;
use radix_mir::{MirEdgePolicy, MirIntrinsic, MirStatementKind};

const EDGE_POLICY_UTIL: &str = r#"+++
locale = "en"
+++

@ public
fn resolve_shift<via P>(tf32[3] source) → list<f32> {
    return source.shift([1]).edge<via P>().flatten()
}
"#;

const EDGE_POLICY_MAIN: &str = r#"+++
locale = "en"
+++

import from "./util" * as utilModule

class ZeroGhost {
    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {
        return [0] ↦ vector<signed, size 1>
    }
    fn transform(vector<signed, size 1> coord, f32 value) → f32 {
        return -value
    }
}

main {
    let tf32[3] source ← [1.0, 2.0, 3.0] ↦ tf32[3]
    let list<f32> clamped ← utilModule.resolve_shift<via clamp>(source)
    let list<f32> custom ← utilModule.resolve_shift<via ZeroGhost>(source)
    print clamped
    print custom
}
"#;

fn write_edge_policy_package(dir: &std::path::Path) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "tensor-edge-policy-link"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("util.fab"), EDGE_POLICY_UTIL).expect("write util.fab");
    fs::write(src.join("main.fab"), EDGE_POLICY_MAIN).expect("write main.fab");
    src.join("main.fab")
}

fn limes_policy(function: &radix_mir::MirFunction) -> Option<MirEdgePolicy> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            match &call.intrinsic {
                MirIntrinsic::TensorEdgePolicy(policy) => Some(policy.clone()),
                _ => None,
            }
        })
}

#[test]
fn imported_generic_limes_resolves_builtin_and_custom_policy_before_mir_validation() {
    let dir = crate::test_support::test_temp_dir("tensor-edge-policy-link");
    let entry = write_edge_policy_package(dir.as_ref());
    let config = Config::default();

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let instances = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter(|function| {
                    function
                        .name
                        .is_some_and(|name| lowered.interner.resolve(name) == "resolve_shift")
                })
                .filter_map(|function| limes_policy(function).map(|policy| (function, policy)))
                .collect::<Vec<_>>();

            assert!(
                instances
                    .iter()
                    .any(|(_, policy)| matches!(policy, MirEdgePolicy::Builtin(_))),
                "the imported generic builtin call must lower to a concrete builtin policy"
            );
            let custom = instances
                .iter()
                .find_map(|(function, policy)| match policy {
                    MirEdgePolicy::Custom { remap, transform: Some(transform), .. } => {
                        Some((function, *remap, *transform))
                    }
                    _ => None,
                })
                .expect("the imported generic custom call must lower to its checked callbacks");
            let functions = &lowered.validated.program().functions;
            assert!(functions.iter().any(|function| function.id == custom.1));
            assert!(functions.iter().any(|function| function.id == custom.2));
            assert!(
                custom.0.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if matches!(&call.intrinsic, MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom { .. }))
                    )
                }),
                "the concrete clone must not retain the generic Clamp placeholder"
            );
        },
    )
    .unwrap_or_else(|errors| panic!("imported generic edge-policy package must link: {errors:?}"));
}

#[test]
fn imported_generic_limes_dispatch_runs_for_builtin_and_custom_policy() {
    use super::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};

    let dir = crate::test_support::test_temp_dir("tensor-edge-policy-link-run");
    let entry = write_edge_policy_package(dir.as_ref());
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["[2.0, 3.0, 3.0]", "[2.0, 3.0, -1.0]"]);
}

// A symbolic call from a method keeps mixed_order live through host template
// pruning without specializing its direction before MIR export.
const POLICY_METHODS: &str = r#"
fn mixed_order<T, size N, via Dir ∈ [asc, desc]>(tensor<T, [N]> keys, list<signed> xs) → list<signed> {
    return xs.sorted<via Dir>()
}
class Ordering<T, via Dir ∈ [asc, desc], via Other ∈ [asc, desc]> {
    fn forward_order(tensor<signed, [3]> keys, list<signed> xs) → list<signed> {
        return mixed_order<via Other>(keys, xs)
    }
    fn inherited(list<signed> xs) → list<signed> { return xs.sorted<via Dir>() }
    fn local_order<via Local ∈ [asc, desc]>(list<signed> xs) → list<signed> {
        return xs.sorted<via Local>()
    }
    fn shadowed<via Dir ∈ [asc, desc]>(list<signed> xs) → list<signed> {
        return xs.sorted<via Dir>()
    }
}
"#;

fn check_method_policy_ordinals(lowered: &LoweredMirUnit<'_>) {
    let mut sites = Vec::new();
    for site in &lowered.tensor_edge_policy_metadata.generic_sorts {
        let template = lowered
            .generic_templates
            .iter()
            .find(|f| f.source == Some(site.source))
            .unwrap();
        let name = lowered.interner.resolve(template.name.unwrap());
        let (_, params) = lowered
            .generic_params
            .iter()
            .find(|(source, _)| *source == site.source)
            .unwrap();
        let names = params
            .iter()
            .map(|p| lowered.interner.resolve(p.name))
            .collect::<Vec<_>>();
        sites.push((name, names, site.policy_argument));
    }
    sites.sort_unstable();
    assert_eq!(
        sites,
        [
            ("inherited", vec!["T", "Dir", "Other"], 0),
            ("local_order", vec!["T", "Dir", "Other", "Local"], 2),
            ("mixed_order", vec!["T", "N", "Dir"], 0),
            ("shadowed", vec!["T", "Other", "Dir"], 1),
        ]
    );
}

#[test]
fn checked_imported_forwarder_specializes_edge_and_record_witnesses() {
    let dir = crate::test_support::test_temp_dir("checked-forwarded-edge");
    let entry = write_edge_policy_package(dir.as_ref());
    let util = format!(
        r#"{EDGE_POLICY_UTIL}
@ public
fn relay<via Q>(tf32[3] source) → list<f32> {{
    return resolve_shift<via Q>(source)
}}
@ public
fn read_value<T>(record<value: T> r) → T {{ return r.value }}
@ public
fn inspect_row<Whole, T>(Whole ∩ record<value: T> r) → signed {{ return 1 }}
"#
    );
    fs::write(dir.join("src/util.fab"), util).unwrap();
    let (header, _) = EDGE_POLICY_MAIN.split_once("main {").unwrap();
    let main = format!(
        r#"{header}{POLICY_METHODS}
class PlainGhost {{
    fn remap(vector<signed, size 1> coord) → vector<signed, size 1> {{ return coord }}
}}
main {{
    let tf32[3] source ← [1.0, 2.0, 3.0] ↦ tf32[3]
    let list<f32> wrapped ← utilModule.relay<via wrap>(source)
    let list<f32> plain ← utilModule.relay<via PlainGhost>(source)
    let list<f32> custom ← utilModule.relay<via ZeroGhost>(source)
    let record<value: int> row ← record<value: int> {{ value ← 7 }}
    let signed witness ← utilModule.read_value(row)
    let signed count ← utilModule.inspect_row(row)
    print witness
    print count
    print wrapped
    print plain
    print custom
}}
"#
    );
    fs::write(&entry, main).unwrap();
    with_check_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let functions = &lowered.validated.program().functions;
            check_method_policy_ordinals(lowered);
            let mut selectors = Vec::new();
            let mut record = false;
            let mut inspected = false;
            for mono in &lowered.monomorphizations {
                let function = functions.iter().find(|f| f.id == mono.function).unwrap();
                if function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "read_value")
                {
                    assert_eq!(mono.key.type_args, [function.return_ty]);
                    record = true;
                }
                if function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "inspect_row")
                {
                    let [whole, field] = mono.key.type_args.as_slice() else {
                        panic!("missing record witnesses")
                    };
                    let types = lowered.validated.validation().types.as_table();
                    let radix_types::Type::Record(fields) = types.get(whole.semantic_id()) else {
                        panic!("expected whole record")
                    };
                    assert_eq!(
                        fields[&lowered.interner.lookup("value").unwrap()],
                        field.semantic_id()
                    );
                    inspected = true;
                }
                if let Some(policy) = limes_policy(function) {
                    let word = lowered.interner.resolve(mono.key.policy_args[0]);
                    match policy {
                        MirEdgePolicy::Builtin(radix_mir::MirBuiltinEdgePolicy::Wrap) => {
                            assert_eq!(word, "wrap")
                        }
                        MirEdgePolicy::Custom {
                            policy_def,
                            remap,
                            transform,
                        } => {
                            assert_eq!(transform.is_some(), word == "ZeroGhost");
                            let callback = |id, expected: &str| {
                                let function = functions.iter().find(|f| f.id == id).unwrap();
                                assert_eq!(
                                    lowered.interner.resolve(function.name.unwrap()),
                                    expected
                                );
                                function.source.unwrap()
                            };
                            // Both classes define `remap`; names alone cannot detect a swapped callback.
                            let selector = MirTensorEdgePolicySelector::Custom {
                                policy_def,
                                remap: callback(remap, "remap"),
                                transform: transform.map(|id| callback(id, "transform")),
                            };
                            assert!(lowered.tensor_edge_policy_metadata.providers.iter().any(
                                |provider| {
                                    provider.rank == 1
                                        && provider.policy_name == Some(mono.key.policy_args[0])
                                        && provider.selector == selector
                                }
                            ));
                        }
                        other => panic!("unresolved or wrong dispatch: {other:?}"),
                    }
                    selectors.push(word);
                }
            }
            selectors.sort_unstable();
            assert_eq!(selectors, ["PlainGhost", "ZeroGhost", "wrap"]);
            assert!(record);
            assert!(inspected);
        },
    )
    .unwrap_or_else(|errors| panic!("checked package: {errors:?}"));
}
