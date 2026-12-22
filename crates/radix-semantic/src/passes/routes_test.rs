//! A3/U3: `@ ad` handler legality and per-file route collection.

use super::{
    ad_route_is_reserved, ad_route_shape_is_valid, expand_route, route_alias_key_is_valid,
    route_alias_target_is_valid, route_exports, route_is_scoped,
};
use crate::file_interface::{InterfaceTypeSnapshot, RouteHandlerKind};
use crate::test_support::{analyze_ok_la, analyze_source_with_config_la};
use radix_types::Primitive;
use std::collections::BTreeMap;

#[test]
fn route_shape_and_reservation_rules() {
    assert!(ad_route_shape_is_valid("solum:lege"));
    assert!(ad_route_shape_is_valid("clock/now"));
    assert!(!ad_route_shape_is_valid(""));
    assert!(!ad_route_shape_is_valid("name:"));
    assert!(ad_route_is_reserved("runtime:x"));
    assert!(ad_route_is_reserved("faber:x"));
    assert!(ad_route_is_reserved("faber:echo"));
    assert!(ad_route_is_reserved("faber:exit"));
    assert!(!ad_route_is_reserved("runtimes:x"));
    assert!(!ad_route_is_reserved("fabers:x"));
}

#[test]
fn route_exports_record_handler_shape() {
    let fixture = analyze_ok_la(
        "@ ad '@demo/clock:now'\nfunctio nunc() → signatus { redde 1 }\n\
         @ ad '@demo/orders:list'\nfunctio liste(textus f) fiunt → signatus { cede 1 }\n\
         @ ad '@demo/log:write'\nfunctio scribe(textus s) ⇥ textus { }\n\
         functio plain() { }",
    );
    let result = &fixture.result;
    let routes = route_exports(
        result.hir.as_ref().expect("hir"),
        &result.types,
        &fixture.interner,
        &result.resolver,
        None,
    )
    .expect("route snapshots");
    assert_eq!(
        routes.keys().collect::<Vec<_>>(),
        ["@demo/clock:now", "@demo/log:write", "@demo/orders:list"]
    );

    let now = &routes["@demo/clock:now"];
    assert_eq!(now.handler, "nunc");
    assert_eq!(now.opener, None);
    assert!(matches!(
        now.reply,
        Some(InterfaceTypeSnapshot::Primitive(Primitive::Signed { .. }))
    ));
    assert_eq!(now.kind, RouteHandlerKind::Sync);
    assert!(!now.failable);

    let list = &routes["@demo/orders:list"];
    assert!(matches!(
        list.opener,
        Some(InterfaceTypeSnapshot::Primitive(Primitive::String))
    ));
    assert_eq!(list.kind, RouteHandlerKind::Cursor);

    let write = &routes["@demo/log:write"];
    assert_eq!(write.reply, None);
    assert!(write.failable);
}

#[test]
fn route_handler_is_not_an_unused_function() {
    let fixture = analyze_ok_la("@ ad '@demo/clock:now'\nfunctio nunc() → signatus { redde 1 }");
    assert!(
        !fixture
            .result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WarnUnusedFunction003)),
        "{:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn answer_head_and_external_lower_route_flags_and_pass_semantics() {
    let fixture = analyze_ok_la(
        "responsum '@demo/clock:now' () → signatus { redde 1 }\n\
         responsum '@demo/host:time' (textus tz) externa → signatus",
    );
    let hir = fixture.result.hir.as_ref().expect("hir");
    let mut found = Vec::new();
    for item in &hir.items {
        for ann in &item.annotations {
            if let Some(route) = ann.ad_route(&fixture.interner) {
                found.push((
                    fixture.interner.resolve(route).to_owned(),
                    ann.is_route_head_form(&fixture.interner),
                    ann.is_route_external(&fixture.interner),
                    item.is_external_route(&fixture.interner),
                ));
            }
        }
    }
    assert_eq!(
        found,
        vec![
            ("@demo/clock:now".to_owned(), true, false, false),
            ("@demo/host:time".to_owned(), true, true, true),
        ]
    );
    assert!(
        !fixture
            .result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WarnUnusedFunction003)),
        "{:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn route_namespace_scoping_and_alias_expansion_rules() {
    assert!(route_is_scoped("@owner/pkg:op"));
    assert!(route_is_scoped("@owner/pkg/sub:op"));
    assert!(route_is_scoped("@owner/pkg/op"));
    assert!(!route_is_scoped("@owner:op"));
    assert!(!route_is_scoped("ui:toggle"));
    assert!(route_alias_key_is_valid("ui"));
    assert!(!route_alias_key_is_valid("faber"));
    assert!(!route_alias_key_is_valid("runtime"));
    assert!(!route_alias_key_is_valid("norma"));
    assert!(route_alias_target_is_valid("@org/app/ui"));
    assert!(!route_alias_target_is_valid("org/app"));
    assert!(!route_alias_target_is_valid("@org"));

    let aliases = BTreeMap::from([("ui".to_owned(), "@org/app/ui".to_owned())]);
    assert_eq!(
        expand_route("ui:toggle_theme", &aliases).unwrap(),
        "@org/app/ui:toggle_theme"
    );
    assert_eq!(
        expand_route("ui/toggle_theme", &aliases).unwrap(),
        "@org/app/ui:toggle_theme"
    );
    assert_eq!(expand_route("faber:echo", &aliases).unwrap(), "faber:echo");
    assert_eq!(
        expand_route("@owner/pkg:op", &aliases).unwrap(),
        "@owner/pkg:op"
    );
    assert_eq!(
        expand_route("missing:op", &aliases),
        Err("missing".to_owned())
    );
}

#[test]
fn unaliased_bare_route_is_rejected_and_aliased_route_expands_canonically() {
    let rejected = analyze_source_with_config_la(
        "@ ad 'ui:toggle'\nfunctio toggle() { }\nincipit { sit _ ? ← ad 'ui:toggle' }",
        crate::PassConfig::base(),
    );
    let namespace_errors: Vec<_> = rejected
        .result
        .diagnostics
        .iter()
        .filter(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::RouteNamespaceRequired)
        })
        .collect();
    assert_eq!(
        namespace_errors.len(),
        2,
        "{:?}",
        rejected.result.diagnostics
    );

    let mut config = crate::PassConfig::base();
    config
        .route_aliases
        .insert("ui".to_owned(), "@org/app/ui".to_owned());
    let accepted = analyze_source_with_config_la(
        "@ ad 'ui:toggle'\nfunctio toggle() → signatus { redde 1 }\n\
         incipit { sit signatus n ← ad '@org/app/ui:toggle' ↦ signatus\n nota n }",
        config,
    );
    assert!(
        accepted.result.success(),
        "{:?}",
        accepted.result.diagnostics
    );
    let routes = route_exports(
        accepted.result.hir.as_ref().expect("hir"),
        &accepted.result.types,
        &accepted.interner,
        &accepted.result.resolver,
        None,
    )
    .expect("route exports");
    assert_eq!(routes.keys().collect::<Vec<_>>(), ["@org/app/ui:toggle"]);
}

#[test]
fn external_route_export_marks_external_and_implicitly_failable() {
    let fixture = analyze_ok_la("responsum '@demo/host:ping' (textus s) externa → signatus");
    let result = &fixture.result;
    let routes = route_exports(
        result.hir.as_ref().expect("hir"),
        &result.types,
        &fixture.interner,
        &result.resolver,
        None,
    )
    .expect("route snapshots");
    let ping = &routes["@demo/host:ping"];
    assert!(ping.external);
    assert!(ping.failable);
    assert!(matches!(
        ping.opener,
        Some(InterfaceTypeSnapshot::Primitive(Primitive::String))
    ));
    assert!(matches!(
        ping.reply,
        Some(InterfaceTypeSnapshot::Primitive(Primitive::Signed { .. }))
    ));
}

#[test]
fn bodied_answer_overrides_external_in_same_file_and_exports_bodied() {
    let fixture = analyze_ok_la(
        "responsum '@demo/host:ping' (textus s) externa → signatus\n\
         responsum '@demo/host:ping' (textus s) → signatus { redde 1 }",
    );
    let result = &fixture.result;
    let routes = route_exports(
        result.hir.as_ref().expect("hir"),
        &result.types,
        &fixture.interner,
        &result.resolver,
        None,
    )
    .expect("route snapshots");
    let ping = &routes["@demo/host:ping"];
    assert!(!ping.external);
    assert!(!ping.failable);

    let duplicate_external = analyze_source_with_config_la(
        "responsum '@demo/host:ping' (textus s) externa → signatus\n\
         responsum '@demo/host:ping' (textus s) externa → signatus",
        crate::PassConfig::base(),
    );
    assert!(
        duplicate_external.result.diagnostics.iter().any(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::AdRouteDuplicate)
        }),
        "{:?}",
        duplicate_external.result.diagnostics
    );
}
