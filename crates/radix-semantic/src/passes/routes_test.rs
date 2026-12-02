//! A3/U3: `@ ad` handler legality and per-file route collection.

use super::{ad_route_is_reserved, ad_route_shape_is_valid, route_exports};
use crate::file_interface::{InterfaceTypeSnapshot, RouteHandlerKind};
use crate::test_support::analyze_ok_la;
use radix_types::Primitive;

#[test]
fn route_shape_and_reservation_rules() {
    assert!(ad_route_shape_is_valid("solum:lege"));
    assert!(ad_route_shape_is_valid("clock/now"));
    assert!(!ad_route_shape_is_valid(""));
    assert!(!ad_route_shape_is_valid("name:"));
    assert!(ad_route_is_reserved("runtime:x"));
    assert!(!ad_route_is_reserved("runtimes:x"));
}

#[test]
fn route_exports_record_handler_shape() {
    let fixture = analyze_ok_la(
        "@ ad 'clock:now'\nfunctio nunc() → numerus { redde 1 }\n\
         @ ad 'orders:list'\nfunctio liste(textus f) fiunt → numerus { cede 1 }\n\
         @ ad 'log:write'\nfunctio scribe(textus s) ⇥ textus { }\n\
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
        ["clock:now", "log:write", "orders:list"]
    );

    let now = &routes["clock:now"];
    assert_eq!(now.handler, "nunc");
    assert_eq!(now.opener, None);
    assert!(matches!(
        now.reply,
        Some(InterfaceTypeSnapshot::Primitive(Primitive::Int { .. }))
    ));
    assert_eq!(now.kind, RouteHandlerKind::Sync);
    assert!(!now.failable);

    let list = &routes["orders:list"];
    assert!(matches!(
        list.opener,
        Some(InterfaceTypeSnapshot::Primitive(Primitive::String))
    ));
    assert_eq!(list.kind, RouteHandlerKind::Cursor);

    let write = &routes["log:write"];
    assert_eq!(write.reply, None);
    assert!(write.failable);
}

#[test]
fn route_handler_is_not_an_unused_function() {
    let fixture = analyze_ok_la("@ ad 'clock:now'\nfunctio nunc() → numerus { redde 1 }");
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
