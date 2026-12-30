//! Leaf identity pins: route prefixes, builtins, and the declared set.

use super::Leaf;
use crate::Target;

#[test]
fn from_route_maps_each_declared_family() {
    assert_eq!(Leaf::from_route("solum:lege"), Some(Leaf::Fs));
    assert_eq!(Leaf::from_route("package_fs:read"), Some(Leaf::Fs));
    assert_eq!(Leaf::from_route("consolum:dic"), Some(Leaf::Stdio));
    assert_eq!(Leaf::from_route("processus:argumenta"), Some(Leaf::Process));
    assert_eq!(Leaf::from_route("tempus:dormiet"), Some(Leaf::Clock));
    assert_eq!(Leaf::from_route("aleator:uuid"), Some(Leaf::Entropy));
    assert_eq!(Leaf::from_route("caelum:necte"), Some(Leaf::Tcp));
    assert_eq!(Leaf::from_route("http:get"), Some(Leaf::Http));
    assert_eq!(Leaf::from_route("websocket:connect"), Some(Leaf::Websocket));
    assert_eq!(Leaf::from_route("machina:specimen"), Some(Leaf::Machine));
    assert_eq!(Leaf::from_route("channel:connect"), Some(Leaf::Channel));
    assert_eq!(Leaf::from_route("mesh:start_node"), Some(Leaf::Mesh));
    assert_eq!(Leaf::from_route("faber:fs/lege"), Some(Leaf::Fs));
    assert_eq!(Leaf::from_route("faber:lock/acquire"), Some(Leaf::Fs));
    assert_eq!(Leaf::from_route("faber:console/dic"), Some(Leaf::Stdio));
    assert_eq!(Leaf::from_route("faber:stdio/dic"), Some(Leaf::Stdio));
    assert_eq!(
        Leaf::from_route("faber:process/argumenta"),
        Some(Leaf::Process)
    );
    assert_eq!(Leaf::from_route("faber:clock/dormiet"), Some(Leaf::Clock));
    assert_eq!(Leaf::from_route("faber:entropy/uuid"), Some(Leaf::Entropy));
    assert_eq!(Leaf::from_route("faber:tcp/necte"), Some(Leaf::Tcp));
    assert_eq!(Leaf::from_route("faber:http/get"), Some(Leaf::Http));
    assert_eq!(
        Leaf::from_route("faber:websocket/connect"),
        Some(Leaf::Websocket)
    );
    assert_eq!(
        Leaf::from_route("faber:machine/specimen"),
        Some(Leaf::Machine)
    );
    assert_eq!(
        Leaf::from_route("faber:channel/connect"),
        Some(Leaf::Channel)
    );
    assert_eq!(Leaf::from_route("faber:mesh/start_node"), Some(Leaf::Mesh));
}

#[test]
fn builtins_and_unknown_routes_are_not_leaves() {
    assert_eq!(Leaf::from_route("processus:exi"), None);
    assert_eq!(Leaf::from_route("runtime:echo"), None);
    assert_eq!(Leaf::from_route("faber:exit"), None);
    assert_eq!(Leaf::from_route("faber:echo"), None);
    assert_eq!(Leaf::from_route("faber:unknown/op"), None);
    assert_eq!(Leaf::from_route("ignotum:route"), None);
}

#[test]
fn all_is_the_declared_set() {
    assert_eq!(
        Leaf::ALL,
        &[
            Leaf::Fs,
            Leaf::Stdio,
            Leaf::Process,
            Leaf::Clock,
            Leaf::Entropy,
            Leaf::Tcp,
            Leaf::Http,
            Leaf::Websocket,
            Leaf::Machine,
            Leaf::Channel,
            Leaf::Mesh,
        ]
    );
}

#[test]
fn supported_leaves_go_declares_only_implemented_effects() {
    assert_eq!(
        Target::HirGo.supported_leaves(),
        &[
            Leaf::Fs,
            Leaf::Stdio,
            Leaf::Process,
            Leaf::Clock,
            Leaf::Entropy
        ]
    );
    for leaf in [
        Leaf::Fs,
        Leaf::Stdio,
        Leaf::Process,
        Leaf::Clock,
        Leaf::Entropy,
    ] {
        assert!(Target::HirGo.supports_leaf(leaf), "go serves {leaf:?}");
    }
    for leaf in [
        Leaf::Tcp,
        Leaf::Http,
        Leaf::Websocket,
        Leaf::Machine,
        Leaf::Channel,
        Leaf::Mesh,
    ] {
        assert!(
            !Target::HirGo.supports_leaf(leaf),
            "go must refuse {leaf:?} until its target support is declared"
        );
    }
}

#[test]
fn supported_leaves_wasm_is_stdio_only() {
    assert_eq!(Target::MirWasm.supported_leaves(), &[Leaf::Stdio]);
    assert!(Target::MirWasm.supports_leaf(Leaf::Stdio));
    for leaf in [
        Leaf::Fs,
        Leaf::Process,
        Leaf::Clock,
        Leaf::Entropy,
        Leaf::Tcp,
        Leaf::Http,
        Leaf::Websocket,
        Leaf::Machine,
        Leaf::Channel,
        Leaf::Mesh,
    ] {
        assert!(
            !Target::MirWasm.supports_leaf(leaf),
            "wasm must refuse {leaf:?}: no WAT probe carrier"
        );
    }
}

#[test]
fn supported_leaves_clif_serves_every_native_leaf() {
    let served = [
        Leaf::Fs,
        Leaf::Stdio,
        Leaf::Process,
        Leaf::Clock,
        Leaf::Entropy,
        Leaf::Tcp,
        Leaf::Http,
        Leaf::Websocket,
        Leaf::Machine,
        Leaf::Channel,
        Leaf::Mesh,
    ];
    assert_eq!(Target::MirClif.supported_leaves(), &served);
    for leaf in served {
        assert!(Target::MirClif.supports_leaf(leaf), "clif serves {leaf:?}");
    }
    assert_eq!(Target::MirClif.supported_leaves(), Leaf::ALL);
}

#[test]
fn supported_leaves_swift_is_clock_only() {
    assert_eq!(Target::HirSwift.supported_leaves(), &[Leaf::Clock]);
    assert!(Target::HirSwift.supports_leaf(Leaf::Clock));
    // The Swift runtime ships a console shim lowered directly from the Norma
    // namespace, not a stdio route runtime; no other family has a leaf.
    for leaf in [
        Leaf::Fs,
        Leaf::Stdio,
        Leaf::Process,
        Leaf::Entropy,
        Leaf::Tcp,
        Leaf::Http,
        Leaf::Websocket,
        Leaf::Machine,
        Leaf::Channel,
        Leaf::Mesh,
    ] {
        assert!(
            !Target::HirSwift.supports_leaf(leaf),
            "swift must refuse {leaf:?}: its runtime does not implement that family"
        );
    }
}

#[test]
fn supported_leaves_typescript_is_fs_stdio_clock_entropy_process_tcp_http_and_websocket() {
    assert_eq!(
        Target::HirTypeScript.supported_leaves(),
        &[
            Leaf::Fs,
            Leaf::Stdio,
            Leaf::Clock,
            Leaf::Entropy,
            Leaf::Process,
            Leaf::Tcp,
            Leaf::Http,
            Leaf::Websocket,
        ]
    );
    assert!(Target::HirTypeScript.supports_leaf(Leaf::Fs));
    assert!(Target::HirTypeScript.supports_leaf(Leaf::Stdio));
    assert!(Target::HirTypeScript.supports_leaf(Leaf::Process));
    assert!(Target::HirTypeScript.supports_leaf(Leaf::Tcp));
    assert!(Target::HirTypeScript.supports_leaf(Leaf::Http));
    assert!(Target::HirTypeScript.supports_leaf(Leaf::Websocket));
    for leaf in [Leaf::Machine, Leaf::Channel, Leaf::Mesh] {
        assert!(
            !Target::HirTypeScript.supports_leaf(leaf),
            "typescript must refuse {leaf:?}: its runtime does not implement that family"
        );
    }
}

#[test]
fn python_emitter_refuses_filesystem_and_process_effects_by_contract() {
    // The Python HIR target emits a source subset without a native effect-route
    // runtime. Keep the case's two host effects outside its declared capability until that
    // runtime exists; Python's standard library alone is not a Faber leaf implementation.
    for (route, leaf) in [
        ("solum:lege", Leaf::Fs),
        ("processus:identitas", Leaf::Process),
    ] {
        assert_eq!(Leaf::from_route(route), Some(leaf));
        assert!(
            !Target::HirPython.supports_leaf(leaf),
            "python must refuse {route} until its effect runtime serves the route"
        );
    }
}

#[test]
fn supported_leaves_other_emit_targets_refuse_every_leaf() {
    for target in Target::ALL {
        if matches!(
            target,
            Target::HirRust
                | Target::MirStepper
                | Target::HirFaber
                | Target::HirFhir
                | Target::HirGo
                | Target::HirTypeScript
                | Target::HirSwift
                | Target::MirWasm
                | Target::MirClif
        ) {
            continue;
        }
        assert!(
            target.supported_leaves().is_empty(),
            "{target} has no native leaf port and must fail closed"
        );
    }
}
